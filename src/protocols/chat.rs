pub(crate) mod stream;

use serde_json::Value;

pub(crate) const MISSING_TOOL_CALL: &str = "required_tool_call_missing";
pub(crate) const MISSING_TOOL_CALL_DETAIL: &str =
    "The upstream did not return the required tool call";
pub(crate) const UNDECLARED_TOOL_CALL: &str = "undeclared_tool_call";
pub(crate) const UNDECLARED_TOOL_CALL_DETAIL: &str =
    "Upstream returned a tool missing from the request declarations";

/// Derived from the client's request, not the rewritten provider payload.
pub(crate) struct RequiredTool {
    allowed: Vec<(&'static str, String)>,
    pub(crate) choices: u64,
}

fn tool_name(tool: &Value, kind: &'static str) -> Option<(&'static str, String)> {
    tool[kind]["name"]
        .as_str()
        .or_else(|| tool["name"].as_str())
        .filter(|name| !name.trim().is_empty())
        .map(|name| (kind, name.into()))
}

fn tool_names(tools: &Value) -> Vec<(&'static str, String)> {
    tools
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|tool| match tool["type"].as_str() {
            Some("function") => tool_name(tool, "function"),
            Some("custom") => tool_name(tool, "custom"),
            _ => None,
        })
        .collect()
}

pub(crate) fn declares_web_search(request: &Value) -> bool {
    request["tool_choice"] != "none"
        && request["function_call"] != "none"
        && (request["tools"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|tool| tool["type"] == "function" && tool["function"]["name"] == "search_web")
            || request["functions"]
                .as_array()
                .into_iter()
                .flatten()
                .any(|tool| tool["name"] == "search_web"))
}

pub(crate) fn has_web_search_call(message: &Value) -> bool {
    message["tool_calls"]
        .as_array()
        .into_iter()
        .flatten()
        .any(|call| call["function"]["name"] == "search_web")
}

impl RequiredTool {
    pub(crate) fn from_request(request: &Value) -> Option<Self> {
        let choice = request.get("tool_choice")?;
        let allowed = match (choice.as_str(), choice.get("type").and_then(Value::as_str)) {
            (Some("required"), _) => tool_names(&request["tools"]),
            (_, Some("function")) => vec![tool_name(choice, "function")?],
            (_, Some("custom")) => vec![tool_name(choice, "custom")?],
            (_, Some("allowed_tools")) => {
                let selection = choice.get("allowed_tools").unwrap_or(choice);
                if selection["mode"].as_str() != Some("required") {
                    return None;
                }
                tool_names(&selection["tools"])
            }
            _ => return None,
        };
        Some(Self {
            allowed,
            choices: request["n"].as_u64().filter(|&n| n > 0).unwrap_or(1),
        })
    }

    pub(crate) fn is_called(&self, message: &Value) -> bool {
        message["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|call| {
                ["function", "custom"].into_iter().any(|kind| {
                    call["type"].as_str().is_none_or(|v| v == kind)
                        && call[kind]["name"].as_str().is_some_and(|name| {
                            !name.trim().is_empty()
                                && (self.allowed.is_empty()
                                    || self.allowed.iter().any(|(expected_kind, expected)| {
                                        kind == *expected_kind && name == expected
                                    }))
                        })
                })
            })
    }

    pub(crate) fn response_satisfies(&self, response: &Value) -> bool {
        response["choices"].as_array().is_some_and(|choices| {
            choices.len() as u64 == self.choices
                && choices.iter().all(|choice| {
                    self.is_called(&choice["message"])
                        || explicit_no_call(choice, has_refusal(&choice["message"]))
                })
        })
    }
}

pub(crate) fn missing_tool_error() -> Value {
    serde_json::json!({
        "message": MISSING_TOOL_CALL_DETAIL, "type": "upstream_error", "code": MISSING_TOOL_CALL,
        "status_code": 502, "retryable": true
    })
}

pub(crate) fn has_refusal(message: &Value) -> bool {
    message["refusal"]
        .as_str()
        .is_some_and(|text| !text.trim().is_empty())
}

pub(crate) fn explicit_no_call(choice: &Value, refusal: bool) -> bool {
    match choice["finish_reason"].as_str() {
        Some("length" | "content_filter") => true,
        Some("stop") => refusal,
        _ => false,
    }
}
