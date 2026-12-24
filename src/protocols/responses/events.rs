use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD};
use base64::Engine as _;
use bytes::Bytes;
use serde_json::{json, Value};

pub(crate) const RETRYABLE_INCOMPLETE: &str = "responses_retryable_incomplete";
pub(crate) const RETRYABLE_INCOMPLETE_DETAIL: &str =
    "The upstream service is temporarily unable to complete the agent task";

#[derive(Debug)]
pub(crate) enum Terminal {
    Completed,
    Incomplete,
    RetryableIncomplete(Bytes),
    SemanticFailure { event_type: String, payload: Value },
}

pub(crate) fn incomplete_terminal(
    payload: &Value,
    stats: &crate::observability::stream::StreamStats,
) -> Result<Terminal, String> {
    let response = &payload["response"];
    if !stats.retry_agent_task_unavailable
        || stats.first_text_ms.is_none()
        || stats.incomplete_reason != Some("agent_task_unavailable")
        || response["status"] != "incomplete"
        || !response["error"].is_null()
        || extract_usage(payload)
            .is_some_and(|usage| usage.get("oaix_settlement_receipt").is_some())
        || response.get("output").is_some_and(|output| {
            output.as_array().is_none_or(|items| {
                items
                    .iter()
                    .any(|item| !matches!(item["type"].as_str(), Some("message" | "reasoning")))
            })
        })
    {
        return Ok(Terminal::Incomplete);
    }
    let mut failed = json!({
        "type": "response.failed",
        "response": {
            "status": "failed",
            "error": {"code": "server_error", "message": RETRYABLE_INCOMPLETE_DETAIL, "status_code": 503}
        }
    });
    if let Some(sequence) = payload["sequence_number"].as_u64() {
        failed["sequence_number"] = json!(sequence);
    }
    if let Some(usage) = extract_usage(payload) {
        failed["response"]["usage"] = usage.clone();
    }
    encode_event("response.failed", &failed).map(Terminal::RetryableIncomplete)
}

pub(crate) fn responses_semantic_error(payload: &Value, event_type: &str) -> (u16, String) {
    let error = payload
        .pointer("/response/error")
        .filter(|error| !error.is_null())
        .or_else(|| payload.get("error").filter(|error| !error.is_null()))
        // The standard SSE error event has top-level code/message/param.
        // Relays may instead wrap the same object in an error field.
        .or_else(|| (event_type == "error").then_some(payload));
    let generic_upstream_error =
        error.is_some_and(crate::routing::failure::is_generic_upstream_error);
    let detail = error
        .and_then(|error| error.get("message"))
        .and_then(Value::as_str)
        .or_else(|| error.and_then(Value::as_str))
        .filter(|value| !value.trim().is_empty())
        .unwrap_or("Responses upstream returned a failure terminal")
        .chars()
        .take(4096)
        .collect::<String>();

    for candidate in [
        error.and_then(|value| value.get("status_code")),
        error.and_then(|value| value.get("status")),
        payload.get("status_code"),
        payload.get("status"),
        payload.pointer("/response/status_code"),
    ]
    .into_iter()
    .flatten()
    {
        let parsed = candidate
            .as_u64()
            .or_else(|| candidate.as_str()?.parse::<u64>().ok());
        if let Some(status @ 400..=599) = parsed {
            return (status as u16, detail);
        }
    }

    let code = error
        .and_then(|value| value.get("code"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let status = match code.as_str() {
        "account_deactivated"
        | "account_disabled"
        | "account_suspended"
        | "deactivated_workspace"
        | "permission_denied"
        | "user_deactivated"
        | "user_suspended" => Some(403),
        "authentication_error" | "incorrect_api_key_provided" | "invalid_api_key" => Some(401),
        "billing_hard_limit_reached" | "insufficient_quota" | "rate_limit_exceeded" => Some(429),
        "upstream_unavailable" => Some(503),
        "context_length_exceeded"
        | "invalid_request_error"
        | "invalid_type"
        | "model_not_priced"
        | "model_price_not_configured"
        | "model_pricing_not_configured"
        | "model_price_unconfigured"
        | "model_pricing_missing"
        | "unsupported_parameter" => Some(400),
        "model_not_found" | "not_found_error" => Some(404),
        _ => None,
    };
    if let Some(status) = status {
        return (status, detail);
    }

    let error_type = error
        .and_then(|value| value.get("type"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let status = match error_type.as_str() {
        "authentication_error" => Some(401),
        "invalid_request_error" => Some(400),
        "not_found_error" => Some(404),
        "permission_error" => Some(403),
        "rate_limit_error" | "tokens" => Some(429),
        "upstream_unavailable" => Some(503),
        _ => None,
    };
    if let Some(status) = status {
        return (status, detail);
    }

    if generic_upstream_error {
        return (502, detail);
    }

    let message = detail.to_ascii_lowercase();
    let status = if message.contains("rate limit") || message.contains("too many requests") {
        429
    } else if [
        "context window",
        "context length",
        "maximum context",
        "too many tokens",
    ]
    .iter()
    .any(|marker| message.contains(marker))
    {
        400
    } else if message.contains("request entity too large") || message.contains("payload too large")
    {
        413
    } else if message.contains("invalid") || message.contains("unsupported") {
        400
    } else if message.contains("not found") {
        404
    } else if message.contains("permission") || message.contains("forbidden") {
        403
    } else if message.contains("auth")
        || message.contains("api key")
        || message.contains("unauthorized")
    {
        401
    } else {
        500
    };
    (status, detail)
}

pub(crate) fn validate_terminal(event_type: &str, payload: &Value) -> Result<(), String> {
    if !matches!(
        event_type,
        "error" | "response.completed" | "response.failed" | "response.incomplete"
    ) {
        return Ok(());
    }
    let object = payload
        .as_object()
        .ok_or_else(|| format!("Responses upstream {event_type} payload must be a JSON object"))?;
    if event_type.starts_with("response.") && !object.get("response").is_some_and(Value::is_object)
    {
        return Err(format!(
            "Responses upstream {event_type} payload is missing response"
        ));
    }
    if event_type == "error"
        && object.get("error").is_none_or(Value::is_null)
        && !object.get("message").is_some_and(Value::is_string)
    {
        return Err("Responses upstream error payload is missing error".into());
    }
    Ok(())
}

pub(crate) fn semantic_failure(event_type: &str, payload: &Value) -> bool {
    if matches!(event_type, "error" | "response.failed") {
        return true;
    }
    let status = payload.get("status").and_then(Value::as_str);
    let response_status = payload
        .get("response")
        .and_then(|value| value.get("status"))
        .and_then(Value::as_str);
    status.is_some_and(|value| value.eq_ignore_ascii_case("failed"))
        || response_status.is_some_and(|value| value.eq_ignore_ascii_case("failed"))
        || payload.get("error").is_some_and(Value::is_object)
        || payload
            .pointer("/response/error")
            .is_some_and(|error| !error.is_null())
}

pub(crate) fn is_canonical_keepalive(payload: &Value) -> bool {
    let Some(object) = payload.as_object() else {
        return false;
    };
    object.len() == 2
        && object.get("type").and_then(Value::as_str) == Some("keepalive")
        && object.get("sequence_number").and_then(Value::as_i64) == Some(0)
}

/// Reasoning is observable model output, but remains private to an attempt
/// until the gateway has an answer, an action, or a valid terminal to deliver.
pub(crate) fn is_reasoning_progress(event_type: &str, payload: &Value) -> bool {
    event_type.starts_with("response.reasoning")
        || match event_type {
            "response.output_item.added" | "response.output_item.done" => {
                payload.pointer("/item/type").and_then(Value::as_str) == Some("reasoning")
            }
            "response.content_part.added" | "response.content_part.done" => matches!(
                payload.pointer("/part/type").and_then(Value::as_str),
                Some("reasoning_text" | "summary_text")
            ),
            _ => false,
        }
}

pub(crate) fn has_real_output(event_type: &str, payload: &Value) -> bool {
    if event_type.starts_with("response.") && event_type.ends_with(".delta") {
        return payload
            .get("delta")
            .and_then(Value::as_str)
            .map(str::trim)
            .is_some_and(|value| match event_type {
                "response.audio.delta" | "response.output_audio.delta" => {
                    !value.is_empty() && !is_empty_audio_marker(value)
                }
                _ => !value.is_empty(),
            });
    }
    if matches!(
        event_type,
        "response.content_part.added" | "response.content_part.done"
    ) {
        return payload.get("part").is_some_and(part_has_text);
    }
    if matches!(
        event_type,
        "response.output_item.added" | "response.output_item.done"
    ) {
        let Some(item) = payload.get("item") else {
            return false;
        };
        // A name and call_id can arrive before the first argument. Keep that
        // prefix private so a malformed stream can still fail over. A finished
        // custom call may legitimately have empty input.
        if event_type == "response.output_item.added" && item["status"] == "in_progress" {
            match item["type"].as_str() {
                Some("function_call") => return output_value(&item["arguments"]),
                Some("custom_tool_call") => return output_value(&item["input"]),
                _ => {}
            }
        }
        return item_has_output(item);
    }
    if event_type.starts_with("response.") && event_type.ends_with(".done") {
        return ["text", "refusal", "arguments", "input"]
            .iter()
            .any(|field| {
                payload
                    .get(*field)
                    .and_then(Value::as_str)
                    .is_some_and(|value| !value.trim().is_empty())
            });
    }
    false
}

fn is_empty_audio_marker(delta: &str) -> bool {
    // Some Responses relays prime the stream with up to 12 zero bytes, encoded
    // as a nonempty audio delta. This is not generated audio. Check only tiny
    // packets so legitimate audio (including silence) retains its wire contract.
    if delta.len() > 16 || !delta.starts_with('A') {
        return false;
    }
    let mut decoded = [0; 12];
    STANDARD
        .decode_slice(delta, &mut decoded)
        .or_else(|_| STANDARD_NO_PAD.decode_slice(delta, &mut decoded))
        .is_ok_and(|len| len > 0 && decoded[..len].iter().all(|byte| *byte == 0))
}

pub(crate) fn part_has_text(part: &Value) -> bool {
    ["text", "refusal"].iter().any(|field| {
        part.get(*field)
            .and_then(Value::as_str)
            .is_some_and(|value| !value.trim().is_empty())
    })
}

// A completed client read is the action a caller must fulfill next. Avoid
// committing partial SSE items or retrying a valid tool-only JSON response.
fn video_call_has_output(item: &Value) -> bool {
    let text = |key: &str| {
        item[key]
            .as_str()
            .is_some_and(|value| !value.trim().is_empty())
    };
    if !text("id") || !text("call_id") {
        return false;
    }
    let read = item["type"] == "video_read_call";
    let source = match item["execution"].as_str() {
        Some("client") => text("video_id"),
        Some("server") => text("file_id"),
        None if read && item["execution"].is_null() => text("video_id") || text("file_id"),
        _ => false,
    };
    if !source {
        return false;
    }
    if !read {
        return item["status"].is_null() || item["status"] == "completed";
    }
    // Whole-file reads may omit interval and sampling options.
    let start = item["start_seconds"].as_f64().unwrap_or(0.0);
    item["status"] == "completed"
        && (item["start_seconds"].is_null() || item["start_seconds"].is_number() && start >= 0.0)
        && (item["end_seconds"].is_null()
            || item["end_seconds"].as_f64().is_some_and(|end| end > start))
        && (item["modalities"].is_null()
            || item["modalities"].as_array().is_some_and(|parts| {
                !parts.is_empty()
                    && parts
                        .iter()
                        .all(|part| matches!(part.as_str(), Some("frames" | "audio")))
            }))
}

pub(crate) fn item_has_output(item: &Value) -> bool {
    if matches!(
        item["type"].as_str(),
        Some("video_read_call" | "video_metadata_call")
    ) {
        return video_call_has_output(item);
    }
    if item
        .get("content")
        .and_then(Value::as_array)
        .is_some_and(|parts| parts.iter().any(part_has_text))
    {
        return true;
    }
    if item.get("type").and_then(Value::as_str) == Some("message") {
        return false;
    }
    if item.get("type").and_then(Value::as_str) == Some("reasoning") {
        return item.get("encrypted_content").is_some_and(output_value)
            || item
                .get("summary")
                .and_then(Value::as_array)
                .is_some_and(|parts| parts.iter().any(part_has_text));
    }
    // Opaque reasoning and non-text/tool results are also substantive output.
    // Empty containers and structural IDs/status alone do not qualify.
    item.as_object().is_some_and(|object| {
        object.iter().any(|(key, value)| {
            matches!(
                key.as_str(),
                "name"
                    | "arguments"
                    | "input"
                    | "call_id"
                    | "output"
                    | "result"
                    | "results"
                    | "action"
                    | "code"
                    | "queries"
                    | "query"
                    | "audio"
                    | "transcript"
                    | "image_url"
                    | "tools"
                    | "approval_request_id"
            ) && output_value(value)
        })
    })
}

fn output_value(value: &Value) -> bool {
    match value {
        Value::String(text) => !text.trim().is_empty(),
        Value::Array(values) => values.iter().any(output_value),
        Value::Object(values) => values.iter().any(|(key, value)| {
            !matches!(key.as_str(), "id" | "type" | "status") && output_value(value)
        }),
        Value::Number(_) | Value::Bool(_) => true,
        Value::Null => false,
    }
}

/// Validate a native JSON response before any bytes or idempotency result
/// are committed. Unlike the SSE timing predicate, a final tool call must
/// be usable, not merely have a name or a call ID. Usage is not evidence of
/// output (some providers report zero even for real results).
pub(crate) fn nonstream_output_failure(
    payload: Option<&Value>,
) -> Option<(&'static str, &'static str)> {
    let Some(payload) = payload.filter(|value| value.is_object()) else {
        return Some((
            "invalid_responses_body",
            "Responses upstream returned invalid JSON response object",
        ));
    };
    // Preserve explicit asynchronous and non-completed results. Incomplete
    // responses, in particular, may intentionally have no deliverable output.
    if matches!(
        payload["status"].as_str(),
        Some("queued" | "in_progress" | "incomplete" | "cancelled")
    ) {
        return None;
    }
    if payload
        .get("output")
        .and_then(Value::as_array)
        .is_some_and(|items| items.iter().any(final_item_has_output))
    {
        return None;
    }
    Some((
        "empty_output",
        "Responses upstream returned no substantive output",
    ))
}

fn final_item_has_output(item: &Value) -> bool {
    let kind = item["type"].as_str();
    // Structured terminal tool errors (including moderation) are not empty.
    if matches!(
        kind,
        Some("image_generation_call" | "mcp_call" | "mcp_list_tools")
    ) && item.get("error").is_some_and(output_value)
    {
        return true;
    }
    if matches!(
        item["status"].as_str(),
        Some(
            "queued"
                | "in_progress"
                | "incomplete"
                | "failed"
                | "cancelled"
                | "searching"
                | "generating"
                | "interpreting"
                | "calling"
        )
    ) {
        return false;
    }
    let text = |field: &str| {
        item[field]
            .as_str()
            .is_some_and(|value| !value.trim().is_empty())
    };
    match kind {
        Some("function_call") => text("name") && text("call_id") && text("arguments"),
        Some("custom_tool_call") => {
            // A custom (free-form) tool can intentionally take an empty string.
            text("name") && text("call_id") && item["input"].is_string()
        }
        Some("reasoning") => {
            // Real summaries and opaque continuation state are legitimate
            // non-text outputs; empty reasoning shells are not.
            text("encrypted_content")
                || item["summary"]
                    .as_array()
                    .is_some_and(|parts| parts.iter().any(part_has_text))
        }
        Some("message" | "video_metadata_call" | "video_read_call") => item_has_output(item),
        Some("image_generation_call") => text("result"),
        Some("mcp_list_tools") => text("server_label") && item["tools"].is_array(),
        _ => {
            // Keep non-text built-ins and provider extensions compatible,
            // while excluding a bare name/call ID with no result or action.
            let Some(object) = item.as_object() else {
                return false;
            };
            object.iter().any(|(key, value)| {
                matches!(
                    key.as_str(),
                    "arguments"
                        | "input"
                        | "output"
                        | "result"
                        | "results"
                        | "action"
                        | "operation"
                        | "code"
                        | "outputs"
                        | "queries"
                        | "query"
                        | "audio"
                        | "transcript"
                        | "image_url"
                        | "tools"
                        | "approval_request_id"
                        | "encrypted_content"
                ) && output_value(value)
            }) || item
                .get("content")
                .and_then(Value::as_array)
                .is_some_and(|parts| parts.iter().any(part_has_text))
        }
    }
}

pub(crate) fn extract_usage(payload: &Value) -> Option<&Value> {
    payload
        .get("response")
        .and_then(|value| value.get("usage"))
        .filter(|value| value.is_object())
        .or_else(|| payload.get("usage").filter(|value| value.is_object()))
}

pub(crate) fn encode_event(event_type: &str, payload: &Value) -> Result<Bytes, String> {
    let data = serde_json::to_string(payload)
        .map_err(|error| format!("Responses event encoding failed: {error}"))?;
    Ok(Bytes::from(format!(
        "event: {event_type}\ndata: {data}\n\n"
    )))
}

#[cfg(test)]
mod tests {
    use super::has_real_output;
    use serde_json::json;

    #[test]
    fn pending_tool_metadata_waits_for_input_or_completion() {
        for (kind, field, value) in [
            ("function_call", "arguments", "{}"),
            ("custom_tool_call", "input", "x"),
        ] {
            let mut event = json!({"item": {
                "type": kind, "name": "lookup", "call_id": "call_1", "status": "in_progress"
            }});
            let added = "response.output_item.added";
            assert!(!has_real_output(added, &event));
            for empty in [json!(null), json!(""), json!("  ")] {
                event["item"][field] = empty;
                assert!(!has_real_output(added, &event));
            }
            event["item"][field] = json!(value);
            assert!(has_real_output(added, &event));
        }
        let done = json!({"item": {"type":"custom_tool_call", "name":"lookup",
            "call_id":"call_1", "status":"completed", "input":""}});
        assert!(has_real_output("response.output_item.done", &done));
    }

    #[test]
    fn video_stream_commits_only_an_actionable_call() {
        let mut event = json!({"item": {"type":"video_read_call", "status":"in_progress", "id":"vrc_1", "call_id":"call_1", "video_id":"demo", "execution":"client"}});
        assert!(!has_real_output("response.output_item.added", &event));
        event["item"]["status"] = json!("completed");
        assert!(has_real_output("response.output_item.done", &event));
        event["item"]["modalities"] = json!([]);
        assert!(!has_real_output("response.output_item.done", &event));
    }

    #[test]
    fn only_tiny_zero_audio_is_a_placeholder() {
        for kind in ["response.audio.delta", "response.output_audio.delta"] {
            for marker in ["", "  ", "AA==", "AA", "AAAAAAAAAAAAAAAA"] {
                assert!(!has_real_output(kind, &json!({"delta": marker})));
            }
            for output in ["AQIDBA==", "AAAAAAAAAAAAAAAAAAAAAA=="] {
                assert!(has_real_output(kind, &json!({"delta": output})));
            }
        }
        assert!(has_real_output(
            "response.output_text.delta",
            &json!({"delta": "AAAAAAAAAAAAAAAA"})
        ));
    }
}
