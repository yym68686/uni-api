use serde_json::{json, Value};

pub(crate) const MISSING: &str = "search_grounding_missing";
pub(crate) const UNSUPPORTED: &str = "search_grounding_unsupported";

pub(crate) fn retryable(reason: &str) -> bool {
    reason == MISSING || reason.starts_with(UNSUPPORTED)
}

pub(crate) fn requested(uri: &axum::http::Uri) -> bool {
    super::route(uri.path().trim_end_matches('/'))
        .is_some_and(|(_, action)| action == "generateContent")
        && crate::upstream::generic::query_value(uri, "requireGrounding").as_deref() == Some("true")
}

pub(crate) fn chat_requested(path: &str, model: &str, payload: Option<&Value>) -> bool {
    path == "/v1/chat/completions"
        && model.to_ascii_lowercase().starts_with("gemini-")
        && payload.is_some_and(|request| !request["web_search_options"].is_null())
}

pub(crate) fn validate_chat(payload: &Value) -> bool {
    payload["web_search_options"].is_object()
        && ["tools", "functions"].iter().all(|field| {
            payload[field].is_null() || payload[field].as_array().is_some_and(Vec::is_empty)
        })
        && payload["n"].as_u64().is_none_or(|n| n == 1)
}

pub(crate) fn search_only(payload: &Value) -> bool {
    payload["tools"].as_array().is_some_and(|tools| {
        matches!(tools.as_slice(), [tool] if tool.as_object().is_some_and(|fields| {
            fields.len() == 1 && fields.iter().any(|(key, value)| {
                matches!(key.as_str(), "googleSearch" | "google_search") && value.is_object()
            })
        }))
    })
}

/// Relays can return Gemini-shaped grounding with direct source URLs and
/// without Google's optional Search Entry Point or citation spans.
pub(crate) fn has_result(payload: &Value) -> bool {
    payload["candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .any(|candidate| has_text(candidate) && sources(candidate).next().is_some())
}

fn has_text(candidate: &Value) -> bool {
    candidate["content"]["parts"]
        .as_array()
        .into_iter()
        .flatten()
        .any(|part| {
            part["thought"] != true
                && part["text"]
                    .as_str()
                    .is_some_and(|text| !text.trim().is_empty())
        })
}

fn sources(candidate: &Value) -> impl Iterator<Item = (&str, &str)> {
    ["groundingMetadata", "grounding_metadata"]
        .into_iter()
        .flat_map(move |metadata| {
            ["groundingChunks", "grounding_chunks"]
                .into_iter()
                .flat_map(move |chunks| {
                    candidate[metadata][chunks].as_array().into_iter().flatten()
                })
        })
        .filter_map(|chunk| {
            let uri = chunk["web"]["uri"].as_str()?;
            let url = url::Url::parse(uri).ok()?;
            (matches!(url.scheme(), "https" | "http")
                && url.host_str().is_some()
                && url.username().is_empty()
                && url.password().is_none())
            .then_some((uri, chunk["web"]["title"].as_str().unwrap_or(uri)))
        })
}

// Some relays only return answer-level sources. Use the full answer span
// for those sources, without claiming an individual sentence is supported.
pub(crate) fn chat_annotations(candidate: &Value, text: &str) -> Vec<Value> {
    let length = text.chars().count();
    let mut seen = std::collections::HashSet::new();
    sources(candidate)
        .filter(|(url, _)| seen.insert(*url))
        .map(|(url, title)| {
            json!({"type":"url_citation","url_citation":{
                "url":url,"title":title,"start_index":0,"end_index":length
            }})
        })
        .collect()
}

pub(crate) fn rejected(status: u16, detail: &str) -> bool {
    if !matches!(status, 400 | 422) {
        return false;
    }
    let Ok(body) = serde_json::from_str::<Value>(detail) else {
        return false;
    };
    let message = body
        .pointer("/error/message")
        .or_else(|| body.get("message"));
    let Some(message) = message.and_then(Value::as_str) else {
        return false;
    };
    let message = message.to_ascii_lowercase();
    (message.contains("googlesearch")
        || message.contains("google_search")
        || message.contains("google search"))
        && [
            "unsupported",
            "not supported",
            "unknown field",
            "unknown name",
            "cannot find field",
        ]
        .iter()
        .any(|marker| message.contains(marker))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn accepts_direct_compatibility_sources_and_rejects_text_or_thoughts_alone() {
        let mut candidate = json!({
            "content":{"parts":[{"text":"Summary"}]},
            "grounding_metadata":{"grounding_chunks":[{"web":{"uri":"https://example.org/news"}}]}
        });
        assert!(has_result(&json!({"candidates":[candidate.clone()]})));
        candidate["content"]["parts"][0]["thought"] = json!(true);
        assert!(!has_result(&json!({"candidates":[candidate.clone()]})));
        candidate["content"]["parts"][0]["thought"] = json!(false);
        candidate["grounding_metadata"]["grounding_chunks"][0]["web"]["uri"] =
            json!("javascript:alert(1)");
        assert!(!has_result(&json!({"candidates":[candidate]})));
        assert!(!has_result(
            &json!({"candidates":[{"content":{"parts":[{"text":"https://example.org"}]}}]})
        ));
    }
}
