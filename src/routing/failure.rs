use crate::config::snapshot::Provider;
use crate::routing::types::ProviderFailurePolicy;
use serde_json::Value;

pub(crate) fn remap_provider_status(status: u16, detail: &str) -> u16 {
    if matches!(status, 400 | 413) {
        return status;
    }
    if model_input_too_large(detail) {
        return 413;
    }
    if detail.contains("'reason': 'API_KEY_INVALID'")
        || detail.contains("API key not valid")
        || detail.contains("API key expired")
    {
        return 401;
    }
    if detail.contains("User location is not supported for the API use.") {
        return 403;
    }
    if is_provider_model_unavailable(status, detail) {
        return 503;
    }
    if detail.contains("<center><h1>400 Bad Request</h1></center>")
        || detail.contains("Provider API error: bad response status code 400")
    {
        return 502;
    }
    if detail.contains(
        "The response was filtered due to the prompt triggering Azure OpenAI's content management policy.",
    ) {
        return 403;
    }
    if detail.contains("<head><title>413 Request Entity Too Large</title></head>") {
        return 429;
    }
    status
}

fn model_input_too_large(detail: &str) -> bool {
    let lower = detail.to_ascii_lowercase();
    [
        "string_above_max_length",
        "must be less than max_seq_len",
        "please reduce the length of the messages or completion",
        "request contains text fields that are too large.",
        "please reduce the length of either one, or use the",
        "exceeds the maximum number of tokens allowed",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
}

pub(crate) fn is_model_size_rejection(detail: &str) -> bool {
    model_input_too_large(detail)
        || [
            "context_length_exceeded",
            "maximum context length",
            "context window exceeded",
        ]
        .iter()
        .any(|marker| detail.to_ascii_lowercase().contains(marker))
}

pub(crate) fn classify_provider_failure(
    original_status: u16,
    detail: &str,
    _provider: Option<&Provider>,
    _endpoint: &str,
    auto_retry: bool,
    _upstream_model: Option<&str>,
) -> ProviderFailurePolicy {
    if original_status == 400 {
        return ProviderFailurePolicy {
            status: 400,
            retryable: false,
            request_scoped: true,
            provider_model_unavailable: false,
        };
    }
    let provider_model_unavailable = is_provider_model_unavailable(original_status, detail);
    let status = remap_provider_status(original_status, detail);
    let missing_persisted_item = status == 404 && is_missing_persisted_item_error(detail);
    let request_scoped = status == 413 || missing_persisted_item;
    ProviderFailurePolicy {
        status,
        retryable: auto_retry && !request_scoped,
        request_scoped,
        provider_model_unavailable,
    }
}

pub(crate) fn is_provider_model_unavailable(status: u16, detail: &str) -> bool {
    if status != 404 {
        return false;
    }

    const CODES: &[&str] = &[
        "model_not_found",
        "model_not_supported",
        "model_unsupported",
        "unknown_provider",
        "unsupported_model",
    ];
    const MARKERS: &[&str] = &[
        "unknown provider for model",
        "no provider found for model",
        "no provider available for model",
        "model is not supported by this provider",
    ];

    let mut candidate = detail.to_owned();
    for _ in 0..3 {
        let parsed = serde_json::from_str::<Value>(&candidate).ok();
        let (code, message) = if let Some(payload) = parsed.as_ref() {
            let error = payload
                .get("error")
                .filter(|value| value.is_object())
                .or_else(|| payload.get("detail").filter(|value| value.is_object()));
            (
                error
                    .and_then(|value| value.get("code"))
                    .and_then(Value::as_str),
                error
                    .and_then(|value| value.get("message"))
                    .and_then(Value::as_str),
            )
        } else {
            (None, Some(candidate.as_str()))
        };

        if code.is_some_and(|value| CODES.contains(&value.trim().to_ascii_lowercase().as_str())) {
            return true;
        }
        if message.is_some_and(|value| {
            let lower = value.to_ascii_lowercase();
            // Some providers report model availability as invalid_request_error
            // without a model-specific code. Match the whole message so echoed
            // input in an ordinary validation error does not trigger failover.
            lower.trim() == "this model is not available."
                || MARKERS.iter().any(|marker| lower.contains(marker))
        }) {
            return true;
        }

        let Some(nested) = message.filter(|value| value.trim_start().starts_with('{')) else {
            break;
        };
        candidate = nested.to_owned();
    }
    false
}

pub(crate) fn is_generic_upstream_error(error: &Value) -> bool {
    let matches = |field: &str, expected: &str| {
        error
            .get(field)
            .and_then(Value::as_str)
            .is_some_and(|value| value.trim().eq_ignore_ascii_case(expected))
    };
    // This relay's generic failure uses an empty param, not a field name.
    // Require both upstream_error markers; a Chinese validation message alone
    // must not turn a client error into provider failover.
    if matches("message", "上游错误") {
        return matches("type", "upstream_error")
            && matches("code", "upstream_error")
            && error
                .get("param")
                .is_none_or(|value| value.is_null() || value.as_str() == Some(""));
    }
    // Gateways sometimes replace all three fields with "upstream_error".
    // Only recognize the complete generic envelope; specific validation codes,
    // parameters and text echoed from input must keep their client-error policy.
    matches("type", "upstream_error")
        && (matches("message", "Upstream request failed") || matches("message", "upstream_error"))
        && (error.get("code").is_none_or(Value::is_null) || matches("code", "upstream_error"))
        && error.get("param").is_none_or(Value::is_null)
}

pub(crate) fn is_missing_persisted_item_error(detail: &str) -> bool {
    let lower = detail.to_ascii_lowercase();
    lower.contains("invalid_request_error")
        && lower.contains("item with id")
        && lower.contains("not found")
        && lower.contains("items are not persisted when")
        && lower.contains("store")
}

// Only remove bounded, recognizable relay decorations, never match a
// permission denial merely because arbitrary prose contains an endpoint.
fn denial_text(message: &str) -> &str {
    let message = message.trim().trim_end_matches(['.', '。']);
    let text = message
        .split_once(" (request id: ")
        .filter(|(_, suffix)| {
            suffix.ends_with(')')
                && suffix.len() <= 160
                && !suffix[..suffix.len() - 1].contains(['(', ')'])
        })
        .map_or(message, |(text, _)| text);
    text.trim().trim_end_matches(['.', '。'])
}

/// A sub2api group can allow Responses but forbid Messages for the same key.
/// Generic account, policy and quota errors still use the shared failure path.
pub(crate) fn messages_dispatch_denied(endpoint: &str, status: u16, detail: &str) -> bool {
    if status != 403 || endpoint.trim_end_matches('/') != "/v1/messages" {
        return false;
    }
    let Ok(payload) = serde_json::from_str::<Value>(detail) else {
        return false;
    };
    let error = payload
        .get("error")
        .or_else(|| payload.get("detail"))
        .unwrap_or(&payload);
    error["type"] == "permission_error"
        && error["message"].as_str().is_some_and(|message| {
            denial_text(message)
                .eq_ignore_ascii_case("This group does not allow /v1/messages dispatch")
        })
}

/// New API can report an unsupported search endpoint as an HTTP 500 with
/// `invalid_request`. Neither that status nor that code alone is conclusive.
pub(crate) fn unsupported_alpha_search(status: u16, detail: &str) -> bool {
    if !matches!(status, 403 | 404 | 405 | 500 | 501 | 502) {
        return false;
    }
    let parsed = serde_json::from_str::<Value>(detail).ok();
    let message = if let Some(payload) = parsed.as_ref() {
        let error = payload.get("error").unwrap_or(payload);
        let code = error
            .get("code")
            .and_then(Value::as_str)
            .unwrap_or_default();
        match code {
            "unsupported_endpoint" | "endpoint_not_supported" => return true,
            "" | "invalid_request" | "invalid_request_error" | "upstream_error" => (),
            _ => return false,
        }
        error
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or_default()
    } else {
        detail
    };
    let message = denial_text(message);
    message.eq_ignore_ascii_case("channel does not support /v1/alpha/search")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_dispatch_requires_specific_permission_denial() {
        let body = r#"{"error":{"message":"This group does not allow /v1/messages dispatch","type":"permission_error"},"type":"error"}"#;
        assert!(messages_dispatch_denied("/v1/messages", 403, body));
        assert!(!messages_dispatch_denied("/v1/responses", 403, body));
        assert!(!messages_dispatch_denied("/v1/messages", 401, body));
        for other in [
            body.replace("permission_error", "authentication_error"),
            body.replace("dispatch", "dispatch due to lack of funds"),
            body.replace("messages", "responses"),
            "permission_error".into(),
        ] {
            assert!(!messages_dispatch_denied("/v1/messages", 403, &other));
        }
    }

    #[test]
    fn search_requires_an_explicit_endpoint_error() {
        let message = "channel does not support /v1/alpha/search";
        assert!(unsupported_alpha_search(500, message));
        assert!(unsupported_alpha_search(
            405,
            r#"{"error":{"code":"unsupported_endpoint"}}"#
        ));
        assert!(unsupported_alpha_search(403, message));
        for status in [400, 401, 402, 413, 429, 504] {
            assert!(!unsupported_alpha_search(status, message));
        }
        for text in [
            "channel does not support /v1/alpha/search/other",
            "channel does not support /v1/responses",
            "channel does not support this model",
            "invalid input: channel does not support /v1/alpha/search",
            r#"{"error":{"code":"invalid_request","message":"invalid search query"}}"#,
            r#"{"error":{"code":"model_not_found","message":"channel does not support /v1/alpha/search"}}"#,
            r#"{"error":{"code":"insufficient_quota","message":"channel does not support /v1/alpha/search"}}"#,
        ] {
            assert!(!unsupported_alpha_search(500, text), "{text}");
        }
    }
}
