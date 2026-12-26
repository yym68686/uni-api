//! Routing health is independent of whether a failed attempt can be retried.
//! Only the gateway can supply local failure tags. Never take one from a relay.
use super::failure::{
    is_missing_persisted_item_error, is_model_size_rejection, messages_dispatch_denied,
    unsupported_alpha_search,
};
use serde_json::Value;

pub(crate) const LOCAL_BODY_LIMIT: &str = "upstream_body_buffer_limit";
pub(crate) const LOCAL_COLLECT_LIMIT: &str = "responses_collection_byte_limit";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fault {
    Request,
    Endpoint,
    Key,
    Quota,
    Rate,
    Model,
    Service,
}

impl Fault {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Request => "request",
            Self::Endpoint => "endpoint_unavailable",
            Self::Key => "credential_rejected",
            Self::Quota => "quota_exhausted",
            Self::Rate => "rate_limited",
            Self::Model => "model_unavailable",
            Self::Service => "service_failure",
        }
    }
    pub(crate) fn credential(self) -> bool {
        matches!(self, Self::Key | Self::Quota | Self::Rate)
    }
}

pub(crate) fn local(reason: &str) -> bool {
    crate::protocols::responses::is_precommit_limit(Some(reason))
        || reason.starts_with("compaction_")
        || matches!(
            reason,
            LOCAL_BODY_LIMIT
                | LOCAL_COLLECT_LIMIT
                | crate::protocols::responses::STREAM_EVENT_LIMIT
                | crate::protocols::responses::STREAM_RESOURCE
                | "local_collection_after_output"
                | "gateway_prepare_failed"
                | "downstream_disconnected"
                | crate::protocols::responses::processor::EMPTY_ACCESS_PROGRAMS
                | crate::protocols::chat::MISSING_TOOL_CALL
                | crate::protocols::chat::UNDECLARED_TOOL_CALL
                | crate::protocols::messages::MODEL_REFUSAL
        )
}

fn error_object(v: &Value) -> &Value {
    v.pointer("/response/error")
        .filter(|e| !e.is_null())
        .or_else(|| v.get("error").filter(|e| !e.is_null()))
        .or_else(|| v.get("detail").filter(|d| d.is_object()))
        .unwrap_or(v)
}

// Protocol adapters carry bounded gateway reasons alongside the original
// human-readable message. No upstream text can supply one of these tags.
const SEMANTIC_EVIDENCE: &[(Fault, &str)] = &[
    (Fault::Request, "semantic_request_rejected"),
    (Fault::Endpoint, "semantic_endpoint_rejected"),
    (Fault::Key, "semantic_key_rejected"),
    (Fault::Rate, "semantic_rate_limited"),
    (Fault::Quota, "semantic_quota_exhausted"),
    (Fault::Model, "semantic_model_unavailable"),
];

pub(crate) fn semantic_fault(reason: &str) -> Option<Fault> {
    SEMANTIC_EVIDENCE
        .iter()
        .find(|(_, r)| *r == reason)
        .map(|(fault, _)| *fault)
}

pub(crate) fn semantic_reason(
    payload: &Value,
    status: u16,
    message: &str,
    default: &'static str,
) -> &'static str {
    if status == 400 || payload.is_null() {
        return default;
    }
    let class = classify_error("", status, message, false, error_object(payload));
    if class == classify("", status, message, false, "") {
        return default;
    }
    SEMANTIC_EVIDENCE
        .iter()
        .find(|(f, _)| *f == class)
        .map_or(default, |(_, r)| *r)
}

pub(crate) fn classify(
    endpoint: &str,
    status: u16,
    detail: &str,
    model_missing: bool,
    reason: &str,
) -> Fault {
    if local(reason) || status < 400 || matches!(status, 400 | 413 | 499) {
        return Fault::Request;
    }
    if let Some(f) = semantic_fault(reason) {
        return f;
    }
    let parsed = serde_json::from_str::<Value>(detail).ok();
    let err = parsed.as_ref().map(error_object).unwrap_or(&Value::Null);
    classify_error(endpoint, status, detail, model_missing, err)
}

fn classify_error(
    endpoint: &str,
    status: u16,
    detail: &str,
    model_missing: bool,
    err: &Value,
) -> Fault {
    use Fault::*;
    let has = |choices: &[&str]| {
        ["code", "type", "status"]
            .iter()
            .filter_map(|k| err[*k].as_str())
            .any(|s| choices.iter().any(|c| c.eq_ignore_ascii_case(s.trim())))
    };
    let message = err["message"]
        .as_str()
        .or_else(|| err.as_str())
        .unwrap_or(detail)
        .trim();
    let lower = message.to_ascii_lowercase();
    // Explicit billing and authentication evidence takes priority over a
    // generic permission_error or an endpoint name in a billing message.
    if status == 402
        || has(&[
            "insufficient_quota",
            "billing_hard_limit_reached",
            "insufficient_balance",
            "billing_error",
        ])
        || [
            "insufficient account balance",
            "insufficient balance",
            "insufficient_quota",
            "billing_hard_limit_reached",
            "you exceeded your current quota",
        ]
        .iter()
        .any(|m| lower.starts_with(m))
    {
        return Quota;
    }
    if status == 401
        || has(&[
            "authentication_error",
            "invalid_api_key",
            "api_key_invalid",
            "incorrect_api_key_provided",
            "account_deactivated",
            "account_disabled",
            "account_suspended",
            "deactivated_workspace",
            "user_deactivated",
            "user_suspended",
            "unauthenticated",
        ])
    {
        return Key;
    }
    if model_missing
        || has(&[
            "model_not_found",
            "model_not_supported",
            "model_unsupported",
            "unsupported_model",
            "unknown_provider",
        ])
    {
        return Model;
    }
    let endpoint = endpoint.trim_end_matches('/');
    if messages_dispatch_denied(endpoint, status, detail)
        || (endpoint == crate::providers::request::ALPHA_SEARCH_ENDPOINT
            && unsupported_alpha_search(status, detail))
        || matches!(status, 405 | 501)
        || has(&[
            "unsupported_endpoint",
            "endpoint_not_supported",
            "method_not_allowed",
        ])
    {
        return Endpoint;
    }
    if matches!(status, 409 | 422)
        || is_missing_persisted_item_error(detail)
        || has(&[
            "invalid_request_error",
            "invalid_argument",
            "invalid_type",
            "unsupported_parameter",
            "invalid_parameter",
            "context_length_exceeded",
            "string_above_max_length",
            "content_policy_violation",
            "content_filter",
            "prohibited_content",
            "safety",
            "blocklist",
            "previous_response_not_found",
            "response_not_found",
            "item_not_found",
            "file_not_found",
            "invalid_encrypted_content",
            "invalid_prompt",
            "permission_denied_for_prompt",
            "unsupported_audio",
            "unsupported_input_audio",
            "unsupported_modality",
        ])
        || is_model_size_rejection(message)
        || [
            "request blocked by content policy",
            "request blocked by upstream content policy",
            "the response was filtered due to the prompt triggering",
            "previous response with id",
            "previous response not found",
            "no response found with id",
            "item with id",
        ]
        .iter()
        .any(|p| lower.starts_with(p))
    {
        return Request;
    }
    if status == 429
        || has(&[
            "rate_limit_exceeded",
            "rate_limit_error",
            "quota_exceeded",
            "resource_exhausted",
        ])
    {
        return Rate;
    }
    // A bare denial does not prove an outage on a sibling interface.
    if matches!(status, 403 | 404 | 410) {
        return Endpoint;
    }
    if status < 500 && status != 408 {
        return Request;
    }
    Service
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn billing_and_policy_have_distinct_scope_even_on_the_same_endpoint() {
        for (status, code, expected) in [
            (403, "INSUFFICIENT_BALANCE", Fault::Quota),
            (403, "account_disabled", Fault::Key),
            (403, "content_policy_violation", Fault::Request),
            (403, "permission_error", Fault::Endpoint),
            (404, "item_not_found", Fault::Request),
            (404, "model_not_found", Fault::Model),
            (429, "rate_limit_exceeded", Fault::Rate),
            (429, "insufficient_quota", Fault::Quota),
            (503, "server_error", Fault::Service),
        ] {
            let err = json!({"error":{"type":"permission_error","code":code,"message":"denied"}});
            let detail = err.to_string();
            assert_eq!(
                classify("/v1/messages", status, &detail, false, ""),
                expected,
                "{code}"
            );
            let payload = json!({"response":err});
            let reason = semantic_reason(&payload, status, "denied", "upstream_response_failed");
            assert_eq!(
                classify("/v1/responses", status, "denied", false, reason),
                expected,
                "{code}"
            );
        }
    }

    #[test]
    fn local_tags_are_gateway_owned() {
        let detail = r#"{"failure_reason":"responses_collection_byte_limit","error":{"message":"upstream_body_buffer_limit"}}"#;
        assert_eq!(
            classify("", 502, detail, false, "protocol_error"),
            Fault::Service
        );
        for reason in [
            LOCAL_BODY_LIMIT,
            LOCAL_COLLECT_LIMIT,
            "gateway_prepare_failed",
            "compaction_invalid_output",
        ] {
            assert_eq!(classify("", 502, "", false, reason), Fault::Request);
        }
        for status in [400, 413, 499] {
            assert_eq!(
                classify("", status, "insufficient balance", true, ""),
                Fault::Request
            );
        }
    }
}
