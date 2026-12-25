//! Diagnostic facts only; no synchronous I/O and no routing decisions.
use axum::body::{Body, Bytes, HttpBody};
use axum::http::{HeaderMap, Response};
use http_body::{Frame, SizeHint};
use serde_json::{json, Value};
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub(crate) fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

// Reuse existing bounded structured events, copying only diagnostic metadata.
// Never export role, headers, payloads, prompts, raw response bodies or secrets.
pub(crate) fn record_log(log: &Value) {
    let stage = log
        .get("event_type")
        .or_else(|| log.get("event"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !matches!(
        stage,
        "routing_attempt"
            | "upstream_attempt"
            | "rust_request_spool"
            | "responses_missing_item_repair"
            | "tool_schema_repair"
            | "upstream_400_retry"
            | "upstream_413_failover"
    ) {
        return;
    }
    let request = log
        .get("request_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if request.is_empty() {
        return;
    }
    let mut detail = json!({});
    for name in [
        "attempt_index",
        "attempt_outcome",
        "attempt_status_code",
        "routing_status_code",
        "semantic_status_code",
        "upstream_400_retry_limit",
        "upstream_400_retry_used",
        "skip_reason",
        "phase",
        "cache_guard_action",
        "cache_prefix_hmac",
        "cache_breakpoint",
        "cache_ttl_seconds",
        "cache_rewrite_count",
        "cache_baseline_tokens",
        "cache_evidence_request_id",
        "cache_avoid_remaining_seconds",
        "cache_observed_read_tokens",
        "cache_observed_write_tokens",
        "status_origin",
        "error_sha256",
        "stream_error_code",
        "failure_reason",
        "terminal_kind",
        "response_completed",
        "first_output_ms",
        "response_created_ms",
        "first_text_ms",
        "duration_ms",
        "body_bytes",
        "resource_wait_ms",
        "failure_resource",
        "original_attempt_id",
        "tool_schema_repaired",
        "tool_schema_repaired_count",
        "tool_schema_removed_required_count",
        "tool_schema_repair_mode",
        "tool_pairs_converted",
        "reasoning_items_converted",
        "heartbeat_items_converted",
        "error",
    ] {
        if let Some(value) = log.get(name).filter(|v| !v.is_null()) {
            detail[name] = value.clone();
        }
    }
    emit(
        json!({"request_id":request,"trace_id":log.get("trace_id"),"attempt_id":log.get("attempt_id"),"provider":log.get("provider"),"model":log.get("model"),"upstream_model":log.get("actual_model"),"endpoint":log.get("path"),"stream":log.get("streaming"),"stage":stage,"trace_detail":detail}),
    );
}

pub(crate) fn log(event: Value) {
    record_log(&event);
    eprintln!("{event}");
}

pub(crate) fn emit(mut value: Value) {
    if let Some(writer) = crate::storage::facts::global() {
        value["schema"] = json!(1);
        value["kind"] = json!("trace");
        value["event_id"] = json!(crate::storage::facts::new_event_id("trace"));
        value["instance_id"] = json!(crate::storage::facts::instance_id());
        value["at_ms"] = json!(now_ms());
        writer.enqueue(value);
    }
}

// Upstream errors can echo credentials, URLs and caller input. Export only
// recognized status codes and gateway-owned diagnostic text to the console.
pub(crate) fn error_fields(body: &[u8]) -> Value {
    let Ok(root) = serde_json::from_slice::<Value>(body) else {
        return json!({});
    };
    let error = root
        .pointer("/response/error")
        .or_else(|| root.pointer("/interaction/error"))
        .or_else(|| root.get("error"))
        .unwrap_or(&root);
    let code = error.get("code").and_then(Value::as_str);
    let status = error.get("status").and_then(Value::as_str);
    let mut detail = json!({});
    match code {
        Some(
            code @ ("INSUFFICIENT_BALANCE"
            | "gemini_tool_history"
            | "gemini_part"
            | "upstream_redirect"
            | "upstream_invalid_request"
            | "upstream_authentication_failed"
            | "upstream_billing_error"
            | "upstream_not_found"
            | "upstream_timeout"
            | "upstream_rate_limited"
            | "upstream_unavailable"
            | "upstream_error"),
        ) => {
            detail["error_code"] = json!(code);
        }
        _ => {
            if let Some(
                status @ ("INVALID_ARGUMENT"
                | "FAILED_PRECONDITION"
                | "UNAUTHENTICATED"
                | "PERMISSION_DENIED"
                | "NOT_FOUND"
                | "RESOURCE_EXHAUSTED"
                | "DEADLINE_EXCEEDED"
                | "INTERNAL"
                | "UNAVAILABLE"),
            ) = status
            {
                detail["error_code"] = json!(status);
            }
        }
    }
    let reason = [code, error.get("type").and_then(Value::as_str), status]
        .into_iter()
        .flatten()
        .find_map(|value| match value {
            "content_policy_violation"
            | "content_filter"
            | "PROHIBITED_CONTENT"
            | "SAFETY"
            | "BLOCKLIST" => Some("上游内容策略拦截"),
            "context_length_exceeded" | "string_above_max_length" => {
                Some("请求超出上游上下文或字段长度限制")
            }
            "INSUFFICIENT_BALANCE" | "insufficient_balance" => Some("账号余额不足"),
            "insufficient_quota" | "billing_hard_limit_reached" => Some("上游额度已用尽"),
            "rate_limit_exceeded" | "rate_limit_error" => Some("上游限流"),
            "model_not_found" | "model_not_supported" | "unsupported_model" => {
                Some("上游模型不存在或当前渠道不支持")
            }
            "unsupported_parameter" => Some("上游不支持请求中的参数"),
            "invalid_type" => Some("请求字段类型不符合上游要求"),
            "invalid_api_key" | "incorrect_api_key_provided" | "API_KEY_INVALID" => {
                Some("上游密钥无效")
            }
            _ => None,
        })
        .or_else(|| upstream_message_reason(error.get("message")?.as_str()?));
    if let Some(reason) = reason {
        detail["error_message"] = json!(reason);
    }
    detail
}

fn upstream_message_reason(message: &str) -> Option<&'static str> {
    let message = message.trim();
    // Match the provider's diagnostic prefix. Any suffix stays private.
    [
        ("Request blocked by upstream content policy", "上游内容策略拦截"),
        ("Request blocked by content policy", "上游内容策略拦截"),
        (
            "The response was filtered due to the prompt triggering Azure OpenAI's content management policy.",
            "上游内容策略拦截",
        ),
        ("This model's maximum context length is", "请求超出上游上下文或字段长度限制"),
        ("Insufficient account balance", "账号余额不足"),
        ("API key not valid", "上游密钥无效"),
        ("API key expired", "上游密钥已过期"),
        ("User location is not supported for the API use.", "上游不支持当前地区"),
    ]
    .into_iter()
    .find_map(|(prefix, reason)| {
        message
            .get(..prefix.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
            .then_some(reason)
    })
}

pub(crate) struct RequestTrace {
    request_id: String,
    trace_id: String,
    endpoint: String,
    key_id: String,
    started: Instant,
    status: u16,
    done: bool,
}

impl RequestTrace {
    pub(crate) fn new(request_id: String, headers: &HeaderMap, endpoint: &str) -> Self {
        let key = crate::routing::access::extract_api_key(headers).unwrap_or_default();
        let trace_id = crate::upstream::generic::trace_id(headers, &request_id);
        let trace = Self {
            request_id,
            trace_id,
            endpoint: endpoint.to_owned(),
            key_id: if key.is_empty() {
                String::new()
            } else {
                crate::routing::catalog::key_id(&key)
            },
            started: Instant::now(),
            status: 0,
            done: false,
        };
        trace.record("request_received", json!({}));
        trace
    }
    fn record(&self, stage: &str, detail: Value) {
        emit(
            json!({"request_id":self.request_id,"trace_id":self.trace_id,"endpoint":self.endpoint,"key_id":self.key_id,"stage":stage,"status":self.status,"duration_ms":self.started.elapsed().as_secs_f64()*1000.,"trace_detail":detail}),
        );
    }
    pub(crate) fn response(mut self, response: Response<Body>) -> Response<Body> {
        self.status = response.status().as_u16();
        let detail = if response
            .headers()
            .get("x-uni-api-status-origin")
            .is_some_and(|v| v == "rust_local_admission")
        {
            json!({"error_code":"local_overload","status_origin":"rust_local_admission"})
        } else {
            json!({})
        };
        self.record("response_headers", detail);
        let (parts, inner) = response.into_parts();
        if inner.is_end_stream() {
            self.finish("response_body_finished");
        }
        Response::from_parts(
            parts,
            Body::new(ObservedBody {
                inner,
                trace: self,
                error_body: Vec::new(),
            }),
        )
    }
    fn finish(&mut self, stage: &str) {
        if !self.done {
            self.done = true;
            self.record(stage, json!({}));
        }
    }
}
impl Drop for RequestTrace {
    fn drop(&mut self) {
        self.finish("downstream_closed");
    }
}

struct ObservedBody {
    inner: Body,
    trace: RequestTrace,
    error_body: Vec<u8>,
}
impl HttpBody for ObservedBody {
    type Data = Bytes;
    type Error = axum::Error;
    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        let result = Pin::new(&mut self.inner).poll_frame(cx);
        if self.trace.status >= 400 && !self.trace.done {
            if let Poll::Ready(Some(Ok(frame))) = &result {
                if let Some(data) = frame.data_ref() {
                    let remaining = 4096usize.saturating_sub(self.error_body.len());
                    self.error_body
                        .extend_from_slice(&data[..data.len().min(remaining)]);
                }
            }
            if matches!(&result, Poll::Ready(None))
                || (matches!(&result, Poll::Ready(Some(_))) && self.inner.is_end_stream())
            {
                let detail = error_fields(&self.error_body);
                if detail.as_object().is_some_and(|v| !v.is_empty()) {
                    self.trace.record("gateway_error", detail);
                }
            }
        }
        match &result {
            Poll::Ready(None) => self.trace.finish("response_body_finished"),
            Poll::Ready(Some(Err(_))) => self.trace.finish("response_body_error"),
            Poll::Ready(Some(Ok(_))) if self.inner.is_end_stream() => {
                self.trace.finish("response_body_finished")
            }
            _ => {}
        }
        result
    }
    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn errors_exclude_body_fields_and_credentials() {
        let error = error_fields(br#"{"error":{"code":"INSUFFICIENT_BALANCE","message":"Insufficient account balance secret-value sk-secret https://test/?token=secret Bearer opaque-secret"},"input":"private prompt","api_key":"secret-value"}"#);
        let text = error.to_string();
        assert_eq!(
            error,
            json!({"error_code":"INSUFFICIENT_BALANCE","error_message":"账号余额不足"})
        );
        for forbidden in [
            "private prompt",
            "secret-value",
            "sk-secret",
            "https://",
            "opaque-secret",
        ] {
            assert!(!text.contains(forbidden));
        }
        assert!(error_fields(b"not json with secrets")
            .as_object()
            .unwrap()
            .is_empty());
    }

    #[test]
    fn gemini_numeric_error_has_a_safe_admin_reason() {
        let body = br#"{"error":{"code":400,"status":"INVALID_ARGUMENT","message":"Request blocked by upstream content policy"},"request_id":"private"}"#;
        assert_eq!(
            error_fields(body),
            json!({"error_code":"INVALID_ARGUMENT","error_message":"上游内容策略拦截"})
        );
        let unknown = br#"{"error":{"code":400,"status":"INVALID_ARGUMENT","message":"Echoed input: Request blocked by upstream content policy sk-private"}}"#;
        assert_eq!(
            error_fields(unknown),
            json!({"error_code":"INVALID_ARGUMENT"})
        );
    }

    #[test]
    fn structured_reasons_never_export_upstream_message_or_param() {
        let body = br#"{"response":{"error":{"code":"context_length_exceeded","param":"private","message":"private"}}}"#;
        assert_eq!(
            error_fields(body),
            json!({"error_message":"请求超出上游上下文或字段长度限制"})
        );
        let unknown = br#"{"error":{"code":"private","type":"private","status":"private","message":"private"}}"#;
        assert_eq!(error_fields(unknown), json!({}));
    }
    #[tokio::test]
    async fn body_observation_preserves_bytes_status_and_headers() {
        let trace = RequestTrace::new("fixture".into(), &HeaderMap::new(), "/v1/responses");
        let response = Response::builder()
            .status(403)
            .header("x-test", "yes")
            .body(Body::from("unchanged"))
            .unwrap();
        let observed = trace.response(response);
        assert_eq!(observed.status(), 403);
        assert_eq!(observed.headers()["x-test"], "yes");
        assert_eq!(
            axum::body::to_bytes(observed.into_body(), 100)
                .await
                .unwrap(),
            "unchanged"
        );
    }

    #[tokio::test]
    async fn body_observation_preserves_trailers() {
        struct Frames(std::collections::VecDeque<Frame<Bytes>>);
        impl HttpBody for Frames {
            type Data = Bytes;
            type Error = std::convert::Infallible;
            fn poll_frame(
                mut self: Pin<&mut Self>,
                _: &mut Context<'_>,
            ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
                Poll::Ready(self.0.pop_front().map(Ok))
            }
            fn is_end_stream(&self) -> bool {
                self.0.is_empty()
            }
        }
        let mut trailers = HeaderMap::new();
        trailers.insert("x-checksum", "verified".parse().unwrap());
        let frames = Frames(std::collections::VecDeque::from([
            Frame::data(Bytes::from_static(b"bytes")),
            Frame::trailers(trailers),
        ]));
        let trace = RequestTrace::new("trailers".into(), &HeaderMap::new(), "/v1/responses");
        let mut body = trace.response(Response::new(Body::new(frames))).into_body();
        let first = futures_util::future::poll_fn(|cx| Pin::new(&mut body).poll_frame(cx))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first.data_ref().unwrap(), "bytes");
        let last = futures_util::future::poll_fn(|cx| Pin::new(&mut body).poll_frame(cx))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(last.trailers_ref().unwrap()["x-checksum"], "verified");
        assert!(body.is_end_stream());
    }
}
