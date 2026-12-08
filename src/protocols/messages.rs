//! Pre-commit inspection for native streaming 4nthr0p1c `/v1/messages` SSE.

use crate::observability::usage::FactUsage;
use crate::protocols::provider_stream::{next_event_boundary, PrecommitFailure, Translation};
use axum::body::Body;
use axum::http::response::Parts;
use axum::http::Response;
use bytes::Bytes;
use futures_util::{stream, StreamExt};
use serde_json::Value;
use tokio::time::Instant;

pub(crate) const MODEL_REFUSAL: &str = "model_refusal";
const MAX_PRECOMMIT_BYTES: usize = 1024 * 1024;

pub(crate) struct CapturedRefusal {
    pub(crate) parts: Parts,
    pub(crate) body: Bytes,
    pub(crate) fact_usage: FactUsage,
    pub(crate) stop_details: Option<Value>,
}

pub(crate) enum PreflightOutcome {
    Commit(Translation),
    Refusal(CapturedRefusal),
}

async fn tick(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

fn commit_translation(
    parts: Parts,
    mut retained: Vec<u8>,
    tail: Vec<u8>,
    body: axum::body::BodyDataStream,
    outcome: tokio::sync::oneshot::Receiver<crate::protocols::provider_stream::StreamOutcome>,
) -> PreflightOutcome {
    retained.extend_from_slice(&tail);
    let stream =
        stream::once(async move { Ok::<_, axum::Error>(Bytes::from(retained)) }).chain(body);
    PreflightOutcome::Commit(Translation {
        response: Response::from_parts(parts, Body::from_stream(stream)),
        outcome,
    })
}

#[derive(Default)]
struct State {
    seen_message_start: bool,
    refusal_pending: bool,
    stop_details: Option<Value>,
    fact_usage: FactUsage,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EventAction {
    Buffer,
    Commit,
    RefusalComplete,
}

impl State {
    fn observe_event(&mut self, event: &[u8]) -> Result<EventAction, PrecommitFailure> {
        let Ok(text) = std::str::from_utf8(event) else {
            return Ok(EventAction::Commit);
        };
        let mut declared_event = None;
        let mut data = String::new();
        for line in text.lines() {
            let line = line.trim_end_matches('\r');
            if line.is_empty() || line.starts_with(':') {
                continue;
            }
            if let Some(value) = line.strip_prefix("event:") {
                declared_event = Some(value.trim());
            } else if let Some(value) = line.strip_prefix("data:") {
                if !data.is_empty() {
                    data.push('\n');
                }
                data.push_str(value.trim_start());
            }
        }
        let payload = data.trim();
        if payload.is_empty() {
            return Ok(EventAction::Buffer);
        }
        let Ok(value) = serde_json::from_str::<Value>(payload) else {
            return Ok(EventAction::Commit);
        };
        self.fact_usage.merge(FactUsage::from_usage(
            value
                .get("usage")
                .or_else(|| value.pointer("/message/usage")),
        ));
        let kind = value
            .get("type")
            .and_then(Value::as_str)
            .or(declared_event)
            .unwrap_or("");
        match kind {
            "ping" => Ok(EventAction::Buffer),
            "message_start" => {
                self.seen_message_start = true;
                Ok(EventAction::Buffer)
            }
            "content_block_start" => {
                if has_block_start_output(&value) {
                    Ok(EventAction::Commit)
                } else {
                    Ok(EventAction::Buffer)
                }
            }
            "content_block_delta" => {
                if has_block_delta_output(&value) {
                    Ok(EventAction::Commit)
                } else {
                    Ok(EventAction::Buffer)
                }
            }
            "content_block_stop" => Ok(EventAction::Buffer),
            "message_delta" => match value.pointer("/delta/stop_reason").and_then(Value::as_str) {
                Some("refusal") => {
                    self.refusal_pending = true;
                    self.stop_details = value.pointer("/delta/stop_details").cloned();
                    Ok(EventAction::Buffer)
                }
                Some(_) => Ok(EventAction::Commit),
                None => Ok(EventAction::Buffer),
            },
            "message_stop" => {
                if self.refusal_pending {
                    Ok(EventAction::RefusalComplete)
                } else {
                    Ok(EventAction::Commit)
                }
            }
            _ => Ok(EventAction::Commit),
        }
    }
}

fn non_empty_str(value: Option<&Value>) -> bool {
    value.and_then(Value::as_str).is_some_and(|s| !s.is_empty())
}

fn has_block_start_output(value: &Value) -> bool {
    let Some(block) = value.get("content_block").and_then(Value::as_object) else {
        return false;
    };
    match block.get("type").and_then(Value::as_str) {
        Some("text") => non_empty_str(block.get("text")),
        Some("thinking") => non_empty_str(block.get("thinking")),
        Some("tool_use" | "server_tool_use" | "redacted_thinking") => true,
        Some(_) => true,
        None => false,
    }
}

fn has_block_delta_output(value: &Value) -> bool {
    let Some(delta) = value.get("delta").and_then(Value::as_object) else {
        return false;
    };
    match delta.get("type").and_then(Value::as_str) {
        Some("text_delta") => non_empty_str(delta.get("text")),
        Some("thinking_delta") => non_empty_str(delta.get("thinking")),
        Some("input_json_delta") => non_empty_str(delta.get("partial_json")),
        Some("signature_delta") => false,
        Some(_) => true,
        None => false,
    }
}

/// Buffer native `/v1/messages` SSE metadata until first real output or a
/// complete pre-output `stop_reason=refusal` followed by `message_stop`.
pub(crate) async fn preflight(
    translation: Translation,
    deadline: Option<Instant>,
) -> Result<PreflightOutcome, PrecommitFailure> {
    let Translation { response, outcome } = translation;
    let (parts, body) = response.into_parts();
    let mut body = body.into_data_stream();
    let mut buffer = Vec::new();
    let mut retained = Vec::new();
    let mut state = State::default();

    loop {
        while let Some((end, separator)) = next_event_boundary(&buffer) {
            let action = state.observe_event(&buffer[..end])?;
            retained.extend(buffer.drain(..end + separator));
            match action {
                EventAction::Commit => {
                    return Ok(commit_translation(parts, retained, buffer, body, outcome));
                }
                EventAction::RefusalComplete => {
                    return Ok(PreflightOutcome::Refusal(CapturedRefusal {
                        parts,
                        body: Bytes::from(retained),
                        fact_usage: state.fact_usage,
                        stop_details: state.stop_details,
                    }));
                }
                EventAction::Buffer => {
                    if retained.len() > MAX_PRECOMMIT_BYTES {
                        if state.seen_message_start && !state.refusal_pending {
                            return Ok(commit_translation(parts, retained, buffer, body, outcome));
                        }
                        return Err(protocol_failure(
                            "Messages metadata exceeded 1 MiB before output or message_stop",
                        ));
                    }
                }
            }
        }
        if buffer.len().saturating_add(retained.len()) > MAX_PRECOMMIT_BYTES {
            if state.seen_message_start && !state.refusal_pending {
                return Ok(commit_translation(parts, retained, buffer, body, outcome));
            }
            return Err(protocol_failure(
                "Messages SSE frame exceeded 1 MiB before output or message_stop",
            ));
        }
        let next = tokio::select! {
            biased;
            () = tick(deadline) => {
                if state.seen_message_start && !state.refusal_pending {
                    return Ok(commit_translation(parts, retained, buffer, body, outcome));
                }
                return Err(PrecommitFailure {
                    failure_reason: Some("transport_error"),
                    status_code: 504,
                    detail: "Upstream messages first output timed out".into(),
                });
            }
            chunk = body.next() => chunk,
        };
        match next {
            Some(Ok(bytes)) => buffer.extend_from_slice(&bytes),
            Some(Err(error)) => {
                return Err(PrecommitFailure {
                    failure_reason: Some("transport_error"),
                    status_code: 502,
                    detail: format!("Upstream messages stream failed before commit: {error}"),
                });
            }
            None => {
                if !buffer.is_empty() {
                    let action = state.observe_event(&buffer)?;
                    retained.extend_from_slice(&buffer);
                    buffer.clear();
                    if action == EventAction::RefusalComplete {
                        return Ok(PreflightOutcome::Refusal(CapturedRefusal {
                            parts,
                            body: Bytes::from(retained),
                            fact_usage: state.fact_usage,
                            stop_details: state.stop_details,
                        }));
                    }
                    if action == EventAction::Commit {
                        return Ok(commit_translation(parts, retained, buffer, body, outcome));
                    }
                }
                return Err(protocol_failure(
                    "Upstream messages stream ended before output or message_stop",
                ));
            }
        }
    }
}

fn protocol_failure(detail: &str) -> PrecommitFailure {
    PrecommitFailure {
        failure_reason: Some("protocol_error"),
        status_code: 502,
        detail: detail.into(),
    }
}

pub(crate) fn sanitize_stop_details(value: Option<&Value>) -> Option<Value> {
    let obj = value?.as_object()?;
    let mut sanitized = serde_json::Map::new();
    for key in ["type", "category", "explanation"] {
        if let Some(v) = obj.get(key) {
            if let Some(s) = v.as_str() {
                if !s.is_empty() {
                    sanitized.insert(key.into(), Value::String(s.chars().take(128).collect()));
                }
            }
        }
    }
    (!sanitized.is_empty()).then_some(Value::Object(sanitized))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocols::provider_stream::StreamOutcome;
    use axum::http::HeaderValue;
    use futures_util::stream;
    use serde_json::json;
    use std::time::Duration;
    use tokio::sync::oneshot;

    fn translation_from_chunks(chunks: Vec<Vec<u8>>) -> Translation {
        let mut response = Response::new(Body::from_stream(stream::iter(
            chunks
                .into_iter()
                .map(|chunk| Ok::<_, std::io::Error>(Bytes::from(chunk))),
        )));
        response.headers_mut().insert(
            "content-type",
            HeaderValue::from_static("text/event-stream"),
        );
        response
            .headers_mut()
            .insert("x-upstream", HeaderValue::from_static("provider-a"));
        let (_tx, rx) = oneshot::channel::<StreamOutcome>();
        Translation {
            response,
            outcome: rx,
        }
    }

    async fn read_body(response: Response<Body>) -> Vec<u8> {
        let mut body = response.into_body().into_data_stream();
        let mut out = Vec::new();
        while let Some(chunk) = body.next().await {
            out.extend_from_slice(&chunk.unwrap());
        }
        out
    }

    #[tokio::test]
    async fn captures_pre_output_refusal_across_fragments_and_merges_usage() {
        let raw = concat!(
            ": keepalive\n\n",
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_refusal\",\"usage\":{\"input_tokens\":10,\"cache_read_input_tokens\":100,\"cache_creation_input_tokens\":50,\"cache_creation\":{\"ephemeral_5m_input_tokens\":20,\"ephemeral_1h_input_tokens\":30},\"output_tokens\":0}}}\n\n",
            "event: ping\n",
            "data: {\"type\":\"ping\"}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\",\"stop_details\":{\"type\":\"refusal\",\"category\":\"cyber\"}},\"usage\":{\"output_tokens\":1}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        );
        let chunks: Vec<Vec<u8>> = raw.as_bytes().chunks(19).map(|c| c.to_vec()).collect();
        let outcome = preflight(translation_from_chunks(chunks), None)
            .await
            .unwrap();
        let PreflightOutcome::Refusal(refusal) = outcome else {
            panic!("expected captured refusal");
        };
        assert_eq!(refusal.body.as_ref(), raw.as_bytes());
        assert_eq!(refusal.fact_usage.input, Some(160));
        assert_eq!(refusal.fact_usage.output, Some(1));
        assert_eq!(refusal.fact_usage.cache_read, Some(100));
        assert_eq!(refusal.fact_usage.cache_write, Some(50));
        assert_eq!(refusal.fact_usage.cache_write_1h, Some(30));
        assert_eq!(
            refusal.stop_details,
            Some(json!({"type":"refusal","category":"cyber"}))
        );
    }

    #[tokio::test]
    async fn commits_on_tool_use_and_preserves_exact_bytes() {
        let raw = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_tool\",\"usage\":{\"input_tokens\":12}}}\n\n",
            "event: ping\n",
            "data: {\"type\":\"ping\"}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"read\",\"input\":{}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{}\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":5}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        );
        let chunks: Vec<Vec<u8>> = raw.as_bytes().chunks(23).map(|c| c.to_vec()).collect();
        let outcome = preflight(translation_from_chunks(chunks), None)
            .await
            .unwrap();
        let PreflightOutcome::Commit(translation) = outcome else {
            panic!("expected commit");
        };
        assert_eq!(
            translation.response.headers().get("x-upstream").unwrap(),
            "provider-a"
        );
        assert_eq!(read_body(translation.response).await, raw.as_bytes());
    }

    #[tokio::test]
    async fn commits_refusal_after_real_text_output() {
        let raw = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_post\"}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"I cannot\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\"},\"usage\":{\"output_tokens\":3}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        );
        let outcome = preflight(translation_from_chunks(vec![raw.as_bytes().to_vec()]), None)
            .await
            .unwrap();
        let PreflightOutcome::Commit(translation) = outcome else {
            panic!("expected commit after real text");
        };
        assert_eq!(read_body(translation.response).await, raw.as_bytes());
    }

    #[tokio::test]
    async fn commits_buffered_bytes_on_timeout_after_message_start() {
        let first = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_slow\"}}\n\n",
            "event: ping\n",
            "data: {\"type\":\"ping\"}\n\n"
        );
        let rest = concat!(
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        );
        let stream = stream::unfold(0u8, move |step| async move {
            match step {
                0 => Some((
                    Ok::<_, std::io::Error>(Bytes::from_static(first.as_bytes())),
                    1,
                )),
                1 => {
                    tokio::time::sleep(Duration::from_millis(80)).await;
                    Some((Ok(Bytes::from_static(rest.as_bytes())), 2))
                }
                _ => None,
            }
        });
        let response = Response::new(Body::from_stream(stream));
        let (_tx, rx) = oneshot::channel::<StreamOutcome>();
        let outcome = preflight(
            Translation {
                response,
                outcome: rx,
            },
            Some(Instant::now() + Duration::from_millis(25)),
        )
        .await
        .unwrap();
        let PreflightOutcome::Commit(translation) = outcome else {
            panic!("expected commit on slow stream timeout after message_start");
        };
        assert_eq!(
            read_body(translation.response).await,
            format!("{first}{rest}").as_bytes()
        );
    }

    #[tokio::test]
    async fn truncated_refusal_without_message_stop_errors() {
        let raw = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_trunc\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\"}}\n\n"
        );
        let err = preflight(translation_from_chunks(vec![raw.as_bytes().to_vec()]), None)
            .await
            .err()
            .expect("expected protocol error");
        assert_eq!(err.status_code, 502);
        assert_eq!(err.failure_reason, Some("protocol_error"));
    }
}
