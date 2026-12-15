//! Bounded, byte-preserving observation of native SSE passthrough responses.

use crate::observability::usage::FactUsage;
use crate::protocols::provider_stream::StreamOutcome;
use crate::protocols::provider_stream::Translation;
use axum::{body::Body, http::Response};
use futures_util::StreamExt;
use serde_json::Value;
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

const MAX_LINE: usize = 1 << 20;

pub(crate) fn observe(
    response: reqwest::Response,
    started: Instant,
    control_routing: bool,
    idle: Option<Duration>,
) -> Translation {
    let status = response.status();
    let mut headers = crate::transport::http::filtered_response_headers(response.headers());
    // A logical SSE terminal can finish before the upstream HTTP body does.
    headers.remove("content-length");
    let (tx, rx) = oneshot::channel();
    let mut observer = Observer::new();
    observer.start = started;
    observer.gaps = crate::observability::stream_gaps::StreamGaps::from_response(&response);
    observer.observational_only = !control_routing;
    observer.sender = Some(tx);
    let body = futures_util::stream::unfold(
        (
            Box::pin(crate::transport::body::upstream_chunks(response, idle)),
            observer,
        ),
        move |(mut upstream, mut observer)| async move {
            if observer.ended {
                return None;
            }
            let next = upstream.next().await;
            match next {
                Some(result) => {
                    match &result {
                        Ok(bytes) => observer.feed(bytes),
                        Err(error) => {
                            observer.failure_detail = Some(error.to_string());
                            observer.failure_reason = Some("transport_error");
                            observer.failed = true;
                            observer.ended = true;
                        }
                    }
                    Some((result, (upstream, observer)))
                }
                None => {
                    observer.ended = true;
                    None
                }
            }
        },
    );
    let mut response = Response::new(Body::from_stream(body));
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    Translation {
        response,
        outcome: rx,
    }
}

struct Observer {
    gaps: crate::observability::stream_gaps::StreamGaps,
    observational_only: bool,
    line: Vec<u8>,
    overflow: bool,
    usage: FactUsage,
    first_output_ms: Option<f64>,
    response_created_ms: Option<f64>,
    first_text_ms: Option<f64>,
    start: Instant,
    terminal: bool,
    pending_terminal: bool,
    failed: bool,
    failure_detail: Option<String>,
    failure_reason: Option<&'static str>,
    ended: bool,
    sender: Option<oneshot::Sender<StreamOutcome>>,
}

impl Observer {
    fn new() -> Self {
        Self {
            observational_only: true,
            line: Vec::new(),
            overflow: false,
            usage: Default::default(),
            gaps: Default::default(),
            first_output_ms: None,
            response_created_ms: None,
            first_text_ms: None,
            start: Instant::now(),
            terminal: false,
            pending_terminal: false,
            failed: false,
            failure_detail: None,
            failure_reason: None,
            ended: false,
            sender: None,
        }
    }
    fn feed(&mut self, bytes: &[u8]) {
        for piece in bytes.split_inclusive(|b| *b == b'\n') {
            if self.ended {
                break;
            }
            if !self.overflow {
                if self.line.len().saturating_add(piece.len()) > MAX_LINE {
                    self.line.clear();
                    self.overflow = true;
                } else {
                    self.line.extend_from_slice(piece);
                }
            }
            if piece.last() == Some(&b'\n') {
                if !self.overflow {
                    self.read_line();
                }
                self.line.clear();
                self.overflow = false;
            }
        }
    }
    fn read_line(&mut self) {
        let Ok(line) = std::str::from_utf8(&self.line) else {
            return;
        };
        if line.trim_end_matches(['\r', '\n']).is_empty() {
            // Wait for the SSE delimiter, including when split across reads.
            self.ended |= self.pending_terminal;
            return;
        }
        let Some(data) = line.trim().strip_prefix("data:").map(str::trim) else {
            return;
        };
        if data == "[DONE]" {
            self.terminal = true;
            self.pending_terminal = true;
            return;
        }
        let Ok(value) = serde_json::from_str::<Value>(data) else {
            return;
        };
        self.usage.merge(FactUsage::from_usage(
            value
                .get("usage")
                .or_else(|| value.pointer("/message/usage"))
                .or_else(|| value.pointer("/response/usage")),
        ));
        let kind = value.get("type").and_then(Value::as_str).unwrap_or("");
        let elapsed = self.start.elapsed().as_secs_f64() * 1000.0;
        if kind == "response.created" && self.response_created_ms.is_none() {
            self.response_created_ms = Some(elapsed);
        }
        use crate::protocols::provider_stream::{text_output_value, Protocol};
        let text = [Protocol::Responses, Protocol::Claude, Protocol::Chat]
            .iter()
            .any(|p| text_output_value(*p, &value));
        if self.first_text_ms.is_none() && text {
            self.first_text_ms = Some(elapsed);
        }

        if kind == "error"
            || kind == "response.failed"
            || value.get("error").is_some_and(|v| !v.is_null())
            || value.pointer("/response/status").and_then(Value::as_str) == Some("failed")
        {
            self.failed = true;
            self.failure_reason = Some("upstream_response_failed");
            self.pending_terminal = true;
        }
        if matches!(
            kind,
            "message_stop" | "response.completed" | "response.incomplete"
        ) || value
            .pointer("/choices/0/finish_reason")
            .is_some_and(|v| !v.is_null())
        {
            self.terminal = true;
        }
        // Chat finish_reason can precede a separate usage chunk. Keep reading
        // until [DONE] or HTTP EOF; Messages has a final message_stop instead.
        if matches!(
            kind,
            "message_stop" | "response.completed" | "response.incomplete"
        ) {
            self.pending_terminal = true;
        }
        let semantic = [
            "/delta/text",
            "/delta/thinking",
            "/delta/partial_json",
            "/choices/0/delta/content",
            "/choices/0/delta/reasoning_content",
        ]
        .iter()
        .any(|p| {
            value
                .pointer(p)
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
        }) || value
            .pointer("/choices/0/delta/tool_calls")
            .and_then(Value::as_array)
            .is_some_and(|v| !v.is_empty())
            || (matches!(
                kind,
                "response.output_text.delta" | "response.function_call_arguments.delta"
            ) && value
                .get("delta")
                .and_then(Value::as_str)
                .is_some_and(|v| !v.is_empty()));
        if semantic || text {
            self.gaps.output();
        }
        if (semantic || self.first_text_ms.is_some()) && self.first_output_ms.is_none() {
            self.first_output_ms = Some(self.start.elapsed().as_secs_f64() * 1000.0);
        }
    }
    fn outcome(&self) -> StreamOutcome {
        let success = self.ended && self.terminal && !self.failed;
        StreamOutcome {
            // Existing passthrough billing used no parsed usage. Only facts
            // adopt these observations; keep billing behavior unchanged.
            usage: (0, 0, 0),
            fact_usage: self.usage.clone(),
            first_output_ms: self.first_output_ms,
            response_created_ms: self.response_created_ms,
            first_text_ms: self.first_text_ms,
            success,
            observational_only: self.observational_only,
            terminal_kind: Some(if !self.ended {
                "cancelled"
            } else if self.failed && self.failure_reason == Some("upstream_response_failed") {
                "semantic_failure"
            } else if success {
                "completed"
            } else if self.failure_reason == Some("transport_error") {
                "transport_error"
            } else {
                "protocol_error"
            }),
            response_completed: Some(success),
            status_code: if success {
                200
            } else if !self.ended {
                499
            } else {
                502
            },
            failure_reason: if success {
                None
            } else if !self.ended {
                Some("downstream_disconnected")
            } else {
                self.failure_reason.or(Some("protocol_error"))
            },
            detail: if success {
                String::new()
            } else if !self.ended {
                "downstream disconnected".into()
            } else {
                self.failure_detail.clone().unwrap_or_else(|| {
                    "passthrough stream failed or ended without a terminal event".into()
                })
            },
        }
    }
}

impl Drop for Observer {
    fn drop(&mut self) {
        if let Some(sender) = self.sender.take() {
            let _ = sender.send(self.outcome());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn observer_preserves_wire_headers_and_waits_for_body_completion() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let wire = b": keepalive\r\n\r\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":2,\"prompt_tokens_details\":{\"cached_tokens\":60}}}\n\ndata: [DONE]\n\n";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let upstream = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut input = [0u8; 4096];
            let n = socket.read(&mut input).await.unwrap();
            assert!(n > 0);
            socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nX-Test: same\r\nContent-Length: {}\r\n\r\n",wire.len()).as_bytes()).await.unwrap();
            socket.write_all(wire).await.unwrap();
        });
        let source = reqwest::Client::new()
            .get(format!("http://{addr}"))
            .send()
            .await
            .unwrap();
        let Translation {
            response,
            mut outcome,
        } = observe(
            source,
            Instant::now() - std::time::Duration::from_millis(100),
            false,
            None,
        );
        assert!(!response.headers().contains_key("x-test"));
        assert_eq!(response.headers()["content-type"], "text/event-stream");
        assert!(matches!(
            outcome.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        let bytes = axum::body::to_bytes(response.into_body(), MAX_LINE)
            .await
            .unwrap();
        assert_eq!(&bytes[..], wire);
        let observed = outcome.await.unwrap();
        assert!(observed.success);
        assert_eq!(
            (observed.fact_usage.input, observed.fact_usage.cache_read),
            (Some(100), Some(60))
        );
        upstream.await.unwrap();
    }
    #[test]
    fn fragmented_claude_usage_and_errors_are_observed_without_accumulating_payloads() {
        let mut o = Observer::new();
        let wire = b"data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5,\"cache_read_input_tokens\":11}}}\r\n\r\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":3}}\n\ndata: {\"type\":\"message_stop\"}\n\n";
        for bytes in wire.chunks(7) {
            o.feed(bytes);
        }
        o.ended = true;
        let result = o.outcome();
        assert!(result.success && result.observational_only);
        assert_eq!(result.usage, (0, 0, 0));
        assert_eq!(
            (result.fact_usage.input, result.fact_usage.output),
            (Some(16), Some(3))
        );
        assert_eq!(result.fact_usage.cache_read, Some(11));
        assert!(result.first_output_ms.is_some());
        assert!(result.first_text_ms.is_some());
        assert!(result.response_created_ms.is_none());
        assert!(o.line.is_empty());
        o.feed(b"data: {\"type\":\"error\",\"error\":{\"message\":\"bad\"}}\n\n");
        assert!(o.outcome().success);
    }
    #[test]
    fn oversized_lines_and_cancelled_streams_stay_bounded() {
        let mut o = Observer::new();
        o.feed(&vec![b'a'; MAX_LINE + 1]);
        assert!(o.line.is_empty());
        o.feed(b"\ndata: [DONE]\n");
        assert_eq!(o.outcome().status_code, 499);
        o.feed(b"\n");
        assert!(o.outcome().success);
    }
}
