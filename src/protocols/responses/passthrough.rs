//! Keep candidate-specific metadata private until substantive Responses output.
//! The winning stream retains its original bytes, headers and observation clock.
use super::events::{
    responses_semantic_error, Terminal, RETRYABLE_INCOMPLETE, RETRYABLE_INCOMPLETE_DETAIL,
};
use super::processor::ResponsesProcessor;
use crate::observability::{stream::StreamStats, usage::FactUsage};
use crate::protocols::provider_stream::{PrecommitFailure, StreamOutcome, Translation};
use crate::protocols::sse::{SseDecoder, SseFrame};
use crate::routing::attempt_policy::ResponseStreamPolicy;
use crate::runtime::response_buffer::{Prefix, Reader};
use crate::transport::{body::upstream_chunks, http::filtered_response_headers};
use axum::{body::Body, http::Response};
use bytes::{Bytes, BytesMut};
use futures_util::{stream, StreamExt};
use std::{sync::Arc, time::Duration};
use tokio::{
    sync::{oneshot, Notify},
    time::Instant,
};

fn failure(reason: &'static str, status: u16, detail: impl Into<String>) -> PrecommitFailure {
    PrecommitFailure {
        failure_reason: Some(reason),
        status_code: status,
        detail: detail.into(),
    }
}

/// Stable diagnostics without retaining malformed JSON or upstream text.
pub(crate) fn protocol_error_code(detail: &str) -> &'static str {
    if detail.contains("without a terminal response event") {
        if detail.contains("[DONE]") {
            "done_without_terminal"
        } else {
            "eof_without_terminal"
        }
    } else if detail.starts_with("Responses upstream event JSON is invalid:") {
        "invalid_event_json"
    } else if detail.starts_with("Responses event field ") {
        "event_type_mismatch"
    } else if detail == "Responses upstream SSE event is not valid UTF-8" {
        "invalid_event_utf8"
    } else if detail == "Responses upstream event payload is missing a string type" {
        "missing_event_type"
    } else {
        "other_protocol_error"
    }
}

struct Observer {
    policy: ResponseStreamPolicy,
    wire: BytesMut,
    prefix: Option<Prefix>,
    codex: bool,
    decoder: SseDecoder,
    processor: ResponsesProcessor,
    stats: StreamStats,
    committed: bool,
    precommit_frame_bytes: usize,
    terminal: bool,
    terminal_kind: Option<&'static str>,
    ended: bool,
    failure: Option<PrecommitFailure>,
    sender: Option<oneshot::Sender<StreamOutcome>>,
    retry_wire: Option<Bytes>,
}

impl Observer {
    fn new(started: Instant, policy: ResponseStreamPolicy, prefix: Prefix) -> Self {
        let mut stats = StreamStats::new("generic-responses");
        stats.started_at = started;
        Self {
            decoder: SseDecoder {
                preserve_empty: true,
                ..SseDecoder::new(0)
            },
            processor: ResponsesProcessor::new(policy.commit_policy.clone(), policy.normalize_ids),
            policy,
            wire: BytesMut::new(),
            prefix: Some(prefix),
            codex: false,
            stats,
            committed: false,
            precommit_frame_bytes: 0,
            terminal: false,
            terminal_kind: None,
            ended: false,
            failure: None,
            sender: None,
            retry_wire: None,
        }
    }

    fn rewriting(&self) -> bool {
        self.policy.normalize_ids
            || self.processor.priming.matched()
            || self.policy.retry_agent_task_unavailable
    }

    async fn frames(&mut self, frames: Vec<SseFrame>) -> Result<(), PrecommitFailure> {
        for frame in frames {
            // While the prefix is private, retain even delimiters verbatim.
            // After commit a transparent stream forwards raw HTTP chunks.
            let raw = self.prefix.is_some() && !self.rewriting();
            if self.terminal || self.failure.is_some() {
                if raw {
                    self.wire.extend_from_slice(&frame.wire);
                }
                continue;
            }
            if self.decoder.preserve_empty && frame.raw().iter().all(u8::is_ascii_whitespace) {
                if raw {
                    if self.committed {
                        self.wire.extend_from_slice(&frame.wire);
                    } else {
                        self.retain(frame.wire, false, false).await?;
                    }
                }
                continue;
            }
            let frame_bytes = frame.wire.len();
            let slot = if self.codex && !self.committed {
                self.prefix.as_ref().map(Prefix::events)
            } else {
                None
            };
            let original = raw.then(|| frame.wire.clone());
            let event = self
                .processor
                .process_buffered(frame, &mut self.stats, slot)
                .map_err(|detail| failure("protocol_error", 502, detail))?;
            if event.access_programs_empty {
                return Err(failure(
                    super::processor::EMPTY_ACCESS_PROGRAMS,
                    502,
                    super::processor::EMPTY_ACCESS_PROGRAMS_DETAIL,
                ));
            }
            if let Some(Terminal::RetryableIncomplete(wire)) = &event.terminal {
                self.retry_wire = Some(wire.clone());
                self.terminal = true;
                self.terminal_kind = Some("incomplete");
                self.ended = true;
                return Err(failure(
                    RETRYABLE_INCOMPLETE,
                    503,
                    RETRYABLE_INCOMPLETE_DETAIL,
                ));
            }
            let wire = if self.rewriting() {
                event.wire
            } else {
                original
            };
            if let Some(wire) = wire {
                if self.committed || event.commits {
                    self.wire.extend_from_slice(&wire);
                } else {
                    self.precommit_frame_bytes = self
                        .precommit_frame_bytes
                        .saturating_add(frame_bytes.saturating_sub(wire.len()));
                    let discard = slot.is_some_and(|n| self.processor.priming.discard_candidate(n));
                    self.retain(wire, event.reasoning_progress, discard).await?;
                }
            }
            if let Some(terminal) = event.terminal.as_ref() {
                self.terminal = true;
                self.terminal_kind = Some(match terminal {
                    Terminal::Completed => "completed",
                    Terminal::Incomplete | Terminal::RetryableIncomplete(_) => "incomplete",
                    Terminal::SemanticFailure { .. } => "semantic_failure",
                });
                // A validated Responses terminal ends the logical stream.
                // HTTP EOF and later client cancellation cannot override it.
                self.ended = true;
            }
            if let Some(Terminal::SemanticFailure {
                event_type,
                payload,
            }) = event.terminal.as_ref()
            {
                let (status, detail) = responses_semantic_error(payload, event_type);
                return Err(failure(
                    if status == 400 {
                        "upstream_400"
                    } else {
                        crate::routing::health::semantic_reason(
                            payload,
                            status,
                            &detail,
                            "upstream_response_failed",
                        )
                    },
                    status,
                    detail,
                ));
            }
            self.committed |= event.commits;
            if matches!(event.terminal, Some(Terminal::Incomplete)) {
                return Err(failure(
                    match self.stats.incomplete_reason {
                        Some("max_output_tokens") => "responses_max_output_tokens",
                        Some("content_filter") => "responses_content_filter",
                        _ => "responses_incomplete",
                    },
                    200,
                    "Responses upstream ended incomplete after output",
                ));
            }
        }
        Ok(())
    }

    async fn retain(
        &mut self,
        wire: Bytes,
        reasoning: bool,
        discard: bool,
    ) -> Result<(), PrecommitFailure> {
        let prefix = self.prefix.as_mut().expect("uncommitted response");
        self.precommit_frame_bytes = self.precommit_frame_bytes.saturating_add(wire.len());
        prefix
            .check(
                reasoning,
                self.policy.max_precommit_items,
                self.precommit_frame_bytes,
                self.policy.max_precommit_bytes,
            )
            .map_err(local_failure)?;
        if discard {
            prefix.mark(prefix.len()..prefix.len() + wire.len());
        }
        prefix.append(wire).await.map_err(local_failure)
    }

    fn take_prefix(&mut self) -> Reader {
        if !self.rewriting() {
            self.wire.extend_from_slice(&self.decoder.buffer);
        }
        self.decoder.preserve_empty = false;
        self.stats.normalized_events += self.processor.priming.discarded() as u64;
        self.prefix
            .take()
            .expect("private response")
            .into_reader(self.processor.priming.matched())
    }

    async fn feed(&mut self, bytes: &[u8]) -> Result<(), PrecommitFailure> {
        if self.terminal || self.failure.is_some() {
            return Ok(());
        }
        let frames = self
            .decoder
            .feed(bytes)
            .map_err(|_| local_failure(super::PRECOMMIT_BYTE_LIMIT))?;
        self.frames(frames).await?;
        if !self.committed {
            if let Some(prefix) = self.prefix.as_mut() {
                prefix
                    .track_partial(self.decoder.buffer.len())
                    .map_err(local_failure)?;
            }
        }
        Ok(())
    }

    async fn finish(&mut self) -> Result<(), PrecommitFailure> {
        self.ended = true;
        if self.terminal || self.failure.is_some() {
            return Ok(());
        }
        let frames = self
            .decoder
            .finish()
            .map_err(|_| local_failure(super::PRECOMMIT_BYTE_LIMIT))?;
        self.frames(frames).await?;
        if !self.terminal {
            return Err(failure(
                "protocol_error",
                502,
                "Responses upstream ended without a terminal response event",
            ));
        }
        Ok(())
    }
}

impl Observer {
    fn report(&mut self) {
        let Some(sender) = self.sender.take() else {
            return;
        };
        let success = self.ended && self.terminal && self.failure.is_none();
        let usage = if self
            .failure
            .as_ref()
            .and_then(|failure| failure.failure_reason)
            == Some(RETRYABLE_INCOMPLETE)
        {
            let read = |native, alias| {
                self.stats
                    .usage
                    .as_ref()
                    .and_then(|usage| {
                        usage
                            .get(native)
                            .and_then(serde_json::Value::as_i64)
                            .or_else(|| usage.get(alias).and_then(serde_json::Value::as_i64))
                    })
                    .unwrap_or_default()
            };
            let input = read("input_tokens", "prompt_tokens");
            let output = read("output_tokens", "completion_tokens");
            (
                input,
                output,
                read("total_tokens", "total_tokens").max(input.saturating_add(output)),
            )
        } else {
            (0, 0, 0)
        };
        let _ = sender.send(StreamOutcome {
            usage,
            fact_usage: FactUsage::from_usage(self.stats.usage.as_ref()),
            success,
            observational_only: false,
            status_code: if !self.ended {
                499
            } else if success {
                200
            } else {
                self.failure.as_ref().map_or(502, |f| f.status_code)
            },
            detail: if !self.ended {
                "downstream disconnected".into()
            } else {
                self.failure
                    .as_ref()
                    .map_or_else(String::new, |f| f.detail.clone())
            },
            failure_reason: if !self.ended {
                Some("downstream_disconnected")
            } else {
                self.failure.as_ref().and_then(|f| f.failure_reason)
            },
            terminal_kind: self.terminal_kind.or_else(|| {
                Some(if !self.ended {
                    "cancelled"
                } else if self.failure.as_ref().and_then(|f| f.failure_reason)
                    == Some("transport_error")
                {
                    "transport_error"
                } else {
                    "protocol_error"
                })
            }),
            response_completed: Some(self.terminal_kind == Some("completed")),
            first_output_ms: self.stats.first_output_ms,
            response_created_ms: self.stats.response_created_ms,
            first_text_ms: self.stats.first_text_ms,
        });
    }
}

impl Drop for Observer {
    fn drop(&mut self) {
        self.report();
    }
}

pub(crate) fn local_failure(reason: &'static str) -> PrecommitFailure {
    if reason == super::PRECOMMIT_RESOURCE {
        failure(reason, 503, "Local response buffer unavailable")
    } else {
        failure(
            reason,
            502,
            "Responses upstream precommit buffer limit exceeded",
        )
    }
}

pub(crate) struct RelayOptions {
    pub(crate) prefix: Prefix,
    pub(crate) require_access_programs: bool,
    pub(crate) codex: bool,
    pub(crate) retry_recorded: Option<Arc<Notify>>,
}

pub(crate) async fn prepare(
    response: reqwest::Response,
    started: Instant,
    deadline: Option<Instant>,
    idle: Option<Duration>,
    policy: ResponseStreamPolicy,
    options: RelayOptions,
) -> Result<Translation, PrecommitFailure> {
    let RelayOptions {
        prefix,
        require_access_programs,
        codex,
        retry_recorded,
    } = options;
    if !response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| {
            v.split(';')
                .next()
                .unwrap_or_default()
                .trim()
                .eq_ignore_ascii_case("text/event-stream")
        })
    {
        return Err(failure(
            "protocol_error",
            502,
            "Responses stream upstream did not return text/event-stream",
        ));
    }
    let status = response.status();
    let mut headers = filtered_response_headers(response.headers());
    // Body adapters and heartbeat insertion can change HTTP transfer framing.
    headers.remove("content-length");
    let gaps = crate::observability::stream_gaps::StreamGaps::from_response(&response);
    let mut upstream = Box::pin(upstream_chunks(response, idle));
    let mut policy = policy;
    policy.retry_agent_task_unavailable &= retry_recorded.is_some();
    let mut observer = Observer::new(started, policy, prefix);
    observer.stats.retry_agent_task_unavailable = observer.policy.retry_agent_task_unavailable;
    observer.codex = codex;
    observer.stats.gaps = gaps;
    observer.processor.require_access_programs = require_access_programs;
    let mut size = 0usize;
    loop {
        let next = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, upstream.next())
                .await
                .map_err(|_| failure("transport_error", 504, "Responses first output timed out"))?,
            None => upstream.next().await,
        };
        let observed = match next {
            Some(Ok(bytes)) => {
                size = size.saturating_add(bytes.len());
                observer.feed(&bytes).await
            }
            Some(Err(error)) => return Err(failure("transport_error", 502, error.to_string())),
            None => observer.finish().await,
        };
        if let Err(error) = observed {
            if !observer.committed {
                return Err(error);
            }
            observer.failure = Some(error);
            observer.ended = true;
        }
        if observer.committed {
            break;
        }
        if size > observer.policy.max_precommit_bytes {
            return Err(failure(
                super::PRECOMMIT_BYTE_LIMIT,
                502,
                "Responses precommit byte limit exceeded",
            ));
        }
    }
    let reader = observer.take_prefix().for_relay();
    let initial = observer.wire.split().freeze();
    let (sender, outcome) = oneshot::channel();
    observer.sender = Some(sender);
    let tail = stream::unfold(
        (
            upstream,
            observer,
            retry_recorded,
            Some(reader),
            Some(initial),
        ),
        |(mut upstream, mut observer, retry_recorded, mut reader, mut initial)| async move {
            if let Some(prefix) = reader.as_mut() {
                match prefix.next().await {
                    Ok(Some(bytes)) => {
                        return Some((
                            Ok(bytes),
                            (upstream, observer, retry_recorded, reader, initial),
                        ))
                    }
                    Err(error) => {
                        observer.failure = Some(local_failure(super::PRECOMMIT_RESOURCE));
                        observer.terminal_kind = Some(super::PRECOMMIT_RESOURCE);
                        observer.ended = true;
                        return Some((
                            Err(error),
                            (upstream, observer, retry_recorded, None, None),
                        ));
                    }
                    Ok(None) => {}
                }
            }
            if let Some(bytes) = initial.take().filter(|bytes| !bytes.is_empty()) {
                return Some((Ok(bytes), (upstream, observer, retry_recorded, None, None)));
            }
            if let Some(wire) = observer.retry_wire.take() {
                observer.report();
                if let Some(recorded) = &retry_recorded {
                    recorded.notified().await;
                }
                return Some((Ok(wire), (upstream, observer, retry_recorded, None, None)));
            }
            if observer.terminal || observer.failure.is_some() {
                return None;
            }
            match upstream.next().await {
                Some(result) => {
                    let inspected = match &result {
                        Ok(bytes) => observer.feed(bytes).await,
                        Err(error) => {
                            observer.ended = true;
                            Err(failure("transport_error", 502, error.to_string()))
                        }
                    };
                    if let Err(error) = inspected {
                        observer.failure = Some(error);
                        observer.ended = true;
                    }
                    let result = if observer.rewriting() {
                        result.map(|_| observer.wire.split().freeze())
                    } else {
                        result
                    };
                    Some((result, (upstream, observer, retry_recorded, None, None)))
                }
                None => {
                    if let Err(error) = observer.finish().await {
                        observer.failure = Some(error);
                    }
                    if observer.wire.is_empty() && observer.retry_wire.is_none() {
                        None
                    } else {
                        Some((
                            Ok(observer.wire.split().freeze()),
                            (upstream, observer, retry_recorded, None, None),
                        ))
                    }
                }
            }
        },
    );
    let body = tail;
    let mut response = Response::new(Body::from_stream(body));
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    Ok(Translation { response, outcome })
}

/// Apply the same commit boundary to provider-to-Responses translations. Their
/// existing outcome receiver continues to own billing and upstream observations.
pub(crate) async fn preflight_translation(
    translation: Translation,
    started: Instant,
    deadline: Option<Instant>,
    mut policy: ResponseStreamPolicy,
    prefix: Prefix,
) -> Result<Translation, PrecommitFailure> {
    let Translation { response, outcome } = translation;
    let (parts, body) = response.into_parts();
    let mut body = body.into_data_stream();
    // The translator owns IDs and bytes; this layer only controls commitment.
    policy.normalize_ids = false;
    policy.retry_agent_task_unavailable = false;
    let mut observer = Observer::new(started, policy, prefix);
    let mut size = 0usize;
    loop {
        let next = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, body.next())
                .await
                .map_err(|_| failure("transport_error", 504, "Responses first output timed out"))?,
            None => body.next().await,
        };
        let inspected = match next {
            Some(Ok(bytes)) => {
                size = size.saturating_add(bytes.len());
                observer.feed(&bytes).await
            }
            Some(Err(error)) => Err(failure("transport_error", 502, error.to_string())),
            None => observer.finish().await,
        };
        if observer.committed {
            break;
        }
        inspected?;
        if size > observer.policy.max_precommit_bytes {
            return Err(failure(
                super::PRECOMMIT_BYTE_LIMIT,
                502,
                "Responses precommit byte limit exceeded",
            ));
        }
    }
    let reader = observer.take_prefix().for_relay();
    let initial = observer.wire.split().freeze();
    // A translator may already have completed upstream while disk replay
    // still has to succeed. Do not report a successful translation if the
    // local reader fails, or resume the tail after a read error.
    let (report, outcome) = if matches!(
        &reader,
        crate::runtime::response_buffer::RelayReader::Disk(_)
    ) {
        let (report, result) = oneshot::channel::<bool>();
        let (tx, rx) = oneshot::channel();
        tokio::spawn(async move {
            let failed = matches!(result.await, Ok(false));
            if let Ok(mut observed) = outcome.await {
                if failed {
                    observed.success = false;
                    observed.response_completed = Some(false);
                    observed.observational_only = true;
                    observed.status_code = 503;
                    observed.failure_reason = Some(super::PRECOMMIT_RESOURCE);
                    observed.terminal_kind = Some(super::PRECOMMIT_RESOURCE);
                    observed.detail = "Local response replay failed".into();
                }
                let _ = tx.send(observed);
            }
        });
        (Some(report), rx)
    } else {
        (None, outcome)
    };
    let stream = stream::try_unfold(
        (Some(reader), report, initial, body),
        |(reader, report, initial, mut body)| async move {
            if let Some(mut reader) = reader {
                match reader.next().await {
                    Ok(Some(wire)) => {
                        return Ok(Some((wire, (Some(reader), report, initial, body))))
                    }
                    Err(error) => {
                        if let Some(tx) = report {
                            let _ = tx.send(false);
                        }
                        return Err(axum::Error::new(error));
                    }
                    Ok(None) => {
                        if let Some(tx) = report {
                            let _ = tx.send(true);
                        }
                        return Ok(Some((initial, (None, None, Bytes::new(), body))));
                    }
                }
            }
            Ok(body
                .next()
                .await
                .transpose()?
                .map(|wire| (wire, (None, None, initial, body))))
        },
    );
    Ok(Translation {
        response: Response::from_parts(parts, Body::from_stream(stream)),
        outcome,
    })
}
