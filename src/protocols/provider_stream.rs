use crate::protocols::chat::stream::{signal_reasoning, KeepaliveUpdates};
use crate::protocols::sse::{SseDecoder, SseFrame};
use crate::routing::timeouts::positive_duration;
use crate::runtime::response_buffer::{FrameBudget, Reader};
use axum::body::Body;
use axum::http::{HeaderValue, Response};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use bytes::Bytes;
use crc32fast::hash as crc32;
#[cfg(test)]
use futures_util::stream;
use futures_util::{Stream, StreamExt};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::io;
use std::pin::Pin;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;

const MAX_STREAM_FRAME_BYTES: usize = 1024 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Protocol {
    Chat,
    Responses,
    Gemini,
    Claude,
    VertexClaude,
    Cohere,
    AwsBedrock,
    Cloudflare,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutputProtocol {
    Chat,
    Responses,
    Gemini,
    Interactions { summaries: bool },
}

pub struct Translation {
    pub response: Response<Body>,
    pub outcome: oneshot::Receiver<StreamOutcome>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreamOutcome {
    pub usage: (i64, i64, i64),
    pub fact_usage: crate::observability::usage::FactUsage,
    pub success: bool,
    pub observational_only: bool,
    pub status_code: u16,
    pub detail: String,
    pub failure_reason: Option<&'static str>,
    pub terminal_kind: Option<&'static str>,
    pub response_completed: Option<bool>,
    pub first_output_ms: Option<f64>,
    pub response_created_ms: Option<f64>,
    pub first_text_ms: Option<f64>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrecommitFailure {
    pub status_code: u16,
    pub detail: String,
    pub failure_reason: Option<&'static str>,
}

type UpstreamStream = Pin<Box<dyn Stream<Item = Result<Bytes, io::Error>> + Send + 'static>>;

#[derive(Clone, Copy)]
struct StreamTimeouts {
    idle: Option<Duration>,
    total: Option<Duration>,
}

struct TranslationOptions {
    committed: Option<Box<CommittedResponses>>,
    include_usage: bool,
    require_terminal: bool,
    timeouts: StreamTimeouts,
    timing: StreamTiming,
}

// Observation has one origin: immediately before sending the upstream HTTP
// request. Precommit filtering may discard wire events, never their timestamps.
#[derive(Clone)]
struct StreamTiming {
    gaps: crate::observability::stream_gaps::StreamGaps,
    // Preserve the existing EOF/commit policy independently of added clocks.
    routing_output_seen: bool,
    started_at: tokio::time::Instant,
    first_output_ms: Option<f64>,
    response_created_ms: Option<f64>,
    first_text_ms: Option<f64>,
}

impl StreamTiming {
    fn new(started_at: tokio::time::Instant) -> Self {
        Self {
            gaps: Default::default(),
            routing_output_seen: false,
            started_at,
            first_output_ms: None,
            response_created_ms: None,
            first_text_ms: None,
        }
    }

    fn observe(&mut self, protocol: Protocol, value: &Value) {
        self.routing_output_seen |= if protocol == Protocol::Responses {
            responses_event_has_real_output(
                value
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                value,
            )
        } else {
            semantic_output_value(Protocol::Chat, value)
        };
        let elapsed = self.started_at.elapsed().as_secs_f64() * 1000.0;
        if protocol == Protocol::Responses {
            let kind = value
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if kind == "response.created" && self.response_created_ms.is_none() {
                self.response_created_ms = Some(elapsed);
            }
        }
        if self.first_text_ms.is_none() && text_output_value(protocol, value) {
            self.first_text_ms = Some(elapsed);
        }
        if semantic_output_value(protocol, value) {
            self.gaps.output();
            self.first_output_ms.get_or_insert(elapsed);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn translate(
    response: reqwest::Response,
    observed_from: tokio::time::Instant,
    protocol: Protocol,
    output_protocol: OutputProtocol,
    model: String,
    include_usage: bool,
    idle_timeout_seconds: Option<f64>,
    total_timeout_seconds: Option<f64>,
) -> Translation {
    let status = response.status();
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let gaps = crate::observability::stream_gaps::StreamGaps::from_response(&response);
    spawn_translation(
        status,
        content_type,
        Box::pin(
            gaps.observe(response.bytes_stream())
                .map(|chunk| chunk.map_err(io::Error::other)),
        ),
        protocol,
        output_protocol,
        model,
        include_usage,
        idle_timeout_seconds,
        total_timeout_seconds,
        false,
        false,
        None,
        StreamTiming {
            gaps,
            ..StreamTiming::new(observed_from)
        },
    )
}

pub(crate) fn translate_compaction(
    response: reqwest::Response,
    observed_from: tokio::time::Instant,
    protocol: Protocol,
    idle_timeout_seconds: Option<f64>,
    total_timeout_seconds: Option<f64>,
) -> Translation {
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let gaps = crate::observability::stream_gaps::StreamGaps::from_response(&response);
    spawn_translation(
        response.status(),
        content_type,
        Box::pin(
            gaps.observe(response.bytes_stream())
                .map(|chunk| chunk.map_err(io::Error::other)),
        ),
        protocol,
        OutputProtocol::Chat,
        String::new(),
        false,
        idle_timeout_seconds,
        total_timeout_seconds,
        false,
        true,
        None,
        StreamTiming {
            gaps,
            ..StreamTiming::new(observed_from)
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub async fn translate_responses_to_chat(
    mut retained: crate::runtime::response_buffer::Prefix,
    response: reqwest::Response,
    observed_from: tokio::time::Instant,
    output_protocol: OutputProtocol,
    model: String,
    include_usage: bool,
    first_byte_timeout_seconds: Option<f64>,
    idle_timeout_seconds: Option<f64>,
    total_timeout_seconds: Option<f64>,
    emit_precommit_comment: bool,
    mut reasoning_updates: Option<&KeepaliveUpdates>,
) -> Result<Translation, PrecommitFailure> {
    let status = response.status();
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let gaps = crate::observability::stream_gaps::StreamGaps::from_response(&response);
    let mut upstream: UpstreamStream = Box::pin(
        gaps.observe(response.bytes_stream())
            .map(|chunk| chunk.map_err(io::Error::other)),
    );
    let started = tokio::time::Instant::now();
    let first_deadline = positive_duration(first_byte_timeout_seconds).map(|value| started + value);
    let total_deadline = positive_duration(total_timeout_seconds).map(|value| started + value);
    let precommit_deadline = match (first_deadline, total_deadline) {
        (Some(first), Some(total)) => Some(first.min(total)),
        (Some(first), None) => Some(first),
        (None, Some(total)) => Some(total),
        (None, None) => None,
    };
    let idle = positive_duration(idle_timeout_seconds);
    use crate::protocols::responses::passthrough::local_failure;
    use crate::routing::attempt_policy::{MAX_PRECOMMIT_BYTES, MAX_PRECOMMIT_ITEMS};
    let mut timing = StreamTiming {
        gaps,
        ..StreamTiming::new(observed_from)
    };
    let mut frames = ResponseFrames::new(retained.frame_budget());
    while let Some(frame) = frames.next(&mut upstream, idle, precommit_deadline).await? {
        let Some(payload) = parse_precommit_event(frame.raw())? else {
            continue;
        };
        let decision = classify_precommit_payload(&payload, output_protocol)?;
        timing.observe(Protocol::Responses, &payload);
        match decision {
            PrecommitDecision::Ignore => {}
            PrecommitDecision::Retain {
                reasoning,
                progress,
            } => {
                if progress {
                    signal_reasoning(&mut reasoning_updates);
                }
                drop(payload);
                let wire = frame.canonical_wire();
                retained
                    .check(
                        reasoning,
                        MAX_PRECOMMIT_ITEMS,
                        retained.len() + wire.len(),
                        MAX_PRECOMMIT_BYTES,
                    )
                    .map_err(local_failure)?;
                retained.append(wire).await.map_err(local_failure)?;
            }
            PrecommitDecision::Commit => {
                let committed = CommittedResponses {
                    replay: retained.into_reader(false),
                    first: payload,
                    frames,
                };
                return Ok(spawn_translation(
                    status,
                    content_type,
                    upstream,
                    Protocol::Responses,
                    output_protocol,
                    model,
                    include_usage,
                    idle_timeout_seconds,
                    crate::routing::timeouts::remaining_timeout(
                        total_timeout_seconds,
                        started.elapsed(),
                    ),
                    emit_precommit_comment,
                    false,
                    Some(Box::new(committed)),
                    timing,
                ));
            }
        }
    }
    Err(PrecommitFailure {
        failure_reason: Some("protocol_error"),
        status_code: 502,
        detail: "upstream Responses stream ended before real output or a completed terminal".into(),
    })
}

#[allow(clippy::too_many_arguments)]
fn spawn_translation(
    status: reqwest::StatusCode,
    content_type: String,
    stream: UpstreamStream,
    protocol: Protocol,
    output_protocol: OutputProtocol,
    model: String,
    include_usage: bool,
    idle_timeout_seconds: Option<f64>,
    total_timeout_seconds: Option<f64>,
    emit_precommit_comment: bool,
    require_terminal: bool,
    committed: Option<Box<CommittedResponses>>,
    timing: StreamTiming,
) -> Translation {
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(16);
    let (outcome_tx, outcome_rx) = oneshot::channel();
    tokio::spawn(async move {
        let total_deadline = positive_duration(total_timeout_seconds)
            .and_then(|duration| tokio::time::Instant::now().checked_add(duration));
        if emit_precommit_comment {
            let _ = send_downstream(&tx, Bytes::from_static(b":\n\n"), total_deadline).await;
        }
        let options = TranslationOptions {
            committed,
            include_usage,
            require_terminal,
            timing,
            timeouts: StreamTimeouts {
                idle: positive_duration(idle_timeout_seconds),
                total: total_deadline.map(|deadline| {
                    deadline.saturating_duration_since(tokio::time::Instant::now())
                }),
            },
        };
        let result = tokio::select! {
            () = tx.closed() => Ok(StreamOutcome {
                usage: (0, 0, 0), fact_usage: Default::default(), success: false,
                observational_only: false, status_code: 499,
                terminal_kind: Some("downstream_disconnected"), response_completed: (protocol == Protocol::Responses || output_protocol == OutputProtocol::Responses).then_some(false),
                failure_reason: Some("downstream_disconnected"), detail: "downstream disconnected".into(), first_output_ms: None, response_created_ms: None, first_text_ms: None,
            }),
            result = run_translation(
            stream,
            protocol,
            output_protocol,
            &model,
            &content_type,
            &tx,
            options,
        ) => result,
        };
        let mut outcome = match result {
            Ok(outcome) => outcome,
            Err(error) => {
                let payload = match output_protocol {
                    OutputProtocol::Chat => json!({"error":{"message":error}}),
                    OutputProtocol::Gemini => crate::protocols::gemini::error(502, &error),
                    OutputProtocol::Interactions { .. } => {
                        crate::protocols::interactions::stream_error(
                            502,
                            "Upstream stream did not complete successfully",
                        )
                    }
                    OutputProtocol::Responses => json!({
                        "type":"response.failed",
                        "response":{
                            "status":"failed",
                            "error":{"message":error,"type":"upstream_stream_error"}
                        }
                    }),
                };
                if !error.starts_with("downstream") {
                    // Reporting an error must not create a second unbounded
                    // wait after the total deadline has already expired.
                    let _ = send_wire_until(&tx, &payload, output_protocol, total_deadline).await;
                }
                StreamOutcome {
                    usage: (0, 0, 0),
                    fact_usage: Default::default(),
                    success: false,
                    observational_only: false,
                    status_code: if error.starts_with("downstream") {
                        499
                    } else {
                        502
                    },
                    failure_reason: Some(stream_failure_reason(&error)),
                    terminal_kind: Some(stream_failure_reason(&error)),
                    response_completed: (protocol == Protocol::Responses
                        || output_protocol == OutputProtocol::Responses)
                        .then_some(false),
                    detail: error,
                    first_output_ms: None,
                    response_created_ms: None,
                    first_text_ms: None,
                }
            }
        };
        if output_protocol == OutputProtocol::Chat && outcome.success {
            if let Err(error) =
                send_downstream(&tx, Bytes::from_static(b"data: [DONE]\n\n"), total_deadline).await
            {
                outcome.success = false;
                outcome.status_code = 499;
                outcome.failure_reason = Some(stream_failure_reason(&error));
                outcome.terminal_kind = outcome.failure_reason;
                outcome.detail = error;
            }
        }
        let _ = outcome_tx.send(outcome);
    });
    let mut output = Response::new(Body::from_stream(ReceiverStream::new(rx)));
    *output.status_mut() = status;
    output.headers_mut().insert(
        "content-type",
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    output.headers_mut().insert(
        "cache-control",
        HeaderValue::from_static("no-cache, no-transform"),
    );
    Translation {
        response: output,
        outcome: outcome_rx,
    }
}

async fn run_translation(
    stream: UpstreamStream,
    protocol: Protocol,
    output_protocol: OutputProtocol,
    model: &str,
    content_type: &str,
    tx: &mpsc::Sender<Result<Bytes, io::Error>>,
    options: TranslationOptions,
) -> Result<StreamOutcome, String> {
    let total = options.timeouts.total;
    let translation = run_translation_inner(
        stream,
        protocol,
        output_protocol,
        model,
        content_type,
        tx,
        options,
    );
    match total {
        Some(total) => tokio::time::timeout(total, translation)
            .await
            .map_err(|_| "upstream stream total timeout exceeded".to_owned())?,
        None => translation.await,
    }
}

async fn run_translation_inner(
    mut stream: UpstreamStream,
    protocol: Protocol,
    output_protocol: OutputProtocol,
    model: &str,
    content_type: &str,
    tx: &mpsc::Sender<Result<Bytes, io::Error>>,
    options: TranslationOptions,
) -> Result<StreamOutcome, String> {
    let mut state = StreamState::new_with_options(model, output_protocol, options.include_usage);
    state.require_terminal |= options.require_terminal;
    state.strict_summary = options.require_terminal;
    state.source_protocol = Some(protocol);
    state.timing = options.timing;
    let timeouts = options.timeouts;
    for event in state.start_chunks() {
        send_wire(tx, &event, output_protocol).await?;
    }
    let total_deadline = timeouts
        .total
        .map(|timeout| tokio::time::Instant::now() + timeout);
    if let Some(committed) = options.committed {
        committed
            .forward(&mut stream, &mut state, tx, timeouts.idle, total_deadline)
            .await?;
        state.finish_if_needed(tx).await?;
        return Ok(state.outcome());
    }
    if protocol == Protocol::AwsBedrock {
        let mut buffer = Vec::new();
        while let Some(chunk) =
            next_upstream_chunk(&mut stream, timeouts.idle, total_deadline).await?
        {
            buffer.extend_from_slice(
                &chunk.map_err(|error| format!("upstream transport error: {error}"))?,
            );
            drain_aws_frames(&mut buffer, &mut state, tx).await?;
            if buffer.len() > MAX_STREAM_FRAME_BYTES {
                return Err("AWS event-stream frame exceeded 1 MiB".into());
            }
        }
        if !buffer.is_empty() {
            return Err("AWS event-stream ended with an incomplete frame".into());
        }
        state.finish_if_needed(tx).await?;
        return Ok(state.outcome());
    }

    let sse = content_type.contains("text/event-stream")
        || matches!(
            protocol,
            Protocol::Responses | Protocol::Claude | Protocol::Cloudflare | Protocol::Chat
        );
    if sse {
        let mut buffer = Vec::new();
        while let Some(chunk) =
            next_upstream_chunk(&mut stream, timeouts.idle, total_deadline).await?
        {
            buffer.extend_from_slice(
                &chunk.map_err(|error| format!("upstream transport error: {error}"))?,
            );
            drain_sse_events(&mut buffer, protocol, &mut state, tx).await?;
            if state.stop_reading(protocol) {
                break;
            }
            if buffer.len() > MAX_STREAM_FRAME_BYTES {
                return Err("upstream SSE event exceeded 1 MiB".into());
            }
        }
        if !state.terminal && !buffer.iter().all(u8::is_ascii_whitespace) {
            drain_final_sse_event(&mut buffer, protocol, &mut state, tx).await?;
        }
    } else if protocol == Protocol::Cohere {
        let mut buffer = Vec::new();
        while let Some(chunk) =
            next_upstream_chunk(&mut stream, timeouts.idle, total_deadline).await?
        {
            buffer.extend_from_slice(
                &chunk.map_err(|error| format!("upstream transport error: {error}"))?,
            );
            while let Some(index) = buffer.iter().position(|byte| *byte == b'\n') {
                let line = buffer.drain(..=index).collect::<Vec<_>>();
                process_json_bytes(&line, protocol, &mut state, tx).await?;
            }
            if buffer.len() > MAX_STREAM_FRAME_BYTES {
                return Err("Cohere stream frame exceeded 1 MiB".into());
            }
        }
        process_json_bytes(&buffer, protocol, &mut state, tx).await?;
    } else {
        let mut framer = JsonObjectFramer::default();
        while let Some(chunk) =
            next_upstream_chunk(&mut stream, timeouts.idle, total_deadline).await?
        {
            for frame in framer
                .feed(&chunk.map_err(|error| format!("upstream transport error: {error}"))?)?
            {
                process_json_bytes(&frame, protocol, &mut state, tx).await?;
            }
        }
        framer.finish()?;
    }
    state.finish_if_needed(tx).await?;
    Ok(state.outcome())
}

async fn next_upstream_chunk<S>(
    stream: &mut S,
    idle_timeout: Option<Duration>,
    total_deadline: Option<tokio::time::Instant>,
) -> Result<Option<Result<Bytes, io::Error>>, String>
where
    S: Stream<Item = Result<Bytes, io::Error>> + Unpin,
{
    let total_remaining = total_deadline
        .map(|deadline| deadline.saturating_duration_since(tokio::time::Instant::now()));
    let timeout = match (idle_timeout, total_remaining) {
        (Some(idle), Some(total)) => Some(idle.min(total)),
        (Some(idle), None) => Some(idle),
        (None, Some(total)) => Some(total),
        (None, None) => None,
    };
    let Some(timeout) = timeout else {
        return Ok(stream.next().await);
    };
    if timeout.is_zero() {
        return Err("upstream stream total timeout exceeded".into());
    }
    tokio::time::timeout(timeout, stream.next())
        .await
        .map_err(|_| "upstream stream idle or total timeout exceeded".to_owned())
}

async fn drain_sse_events(
    buffer: &mut Vec<u8>,
    protocol: Protocol,
    state: &mut StreamState,
    tx: &mpsc::Sender<Result<Bytes, io::Error>>,
) -> Result<(), String> {
    while let Some((end, separator)) = next_event_boundary(buffer) {
        let event = buffer.drain(..end).collect::<Vec<_>>();
        buffer.drain(..separator);
        process_sse_event(&event, protocol, state, tx).await?;
        if state.stop_reading(protocol) {
            break;
        }
    }
    Ok(())
}

async fn drain_final_sse_event(
    buffer: &mut Vec<u8>,
    protocol: Protocol,
    state: &mut StreamState,
    tx: &mpsc::Sender<Result<Bytes, io::Error>>,
) -> Result<(), String> {
    let event = std::mem::take(buffer);
    process_sse_event(&event, protocol, state, tx).await
}

pub(crate) fn next_event_boundary(buffer: &[u8]) -> Option<(usize, usize)> {
    for index in 0..buffer.len().saturating_sub(1) {
        if buffer[index..].starts_with(b"\n\n") {
            return Some((index, 2));
        }
        if buffer[index..].starts_with(b"\r\n\r\n") {
            return Some((index, 4));
        }
    }
    None
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PrecommitDecision {
    Ignore,
    Retain { reasoning: bool, progress: bool },
    Commit,
}

#[cfg(test)]
fn classify_responses_precommit_event(event: &[u8]) -> Result<PrecommitDecision, PrecommitFailure> {
    match parse_precommit_event(event)? {
        Some(payload) => classify_precommit_payload(&payload, OutputProtocol::Chat),
        None => Ok(PrecommitDecision::Ignore),
    }
}

// Most events are one data line. Borrow that slice, especially for Base64
// images, and only allocate a joined string for multiline SSE.
fn sse_data(text: &str) -> std::borrow::Cow<'_, str> {
    let mut lines = text
        .split(['\r', '\n'])
        .filter_map(|line| line.strip_prefix("data:"))
        .map(str::trim_start);
    let mut data: std::borrow::Cow<str> =
        std::borrow::Cow::Borrowed(lines.next().unwrap_or_default());
    for line in lines {
        data.to_mut().push('\n');
        data.to_mut().push_str(line);
    }
    data
}

fn parse_precommit_event(event: &[u8]) -> Result<Option<Value>, PrecommitFailure> {
    let text = std::str::from_utf8(event).map_err(|_| PrecommitFailure {
        failure_reason: Some("protocol_error"),
        status_code: 502,
        detail: "upstream Responses SSE was not UTF-8 before commit".into(),
    })?;
    let data = sse_data(text);
    if data.trim().is_empty() {
        return Ok(None);
    }
    let declared_event = text
        .split(['\r', '\n'])
        .filter_map(|line| line.strip_prefix("event:"))
        .next_back()
        .map(str::trim);
    if data.trim() == "[DONE]" {
        return Err(PrecommitFailure {
            failure_reason: Some("protocol_error"),
            status_code: 502,
            detail: "upstream Responses stream emitted [DONE] before a terminal event".into(),
        });
    }
    let payload: Value = serde_json::from_str(&data).map_err(|error| PrecommitFailure {
        failure_reason: Some("protocol_error"),
        status_code: 502,
        detail: format!("decode upstream Responses precommit event: {error}"),
    })?;
    let event_type =
        payload
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| PrecommitFailure {
                failure_reason: Some("protocol_error"),
                status_code: 502,
                detail: "upstream Responses precommit event is missing a string type".into(),
            })?;
    if declared_event.is_some_and(|declared| declared != event_type) {
        return Err(PrecommitFailure {
                failure_reason: Some("protocol_error"),
            status_code: 502,
            detail: format!(
                "upstream Responses event field {declared_event:?} does not match payload type {event_type:?}"
            ),
        });
    }
    Ok(Some(payload))
}

fn classify_precommit_payload(
    payload: &Value,
    output_protocol: OutputProtocol,
) -> Result<PrecommitDecision, PrecommitFailure> {
    let event_type = payload["type"].as_str().expect("validated event type");
    if crate::protocols::responses::events::semantic_failure(event_type, payload) {
        validate_responses_terminal(event_type, payload)?;
        let (status_code, detail) =
            crate::protocols::responses::events::responses_semantic_error(payload, event_type);
        return Err(PrecommitFailure {
            failure_reason: Some(if status_code == 400 {
                "upstream_400"
            } else {
                crate::routing::health::semantic_reason(
                    payload,
                    status_code,
                    &detail,
                    "upstream_response_failed",
                )
            }),
            status_code,
            detail,
        });
    }
    match event_type {
        "response.created" | "response.in_progress" | "response.queued" | "keepalive" => {
            Ok(PrecommitDecision::Ignore)
        }
        "response.completed" => {
            validate_responses_terminal(event_type, payload)?;
            if !responses_completed_is_valid(payload) {
                return Err(PrecommitFailure {
                    failure_reason: Some("protocol_error"),
                    status_code: 502,
                    detail: "upstream Responses completed terminal is not valid".into(),
                });
            }
            if !payload
                .pointer("/response/output")
                .and_then(Value::as_array)
                .is_some_and(|items| {
                    items.iter().any(|item| {
                        if output_protocol == OutputProtocol::Chat
                            && item["type"] == "image_generation_call"
                        {
                            crate::protocols::conversion::response_image(item).is_some()
                        } else {
                            crate::protocols::responses::events::item_has_output(item)
                        }
                    })
                })
            {
                return Err(PrecommitFailure {
                    failure_reason: Some("protocol_error"),
                    status_code: 502,
                    detail: "upstream Responses completed without substantive output".into(),
                });
            }
            Ok(PrecommitDecision::Commit)
        }
        "response.incomplete" => Err(PrecommitFailure {
            failure_reason: Some("protocol_error"),
            status_code: 502,
            detail: "upstream Responses request ended incomplete before commit".into(),
        }),
        "response.output_item.added" | "response.output_item.done"
            if output_protocol == OutputProtocol::Chat
                && payload["item"]["type"] == "image_generation_call" =>
        {
            Ok(
                if event_type == "response.output_item.done"
                    && crate::protocols::conversion::response_image(&payload["item"]).is_some()
                {
                    PrecommitDecision::Commit
                } else {
                    PrecommitDecision::Ignore
                },
            )
        }
        _ => Ok(responses_event_precommit_decision(event_type, payload)),
    }
}

fn responses_completed_is_valid(payload: &Value) -> bool {
    payload
        .pointer("/response/status")
        .and_then(Value::as_str)
        .is_none_or(|status| status.eq_ignore_ascii_case("completed"))
        && payload
            .pointer("/response/error")
            .is_none_or(Value::is_null)
}

fn validate_responses_terminal(event_type: &str, payload: &Value) -> Result<(), PrecommitFailure> {
    if event_type.starts_with("response.") && !payload.get("response").is_some_and(Value::is_object)
    {
        return Err(PrecommitFailure {
            failure_reason: Some("protocol_error"),
            status_code: 502,
            detail: format!("upstream Responses {event_type} event is missing response"),
        });
    }
    if event_type == "error"
        && payload.get("error").is_none_or(Value::is_null)
        && !payload.get("message").is_some_and(Value::is_string)
    {
        return Err(PrecommitFailure {
            failure_reason: Some("protocol_error"),
            status_code: 502,
            detail: "upstream Responses error event is missing error".into(),
        });
    }
    Ok(())
}

fn responses_event_has_real_output(event_type: &str, payload: &Value) -> bool {
    crate::protocols::responses::events::has_real_output(event_type, payload)
}

fn responses_event_has_nonempty_output(event_type: &str, payload: &Value) -> bool {
    responses_event_has_output(event_type, payload, |value| !value.is_empty())
}

fn responses_event_has_output(
    event_type: &str,
    payload: &Value,
    has_text: fn(&str) -> bool,
) -> bool {
    match event_type {
        "response.output_text.delta"
        | "response.reasoning_summary_text.delta"
        | "response.reasoning_text.delta"
        | "response.function_call_arguments.delta" => payload
            .get("delta")
            .and_then(Value::as_str)
            .is_some_and(has_text),
        "response.output_item.added" => payload
            .get("item")
            .filter(|item| {
                matches!(
                    item.get("type").and_then(Value::as_str),
                    Some("function_call" | "tool_call")
                )
            })
            .is_some_and(|item| {
                ["name", "arguments", "call_id"].iter().any(|field| {
                    item.get(*field)
                        .and_then(Value::as_str)
                        .is_some_and(has_text)
                })
            }),
        "response.output_item.done" => payload
            .get("item")
            .is_some_and(|item| item_has_output(item, has_text)),
        "response.content_part.added" | "response.content_part.done" => payload
            .get("part")
            .is_some_and(|part| part_has_output(part, has_text)),
        event_type if event_type.starts_with("response.") && event_type.ends_with(".done") => {
            ["text", "refusal", "arguments"].iter().any(|field| {
                payload
                    .get(*field)
                    .and_then(Value::as_str)
                    .is_some_and(has_text)
            })
        }
        _ => false,
    }
}

fn responses_event_precommit_decision(event_type: &str, payload: &Value) -> PrecommitDecision {
    if crate::protocols::responses::events::is_reasoning_progress(event_type, payload) {
        PrecommitDecision::Retain {
            reasoning: true,
            // Match first_output_ms even when the upstream sends an entire
            // summary or opaque reasoning item instead of text deltas.
            progress: responses_event_has_real_output(event_type, payload),
        }
    } else if responses_event_has_real_output(event_type, payload) {
        PrecommitDecision::Commit
    } else if responses_event_has_nonempty_output(event_type, payload) {
        PrecommitDecision::Retain {
            reasoning: false,
            progress: false,
        }
    } else {
        PrecommitDecision::Ignore
    }
}

fn part_has_output(part: &Value, has_text: fn(&str) -> bool) -> bool {
    ["text", "refusal"].iter().any(|field| {
        part.get(*field)
            .and_then(Value::as_str)
            .is_some_and(has_text)
    })
}

fn item_has_output(item: &Value, has_text: fn(&str) -> bool) -> bool {
    if item
        .get("content")
        .and_then(Value::as_array)
        .is_some_and(|parts| parts.iter().any(|part| part_has_output(part, has_text)))
    {
        return true;
    }
    matches!(
        item.get("type").and_then(Value::as_str),
        Some("function_call" | "tool_call")
    ) && ["name", "arguments", "call_id"].iter().any(|field| {
        item.get(*field)
            .and_then(Value::as_str)
            .is_some_and(has_text)
    })
}

async fn process_sse_event(
    event: &[u8],
    protocol: Protocol,
    state: &mut StreamState,
    tx: &mpsc::Sender<Result<Bytes, io::Error>>,
) -> Result<(), String> {
    let text = std::str::from_utf8(event).map_err(|_| "upstream SSE was not UTF-8")?;
    let data = sse_data(text);
    if data.trim() == "[DONE]" {
        if let Some(output) = &mut state.interactions_output {
            output.input_done = true;
        }
        // Workers AI can use an SSE sentinel without a final JSON frame.
        if state.strict_summary && protocol == Protocol::Cloudflare {
            for chunk in state.finish_chunks_with_usage("stop", false) {
                send_wire(tx, &chunk, state.output_protocol).await?;
            }
        }
        return Ok(());
    }
    if data.trim().is_empty() {
        return Ok(());
    }
    if state.interactions_output.is_some() && protocol == Protocol::Responses {
        let payload: Value = serde_json::from_str(&data)
            .map_err(|error| format!("decode upstream Responses stream event: {error}"))?;
        if let Some(declared) = text.lines().find_map(|line| line.strip_prefix("event:")) {
            if payload["type"].as_str() != Some(declared.trim()) {
                return Err("upstream Responses event does not match payload type".into());
            }
        }
        return process_json_value(protocol, state, tx, payload).await;
    }
    process_json_bytes(data.as_bytes(), protocol, state, tx).await
}

async fn process_json_bytes(
    bytes: &[u8],
    protocol: Protocol,
    state: &mut StreamState,
    tx: &mpsc::Sender<Result<Bytes, io::Error>>,
) -> Result<(), String> {
    let bytes = trim_ascii(bytes);
    if bytes.is_empty() {
        return Ok(());
    }
    let value: Value = serde_json::from_slice(bytes)
        .map_err(|error| format!("decode upstream stream event: {error}"))?;
    process_json_value(protocol, state, tx, value).await
}

async fn process_json_value(
    protocol: Protocol,
    state: &mut StreamState,
    tx: &mpsc::Sender<Result<Bytes, io::Error>>,
    value: Value,
) -> Result<(), String> {
    state.timing.observe(protocol, &value);
    state.send_converted(protocol, &value, tx).await
}

// Only real upstream body text counts as first text. Role, usage, reasoning,
// tool arguments and synthetic downstream events are intentionally excluded.
pub(crate) fn text_output_value(protocol: Protocol, value: &Value) -> bool {
    let text = |v: Option<&Value>| v.and_then(Value::as_str).is_some_and(|s| !s.is_empty());
    match protocol {
        Protocol::Responses => {
            value.get("type").and_then(Value::as_str) == Some("response.output_text.delta")
                && value
                    .get("delta")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty())
        }
        Protocol::Chat => value
            .get("choices")
            .and_then(Value::as_array)
            .is_some_and(|cs| cs.iter().any(|c| text(c.pointer("/delta/content")))),
        Protocol::Claude | Protocol::VertexClaude | Protocol::AwsBedrock => {
            match value.get("type").and_then(Value::as_str) {
                Some("content_block_start") => {
                    value.pointer("/content_block/type").and_then(Value::as_str) == Some("text")
                        && text(value.pointer("/content_block/text"))
                }
                Some("content_block_delta") => {
                    value.pointer("/delta/type").and_then(Value::as_str) == Some("text_delta")
                        && text(value.pointer("/delta/text"))
                }
                _ => false,
            }
        }
        Protocol::Gemini => value
            .get("candidates")
            .and_then(Value::as_array)
            .is_some_and(|cs| {
                cs.iter().any(|c| {
                    c.pointer("/content/parts")
                        .and_then(Value::as_array)
                        .is_some_and(|ps| {
                            ps.iter().any(|p| {
                                p.get("thought").and_then(Value::as_bool) != Some(true)
                                    && text(p.get("text"))
                            })
                        })
                })
            }),
        Protocol::Cohere => {
            value.get("event_type").and_then(Value::as_str) == Some("text-generation")
                && text(value.get("text"))
        }
        Protocol::Cloudflare => text(value.get("response")),
    }
}

pub(crate) fn semantic_output_value(protocol: Protocol, value: &Value) -> bool {
    if protocol == Protocol::Responses {
        return responses_event_has_real_output(
            value
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default(),
            value,
        );
    }
    if text_output_value(protocol, value) {
        return true;
    }
    match protocol {
        Protocol::Claude | Protocol::VertexClaude | Protocol::AwsBedrock => {
            ["/delta/thinking", "/delta/partial_json"].iter().any(|p| {
                value
                    .pointer(p)
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
            }) || value.pointer("/content_block/type").and_then(Value::as_str) == Some("tool_use")
        }
        Protocol::Gemini => value
            .get("candidates")
            .and_then(Value::as_array)
            .is_some_and(|cs| {
                cs.iter().any(|c| {
                    c.pointer("/content/parts")
                        .and_then(Value::as_array)
                        .is_some_and(|ps| {
                            ps.iter().any(|p| {
                                p.get("functionCall").is_some()
                                    || p.get("text")
                                        .and_then(Value::as_str)
                                        .is_some_and(|s| !s.is_empty())
                            })
                        })
                })
            }),
        _ => value
            .get("choices")
            .and_then(Value::as_array)
            .is_some_and(|cs| {
                cs.iter().any(|c| {
                    c.pointer("/delta/reasoning_content")
                        .and_then(Value::as_str)
                        .is_some_and(|v| !v.is_empty())
                        || c.pointer("/delta/tool_calls")
                            .and_then(Value::as_array)
                            .is_some_and(|v| !v.is_empty())
                })
            }),
    }
}

// Keep the same decoder and resource claim through commit. In particular a
// transport read may end halfway through the event *after* the first output.
struct ResponseFrames {
    decoder: SseDecoder,
    budget: FrameBudget,
    pending: Bytes,
    eof: bool,
}

impl ResponseFrames {
    fn new(budget: FrameBudget) -> Self {
        Self {
            decoder: SseDecoder::new(0),
            budget,
            pending: Bytes::new(),
            eof: false,
        }
    }

    async fn next(
        &mut self,
        stream: &mut UpstreamStream,
        idle: Option<Duration>,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<Option<SseFrame>, PrecommitFailure> {
        use crate::protocols::responses::{passthrough::local_failure, PRECOMMIT_EVENT_LIMIT};
        loop {
            // Bound work and uncharged transport bytes between pool checks.
            let count = self.pending.len().min(64 * 1024);
            let mut input = &self.pending[..count];
            let frame = self
                .decoder
                .next_frame(&mut input, self.eof)
                .map_err(|detail| {
                    self.budget.event_limit();
                    PrecommitFailure {
                        status_code: 502,
                        failure_reason: Some(PRECOMMIT_EVENT_LIMIT),
                        detail,
                    }
                })?;
            self.pending = self.pending.slice(count - input.len()..);
            // A tiny suffix split from a large BytesMut otherwise pins the
            // entire allocation after the corresponding pool claim is released.
            if frame.as_ref().is_some_and(|f| f.wire.len() > 64 * 1024) {
                self.decoder.buffer = bytes::BytesMut::from(self.decoder.buffer.as_ref());
            }
            self.budget
                .track(self.decoder.buffer.len() + frame.as_ref().map_or(0, |f| f.wire.len()))
                .map_err(local_failure)?;
            if frame.is_some() || self.eof {
                return Ok(frame);
            }
            if self.pending.is_empty() {
                match next_upstream_chunk(stream, idle, deadline)
                    .await
                    .map_err(|detail| PrecommitFailure {
                        failure_reason: Some("transport_error"),
                        status_code: 504,
                        detail,
                    })? {
                    Some(Ok(chunk)) => self.pending = chunk,
                    Some(Err(error)) => {
                        return Err(PrecommitFailure {
                            failure_reason: Some("transport_error"),
                            status_code: 502,
                            detail: format!("upstream transport error: {error}"),
                        })
                    }
                    None => self.eof = true,
                }
            }
        }
    }
}

struct CommittedResponses {
    replay: Reader,
    first: Value,
    frames: ResponseFrames,
}

const STREAM_EVENT_ERROR: &str =
    "Responses SSE event exceeds the configured byte limit after output";
const STREAM_RESOURCE_ERROR: &str = "Local response buffer unavailable after output";
const REPLAY_ERROR: &str = "Local response replay failed";

impl CommittedResponses {
    async fn forward(
        self,
        stream: &mut UpstreamStream,
        state: &mut StreamState,
        tx: &mpsc::Sender<Result<Bytes, io::Error>>,
        idle: Option<Duration>,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<(), String> {
        use crate::protocols::responses::{PRECOMMIT_EVENT_LIMIT, PRECOMMIT_RESOURCE};
        let Self {
            mut replay,
            first,
            mut frames,
        } = self;
        let protocol = Protocol::Responses;
        // Replay only retained events. The first output was already parsed
        // and observed before commit, so never copy or parse that frame again.
        let mut decoder = SseDecoder::new(frames.decoder.max_event_bytes);
        while let Some(chunk) = replay.next().await.map_err(|_| REPLAY_ERROR)? {
            for frame in decoder.feed(&chunk).map_err(|_| REPLAY_ERROR)? {
                process_sse_event(frame.raw(), protocol, state, tx).await?;
            }
        }
        for frame in decoder.finish().map_err(|_| REPLAY_ERROR)? {
            process_sse_event(frame.raw(), protocol, state, tx).await?;
        }
        drop(decoder);
        drop(replay);
        state.send_converted(protocol, &first, tx).await?;
        drop(first);
        while !state.stop_reading(protocol) {
            let Some(frame) = frames
                .next(stream, idle, deadline)
                .await
                .map_err(|failure| match failure.failure_reason {
                    Some(PRECOMMIT_EVENT_LIMIT) => STREAM_EVENT_ERROR.to_owned(),
                    Some(PRECOMMIT_RESOURCE) => STREAM_RESOURCE_ERROR.to_owned(),
                    _ => failure.detail,
                })?
            else {
                break;
            };
            process_sse_event(frame.raw(), protocol, state, tx).await?;
        }
        Ok(())
    }
}

fn stream_failure_reason(detail: &str) -> &'static str {
    use crate::protocols::responses::{PRECOMMIT_RESOURCE, STREAM_EVENT_LIMIT, STREAM_RESOURCE};
    match detail {
        REPLAY_ERROR => return PRECOMMIT_RESOURCE,
        STREAM_EVENT_ERROR => return STREAM_EVENT_LIMIT,
        STREAM_RESOURCE_ERROR => return STREAM_RESOURCE,
        _ => {}
    }
    if detail.starts_with("downstream write timeout") {
        "downstream_write_timeout"
    } else if detail == "downstream disconnected" {
        "downstream_disconnected"
    } else if detail.starts_with("upstream transport error:")
        || detail.starts_with("upstream stream idle or total timeout")
        || detail.starts_with("upstream stream total timeout")
    {
        "transport_error"
    } else {
        "protocol_error"
    }
}

async fn drain_aws_frames(
    buffer: &mut Vec<u8>,
    state: &mut StreamState,
    tx: &mpsc::Sender<Result<Bytes, io::Error>>,
) -> Result<(), String> {
    loop {
        if buffer.len() < 12 {
            return Ok(());
        }
        let total = u32::from_be_bytes(buffer[0..4].try_into().expect("four bytes")) as usize;
        let headers = u32::from_be_bytes(buffer[4..8].try_into().expect("four bytes")) as usize;
        if !(16..=MAX_STREAM_FRAME_BYTES).contains(&total) || headers > total - 16 {
            return Err("invalid AWS event-stream frame length".into());
        }
        if buffer.len() < total {
            return Ok(());
        }
        let frame = buffer.drain(..total).collect::<Vec<_>>();
        let expected_prelude = u32::from_be_bytes(frame[8..12].try_into().expect("four bytes"));
        if crc32(&frame[..8]) != expected_prelude {
            return Err("invalid AWS event-stream prelude CRC".into());
        }
        let expected_message =
            u32::from_be_bytes(frame[total - 4..total].try_into().expect("four bytes"));
        if crc32(&frame[..total - 4]) != expected_message {
            return Err("invalid AWS event-stream message CRC".into());
        }
        let envelope: Value = serde_json::from_slice(&frame[12 + headers..total - 4])
            .map_err(|error| format!("decode AWS event envelope: {error}"))?;
        let Some(encoded) = envelope.get("bytes").and_then(Value::as_str) else {
            continue;
        };
        let decoded = BASE64
            .decode(encoded)
            .map_err(|_| "AWS event-stream bytes field is not valid base64")?;
        let payload: Value = serde_json::from_slice(&decoded)
            .map_err(|error| format!("decode AWS Bedrock event: {error}"))?;
        state.timing.observe(Protocol::Claude, &payload);
        let event_type = payload.get("type").and_then(Value::as_str);
        let chunks = match event_type {
            Some("message_delta") => {
                state.update_claude_usage(payload.get("usage"));
                Vec::new()
            }
            Some("message_stop") => Vec::new(),
            _ => state.convert(Protocol::Claude, &payload),
        };
        for chunk in chunks {
            send_wire(tx, &chunk, state.output_protocol).await?;
        }
        if let Some(metrics) = payload.get("amazon-bedrock-invocationMetrics") {
            state.prompt_tokens = number(metrics.get("inputTokenCount"));
            state.completion_tokens = number(metrics.get("outputTokenCount"));
            state.chat_usage = Some(json!({
                "prompt_tokens":state.prompt_tokens,
                "completion_tokens":state.completion_tokens,
                "total_tokens":state.prompt_tokens.saturating_add(state.completion_tokens),
            }));
            state
                .fact_usage
                .merge(crate::observability::usage::FactUsage::from_usage(
                    state.chat_usage.as_ref(),
                ));
            for chunk in state.finish_chunks_for_output("stop") {
                send_wire(tx, &chunk, state.output_protocol).await?;
            }
        }
    }
}

async fn send_wire(
    tx: &mpsc::Sender<Result<Bytes, io::Error>>,
    value: &Value,
    output_protocol: OutputProtocol,
) -> Result<(), String> {
    send_wire_until(tx, value, output_protocol, None).await
}

async fn send_wire_until(
    tx: &mpsc::Sender<Result<Bytes, io::Error>>,
    value: &Value,
    output_protocol: OutputProtocol,
    deadline: Option<tokio::time::Instant>,
) -> Result<(), String> {
    let mut wire = Vec::new();
    if matches!(output_protocol, OutputProtocol::Interactions { .. }) {
        crate::protocols::interactions::sse_frame(&mut wire, value)
            .map_err(|error| error.to_string())?;
        return send_downstream(tx, Bytes::from(wire), deadline).await;
    }
    if output_protocol == OutputProtocol::Responses {
        if let Some(event_type) = value.get("type").and_then(Value::as_str) {
            wire.extend_from_slice(b"event: ");
            wire.extend_from_slice(event_type.as_bytes());
            wire.push(b'\n');
        }
    }
    wire.extend_from_slice(b"data: ");
    serde_json::to_writer(&mut wire, value).map_err(|error| error.to_string())?;
    wire.extend_from_slice(b"\n\n");
    send_downstream(tx, Bytes::from(wire), deadline).await
}

async fn send_downstream(
    tx: &mpsc::Sender<Result<Bytes, io::Error>>,
    bytes: Bytes,
    deadline: Option<tokio::time::Instant>,
) -> Result<(), String> {
    let timeout = crate::transport::body::downstream_write_timeout();
    let timeout = deadline.map_or(timeout, |deadline| {
        timeout.min(deadline.saturating_duration_since(tokio::time::Instant::now()))
    });
    tokio::time::timeout(timeout, tx.send(Ok(bytes)))
        .await
        .map_err(|_| "downstream write timeout exceeded".to_owned())?
        .map_err(|_| "downstream disconnected".to_owned())
}

enum GeminiResponseTail {
    Delta(&'static str, String),
    Tool(usize),
}

enum ClaudeToolBlock {
    // Server tools execute upstream. Their JSON deltas must never become
    // client calls, even when their block index matches a client tool index.
    Server,
    Client {
        tool_index: usize,
        // Some relays send the entire input in the start frame. Standard
        // Messages streams send {} there and the real JSON in later deltas.
        initial_input: Option<String>,
    },
}

struct StreamState {
    source_protocol: Option<Protocol>,
    id: String,
    model: String,
    created: u64,
    next_tool_index: usize,
    tools: HashMap<String, usize>,
    claude_tool_blocks: HashMap<u64, ClaudeToolBlock>,
    gemini_tools: crate::providers::gemini_tools::StreamTools,
    gemini_response_tail: Vec<GeminiResponseTail>,
    gemini_response_tail_bytes: usize,
    gemini_has_output: bool,
    response_tool_output_indexes: HashMap<u64, usize>,
    response_refusal_emitted: bool,
    response_parts: HashSet<(u64, u64)>,
    response_item_parts: HashSet<(String, u64)>,
    prompt_tokens: i64,
    completion_tokens: i64,
    chat_usage: Option<Value>,
    fact_usage: crate::observability::usage::FactUsage,
    terminal: bool,
    require_terminal: bool,
    strict_summary: bool,
    claude_message_stop: bool,
    failure: Option<PrecommitFailure>,
    output_protocol: OutputProtocol,
    include_usage: bool,
    responses: ResponsesOutputState,
    gemini_output: crate::protocols::gemini::OutputState,
    interactions_output: Option<crate::protocols::interactions::TextOutput>,
    timing: StreamTiming,
}

impl StreamState {
    fn stop_reading(&self, protocol: Protocol) -> bool {
        (protocol == Protocol::Responses && self.terminal)
            || (matches!(protocol, Protocol::Claude | Protocol::VertexClaude)
                && self.failure.is_some())
            || self
                .interactions_output
                .as_ref()
                .is_some_and(|output| output.input_done || self.failure.is_some())
    }

    fn new_with_options(model: &str, output_protocol: OutputProtocol, include_usage: bool) -> Self {
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        Self {
            source_protocol: None,
            id: format!("chatcmpl-{created}"),
            model: model.to_owned(),
            created,
            next_tool_index: 0,
            tools: HashMap::new(),
            claude_tool_blocks: HashMap::new(),
            gemini_tools: Default::default(),
            gemini_response_tail: Vec::new(),
            gemini_response_tail_bytes: 0,
            gemini_has_output: false,
            response_tool_output_indexes: HashMap::new(),
            response_refusal_emitted: false,
            response_parts: HashSet::new(),
            response_item_parts: HashSet::new(),
            prompt_tokens: 0,
            completion_tokens: 0,
            chat_usage: None,
            fact_usage: Default::default(),
            terminal: false,
            require_terminal: matches!(
                output_protocol,
                OutputProtocol::Gemini | OutputProtocol::Interactions { .. }
            ),
            strict_summary: false,
            claude_message_stop: false,
            failure: None,
            output_protocol,
            include_usage,
            responses: ResponsesOutputState::new(model, created),
            gemini_output: Default::default(),
            interactions_output: matches!(output_protocol, OutputProtocol::Interactions { .. })
                .then(|| crate::protocols::interactions::TextOutput::new(model)),
            timing: StreamTiming::new(tokio::time::Instant::now()),
        }
    }

    fn start_chunks(&mut self) -> Vec<Value> {
        if let Some(output) = &self.interactions_output {
            vec![output.created()]
        } else if self.output_protocol == OutputProtocol::Responses {
            self.responses.start_chunks()
        } else {
            Vec::new()
        }
    }

    fn convert(&mut self, protocol: Protocol, value: &Value) -> Vec<Value> {
        self.require_terminal |= protocol == Protocol::Gemini;
        self.responses.complete_tool_deltas = protocol == Protocol::Gemini;
        if let Some(output) = &mut self.interactions_output {
            let usage = match protocol {
                Protocol::Responses => value.pointer("/response/usage"),
                Protocol::Gemini => value.get("usageMetadata"),
                Protocol::Claude | Protocol::VertexClaude | Protocol::AwsBedrock => value
                    .get("usage")
                    .or_else(|| value.pointer("/message/usage")),
                _ => value.get("usage"),
            };
            output
                .usage
                .extend(crate::protocols::interactions::from_wire_usage(usage));
            self.fact_usage
                .merge(crate::observability::usage::FactUsage::from_usage(usage));
            if self.failure.is_some() {
                return Vec::new();
            }
            if protocol == Protocol::Gemini
                && crate::protocols::interactions::gemini_non_text(value)
            {
                return self.interactions_failure(502, "Upstream returned non-text content");
            }
        }
        if self.strict_summary
            && protocol == Protocol::Gemini
            && (value
                .pointer("/candidates/0/finishReason")
                .and_then(Value::as_str)
                .is_some_and(|reason| reason != "STOP")
                || value
                    .pointer("/candidates/0/content/parts")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .any(|part| {
                        part.get("inlineData").is_some() || part.get("functionCall").is_some()
                    }))
        {
            return self.gemini_failure(crate::protocols::gemini::ChatResponseError::invalid(
                "Expected a complete text summary",
            ));
        }
        if (protocol == Protocol::Gemini
            || matches!(
                self.output_protocol,
                OutputProtocol::Gemini | OutputProtocol::Interactions { .. }
            ))
            && value.get("error").is_some_and(|error| !error.is_null())
        {
            let error = &value["error"];
            let status = error
                .get("status_code")
                .or_else(|| error.get("code"))
                .and_then(Value::as_u64)
                .filter(|code| (400..600).contains(code))
                .unwrap_or(502) as u16;
            let detail = error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("Upstream stream failed")
                .to_owned();
            self.failure = Some(PrecommitFailure {
                status_code: status,
                detail: detail.clone(),
                failure_reason: Some("upstream_response_failed"),
            });
            self.terminal = true;
            if self.output_protocol == OutputProtocol::Gemini {
                return vec![crate::protocols::gemini::error(status, &detail)];
            }
            let mut preserved = error.clone();
            if let Some(fields) = preserved.as_object_mut() {
                fields.entry("status_code").or_insert(json!(status));
            }
            return self.encode_chunks(vec![json!({"error":preserved})]);
        }
        if protocol == Protocol::Gemini && self.output_protocol == OutputProtocol::Gemini {
            self.gemini(value);
            return vec![value.clone()];
        }
        let chunks = match protocol {
            Protocol::Chat => self.chat(value),
            Protocol::Responses => self.responses(value),
            Protocol::Gemini => self.gemini(value),
            Protocol::Claude => self.claude(value),
            Protocol::VertexClaude => self.claude(value),
            Protocol::Cohere => self.cohere(value),
            Protocol::Cloudflare => self.cloudflare(value),
            Protocol::AwsBedrock => Vec::new(),
        };
        self.encode_chunks(chunks)
    }

    fn chat(&mut self, value: &Value) -> Vec<Value> {
        if let Some(id) = value.get("id").and_then(Value::as_str) {
            self.id = id.to_owned();
        }
        if let Some(usage) = value.get("usage").filter(|usage| usage.is_object()) {
            self.fact_usage
                .merge(crate::observability::usage::FactUsage::from_usage(Some(
                    usage,
                )));
            self.prompt_tokens = number(usage.get("prompt_tokens"));
            self.completion_tokens = number(usage.get("completion_tokens"));
            self.chat_usage = Some(usage.clone());
        }
        if value
            .pointer("/choices/0/finish_reason")
            .is_some_and(|value| !value.is_null())
        {
            self.terminal = true;
        }
        vec![value.clone()]
    }

    fn encode_chunks(&mut self, chunks: Vec<Value>) -> Vec<Value> {
        if let Some(output) = &mut self.interactions_output {
            let mut events = Vec::new();
            for chunk in chunks {
                if !chunk["error"].is_null() {
                    let code = chunk["error"]["status_code"]
                        .as_u64()
                        .or_else(|| chunk["error"]["code"].as_u64())
                        .filter(|code| (400..600).contains(code))
                        .unwrap_or(502) as u16;
                    events.push(crate::protocols::interactions::stream_error(
                        code,
                        "Upstream stream failed",
                    ));
                    break;
                }
                let delta = &chunk["choices"][0]["delta"];
                if crate::protocols::interactions::chat_non_text(delta) {
                    events.extend(
                        self.interactions_failure(502, "Upstream returned non-text content"),
                    );
                    break;
                }
                if let Some(text) = delta["content"].as_str() {
                    events.extend(output.delta(text));
                }
                if matches!(
                    self.output_protocol,
                    OutputProtocol::Interactions { summaries: true }
                ) {
                    if let Some(summary) = delta["interactions_summary"].as_str() {
                        events.extend(output.summary(summary));
                    }
                }
                if let Some(reason) = chunk
                    .pointer("/choices/0/finish_reason")
                    .and_then(Value::as_str)
                {
                    match crate::protocols::interactions::output_status(reason) {
                        Ok(status) => output.terminal = Some(status),
                        Err(detail) => {
                            events.extend(self.interactions_failure(502, detail));
                            break;
                        }
                    }
                }
            }
            return events;
        }
        if self.output_protocol == OutputProtocol::Gemini {
            let mut output = Vec::new();
            for chunk in chunks {
                match self.gemini_output.encode(&chunk, &self.model) {
                    Ok(events) => output.extend(events),
                    Err(detail) => {
                        self.failure = Some(PrecommitFailure {
                            status_code: 502,
                            detail: detail.clone(),
                            failure_reason: Some("protocol_error"),
                        });
                        self.terminal = true;
                        output.push(crate::protocols::gemini::error(502, &detail));
                        break;
                    }
                }
            }
            return output;
        }
        if self.output_protocol == OutputProtocol::Chat {
            chunks
        } else {
            chunks
                .iter()
                .flat_map(|chunk| self.responses.encode_chat_chunk(chunk))
                .collect()
        }
    }

    fn interactions_failure(&mut self, status: u16, detail: &str) -> Vec<Value> {
        self.terminal = true;
        self.failure = Some(PrecommitFailure {
            status_code: status,
            detail: detail.into(),
            failure_reason: Some("protocol_error"),
        });
        vec![crate::protocols::interactions::stream_error(status, detail)]
    }

    // Responses repeats output in *.done events and in the terminal snapshot.
    // Deduplicate by logical position / item, never by keeping image bytes.
    fn mark_response_part(&mut self, id: &Value, index: Option<u64>, part: u64) -> bool {
        let id = id.as_str().filter(|id| !id.is_empty() && id.len() <= 256);
        let index = index.or_else(|| id.is_none().then_some(0));
        let new_position = index.is_none_or(|i| self.response_parts.insert((i, part)));
        let new_id = id.is_none_or(|id| self.response_item_parts.insert((id.into(), part)));
        new_id && new_position
    }

    // Serialize one slice at a time under downstream backpressure. In
    // particular, avoid a second image-sized Vec of owned JSON deltas.
    async fn send_content(
        &self,
        mut text: &str,
        tx: &mpsc::Sender<Result<Bytes, io::Error>>,
    ) -> Result<(), String> {
        while !text.is_empty() {
            let mut end = text.len().min(64 * 1024);
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            let chunk = self.chunk(json!({"content":&text[..end]}), None, None);
            send_wire(tx, &chunk, OutputProtocol::Chat).await?;
            text = &text[end..];
        }
        Ok(())
    }

    async fn send_response_item(
        &mut self,
        item: &Value,
        index: Option<u64>,
        tx: &mpsc::Sender<Result<Bytes, io::Error>>,
    ) -> Result<(), String> {
        if let Some(parts) = crate::protocols::conversion::response_image(item) {
            if self.mark_response_part(&item["id"], index, u64::MAX) {
                for part in parts {
                    self.send_content(part, tx).await?;
                }
            }
        } else if item["type"] == "message" {
            for (pos, part) in item["content"].as_array().into_iter().flatten().enumerate() {
                if let Some(text) = part["text"]
                    .as_str()
                    .or_else(|| part["output_text"].as_str())
                {
                    if !text.is_empty() && self.mark_response_part(&item["id"], index, pos as u64) {
                        self.send_content(text, tx).await?;
                    }
                }
            }
        }
        Ok(())
    }

    async fn send_converted(
        &mut self,
        protocol: Protocol,
        value: &Value,
        tx: &mpsc::Sender<Result<Bytes, io::Error>>,
    ) -> Result<(), String> {
        if protocol == Protocol::Responses && self.output_protocol == OutputProtocol::Chat {
            match value["type"].as_str() {
                Some("response.output_text.delta" | "response.output_text.done") => {
                    let delta = value["type"] == "response.output_text.delta";
                    let text = value[if delta { "delta" } else { "text" }]
                        .as_str()
                        .unwrap_or_default();
                    if !text.is_empty() {
                        let first = self.mark_response_part(
                            &value["item_id"],
                            value["output_index"].as_u64(),
                            value["content_index"].as_u64().unwrap_or_default(),
                        );
                        if delta || first {
                            self.send_content(text, tx).await?;
                        }
                    }
                    return Ok(());
                }
                Some("response.output_item.done") => {
                    return self
                        .send_response_item(&value["item"], value["output_index"].as_u64(), tx)
                        .await;
                }
                Some("response.completed") if responses_completed_is_valid(value) => {
                    for (index, item) in value["response"]["output"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .enumerate()
                    {
                        self.send_response_item(item, Some(index as u64), tx)
                            .await?;
                    }
                    // Fall through for refusal, finish reason and usage.
                }
                _ => {}
            }
        }
        for chunk in self.convert(protocol, value) {
            send_wire(tx, &chunk, self.output_protocol).await?;
        }
        Ok(())
    }

    fn responses(&mut self, value: &Value) -> Vec<Value> {
        let event = value
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        match event {
            "response.completed" | "response.incomplete"
                if self.interactions_output.is_some()
                    && crate::protocols::interactions::responses_reason(&value["response"])
                        .is_ok() =>
            {
                let response = &value["response"];
                let reason =
                    crate::protocols::interactions::responses_reason(response).expect("checked");
                let normalized =
                    crate::protocols::conversion::responses_to_chat(response, &self.model);
                let mut chunks = Vec::new();
                if self
                    .interactions_output
                    .as_ref()
                    .is_some_and(|o| !o.emitted_summary)
                    && matches!(
                        self.output_protocol,
                        OutputProtocol::Interactions { summaries: true }
                    )
                {
                    chunks.extend(
                        crate::protocols::interactions::responses_summaries(response).map(|text| {
                            self.chunk(json!({"interactions_summary":text}), None, None)
                        }),
                    );
                }
                if self
                    .interactions_output
                    .as_ref()
                    .is_some_and(|o| !o.emitted_text)
                {
                    if let Some(text) = normalized
                        .pointer("/choices/0/message/content")
                        .and_then(Value::as_str)
                    {
                        chunks.push(self.chunk(json!({"content":text}), None, None));
                    }
                }
                if let Some(usage) = response.get("usage").filter(|u| u.is_object()) {
                    let mapped = responses_usage_to_chat(Some(usage));
                    self.prompt_tokens = number(mapped.get("prompt_tokens"));
                    self.completion_tokens = number(mapped.get("completion_tokens"));
                    self.chat_usage = Some(mapped);
                }
                chunks.extend(self.finish_chunks_with_usage(reason, false));
                chunks
            }
            "response.completed" | "response.incomplete" if self.interactions_output.is_some() => {
                self.responses_failure(value, event)
            }
            "response.output_text.delta" => value
                .get("delta")
                .and_then(Value::as_str)
                .map(|text| vec![self.chunk(json!({"content":text}), None, None)])
                .unwrap_or_default(),
            "response.refusal.delta" if self.output_protocol == OutputProtocol::Chat => value
                .get("delta")
                .and_then(Value::as_str)
                .filter(|text| !text.trim().is_empty())
                .map(|text| {
                    self.response_refusal_emitted = true;
                    vec![self.chunk(json!({"refusal":text}), None, None)]
                })
                .unwrap_or_default(),
            "response.reasoning_summary_text.delta" if self.interactions_output.is_some() => value
                .get("delta")
                .and_then(Value::as_str)
                .map(|text| vec![self.chunk(json!({"interactions_summary":text}), None, None)])
                .unwrap_or_default(),
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => value
                .get("delta")
                .and_then(Value::as_str)
                .map(|text| vec![self.chunk(json!({"reasoning_content":text}), None, None)])
                .unwrap_or_default(),
            "response.output_item.added"
                if value.pointer("/item/type").and_then(Value::as_str) == Some("function_call") =>
            {
                let call_id = value.pointer("/item/call_id").and_then(Value::as_str);
                let item_id = value.pointer("/item/id").and_then(Value::as_str);
                let output_index = value.get("output_index").and_then(Value::as_u64);
                let index = self.responses_tool_index(call_id, item_id, output_index);
                let emitted_call_id = call_id.or(item_id).unwrap_or("call");
                vec![self.chunk(
                    json!({"tool_calls":[{"index":index,"id":emitted_call_id,"type":"function","function":{"name":value.pointer("/item/name").cloned().unwrap_or(Value::Null),"arguments":""}}]}),
                    None,
                    None,
                )]
            }
            "response.function_call_arguments.delta" => {
                let call_id = value.get("call_id").and_then(Value::as_str);
                let item_id = value.get("item_id").and_then(Value::as_str);
                let output_index = value.get("output_index").and_then(Value::as_u64);
                let index = self.responses_tool_index(call_id, item_id, output_index);
                vec![self.chunk(
                    json!({"tool_calls":[{"index":index,"function":{"arguments":value.get("delta").cloned().unwrap_or(Value::String(String::new()))}}]}),
                    None,
                    None,
                )]
            }
            "response.completed" if responses_completed_is_valid(value) => {
                if let Some(source_usage) = value
                    .pointer("/response/usage")
                    .filter(|usage| usage.is_object())
                {
                    let usage = responses_usage_to_chat(Some(source_usage));
                    self.fact_usage
                        .merge(crate::observability::usage::FactUsage::from_usage(Some(
                            &usage,
                        )));
                    self.prompt_tokens = number(usage.get("prompt_tokens"));
                    self.completion_tokens = number(usage.get("completion_tokens"));
                    self.chat_usage = Some(usage);
                }
                let mut chunks = Vec::new();
                if self.output_protocol == OutputProtocol::Chat && !self.response_refusal_emitted {
                    if let Some(refusal) =
                        crate::protocols::conversion::responses_refusal(&value["response"])
                    {
                        chunks.push(self.chunk(json!({"refusal":refusal}), None, None));
                    }
                }
                chunks.extend(self.finish_chunks_with_usage(
                    if self.tools.is_empty() {
                        "stop"
                    } else {
                        "tool_calls"
                    },
                    false,
                ));
                chunks
            }
            "response.completed" => self.responses_failure(value, "response.failed"),
            "response.failed" | "error" => self.responses_failure(value, event),
            _ => Vec::new(),
        }
    }

    fn responses_failure(&mut self, value: &Value, event_type: &str) -> Vec<Value> {
        let (status_code, detail) =
            crate::protocols::responses::events::responses_semantic_error(value, event_type);
        self.terminal = true;
        self.failure = Some(PrecommitFailure {
            failure_reason: Some(crate::routing::health::semantic_reason(
                value,
                status_code,
                &detail,
                "upstream_response_failed",
            )),
            status_code,
            detail: detail.clone(),
        });
        vec![json!({"error":{
            "message":detail,
            "type":value.pointer("/response/error/type").or_else(|| value.pointer("/error/type")).cloned().unwrap_or(Value::String("upstream_error".into())),
            "code":value.pointer("/response/error/code").or_else(|| value.pointer("/error/code")).cloned().unwrap_or(Value::Null),
            "status_code":status_code,
        }})]
    }

    fn gemini(&mut self, value: &Value) -> Vec<Value> {
        use crate::protocols::gemini::{
            chat_prompt_block, finish_chat_response, ChatResponseError,
        };

        let native = self.output_protocol == OutputProtocol::Gemini;
        if self.failure.is_some() {
            return Vec::new();
        }
        if !native {
            if let Some(error) = chat_prompt_block(value) {
                return self.gemini_failure(error);
            }
        }
        let mut output = Vec::new();
        for part in value
            .pointer("/candidates/0/content/parts")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                self.gemini_has_output |= !text.trim().is_empty();
                let field = if part.get("thought").and_then(Value::as_bool) == Some(true) {
                    if self.interactions_output.is_some() {
                        "interactions_summary"
                    } else {
                        "reasoning_content"
                    }
                } else {
                    "content"
                };
                if let Err(error) = self.gemini_delta(field, text, &mut output) {
                    return self.gemini_failure(error);
                }
            }
            if !native && part.get("functionCall").is_some() {
                match self.gemini_tools.push(part) {
                    Ok(Some(index)) if self.output_protocol == OutputProtocol::Responses => {
                        self.gemini_response_tail
                            .push(GeminiResponseTail::Tool(index));
                    }
                    Ok(_) => {}
                    Err(detail) => return self.gemini_failure(ChatResponseError::invalid(detail)),
                }
            }
            if let Some(data) = part
                .pointer("/inlineData/data")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                self.gemini_has_output = true;
                if let Some(signature) = part
                    .get("thoughtSignature")
                    .or_else(|| part.get("thought_signature"))
                    .and_then(Value::as_str)
                {
                    crate::providers::gemini::cache_gemini_image_thought_signature(data, signature);
                }
                let mime = part
                    .pointer("/inlineData/mimeType")
                    .and_then(Value::as_str)
                    .unwrap_or("image/png");
                if let Err(error) = self.gemini_delta(
                    "content",
                    &format!("\n![image](data:{mime};base64,{data})"),
                    &mut output,
                ) {
                    return self.gemini_failure(error);
                }
            }
        }
        let reason = value
            .pointer("/candidates/0/finishReason")
            .and_then(Value::as_str);
        let finished =
            reason.is_some() || (native && value.pointer("/promptFeedback/blockReason").is_some());
        let finish = if finished {
            let parts = self.gemini_tools.take();
            let finish = if native {
                crate::protocols::gemini::chat_finish_reason(reason.unwrap_or("SAFETY"))
            } else {
                match finish_chat_response(
                    reason.unwrap_or("STOP"),
                    !parts.is_empty() || !self.tools.is_empty(),
                    self.gemini_has_output,
                ) {
                    Ok(finish) => finish,
                    Err(error) => return self.gemini_failure(error),
                }
            };
            let mut tools = Vec::with_capacity(parts.len());
            for part in parts {
                let call = &part["functionCall"];
                let Some(name) = call
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| !name.trim().is_empty())
                else {
                    return self.gemini_failure(ChatResponseError::invalid(
                        "Gemini returned a function call without a name",
                    ));
                };
                let call_id = match crate::providers::gemini_tools::call_id(
                    call.get("id").and_then(Value::as_str),
                    part.get("thoughtSignature")
                        .or_else(|| part.get("thought_signature"))
                        .and_then(Value::as_str),
                    self.next_tool_index + 1,
                ) {
                    Ok(id) => id,
                    Err(detail) => return self.gemini_failure(ChatResponseError::invalid(detail)),
                };
                let index = self.tool_index(&call_id);
                tools.push(self.chunk(json!({"tool_calls":[{"index":index,"id":call_id,"type":"function","function":{
                    "name":name,
                    "arguments":serde_json::to_string(call.get("args").unwrap_or(&json!({}))).unwrap_or_else(|_| "{}".into())}}]}), None, None));
            }
            if self.output_protocol == OutputProtocol::Responses {
                let mut tools: Vec<_> = tools.into_iter().map(Some).collect();
                for part in std::mem::take(&mut self.gemini_response_tail) {
                    output.push(match part {
                        GeminiResponseTail::Delta(field, text) => {
                            self.chunk(json!({field:text}), None, None)
                        }
                        GeminiResponseTail::Tool(index) => tools[index].take().expect("first tool"),
                    });
                }
                self.gemini_response_tail_bytes = 0;
            } else {
                output.extend(tools);
            }
            Some(finish)
        } else {
            None
        };
        if let Some(usage) = value
            .get("usageMetadata")
            .filter(|usage| native || usage.as_object().is_some_and(|fields| !fields.is_empty()))
        {
            self.prompt_tokens = number(usage.get("promptTokenCount"));
            self.completion_tokens =
                number(usage.get("candidatesTokenCount")) + number(usage.get("thoughtsTokenCount"));
            self.fact_usage
                .merge(crate::observability::usage::FactUsage::from_usage(Some(
                    usage,
                )));
            self.chat_usage = Some(gemini_usage_to_chat(usage));
            // Gemini may report its final usage after the candidate finish frame.
            output.push(json!({"choices":[],"usage":self.chat_usage}));
        }
        if let Some(finish) = finish {
            output.extend(self.finish_chunks_with_usage(finish, native));
        }
        output
    }

    fn gemini_delta(
        &mut self,
        field: &'static str,
        text: &str,
        output: &mut Vec<Value>,
    ) -> Result<(), crate::protocols::gemini::ChatResponseError> {
        // A native call's ID can depend on late thought-signature frames. Once
        // one is buffered, keep later parts behind it for the Responses wire.
        // Text before the first call continues to stream immediately.
        if self.gemini_response_tail.is_empty() {
            output.push(self.chunk(json!({field:text}), None, None));
        } else if !text.is_empty() {
            self.gemini_response_tail_bytes += text.len();
            if self.gemini_response_tail_bytes > MAX_STREAM_FRAME_BYTES
                || self.gemini_response_tail.len() >= 4096
            {
                return Err(crate::protocols::gemini::ChatResponseError::invalid(
                    "Gemini output after a tool call exceeded its bounded buffer",
                ));
            }
            self.gemini_response_tail
                .push(GeminiResponseTail::Delta(field, text.to_owned()));
        }
        Ok(())
    }

    fn gemini_failure(&mut self, error: crate::protocols::gemini::ChatResponseError) -> Vec<Value> {
        self.terminal = true;
        let (kind, code) = if error.reason == "gemini_prompt_blocked" {
            ("invalid_request_error", "gemini_prompt_blocked")
        } else {
            ("upstream_protocol_error", "gemini_invalid_response")
        };
        self.failure = Some(PrecommitFailure {
            status_code: error.status,
            detail: error.detail.clone(),
            failure_reason: Some(error.reason),
        });
        vec![
            json!({"error":{"message":error.detail,"type":kind,"code":code,"status_code":error.status}}),
        ]
    }

    fn claude_tool_error(&mut self) -> Vec<Value> {
        let detail = "Invalid Messages tool block sequence";
        self.terminal = true;
        self.failure = Some(PrecommitFailure {
            status_code: 502,
            detail: detail.into(),
            failure_reason: Some("protocol_error"),
        });
        vec![json!({"error":{"message":detail,"type":"upstream_protocol_error","status_code":502}})]
    }

    fn claude_tool_start(&mut self, value: &Value) -> Vec<Value> {
        let block = &value["content_block"];
        let Some(block_index) = value["index"].as_u64() else {
            return self.claude_tool_error();
        };
        if self.claude_tool_blocks.contains_key(&block_index) {
            return self.claude_tool_error();
        }
        if block["type"] == "server_tool_use" {
            self.claude_tool_blocks
                .insert(block_index, ClaudeToolBlock::Server);
            return Vec::new();
        }
        let (Some(call_id), Some(name)) = (block["id"].as_str(), block["name"].as_str()) else {
            return self.claude_tool_error();
        };
        if call_id.trim().is_empty() || name.trim().is_empty() || self.tools.contains_key(call_id) {
            return self.claude_tool_error();
        }
        // Claude counts every content block, including text and thinking.
        // Chat and Responses count only client tool calls.
        let index = self.tool_index(call_id);
        self.claude_tool_blocks.insert(
            block_index,
            ClaudeToolBlock::Client {
                tool_index: index,
                initial_input: block
                    .get("input")
                    .filter(|v| v.is_object())
                    .map(Value::to_string),
            },
        );
        vec![self.chunk(
            json!({"tool_calls":[{"index":index,"id":call_id,"type":"function","function":{"name":name,"arguments":""}}]}),
            None,
            None,
        )]
    }

    fn claude_arguments(&self, index: usize, arguments: &str) -> Vec<Value> {
        vec![self.chunk(
            json!({"tool_calls":[{"index":index,"function":{"arguments":arguments}}]}),
            None,
            None,
        )]
    }

    fn claude(&mut self, value: &Value) -> Vec<Value> {
        if self.failure.is_some() {
            return Vec::new();
        }
        let event = value
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if let Some(output) = &mut self.interactions_output {
            if event == "message_stop" {
                output.input_done = true;
                self.claude_message_stop = true;
                return Vec::new();
            }
        }
        if self.strict_summary {
            if event == "message_stop" {
                self.claude_message_stop = true;
            }
            if value
                .pointer("/delta/stop_reason")
                .and_then(Value::as_str)
                .is_some_and(|reason| !matches!(reason, "end_turn" | "stop_sequence"))
            {
                return vec![json!({"error":{"message":"Expected a complete text summary"}})];
            }
        }
        match event {
            "message_start" => {
                if let Some(id) = value.pointer("/message/id").and_then(Value::as_str) {
                    self.id = id.to_owned();
                }
                self.update_claude_usage(value.pointer("/message/usage"));
                vec![self.chunk(json!({"role":"assistant"}), None, None)]
            }
            "content_block_start" => {
                match value.pointer("/content_block/type").and_then(Value::as_str) {
                    Some("tool_use" | "server_tool_use") => self.claude_tool_start(value),
                    Some("thinking") => value
                        .pointer("/content_block/thinking")
                        .and_then(Value::as_str)
                        .filter(|text| !text.is_empty())
                        .map(|text| vec![self.chunk(json!({"reasoning_content":text}), None, None)])
                        .unwrap_or_default(),
                    _ => value
                        .pointer("/content_block/text")
                        .and_then(Value::as_str)
                        .filter(|text| !text.is_empty())
                        .map(|text| vec![self.chunk(json!({"content":text}), None, None)])
                        .unwrap_or_default(),
                }
            }
            "content_block_delta" => match value.pointer("/delta/type").and_then(Value::as_str) {
                Some("text_delta") => value
                    .pointer("/delta/text")
                    .and_then(Value::as_str)
                    .map(|text| vec![self.chunk(json!({"content":text}), None, None)])
                    .unwrap_or_default(),
                Some("thinking_delta") => value
                    .pointer("/delta/thinking")
                    .and_then(Value::as_str)
                    .map(|text| vec![self.chunk(json!({"reasoning_content":text}), None, None)])
                    .unwrap_or_default(),
                Some("input_json_delta") => {
                    let Some(block) = value["index"]
                        .as_u64()
                        .and_then(|i| self.claude_tool_blocks.get_mut(&i))
                    else {
                        return self.claude_tool_error();
                    };
                    let ClaudeToolBlock::Client {
                        tool_index,
                        initial_input,
                    } = block
                    else {
                        return Vec::new();
                    };
                    let Some(part) = value["delta"]["partial_json"].as_str() else {
                        return self.claude_tool_error();
                    };
                    if !part.is_empty() {
                        *initial_input = None;
                    }
                    let index = *tool_index;
                    self.claude_arguments(index, part)
                }
                _ => Vec::new(),
            },
            "content_block_stop" => {
                match value["index"]
                    .as_u64()
                    .and_then(|i| self.claude_tool_blocks.remove(&i))
                {
                    Some(ClaudeToolBlock::Client {
                        tool_index,
                        initial_input: Some(input),
                    }) => self.claude_arguments(tool_index, &input),
                    _ => Vec::new(),
                }
            }
            "message_delta" => {
                self.update_claude_usage(value.get("usage"));
                value
                    .pointer("/delta/stop_reason")
                    .and_then(Value::as_str)
                    .map(|reason| {
                        self.finish_chunks(match reason {
                            "tool_use" => "tool_calls",
                            "max_tokens" => "length",
                            "refusal" => "content_filter",
                            _ => "stop",
                        })
                    })
                    .unwrap_or_default()
            }
            "message_stop" => self.finish_chunks(if self.tools.is_empty() {
                "stop"
            } else {
                "tool_calls"
            }),
            "error" => vec![
                json!({"error":{"message":value.pointer("/error/message").and_then(Value::as_str).unwrap_or("Anthropic stream error")}}),
            ],
            _ => self.vertex_claude_fallback(value),
        }
    }

    fn vertex_claude_fallback(&mut self, value: &Value) -> Vec<Value> {
        let mut output = Vec::new();
        collect_named_text(value, "text", &mut |text| {
            output.push(self.chunk(json!({"content":text}), None, None));
        });
        if find_key(value, "finishReason").is_some() || find_key(value, "stop_reason").is_some() {
            output.extend(self.finish_chunks(if self.tools.is_empty() {
                "stop"
            } else {
                "tool_calls"
            }));
        }
        output
    }

    fn cohere(&mut self, value: &Value) -> Vec<Value> {
        if value.get("event_type").and_then(Value::as_str) == Some("text-generation") {
            return value
                .get("text")
                .and_then(Value::as_str)
                .map(|text| vec![self.chunk(json!({"content":text}), None, None)])
                .unwrap_or_default();
        }
        if self.strict_summary {
            let ended = value["event_type"] == "stream-end" || value["is_finished"] == true;
            if !ended {
                return Vec::new();
            }
            if value["finish_reason"] != "COMPLETE" {
                return self.finish_chunks_with_usage("length", false);
            }
            self.chat_usage = value
                .pointer("/response/meta/billed_units")
                .or_else(|| value.pointer("/meta/billed_units"))
                .filter(|usage| usage.is_object())
                .cloned();
            return self.finish_chunks_with_usage("stop", false);
        }
        if value.get("is_finished").and_then(Value::as_bool) == Some(true) {
            self.prompt_tokens = number(value.pointer("/meta/billed_units/input_tokens"));
            self.completion_tokens = number(value.pointer("/meta/billed_units/output_tokens"));
            self.chat_usage = Some(json!({
                "prompt_tokens":self.prompt_tokens,
                "completion_tokens":self.completion_tokens,
                "total_tokens":self.prompt_tokens.saturating_add(self.completion_tokens),
            }));
            self.fact_usage
                .merge(crate::observability::usage::FactUsage::from_usage(
                    self.chat_usage.as_ref(),
                ));
            return self.finish_chunks("stop");
        }
        Vec::new()
    }

    fn cloudflare(&mut self, value: &Value) -> Vec<Value> {
        if self.strict_summary {
            if value["success"] == false
                || !value["error"].is_null()
                || value["errors"].as_array().is_some_and(|v| !v.is_empty())
            {
                return vec![json!({"error":{"message":"Summary generation failed"}})];
            }
            if let Some(usage) = value.get("usage").filter(|usage| usage.is_object()) {
                self.chat_usage = Some(usage.clone());
            }
            if value["finish_reason"]
                .as_str()
                .is_some_and(|reason| reason != "stop")
            {
                return self.finish_chunks_with_usage("length", false);
            }
        }
        let text = value
            .get("response")
            .or_else(|| value.pointer("/result/response"))
            .and_then(Value::as_str);
        let mut output = text
            .map(|text| vec![self.chunk(json!({"content":text}), None, None)])
            .unwrap_or_default();
        if value.get("done").and_then(Value::as_bool) == Some(true)
            || matches!(
                value.get("event").and_then(Value::as_str),
                Some("done" | "completed")
            )
        {
            output.extend(self.finish_chunks_with_usage("stop", !self.strict_summary));
        }
        output
    }

    fn tool_index(&mut self, id: &str) -> usize {
        if let Some(index) = self.tools.get(id) {
            return *index;
        }
        let index = self.next_tool_index;
        self.next_tool_index += 1;
        self.tools.insert(id.to_owned(), index);
        index
    }

    fn responses_tool_index(
        &mut self,
        call_id: Option<&str>,
        item_id: Option<&str>,
        output_index: Option<u64>,
    ) -> usize {
        let existing = call_id
            .and_then(|id| self.tools.get(id).copied())
            .or_else(|| item_id.and_then(|id| self.tools.get(id).copied()))
            .or_else(|| {
                output_index
                    .and_then(|index| self.response_tool_output_indexes.get(&index).copied())
            });
        let index = existing.unwrap_or_else(|| {
            let index = self.next_tool_index;
            self.next_tool_index += 1;
            index
        });
        for id in [call_id, item_id].into_iter().flatten() {
            if !id.is_empty() {
                self.tools.insert(id.to_owned(), index);
            }
        }
        if let Some(output_index) = output_index {
            self.response_tool_output_indexes
                .insert(output_index, index);
        }
        index
    }

    fn update_claude_usage(&mut self, usage: Option<&Value>) {
        let Some(usage) = usage.filter(|usage| usage.is_object()) else {
            return;
        };
        self.fact_usage
            .merge(crate::observability::usage::FactUsage::from_usage(Some(
                usage,
            )));
        let mut merged = self.chat_usage.take().unwrap_or_else(|| json!({}));
        merge_usage_objects(&mut merged, usage);
        let mapped = claude_usage_to_chat(&merged);
        self.prompt_tokens = number(mapped.get("prompt_tokens"));
        self.completion_tokens = number(mapped.get("completion_tokens"));
        self.chat_usage = Some(mapped);
    }

    fn chunk(&self, delta: Value, finish_reason: Option<&str>, usage: Option<Value>) -> Value {
        let mut chunk = json!({
            "id":self.id,
            "object":"chat.completion.chunk",
            "created":self.created,
            "model":self.model,
            "choices":[{"index":0,"delta":delta,"finish_reason":finish_reason}],
        });
        if let Some(usage) = usage {
            chunk
                .as_object_mut()
                .expect("chunk object")
                .insert("usage".into(), usage);
        } else if self.output_protocol == OutputProtocol::Chat && self.include_usage {
            chunk
                .as_object_mut()
                .expect("chunk object")
                .insert("usage".into(), Value::Null);
        }
        chunk
    }

    fn finish_chunks(&mut self, reason: &str) -> Vec<Value> {
        self.finish_chunks_with_usage(reason, true)
    }

    fn finish_chunks_with_usage(&mut self, reason: &str, synthesize_usage: bool) -> Vec<Value> {
        if self.terminal {
            return Vec::new();
        }
        self.terminal = true;
        let usage = self.chat_usage.clone().unwrap_or_else(|| {
            json!({
                "prompt_tokens":self.prompt_tokens,
                "completion_tokens":self.completion_tokens,
                "total_tokens":self.prompt_tokens.saturating_add(self.completion_tokens),
            })
        });
        if matches!(
            self.output_protocol,
            OutputProtocol::Responses | OutputProtocol::Gemini
        ) {
            return vec![self.chunk(json!({}), Some(reason), Some(usage))];
        }
        let emit_final_usage =
            (self.include_usage && synthesize_usage) || self.chat_usage.is_some();
        let mut chunks = vec![self.chunk(json!({}), Some(reason), None)];
        if emit_final_usage {
            chunks.push(json!({
                "id":self.id,
                "object":"chat.completion.chunk",
                "created":self.created,
                "model":self.model,
                "choices":[],
                "usage":usage,
            }));
        }
        chunks
    }

    fn finish_chunks_for_output(&mut self, reason: &str) -> Vec<Value> {
        let chunks = self.finish_chunks(reason);
        self.encode_chunks(chunks)
    }

    fn usage(&self) -> (i64, i64, i64) {
        (
            self.prompt_tokens,
            self.completion_tokens,
            self.chat_usage
                .as_ref()
                .map(|usage| number(usage.get("total_tokens")))
                .unwrap_or_else(|| self.prompt_tokens.saturating_add(self.completion_tokens)),
        )
    }

    fn outcome(&self) -> StreamOutcome {
        let status = self
            .interactions_output
            .as_ref()
            .and_then(|output| output.terminal);
        let complete = status.is_none_or(|s| s == "completed");
        match &self.failure {
            Some(failure) => StreamOutcome {
                observational_only: false,
                usage: self.usage(),
                fact_usage: self.fact_usage.clone(),
                success: false,
                status_code: failure.status_code,
                detail: failure.detail.clone(),
                failure_reason: failure.failure_reason,
                terminal_kind: Some(match failure.failure_reason {
                    Some("upstream_response_failed") => "semantic_failure",
                    Some(reason) if crate::routing::health::semantic_fault(reason).is_some() => {
                        "semantic_failure"
                    }
                    Some("transport_error") => "transport_error",
                    Some("downstream_disconnected") => "downstream_disconnected",
                    _ => "protocol_error",
                }),
                response_completed: (self.source_protocol == Some(Protocol::Responses)
                    || self.output_protocol == OutputProtocol::Responses)
                    .then_some(false),
                first_output_ms: self.timing.first_output_ms,
                response_created_ms: self.timing.response_created_ms,
                first_text_ms: self.timing.first_text_ms,
            },
            None => StreamOutcome {
                observational_only: false,
                usage: self.usage(),
                fact_usage: self.fact_usage.clone(),
                success: complete,
                status_code: 200,
                detail: String::new(),
                failure_reason: None,
                terminal_kind: match status {
                    Some("failed") => Some("semantic_failure"),
                    Some(kind) => Some(kind),
                    None => self.terminal.then_some("completed"),
                },
                response_completed: (self.source_protocol == Some(Protocol::Responses)
                    || self.output_protocol == OutputProtocol::Responses)
                    .then_some(self.terminal && complete)
                    .or_else(|| self.interactions_output.as_ref().map(|_| complete)),
                first_output_ms: self.timing.first_output_ms,
                response_created_ms: self.timing.response_created_ms,
                first_text_ms: self.timing.first_text_ms,
            },
        }
    }

    async fn finish_if_needed(
        &mut self,
        tx: &mpsc::Sender<Result<Bytes, io::Error>>,
    ) -> Result<(), String> {
        if let Some(output) = &self.interactions_output {
            if self.failure.is_some() {
                return Ok(());
            }
            if matches!(
                self.source_protocol,
                Some(Protocol::Claude | Protocol::VertexClaude | Protocol::AwsBedrock)
            ) && !self.claude_message_stop
            {
                return Err("Upstream Messages stream ended before message_stop".into());
            }
            let status = output
                .terminal
                .ok_or("upstream stream ended without a valid terminal event")?;
            for event in output.finish(status) {
                send_wire(tx, &event, self.output_protocol).await?;
            }
            return Ok(());
        }
        if self.strict_summary
            && matches!(
                self.source_protocol,
                Some(Protocol::Claude | Protocol::AwsBedrock)
            )
            && !self.claude_message_stop
        {
            return Err("upstream stream ended without message_stop".into());
        }
        if self.require_terminal && !self.terminal {
            return Err("upstream stream ended without a terminal event".into());
        }
        if !self.terminal && !self.timing.routing_output_seen {
            return Err("upstream stream ended before real output or a terminal event".into());
        }
        if self.output_protocol == OutputProtocol::Responses {
            for chunk in self.responses.finish(self.terminal) {
                send_wire(tx, &chunk, self.output_protocol).await?;
            }
            self.terminal = true;
            return Ok(());
        }
        for chunk in self.finish_chunks_for_output(if self.tools.is_empty() {
            "stop"
        } else {
            "tool_calls"
        }) {
            send_wire(tx, &chunk, self.output_protocol).await?;
        }
        Ok(())
    }
}

struct ResponsesOutputState {
    id: String,
    model: String,
    created: u64,
    sequence: u64,
    next_output_index: usize,
    message: Option<ResponsesTextItem>,
    messages: Vec<ResponsesTextItem>,
    next_message_phase: Option<String>,
    reasoning: Option<ResponsesReasoningItem>,
    reasonings: Vec<ResponsesReasoningItem>,
    trailing_reasoning: String,
    tools: HashMap<usize, ResponsesToolItem>,
    prompt_tokens: i64,
    completion_tokens: i64,
    reported_usage: Option<Value>,
    finish_reason: Option<String>,
    settlement_receipt: Option<Value>,
    complete_tool_deltas: bool,
    completed: bool,
}

#[derive(Clone)]
struct ResponsesTextItem {
    output_index: usize,
    id: String,
    text: String,
    phase: Option<String>,
}

#[derive(Clone)]
struct ResponsesReasoningItem {
    output_index: usize,
    id: String,
    text: String,
}

#[derive(Clone)]
struct ResponsesToolItem {
    output_index: usize,
    id: String,
    call_id: String,
    name: String,
    arguments: String,
    done: bool,
}

impl ResponsesOutputState {
    fn new(model: &str, created: u64) -> Self {
        let unique = crate::runtime::clock::unix_nanos();
        Self {
            id: format!("resp_{unique:x}"),
            model: model.to_owned(),
            created,
            sequence: 0,
            next_output_index: 0,
            message: None,
            messages: Vec::new(),
            next_message_phase: None,
            reasoning: None,
            reasonings: Vec::new(),
            trailing_reasoning: String::new(),
            tools: HashMap::new(),
            prompt_tokens: 0,
            completion_tokens: 0,
            reported_usage: None,
            finish_reason: None,
            settlement_receipt: None,
            complete_tool_deltas: false,
            completed: false,
        }
    }

    fn start_chunks(&mut self) -> Vec<Value> {
        let response = self.response("in_progress", Vec::new(), false);
        vec![
            self.event("response.created", json!({"response":response.clone()})),
            self.event("response.in_progress", json!({"response":response})),
        ]
    }

    fn encode_chat_chunk(&mut self, chunk: &Value) -> Vec<Value> {
        if self.completed {
            return Vec::new();
        }
        if let Some(error) = chunk.get("error") {
            self.completed = true;
            let response = json!({
                "id":self.id,
                "object":"response",
                "created_at":self.created,
                "status":"failed",
                "model":self.model,
                "output":self.completed_output(),
                "error":error,
                "incomplete_details":Value::Null,
            });
            return vec![self.event("response.failed", json!({"response":response}))];
        }
        if let Some(usage) = chunk.get("usage").filter(|value| value.is_object()) {
            self.prompt_tokens = number(usage.get("prompt_tokens"));
            self.completion_tokens = number(usage.get("completion_tokens"));
            self.reported_usage = Some(usage.clone());
            if let Some(receipt) = usage.get("oaix_settlement_receipt") {
                self.settlement_receipt = Some(receipt.clone());
            }
        }
        if let Some(reason) = chunk
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
        {
            self.finish_reason = Some(reason.to_owned());
        }

        let mut output = Vec::new();
        let delta = chunk
            .pointer("/choices/0/delta")
            .filter(|value| value.is_object());
        if let Some(phase) = delta
            .and_then(|value| value.get("phase"))
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
        {
            if let Some(message) = &mut self.message {
                message.phase = Some(phase.to_owned());
            } else {
                self.next_message_phase = Some(phase.to_owned());
            }
        }
        if let Some(reasoning) = delta
            .and_then(|value| value.get("reasoning_content"))
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
        {
            if self.message.is_some() {
                // Reasoning does not determine the phase of a preceding
                // message. Keep it behind that message until it can close.
                self.trailing_reasoning.push_str(reasoning);
            } else {
                self.reasoning_delta(reasoning, &mut output);
            }
        }
        if let Some(text) = delta
            .and_then(|value| value.get("content"))
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
        {
            self.close_reasoning(&mut output);
            output.extend(self.ensure_message_started());
            let item = self.message.as_mut().expect("message item");
            item.text.push_str(text);
            let output_index = item.output_index;
            let item_id = item.id.clone();
            output.push(self.event(
                "response.output_text.delta",
                json!({
                    "output_index":output_index,
                    "item_id":item_id,
                    "content_index":0,
                    "delta":text,
                    "logprobs":[],
                }),
            ));
        }
        for tool in delta
            .and_then(|value| value.get("tool_calls"))
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let index = tool.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            let call_id = tool.get("id").and_then(Value::as_str);
            let name = tool.pointer("/function/name").and_then(Value::as_str);
            let arguments = tool
                .pointer("/function/arguments")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if !self.tools.contains_key(&index) {
                self.close_message(true, false, &mut output);
                self.flush_reasoning(&mut output);
                output.extend(self.ensure_tool_started(index, call_id, name));
            }
            let item = self.tools.get_mut(&index).expect("tool item");
            if let Some(call_id) = call_id.filter(|value| !value.is_empty()) {
                item.call_id = call_id.to_owned();
            }
            if let Some(name) = name.filter(|value| !value.is_empty()) {
                item.name = name.to_owned();
            }
            item.arguments.push_str(arguments);
            let output_index = item.output_index;
            let item_id = item.id.clone();
            if !arguments.is_empty() {
                output.push(self.event(
                    "response.function_call_arguments.delta",
                    json!({
                        "output_index":output_index,
                        "item_id":item_id,
                        "delta":arguments,
                    }),
                ));
            }
            // Native Gemini calls reach this encoder only after the terminal
            // frame has validated the full arguments and late signatures.
            // Close them in item order before later text is streamed.
            if self.complete_tool_deltas {
                self.close_tool(index, &mut output);
            }
        }

        output
    }

    fn ensure_message_started(&mut self) -> Vec<Value> {
        if self.message.is_some() {
            return Vec::new();
        }
        let output_index = self.take_output_index();
        let id = format!("msg_{}_{output_index}", self.id.trim_start_matches("resp_"));
        let phase = self.next_message_phase.take();
        let mut item = json!({
            "id":id,
            "type":"message",
            "status":"in_progress",
            "role":"assistant",
            "content":[],
        });
        if let Some(phase) = &phase {
            item["phase"] = json!(phase);
        }
        self.message = Some(ResponsesTextItem {
            output_index,
            id: id.clone(),
            text: String::new(),
            phase,
        });
        vec![
            self.event(
                "response.output_item.added",
                json!({"output_index":output_index,"item":item}),
            ),
            self.event(
                "response.content_part.added",
                json!({
                    "output_index":output_index,
                    "item_id":id,
                    "content_index":0,
                    "part":{"type":"output_text","text":"","annotations":[],"logprobs":[]},
                }),
            ),
        ]
    }

    fn ensure_reasoning_started(&mut self) -> Vec<Value> {
        if self.reasoning.is_some() {
            return Vec::new();
        }
        let output_index = self.take_output_index();
        let id = format!("rs_{}_{output_index}", self.id.trim_start_matches("resp_"));
        self.reasoning = Some(ResponsesReasoningItem {
            output_index,
            id: id.clone(),
            text: String::new(),
        });
        vec![
            self.event(
                "response.output_item.added",
                json!({
                    "output_index":output_index,
                    "item":{"id":id,"type":"reasoning","status":"in_progress","summary":[]},
                }),
            ),
            self.event(
                "response.reasoning_summary_part.added",
                json!({
                    "output_index":output_index,
                    "item_id":id,
                    "summary_index":0,
                    "part":{"type":"summary_text","text":""},
                }),
            ),
        ]
    }

    fn reasoning_delta(&mut self, text: &str, output: &mut Vec<Value>) {
        output.extend(self.ensure_reasoning_started());
        let item = self.reasoning.as_mut().expect("reasoning item");
        item.text.push_str(text);
        let payload = json!({
            "output_index":item.output_index,
            "item_id":item.id,
            "summary_index":0,
            "delta":text,
        });
        output.push(self.event("response.reasoning_summary_text.delta", payload));
    }

    fn ensure_tool_started(
        &mut self,
        index: usize,
        call_id: Option<&str>,
        name: Option<&str>,
    ) -> Vec<Value> {
        if self.tools.contains_key(&index) {
            return Vec::new();
        }
        let output_index = self.take_output_index();
        let suffix = self.id.trim_start_matches("resp_");
        let id = format!("fc_{suffix}_{index}");
        let call_id = call_id
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("call_{suffix}_{index}"));
        let name = name.unwrap_or_default().to_owned();
        self.tools.insert(
            index,
            ResponsesToolItem {
                output_index,
                id: id.clone(),
                call_id: call_id.clone(),
                name: name.clone(),
                arguments: String::new(),
                done: false,
            },
        );
        vec![self.event(
            "response.output_item.added",
            json!({
                "output_index":output_index,
                "item":{
                    "id":id,
                    "type":"function_call",
                    "status":"in_progress",
                    "call_id":call_id,
                    "name":name,
                    "arguments":"",
                },
            }),
        )]
    }

    fn close_reasoning(&mut self, output: &mut Vec<Value>) {
        if let Some(reasoning) = self.reasoning.take() {
            let output_index = reasoning.output_index;
            let item_id = reasoning.id.clone();
            let text = reasoning.text.clone();
            output.push(self.event(
                "response.reasoning_summary_text.done",
                json!({"output_index":output_index,"item_id":item_id,"summary_index":0,"text":text}),
            ));
            output.push(self.event(
                "response.reasoning_summary_part.done",
                json!({
                    "output_index":output_index,
                    "item_id":item_id,
                    "summary_index":0,
                    "part":{"type":"summary_text","text":text},
                }),
            ));
            output.push(self.event(
                "response.output_item.done",
                json!({"output_index":output_index,"item":self.reasoning_value(&reasoning)}),
            ));
            self.reasonings.push(reasoning);
        }
    }

    fn flush_reasoning(&mut self, output: &mut Vec<Value>) {
        let text = std::mem::take(&mut self.trailing_reasoning);
        if !text.is_empty() {
            // Keep emitted events under the same per-frame budget as the
            // incoming SSE. Chunk at UTF-8 boundaries even for escaped text.
            let mut rest = text.as_str();
            while !rest.is_empty() {
                let mut end = rest.len().min(MAX_STREAM_FRAME_BYTES / 8);
                while !rest.is_char_boundary(end) {
                    end -= 1;
                }
                let (delta, tail) = rest.split_at(end);
                self.reasoning_delta(delta, output);
                rest = tail;
            }
        }
        self.close_reasoning(output);
    }

    fn close_message(&mut self, continues: bool, clean_finish: bool, output: &mut Vec<Value>) {
        if let Some(mut message) = self.message.take() {
            if message.phase.is_none() {
                message.phase = crate::protocols::conversion::assistant_phase(
                    &message.text,
                    None,
                    continues,
                    clean_finish,
                )
                .map(str::to_owned);
            }
            let output_index = message.output_index;
            let item_id = message.id.clone();
            let text = message.text.clone();
            output.push(self.event(
                "response.output_text.done",
                json!({
                    "output_index":output_index,
                    "item_id":item_id,
                    "content_index":0,
                    "text":text,
                    "logprobs":[],
                }),
            ));
            output.push(self.event(
                "response.content_part.done",
                json!({
                    "output_index":output_index,
                    "item_id":item_id,
                    "content_index":0,
                    "part":{"type":"output_text","text":text,"annotations":[],"logprobs":[]},
                }),
            ));
            output.push(self.event(
                "response.output_item.done",
                json!({"output_index":output_index,"item":self.message_value(&message)}),
            ));
            self.messages.push(message);
        }
    }

    fn finish(&mut self, terminal_seen: bool) -> Vec<Value> {
        if self.completed {
            return Vec::new();
        }
        self.completed = true;
        let mut output = Vec::new();
        let reason = self.finish_reason.as_deref();
        let handing_off = matches!(reason, Some("tool_calls" | "function_call"));
        let clean_finish = terminal_seen && !matches!(reason, Some("length" | "content_filter"));
        self.close_message(handing_off, clean_finish, &mut output);
        self.flush_reasoning(&mut output);
        let mut tools: Vec<_> = self
            .tools
            .iter()
            .map(|(index, item)| (item.output_index, *index))
            .collect();
        tools.sort_unstable();
        for (_, index) in tools {
            self.close_tool(index, &mut output);
        }
        let response = self.response("completed", self.completed_output(), true);
        let event = if response["status"] == "incomplete" {
            "response.incomplete"
        } else {
            "response.completed"
        };
        output.push(self.event(event, json!({"response":response})));
        output
    }

    fn close_tool(&mut self, index: usize, output: &mut Vec<Value>) {
        let tool = self.tools.get_mut(&index).expect("tool item");
        if tool.done {
            return;
        }
        tool.done = true;
        let output_index = tool.output_index;
        let arguments =
            json!({"output_index":output_index,"item_id":tool.id,"arguments":tool.arguments});
        let item = json!({"output_index":output_index,"item":Self::tool_value(tool)});
        output.push(self.event("response.function_call_arguments.done", arguments));
        output.push(self.event("response.output_item.done", item));
    }

    fn take_output_index(&mut self) -> usize {
        let index = self.next_output_index;
        self.next_output_index += 1;
        index
    }

    fn event(&mut self, event_type: &str, mut payload: Value) -> Value {
        let sequence = self.sequence;
        self.sequence += 1;
        let object = payload.as_object_mut().expect("event payload object");
        object.insert("type".into(), Value::String(event_type.to_owned()));
        object.insert("sequence_number".into(), json!(sequence));
        payload
    }

    fn response(&self, status: &str, output: Vec<Value>, include_usage: bool) -> Value {
        let mut response = json!({
            "id":self.id,
            "object":"response",
            "created_at":self.created,
            "status":status,
            "model":self.model,
            "output":output,
            "output_text":self.messages.iter().chain(self.message.iter()).map(|item| item.text.as_str()).collect::<String>(),
            "usage":include_usage.then(|| crate::protocols::conversion::translated_responses_usage(
                self.prompt_tokens, self.completion_tokens, self.reported_usage.as_ref(),
            )),
            "error":Value::Null,
            "incomplete_details":Value::Null,
        });
        if include_usage {
            if let Some(reason @ ("length" | "content_filter")) = self.finish_reason.as_deref() {
                response["status"] = json!("incomplete");
                response["incomplete_details"] = json!({"reason":if reason == "length" { "max_output_tokens" } else { "content_filter" }});
            }
            if let Some(receipt) = &self.settlement_receipt {
                response["usage"]["oaix_settlement_receipt"] = receipt.clone();
            }
        }
        response
    }

    fn completed_output(&self) -> Vec<Value> {
        let mut output = Vec::new();
        for reasoning in self.reasonings.iter().chain(self.reasoning.iter()) {
            output.push((reasoning.output_index, self.reasoning_value(reasoning)));
        }
        for message in self.messages.iter().chain(self.message.iter()) {
            output.push((message.output_index, self.message_value(message)));
        }
        for tool in self.tools.values() {
            output.push((tool.output_index, Self::tool_value(tool)));
        }
        output.sort_by_key(|(index, _)| *index);
        output.into_iter().map(|(_, value)| value).collect()
    }

    fn message_value(&self, item: &ResponsesTextItem) -> Value {
        let mut value = json!({
            "id":item.id,
            "type":"message",
            "status":"completed",
            "role":"assistant",
            "content":[{
                "type":"output_text",
                "text":item.text,
                "annotations":[],
                "logprobs":[],
            }],
        });
        if let Some(phase) = &item.phase {
            value["phase"] = json!(phase);
        }
        value
    }

    fn reasoning_value(&self, item: &ResponsesReasoningItem) -> Value {
        json!({
            "id":item.id,
            "type":"reasoning",
            "status":"completed",
            "summary":[{"type":"summary_text","text":item.text}],
        })
    }

    fn tool_value(item: &ResponsesToolItem) -> Value {
        json!({
            "id":item.id,
            "type":"function_call",
            "status":"completed",
            "call_id":item.call_id,
            "name":item.name,
            "arguments":item.arguments,
        })
    }
}

fn number(value: Option<&Value>) -> i64 {
    value
        .and_then(|value| {
            value.as_i64().or_else(|| {
                value
                    .as_u64()
                    .map(|value| i64::try_from(value).unwrap_or(i64::MAX))
            })
        })
        .filter(|value| *value >= 0)
        .unwrap_or(0)
}

fn merge_usage_objects(target: &mut Value, source: &Value) {
    let Some(source) = source.as_object() else {
        return;
    };
    let Some(target) = target.as_object_mut() else {
        *target = Value::Object(source.clone());
        return;
    };
    for (key, value) in source {
        if value.is_object() && target.get(key).is_some_and(Value::is_object) {
            merge_usage_objects(target.get_mut(key).expect("existing object"), value);
        } else if value.is_number() && target.get(key).is_some_and(Value::is_number) {
            let retained = number(target.get(key)).max(number(Some(value)));
            target.insert(key.clone(), json!(retained));
        } else {
            target.insert(key.clone(), value.clone());
        }
    }
}

pub(crate) fn claude_usage_to_chat(usage: &Value) -> Value {
    let mut mapped = usage.clone();
    if !mapped.is_object() {
        mapped = json!({});
    }
    let prompt_tokens = number(
        usage
            .get("input_tokens")
            .or_else(|| usage.get("prompt_tokens")),
    );
    let completion_tokens = number(
        usage
            .get("output_tokens")
            .or_else(|| usage.get("completion_tokens")),
    );
    let cache_creation_tokens = number(usage.get("cache_creation_input_tokens")).max(
        number(usage.pointer("/cache_creation/ephemeral_5m_input_tokens")).saturating_add(number(
            usage.pointer("/cache_creation/ephemeral_1h_input_tokens"),
        )),
    );
    let cache_read_tokens = number(usage.get("cache_read_input_tokens"));
    let total_tokens = prompt_tokens
        .saturating_add(cache_creation_tokens)
        .saturating_add(cache_read_tokens)
        .saturating_add(completion_tokens);
    let thinking_tokens = number(
        usage
            .pointer("/output_tokens_details/thinking_tokens")
            .or_else(|| usage.pointer("/output_tokens_details/reasoning_tokens"))
            .or_else(|| usage.pointer("/completion_tokens_details/reasoning_tokens"))
            .or_else(|| usage.get("reasoning_tokens")),
    );

    let root = mapped.as_object_mut().expect("Claude usage object");
    root.insert("prompt_tokens".into(), json!(prompt_tokens));
    root.insert("completion_tokens".into(), json!(completion_tokens));
    root.insert("total_tokens".into(), json!(total_tokens));
    if thinking_tokens > 0 {
        root.insert("reasoning_tokens".into(), json!(thinking_tokens));
    }

    let mut prompt_details = root
        .get("prompt_tokens_details")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    prompt_details.insert("cached_tokens".into(), json!(cache_read_tokens));
    prompt_details.insert("cache_write_tokens".into(), json!(cache_creation_tokens));
    root.insert(
        "prompt_tokens_details".into(),
        Value::Object(prompt_details),
    );

    let mut completion_details = root
        .get("completion_tokens_details")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    completion_details.insert("reasoning_tokens".into(), json!(thinking_tokens));
    root.insert(
        "completion_tokens_details".into(),
        Value::Object(completion_details),
    );
    mapped
}

pub(crate) fn gemini_usage_to_chat(usage: &Value) -> Value {
    if let Some(usage) = usage.get("uniApiUsage").filter(|u| u.is_object()) {
        return usage.clone();
    }
    let prompt_tokens = number(usage.get("promptTokenCount"));
    let reasoning_tokens = number(usage.get("thoughtsTokenCount"));
    let completion_tokens =
        number(usage.get("candidatesTokenCount")).saturating_add(reasoning_tokens);
    let total_tokens = usage
        .get("totalTokenCount")
        .map(|value| number(Some(value)))
        .unwrap_or_else(|| prompt_tokens.saturating_add(completion_tokens));
    json!({
        "prompt_tokens":prompt_tokens,
        "completion_tokens":completion_tokens,
        "total_tokens":total_tokens,
        "prompt_tokens_details":{
            "cached_tokens":number(usage.get("cachedContentTokenCount")),
        },
        "completion_tokens_details":{
            "reasoning_tokens":reasoning_tokens,
        },
    })
}

pub(crate) fn responses_usage_to_chat(usage: Option<&Value>) -> Value {
    crate::protocols::responses::usage::to_chat(usage)
}

fn trim_ascii(mut value: &[u8]) -> &[u8] {
    while value.first().is_some_and(u8::is_ascii_whitespace) {
        value = &value[1..];
    }
    while value.last().is_some_and(u8::is_ascii_whitespace) {
        value = &value[..value.len() - 1];
    }
    value
}

fn collect_named_text(value: &Value, key: &str, callback: &mut impl FnMut(&str)) {
    match value {
        Value::Object(object) => {
            if let Some(text) = object.get(key).and_then(Value::as_str) {
                callback(text);
            }
            for nested in object.values() {
                collect_named_text(nested, key, callback);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_named_text(item, key, callback);
            }
        }
        _ => {}
    }
}

fn find_key<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    match value {
        Value::Object(object) => object
            .get(key)
            .or_else(|| object.values().find_map(|value| find_key(value, key))),
        Value::Array(items) => items.iter().find_map(|value| find_key(value, key)),
        _ => None,
    }
}

#[derive(Default)]
struct JsonObjectFramer {
    current: Vec<u8>,
    depth: usize,
    in_string: bool,
    escaped: bool,
}

impl JsonObjectFramer {
    fn feed(&mut self, bytes: &[u8]) -> Result<Vec<Vec<u8>>, String> {
        let mut frames = Vec::new();
        for byte in bytes.iter().copied() {
            if self.depth == 0 {
                if byte != b'{' {
                    continue;
                }
                self.current.clear();
                self.current.push(byte);
                self.depth = 1;
                continue;
            }
            self.current.push(byte);
            if self.current.len() > MAX_STREAM_FRAME_BYTES {
                return Err("upstream JSON stream frame exceeded 1 MiB".into());
            }
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.in_string = false;
                }
                continue;
            }
            match byte {
                b'"' => self.in_string = true,
                b'{' => self.depth += 1,
                b'}' => {
                    self.depth -= 1;
                    if self.depth == 0 {
                        frames.push(std::mem::take(&mut self.current));
                    }
                }
                _ => {}
            }
        }
        Ok(frames)
    }

    fn finish(self) -> Result<(), String> {
        if self.depth == 0 {
            Ok(())
        } else {
            Err("upstream JSON stream ended with an incomplete object".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncWriteExt;

    #[tokio::test]
    async fn full_output_queue_cannot_outlive_total_timeout() {
        let chunk = Bytes::from_static(b"data: {\"id\":\"audit\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"},\"finish_reason\":null}]}\n\n");
        let upstream =
            stream::iter((0..64).map(move |_| Ok::<_, io::Error>(chunk.clone()))).boxed();
        let translation = spawn_translation(
            reqwest::StatusCode::OK,
            "text/event-stream".into(),
            upstream,
            Protocol::Chat,
            OutputProtocol::Chat,
            "test".into(),
            false,
            Some(1.0),
            Some(0.01),
            true,
            false,
            None,
            StreamTiming::new(tokio::time::Instant::now()),
        );
        // Retain the HTTP body without polling it. This also tests that error
        // reporting after timeout cannot block delivery of the final outcome.
        let outcome = tokio::time::timeout(Duration::from_secs(1), translation.outcome)
            .await
            .unwrap()
            .unwrap();
        assert!(!outcome.success);
        assert!(
            outcome.detail.contains("total timeout"),
            "{}",
            outcome.detail
        );
        drop(translation.response);
    }

    #[tokio::test]
    async fn final_write_respects_an_expired_deadline() {
        let (tx, _rx) = mpsc::channel(1);
        tx.send(Ok(Bytes::from_static(b"occupied"))).await.unwrap();
        let result = tokio::time::timeout(
            Duration::from_secs(1),
            send_downstream(
                &tx,
                Bytes::from_static(b"data: [DONE]\n\n"),
                Some(tokio::time::Instant::now()),
            ),
        )
        .await
        .unwrap();
        assert_eq!(result.unwrap_err(), "downstream write timeout exceeded");
    }

    async fn mock_sse_response(body: &'static str) -> reqwest::Response {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });
        reqwest::get(format!("http://{address}")).await.unwrap()
    }

    #[test]
    fn responses_precommit_ignores_structural_events_and_comments() {
        for event in [
            ": provider heartbeat",
            "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{}}",
            "event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"response\":{}}",
            "event: response.queued\ndata: {\"type\":\"response.queued\",\"response\":{}}",
            "event: keepalive\ndata: {\"type\":\"keepalive\",\"sequence_number\":0}",
        ] {
            assert_eq!(
                classify_responses_precommit_event(event.as_bytes()).unwrap(),
                PrecommitDecision::Ignore
            );
        }
    }

    #[test]
    fn responses_precommit_maps_rate_limit_failure_to_429() {
        let failure = classify_responses_precommit_event(
            b"event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\"error\":{\"type\":\"rate_limit_error\",\"code\":\"rate_limit_exceeded\",\"message\":\"Concurrency limit exceeded for account, please retry later\"}}}",
        )
        .unwrap_err();

        assert_eq!(failure.status_code, 429);
        assert_eq!(
            failure.detail,
            "Concurrency limit exceeded for account, please retry later"
        );
    }

    #[test]
    fn responses_precommit_commits_only_real_output_or_completed() {
        for event in [
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}",
            "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"lookup\"}}",
            "event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"text\":\"hello\"}",
            "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"lookup\",\"arguments\":\"{}\"}}",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[{\"type\":\"function_call\",\"name\":\"lookup\",\"call_id\":\"call_1\",\"arguments\":\"{}\"}]}}",
        ] {
            assert_eq!(
                classify_responses_precommit_event(event.as_bytes()).unwrap(),
                PrecommitDecision::Commit
            );
        }
        assert_eq!(
            classify_responses_precommit_event(
                b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"\"}"
            )
            .unwrap(),
            PrecommitDecision::Ignore
        );
        assert_eq!(
            classify_responses_precommit_event(
                b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\" \\n\\t\"}"
            )
            .unwrap(),
            PrecommitDecision::Retain {reasoning:false, progress:false}
        );
        assert_eq!(
            classify_responses_precommit_event(
                b"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"in_progress\"}}"
            )
            .unwrap_err()
            .status_code,
            502
        );
    }

    #[test]
    fn retained_reasoning_signals_only_substantive_output() {
        for (event, progress) in [
            (
                json!({"type":"response.reasoning_summary_text.delta","delta":"thinking"}),
                true,
            ),
            (
                json!({"type":"response.reasoning_text.done","text":"thinking"}),
                true,
            ),
            (
                json!({"type":"response.content_part.added","part":{"type":"summary_text","text":"thinking"}}),
                true,
            ),
            (
                json!({"type":"response.output_item.added","item":{"type":"reasoning","encrypted_content":"opaque"}}),
                true,
            ),
            (
                json!({"type":"response.output_item.added","item":{"type":"reasoning","id":"rs_1","encrypted_content":" ","summary":[]}}),
                false,
            ),
            (
                json!({"type":"response.reasoning_summary_text.delta","delta":" \n"}),
                false,
            ),
            (
                json!({"type":"response.reasoning_summary_part.added","part":{"type":"summary_text","text":""}}),
                false,
            ),
        ] {
            assert_eq!(
                classify_responses_precommit_event(format!("data: {event}").as_bytes()).unwrap(),
                PrecommitDecision::Retain {
                    reasoning: true,
                    progress
                },
                "{event}"
            );
        }
    }

    #[tokio::test]
    async fn precommit_timings_include_headers_and_preserve_filtered_created_event() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n") {
                let mut chunk = [0; 1024];
                let read = socket.read(&mut chunk).await.unwrap();
                assert!(read > 0);
                request.extend_from_slice(&chunk[..read]);
                assert!(request.len() < 16384);
            }
            tokio::time::sleep(Duration::from_millis(70)).await;
            socket.write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n").await.unwrap();
            tokio::time::sleep(Duration::from_millis(80)).await;
            socket.write_all(b"event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"status\":\"in_progress\"}}\n\n").await.unwrap();
            tokio::time::sleep(Duration::from_millis(120)).await;
            socket.write_all(b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\nevent: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n").await.unwrap();
        });
        let origin = tokio::time::Instant::now();
        let response = reqwest::get(format!("http://{address}")).await.unwrap();
        let translation = translate_responses_to_chat(
            crate::runtime::response_buffer::ResponsePool::new(
                crate::runtime::resources::ResourceGovernor::unconstrained_for_test(),
            )
            .prefix("test", "model", "chat"),
            response,
            origin,
            OutputProtocol::Chat,
            "public".into(),
            false,
            None,
            None,
            None,
            true,
            None,
        )
        .await
        .unwrap();
        let body = axum::body::to_bytes(translation.response.into_body(), usize::MAX)
            .await
            .unwrap();
        let outcome = translation.outcome.await.unwrap();
        server.await.unwrap();
        assert!(outcome.success);
        let created = outcome.response_created_ms.unwrap();
        let text = outcome.first_text_ms.unwrap();
        assert!(created >= 150.0, "missing header wait: {created}");
        assert!(
            text - created >= 110.0,
            "lost precommit event time: {created} / {text}"
        );
        assert!(outcome.first_output_ms.unwrap() >= text);
        // Observation must not leak the filtered priming event or change wire data.
        let wire = String::from_utf8(body.to_vec()).unwrap();
        assert!(!wire.contains("response.created"));
        assert!(wire.contains("\"content\":\"hello\""));
        assert!(wire.ends_with("data: [DONE]\n\n"));
    }

    #[tokio::test]
    async fn native_claude_text_clocks_include_header_wait_and_exclude_reasoning() {
        let mut timing =
            StreamTiming::new(tokio::time::Instant::now() - Duration::from_millis(200));
        timing.observe(
            Protocol::Claude,
            &json!({"type":"message_start","message":{"role":"assistant"}}),
        );
        assert!(timing.first_output_ms.is_none() && timing.first_text_ms.is_none());
        timing.observe(Protocol::Claude, &json!({"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"thinking"}}));
        let output = timing.first_output_ms.unwrap();
        assert!(output >= 200.0 && timing.first_text_ms.is_none());
        tokio::time::sleep(Duration::from_millis(25)).await;
        timing.observe(
            Protocol::Claude,
            &json!({"type":"content_block_delta","delta":{"type":"text_delta","text":"hello"}}),
        );
        assert!(timing.first_text_ms.unwrap() >= output + 20.0);
        assert_eq!(timing.first_output_ms, Some(output));
        assert!(timing.response_created_ms.is_none());
        assert!(
            !timing.routing_output_seen,
            "adding clocks must not change EOF policy"
        );
    }

    #[tokio::test]
    async fn translated_claude_stream_publishes_real_text_clocks() {
        let response = mock_sse_response("data: {\"type\":\"message_start\",\"message\":{\"role\":\"assistant\"}}\n\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\ndata: {\"type\":\"message_stop\"}\n\n").await;
        let translation = translate(
            response,
            tokio::time::Instant::now() - Duration::from_millis(200),
            Protocol::Claude,
            OutputProtocol::Chat,
            "m".into(),
            false,
            None,
            None,
        );
        let body = axum::body::to_bytes(translation.response.into_body(), usize::MAX)
            .await
            .unwrap();
        let outcome = translation.outcome.await.unwrap();
        assert!(outcome.success && outcome.failure_reason.is_none());
        assert!(outcome.first_output_ms.unwrap() >= 200.0);
        assert!(outcome.first_text_ms.unwrap() >= 200.0);
        assert!(outcome.response_created_ms.is_none());
        assert!(String::from_utf8(body.to_vec()).unwrap().contains("hello"));
    }

    #[test]
    fn native_first_text_does_not_include_usage_reasoning_or_tools() {
        for (protocol, excluded, included) in [
            (
                Protocol::Chat,
                json!({"choices":[{"delta":{"reasoning_content":"reason","tool_calls":[{}]}}]}),
                json!({"choices":[{"delta":{"content":"hi"}}]}),
            ),
            (
                Protocol::Claude,
                json!({"type":"content_block_delta","delta":{"type":"input_json_delta","partial_json":"{}"}}),
                json!({"type":"content_block_start","content_block":{"type":"text","text":"hi"}}),
            ),
            (
                Protocol::Gemini,
                json!({"candidates":[{"content":{"parts":[{"thought":true,"text":"reason"}]}}]}),
                json!({"candidates":[{"content":{"parts":[{"text":"hi"}]}}]}),
            ),
        ] {
            assert!(!text_output_value(protocol, &excluded));
            assert!(text_output_value(protocol, &included));
        }
    }

    #[tokio::test]
    async fn translated_stream_uses_send_origin_without_inventing_created_event() {
        let response = mock_sse_response("data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n").await;
        let origin = tokio::time::Instant::now() - Duration::from_millis(240);
        let translation = translate(
            response,
            origin,
            Protocol::Chat,
            OutputProtocol::Responses,
            "public".into(),
            false,
            None,
            None,
        );
        let body = axum::body::to_bytes(translation.response.into_body(), usize::MAX)
            .await
            .unwrap();
        let outcome = translation.outcome.await.unwrap();
        assert!(outcome.success);
        assert!(outcome.first_output_ms.unwrap() >= 240.0);
        assert!(outcome.response_created_ms.is_none());
        assert!(String::from_utf8(body.to_vec())
            .unwrap()
            .contains("response.created"));
    }

    #[tokio::test]
    async fn responses_precommit_discards_provider_priming_frames() {
        let response = mock_sse_response(
            ": provider heartbeat\n\n\
             event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"status\":\"in_progress\"}}\n\n\
             event: keepalive\ndata: {\"type\":\"keepalive\",\"sequence_number\":0}\n\n\
             event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n\
             event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n",
        )
        .await;
        let translation = translate_responses_to_chat(
            crate::runtime::response_buffer::ResponsePool::new(
                crate::runtime::resources::ResourceGovernor::unconstrained_for_test(),
            )
            .prefix("test", "model", "chat"),
            response,
            tokio::time::Instant::now(),
            OutputProtocol::Chat,
            "public-model".into(),
            false,
            None,
            None,
            None,
            true,
            None,
        )
        .await
        .unwrap();
        let body = axum::body::to_bytes(translation.response.into_body(), usize::MAX)
            .await
            .unwrap();
        let outcome = translation.outcome.await.unwrap();
        let wire = String::from_utf8(body.to_vec()).unwrap();

        assert!(wire.starts_with(":\n\n"));
        assert!(wire.contains("\"content\":\"hello\""));
        assert!(wire.contains("\"finish_reason\":\"stop\""));
        assert!(wire.ends_with("data: [DONE]\n\n"));
        assert!(!wire.contains("response.created"));
        assert!(!wire.contains("provider heartbeat"));
        assert!(!wire.contains("\"type\":\"keepalive\""));
        assert!(outcome.success);
        assert_eq!(outcome.usage, (1, 1, 2));
    }

    #[tokio::test]
    async fn responses_precommit_retains_whitespace_prefix_for_successful_output() {
        let response = mock_sse_response(
            "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"status\":\"in_progress\"}}\n\n\
             event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\" \"}\n\n\
             event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n\
             event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n",
        )
        .await;
        let translation = translate_responses_to_chat(
            crate::runtime::response_buffer::ResponsePool::new(
                crate::runtime::resources::ResourceGovernor::unconstrained_for_test(),
            )
            .prefix("test", "model", "chat"),
            response,
            tokio::time::Instant::now(),
            OutputProtocol::Chat,
            "public-model".into(),
            false,
            None,
            None,
            None,
            true,
            None,
        )
        .await
        .unwrap();
        let body = axum::body::to_bytes(translation.response.into_body(), usize::MAX)
            .await
            .unwrap();
        let wire = String::from_utf8(body.to_vec()).unwrap();

        let whitespace = wire.find("\"content\":\" \"").unwrap();
        let text = wire.find("\"content\":\"hello\"").unwrap();
        assert!(whitespace < text);
    }

    #[tokio::test]
    async fn responses_precommit_returns_semantic_failure_before_response_commit() {
        let response = mock_sse_response(
            "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"status\":\"in_progress\"}}\n\n\
             event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"message\",\"content\":[]}}\n\n\
             event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"part\":{\"type\":\"output_text\",\"text\":\"\"}}\n\n\
             event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\" \"}\n\n\
             event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\"error\":{\"type\":\"rate_limit_error\",\"code\":\"rate_limit_exceeded\",\"message\":\"Concurrency limit exceeded for account, please retry later\"}}}\n\n",
        )
        .await;
        let failure = match translate_responses_to_chat(
            crate::runtime::response_buffer::ResponsePool::new(
                crate::runtime::resources::ResourceGovernor::unconstrained_for_test(),
            )
            .prefix("test", "model", "chat"),
            response,
            tokio::time::Instant::now(),
            OutputProtocol::Chat,
            "public-model".into(),
            false,
            None,
            None,
            None,
            true,
            None,
        )
        .await
        {
            Ok(_) => panic!("semantic failure must not commit a provider response"),
            Err(failure) => failure,
        };

        assert_eq!(failure.status_code, 429);
        assert_eq!(
            failure.detail,
            "Concurrency limit exceeded for account, please retry later"
        );
    }

    #[tokio::test]
    async fn responses_failure_terminal_has_no_synthetic_stop_usage_or_done() {
        let upstream: UpstreamStream = stream::iter([Ok(Bytes::from_static(
            b"event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\"error\":{\"type\":\"rate_limit_error\",\"code\":\"rate_limit_exceeded\",\"message\":\"Concurrency limit exceeded for account, please retry later\"}}}\n\n",
        ))])
        .boxed();
        let translation = spawn_translation(
            reqwest::StatusCode::OK,
            "text/event-stream".into(),
            upstream,
            Protocol::Responses,
            OutputProtocol::Chat,
            "public-model".into(),
            true,
            None,
            None,
            true,
            false,
            None,
            StreamTiming::new(tokio::time::Instant::now()),
        );
        let body = axum::body::to_bytes(translation.response.into_body(), usize::MAX)
            .await
            .unwrap();
        let outcome = translation.outcome.await.unwrap();
        let wire = String::from_utf8(body.to_vec()).unwrap();

        assert!(wire.starts_with(":\n\n"));
        assert!(wire.contains("Concurrency limit exceeded for account"));
        assert!(!wire.contains("finish_reason"));
        assert!(!wire.contains("\"usage\""));
        assert!(!wire.contains("[DONE]"));
        assert!(!outcome.success);
        assert_eq!(outcome.status_code, 429);
    }

    #[test]
    fn gemini_stream_maps_text_tools_and_usage() {
        let mut state = StreamState::new_with_options("gemini-public", OutputProtocol::Chat, false);
        let chunks = state.gemini(&json!({
            "candidates":[{"content":{"parts":[
                {"text":"hello"},
                {"functionCall":{"name":"lookup","args":{"q":"x"}},"thoughtSignature":"tool-signature"}
            ]},"finishReason":"STOP"}],
            "usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":4,"totalTokenCount":7}
        }));
        assert_eq!(
            chunks[0].pointer("/choices/0/delta/content"),
            Some(&json!("hello"))
        );
        assert_eq!(
            chunks[1].pointer("/choices/0/delta/tool_calls/0/function/name"),
            Some(&json!("lookup"))
        );
        assert!(chunks[1]
            .pointer("/choices/0/delta/tool_calls/0/id")
            .and_then(Value::as_str)
            .is_some_and(|value| value.starts_with("call_dG9vbC1zaWduYXR1cmU.")));
        assert_eq!(
            chunks.last().unwrap().pointer("/usage/total_tokens"),
            Some(&json!(7))
        );
    }

    fn claude_start(index: u64, id: &str, name: &str) -> Value {
        json!({"type":"content_block_start","index":index,"content_block":{"type":"tool_use","id":id,"name":name,"input":{}}})
    }

    fn claude_part(index: u64, part: &str) -> Value {
        json!({"type":"content_block_delta","index":index,"delta":{"type":"input_json_delta","partial_json":part}})
    }

    #[test]
    fn claude_responses_keep_tool_deltas_on_the_named_call_after_text_and_thinking() {
        for protocol in [Protocol::Claude, Protocol::VertexClaude] {
            let mut state =
                StreamState::new_with_options("model", OutputProtocol::Responses, false);
            let mut events = state.start_chunks();
            for event in [
                json!({"type":"message_start","message":{"id":"msg_test"}}),
                json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"checking"}}),
                json!({"type":"content_block_stop","index":0}),
                json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":"Looking up"}}),
                json!({"type":"content_block_stop","index":1}),
                claude_start(2, "toolu_first", "lookup"),
                claude_part(2, "{\"value\":"),
                claude_part(2, "1}"),
                json!({"type":"content_block_stop","index":2}),
                json!({"type":"content_block_start","index":3,"content_block":{"type":"text","text":"Then"}}),
                json!({"type":"content_block_stop","index":3}),
                claude_start(4, "toolu_second", "read"),
                claude_part(4, "{\"value\":2}"),
                json!({"type":"content_block_stop","index":4}),
                json!({"type":"message_delta","delta":{"stop_reason":"tool_use"}}),
                json!({"type":"message_stop"}),
            ] {
                events.extend(state.convert(protocol, &event));
            }
            events.extend(state.responses.finish(state.terminal));
            let response = &events.last().unwrap()["response"];
            assert_eq!(response["status"], "completed");
            let calls: Vec<_> = response["output"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|x| x["type"] == "function_call")
                .collect();
            assert_eq!(calls.len(), 2);
            for (i, (id, name)) in [("toolu_first", "lookup"), ("toolu_second", "read")]
                .iter()
                .enumerate()
            {
                let call = calls[i];
                assert_eq!(call["call_id"], *id);
                assert_eq!(call["name"], *name);
                let args = json!({"value":i+1}).to_string();
                assert_eq!(call["arguments"], args);
                let deltas: String = events
                    .iter()
                    .filter(|e| {
                        e["type"] == "response.function_call_arguments.delta"
                            && e["item_id"] == call["id"]
                    })
                    .map(|e| e["delta"].as_str().unwrap())
                    .collect();
                assert_eq!(deltas, args);
                assert!(events
                    .iter()
                    .any(|e| e["type"] == "response.output_item.done" && e["item"] == *call));
            }
        }
    }

    #[test]
    fn claude_chat_routes_interleaved_blocks_and_ignores_server_tools() {
        let mut state = StreamState::new_with_options("model", OutputProtocol::Chat, false);
        assert!(state.claude(&json!({"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","name":"web_search"}})).is_empty());
        assert!(state.claude(&claude_part(0, "{}")).is_empty());
        for (block, index, id) in [(1, 0, "toolu_a"), (3, 1, "toolu_b")] {
            let chunks = state.claude(&claude_start(block, id, "lookup"));
            let tool = &chunks[0]["choices"][0]["delta"]["tool_calls"][0];
            assert_eq!(tool["index"], index);
            assert_eq!(tool["id"], id);
        }
        for (block, index, arguments) in [(3, 1, "{"), (1, 0, "{}"), (3, 1, "}")] {
            let chunks = state.claude(&claude_part(block, arguments));
            let tool = &chunks[0]["choices"][0]["delta"]["tool_calls"][0];
            assert_eq!(tool["index"], index);
            assert_eq!(tool["function"]["arguments"], arguments);
        }
        assert!(state
            .claude(&json!({"type":"content_block_stop","index":3}))
            .is_empty());
    }

    #[test]
    fn claude_start_input_is_used_only_without_argument_fragments() {
        for input in [json!({}), json!({"value":1})] {
            let mut state = StreamState::new_with_options("model", OutputProtocol::Chat, false);
            let mut start = claude_start(2, "toolu_a", "lookup");
            start["content_block"]["input"] = input.clone();
            state.claude(&start);
            state.claude(&claude_part(2, ""));
            let chunks = state.claude(&json!({"type":"content_block_stop","index":2}));
            let tool = &chunks[0]["choices"][0]["delta"]["tool_calls"][0];
            assert_eq!(tool["index"], 0);
            assert_eq!(tool["function"]["arguments"], input.to_string());
        }
    }

    #[test]
    fn claude_orphan_or_duplicate_blocks_fail_without_creating_phantom_calls() {
        for invalid in [
            claude_part(99, "{}"),
            claude_start(1, "toolu_other", "second"),
            claude_start(2, "toolu_first", "second"),
            claude_start(2, "toolu_other", ""),
            json!({"type":"content_block_delta","delta":{"type":"input_json_delta","partial_json":"{}"}}),
        ] {
            let mut state =
                StreamState::new_with_options("model", OutputProtocol::Responses, false);
            state.convert(Protocol::Claude, &claude_start(1, "toolu_first", "lookup"));
            let events = state.convert(Protocol::Claude, &invalid);
            assert_eq!(events.len(), 1);
            assert_eq!(events[0]["type"], "response.failed");
            assert_eq!(state.responses.tools.len(), 1);
            assert!(state.responses.finish(true).is_empty());
            assert_eq!(state.outcome().failure_reason, Some("protocol_error"));
        }
    }

    #[test]
    fn claude_stream_maps_incremental_tool_arguments() {
        let mut state = StreamState::new_with_options("claude-public", OutputProtocol::Chat, false);
        let start = state.claude(&json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"lookup"}}));
        let delta = state.claude(&json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"q\":"}}));
        assert_eq!(
            start[0].pointer("/choices/0/delta/tool_calls/0/id"),
            Some(&json!("toolu_1"))
        );
        assert_eq!(
            delta[0].pointer("/choices/0/delta/tool_calls/0/function/arguments"),
            Some(&json!("{\"q\":"))
        );
    }

    #[test]
    fn claude_stream_preserves_billing_usage_without_client_opt_in() {
        let mut state = StreamState::new_with_options("claude-public", OutputProtocol::Chat, false);
        let started = state.claude(&json!({
            "type":"message_start",
            "message":{
                "id":"msg_claude",
                "usage":{
                    "input_tokens":5,
                    "cache_creation_input_tokens":7,
                    "cache_read_input_tokens":11,
                    "cache_creation":{
                        "ephemeral_5m_input_tokens":2,
                        "ephemeral_1h_input_tokens":5
                    },
                    "service_tier":"standard"
                }
            }
        }));
        let completed = state.claude(&json!({
            "type":"message_delta",
            "delta":{"stop_reason":"end_turn"},
            "usage":{
                "input_tokens":0,
                "cache_creation_input_tokens":0,
                "cache_read_input_tokens":0,
                "output_tokens":13,
                "output_tokens_details":{"thinking_tokens":3}
            }
        }));

        assert_eq!(started.len(), 1);
        assert!(started[0].get("usage").is_none());
        assert_eq!(completed.len(), 2);
        assert_eq!(completed[0]["choices"][0]["finish_reason"], "stop");
        assert!(completed[0].get("usage").is_none());
        assert_eq!(completed[1]["choices"], json!([]));
        assert_eq!(completed[1]["usage"]["prompt_tokens"], 5);
        assert_eq!(completed[1]["usage"]["completion_tokens"], 13);
        assert_eq!(completed[1]["usage"]["total_tokens"], 36);
        assert_eq!(completed[1]["usage"]["cache_creation_input_tokens"], 7);
        assert_eq!(completed[1]["usage"]["cache_read_input_tokens"], 11);
        assert_eq!(
            completed[1]["usage"]["cache_creation"]["ephemeral_5m_input_tokens"],
            2
        );
        assert_eq!(
            completed[1]["usage"]["cache_creation"]["ephemeral_1h_input_tokens"],
            5
        );
        assert_eq!(
            completed[1]["usage"]["prompt_tokens_details"]["cached_tokens"],
            11
        );
        assert_eq!(
            completed[1]["usage"]["prompt_tokens_details"]["cache_write_tokens"],
            7
        );
        assert_eq!(
            completed[1]["usage"]["completion_tokens_details"]["reasoning_tokens"],
            3
        );
        assert_eq!(completed[1]["usage"]["service_tier"], "standard");
        assert_eq!(state.usage(), (5, 13, 36));
    }

    #[test]
    fn responses_stream_reuses_chat_tool_indexes_across_response_identifiers() {
        let mut state = StreamState::new_with_options("public-model", OutputProtocol::Chat, false);
        let first_start = state.responses(&json!({
            "type":"response.output_item.added",
            "output_index":1,
            "item":{
                "type":"function_call",
                "id":"fc-a",
                "call_id":"call-a",
                "name":"now",
                "arguments":"",
            },
        }));
        let first_delta = state.responses(&json!({
            "type":"response.function_call_arguments.delta",
            "output_index":1,
            "item_id":"fc-a",
            "delta":"{\"timezone\":\"Europe/Berlin\"}",
        }));
        let second_start = state.responses(&json!({
            "type":"response.output_item.added",
            "output_index":2,
            "item":{
                "type":"function_call",
                "id":"fc-b",
                "call_id":"call-b",
                "name":"weather",
                "arguments":"",
            },
        }));
        let second_delta = state.responses(&json!({
            "type":"response.function_call_arguments.delta",
            "output_index":2,
            "item_id":"fc-b",
            "delta":"{\"city\":\"Berlin\"}",
        }));

        assert_eq!(
            first_start[0].pointer("/choices/0/delta/tool_calls/0/index"),
            Some(&json!(0))
        );
        assert_eq!(
            first_delta[0].pointer("/choices/0/delta/tool_calls/0/index"),
            Some(&json!(0))
        );
        assert_eq!(
            second_start[0].pointer("/choices/0/delta/tool_calls/0/index"),
            Some(&json!(1))
        );
        assert_eq!(
            second_delta[0].pointer("/choices/0/delta/tool_calls/0/index"),
            Some(&json!(1))
        );
        assert_eq!(state.next_tool_index, 2);
    }

    #[test]
    fn responses_stream_emits_usage_only_in_requested_final_chunk() {
        let mut state = StreamState::new_with_options("public-model", OutputProtocol::Chat, true);
        let chunks = state.responses(&json!({
            "type":"response.completed",
            "response":{
                "usage":{
                    "input_tokens":3,
                    "output_tokens":5,
                    "total_tokens":8,
                    "input_tokens_details":{"cached_tokens":2},
                    "output_tokens_details":{"reasoning_tokens":4},
                },
            },
        }));

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0]["usage"], Value::Null);
        assert_eq!(chunks[0]["choices"][0]["finish_reason"], "stop");
        assert_eq!(chunks[1]["choices"], json!([]));
        assert_eq!(chunks[1]["usage"]["prompt_tokens"], 3);
        assert_eq!(chunks[1]["usage"]["completion_tokens"], 5);
        assert_eq!(
            chunks[1]["usage"]["prompt_tokens_details"]["cached_tokens"],
            2
        );
        assert_eq!(
            chunks[1]["usage"]["completion_tokens_details"]["reasoning_tokens"],
            4
        );
    }

    #[test]
    fn responses_stream_preserves_reported_usage_without_client_opt_in() {
        let mut state = StreamState::new_with_options("public-model", OutputProtocol::Chat, false);
        let chunks = state.responses(&json!({
            "type":"response.completed",
            "response":{"usage":{"input_tokens":3,"output_tokens":5,"total_tokens":8}},
        }));

        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].get("usage").is_none());
        assert_eq!(chunks[1]["choices"], json!([]));
        assert_eq!(chunks[1]["usage"]["total_tokens"], 8);
    }

    #[test]
    fn responses_stream_does_not_invent_unreported_usage_without_client_opt_in() {
        let mut state = StreamState::new_with_options("public-model", OutputProtocol::Chat, false);
        let chunks = state.responses(&json!({
            "type":"response.completed",
            "response":{"status":"completed"},
        }));

        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].get("usage").is_none());
    }

    #[test]
    fn responses_stream_does_not_invent_usage_with_client_opt_in() {
        let mut state = StreamState::new_with_options("public-model", OutputProtocol::Chat, true);
        let chunks = state.responses(&json!({
            "type":"response.completed",
            "response":{"status":"completed","usage":null},
        }));
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0]["usage"], Value::Null);
        assert_eq!(state.fact_usage, Default::default());
    }

    #[test]
    fn responses_stream_uses_native_usage_for_wire_and_facts() {
        let mut state = StreamState::new_with_options("public-model", OutputProtocol::Chat, true);
        let chunks = state.responses(&json!({
            "type":"response.completed",
            "response":{"status":"completed","usage":{
                "input_tokens":11476,"output_tokens":107,"total_tokens":11583,
                "prompt_tokens":0,"completion_tokens":0,
                "input_tokens_details":{"cached_tokens":11264,"cache_write_tokens":32},
                "prompt_tokens_details":{"cached_tokens":0,"cache_write_tokens":0},
                "output_tokens_details":{"reasoning_tokens":67},
                "completion_tokens_details":{"reasoning_tokens":0}
            }},
        }));
        assert_eq!(chunks[1]["usage"]["prompt_tokens"], 11476);
        assert_eq!(chunks[1]["usage"]["completion_tokens"], 107);
        assert_eq!(
            chunks[1]["usage"]["completion_tokens_details"]["reasoning_tokens"],
            67
        );
        assert_eq!(state.usage(), (11476, 107, 11583));
        assert_eq!(state.fact_usage.input, Some(11476));
        assert_eq!(state.fact_usage.output, Some(107));
        assert_eq!(state.fact_usage.cache_read, Some(11264));
        assert_eq!(state.fact_usage.cache_write, Some(32));
    }

    #[test]
    fn chat_stream_maps_to_incremental_responses_events() {
        let mut state =
            StreamState::new_with_options("public-model", OutputProtocol::Responses, false);
        let started = state.start_chunks();
        let first = state.convert(
            Protocol::Chat,
            &json!({
                "id":"chatcmpl-a",
                "choices":[{"delta":{"role":"assistant","content":"hello "},"finish_reason":null}]
            }),
        );
        let second = state.convert(
            Protocol::Chat,
            &json!({
                "id":"chatcmpl-a",
                "choices":[{"delta":{"content":"world"},"finish_reason":"stop"}]
            }),
        );
        state.convert(
            Protocol::Chat,
            &json!({
                "id":"chatcmpl-a",
                "choices":[],
                "usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}
            }),
        );
        let completed = state.responses.finish(state.terminal);

        assert_eq!(started[0]["type"], "response.created");
        assert_eq!(first[0]["type"], "response.output_item.added");
        assert_eq!(first[1]["type"], "response.content_part.added");
        assert_eq!(first[2]["type"], "response.output_text.delta");
        assert_eq!(second[0]["type"], "response.output_text.delta");
        assert_eq!(completed.last().unwrap()["type"], "response.completed");
        assert_eq!(
            completed.last().unwrap()["response"]["output_text"],
            "hello world"
        );
        assert_eq!(
            completed.last().unwrap()["response"]["usage"]["total_tokens"],
            5
        );
    }

    #[test]
    fn chat_tool_stream_maps_to_responses_function_call_events() {
        let mut state =
            StreamState::new_with_options("public-model", OutputProtocol::Responses, false);
        state.start_chunks();
        let start = state.convert(
            Protocol::Chat,
            &json!({
                "choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-a","type":"function","function":{"name":"lookup","arguments":"{\"q\":"}}]},"finish_reason":null}]
            }),
        );
        let delta = state.convert(
            Protocol::Chat,
            &json!({
                "choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"x\"}"}}]},"finish_reason":"tool_calls"}]
            }),
        );
        let completed = state.responses.finish(state.terminal);

        assert_eq!(start[0]["type"], "response.output_item.added");
        assert_eq!(start[1]["type"], "response.function_call_arguments.delta");
        assert_eq!(delta[0]["type"], "response.function_call_arguments.delta");
        let response = &completed.last().unwrap()["response"];
        assert_eq!(response["output"][0]["call_id"], "call-a");
        assert_eq!(response["output"][0]["name"], "lookup");
        assert_eq!(response["output"][0]["arguments"], "{\"q\":\"x\"}");
    }

    #[test]
    fn translated_responses_label_only_supported_phases() {
        let chunk = |delta, finish| json!({"choices":[{"delta":delta,"finish_reason":finish}]});
        for (finish, expected) in [
            (Some("stop"), Some("final_answer")),
            (Some("tool_calls"), Some("commentary")),
            (Some("length"), None),
            (Some("content_filter"), None),
            (None, None),
        ] {
            let mut state = ResponsesOutputState::new("fixture", 0);
            let live = state.encode_chat_chunk(&chunk(json!({"content":"result"}), None));
            assert_eq!(live[2]["type"], "response.output_text.delta");
            let reasoning = state.encode_chat_chunk(&chunk(
                json!({"reasoning_content":"trailing summary"}),
                finish,
            ));
            assert!(reasoning.is_empty());
            let done = state.finish(finish.is_some());
            let terminal = &done.last().unwrap()["response"];
            assert_eq!(terminal["output"][0]["phase"].as_str(), expected);
            assert_eq!(terminal["output"][1]["type"], "reasoning");
            assert_eq!(
                done.iter()
                    .find(|e| e["type"] == "response.output_item.done")
                    .unwrap()["item"],
                terminal["output"][0]
            );
        }
        let mut state = ResponsesOutputState::new("fixture", 0);
        let live = state.encode_chat_chunk(&chunk(
            json!({"content":"provider phase","phase":"commentary"}),
            Some("stop"),
        ));
        assert_eq!(live[0]["item"]["phase"], "commentary");
        assert_eq!(
            state.finish(true).last().unwrap()["response"]["output"][0]["phase"],
            "commentary"
        );
        let mut state = ResponsesOutputState::new("fixture", 0);
        state.encode_chat_chunk(&chunk(json!({"content":"before error"}), None::<&str>));
        let failed = state.encode_chat_chunk(&json!({"error":{"message":"fixture"}}));
        assert_eq!(failed[0]["type"], "response.failed");
        assert!(failed[0]["response"]["output"][0].get("phase").is_none());
        assert!(state.finish(false).is_empty());
    }

    #[test]
    fn json_object_framer_handles_pretty_printed_arrays() {
        let mut framer = JsonObjectFramer::default();
        let mut frames = framer.feed(b"[\n {\"a\":1},\n {\"b\":{\"c\":2}}").unwrap();
        frames.extend(framer.feed(b"}\n]").unwrap());
        framer.finish().unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(
            serde_json::from_slice::<Value>(&frames[1]).unwrap(),
            json!({"b":{"c":2}})
        );
    }
}
