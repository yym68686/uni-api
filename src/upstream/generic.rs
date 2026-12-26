use crate::config::snapshot::Provider;
use crate::observability::metrics::LiveAttempt;
use crate::protocols::chat::stream::KeepaliveUpdates;
use crate::protocols::conversion::chat_to_responses_response;
use crate::protocols::conversion::cloudflare_to_chat;
use crate::protocols::conversion::cohere_to_chat;
use crate::protocols::conversion::normalize_search_response;
use crate::protocols::conversion::responses_to_chat;
use crate::protocols::conversion::synthetic_chat_stream;
use crate::protocols::conversion::synthetic_responses_stream;
use crate::protocols::provider_stream;
use crate::protocols::provider_stream::OutputProtocol as StreamOutputProtocol;
use crate::protocols::provider_stream::Protocol as StreamProtocol;
use crate::protocols::responses::{compaction, is_precommit_limit};
use crate::providers::anthropic::claude_to_chat;
use crate::providers::gemini::gemini_to_chat;
use crate::providers::request::build_attempt;
use crate::providers::types::AttemptBody;
use crate::providers::types::DownstreamProtocol;
use crate::providers::types::PreparedAttempt;
use crate::providers::types::PreparedInput;
use crate::providers::types::ResponseAdapter;
use crate::providers::vertex::vertex_access_token;
use crate::providers::video::normalize_callxyq_video_response;
use crate::providers::video::normalize_lingjing_video_response;
use crate::providers::video::VideoTaskRoute;
use crate::providers::video::{remember_video_task, VideoTaskEvent};
use crate::routing::failure::classify_provider_failure;
use crate::routing::model_refusal;
use crate::routing::payload_413;
use crate::routing::timeouts::{earliest_timeout, positive_duration, remaining_timeout};
use crate::routing::types::FailedRoute;
use crate::runtime::context::AppState;
use crate::runtime::resources::MemoryReservation;
use crate::runtime::scheduling::ProviderKeySelection;
use crate::storage::database::ChannelStat;
use crate::storage::database::RequestStat;
use crate::transport::body::read_limited_upstream_body_with_idle;
use crate::transport::body::upstream_chunks;
use crate::transport::body::upstream_response_max_bytes;
use crate::transport::body::UPSTREAM_ERROR_MAX_BYTES;
use crate::transport::http::filtered_response_headers;
use crate::transport::http::json_error;
use crate::transport::multipart::multipart_rewrite_body;
use crate::transport::multipart::prepare_dashscope_transcription;
use crate::transport::upstream_error::{self, PublicError};
use crate::upstream::hedging::await_with_hedge;
use crate::upstream::hedging::deadline as hedge_deadline;
use crate::upstream::hedging::HedgeEvent;
use crate::upstream::hedging::HedgeScheduler;
use crate::upstream::hedging::HedgeTrigger;
use crate::upstream::hedging::HedgingConfig;
use axum::body::Body;
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, HeaderValue, Method, Response, StatusCode, Uri};
use bytes::Bytes;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

pub(crate) struct AttemptLoop {
    pub(crate) context: Arc<crate::routing::context::RequestContext>,
    pub(crate) unknown_400: crate::routing::unknown_400::Budget,
    pub(crate) state: AppState,
    pub(crate) started: Instant,
    pub(crate) arrival: Option<crate::observability::timing::RequestArrival>,
    pub(crate) method: Method,
    pub(crate) uri: Uri,
    pub(crate) path: String,
    pub(crate) headers: HeaderMap,
    pub(crate) request_id: String,
    pub(crate) trace_id: String,
    pub(crate) client_ip: String,
    pub(crate) api_key: String,
    pub(crate) api_key_role: String,
    pub(crate) request_model: String,
    pub(crate) video_task_route: Option<VideoTaskRoute>,
    pub(crate) route: crate::routing::types::ResolvedRoute,
    pub(crate) max_attempts: usize,
    pub(crate) auto_retry: bool,
    pub(crate) input: PreparedInput,
    pub(crate) image_reservations: Vec<MemoryReservation>,
    pub(crate) prompt_price: f64,
    pub(crate) completion_price: f64,
    pub(crate) keepalive_updates: Option<KeepaliveUpdates>,
    pub(crate) downstream_started: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

pub(crate) fn chat_nonstream_hedging_enabled(
    path: &str,
    payload: Option<&Value>,
    hedging: HedgingConfig,
) -> bool {
    path == "/v1/chat/completions"
        && payload
            .and_then(|payload| payload.get("stream"))
            .and_then(Value::as_bool)
            .is_none_or(|stream| !stream)
        && hedging.active()
}

#[derive(Clone)]
pub(crate) struct GenericHedgeContext {
    pub(crate) attempt_index: usize,
    pub(crate) attempt_started: Instant,
    pub(crate) provider: Arc<Provider>,
    pub(crate) original_model: String,
    pub(crate) wire_model: Option<String>,
    pub(crate) provider_key: String,
    pub(crate) upstream_url: String,
    pub(crate) downstream_stream: bool,
}

pub(crate) struct GenericHedgePlan {
    pub(crate) context: GenericHedgeContext,
    ready: ReadyUpstreamAttempt,
}

pub(crate) struct GenericHedgeSuccess {
    pub(crate) context: GenericHedgeContext,
    pub(crate) success: AttemptSuccess,
}

pub(crate) struct GenericHedgeFailure {
    pub(crate) context: GenericHedgeContext,
    pub(crate) failure: AttemptFailure,
}

pub(crate) async fn next_generic_hedge_plan(
    execution: &AttemptLoop,
    unknown_400: &mut crate::routing::unknown_400::Budget,
    payload_413: &mut payload_413::Retry,
    cursor: &mut crate::routing::retry::Cursor,
    last_status: &mut StatusCode,
    last_detail: &mut String,
) -> Option<GenericHedgePlan> {
    if !unknown_400.can_attempt(execution.max_attempts) {
        return None;
    }
    let route = &execution.route;
    while payload_413.has_candidate()
        || (!payload_413.active()
            && cursor.available(route.scan_limit(execution.max_attempts, route.providers.len())))
    {
        let attempt_index = cursor.ordinal;
        cursor.ordinal += 1;
        let provider_index = if payload_413.active() {
            payload_413.next_candidate().expect("nonempty candidates")
        } else {
            cursor.select(route, route.providers.len())
        };
        let provider = route.providers[provider_index].clone();
        if !execution
            .state
            .runtime
            .channel_enabled(&execution.api_key, &execution.request_model, &provider.name)
            .await
        {
            emit_routing_skip(execution, attempt_index, &provider, "", "channel_disabled");
            continue;
        }
        if !unknown_400.may_dispatch(provider.name.as_ref()) {
            emit_routing_skip(
                execution,
                attempt_index,
                &provider,
                "",
                "retry_budget_route_excluded",
            );
            continue;
        }
        let Some(original_model) = provider.models.get(&execution.request_model).cloned() else {
            emit_routing_skip(execution, attempt_index, &provider, "", "model_not_mapped");
            continue;
        };
        let key_selection = if let Some(route) = execution
            .video_task_route
            .as_ref()
            .filter(|route| route.provider_name == provider.name.as_ref())
        {
            ProviderKeySelection::Selected(route.provider_key.clone(), None)
        } else {
            execution
                .state
                .runtime
                .select_route_key(
                    &provider,
                    &original_model,
                    &execution.path,
                    &execution.route.providers,
                    &execution.api_key,
                    &execution.request_model,
                )
                .await
        };
        let (provider_key_raw, provider_rate) = match key_selection {
            ProviderKeySelection::Selected(key, rate) => (key, rate),
            ProviderKeySelection::NoProviderKey => {
                *last_status = StatusCode::BAD_GATEWAY;
                *last_detail = "No upstream channel is available".into();
                emit_routing_skip(
                    execution,
                    attempt_index,
                    &provider,
                    &original_model,
                    "provider_has_no_api_keys",
                );
                continue;
            }
            selection => {
                *last_status = StatusCode::TOO_MANY_REQUESTS;
                *last_detail = "All matching provider routes are cooling down".into();
                emit_routing_skip(
                    execution,
                    attempt_index,
                    &provider,
                    &original_model,
                    selection.skip_reason(),
                );
                continue;
            }
        };
        let mut provider_key = provider_key_raw.clone();
        let mut codex_account_id = None;
        if provider.engine.eq_ignore_ascii_case("codex") && provider_key_raw.contains(',') {
            match execution
                .state
                .codex_oauth
                .resolve(
                    &provider_key_raw,
                    crate::routing::attempt_policy::ResolvedAttemptPolicy::proxy(
                        &execution.context.snapshot,
                        &provider,
                    )
                    .as_deref(),
                )
                .await
            {
                Ok(auth) => {
                    provider_key = auth.bearer;
                    codex_account_id = auth.account_id;
                }
                Err(_) => {
                    *last_status = StatusCode::UNAUTHORIZED;
                    *last_detail = PublicError::new(*last_status).message().into();
                    emit_routing_skip(
                        execution,
                        attempt_index,
                        &provider,
                        &original_model,
                        "codex_oauth_resolution_failed",
                    );
                    continue;
                }
            }
        }
        let mut prepared = match build_attempt(
            &provider,
            &execution.context.snapshot.preferences,
            &provider_key,
            &execution.request_model,
            &original_model,
            &execution.method,
            &execution.uri,
            &execution.path,
            &execution.headers,
            &execution.input,
            &execution.request_id,
        ) {
            Ok(attempt) => attempt,
            Err(error) => {
                *last_status = StatusCode::BAD_REQUEST;
                *last_detail = public_build_detail(&error);
                RoutingTrace::from_execution(execution).skipped(
                    attempt_index,
                    &provider,
                    &original_model,
                    "attempt_build_failed",
                    Some(&error),
                );
                continue;
            }
        };
        if let Some(task) = execution.video_task_route.as_ref() {
            prepared.estimated_video_tokens = task.video_tokens;
        }
        prepared.provider_rate = provider_rate;
        if let Some(account_id) = codex_account_id {
            if let Ok(value) = HeaderValue::from_str(&account_id) {
                prepared.headers.insert("chatgpt-account-id", value);
            }
        }
        let attempt_id = format!("{}-r{}", execution.request_id, attempt_index + 1);
        if let Ok(value) = HeaderValue::from_str(&attempt_id) {
            prepared
                .headers
                .insert("x-uni-api-attempt-id", value.clone());
            if provider
                .preferences
                .get("oaix_routing_attempt_id")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                prepared.headers.insert("x-oaix-routing-attempt-id", value);
            }
        }
        let mut ready = match prepare_upstream_attempt(
            &execution.state,
            &provider,
            prepared,
            &execution.headers,
            &execution.path,
            None,
        )
        .await
        {
            Ok(ready) => ready,
            Err(error) => {
                *last_status = error.status;
                *last_detail = public_attempt_detail(&error);
                emit_routing_skip(
                    execution,
                    attempt_index,
                    &provider,
                    &original_model,
                    &error.failure_reason,
                );
                continue;
            }
        };
        let prepared = &mut ready.attempt;
        let attempt_started = Instant::now();
        unknown_400.dispatch(provider.name.as_ref(), &execution.request_id, &attempt_id);
        payload_413.dispatch(&provider.name, &execution.request_id, &attempt_id);
        prepared.tool_schema_repairs.record(
            &execution.request_id,
            &attempt_id,
            &provider.name,
            &execution.request_model,
            &execution.path,
        );
        prepared.dispatch = execution.arrival.map(|arrival| {
            arrival.attempt(
                crate::observability::metrics::MetricKey::new(
                    provider.name.as_ref(),
                    &execution.request_model,
                    &original_model,
                    &execution.path,
                    prepared.downstream_stream,
                ),
                execution.request_id.clone(),
                attempt_id,
                &execution.api_key,
            )
        });
        emit_attempt(
            &execution.request_id,
            &execution.trace_id,
            &execution.api_key_role,
            attempt_index,
            &provider,
            &execution.request_model,
            &original_model,
            &execution.path,
            prepared.downstream_stream,
            &execution.method,
            &prepared.url,
            "started",
            None,
        );
        let upstream_url = prepared.url.clone();
        return Some(GenericHedgePlan {
            context: GenericHedgeContext {
                attempt_index,
                attempt_started,
                provider,
                original_model,
                wire_model: prepared.wire_model.clone(),
                provider_key: provider_key_raw,
                upstream_url,
                downstream_stream: prepared.downstream_stream,
            },
            ready,
        });
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn emit_cache_routing(
    request: &str,
    trace: &str,
    index: usize,
    provider: &Provider,
    model: &str,
    upstream: &str,
    path: &str,
    stream: bool,
    outcome: &str,
    detail: Value,
) {
    let mut event = json!({"kind":"log","fugue_table":"app_events","event":"routing_attempt",
        "event_type":"routing_attempt","severity":"info","request_id":request,"trace_id":trace,
        "attempt_id":format!("{request}-r{}",index+1),"attempt_index":index+1,
        "provider":provider.name.as_ref(),"model":model,"actual_model":upstream,"path":path,
        "streaming":stream,"attempt_outcome":outcome});
    if let (Some(event), Some(detail)) = (event.as_object_mut(), detail.as_object()) {
        event.extend(detail.iter().map(|(k, v)| (k.clone(), v.clone())));
    }
    crate::observability::telemetry::emit(event);
}

pub(crate) fn emit_routing_skip(
    execution: &AttemptLoop,
    attempt_index: usize,
    provider: &Provider,
    original_model: &str,
    skip_reason: &str,
) {
    RoutingTrace::from_execution(execution).skipped(
        attempt_index,
        provider,
        original_model,
        skip_reason,
        None,
    );
}

struct RoutingTrace<'a> {
    request: &'a str,
    trace: &'a str,
    model: &'a str,
    path: &'a str,
    stream: bool,
}

impl<'a> RoutingTrace<'a> {
    fn from_execution(execution: &'a AttemptLoop) -> Self {
        Self {
            request: &execution.request_id,
            trace: &execution.trace_id,
            model: &execution.request_model,
            path: &execution.path,
            stream: execution
                .input
                .payload
                .as_ref()
                .and_then(|v| v.get("stream"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
        }
    }

    fn skipped(
        &self,
        index: usize,
        provider: &Provider,
        original_model: &str,
        reason: &str,
        error: Option<&str>,
    ) {
        let mut event = json!({
        "kind": "log",
        "fugue_table": "app_events",
        "event": "routing_attempt",
        "event_type": "routing_attempt",
        "severity": "info",
        "source": "uni-api-ember",
        "message": "uni-api-ember generic routing attempt",
        "request_id": self.request,
        "trace_id": self.trace,
        "path": self.path,
        "model": self.model,
        "provider": provider.name.as_ref(),
        "channel": provider.name.as_ref(),
        "actual_model": original_model,
        "attempt_id": format!("{}-r{}", self.request, index + 1),
        "attempt_index": index + 1,
        "attempt_outcome": "skipped",
        "skip_reason": reason,
        "phase": if reason == "attempt_build_failed" { "request_conversion" } else { "provider_selection" },
        "streaming": self.stream,
        "rust_generic_data_plane": true,
        });
        if let Some((code, field)) =
            error.and_then(crate::transport::http::conversion_error_location)
        {
            event["error"] = json!({"error_code":code,"error_param":field});
        }
        crate::observability::telemetry::emit(event);
    }
}

fn spawn_generic_hedge_attempt(
    pending: &mut HashMap<usize, (GenericHedgeContext, LiveAttempt)>,
    scheduler: &mut HedgeScheduler<usize, GenericHedgeSuccess, GenericHedgeFailure>,
    execution: &AttemptLoop,
    plan: GenericHedgePlan,
) {
    let state = execution.state.clone();
    let endpoint = execution.path.clone();
    let context = plan.context;
    let key = context.attempt_index;
    let live = state.channel_metrics.start(
        &context.provider.name,
        &execution.request_model,
        &context.original_model,
        &endpoint,
        context.downstream_stream,
    );
    pending.insert(key, (context.clone(), live));
    scheduler.spawn(key, move |trigger| async move {
        let trigger = trigger.with_pool(&state.responses);
        match dispatch_upstream_attempt(
            &state,
            &context.provider,
            plan.ready,
            &endpoint,
            Some(&trigger),
            false,
        )
        .await
        {
            Ok(success) => Ok(GenericHedgeSuccess { context, success }),
            Err(failure) => Err(GenericHedgeFailure { context, failure }),
        }
    });
}

pub(crate) async fn run_hedged_attempt_loop(
    mut execution: AttemptLoop,
    hedging: HedgingConfig,
) -> Response<Body> {
    let mut unknown_400 = std::mem::take(&mut execution.unknown_400);
    let mut payload_413 = payload_413::Retry::default();
    let mut scheduler = HedgeScheduler::new(hedging.max_inflight_attempts);
    let mut retried_buffer = false;
    let mut pending = HashMap::new();
    let mut cursor = crate::routing::retry::Cursor::default();
    let mut trigger_count = 0usize;
    let mut cancelled_count = 0usize;
    let mut last_status = StatusCode::BAD_GATEWAY;
    let mut last_detail = String::from("No upstream attempt succeeded");
    let mut last_upstream_response = None;
    let mut last_response_route = None;

    if let Some(plan) = next_generic_hedge_plan(
        &execution,
        &mut unknown_400,
        &mut payload_413,
        &mut cursor,
        &mut last_status,
        &mut last_detail,
    )
    .await
    {
        spawn_generic_hedge_attempt(&mut pending, &mut scheduler, &execution, plan);
    }

    while !scheduler.is_empty() {
        match scheduler.next_event().await {
            HedgeEvent::Triggered { key } => {
                debug_assert!(pending.contains_key(&key));
                trigger_count = trigger_count.saturating_add(1);
                if scheduler.has_capacity() && !payload_413.active() {
                    if let Some(plan) = next_generic_hedge_plan(
                        &execution,
                        &mut unknown_400,
                        &mut payload_413,
                        &mut cursor,
                        &mut last_status,
                        &mut last_detail,
                    )
                    .await
                    {
                        spawn_generic_hedge_attempt(&mut pending, &mut scheduler, &execution, plan);
                    }
                }
            }
            HedgeEvent::Succeeded { key, output } => {
                if let Some((_, live)) = pending.remove(&key) {
                    live.finish("completed", None, None);
                }
                let cancelled = scheduler.cancel_remaining();
                cancelled_count = cancelled_count.saturating_add(cancelled.len());
                for cancelled_key in cancelled {
                    if let Some((context, live)) = pending.remove(&cancelled_key) {
                        live.finish("hedge_cancelled", None, None);
                        emit_attempt(
                            &execution.request_id,
                            &execution.trace_id,
                            &execution.api_key_role,
                            context.attempt_index,
                            &context.provider,
                            &execution.request_model,
                            &context.original_model,
                            &execution.path,
                            context.downstream_stream,
                            &execution.method,
                            &context.upstream_url,
                            "cancelled",
                            None,
                        );
                    }
                }
                let GenericHedgeSuccess { context, success } = output;
                let AttemptSuccess {
                    response,
                    status,
                    usage,
                    fact_usage,
                    cache_completed: _,
                    stream_outcome,
                    collected_outcome,
                    upstream_url,
                } = success;
                debug_assert!(stream_outcome.is_none());
                let final_facts = crate::observability::outcome::FinalFacts::buffered(
                    collected_outcome.as_ref(),
                    status.as_u16(),
                    response.status().as_u16(),
                    context.downstream_stream,
                );
                execution.state.persistence.record_channel(ChannelStat {
                    terminal_kind: Some(final_facts.terminal.label().into()),
                    failure_reason: None,
                    response_completed: collected_outcome
                        .as_ref()
                        .map(|v| v["kind"] == "completed"),
                    transport_timing: None,
                    duration_ms: Some(context.attempt_started.elapsed().as_secs_f64() * 1000.0),
                    first_output_ms: collected_outcome
                        .as_ref()
                        .and_then(|v| v["first_output_ms"].as_f64()),
                    response_created_ms: collected_outcome
                        .as_ref()
                        .and_then(|v| v["response_created_ms"].as_f64()),
                    first_text_ms: collected_outcome
                        .as_ref()
                        .and_then(|v| v["first_text_ms"].as_f64()),
                    status: Some(status.as_u16()),
                    fact_usage: fact_usage.clone(),
                    request_id: execution.request_id.clone(),
                    attempt_id: format!("{}-r{}", execution.request_id, context.attempt_index + 1),
                    provider: context.provider.name.to_string(),
                    model: execution.request_model.clone(),
                    upstream_model: context.original_model.clone(),
                    api_key: execution.api_key.clone(),
                    provider_api_key: context.provider_key.clone(),
                    success: collected_outcome
                        .as_ref()
                        .is_none_or(|v| v["kind"] == "completed"),
                    endpoint: execution.path.clone(),
                    stream: context.downstream_stream,
                });
                execution
                    .state
                    .runtime
                    .reset_route_failure(&context.provider, &context.original_model)
                    .await;
                execution.state.persistence.record_request(RequestStat {
                    request_type: execution.context.facts.log_request_type(),
                    requested_service_tier: execution.context.facts.log_service_tier(),
                    fact_usage,
                    terminal_kind: Some(final_facts.terminal.label().into()),
                    response_completed: collected_outcome
                        .as_ref()
                        .map(|v| v["kind"] == "completed"),
                    is_flagged: collected_outcome
                        .as_ref()
                        .is_some_and(|v| v["kind"] != "completed"),
                    stream: context.downstream_stream,
                    status: status.as_u16(),
                    request_id: execution.request_id.clone(),
                    trace_id: execution.trace_id.clone(),
                    endpoint: execution.path.clone(),
                    client_ip: execution.client_ip.clone(),
                    process_time: execution.started.elapsed().as_secs_f64(),
                    first_response_time: context.attempt_started.elapsed().as_secs_f64(),
                    provider: context.provider.name.to_string(),
                    model: execution.request_model.clone(),
                    upstream_model: context.original_model.clone(),
                    api_key: execution.api_key.clone(),
                    prompt_tokens: usage.0,
                    completion_tokens: usage.1,
                    total_tokens: usage.2,
                    prompt_price: execution.prompt_price,
                    completion_price: execution.completion_price,
                    timing_spans: json!({
                        "runtime": "rust",
                        "unknown_400_retry_used": unknown_400.used(),
                        "stream_collection": collected_outcome,
                        "terminal": "hedge_winner",
                        "snapshot_revision": execution.context.snapshot.revision.as_ref(),
                        "route_group_id": execution.context.snapshot.routing.group_id(&execution.api_key, &execution.request_model),
                        "routing_revision": execution.context.snapshot.routing.revision(),
                        "final_facts": final_facts,
                        "attempt_count": unknown_400.sent(),
                        "winner_attempt_index": context.attempt_index + 1,
                        "hedge_trigger_count": trigger_count,
                        "hedge_cancelled_attempt_count": cancelled_count,
                        "upstream_ms": context.attempt_started.elapsed().as_millis(),
                    })
                    .to_string(),
                    ..RequestStat::default()
                });
                emit_attempt(
                    &execution.request_id,
                    &execution.trace_id,
                    &execution.api_key_role,
                    context.attempt_index,
                    &context.provider,
                    &execution.request_model,
                    &context.original_model,
                    &execution.path,
                    context.downstream_stream,
                    &execution.method,
                    &upstream_url,
                    "completed",
                    Some(status.as_u16()),
                );
                return response;
            }
            HedgeEvent::Failed { key, failure } => {
                if let Some((_, live)) = pending.remove(&key) {
                    live.finish("failed", None, None);
                }
                let GenericHedgeFailure {
                    context,
                    mut failure,
                } = failure;
                let policy = failure.policy(
                    Some(&context.provider),
                    &execution.path,
                    execution.auto_retry,
                    context.wire_model.as_deref(),
                );
                failure.status =
                    StatusCode::from_u16(policy.status).unwrap_or(StatusCode::BAD_GATEWAY);
                if let Some(response) = failure.response.as_mut() {
                    *response = upstream_failure_response(failure.status, response.headers());
                }
                last_status = failure.status;
                if policy.provider_model_unavailable {
                    last_detail = format!(
                        "All configured providers failed for model {}",
                        execution.request_model
                    );
                    last_upstream_response = None;
                    last_response_route = None;
                } else {
                    last_detail = public_attempt_detail(&failure);
                    last_response_route = failure.response.as_ref().map(|_| {
                        (
                            context.provider.name.to_string(),
                            context.original_model.clone(),
                            failure.observed_status(),
                        )
                    });
                    last_upstream_response = failure.response.take();
                }
                execution.state.persistence.record_channel(ChannelStat {
                    terminal_kind: None,
                    failure_reason: Some(failure.failure_reason.clone()),
                    response_completed: None,
                    transport_timing: None,
                    duration_ms: Some(context.attempt_started.elapsed().as_secs_f64() * 1000.0),
                    first_output_ms: None,
                    response_created_ms: None,
                    first_text_ms: None,
                    status: Some(failure.observed_status()),
                    fact_usage: Default::default(),
                    request_id: execution.request_id.clone(),
                    attempt_id: format!("{}-r{}", execution.request_id, context.attempt_index + 1),
                    provider: context.provider.name.to_string(),
                    model: execution.request_model.clone(),
                    upstream_model: context.original_model.clone(),
                    api_key: execution.api_key.clone(),
                    provider_api_key: context.provider_key.clone(),
                    success: false,
                    endpoint: execution.path.clone(),
                    stream: context.downstream_stream,
                });
                if !policy.request_scoped
                    && execution
                        .state
                        .runtime
                        .cool_failed_route(FailedRoute {
                            endpoint: &execution.path,
                            provider: &context.provider,
                            key: &context.provider_key,
                            original_model: &context.original_model,
                            has_alternative: execution.route.providers.len() > 1,
                            status: failure.status.as_u16(),
                            detail: &failure.detail,
                            provider_model_unavailable: policy.provider_model_unavailable,
                            reason: &failure.failure_reason,
                            attempt_id: &format!(
                                "{}-r{}",
                                execution.request_id,
                                context.attempt_index + 1
                            ),
                        })
                        .await
                    && policy.retryable
                    && !payload_413.active()
                {
                    cursor.prefer_sibling(&execution.route.providers, &context.provider);
                }
                if context.provider.engine.eq_ignore_ascii_case("codex")
                    && context.provider_key.contains(',')
                    && matches!(failure.status.as_u16(), 401..=403)
                    && !execution.state.runtime.is_diagnostic()
                    && crate::routing::health::classify(
                        &execution.path,
                        failure.status.as_u16(),
                        &failure.detail,
                        false,
                        &failure.failure_reason,
                    ) == crate::routing::health::Fault::Key
                {
                    execution
                        .state
                        .codex_oauth
                        .clear(&context.provider_key)
                        .await;
                }
                emit_attempt(
                    &execution.request_id,
                    &execution.trace_id,
                    &execution.api_key_role,
                    context.attempt_index,
                    &context.provider,
                    &execution.request_model,
                    &context.original_model,
                    &execution.path,
                    context.downstream_stream,
                    &execution.method,
                    &failure.upstream_url,
                    "failed",
                    Some(failure.observed_status()),
                );
                if failure.unknown_400() {
                    unknown_400.set_cause(
                        failure.observed_status(),
                        format!("{}-r{}", execution.request_id, context.attempt_index + 1),
                    );
                }
                let retryable = if payload_413.finished() {
                    false
                } else if failure.wire_http_413() {
                    unknown_400.failure(false, false);
                    payload_413.on_rejection(
                        execution.auto_retry
                            && unknown_400.can_attempt(execution.max_attempts)
                            && !execution
                                .headers
                                .contains_key(crate::routing::planner::TARGET_PROVIDER_HEADER)
                            && !crate::routing::failure::is_model_size_rejection(&failure.detail),
                        &execution.route.providers,
                        execution.context.facts.body_bytes,
                        &unknown_400,
                        &format!("{}-r{}", execution.request_id, context.attempt_index + 1),
                    )
                } else {
                    unknown_400.failure(policy.retryable, failure.unknown_400())
                };
                let local = is_precommit_limit(Some(&failure.failure_reason));
                let allow_buffer_retry = !local || (!retried_buffer && scheduler.is_empty());
                retried_buffer |= local;
                if retryable
                    && allow_buffer_retry
                    && (!payload_413.active() || scheduler.is_empty())
                    && !matches!(
                        failure.failure_reason.as_str(),
                        "stream_collection_after_output" | "local_collection_after_output"
                    )
                    && scheduler.has_capacity()
                    && execution.state.responses.allow_extra(!scheduler.is_empty())
                {
                    if let Some(plan) = next_generic_hedge_plan(
                        &execution,
                        &mut unknown_400,
                        &mut payload_413,
                        &mut cursor,
                        &mut last_status,
                        &mut last_detail,
                    )
                    .await
                    {
                        spawn_generic_hedge_attempt(&mut pending, &mut scheduler, &execution, plan);
                    }
                }
            }
        }
    }

    let response =
        last_upstream_response.unwrap_or_else(|| public_final_error(last_status, &last_detail));
    let mut final_facts =
        crate::observability::outcome::FinalFacts::exhausted(response.status().as_u16());
    final_facts.upstream_http_status = last_response_route.as_ref().map(|route| route.2);
    let route_group_id = execution
        .context
        .snapshot
        .routing
        .group_id(&execution.api_key, &execution.request_model);
    execution.state.persistence.record_request(RequestStat {
        request_type: execution.context.facts.log_request_type(),
        requested_service_tier: execution.context.facts.log_service_tier(),
        terminal_kind: Some(final_facts.terminal.label().into()),
        provider: last_response_route
            .as_ref()
            .map(|route| route.0.clone())
            .unwrap_or_default(),
        upstream_model: last_response_route
            .as_ref()
            .map(|route| route.1.clone())
            .unwrap_or_default(),
        stream: execution
            .input
            .payload
            .as_ref()
            .and_then(|v| v.get("stream"))
            .and_then(Value::as_bool)
            .unwrap_or(false),
        is_flagged: true,
        failure_reason: Some(
            execution
                .state
                .runtime
                .exhausted_reason(unknown_400.sent() > 0, response.status().as_u16())
                .into(),
        ),
        status: response.status().as_u16(),
        request_id: execution.request_id,
        trace_id: execution.trace_id,
        endpoint: execution.path,
        client_ip: execution.client_ip,
        process_time: execution.started.elapsed().as_secs_f64(),
        model: execution.request_model,
        api_key: execution.api_key,
        timing_spans: json!({
            "runtime":"rust",
            "terminal":"hedge_exhausted",
            "snapshot_revision": execution.context.snapshot.revision.as_ref(),
            "route_group_id": route_group_id,
            "routing_revision": execution.context.snapshot.routing.revision(),
            "final_facts": final_facts,
            "unknown_400_retry_used": unknown_400.used(),
            "attempt_count": unknown_400.sent(),
            "hedge_trigger_count": trigger_count,
            "hedge_cancelled_attempt_count": cancelled_count,
        })
        .to_string(),
        ..RequestStat::default()
    });
    response
}

pub(crate) async fn run_attempt_loop(execution: AttemptLoop) -> Response<Body> {
    let AttemptLoop {
        context,
        mut unknown_400,
        state,
        started,
        arrival,
        method,
        uri,
        path,
        headers,
        request_id,
        trace_id,
        client_ip,
        api_key,
        api_key_role,
        request_model,
        video_task_route,
        route,
        max_attempts,
        auto_retry,
        input,
        image_reservations: _image_reservations,
        prompt_price,
        completion_price,
        keepalive_updates,
        downstream_started,
    } = execution;
    // A diagnostic sibling endpoint is not the channel's serving endpoint.
    // Keep usage/attempt facts, but do not train routing health on its result.
    let fingerprint_probe =
        headers.contains_key(crate::routing::planner::FINGERPRINT_PROTOCOL_HEADER);
    debug_assert_eq!(
        context.admission,
        crate::routing::context::AdmissionReceipt::Request
    );
    let native_search = crate::protocols::gemini::grounding::requested(&uri);
    let strict_search = native_search
        || crate::protocols::gemini::grounding::chat_requested(
            &path,
            &request_model,
            input.payload.as_ref(),
        );
    if native_search
        && !input
            .payload
            .as_ref()
            .is_some_and(crate::protocols::gemini::grounding::search_only)
    {
        return crate::transport::http::json_error(
            StatusCode::BAD_REQUEST,
            "requireGrounding=true requires Google Search as the only tool",
        );
    }
    let snapshot_revision = context.snapshot.revision.to_string();
    let route_group_id = context.snapshot.routing.group_id(&api_key, &request_model);
    let routing_revision = context.snapshot.routing.revision();
    let mut last_status = StatusCode::BAD_GATEWAY;
    let mut last_detail = String::from("No upstream attempt succeeded");
    let mut last_upstream_response = None;
    let mut last_response_route = None;
    let mut upstream_failed = false;

    let mut cursor = crate::routing::retry::Cursor::default();
    let compaction_request = crate::routing::filters::request_type_for_endpoint(
        input.payload.as_ref().and_then(Value::as_object),
        &path,
    ) == Some("compaction");
    let require_access_programs = path == "/v1/responses"
        && !compaction_request
        && !headers.contains_key(crate::routing::planner::TARGET_PROVIDER_HEADER)
        && context
            .snapshot
            .routing
            .require_access_programs(&api_key, &request_model);
    let token_verification_key = (path == "/v1/responses"
        && !compaction_request
        && !fingerprint_probe
        && !headers.contains_key(crate::routing::planner::TARGET_PROVIDER_HEADER))
    .then(|| {
        context
            .snapshot
            .routing
            .token_verification_key(&api_key, &request_model)
    })
    .flatten();
    let mut access_programs_rejected = HashSet::new();
    let mut compaction_visited = HashSet::new();
    let mut search_incompatible = HashSet::new();
    let providers = &route.providers;
    let scan_limit = route.scan_limit(max_attempts, providers.len());
    let mut cache_fallback = None;
    let mut dispatched = 0usize;
    let mut retried_buffer = false;
    let mut payload_413 = payload_413::Retry::default();
    let mut refusal_retry = model_refusal::RefusalRetry::default();
    let routing_trace = RoutingTrace {
        request: &request_id,
        trace: &trace_id,
        model: &request_model,
        path: &path,
        stream: input
            .payload
            .as_ref()
            .and_then(|v| v.get("stream"))
            .and_then(Value::as_bool)
            .unwrap_or(false),
    };
    while (payload_413.has_candidate()
        || (!payload_413.active()
            && (cursor.available(scan_limit) || cache_fallback.is_some())
            && (!compaction_request || cursor.ordinal < providers.len())))
        && unknown_400.can_attempt(max_attempts.saturating_add(access_programs_rejected.len()))
    {
        let attempt_index = cursor.ordinal;
        let cache_last_resort = !payload_413.active() && !cursor.available(scan_limit);
        let provider = if payload_413.active() {
            providers[payload_413.next_candidate().expect("nonempty candidates")].clone()
        } else if cache_last_resort {
            cache_fallback.take().unwrap()
        } else {
            providers[cursor.select(&route, providers.len())].clone()
        };
        cursor.ordinal += 1;
        if access_programs_rejected.contains(provider.name.as_ref()) {
            routing_trace.skipped(
                attempt_index,
                &provider,
                "",
                crate::protocols::responses::processor::EMPTY_ACCESS_PROGRAMS,
                None,
            );
            continue;
        }
        if !state
            .runtime
            .channel_enabled(&api_key, &request_model, &provider.name)
            .await
        {
            routing_trace.skipped(attempt_index, &provider, "", "channel_disabled", None);
            continue;
        }
        if compaction_request && compaction_visited.contains(provider.name.as_ref()) {
            routing_trace.skipped(
                attempt_index,
                &provider,
                "",
                "compaction_already_visited",
                None,
            );
            continue;
        }
        if !unknown_400.may_dispatch(provider.name.as_ref()) {
            routing_trace.skipped(
                attempt_index,
                &provider,
                "",
                "retry_budget_route_excluded",
                None,
            );
            continue;
        }
        if refusal_retry.active() && unknown_400.visited(provider.name.as_ref()) {
            routing_trace.skipped(
                attempt_index,
                &provider,
                "",
                "model_refusal_already_visited",
                None,
            );
            continue;
        }
        let Some(original_model) = provider.models.get(&request_model).cloned() else {
            routing_trace.skipped(attempt_index, &provider, "", "model_not_mapped", None);
            continue;
        };
        if !refusal_retry.allows_model(&original_model) {
            routing_trace.skipped(
                attempt_index,
                &provider,
                &original_model,
                "model_refusal_different_model",
                None,
            );
            continue;
        }
        if strict_search
            && (!crate::providers::gemini::uses_native_api(&provider.engine)
                || search_incompatible.contains(&provider.name))
        {
            routing_trace.skipped(
                attempt_index,
                &provider,
                &original_model,
                "search_protocol_unsupported",
                None,
            );
            continue;
        }
        let key_selection = if let Some(route) = video_task_route
            .as_ref()
            .filter(|route| route.provider_name == provider.name.as_ref())
        {
            ProviderKeySelection::Selected(route.provider_key.clone(), None)
        } else {
            state
                .runtime
                .select_route_key(
                    &provider,
                    &original_model,
                    &path,
                    providers,
                    &api_key,
                    &request_model,
                )
                .await
        };
        let (provider_key_raw, provider_rate) = match key_selection {
            ProviderKeySelection::Selected(key, rate) => (key, rate),
            ProviderKeySelection::NoProviderKey => {
                if !upstream_failed {
                    last_status = StatusCode::BAD_GATEWAY;
                    last_detail = "No upstream channel is available".into();
                }
                routing_trace.skipped(
                    attempt_index,
                    &provider,
                    &original_model,
                    "provider_has_no_api_keys",
                    None,
                );
                continue;
            }
            selection => {
                if !upstream_failed {
                    last_status = StatusCode::TOO_MANY_REQUESTS;
                    last_detail = "All matching provider routes are cooling down".into();
                }
                routing_trace.skipped(
                    attempt_index,
                    &provider,
                    &original_model,
                    selection.skip_reason(),
                    None,
                );
                continue;
            }
        };
        let mut provider_key = provider_key_raw.clone();
        let mut codex_account_id = None;
        if provider.engine.eq_ignore_ascii_case("codex") && provider_key_raw.contains(',') {
            match state
                .codex_oauth
                .resolve(
                    &provider_key_raw,
                    crate::routing::attempt_policy::ResolvedAttemptPolicy::proxy(
                        &context.snapshot,
                        &provider,
                    )
                    .as_deref(),
                )
                .await
            {
                Ok(auth) => {
                    provider_key = auth.bearer;
                    codex_account_id = auth.account_id;
                }
                Err(_) => {
                    if !upstream_failed {
                        last_status = StatusCode::UNAUTHORIZED;
                        last_detail = PublicError::new(last_status).message().into();
                    }
                    routing_trace.skipped(
                        attempt_index,
                        &provider,
                        &original_model,
                        "codex_oauth_resolution_failed",
                        None,
                    );
                    continue;
                }
            }
        }
        let mut prepared = match build_attempt(
            &provider,
            &context.snapshot.preferences,
            &provider_key,
            &request_model,
            &original_model,
            &method,
            &uri,
            &path,
            &headers,
            &input,
            &request_id,
        ) {
            Ok(attempt) => attempt,
            Err(error) => {
                if !upstream_failed {
                    if crate::protocols::interactions::is_route(&path) {
                        if crate::protocols::interactions::capability_unavailable(&error) {
                            last_status = StatusCode::UNPROCESSABLE_ENTITY;
                            last_detail.clone_from(&error);
                        } else {
                            last_status = StatusCode::BAD_GATEWAY;
                            last_detail =
                                "Could not prepare a compatible Interactions upstream channel"
                                    .into();
                        }
                    } else {
                        last_status = StatusCode::BAD_REQUEST;
                        last_detail = public_build_detail(&error);
                    }
                }
                routing_trace.skipped(
                    attempt_index,
                    &provider,
                    &original_model,
                    "attempt_build_failed",
                    Some(&error),
                );
                continue;
            }
        };
        if refusal_retry.active()
            && (prepared.adapter != ResponseAdapter::Passthrough
                || prepared.downstream_protocol != DownstreamProtocol::Native
                || !prepared.upstream_stream)
        {
            routing_trace.skipped(
                attempt_index,
                &provider,
                &original_model,
                "model_refusal_incompatible_adapter",
                None,
            );
            continue;
        }
        if let Some(task) = video_task_route.as_ref() {
            prepared.estimated_video_tokens = task.video_tokens;
        }
        prepared.provider_rate = provider_rate;
        if let Some(account_id) = codex_account_id {
            if let Ok(value) = HeaderValue::from_str(&account_id) {
                prepared.headers.insert("chatgpt-account-id", value);
            }
        }
        let cache_candidate = if fingerprint_probe {
            None
        } else {
            state
                .runtime
                .explicit_cache
                .candidate(&api_key, &provider, &prepared, &path)
        };
        if let Some(mut detail) = cache_candidate
            .as_ref()
            .and_then(|c| state.runtime.explicit_cache.avoidance(c))
        {
            let skip = !cache_last_resort && providers.len() > 1;
            if skip {
                cache_fallback.get_or_insert_with(|| provider.clone());
                detail["skip_reason"] = json!("explicit_cache_prefix_rewrite");
            } else {
                detail["cache_guard_action"] = json!("availability_fallback");
            }
            emit_cache_routing(
                &request_id,
                &trace_id,
                attempt_index,
                &provider,
                &request_model,
                &original_model,
                &path,
                prepared.downstream_stream,
                if skip { "skipped" } else { "fallback" },
                detail,
            );
            if skip {
                continue;
            }
        }
        let mut ready = match prepare_upstream_attempt(
            &state,
            &provider,
            prepared,
            &headers,
            &path,
            keepalive_updates.as_ref(),
        )
        .await
        {
            Ok(ready) => ready,
            Err(error) => {
                if !upstream_failed {
                    last_status = error.status;
                    last_detail = public_attempt_detail(&error);
                }
                routing_trace.skipped(
                    attempt_index,
                    &provider,
                    &original_model,
                    &error.failure_reason,
                    None,
                );
                continue;
            }
        };
        if payload_413.active() && downstream_started.load(std::sync::atomic::Ordering::Acquire) {
            break;
        }
        if dispatched > 0 && !state.responses.allow_extra(false) {
            break;
        }
        let retry_recorded = (ready.attempt.downstream_stream
            && path == "/v1/responses"
            && ready.responses_policy.retry_agent_task_unavailable
            && !fingerprint_probe)
            .then(|| Arc::new(tokio::sync::Notify::new()));
        ready.responses_retry_recorded = retry_recorded.clone();
        let prepared = &mut ready.attempt;
        let attempt_started = Instant::now();
        if compaction_request {
            compaction_visited.insert(provider.name.to_string());
        }
        let attempt_id = format!("{request_id}-r{}", attempt_index + 1);
        unknown_400.dispatch(provider.name.as_ref(), &request_id, &attempt_id);
        payload_413.dispatch(&provider.name, &request_id, &attempt_id);
        prepared.tool_schema_repairs.record(
            &request_id,
            &attempt_id,
            &provider.name,
            &request_model,
            &path,
        );
        dispatched += 1;
        prepared.dispatch = arrival.map(|arrival| {
            arrival.attempt(
                crate::observability::metrics::MetricKey::new(
                    provider.name.as_ref(),
                    &request_model,
                    &original_model,
                    &path,
                    prepared.downstream_stream,
                ),
                request_id.clone(),
                format!("{request_id}-r{}", attempt_index + 1),
                &api_key,
            )
        });
        let downstream_stream = prepared.downstream_stream;
        let interactions_omitted = match prepared.downstream_protocol {
            DownstreamProtocol::InteractionsCompat(options)
            | DownstreamProtocol::InteractionsNative(options) => options.warning(),
            _ => None,
        };
        let wire_model = prepared.wire_model.clone();
        let token_check = token_verification_key.and_then(|key| {
            if !crate::providers::stream_mode::responses_wire(&provider.engine, &prepared.url)
                || prepared.adapter != ResponseAdapter::Passthrough
                || prepared.downstream_protocol != DownstreamProtocol::Native
            {
                return None;
            }
            let writer = state.persistence.fact_writer()?;
            let body = ready.wire_body.clone()?;
            if body.len() > crate::observability::token_verification::MAX_BODY_BYTES {
                return None;
            }
            Some((
                writer,
                key.to_owned(),
                body,
                crate::observability::metrics::MetricKey::new(
                    &provider.name,
                    &request_model,
                    &original_model,
                    &path,
                    downstream_stream,
                ),
                attempt_id.clone(),
            ))
        });
        emit_attempt(
            &request_id,
            &trace_id,
            &api_key_role,
            attempt_index,
            &provider,
            &request_model,
            &original_model,
            &path,
            downstream_stream,
            &method,
            &prepared.url,
            "started",
            None,
        );
        let live = state.channel_metrics.start(
            &provider.name,
            &request_model,
            &original_model,
            &path,
            downstream_stream,
        );
        let stream_gaps = ready.gaps.clone();
        match dispatch_upstream_attempt(
            &state,
            &provider,
            ready,
            &path,
            None,
            require_access_programs,
        )
        .await
        {
            Ok(success) => {
                let AttemptSuccess {
                    response,
                    status,
                    usage,
                    fact_usage,
                    cache_completed,
                    stream_outcome,
                    collected_outcome,
                    upstream_url,
                } = success;
                let mut response = response;
                let buffered_completed = response
                    .extensions_mut()
                    .remove::<CompletedResponsesJson>()
                    .is_some()
                    || collected_outcome
                        .as_ref()
                        .is_some_and(|v| v["kind"] == "completed");
                if let Some(value) = interactions_omitted
                    .as_deref()
                    .and_then(|v| HeaderValue::from_str(v).ok())
                {
                    response
                        .headers_mut()
                        .insert("x-uni-api-interactions-omitted", value);
                }
                let final_facts = crate::observability::outcome::FinalFacts::buffered(
                    collected_outcome.as_ref(),
                    status.as_u16(),
                    response.status().as_u16(),
                    downstream_stream,
                );
                let request_stat = RequestStat {
                    request_type: context.facts.log_request_type(),
                    requested_service_tier: context.facts.log_service_tier(),
                    fact_usage,
                    terminal_kind: Some(final_facts.terminal.label().into()),
                    response_completed: collected_outcome
                        .as_ref()
                        .map(|v| v["kind"] == "completed"),
                    is_flagged: collected_outcome
                        .as_ref()
                        .is_some_and(|v| v["kind"] != "completed"),
                    stream: downstream_stream,
                    upstream_model: original_model.clone(),
                    status: status.as_u16(),
                    request_id: request_id.clone(),
                    trace_id: trace_id.clone(),
                    endpoint: path.clone(),
                    client_ip: client_ip.clone(),
                    process_time: started.elapsed().as_secs_f64(),
                    first_response_time: attempt_started.elapsed().as_secs_f64(),
                    provider: provider.name.to_string(),
                    model: request_model.clone(),
                    api_key: api_key.clone(),
                    prompt_tokens: usage.0,
                    completion_tokens: usage.1,
                    total_tokens: usage.2,
                    prompt_price,
                    completion_price,
                    timing_spans: json!({
                        "runtime": "rust",
                        "snapshot_revision": snapshot_revision,
                        "route_group_id": route_group_id,
                        "routing_revision": routing_revision,
                        "final_facts": final_facts,
                        "unknown_400_retry_used": unknown_400.used(),
                        "stream_collection": collected_outcome,
                        "attempt_count": dispatched,
                        "interactions_omitted": interactions_omitted,
                        "upstream_ms": attempt_started.elapsed().as_millis(),
                    })
                    .to_string(),
                    ..RequestStat::default()
                };
                if let Some(stream_outcome) = stream_outcome {
                    let downstream_status = response.status().as_u16();
                    let (completion_tx, completion_rx) = tokio::sync::watch::channel(None);
                    response.extensions_mut().insert(
                        crate::observability::outcome::CompletionReceipt(completion_rx),
                    );
                    let outcome_state = state.clone();
                    let outcome_provider = provider.clone();
                    let outcome_original_model = original_model.clone();
                    let outcome_provider_key = provider_key_raw.clone();
                    let outcome_request_id = request_id.clone();
                    let outcome_trace_id = trace_id.clone();
                    let outcome_role = api_key_role.clone();
                    let outcome_model = request_model.clone();
                    let outcome_api_key = api_key.clone();
                    let outcome_path = path.clone();
                    let outcome_method = method.clone();
                    let stream_route_group_id = route_group_id.map(str::to_owned);
                    let stream_routing_revision = routing_revision.map(str::to_owned);
                    let has_alternative = if route.preferred_count > 0 {
                        route.has_distinct_provider(&provider)
                    } else {
                        providers.len() > 1
                    };
                    tokio::spawn(async move {
                        let outcome = stream_outcome.await.unwrap_or_else(|_| {
                            provider_stream::StreamOutcome {
                                usage: (0, 0, 0),
                                fact_usage: Default::default(),
                                success: false,
                                observational_only: false,
                                status_code: 502,
                                detail: "provider stream outcome was canceled".into(),
                                failure_reason: Some("other"),
                                terminal_kind: None,
                                response_completed: None,
                                first_output_ms: None,
                                response_created_ms: None,
                                first_text_ms: None,
                            }
                        });
                        live.finish(
                            if outcome.success {
                                "completed"
                            } else {
                                "failed"
                            },
                            None,
                            outcome.first_output_ms,
                        );
                        if let Some(detail) = outcome_state.runtime.explicit_cache.observe(
                            cache_candidate.as_ref(),
                            &outcome.fact_usage,
                            outcome.success,
                            &outcome_request_id,
                        ) {
                            emit_cache_routing(
                                &outcome_request_id,
                                &outcome_trace_id,
                                attempt_index,
                                &outcome_provider,
                                &outcome_model,
                                &outcome_original_model,
                                &outcome_path,
                                downstream_stream,
                                "observed",
                                detail,
                            );
                        }
                        let final_facts = crate::observability::outcome::FinalFacts::stream(
                            &outcome,
                            status.as_u16(),
                            downstream_status,
                        );
                        let _ = completion_tx.send(Some(outcome.success));
                        let mut request_stat = request_stat;
                        if outcome.success && outcome.response_completed == Some(true) {
                            if let (Some((writer, key, body, metric, attempt)), Some(reported)) =
                                (token_check, outcome.fact_usage.input)
                            {
                                let fact = crate::observability::token_verification::fact(
                                    &metric,
                                    &outcome_api_key,
                                    &outcome_request_id,
                                    &attempt,
                                );
                                crate::observability::token_verification::submit(
                                    writer, &key, body, fact, reported,
                                );
                            }
                        }
                        request_stat.process_time = started.elapsed().as_secs_f64();
                        request_stat.prompt_tokens = outcome.usage.0;
                        request_stat.completion_tokens = outcome.usage.1;
                        request_stat.total_tokens = outcome.usage.2;
                        request_stat.fact_usage = outcome.fact_usage.clone();
                        request_stat.first_output_ms = outcome.first_output_ms;
                        request_stat.response_created_ms = outcome.response_created_ms;
                        request_stat.first_text_ms = outcome.first_text_ms;
                        request_stat.status = outcome.status_code;
                        request_stat.is_flagged = !outcome.success;
                        request_stat.failure_reason = outcome.failure_reason.map(str::to_owned);
                        request_stat.terminal_kind = Some(final_facts.terminal.label().to_owned());
                        request_stat.response_completed = final_facts.response_completed;
                        let retryable_incomplete = outcome.failure_reason
                            == Some(crate::protocols::responses::events::RETRYABLE_INCOMPLETE);
                        request_stat.timing_spans = json!({
                            "runtime": "rust",
                            "snapshot_revision": snapshot_revision,
                            "route_group_id": stream_route_group_id,
                            "routing_revision": stream_routing_revision,
                            "final_facts": final_facts,
                            "downstream_http_status": downstream_status,
                            "attempt_count": dispatched,
                            "interactions_omitted": interactions_omitted,
                            "upstream_ms": attempt_started.elapsed().as_millis(),
                            "terminal": if outcome.success { "stream_completed" } else { "stream_failed" },
                            "downstream_terminal_type": retryable_incomplete.then_some("response.failed"),
                            "incomplete_reason": retryable_incomplete.then_some("agent_task_unavailable"),
                            "status_code": outcome.status_code,
                            "first_output_ms": outcome.first_output_ms,
                        })
                        .to_string();
                        outcome_state.persistence.record_channel(ChannelStat {
                            terminal_kind: Some(final_facts.terminal.label().to_owned()),
                            failure_reason: outcome.failure_reason.map(str::to_owned),
                            response_completed: outcome.response_completed,
                            transport_timing: stream_gaps.timing(),
                            duration_ms: Some(attempt_started.elapsed().as_secs_f64() * 1000.0),
                            first_output_ms: outcome.first_output_ms,
                            response_created_ms: outcome.response_created_ms,
                            first_text_ms: outcome.first_text_ms,
                            status: Some(if retryable_incomplete {
                                status.as_u16()
                            } else {
                                outcome.status_code
                            }),
                            fact_usage: outcome.fact_usage.clone(),
                            request_id: outcome_request_id.clone(),
                            attempt_id: format!("{}-r{}", outcome_request_id, attempt_index + 1),
                            provider: outcome_provider.name.to_string(),
                            model: outcome_model.clone(),
                            upstream_model: outcome_original_model.clone(),
                            api_key: outcome_api_key,
                            provider_api_key: outcome_provider_key.clone(),
                            success: outcome.success,
                            endpoint: outcome_path.clone(),
                            stream: downstream_stream,
                        });
                        let recorded_status = if outcome.success {
                            if !outcome.observational_only && !fingerprint_probe {
                                outcome_state
                                    .runtime
                                    .reset_route_failure(&outcome_provider, &outcome_original_model)
                                    .await;
                            }
                            status.as_u16()
                        } else if outcome.observational_only
                            || outcome
                                .failure_reason
                                .is_some_and(crate::routing::health::local)
                            || outcome.status_code < 400
                            || outcome.status_code == 499
                        {
                            outcome.status_code
                        } else {
                            let policy = classify_provider_failure(
                                outcome.status_code,
                                &outcome.detail,
                                Some(&outcome_provider),
                                &outcome_path,
                                auto_retry,
                                wire_model.as_deref(),
                            );
                            if !fingerprint_probe && !policy.request_scoped {
                                outcome_state
                                    .runtime
                                    .cool_failed_route(FailedRoute {
                                        endpoint: &outcome_path,
                                        provider: &outcome_provider,
                                        key: &outcome_provider_key,
                                        original_model: &outcome_original_model,
                                        has_alternative,
                                        status: policy.status,
                                        detail: &outcome.detail,
                                        provider_model_unavailable: policy
                                            .provider_model_unavailable,
                                        reason: outcome.failure_reason.unwrap_or_default(),
                                        attempt_id: &format!(
                                            "{}-r{}",
                                            outcome_request_id,
                                            attempt_index + 1
                                        ),
                                    })
                                    .await;
                            }
                            if outcome_provider.engine.eq_ignore_ascii_case("codex")
                                && outcome_provider_key.contains(',')
                                && matches!(policy.status, 401..=403)
                                && !outcome_state.runtime.is_diagnostic()
                                && crate::routing::health::classify(
                                    &outcome_path,
                                    policy.status,
                                    &outcome.detail,
                                    false,
                                    outcome.failure_reason.unwrap_or_default(),
                                ) == crate::routing::health::Fault::Key
                            {
                                outcome_state.codex_oauth.clear(&outcome_provider_key).await;
                            }
                            policy.status
                        };
                        outcome_state.persistence.record_request(request_stat);
                        if let Some(recorded) = retry_recorded {
                            recorded.notify_one();
                        }
                        crate::observability::metrics::global().response_timings(
                            &outcome_provider.name,
                            &outcome_model,
                            &outcome_original_model,
                            &outcome_path,
                            downstream_stream,
                            outcome.response_created_ms,
                            outcome.first_text_ms,
                        );
                        emit_attempt_with_first_output(
                            &outcome_request_id,
                            &outcome_trace_id,
                            &outcome_role,
                            attempt_index,
                            &outcome_provider,
                            &outcome_model,
                            &outcome_original_model,
                            &outcome_path,
                            downstream_stream,
                            &outcome_method,
                            &upstream_url,
                            if outcome.success {
                                "completed"
                            } else {
                                "failed"
                            },
                            Some(recorded_status),
                            outcome.first_output_ms,
                            Some(&outcome),
                        );
                    });
                    return response;
                }
                live.finish("completed", None, None);
                if let Some(detail) = state.runtime.explicit_cache.observe(
                    cache_candidate.as_ref(),
                    &request_stat.fact_usage,
                    cache_completed,
                    &request_id,
                ) {
                    emit_cache_routing(
                        &request_id,
                        &trace_id,
                        attempt_index,
                        &provider,
                        &request_model,
                        &original_model,
                        &path,
                        downstream_stream,
                        "observed",
                        detail,
                    );
                }
                state.persistence.record_channel(ChannelStat {
                    terminal_kind: Some(final_facts.terminal.label().into()),
                    failure_reason: None,
                    response_completed: collected_outcome
                        .as_ref()
                        .map(|v| v["kind"] == "completed"),
                    transport_timing: stream_gaps.timing(),
                    duration_ms: Some(attempt_started.elapsed().as_secs_f64() * 1000.0),
                    first_output_ms: collected_outcome
                        .as_ref()
                        .and_then(|v| v["first_output_ms"].as_f64()),
                    response_created_ms: collected_outcome
                        .as_ref()
                        .and_then(|v| v["response_created_ms"].as_f64()),
                    first_text_ms: collected_outcome
                        .as_ref()
                        .and_then(|v| v["first_text_ms"].as_f64()),
                    status: Some(status.as_u16()),
                    fact_usage: request_stat.fact_usage.clone(),
                    request_id: request_id.clone(),
                    attempt_id: format!("{}-r{}", request_id, attempt_index + 1),
                    provider: provider.name.to_string(),
                    model: request_model.clone(),
                    upstream_model: original_model.clone(),
                    api_key: api_key.clone(),
                    provider_api_key: provider_key_raw.clone(),
                    success: collected_outcome
                        .as_ref()
                        .is_none_or(|v| v["kind"] == "completed"),
                    endpoint: path.clone(),
                    stream: downstream_stream,
                });
                if !strict_search && !fingerprint_probe {
                    state
                        .runtime
                        .reset_route_failure(&provider, &original_model)
                        .await;
                }
                if status.is_success() && buffered_completed {
                    if let (Some((writer, key, body, metric, attempt)), Some(reported)) =
                        (token_check, request_stat.fact_usage.input)
                    {
                        let fact = crate::observability::token_verification::fact(
                            &metric,
                            &api_key,
                            &request_id,
                            &attempt,
                        );
                        crate::observability::token_verification::submit(
                            writer, &key, body, fact, reported,
                        );
                    }
                }
                state.persistence.record_request(request_stat);
                emit_attempt(
                    &request_id,
                    &trace_id,
                    &api_key_role,
                    attempt_index,
                    &provider,
                    &request_model,
                    &original_model,
                    &path,
                    downstream_stream,
                    &method,
                    &upstream_url,
                    "completed",
                    Some(status.as_u16()),
                );
                return response;
            }
            Err(mut failure) => {
                live.finish("failed", None, None);
                upstream_failed = true;
                if failure.failure_reason
                    == crate::protocols::responses::processor::EMPTY_ACCESS_PROGRAMS
                {
                    access_programs_rejected.insert(provider.name.clone());
                }
                if strict_search
                    && crate::protocols::gemini::grounding::retryable(&failure.failure_reason)
                {
                    search_incompatible.insert(provider.name.clone());
                }
                let interactions = crate::protocols::interactions::is_route(&path);
                let policy =
                    failure.policy(Some(&provider), &path, auto_retry, wire_model.as_deref());
                if !interactions {
                    failure.status =
                        StatusCode::from_u16(policy.status).unwrap_or(StatusCode::BAD_GATEWAY);
                }
                if let Some(response) = failure.response.as_mut() {
                    *response = upstream_failure_response(failure.status, response.headers());
                }
                last_status = failure.status;
                if policy.provider_model_unavailable && !interactions {
                    last_detail =
                        format!("All configured providers failed for model {request_model}");
                    last_upstream_response = None;
                    last_response_route = None;
                } else {
                    last_detail = public_attempt_detail(&failure);
                    last_response_route = failure.response.as_ref().map(|_| {
                        (
                            provider.name.to_string(),
                            original_model.clone(),
                            failure.observed_status(),
                        )
                    });
                    last_upstream_response = failure.response.take();
                }
                let refusal_attempt = failure.refusal.take();
                let refusal_usage = refusal_attempt
                    .as_ref()
                    .map(|refusal| refusal.fact_usage.clone())
                    .unwrap_or_default();
                let is_model_refusal =
                    model_refusal::RefusalRetry::is_refusal_reason(&failure.failure_reason);
                state.persistence.record_channel(ChannelStat {
                    terminal_kind: is_model_refusal.then(|| "completed".into()),
                    failure_reason: Some(failure.failure_reason.clone()),
                    response_completed: is_model_refusal.then_some(true),
                    transport_timing: stream_gaps.timing(),
                    duration_ms: Some(attempt_started.elapsed().as_secs_f64() * 1000.0),
                    first_output_ms: None,
                    response_created_ms: None,
                    first_text_ms: None,
                    status: Some(failure.observed_status()),
                    fact_usage: refusal_usage,
                    request_id: request_id.clone(),
                    attempt_id: attempt_id.clone(),
                    provider: provider.name.to_string(),
                    model: request_model.clone(),
                    upstream_model: original_model.clone(),
                    api_key: api_key.clone(),
                    provider_api_key: provider_key_raw.clone(),
                    success: false,
                    endpoint: path.clone(),
                    stream: downstream_stream,
                });
                if !strict_search
                    && !fingerprint_probe
                    && !policy.request_scoped
                    && state
                        .runtime
                        .cool_failed_route(FailedRoute {
                            endpoint: &path,
                            provider: &provider,
                            key: &provider_key_raw,
                            original_model: &original_model,
                            has_alternative: if route.preferred_count > 0 {
                                route.has_distinct_provider(&provider)
                            } else {
                                providers.len() > 1
                            },
                            status: failure.status.as_u16(),
                            detail: &failure.detail,
                            provider_model_unavailable: policy.provider_model_unavailable,
                            reason: &failure.failure_reason,
                            attempt_id: &format!("{}-r{}", request_id, attempt_index + 1),
                        })
                        .await
                    && policy.retryable
                    && !payload_413.active()
                    && !compaction_request
                {
                    cursor.prefer_sibling(providers, &provider);
                }
                if provider.engine.eq_ignore_ascii_case("codex")
                    && provider_key_raw.contains(',')
                    && matches!(failure.status.as_u16(), 401..=403)
                    && !state.runtime.is_diagnostic()
                    && crate::routing::health::classify(
                        &path,
                        failure.status.as_u16(),
                        &failure.detail,
                        false,
                        &failure.failure_reason,
                    ) == crate::routing::health::Fault::Key
                {
                    state.codex_oauth.clear(&provider_key_raw).await;
                }
                emit_attempt(
                    &request_id,
                    &trace_id,
                    &api_key_role,
                    attempt_index,
                    &provider,
                    &request_model,
                    &original_model,
                    &path,
                    downstream_stream,
                    &method,
                    &failure.upstream_url,
                    "failed",
                    Some(failure.observed_status()),
                );
                if context.facts.audio
                    && (failure.failure_reason.starts_with("upstream_http_")
                        || failure.failure_reason == "upstream_400_sse")
                    && crate::routing::audio::rejected_detail(
                        &failure.detail,
                        if failure.failure_reason == "upstream_400_sse" {
                            400
                        } else {
                            failure.observed_status()
                        },
                    )
                {
                    state
                        .runtime
                        .observe_audio(
                            &context.snapshot,
                            &provider,
                            &context.facts.model,
                            false,
                            None,
                        )
                        .await;
                }
                let upstream_400 = failure.unknown_400();
                let tier_rejected = upstream_400
                    && crate::routing::service_tier::rejected(&provider, &failure.detail);
                if upstream_400 && !tier_rejected {
                    unknown_400.set_cause(
                        failure.observed_status(),
                        format!("{request_id}-r{}", attempt_index + 1),
                    );
                }
                let retryable = if let Some(captured) = refusal_attempt {
                    let can_retry = auto_retry
                        && !interactions
                        && video_task_route.is_none()
                        && !downstream_started.load(std::sync::atomic::Ordering::Acquire)
                        && !headers.contains_key(crate::routing::planner::TARGET_PROVIDER_HEADER)
                        && unknown_400.can_attempt(max_attempts);
                    let stop_details = model_refusal::RefusalRetry::stop_details_summary(
                        captured.stop_details.as_ref(),
                    );
                    crate::observability::request_trace::log(json!({
                        "kind": "log",
                        "fugue_table": "app_events",
                        "source": "uni-api-ember",
                        "event": "messages_model_refusal",
                        "event_type": "messages_model_refusal",
                        "severity": "info",
                        "request_id": request_id,
                        "trace_id": trace_id,
                        "attempt_id": attempt_id,
                        "provider": provider.name.as_ref(),
                        "model": request_model,
                        "actual_model": original_model,
                        "path": path,
                        "streaming": downstream_stream,
                        "attempt_status_code": 200,
                        "failure_reason": crate::protocols::messages::MODEL_REFUSAL,
                        "stop_details": stop_details,
                        "input_tokens": captured.fact_usage.input,
                        "output_tokens": captured.fact_usage.output,
                        "cache_read_tokens": captured.fact_usage.cache_read,
                        "cache_write_tokens": captured.fact_usage.cache_write,
                        "cache_write_1h_tokens": captured.fact_usage.cache_write_1h,
                        "retrying": can_retry,
                    }));
                    let allow = refusal_retry.record_refusal(
                        captured,
                        provider.name.to_string(),
                        original_model.clone(),
                        attempt_id.clone(),
                        attempt_started.elapsed().as_millis(),
                        can_retry,
                    );
                    unknown_400.failure(allow, false)
                } else if payload_413.finished() {
                    false
                } else if failure.wire_http_413() {
                    unknown_400.failure(false, false);
                    payload_413.on_rejection(
                        auto_retry
                            && !interactions
                            && video_task_route.is_none()
                            && unknown_400.can_attempt(max_attempts)
                            && !downstream_started.load(std::sync::atomic::Ordering::Acquire)
                            && !headers
                                .contains_key(crate::routing::planner::TARGET_PROVIDER_HEADER)
                            && !crate::routing::failure::is_model_size_rejection(&failure.detail),
                        providers,
                        context.facts.body_bytes,
                        &unknown_400,
                        &format!("{request_id}-r{}", attempt_index + 1),
                    )
                } else {
                    unknown_400.failure(
                        policy.retryable || (tier_rejected && auto_retry),
                        upstream_400 && !tier_rejected,
                    )
                };
                if is_precommit_limit(Some(&failure.failure_reason)) {
                    if retried_buffer {
                        break;
                    }
                    retried_buffer = true;
                }
                if interactions
                    || !retryable
                    || matches!(
                        failure.failure_reason.as_str(),
                        "stream_collection_after_output" | "local_collection_after_output"
                    )
                {
                    break;
                }
            }
        }
    }

    if let Some(saved) = refusal_retry.take_saved() {
        let fact_usage = saved.captured.fact_usage.clone();
        let stop_details =
            model_refusal::RefusalRetry::stop_details_summary(saved.captured.stop_details.as_ref());
        let provider_name = saved.provider.clone();
        let upstream_model = saved.upstream_model.clone();
        let source_attempt_id = saved.attempt_id.clone();
        let upstream_ms = saved.attempt_ms;
        let response = saved.into_response();
        let final_facts = crate::observability::outcome::FinalFacts {
            terminal: crate::observability::outcome::TerminalKind::Completed,
            response_completed: Some(true),
            business_committed: Some(true),
            upstream_http_status: Some(200),
            downstream_http_status: Some(response.status().as_u16()),
            semantic_status: 200,
        };
        state.persistence.record_request(RequestStat {
            request_type: context.facts.log_request_type(),
            requested_service_tier: context.facts.log_service_tier(),
            fact_usage,
            terminal_kind: Some(final_facts.terminal.label().into()),
            response_completed: Some(true),
            provider: provider_name,
            upstream_model,
            is_flagged: false,
            failure_reason: Some(crate::protocols::messages::MODEL_REFUSAL.into()),
            status: response.status().as_u16(),
            stream: input
                .payload
                .as_ref()
                .and_then(|v| v.get("stream"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
            request_id,
            trace_id,
            endpoint: path,
            client_ip,
            process_time: started.elapsed().as_secs_f64(),
            model: request_model,
            api_key,
            prompt_price,
            completion_price,
            timing_spans: json!({
                "runtime": "rust",
                "snapshot_revision": snapshot_revision,
                "route_group_id": route_group_id,
                "routing_revision": routing_revision,
                "final_facts": final_facts,
                "terminal": "model_refusal_fallback",
                "served_from_saved_refusal": true,
                "refusal_attempt_id": source_attempt_id,
                "stop_details": stop_details,
                "unknown_400_retry_used": unknown_400.used(),
                "attempt_count": dispatched,
                "upstream_ms": upstream_ms,
            })
            .to_string(),
            ..RequestStat::default()
        });
        return response;
    }
    let response =
        last_upstream_response.unwrap_or_else(|| public_final_error(last_status, &last_detail));
    let mut final_facts =
        crate::observability::outcome::FinalFacts::exhausted(response.status().as_u16());
    final_facts.upstream_http_status = last_response_route.as_ref().map(|route| route.2);
    state.persistence.record_request(RequestStat {
        request_type: context.facts.log_request_type(),
        requested_service_tier: context.facts.log_service_tier(),
        terminal_kind: Some(final_facts.terminal.label().into()),
        provider: last_response_route.as_ref().map(|route| route.0.clone()).unwrap_or_default(),
        upstream_model: last_response_route.as_ref().map(|route| route.1.clone()).unwrap_or_default(),
        is_flagged: true,
        failure_reason: Some(state.runtime.exhausted_reason(dispatched>0, response.status().as_u16()).into()),
        status: response.status().as_u16(),
        stream: input
            .payload
            .as_ref()
            .and_then(|v| v.get("stream"))
            .and_then(Value::as_bool)
            .unwrap_or(false),
        request_id,
        trace_id,
        endpoint: path,
        client_ip,
        process_time: started.elapsed().as_secs_f64(),
        model: request_model,
        api_key,
        timing_spans: json!({"runtime":"rust","snapshot_revision":snapshot_revision,"route_group_id":route_group_id,"routing_revision":routing_revision,"final_facts":final_facts,"terminal":"route_exhausted","unknown_400_retry_used":unknown_400.used(),"attempt_count":dispatched}).to_string(),
        ..RequestStat::default()
    });
    response
}

fn public_build_detail(error: &str) -> String {
    if let Some((code, field)) = crate::transport::http::conversion_error_location(error) {
        format!("{code}: {field}: Unable to convert request field")
    } else {
        "Could not prepare an upstream request".into()
    }
}

fn public_attempt_detail(failure: &AttemptFailure) -> String {
    if failure.failure_reason == "gemini_prompt_blocked" {
        "Gemini blocked the prompt (SAFETY)".into()
    } else if failure.failure_reason == crate::protocols::chat::MISSING_TOOL_CALL {
        crate::protocols::chat::MISSING_TOOL_CALL_DETAIL.into()
    } else {
        PublicError::new(failure.status).message().into()
    }
}

fn public_final_error(status: StatusCode, detail: &str) -> Response<Body> {
    if status == StatusCode::BAD_GATEWAY
        && detail == crate::protocols::chat::MISSING_TOOL_CALL_DETAIL
    {
        return json_response(
            status,
            json!({"error": crate::protocols::chat::missing_tool_error()}),
        );
    }
    if status == StatusCode::UNPROCESSABLE_ENTITY
        && crate::protocols::interactions::capability_unavailable(detail)
        || status == StatusCode::BAD_REQUEST
            && (crate::transport::http::conversion_error_location(detail).is_some()
                || detail == "Gemini blocked the prompt (SAFETY)")
    {
        json_error(status, detail)
    } else {
        upstream_error::response(status)
    }
}

fn upstream_failure_response(status: StatusCode, headers: &HeaderMap) -> Response<Body> {
    let mut output = PublicError::new(status).response(headers);
    output
        .headers_mut()
        .insert("x-uni-api-runtime", HeaderValue::from_static("rust"));
    output
}

pub(crate) struct AttemptSuccess {
    pub(crate) cache_completed: bool,
    pub(crate) response: Response<Body>,
    pub(crate) status: StatusCode,
    pub(crate) usage: (i64, i64, i64),
    pub(crate) fact_usage: crate::observability::usage::FactUsage,
    pub(crate) collected_outcome: Option<Value>,
    pub(crate) stream_outcome:
        Option<tokio::sync::oneshot::Receiver<provider_stream::StreamOutcome>>,
    pub(crate) upstream_url: String,
}

// Only attribution headers survive a protocol conversion. Forwarding content
// type/length or other representation headers would describe the wrong body.
pub(crate) fn copy_oaix_headers(source: &HeaderMap, target: &mut HeaderMap) {
    for (name, value) in source {
        if let Some(value) = crate::transport::http::oaix_header(name.as_str(), value) {
            target.append(name.clone(), value);
        }
    }
}

fn precommit_reason(reason: Option<&str>) -> String {
    match reason {
        Some("upstream_400") => "upstream_400_sse".into(),
        other => other.unwrap_or("other").into(),
    }
}

pub(crate) struct AttemptFailure {
    pub(crate) failure_reason: String,
    pub(crate) status: StatusCode,
    pub(crate) detail: String,
    pub(crate) upstream_url: String,
    pub(crate) response: Option<Response<Body>>,
    pub(crate) refusal: Option<crate::protocols::messages::CapturedRefusal>,
}

impl AttemptFailure {
    fn missing_required_tool(upstream_url: String) -> Self {
        Self {
            failure_reason: crate::protocols::chat::MISSING_TOOL_CALL.into(),
            status: StatusCode::BAD_GATEWAY,
            detail: crate::protocols::chat::MISSING_TOOL_CALL_DETAIL.into(),
            upstream_url,
            response: None,
            refusal: None,
        }
    }

    fn unknown_400(&self) -> bool {
        self.status == StatusCode::BAD_REQUEST
            && matches!(
                self.failure_reason.as_str(),
                "upstream_http_400" | "upstream_400_sse"
            )
    }
    fn wire_http_413(&self) -> bool {
        self.failure_reason == "upstream_http_413"
    }
    fn observed_status(&self) -> u16 {
        if is_precommit_limit(Some(&self.failure_reason))
            || matches!(
                self.failure_reason.as_str(),
                "upstream_400_sse"
                    | crate::routing::health::LOCAL_COLLECT_LIMIT
                    | crate::routing::health::LOCAL_BODY_LIMIT
                    | "local_collection_after_output"
                    | crate::protocols::gemini::grounding::MISSING
                    | crate::protocols::messages::MODEL_REFUSAL
                    | crate::protocols::responses::processor::EMPTY_ACCESS_PROGRAMS
            )
        {
            200
        } else if self
            .failure_reason
            .starts_with(crate::protocols::gemini::grounding::UNSUPPORTED)
        {
            self.failure_reason
                .rsplit_once('_')
                .and_then(|(_, status)| status.parse().ok())
                .unwrap_or(self.status.as_u16())
        } else {
            // The routing policy may remap the returned status. HTTP failures
            // carry the immutable wire status in this gateway-generated code.
            self.failure_reason
                .strip_prefix("upstream_http_")
                .and_then(|status| status.parse::<u16>().ok())
                .filter(|status| (100..=599).contains(status))
                .unwrap_or(self.status.as_u16())
        }
    }
    fn policy(
        &self,
        provider: Option<&Provider>,
        endpoint: &str,
        auto_retry: bool,
        upstream_model: Option<&str>,
    ) -> crate::routing::types::ProviderFailurePolicy {
        if self.failure_reason == crate::protocols::responses::processor::EMPTY_ACCESS_PROGRAMS {
            return crate::routing::types::ProviderFailurePolicy {
                status: 502,
                retryable: true,
                request_scoped: true,
                provider_model_unavailable: false,
            };
        }
        if self.failure_reason == crate::protocols::messages::MODEL_REFUSAL {
            return crate::routing::types::ProviderFailurePolicy {
                status: StatusCode::OK.as_u16(),
                retryable: auto_retry,
                request_scoped: true,
                provider_model_unavailable: false,
            };
        }
        let mut policy = classify_provider_failure(
            self.status.as_u16(),
            &self.detail,
            provider,
            endpoint,
            auto_retry,
            upstream_model,
        );
        // Honor the original retry decision independently of health.
        if crate::routing::health::local(&self.failure_reason) {
            policy.request_scoped = true;
        }
        policy
    }
}

pub(crate) async fn send_attempt(
    state: &AppState,
    provider: &Provider,
    prepared: PreparedAttempt,
    incoming_headers: &HeaderMap,
    endpoint: &str,
) -> Result<AttemptSuccess, AttemptFailure> {
    let ready =
        prepare_upstream_attempt(state, provider, prepared, incoming_headers, endpoint, None)
            .await?;
    dispatch_upstream_attempt(state, provider, ready, endpoint, None, false).await
}

struct ReadyUpstreamAttempt {
    reasoning_updates: Option<KeepaliveUpdates>,
    gaps: crate::observability::stream_gaps::StreamGaps,
    attempt: PreparedAttempt,
    wire_body: Option<Bytes>,
    client: reqwest::Client,
    request: reqwest::Request,
    timeouts: crate::routing::timeouts::Timeouts,
    responses_policy: crate::routing::attempt_policy::ResponseStreamPolicy,
    responses_retry_recorded: Option<Arc<tokio::sync::Notify>>,
}

#[derive(Clone)]
struct CompletedResponsesJson;

async fn prepare_upstream_attempt(
    state: &AppState,
    provider: &Provider,
    mut prepared: PreparedAttempt,
    incoming_headers: &HeaderMap,
    endpoint: &str,
    keepalive_updates: Option<&KeepaliveUpdates>,
) -> Result<ReadyUpstreamAttempt, AttemptFailure> {
    let interactions = crate::protocols::interactions::is_route(endpoint);
    if !reqwest::Url::parse(&prepared.url).is_ok_and(|url| matches!(url.scheme(), "http" | "https"))
    {
        return Err(AttemptFailure {
            failure_reason: "upstream_url_invalid".into(),
            status: StatusCode::BAD_GATEWAY,
            detail: "Invalid upstream URL".into(),
            upstream_url: prepared.url,
            response: None,
            refusal: None,
        });
    }
    let snapshot = state
        .runtime
        .snapshot()
        .await
        .ok_or_else(|| AttemptFailure {
            failure_reason: "configuration_unavailable".into(),
            status: StatusCode::SERVICE_UNAVAILABLE,
            detail: "Runtime configuration is not ready".into(),
            upstream_url: prepared.url.clone(),
            response: None,
            refusal: None,
        })?;
    let role = crate::routing::access::extract_api_key(incoming_headers)
        .and_then(|key| snapshot.api_keys.get(&key))
        .map(|key| key.role.as_ref())
        .unwrap_or_default();
    let facts = crate::routing::context::RequestFacts {
        service_tier: None,
        requested_service_tier: None,
        model: prepared.request_model.clone(),
        endpoint: endpoint.into(),
        body_bytes: 0,
        request_type: prepared.request_type,
        tool_use: false,
        audio: false,
        reasoning_effort: None,
        stream: prepared.downstream_stream,
        media: Default::default(),
    };
    let policy_stream = if prepared.upstream_stream
        && !prepared.downstream_stream
        && crate::providers::stream_mode::responses_wire(&provider.engine, &prepared.url)
    {
        false
    } else {
        prepared.upstream_stream
    };
    let policy = crate::routing::attempt_policy::ResolvedAttemptPolicy::resolve(
        &snapshot,
        provider,
        &facts,
        &prepared.original_model,
        role,
        prepared.method.as_str(),
        policy_stream,
    );
    let timeouts = policy.timeouts;
    if let Some(updates) = keepalive_updates {
        updates.send_modify(|state| state.interval = policy.keepalive_interval);
    }
    let proxy = policy.proxy.as_deref();
    let http1_only = policy.http1_only;
    let connect_timeout = positive_duration(timeouts.connect);
    let client = if interactions {
        state
            .interactions_client(proxy, http1_only, connect_timeout)
            .await
    } else {
        state
            .upstream_client(proxy, http1_only, connect_timeout)
            .await
    }
    .map_err(|error| AttemptFailure {
        failure_reason: "upstream_client_prepare_failed".into(),
        status: StatusCode::BAD_GATEWAY,
        detail: error,
        upstream_url: prepared.url.clone(),
        response: None,
        refusal: None,
    })?;
    // The resolved policy is also returned by the control-plane preview. Never
    // infer a second, hidden total timeout from model_timeout or the endpoint.
    let request_timeout = positive_duration(timeouts.total);
    if matches!(
        provider.engine.to_ascii_lowercase().as_str(),
        "vertex" | "vertex-gemini" | "vertex-claude"
    ) && provider.client_email.is_some()
        && provider.private_key.is_some()
    {
        let token = vertex_access_token(&state.backend_client, provider)
            .await
            .map_err(|error| AttemptFailure {
                failure_reason: "vertex_oauth_resolution_failed".into(),
                status: StatusCode::BAD_GATEWAY,
                detail: error,
                upstream_url: prepared.url.clone(),
                response: None,
                refusal: None,
            })?;
        prepared.headers.insert(
            "authorization",
            HeaderValue::from_str(&format!("Bearer {token}")).map_err(|_| AttemptFailure {
                failure_reason: "vertex_oauth_resolution_failed".into(),
                status: StatusCode::BAD_GATEWAY,
                detail: "Vertex OAuth token is not a valid header value".into(),
                upstream_url: prepared.url.clone(),
                response: None,
                refusal: None,
            })?,
        );
    }
    let mut request = client
        .request(prepared.method.clone(), &prepared.url)
        .headers(prepared.headers.clone());
    if let Some(timeout) = request_timeout {
        request = request.timeout(timeout);
    }
    let mut wire_body = None;
    request = match std::mem::replace(&mut prepared.body, AttemptBody::Empty) {
        // With this reqwest version a streaming body is not replayable even
        // by transport-level retries (e.g. HTTP/2 REFUSED_STREAM).
        AttemptBody::Json(body) if interactions => {
            let length = body.len();
            request
                .header("content-length", length)
                .body(reqwest::Body::wrap_stream(futures_util::stream::once(
                    async move { Ok::<_, std::io::Error>(Bytes::from(body)) },
                )))
        }
        AttemptBody::Json(body) => {
            let body = Bytes::from(body);
            if endpoint == "/v1/responses" {
                wire_body = Some(body.clone());
            }
            request.body(body)
        }
        AttemptBody::Replay(storage, observation) => {
            let body = storage
                .into_body(&observation)
                .await
                .map_err(|error| AttemptFailure {
                    failure_reason: "request_body_replay_failed".into(),
                    status: error.status,
                    detail: error.message,
                    upstream_url: prepared.url.clone(),
                    response: None,
                    refusal: None,
                })?;
            request.body(reqwest::Body::wrap_stream(body.into_data_stream()))
        }
        AttemptBody::MultipartRewrite {
            storage,
            observation,
            source_content_type,
            boundary,
            model,
        } => request.body(
            multipart_rewrite_body(storage, observation, &source_content_type, boundary, model)
                .await
                .map_err(|detail| AttemptFailure {
                    failure_reason: "multipart_rewrite_failed".into(),
                    status: StatusCode::BAD_REQUEST,
                    detail,
                    upstream_url: prepared.url.clone(),
                    response: None,
                    refusal: None,
                })?,
        ),
        AttemptBody::DashscopeTranscription {
            storage,
            observation,
            source_content_type,
            model,
            provider_key,
        } => {
            let (headers, body) = prepare_dashscope_transcription(
                &client,
                prepared.headers.clone(),
                storage,
                observation,
                &source_content_type,
                &model,
                &provider_key,
            )
            .await
            .map_err(|detail| AttemptFailure {
                failure_reason: "dashscope_transcription_prepare_failed".into(),
                status: StatusCode::BAD_GATEWAY,
                detail,
                upstream_url: prepared.url.clone(),
                response: None,
                refusal: None,
            })?;
            let mut request = client
                .request(prepared.method.clone(), &prepared.url)
                .headers(headers);
            if let Some(timeout) = request_timeout {
                request = request.timeout(timeout);
            }
            request.body(body)
        }
        AttemptBody::Empty => request,
    };
    let request = request.build().map_err(|error| AttemptFailure {
        failure_reason: "request_build_failed".into(),
        status: StatusCode::BAD_GATEWAY,
        detail: upstream_error::transport_reason(&error).into(),
        upstream_url: prepared.url.clone(),
        response: None,
        refusal: None,
    })?;
    let gaps = crate::observability::stream_gaps::StreamGaps::default();
    gaps.configure(prepared.passive);
    Ok(ReadyUpstreamAttempt {
        reasoning_updates: keepalive_updates
            .filter(|_| endpoint == "/v1/chat/completions" && prepared.downstream_stream)
            .cloned(),
        gaps,
        attempt: prepared,
        wire_body,
        client,
        request,
        timeouts,
        responses_policy: policy.responses,
        responses_retry_recorded: None,
    })
}

async fn dispatch_upstream_attempt(
    state: &AppState,
    provider: &Provider,
    ready: ReadyUpstreamAttempt,
    endpoint: &str,
    hedge_trigger: Option<&HedgeTrigger<usize>>,
    require_access_programs: bool,
) -> Result<AttemptSuccess, AttemptFailure> {
    let ReadyUpstreamAttempt {
        reasoning_updates,
        gaps,
        attempt: prepared,
        client,
        request,
        timeouts,
        responses_policy,
        responses_retry_recorded,
        ..
    } = ready;
    let required_tool = prepared.required_chat_tool.as_ref();
    let native_interactions = matches!(
        prepared.downstream_protocol,
        DownstreamProtocol::InteractionsNative(_)
    );
    let compat = match prepared.downstream_protocol {
        DownstreamProtocol::InteractionsCompat(options) => Some(options),
        _ => None,
    };
    let translated_interactions = compat.is_some();
    let compaction = prepared.request_type == Some("compaction");
    let billing_secret =
        crate::observability::billing::request_key(&prepared.headers, &prepared.url);
    if let Some(rate) = &prepared.provider_rate {
        rate.commit();
    }
    if let Some(dispatch) = &prepared.dispatch {
        dispatch.billing.target(&prepared.url, &billing_secret);
        dispatch.record(&state.channel_metrics);
    }
    let send_started = Instant::now();
    let started = tokio::time::Instant::from_std(send_started);
    let mut response = await_with_hedge(
        client.execute(request),
        hedge_deadline(started, timeouts.first_byte),
        earliest_timeout(&[timeouts.write, timeouts.pool, timeouts.total])
            .map(|timeout| started + timeout),
        hedge_trigger,
    )
    .await
    .map_err(|_| AttemptFailure {
        failure_reason: "transport_error".into(),
        status: StatusCode::GATEWAY_TIMEOUT,
        detail: "Upstream response headers timed out".into(),
        upstream_url: prepared.url.clone(),
        response: None,
        refusal: None,
    })?
    .output
    .map_err(|error| AttemptFailure {
        failure_reason: "transport_error".into(),
        status: StatusCode::BAD_GATEWAY,
        detail: upstream_error::transport_reason(&error).into(),
        upstream_url: prepared.url.clone(),
        response: None,
        refusal: None,
    })?;
    if let Some(dispatch) = &prepared.dispatch {
        dispatch.billing.headers(
            response.headers(),
            response.status().as_u16(),
            &billing_secret,
        );
    }
    let status = response.status();
    if status.is_success() && prepared.upstream_stream && prepared.downstream_stream {
        response.extensions_mut().insert(gaps);
    }
    let attribution_headers = response.headers().clone();
    if !status.is_success() {
        let headers = response.headers().clone();
        let body = read_limited_upstream_body_with_idle(
            response,
            UPSTREAM_ERROR_MAX_BYTES,
            positive_duration(timeouts.idle),
        )
        .await
        .unwrap_or_else(|error| Bytes::from(format!("read upstream error response: {error}")));
        if let Some(dispatch) = &prepared.dispatch {
            dispatch.billing.error_body(status.as_u16(), &body);
        }
        let detail = String::from_utf8_lossy(&body).into_owned();
        state
            .runtime
            .observe_credential(&billing_secret, endpoint, status.as_u16(), &detail);
        if prepared.require_grounding
            && crate::protocols::gemini::grounding::rejected(status.as_u16(), &detail)
        {
            return Err(AttemptFailure {
                failure_reason: format!(
                    "{}_{}",
                    crate::protocols::gemini::grounding::UNSUPPORTED,
                    status.as_u16(),
                ),
                status: StatusCode::BAD_GATEWAY,
                detail: "Upstream does not support Google Search grounding".into(),
                upstream_url: prepared.url,
                response: None,
                refusal: None,
            });
        }
        if compaction
            && crate::protocols::responses::compaction::unsupported(status.as_u16(), &detail)
        {
            return Err(AttemptFailure {
                failure_reason: "compaction_unsupported".into(),
                status: StatusCode::BAD_GATEWAY,
                detail: "compaction_unsupported: upstream does not support this request".into(),
                upstream_url: prepared.url,
                response: None,
                refusal: None,
            });
        }
        let output = upstream_failure_response(status, &headers);
        return Err(AttemptFailure {
            failure_reason: format!("upstream_http_{}", status.as_u16()),
            status,
            detail: truncate_detail(&detail),
            upstream_url: prepared.url,
            response: Some(output),
            refusal: None,
        });
    }
    if compaction {
        // The generic compatibility path has no resumable streaming coordinator.
        // Collect only the authoritative object under the existing response cap;
        // expose a single validated response, never an invalid attempt's state.
        let (payload, collected_outcome) = if prepared.prompt_compaction {
            let (payload, outcome) = collect_prompt_compaction(
                response,
                &prepared,
                provider,
                endpoint,
                started,
                timeouts.idle,
                remaining_timeout(timeouts.total, send_started.elapsed()),
            )
            .await
            .map_err(|detail| AttemptFailure {
                failure_reason: compaction::failure_reason(detail).into(),
                status: StatusCode::BAD_GATEWAY,
                detail: detail.into(),
                upstream_url: prepared.url.clone(),
                response: None,
                refusal: None,
            })?;
            (payload, Some(outcome))
        } else if prepared.upstream_stream {
            let done = crate::protocols::responses::collect::collect(
                response,
                started,
                positive_duration(timeouts.idle),
                false,
                true,
                false,
            )
            .await
            .map_err(|failure| AttemptFailure {
                failure_reason: crate::protocols::responses::compaction::failure_reason(
                    &failure.detail,
                )
                .into(),
                status: StatusCode::BAD_GATEWAY,
                detail: failure.detail,
                upstream_url: prepared.url.clone(),
                response: None,
                refusal: None,
            })?;
            (done.payload, Some(done.outcome))
        } else {
            let bytes = read_limited_upstream_body_with_idle(
                response,
                upstream_response_max_bytes(),
                positive_duration(timeouts.idle),
            )
            .await
            .map_err(|_| AttemptFailure {
                failure_reason: "compaction_stream_failed".into(),
                status: StatusCode::BAD_GATEWAY,
                detail: "compaction_stream_failed: failed reading response".into(),
                upstream_url: prepared.url.clone(),
                response: None,
                refusal: None,
            })?;
            let payload: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
            crate::protocols::responses::compaction::validate_response(
                &payload,
                endpoint.trim_end_matches('/').ends_with("/compact"),
            )
            .map_err(|detail| AttemptFailure {
                failure_reason: crate::protocols::responses::compaction::failure_reason(&detail)
                    .into(),
                status: StatusCode::BAD_GATEWAY,
                detail,
                upstream_url: prepared.url.clone(),
                response: None,
                refusal: None,
            })?;
            (payload, None)
        };
        let fact_usage = crate::observability::usage::FactUsage::from_usage(payload.get("usage"));
        let usage = usage(&payload);
        let mut output = if prepared.downstream_stream {
            crate::protocols::responses::compaction::replay(payload)
        } else {
            json_response(status, payload)
        };
        if prepared.downstream_stream {
            output
                .extensions_mut()
                .insert(crate::observability::outcome::CompletionReceipt::completed());
        }
        copy_oaix_headers(&attribution_headers, output.headers_mut());
        output
            .headers_mut()
            .insert("x-uni-api-runtime", HeaderValue::from_static("rust"));
        return Ok(AttemptSuccess {
            cache_completed: false,
            response: output,
            status,
            usage,
            fact_usage,
            collected_outcome,
            stream_outcome: None,
            upstream_url: prepared.url,
        });
    }
    if native_interactions && prepared.upstream_stream {
        if !response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| {
                v.split(';')
                    .next()
                    .is_some_and(|v| v.trim().eq_ignore_ascii_case("text/event-stream"))
            })
        {
            return Err(AttemptFailure {
                failure_reason: "protocol_error".into(),
                status: StatusCode::BAD_GATEWAY,
                detail: "Interactions upstream did not return an event stream".into(),
                upstream_url: prepared.url,
                response: None,
                refusal: None,
            });
        }
        let mut translation = crate::protocols::interactions::observe_stream(
            response,
            send_started,
            positive_duration(timeouts.idle),
        );
        translation
            .response
            .headers_mut()
            .insert("x-uni-api-runtime", HeaderValue::from_static("rust"));
        return Ok(AttemptSuccess {
            cache_completed: false,
            response: translation.response,
            status,
            usage: (0, 0, 0),
            fact_usage: Default::default(),
            collected_outcome: None,
            stream_outcome: Some(translation.outcome),
            upstream_url: prepared.url,
        });
    }
    let collect_responses = !translated_interactions
        && (endpoint == "/v1/responses" || prepared.adapter == ResponseAdapter::ResponsesToChat)
        && prepared.upstream_stream
        && !prepared.downstream_stream
        && crate::providers::stream_mode::responses_wire(&provider.engine, &prepared.url);
    let mut response = Some(response);
    let mut collected_outcome = None;
    let collected = if collect_responses {
        let done = crate::protocols::responses::collect::collect(
            response.take().unwrap(),
            started,
            positive_duration(timeouts.idle),
            false,
            false,
            require_access_programs,
        )
        .await
        .map_err(|failure| AttemptFailure {
            failure_reason: if failure.outcome["failure_reason"]
                == crate::protocols::responses::processor::EMPTY_ACCESS_PROGRAMS
            {
                crate::protocols::responses::processor::EMPTY_ACCESS_PROGRAMS
            } else if failure.outcome["failure_reason"]
                == crate::routing::health::LOCAL_COLLECT_LIMIT
            {
                if failure.outcome["retry_allowed"] == false {
                    "local_collection_after_output"
                } else {
                    crate::routing::health::LOCAL_COLLECT_LIMIT
                }
            } else if failure.outcome["retry_allowed"] == false {
                let reason = crate::routing::health::semantic_reason(
                    &failure.outcome["payload"],
                    failure.status,
                    &failure.detail,
                    "",
                );
                if crate::routing::health::semantic_fault(reason)
                    == Some(crate::routing::health::Fault::Request)
                {
                    "local_collection_after_output"
                } else {
                    "stream_collection_after_output"
                }
            } else if crate::routing::unknown_400::upstream_outcome(&failure.outcome) {
                "upstream_400_sse"
            } else {
                crate::routing::health::semantic_reason(
                    &failure.outcome["payload"],
                    failure.status,
                    &failure.detail,
                    "protocol_error",
                )
            }
            .into(),
            status: StatusCode::from_u16(failure.status).unwrap_or(StatusCode::BAD_GATEWAY),
            detail: failure.detail,
            upstream_url: prepared.url.clone(),
            response: None,
            refusal: None,
        })?;
        collected_outcome = Some(done.outcome);
        let mut payload = done.payload;
        if endpoint == "/v1/responses" && provider.engine.eq_ignore_ascii_case("codex") {
            crate::protocols::responses::priming::normalize_json(&mut payload);
        }
        Some(payload)
    } else {
        None
    };
    if endpoint == "/v1/responses"
        && prepared.adapter == ResponseAdapter::Passthrough
        && prepared.downstream_protocol == DownstreamProtocol::Native
        && prepared.upstream_stream
        && !collect_responses
    {
        let mut translation = crate::protocols::responses::passthrough::prepare(
            response.take().unwrap(),
            started,
            positive_duration(timeouts.first_byte).map(|duration| started + duration),
            positive_duration(timeouts.idle),
            responses_policy.clone(),
            crate::protocols::responses::passthrough::RelayOptions {
                prefix: state.responses.prefix(
                    &provider.name,
                    &prepared.original_model,
                    &responses_policy.commit_policy,
                ),
                require_access_programs,
                codex: provider.engine.eq_ignore_ascii_case("codex"),
                retry_recorded: responses_retry_recorded,
            },
        )
        .await
        .map_err(|failure| AttemptFailure {
            failure_reason: precommit_reason(failure.failure_reason),
            status: StatusCode::from_u16(failure.status_code).unwrap_or(StatusCode::BAD_GATEWAY),
            detail: failure.detail,
            upstream_url: prepared.url.clone(),
            response: None,
            refusal: None,
        })?;
        translation
            .response
            .headers_mut()
            .insert("x-uni-api-runtime", HeaderValue::from_static("rust"));
        return Ok(AttemptSuccess {
            cache_completed: false,
            response: translation.response,
            status,
            usage: (0, 0, 0),
            fact_usage: Default::default(),
            collected_outcome: None,
            stream_outcome: Some(translation.outcome),
            upstream_url: prepared.url,
        });
    }
    if prepared.adapter == ResponseAdapter::Passthrough
        && prepared.downstream_protocol == DownstreamProtocol::Native
        && prepared.upstream_stream
        && !collect_responses
    {
        if response
            .as_ref()
            .unwrap()
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.contains("text/event-stream"))
        {
            let guarded_chat = endpoint == "/v1/chat/completions";
            let guarded_messages = endpoint == "/v1/messages";
            // Guarded stream routing is finalized after pre-commit inspection, not HTTP headers.
            if !guarded_chat && !guarded_messages {
                state
                    .runtime
                    .reset_route_failure(provider, &prepared.original_model)
                    .await;
            }
            let mut translation = crate::observability::passthrough::observe(
                response.take().unwrap(),
                send_started,
                guarded_chat,
                positive_duration(timeouts.idle),
            );
            if guarded_chat {
                translation = crate::protocols::chat::stream::preflight(
                    translation,
                    positive_duration(timeouts.first_byte)
                        .map(|duration| tokio::time::Instant::from_std(send_started + duration)),
                    required_tool,
                    prepared.reject_undeclared_gemini_web_search,
                    reasoning_updates.as_ref(),
                )
                .await
                .map_err(|failure| AttemptFailure {
                    failure_reason: precommit_reason(failure.failure_reason),
                    status: StatusCode::from_u16(failure.status_code)
                        .unwrap_or(StatusCode::BAD_GATEWAY),
                    detail: failure.detail,
                    upstream_url: prepared.url.clone(),
                    response: None,
                    refusal: None,
                })?;
            } else if guarded_messages {
                match crate::protocols::messages::preflight(
                    translation,
                    positive_duration(timeouts.first_byte)
                        .map(|duration| tokio::time::Instant::from_std(send_started + duration)),
                )
                .await
                .map_err(|failure| AttemptFailure {
                    failure_reason: precommit_reason(failure.failure_reason),
                    status: StatusCode::from_u16(failure.status_code)
                        .unwrap_or(StatusCode::BAD_GATEWAY),
                    detail: failure.detail,
                    upstream_url: prepared.url.clone(),
                    response: None,
                    refusal: None,
                })? {
                    crate::protocols::messages::PreflightOutcome::Commit(committed) => {
                        state
                            .runtime
                            .reset_route_failure(provider, &prepared.original_model)
                            .await;
                        translation = committed;
                    }
                    crate::protocols::messages::PreflightOutcome::Refusal(captured) => {
                        if let Some(dispatch) = &prepared.dispatch {
                            dispatch
                                .billing
                                .refusal(captured.stop_details.as_ref(), &captured.fact_usage);
                        }
                        return Err(AttemptFailure {
                            failure_reason: crate::protocols::messages::MODEL_REFUSAL.into(),
                            status: StatusCode::OK,
                            detail: "Upstream model returned stop_reason=refusal before output"
                                .into(),
                            upstream_url: prepared.url.clone(),
                            response: None,
                            refusal: Some(captured),
                        });
                    }
                }
            }
            translation
                .response
                .headers_mut()
                .insert("x-uni-api-runtime", HeaderValue::from_static("rust"));
            return Ok(AttemptSuccess {
                cache_completed: false,
                response: translation.response,
                status,
                usage: (0, 0, 0),
                fact_usage: Default::default(),
                collected_outcome: None,
                stream_outcome: Some(translation.outcome),
                upstream_url: prepared.url,
            });
        }
        if required_tool.is_none() {
            let headers = filtered_response_headers(response.as_ref().unwrap().headers());
            let mut output = Response::new(Body::from_stream(upstream_chunks(
                response.take().unwrap(),
                positive_duration(timeouts.idle),
            )));
            *output.status_mut() = status;
            *output.headers_mut() = headers;
            output
                .headers_mut()
                .insert("x-uni-api-runtime", HeaderValue::from_static("rust"));
            return Ok(AttemptSuccess {
                cache_completed: false,
                response: output,
                status,
                usage: (0, 0, 0),
                fact_usage: Default::default(),
                collected_outcome: None,
                stream_outcome: None,
                upstream_url: prepared.url,
            });
        }
    }
    let interaction_stream = translated_interactions
        && response
            .as_ref()
            .and_then(|r| r.headers().get(CONTENT_TYPE))
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.to_ascii_lowercase().contains("text/event-stream"));
    let interaction_json = translated_interactions
        && response
            .as_ref()
            .and_then(|r| r.headers().get(CONTENT_TYPE))
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.to_ascii_lowercase().contains("application/json"));
    if (prepared.upstream_stream
        && !interaction_json
        && !(required_tool.is_some() && prepared.adapter == ResponseAdapter::Passthrough)
        || interaction_stream)
        && !collect_responses
    {
        let protocol = stream_protocol(prepared.adapter, provider).expect("streaming adapter");
        let output_protocol = match prepared.downstream_protocol {
            DownstreamProtocol::ResponsesCompat => StreamOutputProtocol::Responses,
            DownstreamProtocol::Gemini => StreamOutputProtocol::Gemini,
            DownstreamProtocol::Native => StreamOutputProtocol::Chat,
            DownstreamProtocol::InteractionsCompat(options) => StreamOutputProtocol::Interactions {
                summaries: options.summaries,
            },
            DownstreamProtocol::InteractionsNative(_) => {
                unreachable!("handled native Interactions")
            }
        };
        let mut translation =
            if prepared.adapter == ResponseAdapter::ResponsesToChat && !translated_interactions {
                provider_stream::translate_responses_to_chat(
                    state.responses.prefix(
                        &provider.name,
                        &prepared.original_model,
                        "responses-to-chat",
                    ),
                    response.take().unwrap(),
                    started,
                    output_protocol,
                    prepared.request_model.clone(),
                    prepared.chat_stream_include_usage,
                    remaining_timeout(timeouts.first_byte, send_started.elapsed()),
                    timeouts.idle,
                    remaining_timeout(timeouts.total, send_started.elapsed()),
                    false,
                    reasoning_updates.as_ref(),
                )
                .await
                .map_err(|failure| AttemptFailure {
                    failure_reason: precommit_reason(failure.failure_reason),
                    status: StatusCode::from_u16(failure.status_code)
                        .unwrap_or(StatusCode::BAD_GATEWAY),
                    detail: failure.detail,
                    upstream_url: prepared.url.clone(),
                    response: None,
                    refusal: None,
                })?
            } else {
                provider_stream::translate(
                    response.take().unwrap(),
                    started,
                    protocol,
                    output_protocol,
                    prepared.request_model.clone(),
                    prepared.chat_stream_include_usage,
                    timeouts.idle,
                    remaining_timeout(timeouts.total, send_started.elapsed()),
                )
            };
        if endpoint == "/v1/responses"
            && prepared.downstream_protocol == DownstreamProtocol::ResponsesCompat
        {
            translation = crate::protocols::responses::passthrough::preflight_translation(
                translation,
                started,
                positive_duration(timeouts.first_byte).map(|duration| started + duration),
                responses_policy.clone(),
                state
                    .responses
                    .prefix(&provider.name, &prepared.original_model, "translation"),
            )
            .await
            .map_err(|failure| AttemptFailure {
                failure_reason: precommit_reason(failure.failure_reason),
                status: StatusCode::from_u16(failure.status_code)
                    .unwrap_or(StatusCode::BAD_GATEWAY),
                detail: failure.detail,
                upstream_url: prepared.url.clone(),
                response: None,
                refusal: None,
            })?;
        }
        if required_tool.is_some()
            || ((endpoint == "/v1/chat/completions"
                || prepared.downstream_protocol == DownstreamProtocol::Gemini)
                && prepared.adapter != ResponseAdapter::ResponsesToChat)
        {
            translation = crate::protocols::chat::stream::preflight(
                translation,
                positive_duration(timeouts.first_byte)
                    .map(|duration| tokio::time::Instant::from_std(send_started + duration)),
                required_tool,
                prepared.reject_undeclared_gemini_web_search,
                reasoning_updates.as_ref(),
            )
            .await
            .map_err(|failure| AttemptFailure {
                failure_reason: precommit_reason(failure.failure_reason),
                status: StatusCode::from_u16(failure.status_code)
                    .unwrap_or(StatusCode::BAD_GATEWAY),
                detail: failure.detail,
                upstream_url: prepared.url.clone(),
                response: None,
                refusal: None,
            })?;
        }
        if translated_interactions && !prepared.downstream_stream {
            let failure = |status: u16, detail: String, reason: &str| AttemptFailure {
                failure_reason: reason.into(),
                status: StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY),
                detail,
                upstream_url: prepared.url.clone(),
                response: None,
                refusal: None,
            };
            let result = crate::protocols::interactions::collect_translated(
                translation.response.into_body(),
                upstream_response_max_bytes(),
            )
            .await
            .map_err(|detail| failure(502, detail.into(), "protocol_error"))?;
            let outcome = translation.outcome.await.map_err(|_| {
                failure(
                    502,
                    "Translated Interactions stream ended without an outcome".into(),
                    "protocol_error",
                )
            })?;
            let result = result
                .filter(|_| outcome.status_code == 200)
                .ok_or_else(|| {
                    failure(
                        if outcome.status_code >= 400 {
                            outcome.status_code
                        } else {
                            502
                        },
                        if outcome.detail.is_empty() {
                            "Upstream did not complete the Interactions stream".into()
                        } else {
                            outcome.detail.clone()
                        },
                        outcome.failure_reason.unwrap_or("protocol_error"),
                    )
                })?;
            let mut output = json_response(StatusCode::OK, result);
            copy_oaix_headers(&attribution_headers, output.headers_mut());
            output
                .headers_mut()
                .insert("x-uni-api-runtime", HeaderValue::from_static("rust"));
            return Ok(AttemptSuccess {
                cache_completed: false,
                response: output,
                status,
                usage: outcome.usage,
                fact_usage: outcome.fact_usage,
                collected_outcome: Some(json!({
                    "kind": outcome.terminal_kind,
                    "first_output_ms": outcome.first_output_ms,
                    "response_created_ms": outcome.response_created_ms,
                    "first_text_ms": outcome.first_text_ms
                })),
                stream_outcome: None,
                upstream_url: prepared.url,
            });
        }
        copy_oaix_headers(&attribution_headers, translation.response.headers_mut());
        translation
            .response
            .headers_mut()
            .insert("x-uni-api-runtime", HeaderValue::from_static("rust"));
        return Ok(AttemptSuccess {
            cache_completed: false,
            response: translation.response,
            status,
            usage: (0, 0, 0),
            fact_usage: Default::default(),
            collected_outcome: None,
            stream_outcome: Some(translation.outcome),
            upstream_url: prepared.url,
        });
    }
    if prepared.adapter == ResponseAdapter::Passthrough
        && (prepared.downstream_protocol == DownstreamProtocol::Native || native_interactions)
        && !collect_responses
    {
        let headers = filtered_response_headers(response.as_ref().unwrap().headers());
        let body = read_limited_upstream_body_with_idle(
            response.take().unwrap(),
            upstream_response_max_bytes(),
            positive_duration(timeouts.idle),
        )
        .await
        .map_err(|error| AttemptFailure {
            failure_reason: if error.kind() == std::io::ErrorKind::FileTooLarge {
                crate::routing::health::LOCAL_BODY_LIMIT
            } else {
                "other"
            }
            .into(),
            status: StatusCode::BAD_GATEWAY,
            detail: format!("Read upstream response failed: {error}"),
            upstream_url: prepared.url.clone(),
            response: None,
            refusal: None,
        })?;
        let mut parsed = serde_json::from_slice::<Value>(&body).ok();
        let body = if endpoint == "/v1/responses"
            && provider.engine.eq_ignore_ascii_case("codex")
            && parsed
                .as_mut()
                .is_some_and(crate::protocols::responses::priming::normalize_json)
        {
            Bytes::from(parsed.as_ref().unwrap().to_string())
        } else {
            body
        };
        if let Some(required) = required_tool {
            if let Some(error) = parsed
                .as_ref()
                .filter(|value| upstream_error::is_error(value))
            {
                return Err(AttemptFailure {
                    failure_reason: "protocol_error".into(),
                    status: upstream_error::semantic_status(error),
                    detail: truncate_detail(&error.to_string()),
                    upstream_url: prepared.url,
                    response: None,
                    refusal: None,
                });
            }
            if !parsed
                .as_ref()
                .is_some_and(|value| required.response_satisfies(value))
            {
                return Err(AttemptFailure::missing_required_tool(prepared.url));
            }
        }
        let body = parsed
            .as_ref()
            .filter(|value| upstream_error::is_error(value))
            .map_or(body, |value| {
                Bytes::from(upstream_error::safe_json(value).to_string())
            });
        let cache_completed = status.is_success()
            && endpoint == "/v1/messages"
            && parsed.as_ref().is_some_and(|p| {
                p.get("error").is_none()
                    && p["type"] == "message"
                    && p["stop_reason"].as_str().is_some_and(|r| {
                        [
                            "end_turn",
                            "max_tokens",
                            "stop_sequence",
                            "tool_use",
                            "pause_turn",
                            "refusal",
                        ]
                        .contains(&r)
                    })
            });
        let (usage, fact_usage, collected_outcome) = if native_interactions {
            let Some(value) = parsed.as_ref().filter(|value| value.is_object()) else {
                return Err(AttemptFailure {
                    failure_reason: "protocol_error".into(),
                    status: StatusCode::BAD_GATEWAY,
                    detail: "Interactions upstream did not return a JSON object".into(),
                    upstream_url: prepared.url,
                    response: None,
                    refusal: None,
                });
            };
            let usage = crate::protocols::interactions::Usage::read(value.get("usage"));
            let kind =
                crate::protocols::interactions::status_kind(value["status"].as_str().unwrap_or(""));
            (usage.counters(), usage.fact, Some(json!({"kind": kind})))
        } else {
            let facts = crate::observability::usage::FactUsage::from_usage(
                parsed.as_ref().and_then(|v| v.get("usage")),
            );
            (parsed.as_ref().map(usage).unwrap_or((0, 0, 0)), facts, None)
        };
        let completed_responses_json = endpoint == "/v1/responses"
            && parsed
                .as_ref()
                .is_some_and(|p| p["status"] == "completed" && !upstream_error::is_error(p));
        let mut output = if required_tool.is_some() && prepared.downstream_stream {
            let mut stream = synthetic_chat_stream(parsed.expect("validated Chat response"));
            let content_type = stream.headers().get(CONTENT_TYPE).cloned();
            *stream.headers_mut() = headers;
            if let Some(value) = content_type {
                stream.headers_mut().insert(CONTENT_TYPE, value);
            }
            stream
        } else {
            let mut response = Response::new(Body::from(body));
            *response.headers_mut() = headers;
            response
        };
        *output.status_mut() = status;
        if completed_responses_json {
            output.extensions_mut().insert(CompletedResponsesJson);
        }
        output
            .headers_mut()
            .insert("x-uni-api-runtime", HeaderValue::from_static("rust"));
        return Ok(AttemptSuccess {
            cache_completed,
            response: output,
            status,
            usage,
            fact_usage,
            collected_outcome,
            stream_outcome: None,
            upstream_url: prepared.url,
        });
    }
    let mut upstream = if let Some(payload) = collected {
        payload
    } else if prepared.adapter == ResponseAdapter::Search {
        let bytes = read_limited_upstream_body_with_idle(
            response.take().unwrap(),
            upstream_response_max_bytes(),
            positive_duration(timeouts.idle),
        )
        .await
        .map_err(|error| AttemptFailure {
            failure_reason: if error.kind() == std::io::ErrorKind::FileTooLarge {
                crate::routing::health::LOCAL_BODY_LIMIT
            } else {
                "other"
            }
            .into(),
            status: StatusCode::BAD_GATEWAY,
            detail: format!("Read upstream response failed: {error}"),
            upstream_url: prepared.url.clone(),
            response: None,
            refusal: None,
        })?;
        serde_json::from_slice::<Value>(&bytes)
            .unwrap_or_else(|_| json!({"text":String::from_utf8_lossy(&bytes)}))
    } else {
        let bytes = read_limited_upstream_body_with_idle(
            response.take().unwrap(),
            upstream_response_max_bytes(),
            positive_duration(timeouts.idle),
        )
        .await
        .map_err(|error| AttemptFailure {
            failure_reason: if error.kind() == std::io::ErrorKind::FileTooLarge {
                crate::routing::health::LOCAL_BODY_LIMIT
            } else {
                "other"
            }
            .into(),
            status: StatusCode::BAD_GATEWAY,
            detail: format!("Read upstream response failed: {error}"),
            upstream_url: prepared.url.clone(),
            response: None,
            refusal: None,
        })?;
        serde_json::from_slice::<Value>(&bytes).map_err(|error| AttemptFailure {
            failure_reason: "protocol_error".into(),
            status: StatusCode::BAD_GATEWAY,
            detail: format!("Decode upstream response failed: {error}"),
            upstream_url: prepared.url.clone(),
            response: None,
            refusal: None,
        })?
    };
    if upstream_error::is_error(&upstream) {
        return Err(AttemptFailure {
            failure_reason: "protocol_error".into(),
            status: upstream_error::semantic_status(&upstream),
            detail: truncate_detail(&upstream.to_string()),
            upstream_url: prepared.url,
            response: None,
            refusal: None,
        });
    }
    if prepared.require_grounding && !crate::protocols::gemini::grounding::has_result(&upstream) {
        return Err(AttemptFailure {
            failure_reason: crate::protocols::gemini::grounding::MISSING.into(),
            status: StatusCode::BAD_GATEWAY,
            detail: "Upstream did not return a search summary with grounding sources".into(),
            upstream_url: prepared.url,
            response: None,
            refusal: None,
        });
    }
    if prepared.adapter == ResponseAdapter::ResponsesToChat {
        crate::protocols::responses::usage::normalize_payload(&mut upstream);
    }
    let wire_usage = upstream
        .get("usage")
        .or_else(|| upstream.get("usageMetadata"));
    let translated_usage = translated_interactions
        .then(|| crate::protocols::interactions::from_wire_usage(wire_usage));
    let invalid_interactions = |detail: &str| AttemptFailure {
        failure_reason: "protocol_error".into(),
        status: StatusCode::BAD_GATEWAY,
        detail: detail.into(),
        upstream_url: prepared.url.clone(),
        response: None,
        refusal: None,
    };
    let mut translated_reason = None;
    let summaries: Vec<String> = if compat.is_some_and(|options| options.summaries) {
        match prepared.adapter {
            ResponseAdapter::ResponsesToChat => {
                crate::protocols::interactions::responses_summaries(&upstream)
                    .map(str::to_owned)
                    .collect()
            }
            ResponseAdapter::GeminiToChat => {
                crate::protocols::interactions::gemini_summaries(&upstream)
                    .map(str::to_owned)
                    .collect()
            }
            _ => Vec::new(),
        }
    } else {
        Vec::new()
    };
    if translated_interactions {
        if upstream.get("error").is_some_and(|e| !e.is_null()) {
            return Err(invalid_interactions("Upstream returned an error"));
        }
        if prepared.adapter == ResponseAdapter::ResponsesToChat {
            translated_reason = Some(
                crate::protocols::interactions::responses_reason(&upstream)
                    .map_err(invalid_interactions)?,
            );
        } else if prepared.adapter == ResponseAdapter::GeminiToChat
            && crate::protocols::interactions::gemini_non_text(&upstream)
        {
            return Err(invalid_interactions("Upstream returned non-text content"));
        }
    }
    if (prepared.downstream_protocol == DownstreamProtocol::Gemini
        || prepared.adapter == ResponseAdapter::GeminiToChat)
        && (upstream.get("error").is_some_and(|error| !error.is_null())
            || upstream.get("status").and_then(Value::as_str) == Some("failed"))
    {
        return Err(AttemptFailure {
            failure_reason: "upstream_response_failed".into(),
            status: StatusCode::BAD_GATEWAY,
            detail: upstream
                .pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("Upstream returned a failed response")
                .to_owned(),
            upstream_url: prepared.url.clone(),
            response: None,
            refusal: None,
        });
    }
    let fact_usage = crate::observability::usage::FactUsage::from_usage(
        upstream
            .get("usage")
            .or_else(|| upstream.get("usageMetadata")),
    );
    let native_gemini = prepared.downstream_protocol == DownstreamProtocol::Gemini
        && prepared.adapter == ResponseAdapter::GeminiToChat;
    let mut tool_text_offsets = Vec::new();
    let normalized = match prepared.adapter {
        ResponseAdapter::Search => normalize_search_response(&prepared.url, &upstream),
        ResponseAdapter::ResponsesToChat => responses_to_chat(&upstream, &prepared.original_model),
        ResponseAdapter::GeminiToChat if native_gemini => upstream,
        ResponseAdapter::GeminiToChat => {
            let mut normalized = crate::providers::gemini::gemini_to_chat_with_tool_text_offsets(
                &upstream,
                &prepared.original_model,
                &mut tool_text_offsets,
            )
            .map_err(|error| AttemptFailure {
                failure_reason: error.reason.into(),
                status: StatusCode::from_u16(error.status).unwrap_or(StatusCode::BAD_GATEWAY),
                detail: error.detail,
                upstream_url: prepared.url.clone(),
                response: None,
                refusal: None,
            })?;
            if prepared.require_grounding {
                let message = &mut normalized["choices"][0]["message"];
                let text = message["content"].as_str().unwrap_or_default();
                let annotations = crate::protocols::gemini::grounding::chat_annotations(
                    &upstream["candidates"][0],
                    text,
                );
                if text.trim().is_empty()
                    || annotations.is_empty()
                    || message.get("tool_calls").is_some()
                {
                    return Err(AttemptFailure {
                        failure_reason: crate::protocols::gemini::grounding::MISSING.into(),
                        status: StatusCode::BAD_GATEWAY,
                        detail: "Upstream did not return a search summary with grounding sources"
                            .into(),
                        upstream_url: prepared.url,
                        response: None,
                        refusal: None,
                    });
                }
                message["annotations"] = json!(annotations);
            }
            normalized
        }
        ResponseAdapter::ClaudeToChat => claude_to_chat(&upstream, &prepared.original_model),
        ResponseAdapter::CohereToChat => cohere_to_chat(&upstream, &prepared.original_model),
        ResponseAdapter::CloudflareToChat => {
            cloudflare_to_chat(&upstream, &prepared.original_model)
        }
        ResponseAdapter::AwsToChat => claude_to_chat(&upstream, &prepared.original_model),
        ResponseAdapter::LingjingVideo => normalize_lingjing_video_response(
            &prepared.method,
            &prepared.request_model,
            &prepared.url,
            &upstream,
            prepared.estimated_video_tokens,
        ),
        ResponseAdapter::CallxyqVideo => normalize_callxyq_video_response(
            &prepared.method,
            &prepared.request_model,
            &upstream,
            prepared.estimated_video_tokens,
        ),
        ResponseAdapter::Passthrough => upstream,
    };
    if prepared.reject_undeclared_gemini_web_search
        && normalized["choices"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|choice| {
                choice["finish_reason"] == "tool_calls"
                    && crate::protocols::chat::has_web_search_call(&choice["message"])
            })
    {
        return Err(AttemptFailure {
            failure_reason: crate::protocols::chat::UNDECLARED_TOOL_CALL.into(),
            status: StatusCode::BAD_GATEWAY,
            detail: crate::protocols::chat::UNDECLARED_TOOL_CALL_DETAIL.into(),
            upstream_url: prepared.url,
            response: None,
            refusal: None,
        });
    }
    if required_tool.is_some_and(|required| !required.response_satisfies(&normalized)) {
        return Err(AttemptFailure::missing_required_tool(prepared.url));
    }
    let measured_usage = if native_gemini {
        usage(
            &json!({"usage": provider_stream::gemini_usage_to_chat(normalized.get("usageMetadata").unwrap_or(&Value::Null))}),
        )
    } else {
        usage(&normalized)
    };
    if let Some(wire_usage) = translated_usage {
        use crate::protocols::interactions::{self, TextOutput};
        let choice = &normalized["choices"][0];
        let message = &choice["message"];
        if interactions::chat_non_text(message) {
            return Err(invalid_interactions("Upstream returned non-text content"));
        }
        let reason = translated_reason
            .or_else(|| choice["finish_reason"].as_str())
            .ok_or_else(|| {
                invalid_interactions("Upstream response has no Interactions finish reason")
            })?;
        let result = interactions::output_status(reason).map_err(invalid_interactions)?;
        let text = message["content"].as_str().unwrap_or_default();
        let mut encoder = TextOutput::new(&prepared.request_model);
        encoder.usage = wire_usage;
        let mut output = if prepared.downstream_stream {
            let mut frames = vec![encoder.created()];
            for summary in &summaries {
                frames.extend(encoder.summary(summary));
            }
            frames.extend(encoder.delta(text));
            frames.extend(encoder.finish(result));
            let mut bytes = Vec::new();
            for event in frames {
                interactions::sse_frame(&mut bytes, &event)
                    .map_err(|_| invalid_interactions("Could not encode Interactions stream"))?;
            }
            let mut res = Response::new(Body::from(bytes));
            res.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
            res
        } else {
            json_response(StatusCode::OK, encoder.json(result, text, &summaries))
        };
        copy_oaix_headers(&attribution_headers, output.headers_mut());
        output
            .headers_mut()
            .insert("x-uni-api-runtime", HeaderValue::from_static("rust"));
        return Ok(AttemptSuccess {
            cache_completed: false,
            response: output,
            status,
            usage: measured_usage,
            fact_usage,
            collected_outcome: Some(json!({"kind":interactions::status_kind(result)})),
            stream_outcome: None,
            upstream_url: prepared.url,
        });
    }
    let normalized = if prepared.downstream_protocol == DownstreamProtocol::Gemini && !native_gemini
    {
        crate::protocols::gemini::response_from_chat(&normalized, &prepared.request_model)
    } else if prepared.downstream_protocol == DownstreamProtocol::ResponsesCompat {
        chat_to_responses_response(&normalized, &prepared.request_model, &tool_text_offsets)
    } else {
        normalized
    };
    if prepared.downstream_protocol == DownstreamProtocol::Gemini
        && !crate::protocols::gemini::has_native_result(&normalized)
    {
        return Err(AttemptFailure {
            failure_reason: "protocol_error".into(),
            status: StatusCode::BAD_GATEWAY,
            detail: "Gemini returned no usable response content or tool calls".into(),
            upstream_url: prepared.url,
            response: None,
            refusal: None,
        });
    }
    if matches!(
        prepared.adapter,
        ResponseAdapter::LingjingVideo | ResponseAdapter::CallxyqVideo
    ) {
        let task = if prepared.method == Method::POST {
            normalized.get("id").and_then(Value::as_str)
        } else {
            endpoint.strip_prefix("/v1/video/tasks/")
        };
        if let (Some(task_id), Some(dispatch)) = (task, prepared.dispatch.as_ref()) {
            let finished = matches!(
                normalized["status"].as_str(),
                Some("succeeded" | "failed" | "cancelled")
            );
            remember_video_task(
                task_id,
                provider,
                &prepared.request_model,
                &prepared.provider_key,
                &dispatch.key_id,
                prepared.estimated_video_tokens,
                if prepared.method == Method::POST {
                    VideoTaskEvent::Created(finished)
                } else {
                    VideoTaskEvent::Polled(finished)
                },
            )
            .await;
        }
    }
    let usage = measured_usage;
    let synthetic_completed = prepared.downstream_protocol != DownstreamProtocol::ResponsesCompat
        || normalized["status"] == "completed";
    let mut output = if prepared.downstream_stream {
        if prepared.downstream_protocol == DownstreamProtocol::Gemini {
            let mut response = Response::new(Body::from(format!("data: {normalized}\n\n")));
            response.headers_mut().insert(
                "content-type",
                HeaderValue::from_static("text/event-stream"),
            );
            response
        } else if prepared.downstream_protocol == DownstreamProtocol::ResponsesCompat {
            synthetic_responses_stream(normalized)
        } else {
            synthetic_chat_stream(normalized)
        }
    } else {
        json_response(StatusCode::OK, normalized)
    };
    if prepared.downstream_stream && synthetic_completed {
        output
            .extensions_mut()
            .insert(crate::observability::outcome::CompletionReceipt::completed());
    }
    if collect_responses && prepared.adapter == ResponseAdapter::Passthrough {
        *output.headers_mut() = filtered_response_headers(&attribution_headers);
        output
            .headers_mut()
            .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    }
    copy_oaix_headers(&attribution_headers, output.headers_mut());
    output
        .headers_mut()
        .insert("x-uni-api-runtime", HeaderValue::from_static("rust"));
    Ok(AttemptSuccess {
        cache_completed: false,
        response: output,
        status: StatusCode::OK,
        usage,
        fact_usage,
        collected_outcome,
        stream_outcome: None,
        upstream_url: prepared.url,
    })
}

fn stream_protocol(adapter: ResponseAdapter, provider: &Provider) -> Option<StreamProtocol> {
    Some(match adapter {
        ResponseAdapter::ResponsesToChat => StreamProtocol::Responses,
        ResponseAdapter::GeminiToChat => StreamProtocol::Gemini,
        ResponseAdapter::ClaudeToChat if provider.engine.eq_ignore_ascii_case("vertex-claude") => {
            StreamProtocol::VertexClaude
        }
        ResponseAdapter::ClaudeToChat => StreamProtocol::Claude,
        ResponseAdapter::CohereToChat => StreamProtocol::Cohere,
        ResponseAdapter::CloudflareToChat => StreamProtocol::Cloudflare,
        ResponseAdapter::AwsToChat => StreamProtocol::AwsBedrock,
        ResponseAdapter::Passthrough => StreamProtocol::Chat,
        _ => return None,
    })
}

async fn collect_prompt_compaction(
    response: reqwest::Response,
    prepared: &PreparedAttempt,
    provider: &Provider,
    endpoint: &str,
    started: tokio::time::Instant,
    idle: Option<f64>,
    total: Option<f64>,
) -> Result<(Value, Value), &'static str> {
    const FAILED: &str = "compaction_stream_failed: upstream summary did not complete";
    const INVALID: &str = "compaction_invalid_output: expected a plain-text summary";
    let wire_responses =
        crate::providers::stream_mode::responses_wire(&provider.engine, &prepared.url);
    let content_type = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .unwrap_or_default()
        .trim();
    let is_stream = content_type.eq_ignore_ascii_case("text/event-stream")
        || (prepared.upstream_stream && !content_type.eq_ignore_ascii_case("application/json"));
    let (summary, usage, timing) = if wire_responses && is_stream {
        let collected = crate::protocols::responses::collect::collect(
            response,
            started,
            positive_duration(idle),
            false,
            false,
            false,
        )
        .await
        .map_err(|_| FAILED)?;
        (
            compaction::responses_summary(&collected.payload)?,
            collected.payload.get("usage").cloned(),
            collected.outcome,
        )
    } else if is_stream {
        let protocol = stream_protocol(prepared.adapter, provider).ok_or(INVALID)?;
        let translation =
            provider_stream::translate_compaction(response, started, protocol, idle, total);
        let mut stream = translation.response.into_body().into_data_stream();
        let mut decoder = crate::protocols::sse::SseDecoder::new(1024 * 1024);
        let mut summary = String::new();
        let mut reported_usage = None;
        let mut finished = false;
        let mut received = 0usize;
        while let Some(bytes) = futures_util::StreamExt::next(&mut stream).await {
            let bytes = bytes.map_err(|_| FAILED)?;
            received = received.saturating_add(bytes.len());
            if received > upstream_response_max_bytes() {
                return Err(INVALID);
            }
            for frame in decoder.feed(&bytes).map_err(|_| FAILED)? {
                let frame = crate::protocols::sse::parse_sse_frame(&frame).map_err(|_| FAILED)?;
                let Some(data) = frame
                    .data
                    .filter(|data| !data.trim().is_empty() && data.trim() != "[DONE]")
                else {
                    continue;
                };
                let payload: Value = serde_json::from_str(&data).map_err(|_| FAILED)?;
                if !payload["error"].is_null() {
                    return Err(FAILED);
                }
                let choice = &payload["choices"][0];
                let delta = &choice["delta"];
                if !delta["refusal"].is_null()
                    || !delta["function_call"].is_null()
                    || !(delta["tool_calls"].is_null()
                        || delta["tool_calls"].as_array().is_some_and(Vec::is_empty))
                {
                    return Err(INVALID);
                }
                if let Some(text) = delta["content"].as_str() {
                    if finished && !text.is_empty() {
                        return Err(INVALID);
                    }
                    compaction::append_summary(&mut summary, text)?;
                }
                if let Some(reason) = choice["finish_reason"].as_str() {
                    if reason != "stop" {
                        return Err(FAILED);
                    }
                    finished = true;
                }
                if let Some(value) = payload.get("usage").filter(|v| v.is_object()) {
                    reported_usage = Some(value.clone());
                }
            }
        }
        let outcome = translation.outcome.await.map_err(|_| FAILED)?;
        if !finished || !outcome.success {
            return Err(FAILED);
        }
        (
            summary,
            compaction::chat_usage(reported_usage.as_ref()),
            json!({
                "first_output_ms":outcome.first_output_ms, "first_text_ms":outcome.first_text_ms,
                "response_created_ms":outcome.response_created_ms,
            }),
        )
    } else {
        let body = read_limited_upstream_body_with_idle(
            response,
            upstream_response_max_bytes(),
            positive_duration(idle),
        )
        .await
        .map_err(|_| FAILED)?;
        let raw: Value = serde_json::from_slice(&body).map_err(|_| INVALID)?;
        let (summary, usage) = if wire_responses {
            (
                compaction::responses_summary(&raw)?,
                raw.get("usage").cloned(),
            )
        } else {
            if !raw["error"].is_null() || raw["success"] == false {
                return Err(FAILED);
            }
            let has_reported_usage = match prepared.adapter {
                ResponseAdapter::CohereToChat | ResponseAdapter::CloudflareToChat => false,
                ResponseAdapter::ClaudeToChat | ResponseAdapter::AwsToChat => raw
                    .get("usage")
                    .and_then(Value::as_object)
                    .is_some_and(|usage| !usage.is_empty()),
                _ => true,
            };
            let wire_usage = compaction::chat_usage(match prepared.adapter {
                ResponseAdapter::CohereToChat => raw.pointer("/meta/billed_units"),
                ResponseAdapter::CloudflareToChat => {
                    raw.pointer("/result/usage").or_else(|| raw.get("usage"))
                }
                _ => None,
            });
            let normalized = match prepared.adapter {
                ResponseAdapter::GeminiToChat
                    if raw
                        .pointer("/candidates/0/finishReason")
                        .and_then(Value::as_str)
                        == Some("STOP")
                        && raw
                            .pointer("/candidates/0/content/parts")
                            .and_then(Value::as_array)
                            .into_iter()
                            .flatten()
                            .all(|part| {
                                part.get("inlineData").is_none()
                                    && part.get("functionCall").is_none()
                            }) =>
                {
                    gemini_to_chat(&raw, &prepared.original_model).map_err(|_| INVALID)?
                }
                ResponseAdapter::ClaudeToChat | ResponseAdapter::AwsToChat
                    if matches!(
                        raw["stop_reason"].as_str(),
                        Some("end_turn" | "stop_sequence")
                    ) =>
                {
                    claude_to_chat(&raw, &prepared.original_model)
                }
                ResponseAdapter::CohereToChat
                    if raw["finish_reason"].is_null() || raw["finish_reason"] == "COMPLETE" =>
                {
                    cohere_to_chat(&raw, &prepared.original_model)
                }
                ResponseAdapter::CloudflareToChat
                    if raw["finish_reason"].is_null() || raw["finish_reason"] == "stop" =>
                {
                    cloudflare_to_chat(&raw, &prepared.original_model)
                }
                ResponseAdapter::Passthrough => raw,
                _ => return Err(INVALID),
            };
            let usage = has_reported_usage
                .then(|| compaction::chat_usage(normalized.get("usage")))
                .flatten()
                .or(wire_usage);
            (compaction::chat_summary(&normalized)?.to_owned(), usage)
        };
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        (
            summary,
            usage,
            json!({"first_output_ms":elapsed,"first_text_ms":elapsed}),
        )
    };
    let payload = compaction::summary_response(
        &summary,
        usage.as_ref(),
        &prepared.request_model,
        endpoint == "/v1/responses/compact",
    )?;
    let mut outcome = timing;
    outcome["kind"] = "completed".into();
    outcome["upstream_status_code"] = 200.into();
    outcome["upstream_stream"] = is_stream.into();
    outcome["downstream_stream"] = prepared.downstream_stream.into();
    outcome["usage"] = usage.unwrap_or(Value::Null);
    Ok((payload, outcome))
}

pub(crate) fn usage(value: &Value) -> (i64, i64, i64) {
    let usage = value.get("usage").unwrap_or(&Value::Null);
    let prompt = usage
        .get("prompt_tokens")
        .or_else(|| usage.get("input_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let completion = usage
        .get("completion_tokens")
        .or_else(|| usage.get("output_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let total = usage
        .get("total_tokens")
        .and_then(Value::as_i64)
        .unwrap_or(prompt.saturating_add(completion));
    (prompt, completion, total)
}

pub(crate) fn query_value(uri: &Uri, name: &str) -> Option<String> {
    url::form_urlencoded::parse(uri.query()?.as_bytes())
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.into_owned())
}

pub(crate) fn trace_id(headers: &HeaderMap, fallback: &str) -> String {
    headers
        .get("traceparent")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split('-').nth(1))
        .filter(|value| value.len() == 32)
        .unwrap_or(fallback)
        .to_owned()
}

pub(crate) fn client_ip(headers: &HeaderMap) -> String {
    headers
        .get("x-forwarded-for")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(',').next())
        .or_else(|| {
            headers
                .get("x-real-ip")
                .and_then(|value| value.to_str().ok())
        })
        .unwrap_or_default()
        .trim()
        .to_owned()
}

pub(crate) fn truncate_detail(value: &str) -> String {
    value.chars().take(4096).collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_attempt(
    request_id: &str,
    trace_id: &str,
    role: &str,
    attempt_index: usize,
    provider: &Provider,
    request_model: &str,
    original_model: &str,
    endpoint: &str,
    downstream_stream: bool,
    method: &Method,
    url: &str,
    outcome: &str,
    status: Option<u16>,
) {
    emit_attempt_with_first_output(
        request_id,
        trace_id,
        role,
        attempt_index,
        provider,
        request_model,
        original_model,
        endpoint,
        downstream_stream,
        method,
        url,
        outcome,
        status,
        None,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_attempt_with_first_output(
    request_id: &str,
    trace_id: &str,
    role: &str,
    attempt_index: usize,
    provider: &Provider,
    request_model: &str,
    original_model: &str,
    endpoint: &str,
    downstream_stream: bool,
    method: &Method,
    _url: &str,
    outcome: &str,
    status: Option<u16>,
    first_output_ms: Option<f64>,
    stream_outcome: Option<&provider_stream::StreamOutcome>,
) {
    let event = if outcome == "started" {
        "routing_attempt"
    } else {
        "upstream_attempt"
    };
    let attempt_success = match outcome {
        "completed" => Some(true),
        "failed" | "cancelled" => Some(false),
        _ => None,
    };
    crate::observability::telemetry::emit(json!({
            "kind": "log",
            "fugue_table": "app_events",
            "event": event,
            "event_type": event,
            "severity": if status.is_some_and(|status| status >= 400) { "warn" } else { "info" },
            "source": "uni-api-ember",
            "message": format!("uni-api-ember generic {event}"),
            "request_id": request_id,
            "trace_id": trace_id,
            "path": endpoint,
            "streaming": downstream_stream,
            "path_template": endpoint,
            "route": format!("{} {endpoint}", method.as_str()),
            "method": method.as_str(),
            "role": role,
            "attempt_id": format!("{request_id}-r{}", attempt_index + 1),
            "attempt_index": attempt_index + 1,
            "provider": provider.name.as_ref(),
            "channel": provider.name.as_ref(),
            "model": request_model,
            "request_model": request_model,
            "actual_model": original_model,
            "attempt_outcome": outcome,
            "attempt_status_code": status,
            "attempt_success": attempt_success,
            "outcome": outcome,
            "status_code": status,
            "rust_generic_data_plane": true,
            "failure_reason": stream_outcome.and_then(|o| o.failure_reason),
            "terminal_kind": stream_outcome.and_then(|o| o.terminal_kind),
            "response_completed": stream_outcome.and_then(|o| o.response_completed),
            "first_output_ms": first_output_ms,
            "response_created_ms": stream_outcome.and_then(|o| o.response_created_ms),
            "first_text_ms": stream_outcome.and_then(|o| o.first_text_ms),
            // Hash only: detail can contain arbitrary upstream text.
            "error_sha256": stream_outcome.filter(|o| !o.success && !o.detail.is_empty())
                .map(|o| crate::upstream::responses::route::sha256_hex(&o.detail)),
            "stream_error_code": stream_outcome.filter(|o| o.failure_reason == Some("protocol_error"))
                .map(|o| crate::protocols::responses::passthrough::protocol_error_code(&o.detail)),
        }
    ));
}

pub(crate) fn json_response(status: StatusCode, value: Value) -> Response<Body> {
    let mut response = Response::new(Body::from(value.to_string()));
    *response.status_mut() = status;
    response
        .headers_mut()
        .insert("content-type", HeaderValue::from_static("application/json"));
    response
}

#[cfg(test)]
mod tests;
