use crate::config::snapshot::ApiKey;
use crate::config::snapshot::Provider;
use crate::config::snapshot::Snapshot;
use crate::observability::metrics::{LiveAttempt, MetricKey};
use crate::protocols::sse::max_event_bytes;
use crate::providers::codex::oauth::CodexOAuthManager;
use crate::routing::access::model_prices;
use crate::routing::attempt_policy::ResolvedAttemptPolicy;
use crate::routing::failure::classify_provider_failure;
use crate::routing::planner::TARGET_PROVIDER_HEADER;
use crate::routing::retry::RetryPolicy;
use crate::routing::types::FailedRoute;
use crate::runtime::resources::MemoryReservation;
use crate::runtime::scheduling::ProviderKeySelection;
use crate::runtime::state::GatewayRuntime;
use crate::storage::database::ChannelStat;
use crate::storage::database::Persistence;
use crate::storage::database::RequestStat;
use crate::upstream::hedging::HedgingConfig;
use crate::upstream::responses::Plan;
use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Response};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) struct NativeAttemptObservation {
    pub(crate) request_id: String,
    pub(crate) attempt_id: String,
    pub(crate) attempt_index: usize,
    pub(crate) provider_index: usize,
    pub(crate) provider: String,
    pub(crate) request_model: String,
    pub(crate) actual_model: String,
    pub(crate) wire_model: Option<String>,
    pub(crate) stream: bool,
    pub(crate) snapshot_revision: String,
    pub(crate) started_at: tokio::time::Instant,
}

pub(crate) struct NativeAttemptContext {
    observation: NativeAttemptObservation,
    live: Option<LiveAttempt>,
}

pub(crate) struct RoutingAttemptEvent<'a> {
    pub(crate) attempt_number: usize,
    pub(crate) provider: &'a Provider,
    pub(crate) original_model: &'a str,
    pub(crate) outcome: &'a str,
    pub(crate) attempt_id: Option<&'a str>,
    pub(crate) skip_reason: Option<&'a str>,
    pub(crate) status: Option<u16>,
}

pub enum ResponsesPreparation {
    Ready(ResponsesRoute),
    PreparedFallback(
        Arc<crate::routing::context::RequestContext>,
        Value,
        MemoryReservation,
    ),
    Fallback,
    Response(Response<Body>),
}

pub struct ResponsesRoute {
    pub(crate) context: Arc<crate::routing::context::RequestContext>,
    pub(crate) unknown_400: crate::routing::unknown_400::Budget,
    pub(crate) payload_413: crate::routing::payload_413::Retry,
    pub(crate) downstream_started: bool,
    pub(crate) local_buffer_retry: bool,
    pub(crate) store: GatewayRuntime,
    pub(crate) codex_oauth: CodexOAuthManager,
    pub(crate) persistence: Persistence,
    pub(crate) snapshot: Arc<Snapshot>,
    pub(crate) api_key: Arc<ApiKey>,
    pub(crate) providers: Vec<Arc<Provider>>,
    pub(crate) base_payload: Value,
    pub(crate) request_headers: HeaderMap,
    pub(crate) request_model: String,
    pub(crate) endpoint: String,
    pub(crate) request_type: Option<String>,
    pub(crate) wants_compact: bool,
    pub(crate) stream: bool,
    pub(crate) request_id: String,
    pub(crate) request_body_bytes: u64,
    pub(crate) cursor: crate::routing::retry::Cursor,
    pub(crate) max_attempts: usize,
    pub(crate) hedging: HedgingConfig,
    pub(crate) access_programs_rejected: HashSet<String>,
    pub(crate) attempt_contexts: HashMap<String, NativeAttemptContext>,
    pub(crate) history_repair_attempted: bool,
    pub(crate) pending_history_repair: Option<(Plan, NativeAttemptObservation)>,
    pub(crate) missing_item_repair_attempt_id: Option<String>,
    pub(crate) hedge_trigger_count: usize,
    pub(crate) hedge_cancelled_attempt_count: usize,
    pub(crate) last_provider: Option<Arc<Provider>>,
    pub(crate) last_provider_key: Option<String>,
    pub(crate) last_original_model: Option<String>,
    pub(crate) last_attempt: Option<NativeAttemptObservation>,
    pub(crate) last_status: u16,
    pub(crate) last_detail: String,
    pub(crate) last_provider_model_unavailable: bool,
    pub(crate) has_attempt_failure: bool,
    pub(crate) last_failure_origin: String,
    pub(crate) routing_attempts: usize,
    pub(crate) routing_skips: usize,
    pub(crate) upstream_attempts: usize,
    pub(crate) upstream_duration_ms: u64,
    pub(crate) routing_ledger: Vec<Value>,
    pub(crate) upstream_ledger: Vec<Value>,
    pub(crate) arrival: Option<crate::observability::timing::RequestArrival>,
    pub(crate) started_at: tokio::time::Instant,
    pub(crate) final_emitted: bool,
    pub(crate) memory_reservation: Option<MemoryReservation>,
    pub(crate) disk_input_bytes: usize,
    pub(crate) input_ranges: Option<Arc<crate::transport::replay_body::InputRanges>>,
}

impl ResponsesRoute {
    pub fn stream(&self) -> bool {
        self.stream
    }

    pub(crate) fn hedging_enabled(&self) -> bool {
        self.request_type.as_deref() != Some("compaction")
            && !self.require_access_programs()
            && self.hedging.active()
    }

    fn require_access_programs(&self) -> bool {
        self.endpoint == "/v1/responses"
            && self.request_type.as_deref() != Some("compaction")
            && !self.request_headers.contains_key(TARGET_PROVIDER_HEADER)
            && self
                .snapshot
                .routing
                .require_access_programs(&self.api_key.token, &self.request_model)
    }

    pub(crate) fn hedge_slots(&self) -> usize {
        self.hedging.max_inflight_attempts
    }

    pub(crate) fn record_hedge_trigger(&mut self) {
        self.hedge_trigger_count = self.hedge_trigger_count.saturating_add(1);
    }

    fn start_attempt(&mut self, observation: NativeAttemptObservation) {
        let live = crate::observability::metrics::global().start(
            &observation.provider,
            &observation.request_model,
            &observation.actual_model,
            &self.endpoint,
            observation.stream,
        );
        self.attempt_contexts.insert(
            observation.attempt_id.clone(),
            NativeAttemptContext {
                observation,
                live: Some(live),
            },
        );
    }

    fn take_live_attempt(&mut self, id: &str) -> Option<LiveAttempt> {
        self.attempt_contexts.get_mut(id)?.live.take()
    }

    pub(crate) fn record_hedge_cancellations(&mut self, ids: Vec<String>) {
        self.hedge_cancelled_attempt_count =
            self.hedge_cancelled_attempt_count.saturating_add(ids.len());
        for id in ids {
            if let Some(live) = self.take_live_attempt(&id) {
                live.finish("hedge_cancelled", None, None);
            }
        }
    }

    pub(crate) fn set_current_plan(&mut self, plan: &Plan) {
        let Some(provider_name) = plan.provider_name.as_deref() else {
            return;
        };
        let observation = self
            .attempt_contexts
            .get(&plan.attempt_id)
            .map(|ctx| &ctx.observation);
        let Some(provider) = observation
            .and_then(|attempt| self.providers.get(attempt.provider_index))
            .or_else(|| {
                self.providers
                    .iter()
                    .find(|provider| provider.name.as_ref() == provider_name)
            })
            .cloned()
        else {
            return;
        };
        self.last_provider = Some(provider);
        self.last_provider_key = plan.provider_key.clone();
        self.last_original_model = plan.original_model.clone();
        if let Some(observation) = observation.cloned() {
            self.last_attempt = Some(observation);
        }
    }

    pub(crate) async fn record_plan_failure(&mut self, mut plan: Plan, outcome: &Value) -> bool {
        let mut classified = outcome.clone();
        if plan.compaction
            && classified["failure_reason"].as_str().is_none()
            && classified["kind"] != "http_error"
        {
            classified["failure_reason"] = crate::protocols::responses::compaction::failure_reason(
                classified["detail"].as_str().unwrap_or_default(),
            )
            .into();
        }
        let outcome = &classified;
        self.set_current_plan(&plan);
        let empty_access_programs = outcome["failure_reason"] == super::EMPTY_ACCESS_PROGRAMS;
        if empty_access_programs {
            if let Some(name) = plan.provider_name.as_ref() {
                self.access_programs_rejected.insert(name.clone());
            }
        }
        if self.context.facts.audio && outcome["committed"] == false {
            let status = if crate::routing::unknown_400::upstream_outcome(outcome) {
                400
            } else {
                outcome_status_from(outcome, "upstream_status_code", 0)
            };
            if let Some(name) = plan.provider_name.as_deref() {
                if ["body", "detail"].iter().any(|field| {
                    outcome[*field]
                        .as_str()
                        .is_some_and(|text| crate::routing::audio::rejected_detail(text, status))
                }) || crate::routing::audio::rejected(&outcome["payload"], status)
                {
                    if let Some(provider) = self
                        .context
                        .route
                        .providers
                        .iter()
                        .find(|p| p.name.as_ref() == name)
                    {
                        self.store
                            .observe_audio(
                                &self.context.snapshot,
                                provider,
                                &self.context.facts.model,
                                false,
                                None,
                            )
                            .await;
                    }
                }
            }
        }
        let mut retryable = self.record_failure(outcome).await;
        if crate::protocols::responses::is_precommit_limit(outcome["failure_reason"].as_str()) {
            retryable &= !self.local_buffer_retry;
            self.local_buffer_retry = true;
        }
        if self.payload_413.finished() {
            return false;
        }
        if empty_access_programs {
            self.unknown_400.failure(false, false);
            return self.has_attempts_remaining();
        }
        if crate::routing::payload_413::upstream_outcome(outcome) {
            let detail = outcome["body"]
                .as_str()
                .or_else(|| outcome["detail"].as_str())
                .unwrap_or_default();
            let allowed = self.auto_retry()
                && !self.downstream_started
                && self.upstream_attempts < self.max_attempts
                && self.upstream_attempts < crate::routing::unknown_400::MAX_UPSTREAM_ATTEMPTS
                && !self.request_headers.contains_key(TARGET_PROVIDER_HEADER)
                && !crate::routing::failure::is_model_size_rejection(detail);
            self.unknown_400.failure(false, false);
            return self.payload_413.on_rejection(
                allowed,
                &self.providers,
                self.request_body_bytes,
                &self.unknown_400,
                &plan.attempt_id,
            );
        }
        if crate::routing::unknown_400::upstream_outcome(outcome) {
            if self
                .last_provider
                .as_ref()
                .zip(
                    outcome["detail"]
                        .as_str()
                        .or_else(|| outcome["body"].as_str()),
                )
                .is_some_and(|(provider, detail)| {
                    crate::routing::service_tier::rejected(provider, detail)
                })
            {
                return self
                    .unknown_400
                    .failure(self.auto_retry() && self.has_attempts_remaining(), false);
            }
            self.unknown_400.set_cause(
                outcome_status_from(outcome, "upstream_status_code", 400),
                plan.attempt_id,
            );
            return self.unknown_400.failure(false, true) && self.has_attempts_remaining();
        }
        self.unknown_400.failure(retryable, false);
        // The separate 404 persisted-item repair remains unchanged. A 400
        // never rewrites history or gets an independent special-case resend.
        if !self.auto_retry()
            || !self.has_attempts_remaining()
            || self.payload_413.active()
            || self.request_headers.contains_key(TARGET_PROVIDER_HEADER)
            || self.endpoint != "/v1/responses"
        {
            return retryable;
        }
        if self.missing_item_repair_attempt_id.as_deref() == Some(plan.attempt_id.as_str())
            && crate::protocols::responses::missing_item::is_uncommitted_404(outcome)
        {
            return self.has_attempts_remaining();
        }
        let missing_item = if crate::protocols::responses::missing_item::is_uncommitted_404(outcome)
        {
            match plan.body.bytes().await {
                Ok(wire) => std::str::from_utf8(&wire).ok().and_then(|text| {
                    crate::protocols::responses::missing_item::repair(text, outcome)
                }),
                Err(_) => None,
            }
        } else {
            None
        };
        if self.history_repair_attempted {
            return retryable || (missing_item.is_some() && self.has_attempts_remaining());
        }
        let Some((body, changed)) = missing_item else {
            return retryable;
        };
        // Repair retains the original wire plan and key, but is still a new
        // send. Honor live controls and cooldowns before reserving its attempt.
        if let (Some(provider), Some(model), Some(key)) = (
            self.last_provider.as_ref(),
            self.last_original_model.as_deref(),
            self.last_provider_key.as_deref(),
        ) {
            if !self
                .store
                .channel_enabled(&self.api_key.token, &self.request_model, &provider.name)
                .await
            {
                return self.has_attempts_remaining();
            }
            let Ok(rate) = self
                .store
                .reserve_provider_repair(provider, model, key)
                .await
            else {
                return self.has_attempts_remaining();
            };
            plan.provider_rate = rate;
        }
        let Some(mut observation) = self.last_attempt.clone() else {
            return retryable;
        };
        self.history_repair_attempted = true;
        let original_attempt_id = plan.attempt_id.clone();
        plan.body = body.into();
        plan.attempt_id = native_attempt_id(&self.request_id, self.routing_attempts);
        self.missing_item_repair_attempt_id = Some(plan.attempt_id.clone());
        for (name, value) in &mut plan.headers {
            if name.eq_ignore_ascii_case("x-oaix-routing-attempt-id") {
                *value = plan.attempt_id.clone();
            }
        }
        self.routing_attempts = self.routing_attempts.saturating_add(1);
        self.upstream_attempts = self.upstream_attempts.saturating_add(1);
        observation.attempt_id = plan.attempt_id.clone();
        observation.attempt_index = self.routing_attempts;
        observation.started_at = tokio::time::Instant::now();
        plan.dispatch = self.arrival.map(|arrival| {
            arrival.attempt(
                MetricKey::new(
                    &observation.provider,
                    &self.request_model,
                    &observation.actual_model,
                    &self.endpoint,
                    self.stream,
                ),
                self.request_id.clone(),
                plan.attempt_id.clone(),
                &self.api_key.token,
            )
        });
        crate::observability::request_trace::log(json!({
            "kind":"log", "event":"responses_missing_item_repair",
            "event_type":"responses_missing_item_repair", "severity":"info",
            "source":"uni-api-ember", "fugue_table":"app_events",
            "request_id":self.request_id, "original_attempt_id":original_attempt_id,
            "attempt_id":plan.attempt_id, "provider":observation.provider,
            "model":self.request_model, "reasoning_items_converted":changed,
        }));
        self.pending_history_repair = Some((plan, observation));
        true
    }

    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    pub fn last_status(&self) -> u16 {
        self.last_status
    }

    pub fn has_attempts_remaining(&self) -> bool {
        let available = if self.payload_413.active() {
            !self.downstream_started && self.payload_413.has_candidate()
        } else {
            self.cursor.available(
                self.context
                    .route
                    .scan_limit(self.max_attempts, self.providers.len()),
            )
        };
        available
            && self.upstream_attempts < crate::routing::unknown_400::MAX_UPSTREAM_ATTEMPTS
            && (self.upstream_attempts
                < self
                    .max_attempts
                    .saturating_add(self.access_programs_rejected.len())
                || self.unknown_400.pending())
    }

    pub(super) async fn budgeted_plan(
        &mut self,
        pool: &crate::runtime::response_buffer::ResponsePool,
        hedge: bool,
    ) -> Result<Option<Plan>, String> {
        if (hedge || self.has_attempt_failure) && !pool.allow_extra(hedge) {
            return Ok(None);
        }
        self.next_plan().await
    }

    pub async fn next_plan(&mut self) -> Result<Option<Plan>, String> {
        debug_assert_eq!(
            self.context.admission,
            crate::routing::context::AdmissionReceipt::Request
        );
        if let Some((plan, observation)) = self.pending_history_repair.take() {
            if !self.payload_413.active() {
                self.start_attempt(observation);
                self.set_current_plan(&plan);
                return Ok(Some(plan));
            }
        }
        if !self.unknown_400.can_plan() {
            return Ok(None);
        }
        while self.has_attempts_remaining() {
            let attempt_number = self.routing_attempts;
            let provider_index = if self.payload_413.active() {
                self.payload_413
                    .next_candidate()
                    .expect("nonempty candidates")
            } else {
                self.cursor
                    .select(&self.context.route, self.providers.len())
            };
            let provider = self.providers[provider_index].clone();
            self.cursor.ordinal += 1;
            self.routing_attempts = self.routing_attempts.saturating_add(1);
            if self
                .access_programs_rejected
                .contains(provider.name.as_ref())
            {
                self.skip_candidate(
                    attempt_number,
                    &provider,
                    "",
                    super::EMPTY_ACCESS_PROGRAMS,
                    None,
                );
                continue;
            }
            if !self
                .store
                .channel_enabled(&self.api_key.token, &self.request_model, &provider.name)
                .await
            {
                self.skip_candidate(attempt_number, &provider, "", "channel_disabled", None);
                continue;
            }
            if self.request_type.as_deref() == Some("compaction")
                && self
                    .attempt_contexts
                    .values()
                    .any(|ctx| ctx.observation.provider == provider.name.as_ref())
            {
                self.skip_candidate(
                    attempt_number,
                    &provider,
                    "",
                    "compaction_already_visited",
                    None,
                );
                continue;
            }
            if !self.unknown_400.may_dispatch(provider.name.as_ref()) {
                self.skip_candidate(
                    attempt_number,
                    &provider,
                    "",
                    "retry_budget_route_excluded",
                    None,
                );
                continue;
            }
            let Some(original_model) = provider.models.get(&self.request_model).cloned() else {
                self.skip_candidate(attempt_number, &provider, "", "model_not_mapped", None);
                continue;
            };
            let (provider_key_raw, provider_rate) = match self
                .store
                .select_route_key(
                    &provider,
                    &original_model,
                    &self.endpoint,
                    &self.providers,
                    &self.api_key.token,
                    &self.request_model,
                )
                .await
            {
                ProviderKeySelection::Selected(key, rate) => (key, rate),
                selection => {
                    self.skip_candidate(
                        attempt_number,
                        &provider,
                        &original_model,
                        selection.skip_reason(),
                        Some(
                            if matches!(selection, ProviderKeySelection::NoProviderKey) {
                                502
                            } else {
                                429
                            },
                        ),
                    );
                    continue;
                }
            };
            let engine = provider.engine.to_ascii_lowercase();
            if engine != "gpt" && engine != "codex" {
                self.skip_candidate(
                    attempt_number,
                    &provider,
                    &original_model,
                    "unsupported_native_engine",
                    None,
                );
                continue;
            }
            let mut provider_key = provider_key_raw.clone();
            let mut codex_account_id = None;
            if engine == "codex" && provider_key_raw.contains(',') {
                let Ok(auth) = self
                    .codex_oauth
                    .resolve(
                        &provider_key_raw,
                        ResolvedAttemptPolicy::proxy(&self.context.snapshot, &provider).as_deref(),
                    )
                    .await
                else {
                    self.skip_candidate(
                        attempt_number,
                        &provider,
                        &original_model,
                        "codex_oauth_resolution_failed",
                        Some(401),
                    );
                    continue;
                };
                provider_key = auth.bearer;
                codex_account_id = auth.account_id;
            }
            let mut payload = self.base_payload.clone();
            if compile_payload(
                &mut payload,
                &provider,
                &self.request_model,
                &original_model,
                &engine,
                self.wants_compact,
            )
            .is_err()
            {
                self.skip_candidate(
                    attempt_number,
                    &provider,
                    &original_model,
                    "native_payload_invalid",
                    Some(400),
                );
                continue;
            }
            let repairs =
                if self.wants_compact || self.request_type.as_deref() == Some("compaction") {
                    Default::default()
                } else {
                    crate::providers::tool_schema::repair(
                        &mut payload,
                        &provider.preferences,
                        &self.context.snapshot.preferences,
                    )
                };
            let collect_stream = !self.stream
                && !self.wants_compact
                && crate::providers::stream_mode::stream_only(
                    &provider,
                    &self.request_model,
                    &original_model,
                );
            if collect_stream {
                payload["stream"] = Value::Bool(true);
            }
            let data = bytes::Bytes::from(payload.to_string());
            let body = match &self.input_ranges {
                Some(input) => input.render(data)?,
                None => data.into(),
            };
            let attempt_id = native_attempt_id(&self.request_id, attempt_number);
            let Ok(mut headers) = build_headers(
                &self.request_headers,
                &provider,
                &provider_key,
                &engine,
                self.stream || collect_stream,
                &self.request_id,
                &attempt_id,
            ) else {
                self.skip_candidate(
                    attempt_number,
                    &provider,
                    &original_model,
                    "native_headers_invalid",
                    Some(502),
                );
                continue;
            };
            if let Some(account_id) = codex_account_id {
                if HeaderValue::from_str(&account_id).is_err() {
                    self.skip_candidate(
                        attempt_number,
                        &provider,
                        &original_model,
                        "native_headers_invalid",
                        Some(502),
                    );
                    continue;
                }
                headers.insert("chatgpt-account-id".into(), account_id);
            }
            let policy = ResolvedAttemptPolicy::resolve(
                &self.context.snapshot,
                &provider,
                &self.context.facts,
                &original_model,
                &self.context.caller.role,
                "POST",
                self.context.facts.stream,
            );
            let url = normalize_upstream_url(&provider.base_url, &engine, self.wants_compact);
            if !reqwest::Url::parse(&url).is_ok_and(|url| matches!(url.scheme(), "http" | "https"))
            {
                self.skip_candidate(
                    attempt_number,
                    &provider,
                    &original_model,
                    "upstream_url_invalid",
                    Some(502),
                );
                continue;
            }
            if policy.proxy.as_deref().is_some_and(|proxy| {
                !proxy.trim().is_empty() && reqwest::Proxy::all(proxy).is_err()
            }) {
                self.skip_candidate(
                    attempt_number,
                    &provider,
                    &original_model,
                    "upstream_proxy_invalid",
                    Some(502),
                );
                continue;
            }
            let timeout = policy.timeouts;
            repairs.record(
                &self.request_id,
                &attempt_id,
                &provider.name,
                &self.request_model,
                &self.endpoint,
            );
            self.unknown_400
                .dispatch(provider.name.as_ref(), &self.request_id, &attempt_id);
            self.payload_413
                .dispatch(&provider.name, &self.request_id, &attempt_id);
            self.upstream_attempts = self.upstream_attempts.saturating_add(1);
            let observation = NativeAttemptObservation {
                provider_index,
                request_id: self.request_id.clone(),
                attempt_id: attempt_id.clone(),
                attempt_index: attempt_number.saturating_add(1),
                provider: provider.name.to_string(),
                request_model: self.request_model.clone(),
                actual_model: original_model.clone(),
                wire_model: payload
                    .get("model")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                stream: self.stream,
                snapshot_revision: self.snapshot.revision.to_string(),
                started_at: tokio::time::Instant::now(),
            };
            self.last_provider = Some(provider.clone());
            self.last_provider_key = Some(provider_key_raw.clone());
            self.last_original_model = Some(original_model.clone());
            self.last_attempt = Some(observation.clone());
            self.start_attempt(observation);
            return Ok(Some(Plan {
                passive: crate::observability::passive::Policy::new(
                    &self.endpoint,
                    self.stream,
                    self.request_type.as_deref() == Some("compaction"),
                    &self.request_headers,
                    &self.base_payload,
                    &payload,
                ),
                provider_rate,
                dispatch: self.arrival.map(|arrival| {
                    arrival.attempt(
                        MetricKey::new(
                            provider.name.as_ref(),
                            &self.request_model,
                            original_model.as_str(),
                            &self.endpoint,
                            self.stream,
                        ),
                        self.request_id.clone(),
                        attempt_id.clone(),
                        &self.api_key.token,
                    )
                }),
                attempt_id,
                url,
                headers,
                body,
                collect_stream,
                require_access_programs: self.require_access_programs(),
                compaction: self.request_type.as_deref() == Some("compaction"),
                proxy: policy.proxy,
                engine: engine.clone(),
                precommit_semantic_guard: Some(true),
                http1_only: policy.http1_only,
                commit_policy: policy.responses.commit_policy,
                normalize_custom_tool_call_ids: policy.responses.normalize_ids,
                retry_agent_task_unavailable: policy.responses.retry_agent_task_unavailable,
                connect_timeout_seconds: timeout.connect,
                write_timeout_seconds: timeout.write,
                pool_timeout_seconds: timeout.pool,
                first_byte_timeout_seconds: timeout.first_byte,
                idle_timeout_seconds: timeout.idle,
                total_timeout_seconds: timeout.total,
                provider_name: Some(provider.name.to_string()),
                provider_key: Some(provider_key_raw),
                original_model: Some(original_model),
                max_event_bytes: max_event_bytes(),
                max_precommit_items: if self.request_type.as_deref() == Some("compaction") {
                    crate::routing::attempt_policy::COMPACTION_ITEMS
                } else {
                    policy.responses.max_precommit_items
                },
                max_precommit_bytes: if self.request_type.as_deref() == Some("compaction") {
                    crate::routing::attempt_policy::COMPACTION_BYTES
                } else {
                    policy.responses.max_precommit_bytes
                },
            }));
        }
        Ok(None)
    }

    fn skip_candidate(
        &mut self,
        attempt_number: usize,
        provider: &Provider,
        original_model: &str,
        reason: &'static str,
        status: Option<u16>,
    ) {
        self.routing_skips = self.routing_skips.saturating_add(1);
        self.emit_routing_attempt(RoutingAttemptEvent {
            attempt_number,
            provider,
            original_model,
            outcome: "skipped",
            attempt_id: None,
            skip_reason: Some(reason),
            status,
        });
        if !self.has_attempt_failure {
            if let Some(status) = status {
                self.last_status = status;
                self.last_detail = reason.into();
            }
        }
    }

    pub async fn record_failure(&mut self, outcome: &Value) -> bool {
        let original_status = if crate::routing::payload_413::upstream_outcome(outcome) {
            413
        } else {
            outcome
                .get("status_code")
                .and_then(Value::as_u64)
                .unwrap_or(502)
                .min(u16::MAX as u64) as u16
        };
        let detail = outcome
            .get("detail")
            .or_else(|| outcome.get("body"))
            .and_then(Value::as_str)
            .unwrap_or("Responses upstream attempt failed");
        let policy = classify_provider_failure(
            original_status,
            detail,
            self.last_provider.as_deref(),
            &self.endpoint,
            self.auto_retry(),
            self.last_attempt
                .as_ref()
                .and_then(|attempt| attempt.wire_model.as_deref()),
        );
        let status = policy.status;
        self.last_status = status;
        self.last_detail = detail.chars().take(4096).collect();
        self.last_provider_model_unavailable = policy.provider_model_unavailable;
        self.has_attempt_failure = true;
        self.last_failure_origin = failure_origin(outcome).to_owned();
        let upstream_status = outcome_status_from(outcome, "upstream_status_code", original_status);
        self.emit_upstream_attempt(
            outcome,
            upstream_status,
            false,
            policy.provider_model_unavailable,
        );
        self.record_current_channel(false, outcome);
        if let (Some(provider), Some(original_model)) =
            (self.last_provider.clone(), self.last_original_model.clone())
        {
            let attempt = self.last_attempt.clone();
            self.emit_routing_attempt(RoutingAttemptEvent {
                attempt_number: attempt
                    .as_ref()
                    .map(|attempt| attempt.attempt_index.saturating_sub(1))
                    .unwrap_or_else(|| self.cursor.ordinal.saturating_sub(1)),
                provider: &provider,
                original_model: &original_model,
                outcome: "failed",
                attempt_id: attempt.as_ref().map(|attempt| attempt.attempt_id.as_str()),
                skip_reason: None,
                status: Some(status),
            });
        }
        if !policy.request_scoped {
            if let (Some(provider), Some(key), Some(original_model)) = (
                self.last_provider.as_ref(),
                self.last_provider_key.as_deref(),
                self.last_original_model.as_deref(),
            ) {
                if self
                    .store
                    .cool_failed_route(FailedRoute {
                        endpoint: &self.endpoint,
                        provider,
                        key,
                        original_model,
                        has_alternative: if self.context.route.preferred_count > 0 {
                            self.context.route.has_distinct_provider(provider)
                        } else {
                            self.providers.len() > 1
                        },
                        status,
                        detail,
                        provider_model_unavailable: policy.provider_model_unavailable,
                        reason: outcome["failure_reason"].as_str().unwrap_or_else(|| {
                            crate::routing::health::semantic_reason(
                                &outcome["payload"],
                                status,
                                detail,
                                "",
                            )
                        }),
                        attempt_id: self
                            .last_attempt
                            .as_ref()
                            .map(|a| a.attempt_id.as_str())
                            .unwrap_or_default(),
                    })
                    .await
                    && policy.retryable
                    && !self.payload_413.active()
                    && !self.wants_compact
                {
                    self.cursor.prefer_sibling(&self.providers, provider);
                }
            }
        }
        policy.retryable && self.has_attempts_remaining()
    }

    pub async fn record_success(&self) {
        if let (Some(provider), Some(original_model)) = (
            self.last_provider.as_ref(),
            self.last_original_model.as_deref(),
        ) {
            self.store
                .reset_route_failure(provider, original_model)
                .await;
        }
    }

    pub async fn complete_native(&mut self, outcome: &Value) {
        let kind = outcome
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let accepted = matches!(kind, "completed" | "incomplete");
        let success = kind == "completed";
        let status = outcome_status(outcome, if accepted { 200 } else { 502 });
        if outcome["failure_reason"] == super::RETRYABLE_INCOMPLETE
            || matches!(
                kind,
                "semantic_failure" | "semantic_error" | "protocol_error" | "transport_error"
            )
        {
            // Apply the normal failure accounting and cooldown policy, but
            // never dispatch a retry after output has been committed.
            let _ = self.record_failure(outcome).await;
            self.emit_final_event(self.last_status, kind, outcome);
            return;
        }
        let upstream_status = outcome_status_from(outcome, "upstream_status_code", status);
        // This is a statistics change: an incomplete stream remains terminal
        // and keeps the existing retry/cooldown policy and response bytes.
        if accepted {
            self.record_success().await;
        } else {
            self.has_attempt_failure = true;
            self.last_failure_origin = failure_origin(outcome).to_owned();
        }
        self.emit_upstream_attempt(outcome, upstream_status, success, false);
        self.record_current_channel(success, outcome);
        if let (Some(provider), Some(original_model)) =
            (self.last_provider.clone(), self.last_original_model.clone())
        {
            let attempt = self.last_attempt.clone();
            self.emit_routing_attempt(RoutingAttemptEvent {
                attempt_number: attempt
                    .as_ref()
                    .map(|attempt| attempt.attempt_index.saturating_sub(1))
                    .unwrap_or_else(|| self.cursor.ordinal.saturating_sub(1)),
                provider: &provider,
                original_model: &original_model,
                outcome: if success {
                    "succeeded"
                } else {
                    "completed_with_error"
                },
                attempt_id: attempt.as_ref().map(|attempt| attempt.attempt_id.as_str()),
                skip_reason: None,
                status: Some(status),
            });
        }
        self.emit_final_event(status, kind, outcome);
    }

    // A heartbeat is not a commit. Keep replay material until the gateway
    // cannot retry, then retain only the exact wire needed for verification.
    pub(super) fn release_retry_input(&mut self, plan: &mut Plan) {
        self.base_payload = Value::Null;
        self.input_ranges = None;
        self.pending_history_repair = None;
        if plan.compaction
            || self.request_headers.contains_key(TARGET_PROVIDER_HEADER)
            || plan.body.len() > crate::observability::token_verification::MAX_BODY_BYTES
            || self
                .snapshot
                .routing
                .token_verification_key(&self.api_key.token, &self.request_model)
                .is_none()
            || self.persistence.fact_writer().is_none()
        {
            plan.body = Default::default();
            self.memory_reservation = None;
        }
    }

    pub(crate) fn verify_input_tokens(&self, plan: &mut Plan, outcome: &Value) {
        if self.endpoint != "/v1/responses"
            || self.request_type.as_deref() == Some("compaction")
            || plan.compaction
            || outcome["kind"] != "completed"
            || self.request_headers.contains_key(TARGET_PROVIDER_HEADER)
        {
            return;
        }
        let Some(key) = self
            .snapshot
            .routing
            .token_verification_key(&self.api_key.token, &self.request_model)
        else {
            return;
        };
        let Some(reported) =
            crate::observability::usage::FactUsage::from_usage(outcome.get("usage"))
                .input
                .filter(|n| *n > 0)
        else {
            return;
        };
        let (Some(writer), Some(attempt)) =
            (self.persistence.fact_writer(), self.last_attempt.as_ref())
        else {
            return;
        };
        if attempt.attempt_id != plan.attempt_id {
            return;
        }
        let fact = crate::observability::token_verification::fact(
            &MetricKey::new(
                &attempt.provider,
                &self.request_model,
                &attempt.actual_model,
                &self.endpoint,
                self.stream,
            ),
            &self.api_key.token,
            &self.request_id,
            &plan.attempt_id,
        );
        crate::observability::token_verification::submit(
            writer,
            key,
            std::mem::take(&mut plan.body),
            fact,
            reported,
        );
    }

    pub fn emit_final_response(&mut self, status: u16, kind: &str) {
        self.emit_final_event(status, kind, &Value::Null);
    }

    pub fn emit_internal_failure(&mut self, status: u16, kind: &str, detail: &str) {
        self.last_status = status;
        self.last_detail = detail.chars().take(4096).collect();
        self.has_attempt_failure = true;
        self.last_failure_origin = "ember_native".into();
        self.emit_final_event(status, kind, &json!({"detail": detail}));
    }

    pub fn final_message(&mut self) -> Value {
        let status = if self.last_status == 0 {
            502
        } else {
            self.last_status
        };
        self.emit_final_response(status, "failed_before_commit");
        json!({
            "kind": "final",
            "status_code": status,
        })
    }

    pub(crate) fn emit_routing_attempt(&mut self, event: RoutingAttemptEvent<'_>) {
        let status = event.status.unwrap_or_default();
        if event.outcome == "skipped" {
            // No upstream attempt was started for a skipped candidate.
            crate::observability::metrics::global().skip(&MetricKey::new(
                &event.provider.name,
                &self.request_model,
                event.original_model,
                &self.endpoint,
                self.stream,
            ));
        }
        if self.routing_ledger.len() < 64 {
            self.routing_ledger.push(json!({
                "attempt_id": event.attempt_id,
                "attempt_index": event.attempt_number.saturating_add(1),
                "provider": event.provider.name.to_string(),
                "actual_model": event.original_model,
                "outcome": event.outcome,
                "status_code": event.status,
                "skip_reason": event.skip_reason,
            }));
        }
        crate::observability::request_trace::log(json!({
            "kind": "log",
            "fugue_table": "app_events",
            "event": "routing_attempt",
            "event_type": "routing_attempt",
            "severity": event_severity(status, event.outcome),
            "source": "uni-api-ember",
            "message": "uni-api-ember native routing attempt",
            "request_id": self.request_id,
            "trace_id": self.request_id,
            "path": "/v1/responses",
            "path_template": "/v1/responses",
            "route": "POST /v1/responses",
            "method": "POST",
            "model": self.request_model,
            "provider": event.provider.name.to_string(),
            "channel": event.provider.name.to_string(),
            "role": self.api_key.role.as_ref(),
            "actual_model": event.original_model,
            "attempt_id": event.attempt_id,
            "attempt_index": event.attempt_number.saturating_add(1),
            "attempt_outcome": event.outcome,
            "attempt_status_code": if status == 0 { None } else { Some(status) },
            "skip_reason": event.skip_reason,
            "streaming": self.stream,
            "snapshot_revision": self.snapshot.revision.to_string(),
            "rust_responses_data_plane": true,
        }));
    }

    pub(crate) fn emit_upstream_attempt(
        &mut self,
        outcome: &Value,
        status: u16,
        success: bool,
        provider_model_unavailable: bool,
    ) {
        let Some(attempt) = self.last_attempt.clone() else {
            return;
        };
        let detail = outcome
            .get("detail")
            .or_else(|| outcome.get("body"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        let error_sha256 = (!detail.is_empty()).then(|| sha256_hex(detail));
        let duration_ms = attempt
            .started_at
            .elapsed()
            .as_millis()
            .min(u128::from(u64::MAX)) as u64;
        if let Some(live) = self.take_live_attempt(&attempt.attempt_id) {
            live.finish(
                if success { "success" } else { "failed" },
                Some(duration_ms as f64),
                outcome.get("first_output_ms").and_then(Value::as_f64),
            );
        }
        crate::observability::metrics::global().response_timings(
            &attempt.provider,
            &attempt.request_model,
            &attempt.actual_model,
            &self.endpoint,
            attempt.stream,
            outcome.get("response_created_ms").and_then(Value::as_f64),
            outcome.get("first_text_ms").and_then(Value::as_f64),
        );
        self.upstream_duration_ms = self.upstream_duration_ms.saturating_add(duration_ms);
        let attempt_outcome = outcome
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or(if success { "completed" } else { "failed" });
        if self.upstream_ledger.len() < 64 {
            self.upstream_ledger.push(json!({
                "attempt_id": attempt.attempt_id,
                "attempt_index": attempt.attempt_index,
                "provider": attempt.provider,
                "actual_model": attempt.actual_model,
            "downstream_stream": attempt.stream,
            "upstream_stream": outcome.get("upstream_stream").and_then(Value::as_bool).unwrap_or(attempt.stream),
                "status_code": status,
                "success": success,
                "outcome": attempt_outcome,
                "provider_model_unavailable": provider_model_unavailable,
                "error_sha256": error_sha256,
                "duration_ms": duration_ms,
                "transport_timing": outcome.get("transport_timing"),
                "response_created_ms": outcome.get("response_created_ms"),
                "first_text_ms": outcome.get("first_text_ms"),
            }));
        }
        crate::observability::request_trace::log(json!({
            "kind": "log",
            "fugue_table": "app_events",
            "event": "upstream_attempt",
            "event_type": "upstream_attempt",
            "severity": event_severity(status, if success { "succeeded" } else { "failed" }),
            "source": "uni-api-ember",
            "message": "uni-api-ember native upstream attempt",
            "request_id": attempt.request_id,
            "trace_id": attempt.request_id,
            "path": "/v1/responses",
            "path_template": "/v1/responses",
            "route": "POST /v1/responses",
            "method": "POST",
            "model": attempt.request_model,
            "provider": attempt.provider,
            "channel": attempt.provider,
            "role": self.api_key.role.as_ref(),
            "actual_model": attempt.actual_model,
            "attempt_id": attempt.attempt_id,
            "attempt_index": attempt.attempt_index,
            "attempt_status_code": status,
            "attempt_status_class": status_class(status),
            "semantic_status_code": outcome.get("status_code").and_then(Value::as_u64),
            "attempt_success": success,
            "attempt_outcome": attempt_outcome,
            "failure_reason": if success { None } else { metric_failure_reason(attempt_outcome, outcome) },
            "provider_model_unavailable": provider_model_unavailable,
            "status_origin": failure_origin(outcome),
            "error_sha256": error_sha256,
            "duration_ms": duration_ms,
            "transport_timing": outcome.get("transport_timing"),
            "response_created_ms": outcome.get("response_created_ms"),
            "first_text_ms": outcome.get("first_text_ms"),
            "downstream_stream": attempt.stream,
            "upstream_stream": outcome.get("upstream_stream").and_then(Value::as_bool).unwrap_or(attempt.stream),
            "streaming": attempt.stream,
            "snapshot_revision": attempt.snapshot_revision,
            "rust_responses_data_plane": true,
        }));
    }

    pub(crate) fn emit_final_event(&mut self, status: u16, kind: &str, outcome: &Value) {
        let final_facts = crate::observability::outcome::FinalFacts::native(
            outcome,
            status,
            self.endpoint == "/v1/responses",
        );
        if self.final_emitted {
            return;
        }
        self.final_emitted = true;
        let elapsed_ms = self
            .started_at
            .elapsed()
            .as_millis()
            .min(u128::from(u64::MAX)) as u64;
        let success = kind == "completed";
        let detail = if success {
            ""
        } else {
            outcome
                .get("detail")
                .or_else(|| outcome.get("body"))
                .and_then(Value::as_str)
                .unwrap_or(&self.last_detail)
        };
        let final_provider = self
            .last_attempt
            .as_ref()
            .map(|attempt| attempt.provider.as_str());
        let final_actual_model = self
            .last_attempt
            .as_ref()
            .map(|attempt| attempt.actual_model.as_str());
        let status_origin = if success {
            "upstream_success"
        } else if kind == "incomplete" {
            "upstream_incomplete"
        } else if self.last_failure_origin.is_empty() {
            "native_route_selection"
        } else {
            self.last_failure_origin.as_str()
        };
        let summary = json!({
            "final_facts": final_facts,
            "request_kind": "responses",
            "downstream_stream": self.stream,
            "upstream_stream": outcome.get("upstream_stream").and_then(Value::as_bool)
                .or_else(|| self.upstream_ledger.last().and_then(|v| v["upstream_stream"].as_bool())).unwrap_or(self.stream),
            "terminal_kind": kind,
            "downstream_terminal_type": outcome.get("downstream_terminal_type"),
            "incomplete_reason": outcome.get("incomplete_reason"),
            "model": self.request_model,
            "provider": final_provider,
            "channel": final_provider,
            "role": self.api_key.role.as_ref(),
            "actual_model": final_actual_model,
            "stream": self.stream,
            "status_code": status,
            "status_class": status_class(status),
            "status_origin": status_origin,
            "error_type": (!success || status >= 400).then_some(kind),
            "routing_attempt_count": self.routing_attempts,
            "routing_skip_count": self.routing_skips,
            "upstream_attempt_count": self.upstream_attempts,
            "unknown_400_retry_used": self.unknown_400.used(),
            "hedging": {
                "enabled": self.hedging.enabled,
                "max_inflight_attempts": self.hedging.max_inflight_attempts,
                "winner_policy": "first_valid_success",
                "trigger_count": self.hedge_trigger_count,
                "cancelled_attempt_count": self.hedge_cancelled_attempt_count,
            },
            "upstream_duration_ms": self.upstream_duration_ms,
            "routing_attempts": self.routing_ledger,
            "upstream_attempts": self.upstream_ledger,
            "routing_attempts_omitted_count": self.routing_attempts.saturating_sub(self.routing_ledger.len()),
            "upstream_attempts_omitted_count": self.upstream_attempts.saturating_sub(self.upstream_ledger.len()),
            "last_failure_origin": self.last_failure_origin,
            "snapshot_revision": self.snapshot.revision.to_string(),
            "route_group_id": self.snapshot.routing.group_id(&self.api_key.token, &self.request_model),
            "routing_revision": self.snapshot.routing.revision(),
            "rust_responses_data_plane": true,
        });
        let (prompt_tokens, completion_tokens, total_tokens) = usage_tokens(outcome);
        let (prompt_price, completion_price) =
            model_prices(&self.snapshot.preferences, &self.request_model);
        self.persistence.record_request(RequestStat {
            request_type: self.context.facts.log_request_type(),
            requested_service_tier: self.context.facts.log_service_tier(),
            terminal_kind: Some(final_facts.terminal.label().to_owned()),
            failure_reason: if self.upstream_attempts == 0 && !success {
                Some(self.store.exhausted_reason(false, status).into())
            } else {
                metric_failure_reason(kind, outcome)
            },
            response_completed: final_facts.response_completed,
            fact_usage: crate::observability::usage::FactUsage::from_usage(outcome.get("usage")),
            stream: self.stream,
            upstream_model: final_actual_model.unwrap_or_default().to_owned(),
            status,
            first_output_ms: outcome.get("first_output_ms").and_then(Value::as_f64),
            response_created_ms: outcome.get("response_created_ms").and_then(Value::as_f64),
            first_text_ms: outcome.get("first_text_ms").and_then(Value::as_f64),
            request_id: self.request_id.clone(),
            trace_id: trace_id(&self.request_headers, &self.request_id),
            endpoint: self.endpoint.clone(),
            client_ip: client_ip(&self.request_headers),
            process_time: elapsed_ms as f64 / 1000.0,
            first_response_time: 0.0,
            provider: final_provider.unwrap_or_default().to_owned(),
            model: self.request_model.clone(),
            api_key: self.api_key.token.to_string(),
            is_flagged: !success || status >= 400,
            text: if success {
                String::new()
            } else {
                crate::transport::upstream_error::PublicError::new(
                    axum::http::StatusCode::from_u16(status)
                        .unwrap_or(axum::http::StatusCode::BAD_GATEWAY),
                )
                .message()
                .into()
            },
            prompt_tokens,
            completion_tokens,
            total_tokens,
            prompt_price,
            completion_price,
            timing_spans: summary.to_string(),
        });
        eprintln!(
            "{}",
            json!({
                "kind": "log",
                "fugue_table": "request_facts",
                "event": "request_summary",
                "event_type": "request_summary",
                "severity": event_severity(status, kind),
                "source": "uni-api-ember",
                "message": "uni-api-ember native Responses request finished",
                "request_id": self.request_id,
                "trace_id": self.request_id,
                "path": "/v1/responses",
                "path_template": "/v1/responses",
                "route": "POST /v1/responses",
                "route_id": "POST /v1/responses",
                "method": "POST",
                "model": self.request_model,
                "provider": final_provider,
                "channel": final_provider,
                "role": self.api_key.role.as_ref(),
                "actual_model": final_actual_model,
                "status_code": status,
                "status_class": status_class(status),
                "duration_ms": elapsed_ms,
                "upstream_ms": self.upstream_duration_ms,
                "bytes_in": self.request_body_bytes,
                "disk_input_bytes": self.disk_input_bytes,
                "bytes_out": outcome.get("downstream_bytes").and_then(Value::as_u64).unwrap_or(0),
                "streaming": self.stream,
                "error_type": (!success || status >= 400).then_some(kind),
                "status_origin": status_origin,
                "error_sha256": terminal_error_sha256(success, detail),
                "summary_json": summary.to_string(),
                "rust_responses_data_plane": true,
            })
        );
    }

    pub(crate) fn auto_retry(&self) -> bool {
        RetryPolicy::from_value(self.api_key.preferences.get("AUTO_RETRY")).enabled()
    }

    pub(crate) fn record_current_channel(&self, success: bool, outcome: &Value) {
        let (Some(provider), Some(provider_key)) =
            (self.last_provider.as_ref(), self.last_provider_key.as_ref())
        else {
            return;
        };
        let final_facts = crate::observability::outcome::FinalFacts::native(
            outcome,
            outcome_status(outcome, 502),
            self.endpoint == "/v1/responses",
        );
        self.persistence.record_channel(ChannelStat {
            failure_reason: metric_failure_reason(
                outcome
                    .get("kind")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown"),
                outcome,
            ),
            terminal_kind: Some(final_facts.terminal.label().to_owned()),
            response_completed: final_facts.response_completed,
            transport_timing: outcome
                .get("transport_timing")
                .cloned()
                .and_then(|value| serde_json::from_value(value).ok()),
            duration_ms: self
                .last_attempt
                .as_ref()
                .map(|a| a.started_at.elapsed().as_secs_f64() * 1000.0),
            first_output_ms: outcome.get("first_output_ms").and_then(Value::as_f64),
            response_created_ms: outcome.get("response_created_ms").and_then(Value::as_f64),
            first_text_ms: outcome.get("first_text_ms").and_then(Value::as_f64),
            status: Some(outcome_status(outcome, 502)),
            fact_usage: crate::observability::usage::FactUsage::from_usage(outcome.get("usage")),
            request_id: self.request_id.clone(),
            attempt_id: self
                .last_attempt
                .as_ref()
                .map(|attempt| attempt.attempt_id.clone())
                .unwrap_or_default(),
            provider: provider.name.to_string(),
            model: self.request_model.clone(),
            upstream_model: self.last_original_model.clone().unwrap_or_default(),
            api_key: self.api_key.token.to_string(),
            provider_api_key: provider_key.clone(),
            success,
            endpoint: self.endpoint.clone(),
            stream: self.stream,
        });
    }
}

pub(crate) fn usage_tokens(outcome: &Value) -> (i64, i64, i64) {
    let usage = outcome.get("usage").filter(|value| value.is_object());
    let read = |names: &[&str]| {
        names
            .iter()
            .find_map(|name| {
                usage
                    .and_then(|value| value.get(*name))
                    .and_then(Value::as_i64)
            })
            .unwrap_or_default()
    };
    let prompt = read(&["input_tokens", "prompt_tokens"]);
    let completion = read(&["output_tokens", "completion_tokens"]);
    let total = read(&["total_tokens"]);
    (
        prompt,
        completion,
        total.max(prompt.saturating_add(completion)),
    )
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

pub(crate) use crate::providers::responses::{
    build_headers, compile_payload, normalize_upstream_url, provider_stream_override,
};

pub(crate) fn outcome_status(outcome: &Value, fallback: u16) -> u16 {
    outcome_status_from(
        outcome,
        "status_code",
        outcome_status_from(outcome, "upstream_status_code", fallback),
    )
}

pub(crate) fn outcome_status_from(outcome: &Value, key: &str, fallback: u16) -> u16 {
    outcome
        .get(key)
        .and_then(Value::as_u64)
        .filter(|status| *status > 0)
        .unwrap_or(u64::from(fallback))
        .min(u64::from(u16::MAX)) as u16
}

pub(crate) fn metric_failure_reason(kind: &str, outcome: &Value) -> Option<String> {
    if let Some(
        reason @ ("compaction_invalid_output"
        | "compaction_stream_failed"
        | "compaction_unsupported"
        | "empty_output"
        | super::RETRYABLE_INCOMPLETE
        | super::EMPTY_ACCESS_PROGRAMS
        | super::PRECOMMIT_RESOURCE
        | super::PRECOMMIT_BYTE_LIMIT
        | super::PRECOMMIT_ITEM_LIMIT
        | crate::routing::health::LOCAL_BODY_LIMIT
        | crate::routing::health::LOCAL_COLLECT_LIMIT
        | "gateway_prepare_failed"
        | "invalid_responses_body"),
    ) = outcome["failure_reason"].as_str()
    {
        return Some(reason.to_owned());
    }
    let reason = match kind {
        "completed" => return None,
        "incomplete" => match outcome.get("incomplete_reason").and_then(Value::as_str) {
            Some("max_output_tokens") => "responses_max_output_tokens",
            Some("content_filter") => "responses_content_filter",
            _ => "responses_incomplete",
        },
        "protocol_error" => {
            let detail = outcome
                .get("detail")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if detail.contains("without a terminal") || detail.contains("before a terminal") {
                "missing_response_completed"
            } else {
                "protocol_error"
            }
        }
        "transport_error" => "transport_error",
        "semantic_failure" | "semantic_error" => "upstream_response_failed",
        "http_error" => {
            let status = outcome_status(outcome, 0);
            return Some(if (400..=599).contains(&status) {
                format!("upstream_http_{status}")
            } else {
                "upstream_http_error".into()
            });
        }
        "downstream_disconnected" => "downstream_disconnected",
        "native_route_exhausted" | "failed_before_commit" => "no_successful_channel",
        _ => "other",
    };
    Some(reason.to_owned())
}

pub(crate) fn failure_origin(outcome: &Value) -> &'static str {
    match outcome.get("kind").and_then(Value::as_str) {
        Some("http_error") => "upstream_http",
        Some("transport_error") => "ember_transport",
        Some("protocol_error") => "ember_protocol",
        Some("semantic_failure" | "semantic_error") => "upstream_semantic",
        Some("downstream_disconnected") => "downstream_client",
        Some("incomplete") => "upstream_incomplete",
        Some("completed") => "upstream_success",
        _ => "ember_native",
    }
}

pub(crate) fn native_rejection_origin(reason: &str) -> &'static str {
    match reason {
        "native_global_rate_limit" => "native_global_rate_limit",
        "native_client_rate_limit" => "native_client_rate_limit",
        "no_matching_provider" => "native_route_selection",
        "invalid_api_key" => "native_authentication",
        _ => "native_request_validation",
    }
}

pub(crate) fn status_class(status: u16) -> &'static str {
    match status {
        100..=199 => "1xx",
        200..=299 => "2xx",
        300..=399 => "3xx",
        400..=499 => "4xx",
        500..=599 => "5xx",
        _ => "unknown",
    }
}

pub(crate) fn event_severity(status: u16, outcome: &str) -> &'static str {
    if status >= 500 {
        "error"
    } else if status >= 400 || matches!(outcome, "skipped" | "failed" | "completed_with_error") {
        "warning"
    } else {
        "info"
    }
}

pub(crate) fn sha256_hex(value: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(value.as_bytes());
    format!("{:x}", hasher.finalize())
}

pub(crate) fn terminal_error_sha256(success: bool, detail: &str) -> Option<String> {
    (!success && !detail.is_empty()).then(|| sha256_hex(detail))
}

pub(crate) fn native_attempt_id(request_id: &str, attempt: usize) -> String {
    format!("{request_id}-r{}", attempt + 1)
}

#[cfg(test)]
mod tests;
