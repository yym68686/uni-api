use crate::config::snapshot::ApiKey;
use crate::config::snapshot::Provider;
use crate::config::snapshot::Snapshot;
use crate::routing::access::extract_api_key;
use crate::routing::filters::provider_accepts_body;
use crate::routing::filters::provider_accepts_endpoint;
use crate::routing::filters::provider_accepts_request_rules;
use crate::routing::filters::provider_accepts_request_type;
use crate::routing::service_tier::{self, Tier};
use crate::routing::types::ResolvedRoute;
use crate::routing::types::RouteResolutionError;
use crate::runtime::scheduling::parse_rate_limits;
use crate::runtime::scheduling::tpr_exceeded;
use crate::runtime::state::GatewayRuntime;
use crate::storage::database::Persistence;
use crate::upstream::hedging::parse_hedging;
use crate::upstream::hedging::HedgingConfig;
use axum::http::{HeaderMap, StatusCode};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub(crate) static SCHEDULING_NONCE: AtomicU64 = AtomicU64::new(1);

impl GatewayRuntime {
    pub(crate) async fn resolve_route(
        &self,
        persistence: &Persistence,
        headers: &HeaderMap,
        facts: crate::routing::context::RequestFacts,
        admit_rate: bool,
    ) -> Result<Arc<crate::routing::context::RequestContext>, RouteResolutionError> {
        let mut matched = 0;
        let result = self
            .plan_route(persistence, headers, &facts, admit_rate, &mut matched)
            .await;
        if let (Err(error), Some(req)) = (&result, &self.health_request) {
            if admit_rate && !self.is_diagnostic() {
                if let Some(reason) = error.route_failure(matched) {
                    let key = extract_api_key(headers).unwrap_or_default();
                    let duration = req.started.elapsed().as_secs_f64();
                    crate::observability::request_trace::emit(json!({
                        "request_id":req.id,"trace_id":req.trace,"stage":"route_rejected",
                        "status":error.status.as_u16(),"endpoint":facts.endpoint,"model":facts.model,
                        "duration_ms":duration*1000.,"trace_detail":{"error_code":reason,
                        "matched_channels":matched,"dispatch_count":0,"status_origin":"gateway_routing"}
                    }));
                    // No attempt, billing, upstream model or usage is inferred.
                    if let Some(writer) = persistence.fact_writer() {
                        let mut event = crate::storage::facts::request_event(
                            &crate::storage::database::RequestStat {
                                request_id: req.id.clone(),
                                trace_id: req.trace.clone(),
                                endpoint: facts.endpoint.clone(),
                                model: facts.model.clone(),
                                stream: facts.stream,
                                api_key: key,
                                process_time: duration,
                                request_type: facts.log_request_type(),
                                requested_service_tier: facts.log_service_tier(),
                                is_flagged: true,
                                status: error.status.as_u16(),
                                failure_reason: Some(reason.into()),
                                ..Default::default()
                            },
                        );
                        event["provider"] = Value::Null;
                        event["upstream_model"] = Value::Null;
                        writer.enqueue(event);
                    }
                }
            }
        }
        result
    }

    async fn plan_route(
        &self,
        persistence: &Persistence,
        headers: &HeaderMap,
        facts: &crate::routing::context::RequestFacts,
        admit_rate: bool,
        matched: &mut usize,
    ) -> Result<Arc<crate::routing::context::RequestContext>, RouteResolutionError> {
        use crate::routing::context::{AdmissionReceipt, RequestContext};
        let reject = |status, message: &str| RouteResolutionError {
            status,
            message: message.into(),
        };
        let snapshot = self.snapshot().await.ok_or_else(|| {
            reject(
                StatusCode::SERVICE_UNAVAILABLE,
                "Runtime configuration is not ready",
            )
        })?;
        let token = extract_api_key(headers)
            .ok_or_else(|| reject(StatusCode::FORBIDDEN, "Invalid or missing API Key"))?;
        let api_key = snapshot
            .caller(&token)
            .cloned()
            .ok_or_else(|| reject(StatusCode::FORBIDDEN, "Invalid or missing API Key"))?;
        if !api_key.native_supported {
            return Err(reject(
                StatusCode::SERVICE_UNAVAILABLE,
                "API key contains an unsupported model rule",
            ));
        }
        self.ensure_paid_balance(persistence, &api_key).await?;
        let global_rules = parse_rate_limits(snapshot.preferences.get("rate_limit"), None)
            .ok_or_else(|| {
                reject(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Invalid global rate-limit configuration",
                )
            })?;
        let client_rules =
            parse_rate_limits(api_key.preferences.get("rate_limit"), Some(&facts.model))
                .ok_or_else(|| {
                    reject(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "Invalid client rate-limit configuration",
                    )
                })?;
        let estimated_tokens = (facts.body_bytes / 4).max(1) as usize;
        if tpr_exceeded(&client_rules, estimated_tokens) {
            return Err(reject(
                StatusCode::TOO_MANY_REQUESTS,
                "Tokens per request limit exceeded",
            ));
        }
        let mut buckets = vec![
            ("__global__".to_owned(), global_rules),
            (format!("client:{}", api_key.token), client_rules),
        ];
        if admit_rate {
            for child in nested_keys_for_model(&snapshot, &api_key, &facts.model) {
                let rules =
                    parse_rate_limits(child.preferences.get("rate_limit"), Some(&facts.model))
                        .ok_or_else(|| {
                            reject(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                "Invalid nested API-key rate-limit configuration",
                            )
                        })?;
                if tpr_exceeded(&rules, estimated_tokens) {
                    return Err(reject(
                        StatusCode::TOO_MANY_REQUESTS,
                        "Nested API-key rate limit exceeded",
                    ));
                }
                buckets.push((format!("client:{}", child.token), rules));
            }
            if !self.admit_rate_batch(&buckets).await {
                return Err(reject(StatusCode::TOO_MANY_REQUESTS, "Too many requests"));
            }
        }
        let route_key = diagnostic_key(&snapshot, &api_key, headers, &facts.endpoint)?;
        let providers = matching_providers(
            &snapshot,
            &route_key,
            &facts.model,
            facts.body_bytes,
            facts.request_type,
            facts.reasoning_effort.as_deref(),
            &facts.endpoint,
        )
        .map_err(|_| {
            reject(
                StatusCode::NOT_IMPLEMENTED,
                "Nested runtime provider is not available",
            )
        })?;
        *matched = providers.len();
        let mut providers = providers;
        if facts.audio && !providers.is_empty() {
            let controls = self.channel_controls.read().await;
            providers.retain(|p| {
                crate::routing::filters::capability_enabled(p, crate::routing::filters::ALLOW_AUDIO)
                    && !controls.audio_denied(&snapshot, p, &facts.model)
            });
            if providers.is_empty() {
                return Err(reject(
                    StatusCode::BAD_REQUEST,
                    "No available channel supports audio for this request (input_audio).",
                ));
            }
        }
        let persistent = providers
            .iter()
            .any(|provider| service_tier::persistent_request(facts, provider));
        let requested_tier = facts.requested_service_tier.and_then(Tier::from_wire);
        let mut providers: Vec<_> = providers
            .into_iter()
            .filter(|provider| {
                crate::routing::filters::provider_accepts_capabilities(provider, facts, persistent)
                    && crate::routing::filters::provider_accepts_requested_tier(
                        provider,
                        facts.request_type,
                        facts.requested_service_tier,
                    )
                    && (!crate::routing::filters::accelerated_only(provider)
                        || requested_tier
                            .is_some_and(|tier| !service_tier::disabled(provider, tier)))
            })
            .collect();
        if providers.is_empty() {
            return Err(RouteResolutionError {
                status: StatusCode::NOT_FOUND,
                message: if crate::protocols::interactions::is_route(&facts.endpoint) {
                    format!(
                        "No available channel for model {} on /v1/interactions",
                        facts.model
                    )
                } else {
                    format!("No available providers at the moment: {}", facts.model)
                },
            });
        }
        if facts.media != crate::protocols::responses::media::Media::None
            && facts.request_type != Some("compaction")
        {
            providers.retain(|provider| facts.media.accepts(provider, &facts.model));
            if providers.is_empty() {
                return Err(reject(
                    StatusCode::BAD_REQUEST,
                    if facts.media == crate::protocols::responses::media::Media::Stored {
                        "No stateful Responses route for media. Send full input history without previous_response_id or conversation, with store=false and reasoning.encrypted_content in include."
                    } else {
                        "No compatible route for this media. Video, audio references and tool audio require native Responses. Chat accepts inline WAV or MP3 in user messages."
                    },
                ));
            }
        }
        if matches!(
            facts.endpoint.as_str(),
            "/v1/responses" | "/v1/chat/completions"
        ) {
            if let Some(effort) = facts
                .reasoning_effort
                .as_deref()
                .filter(|v| !v.eq_ignore_ascii_case("none"))
            {
                providers.retain(|provider| {
                    let preset = provider.models.get(&facts.model).and_then(|model| {
                        crate::providers::gemini_effort::route(provider, model)
                            .map(|(preset, _)| preset)
                    });
                    preset.is_none_or(|preset| preset.level(effort).is_some())
                });
                if providers.is_empty() {
                    return Err(reject(
                        StatusCode::BAD_REQUEST,
                        &format!("{} does not support reasoning effort {effort}", facts.model),
                    ));
                }
            }
        }
        if persistent
            && !headers.contains_key(TARGET_PROVIDER_HEADER)
            && snapshot
                .preferences
                .get(service_tier::PERSISTENT_SWITCH)
                .and_then(Value::as_bool)
                == Some(true)
        {
            let now = crate::runtime::clock::unix_seconds();
            providers = providers
                .into_iter()
                .filter_map(|provider| {
                    service_tier::restrict_persistent(&snapshot, provider, &facts.model, now)
                })
                .collect();
            if providers.is_empty() {
                return Err(reject(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "No verified route for Persistent reasoning is available",
                ));
            }
        }
        let tier = facts
            .service_tier
            .filter(|_| !headers.contains_key(TARGET_PROVIDER_HEADER));
        let prefer_verified = tier.is_some() && crate::routing::service_tier::enabled(&snapshot);
        let providers = if let Some(tier) = tier {
            if prefer_verified {
                providers
                    .into_iter()
                    .map(crate::routing::service_tier::standard)
                    .collect()
            } else {
                // Preserve explicit opt-out of verified routing for existing
                // configurations, including individual channel tier opt-outs.
                providers
                    .into_iter()
                    .filter(|p| !crate::routing::service_tier::disabled(p, tier))
                    .collect()
            }
        } else {
            providers
        };
        let key_id = crate::routing::catalog::key_id(&api_key.token);
        let grouped = !headers.contains_key(TARGET_PROVIDER_HEADER)
            && snapshot.routing.explicit(&key_id, &facts.model);
        let providers = if grouped {
            providers
                .into_iter()
                .filter(|provider| {
                    !snapshot
                        .routing
                        .disabled(&key_id, &facts.model, &provider.name)
                })
                .collect()
        } else {
            self.schedule_providers(&api_key, &facts.model, providers)
                .await
        };
        let all_disabled = {
            let controls = self.channel_controls.read().await;
            providers.iter().all(|provider| {
                (grouped
                    && snapshot.routing.target_disabled(
                        &controls,
                        &key_id,
                        &facts.model,
                        &provider.name,
                    ))
                    || controls.disabled(
                        if grouped { "" } else { &key_id },
                        &facts.model,
                        &provider.name,
                    )
            })
        };
        if providers.is_empty() || all_disabled {
            return Err(reject(
                StatusCode::SERVICE_UNAVAILABLE,
                "All matching channels are temporarily disabled",
            ));
        }
        let providers = if let Some(protocol) = headers
            .get(FINGERPRINT_PROTOCOL_HEADER)
            .filter(|p| discovery_protocol(p).is_none())
        {
            // diagnostic_key has already authorized and pinned this single provider.
            providers
                .into_iter()
                .map(|p| fingerprint_provider(p, &facts.model, protocol))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            providers
        };
        let mut providers = providers;
        let mut preferred = Vec::new();
        if let Some(tier) = tier.filter(|_| prefer_verified) {
            let now = crate::runtime::clock::unix_seconds();
            let mut seen = BTreeSet::new();
            for provider in &providers {
                if seen.insert(provider.name.as_ref()) {
                    preferred.extend(crate::routing::service_tier::restrict(
                        &snapshot,
                        &facts.model,
                        provider.clone(),
                        tier,
                        now,
                    ));
                }
            }
        }
        if prefer_verified {
            // A standard retry would strip the tier required by these channels.
            providers.retain(|p| {
                !crate::routing::filters::requires_accelerated_tier(p, facts.request_type)
            });
        }
        let preferred_count = preferred.len();
        if preferred_count != 0 {
            preferred.append(&mut providers);
            providers = preferred;
        }
        if providers.is_empty() {
            return Err(reject(
                StatusCode::SERVICE_UNAVAILABLE,
                "No verified route for the requested service tier is available",
            ));
        }
        // A speculative ordinary attempt must not outrun a verified one.
        let hedging = if headers.contains_key(TARGET_PROVIDER_HEADER) || preferred_count != 0 {
            HedgingConfig::default()
        } else {
            parse_hedging(&snapshot.preferences)
        };
        let route = ResolvedRoute {
            providers,
            preferred_count,
            hedging,
            unknown_400_retries: crate::routing::unknown_400::configured(&snapshot.preferences),
        };
        Ok(Arc::new(RequestContext {
            snapshot,
            caller: api_key,
            facts: facts.clone(),
            admission: if admit_rate {
                AdmissionReceipt::Request
            } else {
                AdmissionReceipt::Internal
            },
            route,
        }))
    }

    pub(crate) async fn schedule_providers(
        &self,
        api_key: &ApiKey,
        request_model: &str,
        providers: Vec<Arc<Provider>>,
    ) -> Vec<Arc<Provider>> {
        let controls = match &self.request_rules {
            Some(rules) => rules.clone(),
            None => Arc::new(self.channel_controls.read().await.routing_rules()),
        };
        let key = crate::routing::catalog::key_id(&api_key.token);
        if controls.order(&key, request_model).is_some() {
            return controls.apply(&key, request_model, providers);
        }
        let scheduled = self
            .schedule_configured_providers(api_key, request_model, providers)
            .await;
        if controls.is_empty() {
            scheduled
        } else {
            controls.apply(&key, request_model, scheduled)
        }
    }

    async fn schedule_configured_providers(
        &self,
        api_key: &ApiKey,
        request_model: &str,
        providers: Vec<Arc<Provider>>,
    ) -> Vec<Arc<Provider>> {
        if providers.len() <= 1 {
            return providers;
        }
        let algorithm = api_key
            .preferences
            .get("SCHEDULING_ALGORITHM")
            .and_then(Value::as_str)
            .or_else(|| {
                api_key
                    .preferences
                    .get("api_key_schedule_algorithm")
                    .and_then(Value::as_str)
            })
            .unwrap_or("fixed_priority")
            .trim()
            .to_ascii_lowercase();
        let mut scheduled = weighted_provider_sequence(
            &providers,
            request_model,
            api_key.weights.as_ref(),
            &algorithm,
        );
        if algorithm == "random" {
            shuffle_providers(
                &mut scheduled,
                scheduling_seed(&api_key.token, request_model),
            );
        } else if algorithm != "fixed_priority" && scheduled.len() > 1 {
            let mut cursors = self.scheduling.routing_cursors.lock().await;
            let now = tokio::time::Instant::now();
            let (cursor, used) = cursors
                .entry((
                    crate::routing::catalog::key_id(&api_key.token),
                    request_model.to_owned(),
                ))
                .or_insert((0, now));
            *used = now;
            let start = *cursor % scheduled.len();
            *cursor = (start + 1) % scheduled.len();
            scheduled.rotate_left(start);
        }
        // Weights determine the first choice. Give each eligible channel one
        // place in the fallback order, including channels without a weight.
        let mut seen = BTreeSet::new();
        scheduled.retain(|provider| seen.insert(provider.name.clone()));
        scheduled.extend(providers.into_iter().filter(|provider| {
            !seen.contains(&provider.name)
                && provider_weight(provider, request_model, &api_key.weights)
                    .is_none_or(|value| positive_weight(value).is_some())
        }));
        scheduled
    }
}

pub(crate) fn nested_keys_for_model(
    snapshot: &Snapshot,
    key: &ApiKey,
    model: &str,
) -> Vec<Arc<ApiKey>> {
    if snapshot
        .routing
        .explicit(&crate::routing::catalog::key_id(&key.token), model)
    {
        return Vec::new();
    }
    fn walk(
        snapshot: &Snapshot,
        key: &ApiKey,
        model: &str,
        out: &mut Vec<Arc<ApiKey>>,
        seen: &mut std::collections::BTreeSet<String>,
    ) {
        if !seen.insert(key.token.to_string()) {
            return;
        }
        let rules = key
            .preferences
            .get("__route_graph")
            .and_then(Value::as_array)
            .map(|v| v.iter().filter_map(Value::as_str).collect::<Vec<_>>())
            .unwrap_or_default();
        for rule in rules {
            let Some((alias, requested)) = rule.split_once('/') else {
                continue;
            };
            if (requested == "*" || requested == model) && snapshot.api_keys.get(alias).is_some() {
                let child = snapshot.api_keys.get(alias).unwrap();
                if !seen.contains(alias) {
                    out.push(child.clone());
                    walk(snapshot, child, model, out, seen);
                }
            }
        }
    }
    let mut out = Vec::new();
    walk(
        snapshot,
        key,
        model,
        &mut out,
        &mut std::collections::BTreeSet::new(),
    );
    out
}

// Explicit administrator-only diagnostic routing. The temporary key is never
// written to the snapshot; normal traffic retains its configured routing graph.
pub(crate) const TARGET_PROVIDER_HEADER: &str = "x-uni-api-provider";

pub(crate) const PROBE_UNCONFIGURED_MODEL_HEADER: &str = "x-uni-api-probe-unconfigured-model";
pub(crate) const FINGERPRINT_PROTOCOL_HEADER: &str = "x-uni-api-fingerprint-protocol";

pub(crate) fn discovery_protocol(value: &axum::http::HeaderValue) -> Option<&str> {
    let proto = value.to_str().ok()?.strip_prefix("endpoint-")?;
    crate::config::model_protocol::endpoint(proto).map(|_| proto)
}

// Select a sibling wire endpoint only for this probe. Never reinterpret a cloud
// credential, custom deployment URL or OAuth account bundle as a relay API key.
fn fingerprint_provider(
    mut provider: Arc<Provider>,
    model: &str,
    protocol: &axum::http::HeaderValue,
) -> Result<Arc<Provider>, RouteResolutionError> {
    let unsupported = || RouteResolutionError {
        status: StatusCode::BAD_REQUEST,
        message: "Target provider has no compatible native fingerprint endpoint".into(),
    };
    let gemini = protocol == "gemini";
    let engine = provider.engine.trim().to_ascii_lowercase();
    if gemini {
        let alias = provider.models.get(model).ok_or_else(unsupported)?;
        if alias.split('/').any(|segment| {
            matches!(segment, "" | "." | "..")
                || !segment
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
        }) {
            return Err(unsupported());
        }
        if matches!(engine.as_str(), "gemini" | "vertex" | "vertex-gemini") {
            return Ok(provider);
        }
    }
    if protocol == "chat" && engine == "gemini" {
        // A relay imported with its native /v1beta endpoint may also serve
        // Chat Completions. Use the same sibling resolver as endpoint-chat,
        // while retaining the fingerprint-only body and routing guards.
        let url = url::Url::parse(&provider.base_url).map_err(|_| unsupported())?;
        let path = url.path().trim_end_matches('/');
        if !(path.ends_with("/v1beta") || path.ends_with("/v1beta/models"))
            || url.domain().is_some_and(|domain| {
                let domain = domain.trim_end_matches('.');
                domain == "googleapis.com" || domain.ends_with(".googleapis.com")
            })
            || provider.project_id.is_some()
            || provider.private_key.is_some()
            || provider.client_email.is_some()
            || provider.api_keys.is_empty()
            || provider.api_keys.iter().any(|key| key.contains(','))
        {
            return Err(unsupported());
        }
        return crate::config::model_protocol::diagnostic(provider, model, "chat")
            .ok_or_else(unsupported);
    }
    if !(matches!(engine.as_str(), "codex" | "gpt") || (!gemini && engine == "openrouter"))
        || (engine == "codex" && provider.api_keys.iter().any(|k| k.contains(',')))
    {
        return Err(unsupported());
    }
    let mut url = url::Url::parse(&provider.base_url).map_err(|_| unsupported())?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(unsupported());
    }
    let path = url.path().trim_end_matches('/');
    let prefix = if path.is_empty() {
        ""
    } else {
        ["/v1/responses", "/v1/chat/completions", "/v1"]
            .iter()
            .find_map(|suffix| path.strip_suffix(suffix))
            .ok_or_else(unsupported)?
    };
    if prefix.contains("/models/") || prefix.ends_with("/models") {
        return Err(unsupported());
    }
    url.set_path(&format!(
        "{prefix}/{}",
        if gemini { "v1beta" } else { "v1" }
    ));
    let probe = Arc::make_mut(&mut provider);
    probe.base_url = url.to_string().into();
    if engine != "openrouter" {
        probe.engine = if gemini { "gemini" } else { "gpt" }.into();
    }
    Ok(provider)
}

pub(crate) fn diagnostic_key(
    snapshot: &Snapshot,
    key: &ApiKey,
    headers: &HeaderMap,
    endpoint: &str,
) -> Result<ApiKey, RouteResolutionError> {
    let Some(value) = headers.get(TARGET_PROVIDER_HEADER) else {
        if headers.contains_key(PROBE_UNCONFIGURED_MODEL_HEADER)
            || headers.contains_key(FINGERPRINT_PROTOCOL_HEADER)
        {
            return Err(RouteResolutionError {
                status: StatusCode::BAD_REQUEST,
                message: "Diagnostic probes require a target provider".into(),
            });
        }
        return Ok(key.clone());
    };
    if !crate::routing::catalog::can_inspect_all(snapshot, key) {
        return Err(RouteResolutionError {
            status: StatusCode::FORBIDDEN,
            message: "Targeted requests require a platform administrator key".into(),
        });
    }
    let valid_endpoint = match headers.get(FINGERPRINT_PROTOCOL_HEADER) {
        None => endpoint.trim_end_matches('/') == "/v1/responses",
        Some(p) if p == "chat" => endpoint == "/v1/chat/completions",
        Some(p) if p == "gemini" => {
            endpoint.starts_with("/v1beta/models/")
                && crate::protocols::gemini::route(endpoint)
                    .is_some_and(|(_, a)| a == "streamGenerateContent")
        }
        Some(p) if discovery_protocol(p).is_some() => match discovery_protocol(p) {
            Some("gemini") => crate::protocols::gemini::route(endpoint)
                .is_some_and(|(_, action)| action == "streamGenerateContent"),
            Some(protocol) => crate::config::model_protocol::endpoint(protocol)
                .is_some_and(|(_, path)| path == endpoint),
            None => false,
        },
        _ => false,
    };
    if !valid_endpoint {
        return Err(RouteResolutionError {
            status: StatusCode::BAD_REQUEST,
            message: "Endpoint does not match the requested diagnostic protocol".into(),
        });
    }
    let name = value
        .to_str()
        .ok()
        .filter(|v| !v.is_empty())
        .ok_or_else(|| RouteResolutionError {
            status: StatusCode::BAD_REQUEST,
            message: "Invalid target provider".into(),
        })?;
    if name.contains('/') || snapshot.api_keys.contains_key(name) {
        return Err(RouteResolutionError {
            status: StatusCode::BAD_REQUEST,
            message: "Ambiguous target provider name".into(),
        });
    }
    if !snapshot.providers_by_name.contains_key(name) {
        return Err(RouteResolutionError {
            status: StatusCode::NOT_FOUND,
            message: "Target provider not found".into(),
        });
    }
    let mut diagnostic = key.clone();
    diagnostic.model_rules = Arc::new(vec![format!("{name}/*")]);
    let mut preferences = (*key.preferences).clone();
    preferences.remove("__route_graph");
    preferences.insert("__diagnostic_provider".into(), json!(name));
    if let Some(protocol) = headers
        .get(FINGERPRINT_PROTOCOL_HEADER)
        .and_then(discovery_protocol)
    {
        preferences.insert("__diagnostic_upstream_protocol".into(), json!(protocol));
    } else {
        preferences.remove("__diagnostic_upstream_protocol");
    }
    if let Some(value) = headers.get(PROBE_UNCONFIGURED_MODEL_HEADER) {
        if value != "true" {
            return Err(RouteResolutionError {
                status: StatusCode::BAD_REQUEST,
                message: "Invalid unconfigured model probe flag".into(),
            });
        }
        preferences.insert("__diagnostic_unconfigured_model".into(), json!(true));
    }
    diagnostic.preferences = Arc::new(preferences);
    Ok(diagnostic)
}

pub(crate) fn matching_providers(
    snapshot: &Snapshot,
    api_key: &ApiKey,
    request_model: &str,
    request_body_bytes: u64,
    request_type: Option<&str>,
    reasoning_effort: Option<&str>,
    endpoint: &str,
) -> Result<Vec<Arc<Provider>>, ()> {
    // Walk the key graph recursively. A child key contributes only the model
    // rules it explicitly owns; its token is never turned into a synthetic
    // upstream channel, so parent and child policy boundaries stay visible to
    // scheduling and accounting.
    fn collect(
        snapshot: &Snapshot,
        key: &ApiKey,
        model: &str,
        out: &mut Vec<Arc<Provider>>,
        visiting: &mut std::collections::BTreeSet<String>,
    ) {
        if !visiting.insert(key.token.to_string()) {
            return;
        }
        let rules = key
            .preferences
            .get("__route_graph")
            .and_then(Value::as_array)
            .map(|v| v.iter().filter_map(Value::as_str).collect::<Vec<_>>())
            .unwrap_or_else(|| key.model_rules.iter().map(String::as_str).collect());
        for rule in rules {
            let Some((alias, requested)) = rule.split_once('/') else {
                if rule == "all"
                    || rule == model
                    || (rule.starts_with('<')
                        && rule.ends_with('>')
                        && &rule[1..rule.len() - 1] == model)
                {
                    out.extend(
                        snapshot
                            .providers
                            .iter()
                            .filter(|p| p.models.contains_key(model))
                            .cloned(),
                    );
                }
                continue;
            };
            if let Some(child) = snapshot.api_keys.get(alias) {
                if requested == "*" || requested == model {
                    collect(snapshot, child, model, out, visiting);
                }
                continue;
            }
            if let Some(provider) = snapshot.providers_by_name.get(alias) {
                if (requested == "*" || requested == model) && provider.models.contains_key(model) {
                    out.push(provider.clone());
                }
            }
        }
        visiting.remove(key.token.as_ref());
    }
    let grouped = snapshot.routing.providers(snapshot, api_key, request_model);
    let explicit = grouped.is_some();
    let mut matches = grouped.unwrap_or_else(|| {
        let mut matches = Vec::new();
        collect(
            snapshot,
            api_key,
            request_model,
            &mut matches,
            &mut std::collections::BTreeSet::new(),
        );
        matches
    });
    // Only an authenticated diagnostic key can opt in. Extend a request-local
    // provider clone; preserve configured aliases and every other provider rule.
    // The live snapshot, caller model lists and future requests are untouched.
    if matches.is_empty()
        && api_key
            .preferences
            .get("__diagnostic_unconfigured_model")
            .and_then(Value::as_bool)
            == Some(true)
    {
        if let Some(provider) = api_key
            .preferences
            .get("__diagnostic_provider")
            .and_then(Value::as_str)
            .and_then(|name| snapshot.providers_by_name.get(name))
        {
            if !request_model.is_empty()
                && request_model.len() <= 256
                && !request_model.chars().any(char::is_control)
            {
                let mut probe = (**provider).clone();
                Arc::make_mut(&mut probe.models)
                    .entry(request_model.to_owned())
                    .or_insert_with(|| request_model.to_owned());
                matches.push(Arc::new(probe));
            }
        }
    }
    // First occurrence defines priority, including nested key and wildcard rules.
    // Sorting to deduplicate silently changes fixed_priority into name order.
    let mut seen = BTreeSet::new();
    matches.retain(|provider| seen.insert(provider.name.clone()));
    let mut matches: Vec<_> = matches
        .into_iter()
        .filter_map(|provider| {
            if let Some(protocol) = api_key
                .preferences
                .get("__diagnostic_upstream_protocol")
                .and_then(Value::as_str)
            {
                crate::config::model_protocol::diagnostic(provider, request_model, protocol)
            } else {
                Some(crate::config::model_protocol::effective(
                    provider,
                    request_model,
                ))
            }
        })
        .collect();
    matches.retain(|provider| {
        (explicit || crate::control::channels::temporary_allowed(provider, api_key))
            && provider_accepts_endpoint(provider, endpoint)
            && (!crate::protocols::interactions::is_route(endpoint)
                || crate::providers::interactions::supports_model(provider, request_model))
            && !provider.excluded_endpoints.iter().any(|excluded| {
                excluded
                    .trim_end_matches('/')
                    .eq_ignore_ascii_case(endpoint)
            })
            && provider_accepts_body(provider, request_body_bytes)
            && provider_accepts_request_type(provider, request_type)
            && provider_accepts_request_rules(
                provider,
                endpoint,
                request_model,
                reasoning_effort,
                request_type,
            )
    });
    Ok(matches)
}

pub(crate) fn weighted_provider_sequence(
    providers: &[Arc<Provider>],
    request_model: &str,
    weights: &Map<String, Value>,
    algorithm: &str,
) -> Vec<Arc<Provider>> {
    let weighted = providers
        .iter()
        .filter_map(|provider| {
            let weight =
                provider_weight(provider, request_model, weights).and_then(positive_weight)?;
            Some((provider.clone(), weight))
        })
        .collect::<Vec<_>>();
    if weighted.len() <= 1 {
        return providers.to_vec();
    }
    match algorithm {
        "weighted_round_robin" | "smart_round_robin" => smooth_weighted_sequence(&weighted),
        "lottery" => lottery_sequence(&weighted, scheduling_seed("lottery", request_model)),
        _ => weighted.into_iter().map(|(provider, _)| provider).collect(),
    }
}

fn provider_weight<'a>(
    provider: &Provider,
    request_model: &str,
    weights: &'a Map<String, Value>,
) -> Option<&'a Value> {
    weights
        .get(&format!("{}/{request_model}", provider.name))
        .or_else(|| weights.get(&format!("{}/*", provider.name)))
}

pub(crate) fn positive_weight(value: &Value) -> Option<usize> {
    let weight = value
        .as_u64()
        .or_else(|| value.as_i64().and_then(|value| u64::try_from(value).ok()))
        .or_else(|| value.as_str().and_then(|value| value.parse::<u64>().ok()))?;
    usize::try_from(weight).ok().filter(|value| *value > 0)
}

pub(crate) fn smooth_weighted_sequence(weighted: &[(Arc<Provider>, usize)]) -> Vec<Arc<Provider>> {
    let total = weighted
        .iter()
        .map(|(_, weight)| *weight)
        .sum::<usize>()
        .min(16_384);
    let mut current = vec![0i64; weighted.len()];
    let total_weight = weighted
        .iter()
        .map(|(_, weight)| i64::try_from(*weight).unwrap_or(i64::MAX / 4))
        .sum::<i64>()
        .max(1);
    let mut sequence = Vec::with_capacity(total);
    for _ in 0..total {
        let mut selected = 0usize;
        let mut selected_current = i64::MIN;
        let mut selected_configured = 1i64;
        for (index, (_, weight)) in weighted.iter().enumerate() {
            let configured = i64::try_from(*weight).unwrap_or(i64::MAX / 4);
            current[index] = current[index].saturating_add(configured);
            if selected_current == i64::MIN
                || current[index].saturating_mul(selected_configured)
                    > selected_current.saturating_mul(configured)
            {
                selected = index;
                selected_current = current[index];
                selected_configured = configured;
            }
        }
        sequence.push(weighted[selected].0.clone());
        current[selected] = current[selected].saturating_sub(total_weight);
    }
    sequence
}

pub(crate) fn lottery_sequence(
    weighted: &[(Arc<Provider>, usize)],
    mut seed: u64,
) -> Vec<Arc<Provider>> {
    let total = weighted
        .iter()
        .map(|(_, weight)| *weight)
        .sum::<usize>()
        .min(16_384);
    let total_weight = weighted
        .iter()
        .map(|(_, weight)| *weight as u64)
        .sum::<u64>()
        .max(1);
    let mut sequence = Vec::with_capacity(total);
    for _ in 0..total {
        seed = xorshift(seed);
        let ticket = seed % total_weight;
        let mut cumulative = 0u64;
        let selected = weighted
            .iter()
            .find(|(_, weight)| {
                cumulative = cumulative.saturating_add(*weight as u64);
                ticket < cumulative
            })
            .map(|(provider, _)| provider)
            .unwrap_or(&weighted[0].0);
        sequence.push(selected.clone());
    }
    sequence
}

pub(crate) fn shuffle_indices(indices: &mut [usize], mut seed: u64) {
    for index in (1..indices.len()).rev() {
        seed = xorshift(seed);
        indices.swap(index, seed as usize % (index + 1));
    }
}

pub(crate) fn shuffle_providers(providers: &mut [Arc<Provider>], mut seed: u64) {
    for index in (1..providers.len()).rev() {
        seed = xorshift(seed);
        providers.swap(index, seed as usize % (index + 1));
    }
}

pub(crate) fn scheduling_seed(scope: &str, request_model: &str) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(scope.as_bytes());
    hasher.update([0]);
    hasher.update(request_model.as_bytes());
    hasher.update(
        SCHEDULING_NONCE
            .fetch_add(1, Ordering::Relaxed)
            .to_le_bytes(),
    );
    let digest = hasher.finalize();
    u64::from_le_bytes(digest[..8].try_into().expect("SHA-256 prefix"))
}

pub(crate) fn xorshift(mut value: u64) -> u64 {
    if value == 0 {
        value = 0x9e37_79b9_7f4a_7c15;
    }
    value ^= value << 13;
    value ^= value >> 7;
    value ^ (value << 17)
}
