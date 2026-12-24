use crate::config::snapshot::ApiKey;
use crate::config::snapshot::Provider;
use crate::providers::codex::models::{Capabilities, CONTEXT_OVERRIDES};
use crate::routing::filters::provider_accepts_endpoint;
use crate::routing::service_tier::{self, Tier};
use crate::routing::types::AuthContext;
use crate::routing::types::RouteResolutionError;
use crate::runtime::state::GatewayRuntime;
use crate::storage::database::Persistence;
use axum::http::{HeaderMap, StatusCode};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

impl GatewayRuntime {
    pub async fn models_for_headers(&self, headers: &HeaderMap) -> Result<Vec<String>, u16> {
        self.models_for_endpoint(headers, "all").await
    }

    // Read-only projection of the caller's configured conversational routes.
    // Do not schedule requests or consult transient cooldowns/usage here.
    pub(crate) async fn codex_models_for_headers(
        &self,
        headers: &HeaderMap,
    ) -> Result<BTreeMap<String, Capabilities>, u16> {
        let token = extract_api_key(headers).ok_or(403u16)?;
        let base = self.base_snapshot().await.ok_or(503u16)?;
        let controls = self.channel_controls.read().await;
        let snapshot = controls.overlay(base);
        let key = snapshot.caller(&token).ok_or(403u16)?;
        let key_id = crate::routing::catalog::key_id(&token);
        let now = crate::runtime::clock::unix_seconds();
        let mut models = BTreeMap::<_, Capabilities>::new();
        let context_overrides = snapshot
            .preferences
            .get(CONTEXT_OVERRIDES)
            .and_then(Value::as_object);
        for (provider, model) in crate::routing::catalog::ordered_entries(&snapshot, key) {
            let provider = crate::config::model_protocol::effective(provider, &model);
            let grouped = snapshot.routing.explicit(&key_id, &model);
            if !crate::routing::catalog::visible(&snapshot, key, &model, &provider)
                || !accepts_codex_catalog_model(&provider, &model)
                || snapshot.routing.disabled(&key_id, &model, &provider.name)
                || snapshot
                    .routing
                    .target_disabled(&controls, &key_id, &model, &provider.name)
                || controls.disabled(if grouped { "" } else { &key_id }, &model, &provider.name)
            {
                continue;
            }
            let effort = provider.models.get(&model).and_then(|upstream| {
                crate::providers::gemini_effort::route(&provider, upstream)
                    .map(|(preset, _)| preset)
            });
            let capabilities = models
                .entry(model.clone())
                .and_modify(|card| {
                    // Every configured fallback must be able to honor the advertised effort.
                    card.gemini_effort = card
                        .gemini_effort
                        .zip(effort)
                        .map(|(previous, current)| previous.intersect(current));
                })
                .or_insert_with(|| Capabilities {
                    gemini_effort: effort,
                    context_override: context_overrides
                        .and_then(|overrides| overrides.get(&model))
                        .cloned(),
                    ..Default::default()
                });
            // Only advertise Astra audio when this caller can reach an actual
            // Astra Responses route. Media filtering runs before scheduling.
            use crate::protocols::responses::media::{astra, native};
            capabilities.astra_audio |= astra(&model)
                && native(&provider)
                && crate::routing::filters::capability_enabled(
                    &provider,
                    crate::routing::filters::ALLOW_AUDIO,
                )
                && !controls
                    .audio_denials(&snapshot)
                    .is_some_and(|names| names.contains(provider.name.as_ref()))
                && provider
                    .models
                    .get(&model)
                    .is_some_and(|target| astra(target));
            let tiers = &mut capabilities.tiers;
            // The global switch selects a routing policy; it does not change
            // what the configured channels have been verified to support.
            for tier in Tier::ALL {
                if !tiers.contains(&tier)
                    && service_tier::supports(&snapshot, &provider, &model, tier, now)
                {
                    tiers.insert(tier);
                }
            }
        }
        Ok(models)
    }

    pub(crate) async fn models_for_endpoint(
        &self,
        headers: &HeaderMap,
        endpoint: &str,
    ) -> Result<Vec<String>, u16> {
        let token = extract_api_key(headers).ok_or(403u16)?;
        let snapshot = self.snapshot().await.ok_or(503u16)?;
        let api_key = snapshot.caller(&token).ok_or(403u16)?;
        let id = crate::routing::catalog::key_id(&token);
        let allowed = |p: &Arc<Provider>, model: &str| {
            let p = crate::config::model_protocol::effective(p.clone(), model);
            crate::control::channels::temporary_allowed(&p, api_key)
                && provider_accepts_endpoint(&p, endpoint)
                && (!crate::protocols::interactions::is_route(endpoint)
                    || (crate::providers::interactions::supports_model(&p, model)
                        && !p
                            .excluded_endpoints
                            .iter()
                            .any(|v| v.trim_end_matches('/').eq_ignore_ascii_case(endpoint))))
        };
        let mut models = BTreeSet::new();
        for rule in api_key.model_rules.iter() {
            if rule == "all" {
                for provider in snapshot.providers.iter() {
                    models.extend(
                        provider
                            .models
                            .keys()
                            .filter(|m| allowed(provider, m))
                            .cloned(),
                    );
                }
                continue;
            }
            if rule.starts_with('<') && rule.ends_with('>') {
                let model = rule[1..rule.len() - 1].to_owned();
                if snapshot.providers.iter().any(|provider| {
                    provider.models.contains_key(&model) && allowed(provider, &model)
                }) {
                    models.insert(model);
                }
                continue;
            }
            if let Some((provider_name, model_rule)) = rule.split_once('/') {
                if let Some(provider) = snapshot.providers_by_name.get(provider_name) {
                    if model_rule == "*" {
                        models.extend(
                            provider
                                .models
                                .keys()
                                .filter(|m| allowed(provider, m))
                                .cloned(),
                        );
                    } else if provider.models.contains_key(model_rule)
                        && allowed(provider, model_rule)
                    {
                        models.insert(model_rule.to_owned());
                    }
                }
                continue;
            }
            if snapshot
                .providers
                .iter()
                .any(|provider| provider.models.contains_key(rule) && allowed(provider, rule))
            {
                models.insert(rule.clone());
            }
        }
        for model in snapshot.routing.overrides(&id) {
            models.remove(model);
        }
        for (provider, model) in snapshot.routing.group_entries(&snapshot, &id) {
            let provider = crate::config::model_protocol::effective(provider, &model);
            if !snapshot.routing.disabled(&id, &model, &provider.name)
                && provider_accepts_endpoint(&provider, endpoint)
                && !provider
                    .excluded_endpoints
                    .iter()
                    .any(|v| v.trim_end_matches('/').eq_ignore_ascii_case(endpoint))
                && (!crate::protocols::interactions::is_route(endpoint)
                    || crate::providers::interactions::supports_model(&provider, &model))
            {
                models.insert(model);
            }
        }
        Ok(models.into_iter().collect())
    }

    pub(crate) async fn authorize(
        &self,
        headers: &HeaderMap,
    ) -> Result<AuthContext, RouteResolutionError> {
        let token = extract_api_key(headers).ok_or_else(|| RouteResolutionError {
            status: StatusCode::FORBIDDEN,
            message: "Invalid or missing API Key".into(),
        })?;
        let snapshot = self.snapshot().await.ok_or_else(|| RouteResolutionError {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: "Runtime configuration is not ready".into(),
        })?;
        let api_key = snapshot
            .caller(&token)
            .cloned()
            .ok_or_else(|| RouteResolutionError {
                status: StatusCode::FORBIDDEN,
                message: "Invalid or missing API Key".into(),
            })?;
        let is_admin = api_key.role.to_ascii_lowercase().contains("admin")
            || (!snapshot.routing.is_managed_key(&token)
                && snapshot
                    .api_key_order
                    .iter()
                    .filter(|t| !snapshot.routing.is_managed_key(t))
                    .take(2)
                    .count()
                    == 1);
        Ok(AuthContext { api_key, is_admin })
    }

    pub(crate) async fn moderation_enabled(
        &self,
        headers: &HeaderMap,
    ) -> Result<bool, RouteResolutionError> {
        Ok(self
            .authorize(headers)
            .await?
            .api_key
            .preferences
            .get("ENABLE_MODERATION")
            .and_then(Value::as_bool)
            .unwrap_or(false))
    }

    pub(crate) async fn channel_catalog(
        &self,
        headers: &HeaderMap,
        endpoint: &str,
        stream: bool,
        selected_key_id: Option<&str>,
    ) -> Result<(Vec<Value>, String, String), u16> {
        self.channel_catalog_scoped(headers, endpoint, stream, selected_key_id, false)
            .await
    }

    pub(crate) async fn channel_catalog_scoped(
        &self,
        headers: &HeaderMap,
        endpoint: &str,
        stream: bool,
        selected_key_id: Option<&str>,
        internal: bool,
    ) -> Result<(Vec<Value>, String, String), u16> {
        let token = extract_api_key(headers).ok_or(403u16)?;
        let snapshot = self.snapshot().await.ok_or(503u16)?;
        let caller = snapshot.caller(&token).ok_or(403u16)?;
        let selected_id = selected_key_id.unwrap_or_default();
        let entries = if internal && !selected_id.is_empty() {
            if !crate::routing::catalog::can_inspect_all(&snapshot, caller) {
                return Err(403);
            }
            if !snapshot.routing.knows_key(selected_id)
                && !snapshot
                    .api_key_order
                    .iter()
                    .any(|token| crate::routing::catalog::key_id(token) == selected_id)
            {
                return Err(404);
            }
            crate::routing::catalog::internal_entries(&snapshot, selected_id)
        } else {
            crate::routing::catalog::entries(&snapshot, caller, Some(selected_id))?
        };
        let cooldowns = self.scheduling.channel_cooldowns.lock().await.clone();
        let now = tokio::time::Instant::now();
        let controls = self.channel_controls.read().await.routing_rules();
        let mut options_by_provider = std::collections::HashMap::new();
        let mut rows: Vec<Value> = entries.into_iter().filter_map(|(provider, model)| {
            let protocol_options = (endpoint == "all").then(|| options_by_provider.entry(provider.name.clone()).or_insert_with(|| json!(crate::config::model_protocol::options(&provider))).clone());
            let provider = crate::config::model_protocol::effective(provider, &model);
            if crate::protocols::interactions::is_route(endpoint) && !crate::providers::interactions::supports_model(&provider, &model) {return None;}
            if !provider_accepts_endpoint(&provider, endpoint) || (provider.engine.eq_ignore_ascii_case("typesafe") && stream) || provider.excluded_endpoints.iter().any(|v| v.trim_end_matches('/').eq_ignore_ascii_case(endpoint)) {
                return None;
            }
            let upstream = provider.models.get(&model)?;
            let route_cooling = cooldowns.get(&(provider.name.to_string(), upstream.clone())).and_then(|cooldown| cooldown.blocked(endpoint, now));
            let scope = if !internal && snapshot.routing.explicit(selected_id, &model) { "" } else { selected_id };
            let (eligible, reason) = if (!internal && (snapshot.routing.disabled(selected_id, &model, &provider.name) || snapshot.routing.target_disabled(&controls, selected_id, &model, &provider.name))) || controls.disabled(scope,&model,&provider.name) {
                (false,"temporarily_disabled")
            } else if provider.api_keys.is_empty() && provider.client_email.is_none() {
                (false, "no_provider_key")
            } else if let Some(scope) = route_cooling {
                (false, match scope {
                    crate::runtime::scheduling::CooldownScope::Channel => "channel_cooldown",
                    crate::runtime::scheduling::CooldownScope::Endpoint => "endpoint_cooldown",
                })
            } else { (true, "eligible") };
            let mut row = json!({"provider":provider.name.as_ref(),"model":model,"upstream_model":upstream,"engine":provider.engine.as_ref(),"engine_mode":provider.engine_mode.as_ref(),"endpoint":endpoint,"stream":stream,"eligible":eligible,"reason":reason});
            if crate::protocols::interactions::is_route(endpoint) {
                row["interactions_mode"] = json!(if crate::providers::interactions::native(&provider, &model) {"native"} else {"translated"});
            }
            if let Some(protocol) = crate::config::model_protocol::selected(&provider, &model) {
                row["upstream_protocol"] = json!(protocol);
            }
            if let Some(options) = protocol_options {
                row["upstream_protocol_options"] = options;
            }
            Some(row)
        }).collect();
        rows.sort_by_key(|row| {
            if !internal
                && snapshot
                    .routing
                    .explicit(selected_id, row["model"].as_str().unwrap_or_default())
            {
                return usize::MAX;
            }
            controls
                .order(selected_id, row["model"].as_str().unwrap_or_default())
                .and_then(|order| {
                    order
                        .iter()
                        .position(|p| Some(p.as_str()) == row["provider"].as_str())
                })
                .unwrap_or(usize::MAX)
        });
        Ok((rows, snapshot.revision.to_string(), selected_id.to_owned()))
    }

    pub(crate) async fn authorize_catalog(&self, headers: &HeaderMap) -> Result<(), u16> {
        let token = extract_api_key(headers).ok_or(403u16)?;
        let snapshot = self.snapshot().await.ok_or(503u16)?;
        let caller = snapshot.caller(&token).ok_or(403u16)?;
        if !crate::routing::catalog::can_inspect_all(&snapshot, caller) {
            return Err(403);
        }
        Ok(())
    }

    pub(crate) async fn balance_provider(
        &self,
        headers: &HeaderMap,
        name: &str,
    ) -> Result<(Arc<Provider>, Option<String>), u16> {
        let token = extract_api_key(headers).ok_or(403u16)?;
        let snapshot = self.snapshot().await.ok_or(503u16)?;
        let caller = snapshot.caller(&token).ok_or(403u16)?;
        if !crate::routing::catalog::can_inspect_all(&snapshot, caller) {
            return Err(403);
        }
        let provider = snapshot
            .providers_by_name
            .get(name)
            .cloned()
            .ok_or(404u16)?;
        let proxy = preference_string(&provider.preferences, "proxy")
            .or_else(|| preference_string(&snapshot.preferences, "proxy"));
        Ok((provider, proxy))
    }

    pub(crate) async fn api_key_catalog(&self, headers: &HeaderMap) -> Result<Value, u16> {
        self.api_key_catalog_scoped(headers, false).await
    }

    pub(crate) async fn api_key_catalog_scoped(
        &self,
        headers: &HeaderMap,
        internal: bool,
    ) -> Result<Value, u16> {
        let token = extract_api_key(headers).ok_or(403u16)?;
        let snapshot = self.snapshot().await.ok_or(503u16)?;
        let caller = snapshot.caller(&token).ok_or(403u16)?;
        if !crate::routing::catalog::can_inspect_all(&snapshot, caller) {
            return Err(403);
        }
        Ok(
            json!({"data":crate::routing::catalog::visible_keys(&snapshot, caller, internal),"snapshot_revision":snapshot.revision.as_ref(),"can_inspect_all":true}),
        )
    }

    pub async fn paid_api_key_states(&self, persistence: &Persistence) -> Value {
        let Some(snapshot) = self.snapshot().await else {
            return json!({});
        };
        let mut states = Map::new();
        for item in snapshot
            .api_config
            .get("api_keys")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let Some(token) = item.get("api").and_then(Value::as_str) else {
                continue;
            };
            let Some(credits) = item.pointer("/preferences/credits").and_then(Value::as_f64) else {
                continue;
            };
            let created_at = item
                .pointer("/preferences/created_at")
                .and_then(Value::as_str)
                .and_then(parse_config_datetime)
                .unwrap_or_else(|| unix_seconds_i64().saturating_sub(30 * 86_400));
            let total_cost = persistence
                .total_cost(token, created_at)
                .await
                .unwrap_or(0.0);
            let all_tokens_info = persistence
                .token_usage(Some(token), None, Some(created_at), None)
                .await
                .ok()
                .and_then(|value| value.get("usage").cloned())
                .unwrap_or_else(|| json!([]));
            states.insert(
                token.to_owned(),
                json!({
                    "credits": credits,
                    "created_at": created_at,
                    "all_tokens_info": all_tokens_info,
                    "total_cost": total_cost,
                    "enabled": credits == -1.0 || total_cost <= credits,
                }),
            );
        }
        Value::Object(states)
    }

    pub(crate) async fn ensure_paid_balance(
        &self,
        persistence: &Persistence,
        api_key: &ApiKey,
    ) -> Result<(), RouteResolutionError> {
        if persistence.disabled() {
            return Ok(());
        }
        let Some(credits) = api_key.preferences.get("credits").and_then(Value::as_f64) else {
            return Ok(());
        };
        if credits == -1.0 {
            return Ok(());
        }
        let created_at = api_key
            .preferences
            .get("created_at")
            .and_then(Value::as_str)
            .and_then(parse_config_datetime)
            .unwrap_or_else(|| unix_seconds_i64().saturating_sub(30 * 86_400));
        let total_cost = persistence
            .total_cost(api_key.token.as_ref(), created_at)
            .await
            .map_err(|error| RouteResolutionError {
                status: StatusCode::SERVICE_UNAVAILABLE,
                message: format!("Unable to verify API-key balance: {error}"),
            })?;
        if total_cost > credits {
            return Err(RouteResolutionError {
                status: StatusCode::TOO_MANY_REQUESTS,
                message: "Balance is insufficient, please check your account.".into(),
            });
        }
        Ok(())
    }
}

pub(crate) fn accepts_codex_catalog_model(provider: &Provider, model: &str) -> bool {
    use crate::providers::codex::models::is_conversational_model;

    provider_accepts_endpoint(provider, service_tier::ENDPOINT)
        && !provider.excluded_endpoints.iter().any(|endpoint| {
            endpoint
                .trim_end_matches('/')
                .eq_ignore_ascii_case(service_tier::ENDPOINT)
        })
        && is_conversational_model(model)
        && provider
            .models
            .get(model)
            .is_some_and(|upstream| is_conversational_model(upstream))
}

pub(crate) fn model_prices(preferences: &Map<String, Value>, model: &str) -> (f64, f64) {
    let prices = preferences.get("model_price").and_then(Value::as_object);
    let encoded = prices
        .and_then(|prices| {
            prices
                .iter()
                .find(|(prefix, _)| {
                    prefix.as_str() != "default" && model.starts_with(prefix.as_str())
                })
                .map(|(_, value)| value)
                .or_else(|| prices.get("default"))
        })
        .and_then(|value| value.as_str())
        .unwrap_or("0.3,1");
    let mut parts = encoded.split(',').map(str::trim);
    let prompt = parts
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0.3);
    let completion = parts
        .next()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1.0);
    (prompt, completion)
}

pub(crate) fn unix_seconds_i64() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        .min(i64::MAX as u64) as i64
}

pub(crate) fn parse_config_datetime(value: &str) -> Option<i64> {
    if let Ok(value) = value.parse::<f64>() {
        return value.is_finite().then_some(value as i64);
    }
    let value = value.trim();
    let (date, raw_time) = value.split_once('T').or_else(|| value.split_once(' '))?;
    let (time, offset_seconds) = if let Some(time) = raw_time.strip_suffix('Z') {
        (time, 0i64)
    } else if let Some(index) = raw_time
        .char_indices()
        .skip(1)
        .filter(|(_, value)| matches!(value, '+' | '-'))
        .map(|(index, _)| index)
        .fold(None, |_, index| Some(index))
    {
        let (time, offset) = raw_time.split_at(index);
        let sign = if offset.starts_with('-') { -1 } else { 1 };
        let mut parts = offset[1..].split(':');
        let hours = parts.next()?.parse::<i64>().ok()?;
        let minutes = parts.next().unwrap_or("0").parse::<i64>().ok()?;
        (time, sign * (hours * 3600 + minutes * 60))
    } else {
        (raw_time, 0i64)
    };
    let mut date = date.split('-').map(|value| value.parse::<i64>().ok());
    let (year, month, day) = (date.next()??, date.next()??, date.next()??);
    let mut time = time.split(':');
    let hour = time.next()?.parse::<i64>().ok()?;
    let minute = time.next()?.parse::<i64>().ok()?;
    let second = time.next()?.split('.').next()?.parse::<i64>().ok()?;
    Some(
        days_from_civil(year, month, day) * 86_400 + hour * 3600 + minute * 60 + second
            - offset_seconds,
    )
}

pub(crate) fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = year - i64::from(month <= 2);
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = year - era * 400;
    let month_prime = month + if month > 2 { -3 } else { 9 };
    let doy = (153 * month_prime + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

pub(crate) fn preference_string(preferences: &Map<String, Value>, key: &str) -> Option<String> {
    preferences
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

pub(crate) fn preference_f64(preferences: &Map<String, Value>, key: &str) -> Option<f64> {
    preferences.get(key).and_then(Value::as_f64)
}

pub(crate) fn extract_api_key(headers: &HeaderMap) -> Option<String> {
    if let Some(token) = headers
        .get("x-api-key")
        .and_then(|value| value.to_str().ok())
    {
        if !token.is_empty() {
            return Some(token.to_owned());
        }
    }
    let authorization = headers.get("authorization")?.to_str().ok()?;
    authorization
        .split_once(' ')
        .map(|(_, token)| token.trim())
        .filter(|token| !token.is_empty())
        .map(str::to_owned)
}
