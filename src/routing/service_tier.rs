//! Responses verification is bound to the credential and wire configuration.
use crate::config::snapshot::{Provider, Snapshot};
use crate::routing::attempt_policy::ResolvedAttemptPolicy;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::Arc;

pub(crate) const ENDPOINT: &str = "/v1/responses";
pub(crate) const SWITCH: &str = "service_tier_routing";
pub(crate) const EVIDENCE: &str = "service_tier_evidence";
pub(crate) const DISABLED: &str = "service_tier_disabled";
pub(crate) const ROUTED: &str = "__verified_service_tier";
pub(crate) const PERSISTENT_SWITCH: &str = "persistent_routing";
pub(crate) const PERSISTENT: &str = "persistent";
pub(crate) const PERSISTENT_MODEL: &str = "gpt-6.3-astra";
pub(crate) const PERSISTENT_EFFORT: &str = "disabled";
const SPEED_TIER_TTL: i64 = 7 * 24 * 60 * 60;

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Tier {
    Fast,
    Ultrafast,
    Persistent,
    // Diagnostics only, never a wire service_tier or routing evidence.
    Audio,
}

impl Tier {
    pub(crate) const ALL: [Self; 2] = [Self::Fast, Self::Ultrafast];

    pub(crate) fn requested(endpoint: &str, payload: Option<&Value>) -> Option<Self> {
        if endpoint.trim_end_matches('/') != ENDPOINT {
            return None;
        }
        Self::from_wire(payload?.get("service_tier")?.as_str()?)
    }

    pub(crate) fn from_wire(tier: &str) -> Option<Self> {
        match tier {
            "fast" | "priority" => Some(Self::Fast),
            "ultrafast" => Some(Self::Ultrafast),
            _ => None,
        }
    }

    pub(crate) fn wire(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Ultrafast => "ultrafast",
            Self::Persistent => PERSISTENT,
            Self::Audio => "audio",
        }
    }

    pub(crate) fn served(self, actual: &str) -> bool {
        actual == self.wire() || (self == Self::Fast && actual == "priority")
    }

    fn accepts_evidence(self, at: i64, now: i64) -> bool {
        if at <= 0 || at > now {
            return false;
        }
        match self {
            // A matching Persistent receipt is valid until revoked or replaced.
            Self::Persistent => true,
            Self::Fast | Self::Ultrafast => now - at < SPEED_TIER_TTL,
            Self::Audio => false,
        }
    }
}

pub(crate) fn enabled(snapshot: &Snapshot) -> bool {
    snapshot.preferences.get(SWITCH).and_then(Value::as_bool) != Some(false)
}

pub(crate) fn standard(mut provider: Arc<Provider>) -> Arc<Provider> {
    Arc::make_mut(&mut Arc::make_mut(&mut provider).preferences).insert(ROUTED.into(), Value::Null);
    provider
}

pub(crate) fn is_accelerated(provider: &Provider) -> bool {
    provider
        .preferences
        .get(ROUTED)
        .is_some_and(Value::is_string)
}

pub(crate) fn is_standard(provider: &Provider) -> bool {
    provider.preferences.get(ROUTED).is_some_and(Value::is_null)
}

pub(crate) fn strip_for_standard(
    payload: &mut serde_json::Map<String, Value>,
    provider: &Provider,
) {
    if is_standard(provider) {
        payload.remove("service_tier");
    }
}

// A known tier rejection is specific to the accelerated attempt. Leave other
// 400s to the existing shared 400 retry budget (including malformed inputs).
pub(crate) fn rejected(provider: &Provider, detail: &str) -> bool {
    if !is_accelerated(provider) {
        return false;
    }
    let mut parsed = match serde_json::from_str::<Value>(detail) {
        Ok(value) => value,
        Err(_) => return false,
    };
    for _ in 0..3 {
        let error = parsed
            .get("error")
            .or_else(|| parsed.get("detail"))
            .unwrap_or(&parsed);
        if error["param"] == "service_tier"
            || matches!(
                error["code"].as_str(),
                Some(
                    "unsupported_service_tier"
                        | "invalid_service_tier"
                        | "service_tier_unavailable"
                )
            )
        {
            return true;
        }
        let Some(nested) = error
            .as_str()
            .or_else(|| error["message"].as_str())
            .and_then(|value| serde_json::from_str(value).ok())
        else {
            break;
        };
        parsed = nested;
    }
    false
}

pub(crate) fn endpoint(provider: &Provider, model: &str) -> Option<String> {
    if !crate::routing::filters::provider_accepts_request_type(provider, None) {
        return None;
    }
    wire_endpoint(provider, model)
}

fn wire_endpoint(provider: &Provider, model: &str) -> Option<String> {
    probe_endpoint(provider, model, ENDPOINT)
}

pub(crate) fn probe_endpoint(provider: &Provider, model: &str, endpoint: &str) -> Option<String> {
    let engine = provider.engine.as_ref();
    if !matches!(engine, "gpt" | "codex")
        || provider
            .excluded_endpoints
            .iter()
            .any(|e| e.trim_end_matches('/').eq_ignore_ascii_case(endpoint))
        || provider
            .preferences
            .get("passthrough_request_headers")
            .is_some_and(|v| !crate::config::snapshot::endpoint_values(v).is_empty())
    {
        return None;
    }
    if provider
        .preferences
        .get("headers")
        .and_then(Value::as_object)
        .is_some_and(|headers| {
            headers.keys().any(|name| {
                matches!(
                    name.to_ascii_lowercase().as_str(),
                    "authorization"
                        | "host"
                        | "cookie"
                        | "proxy-authorization"
                        | "x-api-key"
                        | "api-key"
                )
            })
        })
    {
        return None;
    }
    // A model rewrite would invalidate the configured public-to-wire mapping.
    if provider
        .preferences
        .get("post_body_parameter_overrides")
        .is_some_and(|v| {
            v.get("model").is_some() || v.get(model).is_some_and(|p| p.get("model").is_some())
        })
    {
        return None;
    }
    let native = if endpoint == ENDPOINT {
        crate::providers::responses::normalize_upstream_url(&provider.base_url, engine, false)
    } else {
        provider.base_url.to_string()
    };
    let url = url::Url::parse(&native).ok()?;
    let generic =
        crate::providers::endpoints::replace_known_endpoint(&provider.base_url, endpoint).ok()?;
    // Both Rust execution paths must reach the same upstream address.
    if !matches!(url.scheme(), "http" | "https")
        || !url.has_host()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
        || url.query().is_some()
        || !url.path().ends_with(endpoint.trim_start_matches("/v1"))
        || url.as_str() != generic
    {
        return None;
    }
    Some(url.into())
}

pub(crate) fn binding(
    snapshot: &Snapshot,
    provider: &Provider,
    model: &str,
    url: &str,
    key: &str,
) -> String {
    let p = &provider.preferences;
    let scope = json!([
        "responses-http-v1",
        provider.name.as_ref(),
        url,
        provider.engine.as_ref(),
        model,
        provider.models.get(model),
        ResolvedAttemptPolicy::proxy(snapshot, provider),
        p.get("headers"),
        p.get("upstream_stream_mode"),
        p.get("post_body_parameter_overrides")
    ]);
    let mut hash = Sha256::new();
    hash.update(scope.to_string().as_bytes());
    hash.update([0]);
    hash.update(key.as_bytes());
    format!("{:x}", hash.finalize())
}

// Inventory fence for presenting previous results on the current channel.
pub(crate) fn inventory_scope(snapshot: &Snapshot, provider: &Provider) -> String {
    let p = &provider.preferences;
    let wire = json!([
        "responses-http-inventory-v1",
        provider.name.as_ref(),
        provider.base_url.as_ref(),
        provider.engine.as_ref(),
        serde_json::to_value(provider.models.as_ref()).unwrap_or_default(),
        provider.api_keys.first(),
        ResolvedAttemptPolicy::proxy(snapshot, provider),
        p.get("__model_upstream_protocols"),
        p.get("headers"),
        p.get("passthrough_request_headers"),
        p.get("upstream_stream_mode"),
        p.get("post_body_parameter_overrides"),
        provider.excluded_endpoints.as_ref(),
        provider.only_request_types.as_ref(),
        provider.excluded_request_types.as_ref(),
    ]);
    format!("{:x}", Sha256::digest(wire.to_string().as_bytes()))
}

pub(crate) fn is_digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|x| x.is_ascii_digit() || (b'a'..=b'f').contains(&x))
}

pub(crate) fn valid_evidence(value: &Value) -> bool {
    value.as_object().is_some_and(|m| {
        m.len() <= 2048
            && m.iter().all(|(id, v)| {
                is_digest(id)
                    && v.as_object().is_some_and(|tiers| {
                        tiers.iter().all(|(tier, ts)| {
                            matches!(tier.as_str(), "fast" | "ultrafast" | PERSISTENT)
                                && ts.as_i64().is_some_and(|time| time > 0)
                        })
                    })
            })
    })
}

pub(crate) fn valid_disabled(value: &Value) -> bool {
    value.as_object().is_some_and(|tiers| {
        tiers.iter().all(|(tier, disabled)| {
            matches!(tier.as_str(), "fast" | "ultrafast") && disabled.is_boolean()
        })
    })
}

pub(crate) fn disabled(provider: &Provider, tier: Tier) -> bool {
    provider
        .preferences
        .get(DISABLED)
        .and_then(|v| v.get(tier.wire()))
        .and_then(Value::as_bool)
        == Some(true)
}

pub(crate) fn restrict(
    snapshot: &Snapshot,
    model: &str,
    mut provider: Arc<Provider>,
    tier: Tier,
    now: i64,
) -> Option<Arc<Provider>> {
    if disabled(&provider, tier) {
        return None;
    }
    let keys: Vec<_> = qualified_keys(snapshot, &provider, model, tier, now)?
        .cloned()
        .collect();
    if keys.is_empty() {
        return None;
    }
    let selected = Arc::make_mut(&mut provider);
    selected.api_keys = Arc::new(keys);
    Arc::make_mut(&mut selected.preferences).insert(ROUTED.into(), json!(tier.wire()));
    Some(provider)
}

pub(crate) fn persistent_request(
    facts: &crate::routing::context::RequestFacts,
    provider: &Provider,
) -> bool {
    facts.endpoint == ENDPOINT
        && facts.request_type != Some("compaction")
        && facts.reasoning_effort.as_deref() == Some(PERSISTENT_EFFORT)
        && (facts.model == PERSISTENT_MODEL
            || provider
                .models
                .get(&facts.model)
                .is_some_and(|model| model == PERSISTENT_MODEL))
}

pub(crate) fn persistent_endpoint(provider: &Provider, model: &str) -> Option<String> {
    if provider.models.get(model)?.as_str() != PERSISTENT_MODEL {
        return None;
    }
    let mut probe =
        serde_json::Map::from_iter([("reasoning".into(), json!({"effort": PERSISTENT_EFFORT}))]);
    crate::providers::overrides::apply_overrides(&mut probe, provider, model);
    if probe.get("reasoning_effort").is_some()
        || probe.get("reasoning")?.get("effort")?.as_str()? != PERSISTENT_EFFORT
    {
        return None;
    }
    endpoint(provider, model)
}

// Bind evidence to the actual key and wire mapping, just as for speed tiers.
pub(crate) fn restrict_persistent(
    snapshot: &Snapshot,
    provider: Arc<Provider>,
    model: &str,
    now: i64,
) -> Option<Arc<Provider>> {
    let url = persistent_endpoint(&provider, model)?;
    let evidence = provider.preferences.get(EVIDENCE)?;
    let keys: Vec<_> = provider
        .api_keys
        .iter()
        .filter(|key| {
            !key.is_empty()
                && !key.contains(',')
                && evidence
                    .get(binding(snapshot, &provider, model, &url, key))
                    .and_then(|value| value.get(PERSISTENT))
                    .and_then(Value::as_i64)
                    .is_some_and(|at| Tier::Persistent.accepts_evidence(at, now))
        })
        .cloned()
        .collect();
    if keys.is_empty() {
        return None;
    }
    let mut provider = provider;
    Arc::make_mut(&mut provider).api_keys = Arc::new(keys);
    Some(provider)
}

pub(crate) fn supports(
    snapshot: &Snapshot,
    provider: &Provider,
    model: &str,
    tier: Tier,
    now: i64,
) -> bool {
    crate::routing::filters::provider_accepts_requested_tier(provider, None, Some(tier.wire()))
        && crate::routing::filters::provider_accepts_request_type(provider, None)
        && !disabled(provider, tier)
        && has_qualified_key(snapshot, provider, model, tier, now)
}

fn has_qualified_key(
    snapshot: &Snapshot,
    provider: &Provider,
    model: &str,
    tier: Tier,
    now: i64,
) -> bool {
    qualified_keys(snapshot, provider, model, tier, now)
        .is_some_and(|mut keys| keys.next().is_some())
}

fn qualified_keys<'a>(
    snapshot: &'a Snapshot,
    provider: &'a Provider,
    model: &'a str,
    tier: Tier,
    now: i64,
) -> Option<impl Iterator<Item = &'a String> + 'a> {
    let evidence = provider.preferences.get(EVIDENCE)?;
    let url = if crate::routing::filters::accelerated_only(provider) {
        // A receipt from a Responses probe remains valid when only compaction is allowed.
        wire_endpoint(provider, model)?
    } else {
        endpoint(provider, model)?
    };
    Some(provider.api_keys.iter().filter(move |key| {
        !key.is_empty()
            && !key.contains(',')
            && evidence
                .get(binding(snapshot, provider, model, &url, key))
                .and_then(|v| v.get(tier.wire()))
                .and_then(Value::as_i64)
                .is_some_and(|at| tier.accepts_evidence(at, now))
    }))
}

// Return only route state, not bindings or raw credentials. This describes
// this provider's configuration, independent of the global routing switch.
pub(crate) fn routing_state(snapshot: &Snapshot, provider: &Arc<Provider>, now: i64) -> Value {
    let mut result = serde_json::Map::new();
    let evidence = provider.preferences.get(EVIDENCE);
    for tier in Tier::ALL {
        let has_evidence = evidence.is_some_and(|e| {
            e.as_object().is_some_and(|o| {
                o.values().any(|v| {
                    v.get(tier.wire())
                        .and_then(Value::as_i64)
                        .is_some_and(|at| tier.accepts_evidence(at, now))
                })
            })
        }) && provider.models.keys().any(|model| {
            has_qualified_key(
                snapshot,
                &crate::config::model_protocol::effective(provider.clone(), model),
                model,
                tier,
                now,
            )
        });
        let state = match (disabled(provider, tier), has_evidence) {
            (true, true) => "disabled_verified",
            (true, false) => "disabled",
            (false, true) => "enabled",
            (false, false) => "unconfigured",
        };
        result.insert(tier.wire().into(), json!(state));
    }
    Value::Object(result)
}

// Portable receipts are issued only for plain Responses channels. Transfer
// still requires the same authenticated destination, wire model, protocol,
// proxy and streaming behavior. Provider names and public aliases are not
// wire inputs; routing evidence itself remains bound to those names.
pub(crate) fn compatibility(
    snapshot: &Snapshot,
    provider: &Provider,
    model: &str,
    url: &str,
    key: &str,
) -> Option<String> {
    if [
        "headers",
        "post_body_parameter_overrides",
        "passthrough_request_headers",
    ]
    .iter()
    .any(|field| provider.preferences.get(*field).is_some())
    {
        return None;
    }
    let upstream = provider.models.get(model)?;
    let stream = crate::providers::stream_mode::stream_only(provider, model, upstream)
        || crate::providers::responses::provider_stream_override(provider)
            .unwrap_or(provider.engine.as_ref() == "codex");
    let wire = json!([
        "responses-portable-v1",
        url,
        provider.engine.as_ref(),
        upstream,
        ResolvedAttemptPolicy::proxy(snapshot, provider),
        stream
    ]);
    let mut hash = Sha256::new();
    hash.update(wire.to_string().as_bytes());
    hash.update([0]);
    hash.update(key.as_bytes());
    Some(format!("{:x}", hash.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persistent_receipts_do_not_age_out_with_speed_tiers() {
        let now = 1_798_184_163;
        for tier in [Tier::Persistent, Tier::Fast, Tier::Ultrafast] {
            assert!(!tier.accepts_evidence(0, now));
            assert!(!tier.accepts_evidence(now + 1, now));
            assert!(tier.accepts_evidence(now, now));
            assert!(tier.accepts_evidence(now - SPEED_TIER_TTL + 1, now));
            for at in [now - SPEED_TIER_TTL, 1] {
                assert_eq!(tier.accepts_evidence(at, now), tier == Tier::Persistent);
            }
        }
    }
}
