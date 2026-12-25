//! A request pins a drain epoch before reading any provider, including probes.
//! Each key decision still consults the current policy, so a stale plan cannot
//! start using a retired key. The guard outlives the response headers.
use crate::config::{
    discovery::{discovered_model_ids, provider_models_url},
    snapshot::{Provider, Snapshot},
};
use crate::observability::billing::billing_base;
use crate::routing::attempt_policy::ResolvedAttemptPolicy;
use crate::runtime::context::AppState;
use crate::storage::facts::now_ms;
use axum::body::Body;
use bytes::Bytes;
use http_body::{Body as HttpBody, Frame, SizeHint};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
    time::Duration,
};

#[derive(Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Policy {
    generation: u64,
    #[serde(default)]
    aliases: BTreeMap<String, String>,
    #[serde(default)]
    retired: BTreeSet<String>,
    rollout: Option<Rollout>,
}

#[derive(Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Rollout {
    operation: String,
    revision: u64,
    site: String,
    providers: BTreeMap<String, usize>,
    previous: String,
    candidate: String,
    weight: u8,
}

fn fingerprint(secret: &str) -> String {
    hex::encode(Sha256::digest(secret.as_bytes()))
}
fn valid_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

#[derive(Default)]
struct State {
    policy: Policy,
    seq: u64,
    active: BTreeMap<u64, u64>,
    check: &'static str,
    last_drained: i64,
    draw: u64,
}
#[derive(Clone, Default)]
pub(crate) struct Registry(Arc<Mutex<State>>);

pub(crate) struct Guard {
    registry: Registry,
    generation: u64,
    candidate: Mutex<Option<bool>>,
}
impl Drop for Guard {
    fn drop(&mut self) {
        let mut s = self.registry.0.lock().unwrap();
        if let Some(count) = s.active.get_mut(&self.generation) {
            *count -= 1;
            if *count == 0 {
                s.active.remove(&self.generation);
                if self.generation < s.policy.generation {
                    s.last_drained = now_ms();
                }
            }
        }
    }
}
impl Registry {
    pub fn enter(&self) -> Arc<Guard> {
        let mut s = self.0.lock().unwrap();
        let generation = s.policy.generation;
        *s.active.entry(generation).or_default() += 1;
        Arc::new(Guard {
            registry: self.clone(),
            generation,
            candidate: Mutex::new(None),
        })
    }
    pub fn report(&self) -> Value {
        let mut s = self.0.lock().unwrap();
        s.seq += 1;
        let active: u64 = s.active.range(..s.policy.generation).map(|(_, n)| n).sum();
        let current = s.policy.rollout.as_ref();
        let slot = current
            .filter(|r| r.weight == 100)
            .map(|r| r.previous.clone());
        let mut report = json!({"protocol":1,"generation":s.policy.generation,"seq":s.seq,
            "operation":current.map(|r|r.operation.as_str()).unwrap_or(""),
            "weight":current.map(|r|r.weight).unwrap_or(0),
            "check":s.check,"draining":active,"last_drained_ms":s.last_drained,"sample_ms":now_ms()});
        drop(s);
        if let Some(slot) = slot {
            report["draining"] = json!(active + crate::providers::video::active_video_tasks(&slot));
        }
        report
    }
    // Stop assigning *new* canary work on this instance immediately. The
    // original attempt keeps its existing retry and billing semantics.
    pub fn observe_response(&self, secret: &str, status: u16) {
        if !matches!(status, 401 | 403 | 429) {
            return;
        }
        let mut s = self.0.lock().unwrap();
        if s.policy
            .rollout
            .as_ref()
            .is_some_and(|r| r.candidate == secret && r.weight > 0)
        {
            s.check = if status == 429 { "limited" } else { "rejected" };
        }
    }
    pub fn bucket(&self, key: &str) -> String {
        let id = fingerprint(key);
        self.0
            .lock()
            .unwrap()
            .policy
            .aliases
            .get(&id)
            .cloned()
            .unwrap_or(id)
    }

    // Availability checks must not consume a rollout sample or pin a request.
    pub(crate) fn eligible(&self, provider: &Provider, key: &str) -> bool {
        let s = self.0.lock().unwrap();
        let id = fingerprint(key);
        !s.policy.retired.contains(&id)
            && s.policy.rollout.as_ref().is_none_or(|r| {
                id != r.previous
                    || (r.providers.contains_key(provider.name.as_ref())
                        && billing_base(&provider.base_url) == r.site)
            })
    }

    // Called only inside the already chosen slot. Do not add scheduling weight,
    // or change the identity used for rate admission on a same-key repair.
    pub fn select(&self, provider: &Provider, key: &str, guard: Option<&Guard>) -> Option<String> {
        let mut s = self.0.lock().unwrap();
        if s.policy.rollout.is_none() && s.policy.retired.is_empty() {
            return Some(key.to_owned());
        }
        let id = fingerprint(key);
        if s.policy.retired.contains(&id) {
            return None;
        }
        let Some(ref r) = s.policy.rollout else {
            return Some(key.to_owned());
        };
        if id != r.previous {
            return Some(key.to_owned());
        }
        if !r.providers.contains_key(provider.name.as_ref())
            || billing_base(&provider.base_url) != r.site
        {
            return None;
        }
        if r.weight == 100 {
            return Some(r.candidate.clone());
        }
        if r.weight == 0 || s.check != "ready" {
            return Some(key.to_owned());
        }
        let (percent, candidate) = (r.weight, r.candidate.clone());
        let request = guard?;
        // Space samples evenly, including partial windows on small replicas.
        // Keep the decision stable across repairs and parallel provider plans.
        let selected = *request.candidate.lock().unwrap().get_or_insert_with(|| {
            s.draw += u64::from(percent);
            if s.draw < 100 {
                return false;
            }
            s.draw -= 100;
            true
        });
        Some(if selected { candidate } else { key.to_owned() })
    }

    pub(crate) fn bound_video_key(&self, provider: &Provider, slot: &str) -> Option<String> {
        let s = self.0.lock().unwrap();
        if s.policy.retired.contains(slot) {
            return None;
        }
        if let Some(key) = provider
            .api_keys
            .iter()
            .find(|key| fingerprint(key) == slot)
        {
            return Some(key.clone());
        }
        let rollout = s.policy.rollout.as_ref()?;
        (rollout.providers.contains_key(provider.name.as_ref())
            && billing_base(&provider.base_url) == rollout.site
            && fingerprint(&rollout.candidate) == slot)
            .then(|| rollout.candidate.clone())
    }

    pub(crate) fn policy(&self) -> Policy {
        self.0.lock().unwrap().policy.clone()
    }

    pub fn accepts(&self, policy: &Policy) -> bool {
        let s = self.0.lock().unwrap();
        if s.policy.generation == policy.generation {
            return &s.policy == policy;
        }
        policy.generation > s.policy.generation
            && s.policy.retired.is_subset(&policy.retired)
            && policy.retired.iter().all(|h| valid_digest(h))
            && policy
                .aliases
                .iter()
                .all(|(k, v)| valid_digest(k) && valid_digest(v))
            && s.policy
                .aliases
                .iter()
                .all(|(k, v)| policy.aliases.get(k) == Some(v))
    }

    pub fn needs_install(&self, policy: &Policy) -> bool {
        let s = self.0.lock().unwrap();
        &s.policy != policy || s.check == "staging"
    }

    pub fn install(&self, policy: Policy, check: &'static str) {
        let mut s = self.0.lock().unwrap();
        let same_candidate = s
            .policy
            .rollout
            .as_ref()
            .zip(policy.rollout.as_ref())
            .is_some_and(|(a, b)| a.operation == b.operation && a.candidate == b.candidate);
        if !same_candidate {
            s.draw = 0;
        }
        if !same_candidate || !matches!(s.check, "rejected" | "limited") {
            s.check = check;
        }
        s.policy = policy;
        s.last_drained = now_ms();
    }
}

impl Policy {
    pub(crate) fn recovery_generation(&self) -> Option<u64> {
        self.rollout.is_none().then_some(self.generation)
    }

    pub fn staged(&self) -> Option<Self> {
        if self.rollout.as_ref()?.weight != 0 {
            return None;
        }
        let mut desired = self.clone();
        desired.rollout.as_mut()?.weight = 100;
        Some(desired)
    }
    pub fn verify(&self, snapshot: &Snapshot, revision: u64) -> Result<(), ()> {
        if self.retired.is_empty() && self.rollout.is_none() {
            return Ok(());
        }
        let mut matches = BTreeMap::new();
        let mut next = String::new();
        if let Some(r) = &self.rollout {
            next = fingerprint(&r.candidate);
            let root = self.aliases.get(&r.previous).unwrap_or(&r.previous);
            // Credit-only commits may advance the document while the rotation
            // generation stays fixed. Always recheck the entire key graph.
            if r.revision == 0
                || r.revision > revision
                || r.operation.is_empty()
                || r.providers.is_empty()
                || r.candidate.is_empty()
                || r.candidate.len() > 8192
                || !r
                    .candidate
                    .bytes()
                    .all(|c| c.is_ascii_graphic() && !matches!(c, b',' | b'$' | b'*'))
                || !matches!(r.weight, 0 | 1 | 10 | 100)
                || !valid_digest(&r.previous)
                || next == r.previous
                || self.retired.contains(&next)
                || self.aliases.get(&next) != Some(root)
                || !r.site.starts_with("https://")
            {
                return Err(());
            }
        }
        for p in snapshot.providers.iter() {
            for (i, key) in p.api_keys.iter().enumerate() {
                let id = fingerprint(key);
                if self.retired.contains(&id) {
                    return Err(());
                }
                let Some(r) = &self.rollout else { continue };
                if id != r.previous && id != next {
                    continue;
                }
                if (r.weight == 100) != (id == next)
                    || billing_base(&p.base_url) != r.site
                    || matches!(
                        p.engine.as_ref(),
                        "callxyq" | "lingjing" | "vertex" | "aws" | "bedrock"
                    )
                    || matches.insert(p.name.to_string(), i).is_some()
                {
                    return Err(());
                }
            }
        }
        if self
            .rollout
            .as_ref()
            .is_some_and(|r| r.providers != matches)
        {
            return Err(());
        }
        Ok(())
    }

    pub async fn preflight(&self, state: &AppState, snapshot: &Snapshot) -> &'static str {
        let Some(r) = &self.rollout else {
            return "idle";
        };
        // Preflight only a staged candidate, never stall an already committed
        // cutover or cold start on a third-party catalog outage.
        if r.weight != 0 {
            return "ready";
        }
        let mut catalogs = BTreeMap::new();
        for (name, index) in &r.providers {
            let p = &snapshot.providers_by_name[name.as_str()];
            if p.preferences
                .contains_key(crate::routing::service_tier::EVIDENCE)
                || p.preferences.contains_key("headers")
                || p.api_keys[*index].contains(',')
            {
                return "policy_unsupported";
            }
            let proxy = ResolvedAttemptPolicy::proxy(snapshot, p);
            let Ok(url) = provider_models_url(&p.base_url) else {
                return "destination";
            };
            if url.query().is_some()
                || url.fragment().is_some()
                || url.scheme() != "https"
                || url.as_str() != format!("{}/v1/models", r.site)
            {
                return "destination";
            }
            if !catalogs.contains_key(&proxy) {
                let Ok(client) = state
                    .interactions_client(proxy.as_deref(), false, Some(Duration::from_secs(4)))
                    .await
                else {
                    return "connection";
                };
                let mut ids = None;
                for secret in [&p.api_keys[*index], &r.candidate] {
                    let Ok(mut response) = client
                        .get(url.clone())
                        .bearer_auth(secret)
                        .timeout(Duration::from_secs(5))
                        .send()
                        .await
                    else {
                        return "connection";
                    };
                    if !response.status().is_success() {
                        return "catalog_rejected";
                    }
                    let mut bytes = Vec::new();
                    loop {
                        match response.chunk().await {
                            Ok(Some(chunk)) if bytes.len() + chunk.len() <= 4 * 1024 * 1024 => {
                                bytes.extend_from_slice(&chunk)
                            }
                            Ok(None) => break,
                            _ => return "catalog_invalid",
                        }
                    }
                    let Ok(doc) = serde_json::from_slice(&bytes) else {
                        return "catalog_invalid";
                    };
                    let models = discovered_model_ids(&doc);
                    if models.is_empty() || ids.as_ref().is_some_and(|first| first != &models) {
                        return "catalog_changed";
                    }
                    ids = Some(models);
                }
                catalogs.insert(proxy.clone(), ids.unwrap_or_default());
            }
            if p.models.values().any(|m| !catalogs[&proxy].contains(m)) {
                return "missing_model";
            }
        }
        "ready"
    }
}

impl Guard {
    pub fn attach(self: Arc<Self>, body: Body) -> Body {
        Body::new(GuardedBody { body, _guard: self })
    }
}
struct GuardedBody {
    body: Body,
    _guard: Arc<Guard>,
}
impl HttpBody for GuardedBody {
    type Data = Bytes;
    type Error = axum::Error;
    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        Pin::new(&mut self.body).poll_frame(cx)
    }
    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }
    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::compiler::compile_config_document;
    use crate::runtime::{scheduling::ProviderKeySelection, state::GatewayRuntime};
    use axum::body::to_bytes;

    fn rotation(generation: u64, weight: u8) -> Policy {
        let previous = fingerprint("fixture-previous");
        let candidate = "fixture-candidate".to_string();
        Policy {
            generation,
            aliases: BTreeMap::from([(fingerprint(&candidate), previous.clone())]),
            retired: BTreeSet::new(),
            rollout: Some(Rollout {
                operation: "rotation".into(),
                revision: if weight == 100 { 2 } else { 1 },
                site: "https://fixture.invalid".into(),
                providers: BTreeMap::from([("chat".into(), 0), ("responses".into(), 1)]),
                previous,
                candidate,
                weight,
            }),
        }
    }
    async fn graph(rt: &GatewayRuntime, key: &str) -> Arc<Snapshot> {
        let config=compile_config_document(json!({"providers":[
     {"provider":"chat","api":key,"model":["m"],"base_url":"https://fixture.invalid/v1/chat/completions","preferences":{"api_key_rate_limit":"1/min"}},
     {"provider":"responses","api":["independent-key",key],"model":["m"],"base_url":"https://fixture.invalid/v1/responses"}
    ],"api_keys":[{"api":"fixture-caller","model":["all"]}]}),true).unwrap();
        rt.build_snapshot(GatewayRuntime::decode_snapshot(&config).unwrap())
            .await
    }

    #[tokio::test]
    async fn verifies_every_reference_and_fences_stale_bundles() {
        let rt = GatewayRuntime::new();
        let old = graph(&rt, "fixture-previous").await;
        let new = graph(&rt, "fixture-candidate").await;
        let staged = rotation(1, 0);
        assert!(rt.upstream.accepts(&staged));
        assert!(staged.verify(&old, 1).is_ok());
        assert!(staged.verify(&old, 2).is_ok());
        assert!(staged.verify(&old, 0).is_err());
        let mut wrong = staged.clone();
        wrong.rollout.as_mut().unwrap().providers.remove("chat");
        assert!(wrong.verify(&old, 1).is_err());
        let cut = rotation(4, 100);
        assert!(cut.verify(&new, 2).is_ok());
        assert!(cut.verify(&old, 2).is_err());
        rt.upstream.install(cut.clone(), "ready");
        assert!(!rt.upstream.accepts(&staged));
        assert!(!rt.upstream.accepts(&rotation(4, 1)));
        let mut retired = cut;
        retired.generation += 1;
        retired.rollout = None;
        retired.retired.insert(fingerprint("fixture-previous"));
        assert!(retired.verify(&old, 1).is_err());
        assert!(retired.verify(&new, 2).is_ok());
        rt.upstream.install(retired.clone(), "idle");
        retired.generation += 1;
        retired.retired.clear();
        assert!(!rt.upstream.accepts(&retired));
        assert!(rt
            .upstream
            .select(&old.providers[0], "fixture-previous", None)
            .is_none());
    }

    #[tokio::test]
    async fn rollout_uses_one_slot_and_preserves_one_rate_window() {
        let mut rt = GatewayRuntime::new();
        let old = graph(&rt, "fixture-previous").await;
        let shared = &old.providers[1];
        let guard = rt.upstream.enter();
        rt.upstream.install(rotation(1, 0), "ready");
        assert_eq!(
            rt.upstream
                .select(shared, "fixture-previous", Some(&guard))
                .unwrap(),
            "fixture-previous"
        );
        rt.upstream.install(rotation(2, 10), "ready");
        let mut switched = 0;
        for n in 1..=100 {
            let request = rt.upstream.enter();
            let key = rt
                .upstream
                .select(shared, "fixture-previous", Some(&request))
                .unwrap();
            assert_eq!(key == "fixture-candidate", n % 10 == 0);
            if key == "fixture-candidate" {
                switched += 1
            }
            assert_eq!(
                rt.upstream
                    .select(&old.providers[0], "fixture-previous", Some(&request))
                    .unwrap(),
                key
            );
            assert_eq!(
                rt.upstream
                    .select(shared, "independent-key", Some(&request))
                    .unwrap(),
                "independent-key"
            );
        }
        assert_eq!(switched, 10);
        let rated = &old.providers[0];
        rt.upstream_guard = Some(guard);
        rt.reserve_provider_repair(rated, "m", "fixture-previous")
            .await
            .unwrap()
            .unwrap()
            .commit();
        rt.upstream.install(rotation(3, 100), "ready");
        assert!(matches!(
            rt.select_provider_key(rated, "m", "/v1/chat/completions")
                .await,
            ProviderKeySelection::KeysRateLimited
        ));
        assert!(rt
            .reserve_provider_repair(rated, "m", "fixture-candidate")
            .await
            .is_err());
        assert_eq!(
            rt.upstream
                .select(shared, "fixture-previous", None)
                .unwrap(),
            "fixture-candidate"
        );
        let ProviderKeySelection::Selected(first, _) =
            rt.select_provider_key(shared, "m", "/v1/responses").await
        else {
            panic!("independent slot missing")
        };
        let ProviderKeySelection::Selected(second, _) =
            rt.select_provider_key(shared, "m", "/v1/responses").await
        else {
            panic!("rotated slot missing")
        };
        assert_eq!(
            (first.as_str(), second.as_str()),
            ("independent-key", "fixture-candidate")
        );
        rt.scheduling
            .health
            .lock()
            .await
            .block_test_key(shared, rt.upstream.bucket("fixture-previous"));
        assert!(rt
            .reserve_provider_repair(shared, "m", "fixture-candidate")
            .await
            .is_err());
        assert!(rt
            .reserve_provider_repair(shared, "m", "independent-key")
            .await
            .is_ok());
    }

    #[tokio::test]
    async fn credential_rejection_stops_canaries_across_delayed_expansion() {
        let rt = GatewayRuntime::new();
        let old = graph(&rt, "fixture-previous").await;
        rt.upstream.install(rotation(2, 1), "ready");
        rt.upstream.observe_response("independent-key", 401);
        assert_eq!(rt.upstream.report()["check"], "ready");
        rt.upstream.observe_response("fixture-candidate", 403);
        rt.upstream.install(rotation(3, 10), "ready");
        assert_eq!(rt.upstream.report()["check"], "rejected");
        for _ in 0..100 {
            let request = rt.upstream.enter();
            assert_eq!(
                rt.upstream
                    .select(&old.providers[0], "fixture-previous", Some(&request))
                    .as_deref(),
                Some("fixture-previous")
            );
        }
    }
    #[tokio::test]
    async fn queued_work_streams_and_cancellation_survive_cutover() {
        let registry = Registry::default();
        let pending = registry.enter();
        let running = registry.enter().attach(Body::from("data: [DONE]\n\n"));
        let cancelled = registry.enter().attach(Body::from("payload"));
        let repair = pending.clone();
        registry.install(rotation(1, 100), "ready");
        let next = registry.enter();
        assert_eq!(registry.report()["draining"], 3);
        drop(cancelled);
        assert_eq!(registry.report()["draining"], 2);
        drop(pending);
        assert_eq!(registry.report()["draining"], 2);
        let data = to_bytes(running, 1024).await.unwrap();
        assert_eq!(&data[..], b"data: [DONE]\n\n");
        assert_eq!(registry.report()["draining"], 1);
        drop(repair);
        let report = registry.report();
        assert_eq!(report["draining"], 0);
        assert!(!report.to_string().contains("fixture-candidate"));
        drop(next);
    }
}
