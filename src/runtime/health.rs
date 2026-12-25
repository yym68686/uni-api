//! Shared health is keyed by destination and credential set, not a mutable
//! provider label alone. Request-local evidence never uses client-supplied IDs.
use super::scheduling::{
    cooldown_deadline, cooldown_seconds, provider_model_circuit_open_period,
    provider_model_circuit_threshold, provider_model_circuit_window, retry_after_seconds,
    CooldownScope,
};
use super::state::GatewayRuntime;
use crate::config::snapshot::Provider;
use crate::routing::{
    health::{classify, Fault},
    types::FailedRoute,
};
use axum::http::HeaderMap;
use serde_json::json;
use std::{
    collections::{HashMap, HashSet, VecDeque},
    hash::{DefaultHasher, Hash, Hasher},
    sync::{Arc, Mutex, Weak},
};
use tokio::time::Instant;

pub(crate) struct Request {
    pub(crate) id: String,
    pub(crate) trace: String,
    pub(crate) started: Instant,
    unavailable: std::sync::atomic::AtomicU8,
    diagnostic: bool,
    trial_used: std::sync::atomic::AtomicBool,
    votes: Mutex<HashSet<Route>>,
    failed_keys: Mutex<HashSet<(u64, String)>>,
}
impl Request {
    pub(crate) fn new(id: &str, headers: &HeaderMap) -> Arc<Self> {
        Arc::new(Self {
            id: id.to_owned(),
            trace: crate::upstream::generic::trace_id(headers, id),
            started: Instant::now(),
            unavailable: Default::default(),
            diagnostic: headers.contains_key(crate::routing::planner::TARGET_PROVIDER_HEADER),
            trial_used: Default::default(),
            votes: Mutex::default(),
            failed_keys: Mutex::default(),
        })
    }
}

pub(super) type Route = (u64, String);
pub(super) fn route_key(provider: &Provider, model: &str) -> Route {
    (identity(provider), model.to_owned())
}
fn identity(p: &Provider) -> u64 {
    // Do not store secret material or expose the internal lookup hash.
    let mut h = DefaultHasher::new();
    (
        &p.name,
        &p.base_url,
        &p.engine,
        &p.api_keys,
        &p.project_id,
        &p.client_email,
        &p.private_key,
        &p.aws_access_key,
        &p.aws_secret_key,
        &p.aws_session_token,
        &p.cf_account_id,
        &p.region,
    )
        .hash(&mut h);
    p.engine_mode.hash(&mut h);
    h.finish()
}

#[derive(Clone)]
struct Block {
    until: Instant,
    id: String,
    scope: &'static str,
    class: &'static str,
}
impl Block {
    fn live(&self, now: Instant) -> bool {
        self.until > now
    }
}

#[derive(Default, Clone)]
struct RouteState {
    shared: Option<Block>,
    // The weak owner releases the single trial on cancellation as well as completion.
    trial: Weak<Request>,
    retry_at: Option<Instant>,
    circuit: Option<Block>,
    endpoints: HashMap<String, Block>,
    keys: HashMap<String, Block>,
    history: VecDeque<Instant>,
}
impl RouteState {
    fn blocked(&self, endpoint: &str, now: Instant) -> Option<(&Block, CooldownScope)> {
        if let Some(b) = self
            .circuit
            .iter()
            .chain(self.shared.iter())
            .filter(|b| b.live(now))
            .max_by_key(|b| b.until)
        {
            return Some((b, CooldownScope::Channel));
        }
        self.endpoints
            .get(endpoint.trim_end_matches('/'))
            .filter(|b| b.live(now))
            .map(|b| (b, CooldownScope::Endpoint))
    }
    fn prune(&mut self, now: Instant) -> bool {
        self.shared = self.shared.take().filter(|v| v.live(now));
        self.circuit = self.circuit.take().filter(|v| v.live(now));
        self.endpoints.retain(|_, v| v.live(now));
        self.keys.retain(|_, v| v.live(now));
        self.expire_history(now);
        self.shared.is_some()
            || self.circuit.is_some()
            || !self.endpoints.is_empty()
            || !self.keys.is_empty()
            || !self.history.is_empty()
    }
    fn expire_history(&mut self, now: Instant) {
        let window = provider_model_circuit_window();
        while self
            .history
            .front()
            .is_some_and(|t| now.saturating_duration_since(*t) >= window)
        {
            self.history.pop_front();
        }
    }
}

#[derive(Default, Clone)]
pub(crate) struct Health {
    routes: HashMap<Route, RouteState>,
    credentials: HashMap<Route, Block>,
    writes: usize,
}
impl Health {
    #[cfg(test)]
    pub(crate) fn block_test_key(&mut self, p: &Provider, bucket: String) {
        self.credentials.insert(
            (identity(p), bucket),
            Block {
                until: cooldown_deadline(60.).unwrap(),
                id: "test".into(),
                scope: "key",
                class: "fixture",
            },
        );
    }
    fn sweep(&mut self, now: Instant) {
        self.writes = self.writes.wrapping_add(1);
        if self.writes % 256 == 0 {
            self.prune_idle(now);
        }
    }
    pub(super) fn prune_idle(&mut self, now: Instant) {
        self.routes.retain(|_, v| v.prune(now));
        self.credentials.retain(|_, v| v.live(now));
    }
    fn key_block(&self, route: &Route, bucket: String, now: Instant) -> Option<&Block> {
        let specific = self.routes.get(route).and_then(|r| r.keys.get(&bucket));
        let all = self.credentials.get(&(route.0, bucket));
        specific
            .into_iter()
            .chain(all)
            .filter(|b| b.live(now))
            .max_by_key(|b| b.until)
    }
    pub(crate) fn catalog(
        &self,
        runtime: &GatewayRuntime,
        p: &Provider,
        model: &str,
        endpoint: &str,
        now: Instant,
    ) -> Option<&'static str> {
        let route = (identity(p), model.to_owned());
        if let Some((_, scope)) = self
            .routes
            .get(&route)
            .and_then(|r| r.blocked(endpoint, now))
        {
            return Some(match scope {
                CooldownScope::Channel => "channel_cooldown",
                CooldownScope::Endpoint => "endpoint_cooldown",
            });
        }
        if !p.api_keys.is_empty()
            && p.api_keys.iter().all(|k| {
                self.key_block(&route, runtime.upstream.bucket(k), now)
                    .is_some()
            })
        {
            return Some("keys_cooldown");
        }
        None
    }
}

impl GatewayRuntime {
    pub(super) fn note_unavailable(&self, selection: &super::scheduling::ProviderKeySelection) {
        use super::scheduling::ProviderKeySelection::*;
        let Some(request) = &self.health_request else {
            return;
        };
        let flag = match selection {
            Cooling(_) => 1,
            NoProviderKey | AllKeysCooling => 2,
            KeysRateLimited => 4,
            Selected(..) => return,
        };
        request
            .unavailable
            .fetch_or(flag, std::sync::atomic::Ordering::Relaxed);
    }
    pub(crate) fn exhausted_reason(&self, attempted: bool, status: u16) -> &'static str {
        if attempted {
            return if status == 429 {
                "upstream_http_429"
            } else {
                "no_successful_channel"
            };
        }
        match self
            .health_request
            .as_ref()
            .map(|r| r.unavailable.load(std::sync::atomic::Ordering::Relaxed))
        {
            Some(1) => "channels_cooling",
            Some(2) => "keys_unavailable",
            Some(4) => "keys_rate_limited",
            _ => "no_successful_channel",
        }
    }

    pub(crate) fn observe_credential(
        &self,
        secret: &str,
        endpoint: &str,
        status: u16,
        detail: &str,
    ) {
        if !self.is_diagnostic()
            && matches!(status, 401 | 403 | 429)
            && classify(endpoint, status, detail, false, "").credential()
        {
            self.upstream.observe_response(secret, status);
        }
    }
    pub(crate) fn is_diagnostic(&self) -> bool {
        self.health_request.as_ref().is_some_and(|r| r.diagnostic)
    }

    fn health_trace(
        &self,
        provider: &Provider,
        model: &str,
        endpoint: &str,
        b: &Block,
        write: Option<(&FailedRoute<'_>, usize)>,
    ) {
        let Some(ctx) = &self.health_request else {
            return;
        };
        let remaining = b
            .until
            .saturating_duration_since(Instant::now())
            .as_millis();
        let mut detail = json!({"cooldown_id":b.id,"cooldown_scope":b.scope,"failure_class":b.class,
            "expires_at_ms":super::clock::unix_millis()+remaining});
        if let Some((failure, votes)) = write {
            detail["attempt_status_code"] = json!(failure.status);
            detail["distinct_failed_requests"] = json!(votes);
            detail["cooldown_ms"] = json!(remaining);
        }
        crate::observability::request_trace::emit(json!({
            "request_id":ctx.id,"trace_id":ctx.trace,"provider":provider.name.as_ref(),
            "upstream_model":model,"endpoint":endpoint,
            "attempt_id":write.map(|(f,_)|f.attempt_id),
            "stage":if write.is_some(){"cooldown_started"}else{"cooldown_hit"},
            "trace_detail":detail
        }));
    }

    // A last-resort trial may bypass only a soft service failure. Endpoint,
    // model, quota and key restrictions remain in force, including concurrent ones.
    pub(super) async fn trial_due(&self, route: &Route) -> bool {
        if self
            .health_request
            .as_ref()
            .is_none_or(|r| r.diagnostic || r.trial_used.load(std::sync::atomic::Ordering::Relaxed))
        {
            return false;
        }
        let health = self.scheduling.health.lock().await;
        let now = Instant::now();
        health.routes.get(route).is_some_and(|r| {
            r.shared
                .as_ref()
                .is_some_and(|b| b.live(now) && b.class == Fault::Service.label())
                && r.retry_at.is_some_and(|at| at <= now)
                && r.trial.upgrade().is_none()
        })
    }

    pub(super) async fn claim_service_trial(&self, route: &Route, endpoint: &str) -> bool {
        let Some(request) = self.health_request.as_ref().filter(|r| !r.diagnostic) else {
            return false;
        };
        let mut health = self.scheduling.health.lock().await;
        let Some(entry) = health.routes.get_mut(route) else {
            return false;
        };
        let now = Instant::now();
        if !entry
            .shared
            .as_ref()
            .is_some_and(|b| b.live(now) && b.class == Fault::Service.label())
            || entry.circuit.as_ref().is_some_and(|b| b.live(now))
            || entry
                .endpoints
                .get(endpoint.trim_end_matches('/'))
                .is_some_and(|b| b.live(now))
            || entry.retry_at.is_some_and(|at| at > now)
            || entry.trial.upgrade().is_some()
        {
            return false;
        }
        if request
            .trial_used
            .swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            return false;
        }
        entry.trial = Arc::downgrade(request);
        entry.retry_at = Some(now + std::time::Duration::from_secs(2));
        true
    }

    pub(super) async fn channel_block(
        &self,
        p: &Provider,
        route: &Route,
        endpoint: &str,
    ) -> Option<CooldownScope> {
        let (block, scope) = {
            let state = self.scheduling.health.lock().await;
            let (b, s) = state.routes.get(route)?.blocked(endpoint, Instant::now())?;
            (b.clone(), s)
        };
        self.health_trace(p, &route.1, endpoint, &block, None);
        Some(scope)
    }
    pub(super) async fn key_blocked(
        &self,
        p: &Provider,
        route: &Route,
        endpoint: &str,
        key: &str,
    ) -> bool {
        let bucket = self.upstream.bucket(key);
        if self.health_request.as_ref().is_some_and(|r| {
            let failed = r.failed_keys.lock().unwrap();
            !failed.is_empty() && failed.contains(&(route.0, bucket.clone()))
        }) {
            return true;
        }
        let b = self
            .scheduling
            .health
            .lock()
            .await
            .key_block(route, bucket, Instant::now())
            .cloned();
        if let Some(block) = b {
            self.health_trace(p, &route.1, endpoint, &block, None);
            return true;
        }
        false
    }

    pub(crate) async fn reset_route_failure(&self, p: &Provider, model: &str) {
        if self.is_diagnostic() {
            return;
        }
        let mut state = self.scheduling.health.lock().await;
        if !state.routes.is_empty() {
            if let Some(route) = state.routes.get_mut(&(identity(p), model.to_owned())) {
                route.history.clear();
                if self
                    .health_request
                    .as_ref()
                    .is_some_and(|request| route.trial.ptr_eq(&Arc::downgrade(request)))
                {
                    route.shared = None;
                    route.trial = Weak::new();
                    route.retry_at = None;
                }
            }
        }
    }

    pub(crate) async fn cool_failed_route(&self, failure: FailedRoute<'_>) -> bool {
        if self.is_diagnostic() {
            return false;
        }
        // Half-open is for new traffic only, never a replay of a failed attempt.
        if let Some(request) = &self.health_request {
            request
                .trial_used
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let f = &failure;
        let p = f.provider;
        let class = classify(
            f.endpoint,
            f.status,
            f.detail,
            f.provider_model_unavailable,
            f.reason,
        );
        if class == Fault::Request {
            return false;
        }
        let globals = self
            .snapshot()
            .await
            .map(|s| s.preferences.clone())
            .unwrap_or_default();
        let seconds = |key| cooldown_seconds(&p.preferences, &globals, key);
        let normal = seconds("cooldown_period");
        let route = (identity(p), f.original_model.to_owned());
        let key_only = class.credential() && p.api_keys.len() > 1;
        if !key_only && normal <= 0.0 {
            return false;
        }
        let mut notices = Vec::new();
        let mut state = self.scheduling.health.lock().await;
        let now = Instant::now();
        state.sweep(now);
        let mut issue = |scope, until, votes| {
            let block = Block {
                scope,
                until,
                id: crate::storage::facts::new_event_id("cool"),
                class: class.label(),
            };
            notices.push((block.clone(), votes));
            block
        };
        let mut retry_key = false;
        if key_only {
            let seconds = match class {
                Fault::Rate => seconds("api_key_rate_limit_cooldown_period")
                    .max(retry_after_seconds(f.detail).unwrap_or(0.0)),
                Fault::Quota => seconds("api_key_quota_cooldown_period"),
                _ => seconds("api_key_cooldown_period"),
            };
            let bucket = self.upstream.bucket(f.key);
            // A zero key TTL still permits another key for this request.
            let Some(until) = cooldown_deadline(seconds) else {
                let Some(ctx) = &self.health_request else {
                    return false;
                };
                let mut failed = ctx.failed_keys.lock().unwrap();
                failed.insert((route.0, bucket));
                return p.api_keys.iter().any(|k| {
                    let b = self.upstream.bucket(k);
                    state.key_block(&route, b.clone(), now).is_none()
                        && !failed.contains(&(route.0, b))
                });
            };
            if class == Fault::Rate {
                let slots = &mut state.routes.entry(route.clone()).or_default().keys;
                if slots.get(&bucket).is_none_or(|b| b.until < until) {
                    slots.insert(bucket, issue("key_model", until, 1));
                }
            } else {
                let key = (route.0, bucket);
                if state.credentials.get(&key).is_none_or(|b| b.until < until) {
                    state.credentials.insert(key, issue("key", until, 1));
                }
            }
            let failed = self
                .health_request
                .as_ref()
                .map(|ctx| ctx.failed_keys.lock().unwrap());
            retry_key = p.api_keys.iter().any(|k| {
                let bucket = self.upstream.bucket(k);
                state.key_block(&route, bucket.clone(), now).is_none()
                    && !failed
                        .as_ref()
                        .is_some_and(|keys| keys.contains(&(route.0, bucket)))
            });
        } else {
            let threshold = provider_model_circuit_threshold();
            let model_vote = class == Fault::Model
                && threshold > 0
                && self
                    .health_request
                    .as_ref()
                    .is_none_or(|ctx| ctx.votes.lock().unwrap().insert(route.clone()));
            if !model_vote && !f.has_alternative {
                return false;
            }
            let entry = state.routes.entry(route).or_default();
            entry.expire_history(now);
            if model_vote {
                entry.history.push_back(now);
                if entry.history.len() >= threshold {
                    if let Some(until) = now.checked_add(provider_model_circuit_open_period()) {
                        if entry.circuit.as_ref().is_none_or(|b| b.until < until) {
                            entry.circuit =
                                Some(issue("model_circuit", until, entry.history.len()));
                        }
                    }
                    entry.history.clear();
                }
            }
            if let Some(until) = cooldown_deadline(normal).filter(|_| f.has_alternative) {
                if class == Fault::Endpoint {
                    let name = f.endpoint.trim_end_matches('/');
                    if entry.endpoints.get(name).is_none_or(|b| b.until < until) {
                        entry
                            .endpoints
                            .insert(name.to_owned(), issue("endpoint", until, 1));
                    }
                } else {
                    if let Some(active) = entry.shared.as_ref().filter(|b| b.live(now)) {
                        // A longer soft failure must never hide a hard denial.
                        let hard = active.class != Fault::Service.label();
                        if (hard && class == Fault::Service)
                            || (hard == (class != Fault::Service) && active.until >= until)
                        {
                            return false;
                        }
                    }
                    entry.shared = Some(issue("provider_model", until, entry.history.len().max(1)));
                    entry.trial = Weak::new();
                    entry.retry_at = Some(now + std::time::Duration::from_secs(2));
                }
            }
        }
        drop(state);
        for (block, votes) in notices {
            self.health_trace(p, f.original_model, f.endpoint, &block, Some((f, votes)));
        }
        retry_key
    }
}

#[cfg(test)]
mod recovery_tests {
    use super::*;
    use crate::runtime::scheduling::ProviderKeySelection::*;
    use std::sync::atomic::AtomicUsize;
    fn provider(n: usize) -> Arc<Provider> {
        crate::config::snapshot::runtime_provider(
            serde_json::from_value(json!({"name":format!("p{n}"),"base_url":"https://example.invalid",
                "models":{"public":"wire"},"api":["a"],"preferences":{"cooldown_period":60,"api_key_rate_limit":"1/min"}})).unwrap(),
            Arc::new(AtomicUsize::new(0)))
    }
    fn request(base: &GatewayRuntime) -> GatewayRuntime {
        let mut rt = base.clone();
        rt.health_request = Some(Request::new("same-client-id", &HeaderMap::new()));
        rt
    }
    #[tokio::test]
    async fn only_one_new_request_can_probe_when_all_99_peers_are_unavailable() {
        let rt = GatewayRuntime::new();
        let providers: Vec<_> = (0..100).map(provider).collect();
        let path = "/v1/responses";
        let p = &providers[0];
        let fail = request(&rt);
        fail.cool_failed_route(FailedRoute {
            provider: p,
            key: "a",
            original_model: "wire",
            endpoint: path,
            has_alternative: true,
            status: 503,
            detail: "",
            provider_model_unavailable: false,
            reason: "",
            attempt_id: "first",
        })
        .await;
        let route = route_key(p, "wire");
        let one = request(&rt);
        let two = request(&rt);
        let select = |r: &GatewayRuntime| {
            let r = r.clone();
            let providers = &providers;
            async move {
                r.select_route_key(p, "wire", path, providers, "client", "public")
                    .await
            }
        };
        assert!(matches!(select(&one).await, Cooling(_)));
        rt.scheduling
            .health
            .lock()
            .await
            .routes
            .get_mut(&route)
            .unwrap()
            .retry_at = Some(Instant::now());
        assert!(matches!(select(&one).await, Cooling(_))); // healthy peers
        for peer in &providers[1..99] {
            rt.scheduling
                .health
                .lock()
                .await
                .block_test_key(peer, rt.upstream.bucket("a"));
        }
        let Selected(_, Some(held)) = rt.select_provider_key(&providers[99], "wire", path).await
        else {
            panic!()
        };
        assert!(matches!(select(&fail).await, Cooling(_)));
        let (a, b) = tokio::join!(select(&one), select(&two));
        let owner = match (&a, &b) {
            (Selected(..), Cooling(_)) => &one,
            (Cooling(_), Selected(..)) => &two,
            _ => panic!("expected exactly one trial"),
        };
        drop((a, b));
        owner.reset_route_failure(p, "wire").await;
        assert!(matches!(select(&two).await, Selected(..)));
        drop(held);
        assert!(
            rt.has_live_alternative(&providers, p, "client", "public", path)
                .await
        );
    }

    #[tokio::test]
    async fn quota_auth_and_rate_cooldowns_cannot_be_probed() {
        for status in [401, 402, 429] {
            let rt = GatewayRuntime::new();
            let p = provider(0);
            rt.cool_failed_route(FailedRoute {
                provider: &p,
                key: "a",
                original_model: "wire",
                endpoint: "/v1/responses",
                has_alternative: true,
                status,
                detail: "",
                provider_model_unavailable: false,
                reason: "",
                attempt_id: "test",
            })
            .await;
            let route = route_key(&p, "wire");
            rt.scheduling
                .health
                .lock()
                .await
                .routes
                .get_mut(&route)
                .unwrap()
                .retry_at = Some(Instant::now());
            assert!(
                !request(&rt)
                    .claim_service_trial(&route, "/v1/responses")
                    .await
            );
        }
    }
}
