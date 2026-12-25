use crate::config::snapshot::Provider;
use crate::routing::access::preference_f64;
use crate::routing::planner::scheduling_seed;
use crate::routing::planner::shuffle_indices;

use crate::runtime::state::GatewayRuntime;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Once};
use std::time::Duration;
use tokio::sync::Mutex;

#[cfg(test)]
mod admission_tests {
    use super::*;
    use crate::providers::request::ALPHA_SEARCH_ENDPOINT;
    use crate::routing::types::FailedRoute;

    #[tokio::test]
    async fn oversized_429_wait_falls_back_without_panicking_or_disabling_all_keys() {
        let runtime = GatewayRuntime::new();
        let provider = crate::config::snapshot::runtime_provider(
            serde_json::from_value(serde_json::json!({"name":"retry-range", "base_url":"http://127.0.0.1/never-called", "models":{}, "api":["a","b"]})).unwrap(),
            Arc::new(AtomicUsize::new(0)),
        );
        let key = |model| crate::runtime::health::route_key(&provider, model);
        for detail in [
            "Too many requests, please try again in 999999999999999999999999999999999999999999 seconds",
            "Too many requests, please try again in 999999999999999999999999999999999999999999 minutes",
        ] {
            assert_eq!(retry_after_seconds(detail), None);
            runtime.cool_failed_route(FailedRoute {
                provider: &provider, key: "a", original_model: "m", endpoint: "/v1/responses",
                has_alternative: true, status: 429, detail, provider_model_unavailable: false,
                reason: "", attempt_id: "test",
            }).await;
            assert!(runtime.key_blocked(&provider,&key("m"),"/v1/responses","a").await);
            assert!(!runtime.key_blocked(&provider,&key("other"),"/v1/responses","a").await);
            assert!(!runtime.key_blocked(&provider,&key("m"),"/v1/responses","b").await);
        }
        assert_eq!(retry_after_seconds("try again in 3153600000 seconds"), None);
        assert_eq!(retry_after_seconds("try again in 1500 ms"), Some(2.0));
        assert_eq!(retry_after_seconds("try again in 2 minutes"), Some(120.0));
        for invalid in [f64::MAX, f64::INFINITY, f64::NAN, -1.0] {
            assert!(cooldown_deadline(invalid).is_none());
        }
    }

    #[tokio::test]
    async fn endpoint_denials_do_not_penalize_keys_repairs_or_model_circuit() {
        let runtime = GatewayRuntime::new();
        let provider = crate::config::snapshot::runtime_provider(
            serde_json::from_value(serde_json::json!({
                "name":"search", "base_url":"https://example.invalid", "models":{}, "api":["a","b"],
                "preferences":{"cooldown_period":30, "api_key_cooldown_period":60}
            }))
            .unwrap(),
            Arc::new(AtomicUsize::new(0)),
        );
        let fail = |endpoint, has_alternative| {
            runtime.cool_failed_route(FailedRoute {
                provider: &provider,
                key: "a",
                original_model: "m",
                endpoint,
                has_alternative,
                status: 404,
                detail: "channel does not support /v1/alpha/search",
                provider_model_unavailable: false,
                reason: "",
                attempt_id: "test",
            })
        };
        let deny_messages = |has_alternative| {
            runtime.cool_failed_route(FailedRoute {
            provider: &provider,
            key: "a",
            original_model: "m",
            endpoint: "/v1/messages",
            has_alternative,
            status: 403,
            detail: r#"{"error":{"type":"permission_error","message":"This group does not allow /v1/messages dispatch"}}"#,
            provider_model_unavailable: false,
            reason: "",
            attempt_id: "test",
        })
        };
        deny_messages(false).await;
        fail(ALPHA_SEARCH_ENDPOINT, false).await;
        assert!(runtime
            .channel_block(
                &provider,
                &crate::runtime::health::route_key(&provider, "m"),
                ALPHA_SEARCH_ENDPOINT
            )
            .await
            .is_none());
        for _ in 0..3 {
            deny_messages(true).await;
            fail(ALPHA_SEARCH_ENDPOINT, true).await;
        }
        assert!(runtime
            .reserve_provider_repair(&provider, "m", "a")
            .await
            .is_ok());
        let select = |path| runtime.select_provider_key(&provider, "m", path);
        assert_eq!(
            select("/v1/messages").await.skip_reason(),
            "provider_endpoint_cooldown"
        );
        assert_eq!(
            select(ALPHA_SEARCH_ENDPOINT).await.skip_reason(),
            "provider_endpoint_cooldown"
        );
        // A denial on another endpoint cannot revoke the search deadline.
        fail("/v1/responses", true).await;
        assert_eq!(
            select("/v1/responses").await.skip_reason(),
            "provider_endpoint_cooldown"
        );
        assert_eq!(
            select(ALPHA_SEARCH_ENDPOINT).await.skip_reason(),
            "provider_endpoint_cooldown"
        );
    }

    #[tokio::test]
    async fn idle_sweep_reclaims_churn_without_resetting_pending_or_yearly_limits() {
        let rt = GatewayRuntime::new();
        let s = &rt.scheduling;
        let now = tokio::time::Instant::now();
        for i in 0..1024 {
            let k = i.to_string();
            s.routing_cursors
                .lock()
                .await
                .insert((k.clone(), "model".into()), (0, now));
            s.provider_cursors
                .lock()
                .await
                .insert(k.clone(), Arc::default());
            s.client_windows
                .lock()
                .await
                .insert((k, 60), VecDeque::from([now]));
        }
        let long = ("long".into(), vec![(1, 31536000)]);
        assert!(rt.admit_rate_batch(std::slice::from_ref(&long)).await);
        let p = crate::config::snapshot::runtime_provider(
            serde_json::from_value(
                serde_json::json!({"name":"p","base_url":"https://example.invalid","api":"a"}),
            )
            .unwrap(),
            Arc::default(),
        );
        let held = rt
            .reserve_provider_rate(&p, "a", &[(1, 60)])
            .unwrap()
            .unwrap();
        s.sweep_idle(now + Duration::from_secs(86401)).await;
        assert!(s.routing_cursors.lock().await.is_empty());
        assert!(s.provider_cursors.lock().await.is_empty());
        assert_eq!(s.client_windows.lock().await.len(), 1);
        assert!(!rt.admit_rate_batch(&[long]).await);
        assert!(rt.reserve_provider_rate(&p, "a", &[(1, 60)]).is_err());
        held.commit();
        s.sweep_idle(now + Duration::from_secs(86402)).await;
        assert!(s.provider_windows_empty());
    }

    #[tokio::test]
    async fn rejected_nested_admission_does_not_charge_other_request_buckets() {
        let runtime = GatewayRuntime::new();
        let child = ("child".into(), vec![(1, 60)]);
        let global = ("global".into(), vec![(1, 60)]);
        assert!(runtime.admit_rate_batch(std::slice::from_ref(&child)).await);
        assert!(!runtime.admit_rate_batch(&[global.clone(), child]).await);
        assert!(runtime.admit_rate_batch(&[global]).await);
    }

    #[tokio::test]
    async fn prepared_request_admits_repairs_against_live_limits_without_rotating_keys() {
        let runtime = GatewayRuntime::new();
        let request = runtime.for_request().await;
        let provider = crate::config::snapshot::runtime_provider(
            serde_json::from_value(serde_json::json!({
                "name":"repair-provider", "base_url":"https://example.invalid", "models":{}, "api":"key","preferences":{"cooldown_period":60}
            }))
            .unwrap(),
            Arc::new(AtomicUsize::new(0)),
        );
        let available = || request.reserve_provider_repair(&provider, "model", "key");
        assert!(available().await.is_ok());
        runtime
            .cool_failed_route(FailedRoute {
                provider: &provider,
                key: "key",
                original_model: "model",
                endpoint: "/v1/responses",
                has_alternative: true,
                status: 503,
                detail: "",
                reason: "",
                attempt_id: "test",
                provider_model_unavailable: false,
            })
            .await;
        assert!(available().await.is_err());
        *runtime.scheduling.health.lock().await = Default::default();
        runtime
            .scheduling
            .health
            .lock()
            .await
            .block_test_key(&provider, runtime.upstream.bucket("key"));
        assert!(available().await.is_err());
        assert!(request
            .reserve_provider_repair(&provider, "model", "other")
            .await
            .is_ok());
        assert_eq!(provider.cursor.load(Ordering::Relaxed), 0);
        let mut rated = (*provider).clone();
        rated.preferences = Arc::new(serde_json::Map::from_iter([(
            "api_key_rate_limit".into(),
            serde_json::json!("1/min"),
        )]));
        let reserve = || request.reserve_provider_repair(&rated, "model", "rated-key");
        let cancelled = reserve().await.unwrap().unwrap();
        assert!(reserve().await.is_err());
        drop(cancelled);
        let dispatched = reserve().await.unwrap().unwrap();
        dispatched.commit();
        drop(dispatched);
        assert!(reserve().await.is_err());
        assert_eq!(rated.cursor.load(Ordering::Relaxed), 0);
    }
}

pub(crate) type RateWindows = HashMap<(String, u64), VecDeque<tokio::time::Instant>>;

type ProviderRateWindows = std::sync::Mutex<HashMap<(Arc<str>, u64), ProviderRateWindow>>;

#[derive(Default)]
struct ProviderRateWindow {
    pending: usize,
    dispatched: VecDeque<tokio::time::Instant>,
}

#[derive(Clone)]
pub(crate) struct ProviderRateReservation(Arc<RateReservation>);

struct RateReservation {
    windows: Arc<ProviderRateWindows>,
    bucket: Arc<str>,
    periods: Vec<u64>,
    finished: Once,
}

impl std::fmt::Debug for ProviderRateReservation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("ProviderRateReservation")
    }
}

impl ProviderRateReservation {
    pub(crate) fn commit(&self) {
        self.0.finish(true);
    }
}

impl RateReservation {
    fn finish(&self, dispatched: bool) {
        self.finished.call_once(|| {
            let mut windows = self.windows.lock().unwrap();
            let now = tokio::time::Instant::now();
            for period in &self.periods {
                let window = windows.get_mut(&(self.bucket.clone(), *period)).unwrap();
                window.pending -= 1;
                if dispatched {
                    window.dispatched.push_back(now);
                }
            }
        });
    }
}

impl Drop for RateReservation {
    fn drop(&mut self) {
        self.finish(false);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CooldownScope {
    Channel,
    Endpoint,
}

pub(crate) enum ProviderKeySelection {
    Selected(String, Option<ProviderRateReservation>),
    NoProviderKey,
    Cooling(CooldownScope),
    AllKeysCooling,
    KeysRateLimited,
}

impl ProviderKeySelection {
    pub(crate) fn skip_reason(&self) -> &'static str {
        match self {
            Self::NoProviderKey => "provider_has_no_api_keys",
            Self::Cooling(CooldownScope::Channel) => "provider_channel_cooldown",
            Self::Cooling(CooldownScope::Endpoint) => "provider_endpoint_cooldown",
            Self::AllKeysCooling => "provider_keys_cooldown",
            Self::KeysRateLimited => "provider_keys_rate_limited",
            Self::Selected(..) => unreachable!(),
        }
    }
}

impl GatewayRuntime {
    /// A same-key protocol repair is a new send, but must not advance key scheduling.
    pub(crate) async fn reserve_provider_repair(
        &self,
        provider: &Provider,
        original_model: &str,
        key: &str,
    ) -> Result<Option<ProviderRateReservation>, ()> {
        let route = super::health::route_key(provider, original_model);
        if self
            .channel_block(provider, &route, "/v1/responses")
            .await
            .is_some()
            || self
                .key_blocked(provider, &route, "/v1/responses", key)
                .await
        {
            return Err(());
        }
        match parse_rate_limits(
            provider.preferences.get("api_key_rate_limit"),
            Some(original_model),
        ) {
            Some(rules) => self.reserve_provider_rate(provider, key, &rules),
            None => Ok(None),
        }
    }

    /// Read-only admission preview. Never rotate a key, consume a rollout sample
    /// or reserve RPM merely to decide whether a peer can carry new traffic.
    pub(crate) async fn has_live_alternative(
        &self,
        providers: &[Arc<Provider>],
        failed: &Provider,
        caller: &str,
        model: &str,
        endpoint: &str,
    ) -> bool {
        for p in providers {
            if p.name == failed.name || !self.channel_enabled(caller, model, &p.name).await {
                continue;
            }
            let Some(original) = p.models.get(model) else {
                continue;
            };
            let now = tokio::time::Instant::now();
            if self
                .scheduling
                .health
                .lock()
                .await
                .catalog(self, p, original, endpoint, now)
                .is_some()
            {
                continue;
            }
            if p.api_keys.is_empty() && p.client_email.is_some() && p.private_key.is_some() {
                return true;
            }
            let rules = parse_rate_limits(p.preferences.get("api_key_rate_limit"), Some(original));
            let route = super::health::route_key(p, original);
            for key in p.api_keys.iter() {
                if !self.upstream.eligible(p, key)
                    || self.key_blocked(p, &route, endpoint, key).await
                {
                    continue;
                }
                let bucket: Arc<str> =
                    format!("provider:{}:{}", p.name, self.upstream.bucket(key)).into();
                let windows = self.scheduling.provider_windows.lock().unwrap();
                if rules.iter().flatten().all(|&(limit, seconds)| {
                    if seconds == 0 {
                        return true;
                    }
                    if limit == 0 {
                        return false;
                    }
                    windows.get(&(bucket.clone(), seconds)).is_none_or(|w| {
                        if w.pending >= limit {
                            return false;
                        }
                        // Ordered dispatches let us check even annual windows in constant time.
                        let required = limit - w.pending;
                        w.dispatched.len() < required
                            || now.saturating_duration_since(
                                w.dispatched[w.dispatched.len() - required],
                            ) >= Duration::from_secs(seconds)
                    })
                }) {
                    return true;
                }
            }
        }
        false
    }

    pub(crate) async fn select_route_key(
        &self,
        provider: &Provider,
        original_model: &str,
        endpoint: &str,
        providers: &[Arc<Provider>],
        caller: &str,
        model: &str,
    ) -> ProviderKeySelection {
        let selection = self
            .select_provider_key(provider, original_model, endpoint)
            .await;
        if !matches!(
            selection,
            ProviderKeySelection::Cooling(CooldownScope::Channel)
        ) || !self
            .trial_due(&super::health::route_key(provider, original_model))
            .await
            || self
                .has_live_alternative(providers, provider, caller, model, endpoint)
                .await
        {
            self.note_unavailable(&selection);
            return selection;
        }
        let route = super::health::route_key(provider, original_model);
        if !self.claim_service_trial(&route, endpoint).await {
            self.note_unavailable(&selection);
            return selection;
        }
        let trial = self
            .select_admitted_key(provider, original_model, endpoint, route)
            .await;
        self.note_unavailable(&trial);
        trial
    }

    pub(crate) async fn select_provider_key(
        &self,
        provider: &Provider,
        original_model: &str,
        endpoint: &str,
    ) -> ProviderKeySelection {
        let route = super::health::route_key(provider, original_model);
        if let Some(scope) = self.channel_block(provider, &route, endpoint).await {
            return ProviderKeySelection::Cooling(scope);
        }
        self.select_admitted_key(provider, original_model, endpoint, route)
            .await
    }

    async fn select_admitted_key(
        &self,
        provider: &Provider,
        original_model: &str,
        endpoint: &str,
        route: super::health::Route,
    ) -> ProviderKeySelection {
        if provider.api_keys.is_empty()
            && provider.client_email.is_some()
            && provider.private_key.is_some()
        {
            return ProviderKeySelection::Selected(String::new(), None);
        }
        if provider.api_keys.is_empty() {
            return ProviderKeySelection::NoProviderKey;
        }
        let algorithm = provider
            .preferences
            .get("api_key_schedule_algorithm")
            .or_else(|| provider.preferences.get("API_KEY_SCHEDULE_ALGORITHM"))
            .and_then(Value::as_str)
            .unwrap_or("round_robin")
            .trim()
            .to_ascii_lowercase();
        let mut candidates = (0..provider.api_keys.len()).collect::<Vec<_>>();
        if algorithm == "fixed_priority" || algorithm == "priority" {
            // preserve configured order
        } else if algorithm == "random" || algorithm == "lottery" {
            shuffle_indices(
                &mut candidates,
                scheduling_seed(provider.name.as_ref(), original_model),
            );
        } else {
            let start = provider.cursor.fetch_add(1, Ordering::Relaxed) % provider.api_keys.len();
            candidates.rotate_left(start);
        }
        let rules = parse_rate_limits(
            provider.preferences.get("api_key_rate_limit"),
            Some(original_model),
        );
        let mut refused_rate = false;
        for index in candidates {
            let Some(key) = self.upstream.select(
                provider,
                &provider.api_keys[index],
                self.upstream_guard.as_deref(),
            ) else {
                continue;
            };
            if self.key_blocked(provider, &route, endpoint, &key).await {
                continue;
            }
            let reservation = match rules.as_deref() {
                Some(rules) => match self.reserve_provider_rate(provider, &key, rules) {
                    Ok(reservation) => reservation,
                    Err(()) => {
                        refused_rate = true;
                        continue;
                    }
                },
                None => None,
            };
            return ProviderKeySelection::Selected(key, reservation);
        }
        if refused_rate {
            ProviderKeySelection::KeysRateLimited
        } else {
            ProviderKeySelection::AllKeysCooling
        }
    }

    fn reserve_provider_rate(
        &self,
        provider: &Provider,
        key: &str,
        rules: &[(usize, u64)],
    ) -> Result<Option<ProviderRateReservation>, ()> {
        let mut periods = rules
            .iter()
            .map(|&(_, seconds)| seconds)
            .filter(|&s| s > 0)
            .collect::<Vec<_>>();
        if periods.is_empty() {
            return Ok(None);
        }
        periods.sort_unstable();
        periods.dedup();
        let bucket: Arc<str> =
            format!("provider:{}:{}", provider.name, self.upstream.bucket(key)).into();
        let mut buckets = self.scheduling.provider_windows.lock().unwrap();
        let now = tokio::time::Instant::now();
        for &(limit, seconds) in rules.iter().filter(|&&(_, seconds)| seconds > 0) {
            let window = buckets.entry((bucket.clone(), seconds)).or_default();
            let duration = Duration::from_secs(seconds);
            while window
                .dispatched
                .front()
                .is_some_and(|started| now.duration_since(*started) >= duration)
            {
                window.dispatched.pop_front();
            }
            if window.pending + window.dispatched.len() >= limit {
                return Err(());
            }
        }
        for period in &periods {
            buckets.get_mut(&(bucket.clone(), *period)).unwrap().pending += 1;
        }
        Ok(Some(ProviderRateReservation(Arc::new(RateReservation {
            windows: self.scheduling.provider_windows.clone(),
            bucket,
            periods,
            finished: Once::new(),
        }))))
    }

    /// Check all request buckets before charging any of them, including nested keys.
    pub(crate) async fn admit_rate_batch(&self, requests: &[(String, Vec<(usize, u64)>)]) -> bool {
        let now = tokio::time::Instant::now();
        let mut buckets = self.scheduling.client_windows.lock().await;
        let mut limits = std::collections::BTreeMap::new();
        for (bucket, rules) in requests {
            for (limit, seconds) in rules {
                if *seconds > 0 {
                    limits
                        .entry((bucket.clone(), *seconds))
                        .and_modify(|v: &mut usize| *v = (*v).min(*limit))
                        .or_insert(*limit);
                }
            }
        }
        for ((bucket, seconds), limit) in &limits {
            if *seconds == 0 {
                continue;
            }
            let queue = buckets.entry((bucket.to_owned(), *seconds)).or_default();
            let window = Duration::from_secs(*seconds);
            while queue
                .front()
                .is_some_and(|started| now.duration_since(*started) >= window)
            {
                queue.pop_front();
            }
            if queue.len() >= *limit {
                return false;
            }
        }
        for ((bucket, seconds), _) in limits {
            buckets.entry((bucket, seconds)).or_default().push_back(now);
        }
        true
    }
}

pub(crate) fn provider_model_circuit_threshold() -> usize {
    std::env::var("PROVIDER_MODEL_CIRCUIT_FAILURE_THRESHOLD")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(3)
}

pub(crate) fn provider_model_circuit_window() -> Duration {
    environment_duration("PROVIDER_MODEL_CIRCUIT_WINDOW_SECONDS", 120.0)
}

pub(crate) fn provider_model_circuit_open_period() -> Duration {
    environment_duration("PROVIDER_MODEL_CIRCUIT_OPEN_SECONDS", 300.0)
}

pub(crate) fn environment_duration(name: &str, default_seconds: f64) -> Duration {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .and_then(checked_cooldown_duration)
        .unwrap_or_else(|| Duration::from_secs_f64(default_seconds))
}

fn checked_cooldown_duration(seconds: f64) -> Option<Duration> {
    if !seconds.is_finite() || seconds <= 0.0 {
        return None;
    }
    let duration = Duration::try_from_secs_f64(seconds).ok()?;
    tokio::time::Instant::now().checked_add(duration)?;
    Some(duration)
}

pub(super) fn cooldown_deadline(seconds: f64) -> Option<tokio::time::Instant> {
    tokio::time::Instant::now().checked_add(checked_cooldown_duration(seconds)?)
}

pub(crate) fn retry_after_seconds(detail: &str) -> Option<f64> {
    let lower = detail.to_ascii_lowercase();
    let tail = lower.split_once("try again in")?.1.trim_start();
    let number_end = tail
        .find(|character: char| !(character.is_ascii_digit() || character == '.'))
        .unwrap_or(tail.len());
    if number_end == 0 {
        return None;
    }
    let number = tail[..number_end].parse::<f64>().ok()?;
    let unit = tail[number_end..].trim_start();
    let seconds = if unit.starts_with("ms") || unit.starts_with("millisecond") {
        (number / 1000.0).ceil()
    } else if unit.starts_with('m') {
        (number * 60.0).ceil()
    } else {
        number.ceil()
    };
    // A free-text hint is untrusted. Absurd values (e.g. a Unix timestamp)
    // fall back to configured rate cooldown. Never shorten explicit policy.
    if seconds > 86_400.0 {
        return None;
    }
    checked_cooldown_duration(seconds).map(|_| seconds)
}

pub(crate) fn tpr_exceeded(rules: &[(usize, u64)], estimated_tokens: usize) -> bool {
    rules
        .iter()
        .any(|(limit, seconds)| *seconds == 0 && estimated_tokens > *limit)
}

pub(crate) fn parse_rate_limits(
    value: Option<&Value>,
    model: Option<&str>,
) -> Option<Vec<(usize, u64)>> {
    let raw = match value {
        None | Some(Value::Null) => "999999/min",
        Some(Value::String(value)) => value.trim(),
        Some(Value::Object(values)) => {
            let selected = if let Some(exact) = model.and_then(|model| values.get(model)) {
                Some(exact)
            } else {
                let matches = model
                    .into_iter()
                    .flat_map(|model| {
                        values.iter().filter(move |(configured, _)| {
                            configured.as_str() != "default" && model.contains(configured.as_str())
                        })
                    })
                    .map(|(_, value)| value)
                    .collect::<Vec<_>>();
                if matches.len() > 1 {
                    return None;
                }
                matches.first().copied().or_else(|| values.get("default"))
            };
            match selected {
                Some(Value::String(value)) => value.trim(),
                Some(_) => return None,
                None => "999999/min",
            }
        }
        _ => return None,
    };
    let mut rules = Vec::new();
    for configured in raw.split(',') {
        let (count, period) = configured.trim().split_once('/')?;
        let count = count.trim().parse::<usize>().ok()?;
        let seconds = match period.trim().to_ascii_lowercase().as_str() {
            "s" | "sec" | "second" => 1,
            "m" | "min" | "minute" => 60,
            "h" | "hr" | "hour" => 3_600,
            "d" | "day" => 86_400,
            "mo" | "month" => 2_592_000,
            "y" | "year" => 31_536_000,
            "tpr" => 0,
            _ => return None,
        };
        rules.push((count, seconds));
    }
    Some(rules)
}

#[derive(Clone, Default)]
pub(crate) struct SchedulingState {
    pub(crate) provider_cursors: Arc<Mutex<HashMap<String, Arc<AtomicUsize>>>>,
    pub(crate) health: Arc<Mutex<super::health::Health>>,
    pub(crate) client_windows: Arc<Mutex<RateWindows>>,
    provider_windows: Arc<ProviderRateWindows>,
    pub(crate) routing_cursors: Arc<Mutex<RoutingCursors>>,
}

type RoutingCursors = HashMap<(String, String), (usize, tokio::time::Instant)>;

impl SchedulingState {
    pub(crate) fn start_sweeper(&self) {
        let state = self.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(60)).await;
                state.sweep_idle(tokio::time::Instant::now()).await;
            }
        });
    }

    async fn sweep_idle(&self, now: tokio::time::Instant) {
        fn prune(
            queue: &mut VecDeque<tokio::time::Instant>,
            period: u64,
            now: tokio::time::Instant,
        ) {
            while queue
                .front()
                .is_some_and(|at| now.saturating_duration_since(*at) >= Duration::from_secs(period))
            {
                queue.pop_front();
            }
            if queue.capacity() > 128 && queue.len() < queue.capacity() / 4 {
                queue.shrink_to_fit();
            }
        }
        // Do not nest these locks. A reservation can still be committed from
        // an in-flight request after the corresponding provider was deleted.
        self.provider_windows
            .lock()
            .unwrap()
            .retain(|(_, period), w| {
                prune(&mut w.dispatched, *period, now);
                w.pending != 0 || !w.dispatched.is_empty()
            });
        self.client_windows
            .lock()
            .await
            .retain(|(_, period), queue| {
                prune(queue, *period, now);
                !queue.is_empty()
            });
        self.routing_cursors.lock().await.retain(|_, (_, used)| {
            now.saturating_duration_since(*used) < Duration::from_secs(86400)
        });
        self.provider_cursors
            .lock()
            .await
            .retain(|_, cursor| Arc::strong_count(cursor) > 1);
        self.health.lock().await.prune_idle(now);
    }
}

#[cfg(test)]
impl SchedulingState {
    pub(crate) fn provider_windows_empty(&self) -> bool {
        self.provider_windows.lock().unwrap().is_empty()
    }
}

// Match channel-first inheritance and preserve the existing special zero
// semantics for quota/rate-limit cooldowns.
pub(crate) fn cooldown_seconds(
    provider: &serde_json::Map<String, Value>,
    global: &serde_json::Map<String, Value>,
    key: &str,
) -> f64 {
    let fallback = match key {
        "api_key_quota_cooldown_period" => 21600.0,
        "api_key_rate_limit_cooldown_period" => 1800.0,
        _ => 0.0,
    };
    let value = preference_f64(provider, key)
        .filter(|value| *value == 0.0 || checked_cooldown_duration(*value).is_some())
        .or_else(|| preference_f64(global, key))
        .filter(|value| *value == 0.0 || checked_cooldown_duration(*value).is_some())
        .unwrap_or(fallback);
    if fallback > 0.0 && value <= 0.0 {
        fallback
    } else {
        value
    }
}
