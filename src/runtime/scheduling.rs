use crate::config::snapshot::Provider;
use crate::routing::access::preference_f64;
use crate::routing::planner::scheduling_seed;
use crate::routing::planner::shuffle_indices;
use crate::routing::types::FailedRoute;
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

    #[tokio::test]
    async fn oversized_429_wait_falls_back_without_panicking_or_disabling_all_keys() {
        let runtime = GatewayRuntime::new();
        let provider = crate::config::snapshot::runtime_provider(
            serde_json::from_value(serde_json::json!({"name":"retry-range", "base_url":"http://127.0.0.1/never-called", "models":{}, "api":["a","b"]})).unwrap(),
            Arc::new(AtomicUsize::new(0)),
        );
        for detail in [
            "Too many requests, please try again in 999999999999999999999999999999999999999999 seconds",
            "Too many requests, please try again in 999999999999999999999999999999999999999999 minutes",
        ] {
            assert_eq!(retry_after_seconds(detail), None);
            runtime.cool_failed_route(FailedRoute { provider: &provider, key:"a", original_model:"m", has_alternative:true, status:429, detail, provider_model_unavailable:false, force_quota_cooldown:false }).await;
            let deadlines = runtime.scheduling.key_cooldowns.lock().await;
            let until = deadlines.get(&(provider.name.to_string(), "a".into())).unwrap();
            assert!(until.saturating_duration_since(tokio::time::Instant::now()) <= Duration::from_secs(1800));
            assert!(!deadlines.contains_key(&(provider.name.to_string(), "b".into())));
        }
        assert_eq!(retry_after_seconds("try again in 1500 ms"), Some(2.0));
        assert_eq!(retry_after_seconds("try again in 2 minutes"), Some(120.0));
        for invalid in [f64::MAX, f64::INFINITY, f64::NAN, -1.0] {
            assert!(cooldown_deadline(invalid).is_none());
        }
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
                "name":"repair-provider", "base_url":"https://example.invalid", "models":{}, "api":"key"
            }))
            .unwrap(),
            Arc::new(AtomicUsize::new(0)),
        );
        let available = || request.reserve_provider_repair(&provider, "model", "key");
        assert!(available().await.is_ok());
        runtime.scheduling.channel_cooldowns.lock().await.insert(
            ("repair-provider".into(), "model".into()),
            tokio::time::Instant::now() + Duration::from_secs(60),
        );
        assert!(available().await.is_err());
        runtime.scheduling.channel_cooldowns.lock().await.clear();
        runtime.scheduling.key_cooldowns.lock().await.insert(
            ("repair-provider".into(), "key".into()),
            tokio::time::Instant::now() + Duration::from_secs(60),
        );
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

pub(crate) type RouteKey = (String, String);

pub(crate) type RouteFailureHistory = HashMap<RouteKey, VecDeque<tokio::time::Instant>>;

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

pub(crate) enum ProviderKeySelection {
    Selected(String, Option<ProviderRateReservation>),
    NoProviderKey,
    ChannelCooling,
    AllKeysCooling,
    KeysRateLimited,
}

impl ProviderKeySelection {
    pub(crate) fn skip_reason(&self) -> &'static str {
        match self {
            Self::NoProviderKey => "provider_has_no_api_keys",
            Self::ChannelCooling => "provider_channel_cooldown",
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
        let now = tokio::time::Instant::now();
        let channel_cooling = self
            .scheduling
            .channel_cooldowns
            .lock()
            .await
            .get(&(provider.name.to_string(), original_model.to_owned()))
            .is_some_and(|until| *until > now);
        if channel_cooling {
            return Err(());
        }
        let key_available = self
            .scheduling
            .key_cooldowns
            .lock()
            .await
            .get(&(provider.name.to_string(), key.to_owned()))
            .is_none_or(|until| *until <= now);
        if !key_available {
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

    pub(crate) async fn select_provider_key(
        &self,
        provider: &Provider,
        original_model: &str,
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
        let now = tokio::time::Instant::now();
        if self
            .scheduling
            .channel_cooldowns
            .lock()
            .await
            .get(&(provider.name.to_string(), original_model.to_owned()))
            .is_some_and(|until| *until > now)
        {
            return ProviderKeySelection::ChannelCooling;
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
            let key = provider.api_keys[index].clone();
            let cooling = self
                .scheduling
                .key_cooldowns
                .lock()
                .await
                .get(&(provider.name.to_string(), key.clone()))
                .is_some_and(|until| *until > now);
            if cooling {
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

    pub(crate) async fn cool_failed_route(&self, failure: FailedRoute<'_>) {
        let FailedRoute {
            provider,
            key,
            original_model,
            has_alternative,
            status,
            detail,
            provider_model_unavailable,
            force_quota_cooldown,
        } = failure;
        if provider_model_unavailable || matches!(status, 403 | 404) {
            let now = tokio::time::Instant::now();
            let route_key = (provider.name.to_string(), original_model.to_owned());
            let mut failures = self.scheduling.route_failures.lock().await;
            let history = failures.entry(route_key.clone()).or_default();
            while history.front().is_some_and(|observed| {
                now.duration_since(*observed) >= provider_model_circuit_window()
            }) {
                history.pop_front();
            }
            history.push_back(now);
            if history.len() >= provider_model_circuit_threshold() {
                self.scheduling
                    .channel_cooldowns
                    .lock()
                    .await
                    .insert(route_key, now + provider_model_circuit_open_period());
            }
        }
        let globals = self
            .snapshot()
            .await
            .map(|s| s.preferences.clone())
            .unwrap_or_default();
        let channel_seconds = cooldown_seconds(&provider.preferences, &globals, "cooldown_period");
        if let Some(deadline) = cooldown_deadline(channel_seconds).filter(|_| has_alternative) {
            self.scheduling.channel_cooldowns.lock().await.insert(
                (provider.name.to_string(), original_model.to_owned()),
                deadline,
            );
        }
        if provider_model_unavailable || provider.api_keys.len() <= 1 {
            return;
        }
        let lower_detail = detail.to_ascii_lowercase();
        let quota_failure = force_quota_cooldown
            || matches!(status, 401..=403) && provider.engine.eq_ignore_ascii_case("codex")
            || lower_detail.contains("insufficient_quota")
            || lower_detail.contains("billing_hard_limit_reached");
        let key_seconds = if quota_failure {
            cooldown_seconds(
                &provider.preferences,
                &globals,
                "api_key_quota_cooldown_period",
            )
        } else if status == 429
            && [
                "rate_limit_exceeded",
                "rate limit reached",
                "too many requests",
                "tokens per min",
                "requests per min",
                "tokens per day",
                "requests per day",
                "please try again in",
            ]
            .iter()
            .any(|marker| lower_detail.contains(marker))
        {
            cooldown_seconds(
                &provider.preferences,
                &globals,
                "api_key_rate_limit_cooldown_period",
            )
            .max(retry_after_seconds(detail).unwrap_or(0.0))
        } else {
            cooldown_seconds(&provider.preferences, &globals, "api_key_cooldown_period")
        };
        if let Some(deadline) = cooldown_deadline(key_seconds) {
            self.scheduling
                .key_cooldowns
                .lock()
                .await
                .insert((provider.name.to_string(), key.to_owned()), deadline);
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
        let bucket: Arc<str> = format!("provider:{}:{}", provider.name, key).into();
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

    pub(crate) async fn reset_route_failure(&self, provider: &Provider, original_model: &str) {
        self.scheduling
            .route_failures
            .lock()
            .await
            .remove(&(provider.name.to_string(), original_model.to_owned()));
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
        .filter(|value| *value > 0)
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

fn cooldown_deadline(seconds: f64) -> Option<tokio::time::Instant> {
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
    pub(crate) key_cooldowns: Arc<Mutex<HashMap<(String, String), tokio::time::Instant>>>,
    pub(crate) channel_cooldowns: Arc<Mutex<HashMap<(String, String), tokio::time::Instant>>>,
    pub(crate) route_failures: Arc<Mutex<RouteFailureHistory>>,
    pub(crate) client_windows: Arc<Mutex<RateWindows>>,
    provider_windows: Arc<ProviderRateWindows>,
    pub(crate) routing_cursors: Arc<Mutex<HashMap<(String, String), usize>>>,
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
