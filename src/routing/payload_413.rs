//! A wire HTTP 413 is request-scoped, but an untried channel may accept it.
use crate::config::snapshot::Provider;
use crate::routing::{filters::provider_body_limit, unknown_400};
use serde_json::{json, Value};
use std::{collections::VecDeque, sync::Arc};

pub(crate) fn upstream_outcome(outcome: &Value) -> bool {
    outcome["kind"] == "http_error"
        && outcome["upstream_status_code"] == 413
        && outcome["committed"] == false
}

#[derive(Default)]
pub(crate) enum Retry {
    #[default]
    Idle,
    Pending {
        candidates: VecDeque<usize>,
        original_attempt_id: String,
    },
    Finished,
}

impl Retry {
    pub(crate) fn begin(
        &mut self,
        allowed: bool,
        providers: &[Arc<Provider>],
        body_bytes: u64,
        visited: &unknown_400::Budget,
        original_attempt_id: &str,
    ) -> bool {
        if !matches!(self, Self::Idle) {
            return false;
        }
        *self = Self::Finished;
        if !allowed {
            return false;
        }
        let mut candidates = VecDeque::new();
        let mut unknown = VecDeque::new();
        for (index, provider) in providers.iter().enumerate() {
            if visited.visited(&provider.name) {
                continue;
            }
            match provider_body_limit(provider) {
                Some(limit) if body_bytes <= limit => candidates.push_back(index),
                Some(_) => (),
                None => unknown.push_back(index),
            }
        }
        candidates.append(&mut unknown);
        if candidates.is_empty() {
            return false;
        }
        *self = Self::Pending {
            candidates,
            original_attempt_id: original_attempt_id.into(),
        };
        true
    }

    pub(crate) fn active(&self) -> bool {
        !matches!(self, Self::Idle)
    }

    pub(crate) fn finished(&self) -> bool {
        matches!(self, Self::Finished)
    }

    pub(crate) fn preserve_inflight(&mut self) {
        if self.active() {
            *self = Self::Finished;
        }
    }

    pub(crate) fn has_candidate(&self) -> bool {
        matches!(self, Self::Pending { candidates, .. } if !candidates.is_empty())
    }

    pub(crate) fn next_candidate(&mut self) -> Option<usize> {
        match self {
            Self::Pending { candidates, .. } => candidates.pop_front(),
            _ => None,
        }
    }

    pub(crate) fn dispatch(&mut self, provider: &str, request_id: &str, attempt_id: &str) {
        if let Self::Pending {
            original_attempt_id,
            ..
        } = self
        {
            crate::observability::request_trace::log(json!({
                "kind":"log", "fugue_table":"app_events", "source":"uni-api-ember",
                "event":"upstream_413_failover", "event_type":"upstream_413_failover",
                "severity":"info", "request_id":request_id, "attempt_id":attempt_id,
                "provider":provider, "original_attempt_id":original_attempt_id,
                "attempt_status_code":413,
            }));
            *self = Self::Finished;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_wire_413_for_an_uncommitted_attempt_matches() {
        assert!(upstream_outcome(
            &json!({"kind":"http_error","upstream_status_code":413,"committed":false})
        ));
        for outcome in [
            json!({"kind":"semantic_error","upstream_status_code":200,"status_code":413,"committed":false}),
            json!({"kind":"http_error","upstream_status_code":502,"status_code":413,"committed":false}),
            json!({"kind":"http_error","upstream_status_code":413,"committed":true}),
            json!({"kind":"http_error","upstream_status_code":413}),
        ] {
            assert!(!upstream_outcome(&outcome));
        }
    }
}
