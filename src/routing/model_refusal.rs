//! Request-scoped failover state for native streaming `/v1/messages` refusals.

use crate::protocols::messages::{CapturedRefusal, MODEL_REFUSAL};
use axum::body::Body;
use axum::http::{HeaderValue, Response};
use serde_json::Value;

pub(crate) struct SavedRefusal {
    pub(crate) captured: CapturedRefusal,
    pub(crate) provider: String,
    pub(crate) upstream_model: String,
    pub(crate) attempt_id: String,
    pub(crate) attempt_ms: u128,
}

impl SavedRefusal {
    pub(crate) fn into_response(self) -> Response<Body> {
        let mut response =
            Response::from_parts(self.captured.parts, Body::from(self.captured.body));
        response
            .headers_mut()
            .insert("x-uni-api-runtime", HeaderValue::from_static("rust"));
        response
    }
}

#[derive(Default)]
pub(crate) struct RefusalRetry {
    target_upstream_model: Option<String>,
    saved: Option<SavedRefusal>,
}

impl RefusalRetry {
    pub(crate) fn active(&self) -> bool {
        self.target_upstream_model.is_some()
    }

    pub(crate) fn allows_model(&self, upstream_model: &str) -> bool {
        self.target_upstream_model
            .as_deref()
            .is_none_or(|target| target == upstream_model)
    }

    pub(crate) fn record_refusal(
        &mut self,
        captured: CapturedRefusal,
        provider: String,
        upstream_model: String,
        attempt_id: String,
        attempt_ms: u128,
        can_retry: bool,
    ) -> bool {
        if self.target_upstream_model.is_none() {
            self.target_upstream_model = Some(upstream_model.clone());
        }
        if self.saved.is_none() {
            self.saved = Some(SavedRefusal {
                captured,
                provider,
                upstream_model,
                attempt_id,
                attempt_ms,
            });
        }
        can_retry
    }

    pub(crate) fn take_saved(&mut self) -> Option<SavedRefusal> {
        self.saved.take()
    }

    pub(crate) fn is_refusal_reason(reason: &str) -> bool {
        reason == MODEL_REFUSAL
    }

    pub(crate) fn stop_details_summary(details: Option<&Value>) -> Option<Value> {
        crate::protocols::messages::sanitize_stop_details(details)
    }
}
