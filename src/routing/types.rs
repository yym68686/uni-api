use crate::config::snapshot::ApiKey;
use crate::config::snapshot::Provider;
use crate::upstream::hedging::HedgingConfig;
use axum::http::StatusCode;
use std::sync::Arc;

pub(crate) struct FailedRoute<'a> {
    pub(crate) provider: &'a Provider,
    pub(crate) key: &'a str,
    pub(crate) original_model: &'a str,
    pub(crate) endpoint: &'a str,
    pub(crate) has_alternative: bool,
    pub(crate) status: u16,
    pub(crate) detail: &'a str,
    pub(crate) provider_model_unavailable: bool,
    pub(crate) reason: &'a str,
    pub(crate) attempt_id: &'a str,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ProviderFailurePolicy {
    pub(crate) status: u16,
    pub(crate) retryable: bool,
    pub(crate) request_scoped: bool,
    pub(crate) provider_model_unavailable: bool,
}

#[derive(Clone)]
pub(crate) struct ResolvedRoute {
    pub(crate) providers: Vec<Arc<Provider>>,
    // An optional one-pass tier-specific prefix followed by the unchanged ordinary schedule.
    pub(crate) preferred_count: usize,
    pub(crate) hedging: HedgingConfig,
    pub(crate) unknown_400_retries: u8,
}

impl ResolvedRoute {
    pub(crate) fn retain_providers(&mut self, keep: impl Fn(&Provider) -> bool) {
        self.preferred_count = self.providers[..self.preferred_count]
            .iter()
            .filter(|provider| keep(provider))
            .count();
        self.providers.retain(|provider| keep(provider));
    }

    pub(crate) fn scan_limit(&self, original: usize, provider_count: usize) -> usize {
        if self.preferred_count != 0 && self.preferred_count == provider_count {
            // A route may have tier-specific candidates but no standard fallback.
            return self.preferred_count;
        }
        original.max(provider_count)
    }

    pub(crate) fn candidate_index(&self, cursor: usize, provider_count: usize) -> usize {
        if cursor < self.preferred_count {
            cursor
        } else {
            self.preferred_count
                + (cursor - self.preferred_count) % (provider_count - self.preferred_count)
        }
    }

    pub(crate) fn has_distinct_provider(&self, provider: &Provider) -> bool {
        self.providers
            .iter()
            .any(|other| other.name != provider.name)
    }
}

pub(crate) struct RouteResolutionError {
    pub(crate) status: StatusCode,
    pub(crate) message: String,
}

impl RouteResolutionError {
    // Only gateway-owned categories leave the planner, never the message body.
    pub(crate) fn route_failure(&self, matched: usize) -> Option<&'static str> {
        Some(match self.message.as_str() {
            "No verified route for Persistent reasoning is available" => "persistent_unverified",
            "No verified route for the requested service tier is available" => "tier_unverified",
            "All matching channels are temporarily disabled" => "channels_disabled",
            "Runtime configuration is not ready"
            | "API key contains an unsupported model rule"
            | "Invalid global rate-limit configuration"
            | "Invalid client rate-limit configuration"
            | "Invalid nested API-key rate-limit configuration"
            | "Nested runtime provider is not available" => "routing_configuration",
            "No available channel supports audio for this request (input_audio)." => {
                "audio_unavailable"
            }
            _ if self.status == StatusCode::NOT_FOUND && matched == 0 => "no_matching_channel",
            _ if matched > 0
                && matches!(self.status, StatusCode::NOT_FOUND | StatusCode::BAD_REQUEST) =>
            {
                "capability_unavailable"
            }
            _ => return None,
        })
    }
}

#[derive(Clone)]
pub(crate) struct AuthContext {
    pub(crate) api_key: Arc<ApiKey>,
    pub(crate) is_admin: bool,
}
