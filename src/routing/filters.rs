use crate::config::snapshot::Provider;
use serde_json::{Map, Value};

pub(crate) const ULTRAFAST_COMPACTION_ONLY: &str = "compaction_ultrafast_only";
pub(crate) const ULTRAFAST_ONLY: &str = "ultrafast_only";

pub(crate) const ALLOW_AUDIO: &str = "allow_audio";
pub(crate) const ALLOW_TOOL_USE: &str = "allow_tool_use";
pub(crate) const ALLOW_PERSISTENT: &str = "allow_persistent";

pub(crate) fn tool_use_requested(endpoint: &str, payload: &Value) -> bool {
    if !(matches!(
        endpoint,
        "/v1/responses" | "/v1/chat/completions" | "/v1/messages"
    ) || crate::protocols::gemini::route(endpoint).is_some()
        || crate::protocols::interactions::is_route(endpoint))
        || payload["tool_choice"] == "none"
        || payload["tool_choice"]["type"] == "none"
    {
        return false;
    }
    payload["tools"]
        .as_array()
        .is_some_and(|tools| !tools.is_empty())
        || (endpoint == "/v1/chat/completions"
            && payload["function_call"] != "none"
            && payload["functions"]
                .as_array()
                .is_some_and(|functions| !functions.is_empty()))
}

pub(crate) fn capability_enabled(provider: &Provider, key: &str) -> bool {
    provider.preferences.get(key).and_then(Value::as_bool) != Some(false)
}

pub(crate) fn request_capabilities(provider: &Provider) -> Value {
    serde_json::json!({
        "audio": capability_enabled(provider, ALLOW_AUDIO),
        "tool": capability_enabled(provider, ALLOW_TOOL_USE),
        "persistent": capability_enabled(provider, ALLOW_PERSISTENT),
        "compaction": provider_accepts_request_type(provider, Some("compaction")),
    })
}

pub(crate) fn provider_accepts_capabilities(
    provider: &Provider,
    facts: &crate::routing::context::RequestFacts,
    persistent: bool,
) -> bool {
    (!facts.audio || capability_enabled(provider, ALLOW_AUDIO))
        && (!facts.tool_use || capability_enabled(provider, ALLOW_TOOL_USE))
        && (!persistent || capability_enabled(provider, ALLOW_PERSISTENT))
}

pub(crate) fn accelerated_only(provider: &Provider) -> bool {
    provider
        .preferences
        .get(ULTRAFAST_ONLY)
        .and_then(Value::as_bool)
        == Some(true)
}

fn compaction_requires_ultrafast(provider: &Provider, request_type: Option<&str>) -> bool {
    request_type == Some("compaction")
        && provider
            .preferences
            .get(ULTRAFAST_COMPACTION_ONLY)
            .and_then(Value::as_bool)
            == Some(true)
}

pub(crate) fn requires_accelerated_tier(provider: &Provider, request_type: Option<&str>) -> bool {
    accelerated_only(provider) || compaction_requires_ultrafast(provider, request_type)
}

pub(crate) fn provider_accepts_requested_tier(
    provider: &Provider,
    request_type: Option<&str>,
    service_tier: Option<&str>,
) -> bool {
    if compaction_requires_ultrafast(provider, request_type) {
        return service_tier == Some("ultrafast");
    }
    !accelerated_only(provider) || matches!(service_tier, Some("fast" | "ultrafast"))
}

pub(crate) fn provider_accepts_endpoint(provider: &Provider, endpoint: &str) -> bool {
    let endpoint = endpoint.trim_end_matches('/');
    if endpoint == "all" {
        return true;
    }
    if crate::protocols::interactions::is_route(endpoint) {
        return crate::providers::interactions::supports_provider(provider);
    }
    if crate::protocols::gemini::route(endpoint).is_some_and(|(_, a)| a == "countTokens") {
        return matches!(
            provider.engine.trim().to_ascii_lowercase().as_str(),
            "gemini" | "vertex" | "vertex-gemini"
        );
    }
    let typesafe = provider.engine.trim().eq_ignore_ascii_case("typesafe");
    typesafe == (endpoint == "/v1/systemone")
}

pub(crate) fn provider_accepts_body(provider: &Provider, bytes: u64) -> bool {
    provider_body_limit(provider).is_none_or(|limit| bytes <= limit)
}

pub(crate) fn provider_body_limit(provider: &Provider) -> Option<u64> {
    parse_byte_limit(provider.preferences.get("max_request_body_bytes")?)
}

pub(crate) fn detect_request_type(payload: &Map<String, Value>) -> Option<&'static str> {
    let is_compaction = payload
        .get("input")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items
                .iter()
                .any(|item| item.get("type").and_then(Value::as_str) == Some("compaction_trigger"))
        });
    is_compaction.then_some("compaction")
}

pub(crate) fn request_type_for_endpoint(
    payload: Option<&Map<String, Value>>,
    endpoint: &str,
) -> Option<&'static str> {
    match endpoint.trim_end_matches('/') {
        "/v1/responses/compact" => Some("compaction"),
        "/v1/responses" => payload.and_then(detect_request_type),
        _ => None,
    }
}

pub(crate) fn provider_accepts_request_type(
    provider: &Provider,
    request_type: Option<&str>,
) -> bool {
    if !provider.only_request_types.is_empty()
        && !request_type.is_some_and(|value| {
            provider
                .only_request_types
                .iter()
                .any(|allowed| allowed.eq_ignore_ascii_case(value))
        })
    {
        return false;
    }
    !request_type.is_some_and(|value| {
        provider
            .excluded_request_types
            .iter()
            .any(|excluded| excluded.eq_ignore_ascii_case(value))
    })
}

pub(crate) fn request_reasoning_effort(payload: &Map<String, Value>) -> Option<String> {
    payload
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .or_else(|| {
            payload
                .get("reasoning")
                .and_then(Value::as_object)
                .and_then(|reasoning| reasoning.get("effort"))
                .and_then(Value::as_str)
        })
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

pub(crate) fn provider_accepts_request_rules(
    provider: &Provider,
    endpoint: &str,
    request_model: &str,
    reasoning_effort: Option<&str>,
    request_type: Option<&str>,
) -> bool {
    let upstream_model = provider
        .models
        .get(request_model)
        .map(String::as_str)
        .unwrap_or(request_model);
    !provider.excluded_request_rules.iter().any(|rule| {
        exclude_request_rule_matches(
            rule,
            endpoint,
            request_model,
            upstream_model,
            reasoning_effort,
            request_type,
        )
    })
}

pub(crate) fn exclude_request_rule_matches(
    rule: &Value,
    endpoint: &str,
    request_model: &str,
    upstream_model: &str,
    reasoning_effort: Option<&str>,
    request_type: Option<&str>,
) -> bool {
    let Some(condition) = rule.get("match").and_then(Value::as_object) else {
        return false;
    };
    if condition.is_empty() {
        return false;
    }
    condition.iter().all(|(key, expected)| match key.as_str() {
        "endpoint" => request_rule_value_matches(expected, Some(endpoint), true),
        "request_model" => request_rule_value_matches(expected, Some(request_model), false),
        "upstream_model" => request_rule_value_matches(expected, Some(upstream_model), false),
        "reasoning_effort" => request_rule_value_matches(expected, reasoning_effort, false),
        "request_type" => request_rule_value_matches(expected, request_type, false),
        _ => false,
    })
}

pub(crate) fn request_rule_value_matches(
    expected: &Value,
    actual: Option<&str>,
    endpoint: bool,
) -> bool {
    if let Some(values) = expected.as_array() {
        return values
            .iter()
            .any(|value| request_rule_value_matches(value, actual, endpoint));
    }
    let (Some(expected), Some(actual)) = (expected.as_str(), actual) else {
        return false;
    };
    let normalize = |value: &str| {
        let mut value = value.trim().trim_end_matches('/').to_ascii_lowercase();
        if endpoint && !value.is_empty() && !value.starts_with('/') {
            value.insert(0, '/');
        }
        value
    };
    let expected = normalize(expected);
    let actual = normalize(actual);
    if expected.is_empty() || actual.is_empty() {
        return false;
    }
    expected == "*"
        || expected == actual
        || expected
            .strip_suffix('*')
            .is_some_and(|prefix| actual.starts_with(prefix))
}

pub(crate) fn parse_byte_limit(value: &Value) -> Option<u64> {
    if let Some(value) = value.as_u64() {
        return (value > 0).then_some(value);
    }
    let raw = value.as_str()?.trim().to_ascii_lowercase().replace('_', "");
    let split = raw
        .find(|character: char| !character.is_ascii_digit() && character != '.')
        .unwrap_or(raw.len());
    let number = raw[..split].trim().parse::<f64>().ok()?;
    let unit = raw[split..].trim();
    let multiplier = match unit {
        "" | "b" | "byte" | "bytes" => 1.0,
        "k" | "kb" => 1_000.0,
        "ki" | "kib" => 1_024.0,
        "m" | "mb" => 1_000_000.0,
        "mi" | "mib" => 1_048_576.0,
        "g" | "gb" => 1_000_000_000.0,
        "gi" | "gib" => 1_073_741_824.0,
        _ => return None,
    };
    let bytes = (number * multiplier) as u64;
    (bytes > 0).then_some(bytes)
}
