//! Version-independent Codex model cards derived from the caller's routes.

use crate::routing::service_tier::Tier;
use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Response, StatusCode};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

pub(crate) const CONTEXT_OVERRIDES: &str = "codex_model_context_overrides";
const CONTEXT_FIELDS: [&str; 2] = ["context_window", "auto_compact_token_limit"];
const GENERIC_CONTEXT_WINDOW: u64 = 272_000;
const GENERIC_MAX_CONTEXT_WINDOW: u64 = 872_000;
const DEFAULT_EFFECTIVE_CONTEXT_PERCENT: u64 = 95;
const GPT_6_2_INSTRUCTIONS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/assets/codex/gpt-6.2-instructions.md"
));

fn templates() -> &'static [Value] {
    static MODELS: OnceLock<Vec<Value>> = OnceLock::new();
    MODELS.get_or_init(|| {
        let catalog: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/codex/codex_models_pro_0_153_2.json"
        )))
        .expect("valid embedded Codex model templates");
        catalog["models"]
            .as_array()
            .expect("Codex model template array")
            .iter()
            .cloned()
            .map(compact_codex_card)
            .collect()
    })
}

// Check both the public alias and upstream model name. Modality-specific models
// cannot become coding models merely by being given a conversational alias.
pub(crate) fn is_conversational_model(model: &str) -> bool {
    let model = model.to_ascii_lowercase();
    let leaf = model.rsplit('/').next().unwrap_or(&model);
    if ["embed", "rerank", "moderation"]
        .iter()
        .any(|part| leaf.contains(part))
    {
        return false;
    }
    if [
        "gpt-image",
        "dall-e",
        "dalle",
        "imagen",
        "flux",
        "stable-diffusion",
        "sora",
        "veo",
        "seedance",
        "whisper",
        "tts-",
        "speech-",
        "audio-",
    ]
    .iter()
    .any(|prefix| leaf.starts_with(prefix))
    {
        return false;
    }
    ![
        "-image",
        "-tts",
        "-speech",
        "-audio",
        "-transcribe",
        "-video",
        "-veo",
    ]
    .iter()
    .any(|part| leaf.contains(part))
}

// Keep canonical instructions byte-for-byte. Codex promotes base_instructions
// into ModelMessages when instructions_template is absent, including when the
// remaining structured tool/approval messages are present. Older clients also
// understand base_instructions, so keep that field instead of two prompt copies.
fn compact_codex_card(mut card: Value) -> Value {
    let fields = card.as_object_mut().expect("model card object");
    if let Some(messages) = fields
        .get_mut("model_messages")
        .and_then(Value::as_object_mut)
    {
        let instructions = messages.remove("instructions_template");
        // Current Codex treats instructions_template as literal text. These old
        // personality substitutions are no longer read by ModelMessages.
        messages.remove("instructions_variables");
        // ModelMessages' optional top-level fields all default to None. Do not
        // recursively strip nulls from tool schemas or other structured values.
        messages.retain(|_, value| !value.is_null());
        if let Some(Value::String(instructions)) = instructions {
            fields.insert("base_instructions".into(), Value::String(instructions));
        }
    }
    if fields
        .get("model_messages")
        .and_then(Value::as_object)
        .is_some_and(serde_json::Map::is_empty)
    {
        fields.remove("model_messages");
    }

    for field in [
        "guardian",
        "description",
        "default_reasoning_level",
        "available_access_programs",
        "availability_nux",
        "upgrade",
        "model_messages",
        "default_verbosity",
        "apply_patch_tool_type",
        "context_window",
        "max_context_window",
        "auto_compact_token_limit",
        "comp_hash",
        "auto_review_model_override",
        "model_specialty",
        "tool_mode",
        "multi_agent_version",
        "multi_agent_reasoning_effort",
    ] {
        if fields.get(field).is_some_and(Value::is_null) {
            fields.remove(field);
        }
    }
    for field in [
        "include_skills_usage_instructions",
        "include_plugin_usage_instructions",
        "supports_image_detail_original",
        "supports_search_tool",
        "supports_experimental_context",
        "use_responses_lite",
        "supports_reasoning_effort_updates",
        "node_repl_auto_review_required",
        "node_repl_disabled",
    ] {
        if fields.get(field) == Some(&Value::Bool(false)) {
            fields.remove(field);
        }
    }
    for field in [
        "include_apps_usage_instructions",
        "supports_reasoning_summary_parameter",
    ] {
        if fields.get(field) == Some(&Value::Bool(true)) {
            fields.remove(field);
        }
    }
    for (field, default) in [
        ("default_reasoning_summary", json!("auto")),
        ("web_search_tool_type", json!("text")),
        (
            "effective_context_window_percent",
            json!(DEFAULT_EFFECTIVE_CONTEXT_PERCENT),
        ),
        ("input_modalities", json!(["text", "image"])),
    ] {
        if fields.get(field) == Some(&default) {
            fields.remove(field);
        }
    }
    // These are not consumed by Codex's ModelInfo. Keep the legacy required
    // supports_reasoning_summaries / supports_parallel_tool_calls booleans.
    for field in [
        "available_in_plans",
        "minimal_client_version",
        "prefer_websockets",
        "requires_sandboxed_review",
    ] {
        fields.remove(field);
    }
    // Template metadata is not evidence about this gateway's routes.
    for field in [
        "additional_speed_tiers",
        "service_tiers",
        "default_service_tier",
    ] {
        fields.remove(field);
    }
    card
}

fn uses_codex_card(name: &str) -> bool {
    let leaf = name.rsplit('/').next().unwrap_or(name).to_ascii_lowercase();
    leaf.starts_with("gpt-") || leaf.starts_with("codex-")
}

fn apply_model_instructions(card: &mut Value) {
    let name = card["slug"].as_str().expect("model card slug");
    let leaf = name.rsplit('/').next().unwrap_or(name);
    if leaf.eq_ignore_ascii_case("gpt-6.3-astra") {
        static MESSAGES: OnceLock<Value> = OnceLock::new();
        let messages = MESSAGES.get_or_init(|| {
            serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/codex/gpt-6.3-astra-messages.json"
            )))
            .expect("valid GPT-6.3 Astra messages")
        });
        card["supported_reasoning_levels"]
            .as_array_mut()
            .expect("Codex efforts")
            .push(json!({
                "effort": "persistent", "description": "Keep working on long-running tasks"
            }));
        card["base_instructions"] = messages["instructions_template"].clone();
        for field in ["persistent_instructions", "persistent_turn_budget"] {
            card["model_messages"][field] = messages[field].clone();
        }
    } else if !uses_codex_card(name)
        || leaf.eq_ignore_ascii_case("gpt-6.2-astra")
        || leaf.eq_ignore_ascii_case("gpt-6.2-sol")
    {
        card["base_instructions"] = json!(GPT_6_2_INSTRUCTIONS);
    }
}

fn fallback_template() -> &'static Value {
    templates()
        .iter()
        .find(|model| model["slug"] == "gpt-5.6-sol")
        .expect("generic Codex compatibility template")
}

#[derive(Clone, Copy, serde::Serialize)]
struct ContextLimits {
    context_window: Option<u64>,
    max_context_window: Option<u64>,
    auto_compact_token_limit: Option<u64>,
    effective_context_window_percent: u64,
}

impl ContextLimits {
    fn from_card(card: &Value) -> Self {
        Self {
            context_window: card["context_window"].as_u64(),
            max_context_window: card["max_context_window"].as_u64(),
            auto_compact_token_limit: card["auto_compact_token_limit"].as_u64(),
            effective_context_window_percent: card["effective_context_window_percent"]
                .as_u64()
                .unwrap_or(DEFAULT_EFFECTIVE_CONTEXT_PERCENT),
        }
    }

    fn for_slug(slug: &str) -> Self {
        let template = templates()
            .iter()
            .find(|template| template["slug"].as_str() == Some(slug))
            .or_else(|| uses_codex_card(slug).then(fallback_template));
        match template {
            Some(template) => Self::from_card(template),
            None => Self {
                context_window: Some(GENERIC_CONTEXT_WINDOW),
                max_context_window: Some(GENERIC_MAX_CONTEXT_WINDOW),
                auto_compact_token_limit: None,
                effective_context_window_percent: DEFAULT_EFFECTIVE_CONTEXT_PERCENT,
            },
        }
    }

    fn validate_override(self, values: &Map<String, Value>) -> Result<(), String> {
        let window = values.get("context_window").and_then(Value::as_u64);
        if let Some(window) = window {
            let ceiling = self.max_context_window.or(self.context_window);
            if ceiling.is_none_or(|ceiling| window > ceiling) {
                return Err(format!(
                    "context_window exceeds the model card limit ({})",
                    ceiling.unwrap_or(0)
                ));
            }
        }
        if let Some(compact) = values
            .get("auto_compact_token_limit")
            .and_then(Value::as_u64)
        {
            if let Some(window) = window.or(self.context_window).or(self.max_context_window) {
                let ceiling =
                    window.saturating_mul(self.effective_context_window_percent.min(90)) / 100;
                if compact > ceiling {
                    return Err(format!(
                        "auto_compact_token_limit exceeds the allowed threshold ({ceiling})"
                    ));
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn context_defaults(models: impl IntoIterator<Item = String>) -> Value {
    json!(models
        .into_iter()
        .map(|slug| {
            let limits = ContextLimits::for_slug(&slug);
            (slug, limits)
        })
        .collect::<BTreeMap<_, _>>())
}

pub(crate) fn validate_context_overrides(
    value: Option<&Value>,
    complete: bool,
) -> Result<(), String> {
    let Some(value) = value else {
        return Ok(());
    };
    let error = |detail: &str| format!("Invalid global preference: {CONTEXT_OVERRIDES}: {detail}");
    let overrides = value
        .as_object()
        .ok_or_else(|| error("expected a map by model slug"))?;
    for (slug, values) in overrides {
        if slug.is_empty()
            || slug.len() > 200
            || slug.trim() != slug
            || slug.chars().any(char::is_control)
        {
            return Err(error("invalid model slug"));
        }
        let values = values
            .as_object()
            .filter(|values| !complete || !values.is_empty())
            .ok_or_else(|| error(&format!("{slug}: expected at least one context setting")))?;
        for (key, value) in values {
            if !CONTEXT_FIELDS.contains(&key.as_str()) {
                return Err(error(&format!("{slug}: unsupported context field")));
            }
            if !value
                .as_u64()
                .is_some_and(|n| (1..=i64::MAX as u64).contains(&n))
            {
                return Err(error(&format!("{slug}: {key} must be a positive integer")));
            }
        }
        if complete {
            ContextLimits::for_slug(slug)
                .validate_override(values)
                .map_err(|detail| error(&format!("{slug}: {detail}")))?;
        }
    }
    Ok(())
}

fn generic_card(name: &str, priority: u64) -> Value {
    json!({
        "slug": name,
        "display_name": name,
        "supported_reasoning_levels": [],
        "shell_type": "shell_command",
        "visibility": "list",
        "supported_in_api": true,
        "priority": priority,
        "support_verbosity": false,
        "truncation_policy": {"mode": "tokens", "limit": 10000},
        "experimental_supported_tools": [],
        // Retain the previous generic catalog's context/modality settings. They
        // are compatibility metadata, not inferred provider-specific limits.
        "context_window": GENERIC_CONTEXT_WINDOW,
        "max_context_window": GENERIC_MAX_CONTEXT_WINDOW,
        "apply_patch_tool_type": "freeform",
        "input_modalities": ["text", "image"],
        "supports_reasoning_summary_parameter": false,
        "supports_reasoning_summaries": false,
        "supports_parallel_tool_calls": true,
    })
}

#[derive(Default)]
pub(crate) struct Capabilities {
    pub(crate) tiers: BTreeSet<Tier>,
    pub(crate) astra_audio: bool,
    pub(crate) gemini_effort: Option<crate::providers::gemini_effort::Preset>,
    pub(crate) context_override: Option<Value>,
}

fn catalog(models: &BTreeMap<String, Capabilities>) -> Value {
    let mut remaining: BTreeSet<&str> = models.keys().map(String::as_str).collect();
    let templates = templates();
    let mut cards = Vec::with_capacity(remaining.len());
    for template in templates {
        if template["slug"]
            .as_str()
            .is_some_and(|id| remaining.remove(id))
        {
            cards.push(template.clone());
        }
    }
    let fallback = fallback_template();
    let first_priority = templates
        .iter()
        .filter_map(|model| model["priority"].as_u64())
        .max()
        .unwrap_or(0)
        + 1;
    for (index, name) in remaining.into_iter().enumerate() {
        let priority = first_priority + index as u64;
        let card = if uses_codex_card(name) {
            let mut card = fallback.clone();
            card["slug"] = json!(name);
            card["display_name"] = json!(name);
            card["description"] = json!(name);
            card["priority"] = json!(priority);
            card
        } else {
            generic_card(name, priority)
        };
        cards.push(card);
    }
    for card in &mut cards {
        let slug = card["slug"].as_str().expect("model card slug");
        let capabilities = &models[slug];
        apply_model_instructions(card);
        if capabilities.astra_audio {
            card["input_modalities"] = json!(["text", "image", "audio"]);
        }
        // The active base and a retained overlay may have been authored against different revisions.
        if let Some(values) = capabilities
            .context_override
            .as_ref()
            .and_then(Value::as_object)
        {
            if ContextLimits::from_card(card)
                .validate_override(values)
                .is_ok()
            {
                for key in CONTEXT_FIELDS {
                    if let Some(value) = values.get(key) {
                        card[key] = value.clone();
                    }
                }
            }
        }
        if let Some(effort) = capabilities.gemini_effort {
            card["default_reasoning_level"] = json!(effort.default_level());
            card["supported_reasoning_levels"] = effort.options();
        }
        let tiers = &capabilities.tiers;
        if !tiers.is_empty() {
            card["service_tiers"] = json!(tiers
                .iter()
                .filter_map(|tier| Some(match tier {
                    Tier::Fast => json!({
                        "id": "priority", "name": "Fast", "description": "Priority processing."
                    }),
                    Tier::Ultrafast => json!({
                        "id": "ultrafast", "name": "Ultra Fast", "description": "Ultra Fast processing."
                    }),
                    Tier::Persistent | Tier::Audio => return None,
                }))
                .collect::<Vec<_>>());
        }
        if tiers.contains(&Tier::Fast) {
            // Legacy Codex clients only recognize Fast in this array.
            card["additional_speed_tiers"] = json!(["fast"]);
        }
    }
    json!({"models": cards})
}

pub(crate) fn response(
    models: &BTreeMap<String, Capabilities>,
    headers: &HeaderMap,
) -> Response<Body> {
    let body = serde_json::to_vec(&catalog(models)).expect("serializable model catalog");
    let etag = format!("\"{:x}\"", Sha256::digest(&body));
    let unchanged = headers.get_all("if-none-match").iter().any(|value| {
        value.to_str().ok().is_some_and(|value| {
            value.split(',').any(|candidate| {
                let candidate = candidate.trim();
                candidate == "*" || candidate.strip_prefix("W/").unwrap_or(candidate) == etag
            })
        })
    });
    let mut response = Response::builder()
        .status(if unchanged {
            StatusCode::NOT_MODIFIED
        } else {
            StatusCode::OK
        })
        .header("etag", etag)
        .header("cache-control", "private, no-cache")
        .header("vary", "Authorization, X-Api-Key")
        .header("x-uni-api-models-source", "key-scoped-catalog");
    if !unchanged {
        response = response
            .header("content-type", HeaderValue::from_static("application/json"))
            .header("content-length", body.len());
    }
    response
        .body(if unchanged {
            Body::empty()
        } else {
            Body::from(body)
        })
        .expect("valid model catalog response")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn catalog(models: &[String]) -> Value {
        super::catalog(
            &models
                .iter()
                .cloned()
                .map(|name| (name, Capabilities::default()))
                .collect(),
        )
    }

    #[test]
    fn modality_filter_keeps_conversation_and_rejects_generation_and_embeddings() {
        for model in [
            "gpt-6-astra",
            "gpt-6-sol",
            "claude-opus-5",
            "gemini-3.8-flash",
            "grok-4.6",
            "deepseek-v4-pro",
            "vendor/claude-sonnet",
            "codex-auto-review",
        ] {
            assert!(is_conversational_model(model), "{model}");
        }
        for model in [
            "gpt-image-2",
            "gpt-image-2.5",
            "GPT-IMAGE-2.5",
            "vendor/gpt-image-2",
            "gemini-embedding-001",
            "text-embedding-004",
            "jina-embeddings-v3",
            "bge-m3-embedding",
            "rerank-v3",
            "gemini-3-pro-image",
            "gemini-3.1-flash-image-preview",
            "gemini-2.5-flash-tts",
            "dall-e-3",
            "sora-2",
            "gemini-veo-3",
            "seedance-2-0",
            "whisper-1",
        ] {
            assert!(!is_conversational_model(model), "{model}");
        }
    }

    #[test]
    fn preserves_known_cards_and_synthesizes_new_names_without_duplicates() {
        let models = [
            "gpt-6-sol",
            "claude-opus-5",
            "gpt-6-astra",
            "gpt-6-sol",
            "codex-auto-review",
        ]
        .map(str::to_owned);
        let value = catalog(&models);
        let cards = value["models"].as_array().unwrap();
        assert_eq!(cards.len(), 4);
        let astra = cards.iter().find(|m| m["slug"] == "gpt-6-astra").unwrap();
        assert_eq!(astra["context_window"], 600000);
        assert_eq!(astra["max_context_window"], 872000);
        assert_eq!(
            astra,
            templates()
                .iter()
                .find(|m| m["slug"] == "gpt-6-astra")
                .unwrap()
        );
        let helper = cards
            .iter()
            .find(|m| m["slug"] == "codex-auto-review")
            .unwrap();
        assert_eq!(helper["visibility"], "hide");
        let fallback = templates()
            .iter()
            .find(|m| m["slug"] == "gpt-5.6-sol")
            .unwrap();
        for slug in ["gpt-6-sol"] {
            let card = cards.iter().find(|m| m["slug"] == slug).unwrap();
            assert_eq!(card["display_name"], slug);
            for (field, value) in fallback.as_object().unwrap() {
                if ![
                    "slug",
                    "display_name",
                    "description",
                    "priority",
                    "model_messages",
                ]
                .contains(&field.as_str())
                {
                    assert_eq!(&card[field], value, "{slug}: {field}");
                }
            }
            assert!(card.get("model_messages").is_none());
            assert_eq!(card["base_instructions"], fallback["base_instructions"]);
        }
        assert_eq!(catalog(&[]), json!({"models":[]}));
        assert_eq!(
            catalog(&models),
            catalog(&models.into_iter().rev().collect::<Vec<_>>())
        );
    }

    #[test]
    fn synthesized_catalog_keeps_astra_context_and_full_instructions() {
        let mut models = templates()
            .iter()
            .filter_map(|model| model["slug"].as_str().map(str::to_owned))
            .collect::<Vec<_>>();
        models.extend((0..26).map(|index| format!("custom-model-{index}")));
        let value = catalog(&models);
        let body = serde_json::to_vec(&value).unwrap();
        assert!(!String::from_utf8_lossy(&body)
            .to_ascii_lowercase()
            .contains("uni-api"));

        let astra = value["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|model| model["slug"] == "gpt-6-astra")
            .unwrap();
        assert_eq!(astra["context_window"], 600000);
        assert_eq!(astra["max_context_window"], 872000);

        let custom = value["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|model| model["slug"] == "custom-model-0")
            .unwrap();
        assert!(custom.get("model_messages").is_none());
        assert_eq!(custom["base_instructions"], GPT_6_2_INSTRUCTIONS);
    }

    #[test]
    fn all_gpt_prompts_and_structured_rules_are_preserved() {
        let original: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/codex/codex_models_pro_0_153_2.json"
        )))
        .unwrap();
        for before in original["models"].as_array().unwrap() {
            let after = templates()
                .iter()
                .find(|m| m["slug"] == before["slug"])
                .unwrap();
            let prompt = before["model_messages"]["instructions_template"]
                .as_str()
                .unwrap_or_else(|| before["base_instructions"].as_str().unwrap());
            assert_eq!(after["base_instructions"], prompt, "{}", before["slug"]);
            for (field, value) in before["model_messages"].as_object().unwrap() {
                if !["instructions_template", "instructions_variables"].contains(&field.as_str())
                    && !value.is_null()
                {
                    assert_eq!(
                        &after["model_messages"][field], value,
                        "{}: {field}",
                        before["slug"]
                    );
                }
            }
            for field in [
                "context_window",
                "max_context_window",
                "visibility",
                "priority",
                "supported_reasoning_levels",
                "supports_parallel_tool_calls",
                "supports_reasoning_summaries",
            ] {
                assert_eq!(after[field], before[field], "{}: {field}", before["slug"]);
            }
        }
    }

    #[test]
    fn other_gpt_and_internal_codex_aliases_keep_the_legacy_fallback() {
        for name in ["gpt-6-sol", "vendor/gpt-6.1-sol", "codex-future"] {
            let value = catalog(&[name.to_owned()]);
            let card = &value["models"][0];
            assert_eq!(
                card["base_instructions"],
                templates()
                    .iter()
                    .find(|m| m["slug"] == "gpt-5.6-sol")
                    .unwrap()["base_instructions"]
            );
        }
    }

    #[test]
    fn gpt_6_3_astra_keeps_persistent_messages_separate_from_the_default_prompt() {
        for name in ["gpt-6.3-astra", "vendor/GPT-6.3-Astra"] {
            let value = catalog(&[name.to_owned()]);
            let card = &value["models"][0];
            let messages = &card["model_messages"];
            assert_eq!(
                hex::encode(Sha256::digest(card["base_instructions"].as_str().unwrap())),
                "6e6fec53f844610a8e2283eb363f6796ac96ae04a6ac9cdbaab04edc1b968655"
            );
            assert_eq!(
                hex::encode(Sha256::digest(
                    messages["persistent_instructions"].as_str().unwrap()
                )),
                "f13237bcc5af66c6bd936b34c06238ff5e984139a71b9fc16f19a104a93af829"
            );
            let budget = &messages["persistent_turn_budget"];
            assert_eq!(budget["budget_seconds"], 86_400);
            assert_eq!(budget["refresh_interval_seconds"], 43_200);
            assert!(messages.get("instructions_template").is_none());
            assert_eq!(
                card["context_window"],
                fallback_template()["context_window"]
            );
        }
        for name in ["gpt-6.2-astra", "gpt-6.3-sol", "gpt-6.3-astra-custom"] {
            let value = catalog(&[name.to_owned()]);
            assert!(value["models"][0].get("model_messages").is_none());
        }
    }

    #[test]
    fn gpt_6_2_and_other_conversational_models_share_the_full_published_prompt() {
        assert_eq!(
            format!("{:x}", Sha256::digest(GPT_6_2_INSTRUCTIONS)),
            "aa47d2dee261594c4944241b646088730d74d87afa4da8d2da0554540a5e7623"
        );
        for name in ["gpt-6.2-astra", "gpt-6.2-sol", "vendor/GPT-6.2-sol"] {
            let value = catalog(&[name.to_owned()]);
            let card = &value["models"][0];
            assert_eq!(card["base_instructions"], GPT_6_2_INSTRUCTIONS);
            assert_eq!(
                card["context_window"],
                fallback_template()["context_window"]
            );
            assert_eq!(
                card["supported_reasoning_levels"],
                fallback_template()["supported_reasoning_levels"]
            );
        }
        for name in [
            "claude-opus-5",
            "gemini-3.8-flash",
            "grok-4.6",
            "deepseek-v4-pro",
            "vendor/claude-sonnet",
            "custom-chat",
        ] {
            let value = catalog(&[name.to_owned()]);
            let card = &value["models"][0];
            assert_eq!(card["base_instructions"], GPT_6_2_INSTRUCTIONS, "{name}");
            assert_eq!(card["supported_reasoning_levels"], json!([]));
            assert_eq!(card["experimental_supported_tools"], json!([]));
            assert_eq!(card["context_window"], 272000);
            assert_eq!(card["max_context_window"], 872000);
            assert_eq!(card["supports_reasoning_summary_parameter"], false);
            assert_eq!(card["support_verbosity"], false);
            assert!(card.get("service_tiers").is_none());
            assert!(card.get("use_responses_lite").is_none());
            assert!(card.get("tool_mode").is_none());
        }
    }

    #[test]
    fn large_catalog_does_not_drop_cards_or_shorten_instructions() {
        let mut models = templates()
            .iter()
            .filter(|m| m["slug"] != "gpt-reserve" && m["slug"] != "gpt-5.3-codex-spark")
            .map(|m| m["slug"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>();
        models.extend(["gpt-6-luna", "gpt-6-sol", "gpt-6.1-sol"].map(str::to_owned));
        models.extend((0..32).map(|i| format!("third-party-model-{i:03}")));
        let value = catalog(&models);
        assert_eq!(value["models"].as_array().unwrap().len(), 43);
        // More routes must not silently remove cards or alter existing ones.
        models.extend((32..132).map(|i| format!("third-party-model-{i:03}")));
        let expanded = catalog(&models);
        assert_eq!(expanded["models"].as_array().unwrap().len(), 143);
        assert!(serde_json::to_vec(&expanded).unwrap().len() > 1024 * 1024);
        for card in value["models"].as_array().unwrap() {
            assert_eq!(
                expanded["models"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|m| m["slug"] == card["slug"])
                    .unwrap(),
                card
            );
        }
        for card in expanded["models"].as_array().unwrap() {
            let name = card["slug"].as_str().unwrap();
            if name.starts_with("third-party-model-") {
                assert_eq!(card["base_instructions"], GPT_6_2_INSTRUCTIONS, "{name}");
            }
        }
    }

    #[tokio::test]
    async fn etag_tracks_the_authorized_body_and_never_uses_upstream_etag() {
        let mut models = BTreeMap::from([("gemini-4-neon".to_owned(), Capabilities::default())]);
        let response = response(&models, &HeaderMap::new());
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["cache-control"], "private, no-cache");
        let etag = response.headers()["etag"].clone();
        let length = response.headers()["content-length"]
            .to_str()
            .unwrap()
            .parse::<usize>()
            .unwrap();
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(body.len(), length);
        let mut headers = HeaderMap::new();
        headers.insert("if-none-match", etag);
        let cached = super::response(&models, &headers);
        assert_eq!(cached.status(), StatusCode::NOT_MODIFIED);
        assert!(axum::body::to_bytes(cached.into_body(), usize::MAX)
            .await
            .unwrap()
            .is_empty());
        models.get_mut("gemini-4-neon").unwrap().gemini_effort =
            Some(crate::providers::gemini_effort::Preset::Extended);
        assert_eq!(super::response(&models, &headers).status(), StatusCode::OK);
    }
}
