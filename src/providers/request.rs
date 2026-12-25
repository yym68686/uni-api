use crate::config::snapshot::Provider;
use crate::protocols::conversion::chat_to_cloudflare;
use crate::protocols::conversion::chat_to_cohere;
use crate::protocols::conversion::chat_to_doubao_translation;
use crate::protocols::conversion::chat_to_responses;
use crate::protocols::conversion::extract_translation_text;
use crate::protocols::conversion::normalize_jina_embedding;
use crate::protocols::conversion::openai_tts_to_minimax;
use crate::protocols::conversion::responses_to_chat_request;
use crate::protocols::responses::compaction;
use crate::providers::anthropic::chat_to_claude;
use crate::providers::cloud::aws_bedrock_url;
use crate::providers::cloud::azure_chat_url;
use crate::providers::cloud::cloudflare_url;
use crate::providers::cloud::databricks_chat_url;
use crate::providers::cloud::normalize_azure_token_limit;
use crate::providers::cloud::sign_aws_request;
use crate::providers::cloud::vertex_claude_url;
use crate::providers::codex::CODEX_USER_AGENT;
use crate::providers::endpoints::endpoint_url;
use crate::providers::endpoints::messages_url;
use crate::providers::endpoints::preserve_messages_beta_query;
use crate::providers::endpoints::responses_url;
use crate::providers::endpoints::typesafe_endpoint_url;
use crate::providers::gemini::chat_to_gemini;
use crate::providers::gemini::gemini_url;
use crate::providers::gemini::uses_native_api;
use crate::providers::overrides::apply_overrides;
use crate::providers::types::AttemptBody;
use crate::providers::types::DownstreamProtocol;
use crate::providers::types::PreparedAttempt;
use crate::providers::types::PreparedInput;
use crate::providers::types::ResponseAdapter;
use crate::providers::vertex::vertex_gemini_url;
use crate::providers::video::callxyq_video_payload;
use crate::providers::video::callxyq_video_url;
use crate::providers::video::content_generation_to_lingjing;
use crate::providers::video::estimate_video_tokens;
use crate::providers::video::lingjing_url;
use crate::providers::video::value_text;
use crate::transport::multipart::multipart_output_boundary;
use crate::transport::spool::SpoolObservation;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, Uri};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use serde_json::{json, Map, Value};
use url::Url;

pub(crate) const ALPHA_SEARCH_ENDPOINT: &str = "/v1/alpha/search";

// Codex attaches these local identifiers even to non-OpenAI requests. Leave
// unfamiliar shapes intact so normal protocol validation still applies.
fn strip_client_identifiers(payload: &mut Value) {
    let Some(root) = payload.as_object_mut() else {
        return;
    };
    let Some(ids) = root.get("client_metadata").and_then(Value::as_object) else {
        return;
    };
    if !ids.is_empty()
        && ids.iter().all(|(key, value)| {
            value.is_string()
                && matches!(
                    key.as_str(),
                    "session_id" | "thread_id" | "x-codex-installation-id" | "x-codex-window-id"
                )
        })
    {
        root.remove("client_metadata");
    }
}

// Pure request preparation for the administrator preview. No send, OAuth
// refresh, key scheduling or model invocation occurs here.
pub(crate) fn preview_channel_request(
    provider: &Provider,
    global: &serde_json::Map<String, Value>,
    model: &str,
    upstream: &str,
    endpoint: &str,
    mut payload: Value,
) -> Result<Value, String> {
    let uri: Uri = endpoint
        .parse()
        .map_err(|_| "invalid preview endpoint".to_owned())?;
    if compaction::responses_endpoint(endpoint) {
        compaction::restore_history(&mut payload)?;
    } else if crate::protocols::interactions::is_route(endpoint) {
        crate::protocols::interactions::validate(&payload)?;
    }
    let input = PreparedInput {
        _memory_reservations: Vec::new(),
        payload: Some(payload),
        replay: None,
        observation: SpoolObservation::default(),
        default_model: String::new(),
        content_type: "application/json".into(),
    };
    let attempt = build_attempt(
        provider,
        global,
        "preview-key",
        model,
        upstream,
        &Method::POST,
        &uri,
        endpoint,
        &HeaderMap::new(),
        &input,
        "preview",
    )?;
    let body = match attempt.body {
        AttemptBody::Json(bytes) => serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null),
        _ => Value::Null,
    };
    let mut url = Url::parse(&attempt.url).map_err(|_| "invalid prepared endpoint".to_owned())?;
    url.set_query(None);
    let mut preview = json!({"url":url.to_string(),"method":attempt.method.as_str(),"header_names":attempt.headers.keys().map(|h|h.as_str()).collect::<Vec<_>>(),"body":body,"stream":attempt.upstream_stream,"upstream_stream":attempt.upstream_stream,"downstream_stream":attempt.downstream_stream});
    if let DownstreamProtocol::InteractionsCompat(options)
    | DownstreamProtocol::InteractionsNative(options) = attempt.downstream_protocol
    {
        if let Some(warning) = options.warning() {
            preview["interactions_omitted"] = json!(warning);
        }
    }
    Ok(preview)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_attempt(
    provider: &Provider,
    global: &serde_json::Map<String, Value>,
    provider_key: &str,
    request_model: &str,
    original_model: &str,
    method: &Method,
    uri: &Uri,
    path: &str,
    incoming_headers: &HeaderMap,
    input: &PreparedInput,
    request_id: &str,
) -> Result<PreparedAttempt, String> {
    let is_alpha_search = path == ALPHA_SEARCH_ENDPOINT;
    let is_systemone = path == "/v1/systemone";
    let engine = provider.engine.trim().to_ascii_lowercase();
    let request_type = crate::routing::filters::request_type_for_endpoint(
        input.payload.as_ref().and_then(Value::as_object),
        path,
    );
    let prompt_compaction = request_type == Some("compaction")
        && super::responses::prompt_compaction(provider, request_model, original_model);
    let generation_path = if prompt_compaction {
        "/v1/responses"
    } else {
        path
    };
    if !crate::routing::filters::provider_accepts_endpoint(provider, path) {
        return Err("Provider does not support this endpoint".into());
    }
    if crate::protocols::interactions::is_route(path) {
        if !super::interactions::supports_model(provider, request_model) {
            return Err("Interactions requires a text generation model".into());
        }
        if super::interactions::native(provider, request_model) {
            return super::interactions::prepare(
                provider,
                provider_key,
                request_model,
                original_model,
                input.payload.as_ref(),
                request_id,
            );
        }
        let payload = input.payload.as_ref().ok_or("Interactions requires JSON")?;
        if crate::protocols::interactions::structured_text_requested(payload) {
            return Err(
                "Interactions capability unavailable: structured output on this upstream channel"
                    .into(),
            );
        }
        let mut compat = crate::protocols::interactions::Compat::default();
        let mut chat = crate::protocols::interactions::to_chat(payload, &mut compat);
        super::interactions::translate_thinking_level(
            provider,
            original_model,
            payload,
            &mut chat,
            &mut compat,
        );
        let bridge = PreparedInput {
            _memory_reservations: input._memory_reservations.clone(),
            payload: Some(chat),
            replay: None,
            observation: input.observation.clone(),
            default_model: request_model.into(),
            content_type: "application/json".into(),
        };
        let mut attempt = build_attempt(
            provider,
            global,
            provider_key,
            request_model,
            original_model,
            method,
            &Uri::from_static("/v1/chat/completions"),
            "/v1/chat/completions",
            &HeaderMap::new(),
            &bridge,
            request_id,
        )?;
        super::interactions::finalize_translation(provider, payload, compat, &mut attempt)?;
        return Ok(attempt);
    }
    let native_responses_wire = compaction::responses_endpoint(path)
        && ((matches!(engine.as_str(), "gpt" | "codex") || request_type == Some("compaction"))
            && super::stream_mode::responses_wire(&engine, &provider.base_url));
    let gemini = crate::protocols::gemini::route(path);
    let native_gemini = gemini.is_some() && uses_native_api(&engine);
    let chat_grounding = crate::protocols::gemini::grounding::chat_requested(
        path,
        request_model,
        input.payload.as_ref(),
    );
    let require_grounding = crate::protocols::gemini::grounding::requested(uri) || chat_grounding;
    if require_grounding && !uses_native_api(&engine) {
        return Err("Google Search grounding requires a native Gemini channel".into());
    }
    let downstream_protocol = if gemini.is_some_and(|(_, a)| a != "countTokens") {
        DownstreamProtocol::Gemini
    } else if generation_path == "/v1/responses" && !native_responses_wire {
        DownstreamProtocol::ResponsesCompat
    } else {
        DownstreamProtocol::Native
    };
    let downstream_stream = !(prompt_compaction && path == "/v1/responses/compact")
        && gemini
            .map(|(_, a)| a == "streamGenerateContent")
            .unwrap_or_else(|| {
                !is_alpha_search
                    && !is_systemone
                    && input
                        .payload
                        .as_ref()
                        .and_then(|payload| payload.get("stream"))
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
            });
    let provider_stream = downstream_stream && !chat_grounding;
    let chat_stream_include_usage = path == "/v1/chat/completions"
        && input
            .payload
            .as_ref()
            .and_then(|payload| payload.pointer("/stream_options/include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
    let is_search = matches!(path, "/search" | "/v1/search");
    let jina_search = is_search
        && (provider.name.eq_ignore_ascii_case("jina")
            || provider
                .base_url
                .to_ascii_lowercase()
                .contains("api.jina.ai"));
    let proxy = provider
        .preferences
        .get("proxy")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let _ = proxy;

    if let Some((storage, observation)) = &input.replay {
        let url = endpoint_url(provider.base_url.as_ref(), path, method, uri)?;
        let dashscope_transcription = path == "/v1/audio/transcriptions"
            && provider
                .base_url
                .to_ascii_lowercase()
                .contains("dashscope.aliyuncs.com");
        let multipart_boundary = (!dashscope_transcription
            && input.content_type.starts_with("multipart/form-data"))
        .then(|| multipart_output_boundary(request_id));
        let outgoing_content_type = multipart_boundary
            .as_ref()
            .map(|boundary| format!("multipart/form-data; boundary={boundary}"))
            .or_else(|| dashscope_transcription.then(|| "application/json".into()));
        let mut headers = provider_headers(
            provider,
            provider_key,
            incoming_headers,
            request_id,
            &engine,
            false,
            outgoing_content_type
                .as_deref()
                .or(Some(input.content_type.as_str())),
        )?;
        headers.remove("content-length");
        let body = if dashscope_transcription {
            AttemptBody::DashscopeTranscription {
                storage: storage.clone_for_replay(),
                observation: observation.clone(),
                source_content_type: input.content_type.clone(),
                model: original_model.to_owned(),
                provider_key: provider_key.to_owned(),
            }
        } else if let Some(boundary) = multipart_boundary {
            AttemptBody::MultipartRewrite {
                storage: storage.clone_for_replay(),
                observation: observation.clone(),
                source_content_type: input.content_type.clone(),
                boundary,
                model: original_model.to_owned(),
            }
        } else {
            AttemptBody::Replay(storage.clone_for_replay(), observation.clone())
        };
        return Ok(PreparedAttempt {
            passive: Default::default(),
            tool_schema_repairs: Default::default(),
            dispatch: None,
            provider_rate: None,
            method: method.clone(),
            url,
            headers,
            body,
            adapter: ResponseAdapter::Passthrough,
            downstream_stream: false,
            upstream_stream: false,
            request_model: request_model.to_owned(),
            original_model: original_model.to_owned(),
            request_type,
            prompt_compaction,
            wire_model: None,
            downstream_protocol,
            chat_stream_include_usage,
            require_grounding: false,
            reject_undeclared_gemini_web_search: false,
            required_chat_tool: None,
            provider_key: provider_key.to_owned(),
            estimated_video_tokens: None,
        });
    }

    let mut payload = input.payload.clone().unwrap_or_else(|| json!({}));
    let exact_fingerprint = incoming_headers
        .get(crate::routing::planner::FINGERPRINT_PROTOCOL_HEADER)
        .is_some_and(|p| crate::routing::planner::discovery_protocol(p).is_none());
    if !exact_fingerprint
        && (path == "/v1/messages" || gemini.is_some_and(|(_, action)| action != "countTokens"))
    {
        strip_client_identifiers(&mut payload);
    }
    let mut summary_parts = None;
    if prompt_compaction {
        compaction::restore_history(&mut payload)?;
        let gemini_wire = uses_native_api(&engine);
        let gemini_compat_image =
            !gemini_wire && super::gemini_effort::route(provider, original_model).is_some();
        summary_parts = compaction::summary_request(&mut payload, |part| {
            if gemini_wire {
                super::gemini::compaction_media_part(part)
            } else if gemini_compat_image {
                super::gemini::compaction_compat_image(part)
            } else {
                None
            }
        })?;
        if !gemini_wire {
            if let Some(mut parts) = summary_parts.take() {
                // Responses-shaped input lets OpenRouter and other compatible
                // Gemini routes use their existing image conversions.
                for part in &mut parts {
                    if part.get("text").is_some() {
                        part["type"] = json!("input_text");
                    }
                }
                payload["input"] = json!([{"type":"message","role":"user","content":parts}]);
            }
        }
    } else if downstream_protocol == DownstreamProtocol::ResponsesCompat {
        if compaction::has_opaque_history(&payload) {
            return Err("This route cannot read the native compaction item".into());
        }
        if compaction::references_stored_history(&payload) {
            return Err("This route requires full input history without previous_response_id or conversation".into());
        }
    }
    let gemini_effort = if matches!(generation_path, "/v1/responses" | "/v1/chat/completions") {
        if let Some((preset, wire)) = super::gemini_effort::route(provider, original_model) {
            super::gemini_effort::selected(preset, original_model, &payload)?
                .map(|effort| (wire, effort))
        } else {
            None
        }
    } else {
        None
    };
    if matches!(
        gemini_effort,
        Some((super::gemini_effort::Wire::OpenRouterMessages, _))
    ) {
        if let Some(root) = payload.as_object_mut() {
            // Avoid Anthropic's generic Chat effort-to-budget conversion.
            super::gemini_effort::remove_openai_effort(root);
        }
    }
    if generation_path == "/v1/responses" {
        if let Some(root) = payload.as_object_mut() {
            crate::routing::service_tier::strip_for_standard(root, provider);
        }
    }
    let mut repaired_calls = Default::default();
    if downstream_protocol == DownstreamProtocol::ResponsesCompat {
        if matches!(engine.as_str(), "claude" | "vertex-claude" | "aws") {
            // The original Responses item IDs are lost during Chat conversion.
            repaired_calls = super::anthropic::split_calls::repair(&mut payload);
        }
        payload = if matches!(engine.as_str(), "gemini" | "vertex" | "vertex-gemini") {
            crate::protocols::conversion::responses_to_gemini_chat_request(
                &payload,
                original_model,
            )?
        } else {
            responses_to_chat_request(&payload, original_model)?
        };
        // Anthropic extensions must survive Responses -> Chat -> Claude, but
        // must not leak into unrelated provider adapters.
        if matches!(engine.as_str(), "claude" | "vertex-claude" | "aws") {
            for field in ["thinking", "output_config"] {
                if let Some(value) = input.payload.as_ref().and_then(|v| v.get(field)) {
                    payload[field] = value.clone();
                }
            }
        }
    }
    if gemini.is_some() && !native_gemini {
        payload =
            crate::protocols::gemini::request_to_chat(&payload, original_model, downstream_stream)?;
        let responses = engine == "codex"
            || provider
                .base_url
                .to_ascii_lowercase()
                .contains("/responses");
        let claude = matches!(engine.as_str(), "claude" | "vertex-claude" | "aws");
        if (responses || claude) && payload.get("n").is_some_and(|n| n.as_i64() != Some(1)) {
            return Err("candidateCount must be 1 for Responses and Messages providers".into());
        }
        let unsupported: &[&str] = if responses {
            &["top_k", "stop", "seed"]
        } else if claude {
            &["seed", "response_format"]
        } else {
            &[]
        };
        for field in unsupported {
            if payload.get(*field).is_some() {
                return Err(format!(
                    "{field} is not supported by this upstream protocol"
                ));
            }
        }
    }
    if native_gemini && gemini.is_some_and(|(_, action)| action == "countTokens") {
        if let Some(request) = payload.get_mut("generateContentRequest") {
            if !request.is_object() {
                return Err("generateContentRequest must be an object".into());
            }
            request["model"] = json!(format!("models/{original_model}"));
        }
    }
    let wire_path =
        if downstream_protocol == DownstreamProtocol::ResponsesCompat || gemini.is_some() {
            "/v1/chat/completions"
        } else {
            generation_path
        };
    let estimated_video_tokens = (path == "/v1/video/tasks")
        .then(|| estimate_video_tokens(&payload))
        .flatten();
    let (url, adapter, upstream_stream) = match engine.as_str() {
        _ if native_gemini => {
            let url = if matches!(engine.as_str(), "vertex" | "vertex-gemini") {
                vertex_gemini_url(provider, original_model, provider_key, provider_stream)?
            } else {
                gemini_url(
                    provider.base_url.as_ref(),
                    original_model,
                    provider_key,
                    provider_stream,
                )?
            };
            let url = if gemini.is_some_and(|(_, action)| action == "countTokens") {
                url.replace(":generateContent", ":countTokens")
            } else {
                url
            };
            (
                url,
                if gemini.is_some_and(|(_, a)| a == "countTokens") {
                    ResponseAdapter::Passthrough
                } else {
                    ResponseAdapter::GeminiToChat
                },
                provider_stream,
            )
        }
        "typesafe" => {
            set_model(&mut payload, original_model)?;
            (
                typesafe_endpoint_url(provider.base_url.as_ref())?,
                ResponseAdapter::Passthrough,
                false,
            )
        }
        "codex" if wire_path == "/v1/chat/completions" => {
            payload = chat_to_responses(&payload, original_model)?;
            (
                responses_url(provider.base_url.as_ref()),
                ResponseAdapter::ResponsesToChat,
                provider_stream,
            )
        }
        "gpt" | "openrouter" | "azure" | "azure-databricks" | "cloudflare"
            if wire_path == "/v1/chat/completions"
                && provider
                    .base_url
                    .to_ascii_lowercase()
                    .contains("/responses") =>
        {
            payload = chat_to_responses(&payload, original_model)?;
            (
                responses_url(provider.base_url.as_ref()),
                ResponseAdapter::ResponsesToChat,
                provider_stream,
            )
        }
        _ if uses_native_api(&engine) && wire_path == "/v1/chat/completions" => {
            let allow_continuation = downstream_protocol != DownstreamProtocol::ResponsesCompat
                || input
                    .payload
                    .as_ref()
                    .is_some_and(crate::providers::gemini::responses_allow_gemini_continuation);
            payload = chat_to_gemini(&payload, original_model, allow_continuation)?;
            if chat_grounding {
                payload["tools"] = json!([{"googleSearch": {}}]);
            }
            if let Some(parts) = summary_parts {
                // The shared adapter built the summary's system instruction
                // and generation settings. Supply its ordered user content.
                payload["contents"] = json!([{"role":"user","parts":parts}]);
            }
            (
                if matches!(engine.as_str(), "vertex" | "vertex-gemini") {
                    vertex_gemini_url(provider, original_model, provider_key, provider_stream)?
                } else {
                    gemini_url(
                        provider.base_url.as_ref(),
                        original_model,
                        provider_key,
                        provider_stream,
                    )?
                },
                ResponseAdapter::GeminiToChat,
                provider_stream,
            )
        }
        "vertex-claude" if wire_path == "/v1/chat/completions" => {
            payload = chat_to_claude(&payload, original_model)?;
            (
                vertex_claude_url(provider, original_model)?,
                ResponseAdapter::ClaudeToChat,
                provider_stream,
            )
        }
        "claude" if wire_path == "/v1/chat/completions" => {
            let mut target = serde_json::Map::from_iter([("model".into(), json!(original_model))]);
            apply_overrides(&mut target, provider, request_model);
            let target_model = target.get("model").and_then(Value::as_str).unwrap_or("");
            payload = chat_to_claude(&payload, target_model)?;
            (
                messages_url(provider.base_url.as_ref())?,
                ResponseAdapter::ClaudeToChat,
                provider_stream,
            )
        }
        "aws" if wire_path == "/v1/chat/completions" => {
            payload = chat_to_claude(&payload, original_model)?;
            if let Some(root) = payload.as_object_mut() {
                root.remove("model");
                root.remove("stream");
                root.insert(
                    "anthropic_version".into(),
                    Value::String("bedrock-2023-05-31".into()),
                );
            }
            (
                aws_bedrock_url(provider, original_model, provider_stream)?,
                ResponseAdapter::AwsToChat,
                provider_stream,
            )
        }
        "cohere" if wire_path == "/v1/chat/completions" => {
            payload = chat_to_cohere(&payload, original_model)?;
            (
                provider.base_url.to_string(),
                ResponseAdapter::CohereToChat,
                provider_stream,
            )
        }
        "doubao-translation" if wire_path == "/v1/chat/completions" => {
            payload =
                chat_to_doubao_translation(&payload, original_model, request_model, provider)?;
            (
                provider.base_url.to_string(),
                ResponseAdapter::ResponsesToChat,
                provider_stream,
            )
        }
        "azure" if wire_path == "/v1/chat/completions" => {
            set_model(&mut payload, original_model)?;
            normalize_azure_token_limit(&mut payload, original_model);
            (
                azure_chat_url(provider.base_url.as_ref(), original_model)?,
                ResponseAdapter::Passthrough,
                provider_stream,
            )
        }
        "azure-databricks" if wire_path == "/v1/chat/completions" => {
            set_model(&mut payload, original_model)?;
            (
                databricks_chat_url(provider.base_url.as_ref(), original_model)?,
                ResponseAdapter::Passthrough,
                provider_stream,
            )
        }
        "cloudflare" if wire_path == "/v1/chat/completions" => {
            payload = chat_to_cloudflare(
                &payload,
                downstream_protocol == DownstreamProtocol::ResponsesCompat,
            )?;
            (
                cloudflare_url(provider, original_model)?,
                ResponseAdapter::CloudflareToChat,
                provider_stream,
            )
        }
        "claude" if wire_path == "/v1/messages" => {
            set_model(&mut payload, original_model)?;
            (
                messages_url(provider.base_url.as_ref())?,
                ResponseAdapter::Passthrough,
                provider_stream,
            )
        }
        _ if path == "/v1/video/tasks"
            && (provider.name.eq_ignore_ascii_case("callxyq")
                || provider
                    .base_url
                    .to_ascii_lowercase()
                    .contains("callxyq.xyz")) =>
        {
            payload = callxyq_video_payload(&payload, original_model)?;
            (
                callxyq_video_url(provider, None, true)?,
                ResponseAdapter::CallxyqVideo,
                false,
            )
        }
        _ if path.starts_with("/v1/video/tasks/")
            && (provider.name.eq_ignore_ascii_case("callxyq")
                || provider
                    .base_url
                    .to_ascii_lowercase()
                    .contains("callxyq.xyz")) =>
        {
            let task_id = path.trim_start_matches("/v1/video/tasks/");
            (
                callxyq_video_url(provider, Some(task_id), false)?,
                ResponseAdapter::CallxyqVideo,
                false,
            )
        }
        "lingjing" if path == "/v1/video/tasks" => {
            payload = content_generation_to_lingjing(&payload, original_model)?;
            (
                lingjing_url(provider.base_url.as_ref(), "/draw/task/submit", None)?,
                ResponseAdapter::LingjingVideo,
                false,
            )
        }
        "lingjing" if path.starts_with("/v1/video/tasks/") => {
            let task_id = path.trim_start_matches("/v1/video/tasks/");
            let query = url::form_urlencoded::Serializer::new(String::new())
                .append_pair("taskId", task_id)
                .finish();
            (
                lingjing_url(provider.base_url.as_ref(), "/draw/task/query", Some(&query))?,
                ResponseAdapter::LingjingVideo,
                false,
            )
        }
        "lingjing"
            if path == "/v1/asset-groups"
                || path.starts_with("/v1/asset-groups/")
                || path == "/v1/assets"
                || path.starts_with("/v1/assets/") =>
        {
            (
                endpoint_url(provider.base_url.as_ref(), wire_path, method, uri)?,
                ResponseAdapter::Passthrough,
                false,
            )
        }
        _ if path == "/v1/audio/speech"
            && provider
                .base_url
                .to_ascii_lowercase()
                .contains("api.minimaxi.com") =>
        {
            payload = openai_tts_to_minimax(&payload, original_model)?;
            (
                endpoint_url(provider.base_url.as_ref(), wire_path, method, uri)?,
                ResponseAdapter::Passthrough,
                false,
            )
        }
        _ if path == "/v1/embeddings"
            && provider
                .base_url
                .to_ascii_lowercase()
                .starts_with("https://api.jina.ai") =>
        {
            normalize_jina_embedding(&mut payload, original_model)?;
            (
                endpoint_url(provider.base_url.as_ref(), wire_path, method, uri)?,
                ResponseAdapter::Passthrough,
                false,
            )
        }
        _ if matches!(path, "/search" | "/v1/search") => {
            let query = search_query(&payload)?;
            payload = if jina_search {
                json!({"q":query})
            } else {
                let defaults = provider
                    .preferences
                    .get("search_defaults")
                    .and_then(Value::as_object);
                json!({
                    "query":query,
                    "topic":defaults.and_then(|value| value.get("topic")).cloned().unwrap_or_else(|| json!("general")),
                    "search_depth":defaults.and_then(|value| value.get("search_depth")).cloned().unwrap_or_else(|| json!("basic")),
                    "chunks_per_source":defaults.and_then(|value| value.get("chunks_per_source")).cloned().unwrap_or_else(|| json!(3)),
                    "max_results":defaults.and_then(|value| value.get("max_results")).cloned().unwrap_or_else(|| json!(7)),
                })
            };
            (
                if jina_search {
                    let mut url = Url::parse("https://s.jina.ai/")
                        .map_err(|error| format!("invalid Jina search URL: {error}"))?;
                    url.query_pairs_mut().append_pair(
                        "q",
                        payload.get("q").and_then(Value::as_str).unwrap_or_default(),
                    );
                    url.to_string()
                } else {
                    endpoint_url(provider.base_url.as_ref(), wire_path, method, uri)?
                },
                ResponseAdapter::Search,
                false,
            )
        }
        _ => {
            set_model(&mut payload, original_model)?;
            (
                endpoint_url(provider.base_url.as_ref(), wire_path, method, uri)?,
                ResponseAdapter::Passthrough,
                provider_stream,
            )
        }
    };
    super::anthropic::split_calls::mark_failures(&mut payload, &repaired_calls);
    if !matches!(
        adapter,
        ResponseAdapter::GeminiToChat
            | ResponseAdapter::AwsToChat
            | ResponseAdapter::LingjingVideo
            | ResponseAdapter::CallxyqVideo
    ) && engine != "vertex-claude"
        && !is_alpha_search
        && !is_systemone
        && !native_gemini
    {
        if let Some(root) = payload.as_object_mut() {
            root.insert("stream".into(), Value::Bool(upstream_stream));
        }
    }
    let shared_responses_wire = !is_alpha_search
        && !is_systemone
        && matches!(engine.as_str(), "gpt" | "codex")
        && crate::providers::stream_mode::responses_wire(&engine, &url)
        && compaction::responses_endpoint(generation_path);
    if shared_responses_wire {
        crate::providers::responses::compile_payload(
            &mut payload,
            provider,
            request_model,
            original_model,
            &engine,
            generation_path == "/v1/responses/compact",
        )?;
    }
    if let Some(root) = payload.as_object_mut() {
        if gemini.is_some()
            && !native_gemini
            && upstream_stream
            && adapter == ResponseAdapter::Passthrough
        {
            root.insert("stream_options".into(), json!({"include_usage":true}));
        }
        if is_alpha_search {
            sanitize_alpha_search_payload(root);
        } else {
            if !shared_responses_wire {
                apply_overrides(root, provider, request_model);
                if let Some((wire, effort)) = gemini_effort {
                    wire.apply(root, effort);
                }
            }
            if path == "/v1/responses/compact" {
                root.remove("store");
            }
            if engine == "doubao-translation" {
                root.remove("translation_options");
            }
        }
    }
    if require_grounding && !crate::protocols::gemini::grounding::search_only(&payload) {
        return Err("Channel configuration overrides the Google Search tool".into());
    }
    if prompt_compaction {
        // Channel overrides may normally turn on tools or a response schema.
        // A summary is plain text and may never cause a tool invocation.
        if let Some(root) = payload.as_object_mut() {
            for field in [
                "tools",
                "tool_choice",
                "tools_choice",
                "toolConfig",
                "tool_config",
                "parallel_tool_calls",
                "functions",
                "function_call",
                "plugins",
                "response_format",
                "output_format",
                "text",
                "modalities",
                "audio",
                "include",
                "stop",
                "stop_sequences",
                "store",
            ] {
                root.remove(field);
            }
            if let Some(config) = root
                .get_mut("generationConfig")
                .and_then(Value::as_object_mut)
            {
                for field in [
                    "responseMimeType",
                    "responseSchema",
                    "responseJsonSchema",
                    "stopSequences",
                    "responseModalities",
                    "candidateCount",
                ] {
                    config.remove(field);
                }
            }
            if let Some(config) = root.get_mut("output_config").and_then(Value::as_object_mut) {
                config.remove("format");
            }
            if super::stream_mode::responses_wire(&engine, &url) {
                root.insert("store".into(), Value::Bool(false));
            }
        }
    }
    if exact_fingerprint {
        // Reject overrides/conversion that would score a different request. The
        // channel's configured model alias is the only intentional body change.
        let mut expected = input.payload.clone().ok_or("Missing fingerprint payload")?;
        if !native_gemini {
            set_model(&mut expected, original_model)?;
        }
        if payload != expected || (!native_gemini && adapter != ResponseAdapter::Passthrough) {
            return Err("Channel parameters conflict with the fingerprint protocol".into());
        }
    }
    if wire_path == "/v1/messages"
        || matches!(
            adapter,
            ResponseAdapter::ClaudeToChat | ResponseAdapter::AwsToChat
        )
    {
        crate::providers::anthropic::normalize_tool_turns(&mut payload);
        if let Some(root) = payload.as_object_mut() {
            let target_model = if engine == "aws" || engine == "vertex-claude" {
                // Cloud adapters put the actual target in the URL.
                original_model.to_owned()
            } else {
                root.get("model")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned()
            };
            crate::providers::anthropic::normalize_haiku_thinking(root, &target_model);
        }
    }
    // Apply wire preferences after channel overrides and protocol conversion.
    let responses_generation = !is_alpha_search
        && !is_systemone
        && (generation_path == "/v1/responses" || adapter == ResponseAdapter::ResponsesToChat)
        && crate::providers::stream_mode::responses_wire(&engine, &url);
    let tool_schema_repairs = if responses_generation && request_type != Some("compaction") {
        super::tool_schema::repair(&mut payload, &provider.preferences, global)
    } else {
        Default::default()
    };
    if responses_generation
        && crate::providers::stream_mode::stream_only(provider, request_model, original_model)
    {
        payload["stream"] = Value::Bool(true);
    }
    // OpenAI-compatible overrides may explicitly disable upstream streaming.
    // Decode the wire format we actually requested before adapting the result.
    let upstream_stream = if matches!(
        adapter,
        ResponseAdapter::ResponsesToChat | ResponseAdapter::Passthrough
    ) {
        payload
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(upstream_stream)
    } else {
        upstream_stream
    };
    if prompt_compaction
        && upstream_stream
        && adapter == ResponseAdapter::Passthrough
        && !super::stream_mode::responses_wire(&engine, &url)
    {
        payload["stream_options"] = json!({"include_usage":true});
    }
    let mut headers = if shared_responses_wire {
        let headers = crate::providers::responses::build_headers(
            incoming_headers,
            provider,
            provider_key,
            &engine,
            upstream_stream,
            request_id,
            request_id,
        )?;
        let mut result = HeaderMap::new();
        for (name, value) in headers {
            result.insert(
                HeaderName::from_bytes(name.as_bytes()).map_err(|e| e.to_string())?,
                HeaderValue::from_str(&value).map_err(|e| e.to_string())?,
            );
        }
        result
    } else {
        provider_headers(
            provider,
            provider_key,
            incoming_headers,
            request_id,
            &engine,
            upstream_stream,
            None,
        )?
    };
    // A generic compatible channel can carry native Anthropic Messages too.
    let url = if wire_path == "/v1/messages" && adapter == ResponseAdapter::Passthrough {
        let mut target = Url::parse(&url).map_err(|_| "Invalid Messages endpoint URL")?;
        if target.path().ends_with("/messages") {
            for name in ["anthropic-version", "anthropic-beta"] {
                if incoming_headers.contains_key(name) {
                    headers.remove(name);
                    for value in incoming_headers.get_all(name) {
                        headers.append(name, value.clone());
                    }
                }
            }
            preserve_messages_beta_query(&mut target, uri);
        }
        target.to_string()
    } else {
        url
    };
    // Native Gemini accepts the provider key in a header; keep it out of the
    // probe URL (and never forward the console's x-goog-api-key).
    let url = if native_gemini
        && engine == "gemini"
        && incoming_headers.contains_key(crate::routing::planner::FINGERPRINT_PROTOCOL_HEADER)
    {
        let mut url = Url::parse(&url).map_err(|_| "Invalid Gemini fingerprint URL")?;
        url.set_query(Some("alt=sse"));
        headers.entry("x-goog-api-key").or_insert(
            HeaderValue::from_str(provider_key).map_err(|_| "Invalid Gemini provider key")?,
        );
        url.to_string()
    } else {
        url
    };
    if is_alpha_search && engine == "codex" {
        apply_alpha_search_headers(&mut headers, incoming_headers, &payload)?;
    }
    if jina_search {
        headers.insert("accept", HeaderValue::from_static("application/json"));
        headers.insert("x-respond-with", HeaderValue::from_static("no-content"));
        headers.remove("content-type");
    }
    let outgoing_method = if jina_search {
        Method::GET
    } else if is_search {
        Method::POST
    } else {
        method.clone()
    };
    let body = if outgoing_method == Method::GET {
        AttemptBody::Empty
    } else {
        let body = serde_json::to_vec(&payload)
            .map_err(|error| format!("encode upstream request body: {error}"))?;
        if engine == "aws" {
            sign_aws_request(provider, &url, &body, &mut headers)?;
        }
        AttemptBody::Json(body)
    };
    Ok(PreparedAttempt {
        passive: crate::observability::passive::Policy::new(
            path,
            downstream_stream,
            request_type == Some("compaction"),
            incoming_headers,
            input.payload.as_ref().unwrap_or(&Value::Null),
            &payload,
        ),
        tool_schema_repairs,
        dispatch: None,
        provider_rate: None,
        method: outgoing_method,
        url,
        headers,
        body,
        adapter,
        downstream_stream,
        upstream_stream,
        request_model: request_model.to_owned(),
        original_model: original_model.to_owned(),
        request_type,
        prompt_compaction,
        wire_model: payload
            .get("model")
            .and_then(Value::as_str)
            .map(str::to_owned),
        downstream_protocol,
        chat_stream_include_usage,
        require_grounding,
        reject_undeclared_gemini_web_search: path == "/v1/chat/completions"
            && adapter == ResponseAdapter::GeminiToChat
            && !input
                .payload
                .as_ref()
                .is_some_and(crate::protocols::chat::declares_web_search),
        required_chat_tool: (path == "/v1/chat/completions")
            .then(|| {
                input
                    .payload
                    .as_ref()
                    .and_then(crate::protocols::chat::RequiredTool::from_request)
            })
            .flatten(),
        provider_key: provider_key.to_owned(),
        estimated_video_tokens,
    })
}

pub(crate) fn search_query(payload: &Value) -> Result<String, String> {
    let query = payload
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .rev()
        .filter_map(Value::as_object)
        .find(|message| message.get("role").and_then(Value::as_str) == Some("user"))
        .and_then(|message| message.get("content"))
        .map(extract_translation_text)
        .or_else(|| payload.get("q").and_then(value_text))
        .unwrap_or_default();
    let query = query.trim();
    if query.is_empty() {
        Err("Missing search query".into())
    } else {
        Ok(query.to_owned())
    }
}

pub(crate) fn sanitize_alpha_search_payload(root: &mut Map<String, Value>) {
    for field in [
        "store",
        "stream",
        "prompt_cache_key",
        "prompt_cache_retention",
    ] {
        root.remove(field);
    }
}

pub(crate) fn apply_alpha_search_headers(
    headers: &mut HeaderMap,
    incoming: &HeaderMap,
    payload: &Value,
) -> Result<(), String> {
    if headers.get("openai-beta").is_none() {
        let value = incoming
            .get("openai-beta")
            .cloned()
            .unwrap_or_else(|| HeaderValue::from_static("responses=experimental"));
        headers.insert("openai-beta", value);
    }
    if headers.get("originator").is_none() {
        let value = incoming
            .get("originator")
            .cloned()
            .unwrap_or_else(|| HeaderValue::from_static("codex_cli_rs"));
        headers.insert("originator", value);
    }
    if let Some(session_id) = payload
        .get("id")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
    {
        headers.insert(
            "session_id",
            HeaderValue::from_str(session_id)
                .map_err(|_| "alpha/search id is not a valid header value".to_owned())?,
        );
    }
    headers.insert("user-agent", HeaderValue::from_static(CODEX_USER_AGENT));
    headers.insert("accept", HeaderValue::from_static("application/json"));
    Ok(())
}

pub(crate) fn provider_headers(
    provider: &Provider,
    provider_key: &str,
    incoming: &HeaderMap,
    request_id: &str,
    engine: &str,
    stream: bool,
    content_type: Option<&str>,
) -> Result<HeaderMap, String> {
    let mut headers = HeaderMap::new();
    headers.insert("content-type", HeaderValue::from_static("application/json"));
    if let Some(content_type) = content_type.filter(|value| !value.is_empty()) {
        headers.insert(
            "content-type",
            HeaderValue::from_str(content_type)
                .map_err(|_| "request Content-Type is not a valid header".to_owned())?,
        );
    }
    if engine == "lingjing" {
        let access_key = provider
            .preferences
            .get("access_key")
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| "Lingjing provider requires preferences.access_key".to_owned())?;
        let secret_key = provider
            .preferences
            .get("secret_key")
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| "Lingjing provider requires preferences.secret_key".to_owned())?;
        headers.insert(
            "x-access-key",
            HeaderValue::from_str(access_key)
                .map_err(|_| "Lingjing access key is not a valid header value".to_owned())?,
        );
        headers.insert(
            "x-secret-key",
            HeaderValue::from_str(secret_key)
                .map_err(|_| "Lingjing secret key is not a valid header value".to_owned())?,
        );
    } else if engine == "claude" {
        headers.insert(
            "x-api-key",
            HeaderValue::from_str(provider_key)
                .map_err(|_| "provider API key is not a valid header".to_owned())?,
        );
        headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        headers.insert(
            "anthropic-beta",
            HeaderValue::from_static("tools-2024-05-16"),
        );
    } else if engine == "azure" {
        headers.insert(
            "api-key",
            HeaderValue::from_str(provider_key)
                .map_err(|_| "provider API key is not a valid header".to_owned())?,
        );
    } else if engine == "azure-databricks" {
        let encoded = BASE64.encode(format!("token:{provider_key}"));
        headers.insert(
            "authorization",
            HeaderValue::from_str(&format!("Basic {encoded}"))
                .map_err(|_| "provider API key is not a valid header".to_owned())?,
        );
    } else if !matches!(
        engine,
        "gemini" | "vertex" | "vertex-gemini" | "vertex-claude" | "aws"
    ) {
        headers.insert(
            "authorization",
            HeaderValue::from_str(&format!("Bearer {provider_key}"))
                .map_err(|_| "provider API key is not a valid header".to_owned())?,
        );
    }
    if let Ok(value) = HeaderValue::from_str(request_id) {
        headers.insert("x-request-id", value.clone());
        headers.insert("x-caller-request-id", value);
    }
    if stream {
        headers.insert("accept", HeaderValue::from_static("text/event-stream"));
    }
    if engine == "openrouter" && provider.base_url.contains("openrouter.ai") {
        headers.insert(
            "http-referer",
            HeaderValue::from_static("https://github.com/yym68686/uni-api"),
        );
        headers.insert("x-title", HeaderValue::from_static("Uni API"));
    }
    if let Some(extra) = provider
        .preferences
        .get("headers")
        .and_then(Value::as_object)
    {
        for (name, value) in extra {
            let Some(value) = value.as_str() else {
                continue;
            };
            let name = HeaderName::from_bytes(name.as_bytes())
                .map_err(|_| format!("provider {} has an invalid header", provider.name))?;
            let value = HeaderValue::from_str(value)
                .map_err(|_| format!("provider {} has an invalid header value", provider.name))?;
            headers.insert(name, value);
        }
    }
    let passthrough = provider
        .preferences
        .get("passthrough_request_headers")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str);
    for name in passthrough {
        if incoming.contains_key(crate::routing::planner::FINGERPRINT_PROTOCOL_HEADER)
            && (name.to_ascii_lowercase().starts_with("x-uni-api-")
                || [
                    "authorization",
                    "x-api-key",
                    "x-goog-api-key",
                    "cookie",
                    "proxy-authorization",
                ]
                .iter()
                .any(|h| name.eq_ignore_ascii_case(h)))
        {
            continue;
        }
        if let (Ok(header_name), Some(value)) = (
            HeaderName::from_bytes(name.as_bytes()),
            incoming.get(name).cloned(),
        ) {
            headers.insert(header_name, value);
        }
    }
    if let Some(value) = incoming.get("x-oaix-settlement-nonce") {
        headers.insert("x-oaix-settlement-nonce", value.clone());
    }
    Ok(headers)
}

pub(crate) fn set_model(payload: &mut Value, model: &str) -> Result<(), String> {
    payload
        .as_object_mut()
        .ok_or_else(|| "request body must be a JSON object".to_owned())?
        .insert("model".into(), Value::String(model.to_owned()));
    Ok(())
}
