use crate::observability::context::request_id;
use crate::protocols::interactions;
use crate::providers::request::build_attempt;
use crate::providers::request::ALPHA_SEARCH_ENDPOINT;
use crate::providers::types::PreparedInput;
use crate::providers::video::video_task_route_for_path;
use crate::routing::access::extract_api_key;
use crate::routing::context::{ModerationReceipt, RequestContext, RequestFacts};
use crate::runtime::context::AppState;
use crate::runtime::scheduling::ProviderKeySelection;
use crate::transport::http::json_error;
use crate::transport::spool::SpoolObservation;
use crate::upstream::generic::chat_nonstream_hedging_enabled;
use crate::upstream::generic::client_ip;
use crate::upstream::generic::json_response;
use crate::upstream::generic::query_value;
use crate::upstream::generic::run_attempt_loop;
use crate::upstream::generic::run_hedged_attempt_loop;
use crate::upstream::generic::send_attempt;
use crate::upstream::generic::trace_id;
use crate::upstream::generic::AttemptLoop;
use crate::upstream::input::prepare_image_inputs;
use crate::upstream::input::prepare_input;
use axum::body::{to_bytes, Body};
use axum::extract::Request;
use axum::http::{HeaderMap, HeaderValue, Method, Response, StatusCode, Uri};
use serde_json::{json, Value};
use std::time::{Duration, Instant};

pub(crate) const PUBLIC_JSON_ROUTES: &[&str] = &[
    interactions::PATH,
    "/v1/systemone",
    "/v1/chat/completions",
    "/v1/messages",
    "/v1/images/generations",
    "/v1/embeddings",
    "/v1/audio/speech",
    "/v1/moderations",
    "/v1/video/tasks",
    "/v1/asset-groups",
    "/v1/assets",
    ALPHA_SEARCH_ENDPOINT,
];

pub fn supports(method: &Method, path: &str) -> bool {
    if *method == Method::POST
        && (crate::protocols::gemini::route(path).is_some()
            || PUBLIC_JSON_ROUTES.contains(&path)
            || matches!(
                path,
                "/v1/images/edits"
                    | "/v1/audio/transcriptions"
                    | "/v1/responses"
                    | "/v1/responses/compact"
            ))
    {
        return true;
    }
    if *method == Method::GET
        && (matches!(path, "/search" | "/v1/search")
            || path.starts_with("/v1/video/tasks/")
            || path.starts_with("/v1/asset-groups/")
            || path.starts_with("/v1/assets/"))
    {
        return true;
    }
    false
}

pub fn known_path(path: &str) -> bool {
    crate::protocols::gemini::route(path).is_some()
        || PUBLIC_JSON_ROUTES.contains(&path)
        || matches!(
            path,
            "/search"
                | "/v1/search"
                | "/v1/images/edits"
                | "/v1/audio/transcriptions"
                | "/v1/responses"
                | "/v1/responses/compact"
        )
        || path.starts_with("/v1/video/tasks/")
        || path.starts_with("/v1/asset-groups/")
        || path.starts_with("/v1/assets/")
}

pub async fn handle(state: AppState, request: Request, resource_wait: Duration) -> Response<Body> {
    let prepared_context = request
        .extensions()
        .get::<std::sync::Arc<RequestContext>>()
        .cloned();
    let moderation_done = request.extensions().get::<ModerationReceipt>().is_some();
    let started = Instant::now();
    let arrival = request
        .extensions()
        .get::<crate::observability::timing::RequestArrival>()
        .copied();
    let method = request.method().clone();
    let uri = request.uri().clone();
    let path = uri.path().trim_end_matches('/').to_owned();
    let path = if path.is_empty() { "/".into() } else { path };
    let headers = request.headers().clone();
    let request_id = request_id(&headers);
    let trace_id = trace_id(&headers, &request_id);
    let client_ip = client_ip(&headers);
    let api_key = extract_api_key(&headers).unwrap_or_default();
    let api_key_role = match state.runtime.authorize(&headers).await {
        Ok(auth) => auth.api_key.role.to_string(),
        Err(error) if path.starts_with("/v1/video/tasks/") => {
            return json_error(error.status, &error.message)
        }
        Err(_) => String::new(),
    };

    let mut input = match prepare_input(&state, request, &method, &uri, &path, resource_wait).await
    {
        Ok(input) => input,
        Err(response) => return response,
    };
    if method == Method::POST && crate::protocols::responses::compaction::responses_endpoint(&path)
    {
        if let Some(payload) = input.payload.as_mut() {
            if let Err(detail) = crate::protocols::responses::compaction::restore_history(payload) {
                return json_error(StatusCode::BAD_REQUEST, detail);
            }
        }
    }
    let native_interactions = interactions::is_route(&path);
    if native_interactions {
        if let Err(detail) = interactions::validate(input.payload.as_ref().unwrap_or(&Value::Null))
        {
            let status = if interactions::capability_unavailable(detail) {
                StatusCode::UNPROCESSABLE_ENTITY
            } else {
                StatusCode::BAD_REQUEST
            };
            return json_error(status, detail);
        }
    }
    if method != Method::GET {
        if let Some(payload) = input.payload.as_ref() {
            if let Some(field) = missing_required_field(&path, payload) {
                return validation_error(field);
            }
        }
    }
    let query_model = query_value(&uri, "model");
    let video_task_route = if path.starts_with("/v1/video/tasks/") {
        match video_task_route_for_path(
            &path,
            &state.runtime,
            &crate::routing::catalog::key_id(&api_key),
        )
        .await
        {
            Ok(route) => route,
            Err(404) => return json_error(StatusCode::NOT_FOUND, "Video task not found"),
            Err(_) => {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Video task route unavailable",
                )
            }
        }
    } else {
        None
    };
    let gemini_route = crate::protocols::gemini::route(&path);
    // Compare the client's model names before resolving provider aliases.
    // Gemini carries the model in the URL, not in the generation body.
    if let (Some((model, _)), Some(root)) = (
        gemini_route,
        input.payload.as_mut().and_then(Value::as_object_mut),
    ) {
        if let Some(body_model) = root.remove("model") {
            if body_model.as_str() != Some(model) {
                return json_error(
                    StatusCode::BAD_REQUEST,
                    "Gemini body model must match the model in the URL",
                );
            }
        }
    }
    let mut request_model = gemini_route
        .map(|(model, _)| model)
        .or_else(|| {
            input
                .payload
                .as_ref()
                .and_then(|payload| payload.get("model"))
                .and_then(Value::as_str)
        })
        .or(query_model.as_deref())
        .unwrap_or(input.default_model.as_str())
        .trim()
        .to_owned();
    if let Some(route) = video_task_route.as_ref() {
        request_model.clone_from(&route.request_model);
    }
    if request_model.is_empty() {
        request_model = default_model_for_path(&state, &headers, &path).await;
    }
    if request_model.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "Request model is required");
    }
    if path != "/v1/moderations"
        && !moderation_done
        && state
            .runtime
            .moderation_enabled(&headers)
            .await
            .unwrap_or(false)
    {
        let text = input.payload.as_ref().and_then(|payload| {
            if native_interactions {
                interactions::moderation_text(payload)
            } else {
                moderation_text(payload)
            }
        });
        if let Some(text) = text {
            if let Err(response) = run_moderation_preflight(&state, &headers, &text).await {
                return response;
            }
        }
    }
    let body_bytes = input.observation.body_bytes;
    let context = if let Some(context) = prepared_context {
        context
    } else {
        let mut facts =
            RequestFacts::new(&request_model, &path, body_bytes, input.payload.as_ref());
        if gemini_route.is_some()
            && headers.contains_key(crate::routing::planner::FINGERPRINT_PROTOCOL_HEADER)
        {
            facts.reasoning_effort = input
                .payload
                .as_ref()
                .and_then(|v| v.pointer("/generationConfig/thinkingConfig/thinkingLevel"))
                .and_then(Value::as_str)
                .map(str::to_owned);
        }
        match state
            .runtime
            .resolve_route(&state.persistence, &headers, facts, true)
            .await
        {
            Ok(route) => route,
            Err(error) => return json_error(error.status, &error.message),
        }
    };
    let mut resolved = context.route.clone();
    let chat_grounding = crate::protocols::gemini::grounding::chat_requested(
        &path,
        &request_model,
        input.payload.as_ref(),
    );
    if chat_grounding
        && !input
            .payload
            .as_ref()
            .is_some_and(crate::protocols::gemini::grounding::validate_chat)
    {
        return json_error(
            StatusCode::BAD_REQUEST,
            "Gemini web_search_options requires an object, one candidate, and no function tools",
        );
    }
    if let Some(route) = video_task_route.as_ref() {
        resolved.retain_providers(|provider| provider.name.as_ref() == route.provider_name);
        if resolved.providers.is_empty() {
            return json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "The provider used to create this video task is unavailable",
            );
        }
    }
    let (input, image_reservations, has_mp4) = match if native_interactions {
        Ok((input, Vec::new(), false))
    } else {
        prepare_image_inputs(&state, input, path == "/v1/chat/completions").await
    } {
        Ok(prepared) => prepared,
        Err((status, detail)) => return json_error(status, &detail),
    };
    if has_mp4 {
        resolved.retain_providers(|provider| {
            crate::providers::gemini::uses_native_api(&provider.engine)
        });
        if resolved.providers.is_empty() {
            return json_error(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "MP4 video input requires a Gemini native channel for this model",
            );
        }
    }
    let retry_policy = crate::routing::retry::RetryPolicy::from_value(
        context.caller.preferences.get("AUTO_RETRY"),
    );
    let max_attempts = if native_interactions {
        1
    } else {
        retry_policy.max_attempts(
            &resolved.providers,
            headers.contains_key(crate::routing::planner::TARGET_PROVIDER_HEADER),
        )
    };
    let hedging = if max_attempts > 1 {
        resolved.hedging
    } else {
        Default::default()
    };
    let auto_retry = !native_interactions && retry_policy.enabled();
    let (prompt_price, completion_price) =
        crate::routing::access::model_prices(&context.snapshot.preferences, &context.facts.model);
    let use_guarded_stream = matches!(path.as_str(), "/v1/chat/completions" | "/v1/responses")
        && input
            .payload
            .as_ref()
            .and_then(|payload| payload.get("stream"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
    let mut execution = AttemptLoop {
        context,
        unknown_400: crate::routing::unknown_400::Budget::new(
            resolved.unknown_400_retries,
            !native_interactions
                && !headers.contains_key(crate::routing::planner::TARGET_PROVIDER_HEADER),
        ),
        state,
        started,
        arrival,
        method,
        uri,
        path,
        headers,
        request_id,
        trace_id,
        client_ip,
        api_key,
        api_key_role,
        request_model,
        video_task_route,
        route: resolved,
        max_attempts,
        auto_retry,
        input,
        image_reservations,
        prompt_price,
        completion_price,
        keepalive_updates: None,
        downstream_started: Default::default(),
    };
    let inspect_access_programs = execution.path == "/v1/responses"
        && !execution
            .headers
            .contains_key(crate::routing::planner::TARGET_PROVIDER_HEADER)
        && crate::routing::filters::request_type_for_endpoint(
            execution.input.payload.as_ref().and_then(Value::as_object),
            &execution.path,
        ) != Some("compaction")
        && execution
            .context
            .snapshot
            .routing
            .require_access_programs(&execution.api_key, &execution.request_model);
    if use_guarded_stream && !inspect_access_programs {
        let (tx, rx) = tokio::sync::watch::channel(Default::default());
        execution.keepalive_updates = Some(tx);
        let downstream_started = execution.downstream_started.clone();
        if execution.path == "/v1/responses" {
            return crate::protocols::chat::stream::with_responses_keepalive(
                run_attempt_loop(execution),
                rx,
                downstream_started,
            )
            .await;
        }
        return crate::protocols::chat::stream::with_keepalive(
            run_attempt_loop(execution),
            rx,
            downstream_started,
        )
        .await;
    }
    if !chat_grounding
        && chat_nonstream_hedging_enabled(
            &execution.path,
            execution.input.payload.as_ref(),
            hedging,
        )
    {
        return run_hedged_attempt_loop(execution, hedging).await;
    }
    run_attempt_loop(execution).await
}

pub(crate) fn missing_required_field(path: &str, payload: &Value) -> Option<&'static str> {
    let root = payload.as_object()?;
    let missing = |field: &'static str| {
        root.get(field).is_none_or(|value| {
            value.is_null()
                || value.as_str().is_some_and(|value| value.trim().is_empty())
                || value.as_array().is_some_and(Vec::is_empty)
        })
    };
    if crate::protocols::gemini::route(path).is_some_and(|(_, a)| a != "countTokens")
        && missing("contents")
    {
        return Some("contents");
    }
    match path {
        "/v1/systemone" if !root.get("model").is_some_and(Value::is_string) => Some("model"),
        "/v1/systemone" if !root.contains_key("state") => Some("state"),
        "/v1/systemone" if !root.get("questions").is_some_and(Value::is_object) => {
            Some("questions")
        }
        "/v1/chat/completions" | "/v1/messages" if missing("messages") => Some("messages"),
        "/v1/images/generations" if missing("prompt") => Some("prompt"),
        "/v1/embeddings" if missing("input") => Some("input"),
        "/v1/audio/speech" if missing("input") => Some("input"),
        "/v1/audio/speech" if missing("voice") => Some("voice"),
        "/v1/moderations" if missing("input") => Some("input"),
        "/v1/responses" if missing("input") => Some("input"),
        "/v1/video/tasks" if missing("prompt") && missing("content") && missing("taskParams") => {
            Some("prompt")
        }
        _ => None,
    }
}

pub(crate) fn validation_error(field: &str) -> Response<Body> {
    let mut response = json_response(
        StatusCode::UNPROCESSABLE_ENTITY,
        json!({
            "detail":[{
                "type":"missing",
                "loc":["body",field],
                "msg":"Field required",
                "input":Value::Null,
            }]
        }),
    );
    response
        .headers_mut()
        .insert("x-uni-api-runtime", HeaderValue::from_static("rust"));
    response
}

pub(crate) fn moderation_text(payload: &Value) -> Option<String> {
    let root = payload.as_object()?;
    if let Some(messages) = root.get("messages").and_then(Value::as_array) {
        for message in messages.iter().rev() {
            if let Some(text) = moderation_content_text(message.get("content")) {
                return Some(text);
            }
        }
    }
    if let Some(input) = root.get("input") {
        if let Some(text) = input
            .as_str()
            .map(str::trim)
            .filter(|text| !text.is_empty())
        {
            return Some(text.to_owned());
        }
        if let Some(items) = input.as_array() {
            if items.iter().all(Value::is_string) {
                let text = items
                    .iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join("\n");
                if !text.trim().is_empty() {
                    return Some(text);
                }
            }
            for item in items.iter().rev() {
                if let Ok(Some(summary)) =
                    crate::protocols::responses::compaction::checkpoint_summary(item)
                {
                    return Some(summary);
                }
                if item
                    .get("role")
                    .and_then(Value::as_str)
                    .is_some_and(|role| role.eq_ignore_ascii_case("user"))
                {
                    if let Some(text) = moderation_content_text(item.get("content")) {
                        return Some(text);
                    }
                }
            }
        }
    }
    root.get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
}

pub(crate) fn moderation_content_text(value: Option<&Value>) -> Option<String> {
    let value = value?;
    if let Some(text) = value
        .as_str()
        .map(str::trim)
        .filter(|text| !text.is_empty())
    {
        return Some(text.to_owned());
    }
    value
        .as_array()?
        .iter()
        .rev()
        .find_map(|part| {
            matches!(
                part.get("type").and_then(Value::as_str),
                Some("text" | "input_text")
            )
            .then(|| part.get("text").and_then(Value::as_str))
            .flatten()
        })
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
}

pub(crate) async fn run_moderation_preflight(
    state: &AppState,
    headers: &HeaderMap,
    text: &str,
) -> Result<(), Response<Body>> {
    let model = "omni-moderation-latest";
    let payload = json!({"model": model, "input": text, "stream": false});
    let resolved = state
        .runtime
        .resolve_route(
            &state.persistence,
            headers,
            RequestFacts::new(
                model,
                "/v1/moderations",
                serde_json::to_vec(&payload)
                    .map(|body| body.len() as u64)
                    .unwrap_or(0),
                Some(&payload),
            ),
            false,
        )
        .await
        .map_err(|error| json_error(error.status, &error.message))?;
    let input = PreparedInput {
        _memory_reservations: Vec::new(),
        payload: Some(payload),
        replay: None,
        observation: SpoolObservation::default(),
        default_model: model.into(),
        content_type: "application/json".into(),
    };
    let uri = Uri::from_static("/v1/moderations");
    let mut last_error = json_error(
        StatusCode::BAD_GATEWAY,
        "Moderation preflight did not reach an upstream provider",
    );
    for provider in &resolved.route.providers {
        if !state
            .runtime
            .channel_enabled(&resolved.caller.token, model, &provider.name)
            .await
        {
            continue;
        }
        let Some(original_model) = provider.models.get(model).cloned() else {
            continue;
        };
        let (provider_key, provider_rate) = match state
            .runtime
            .select_provider_key(provider, &original_model, uri.path())
            .await
        {
            ProviderKeySelection::Selected(key, rate) => (key, rate),
            _ => continue,
        };
        let Ok(mut prepared) = build_attempt(
            provider,
            &resolved.snapshot.preferences,
            &provider_key,
            model,
            &original_model,
            &Method::POST,
            &uri,
            "/v1/moderations",
            headers,
            &input,
            &request_id(headers),
        ) else {
            continue;
        };
        prepared.provider_rate = provider_rate;
        match send_attempt(state, provider, prepared, headers, "/v1/moderations").await {
            Ok(success) => {
                let flagged = match to_bytes(success.response.into_body(), 4 * 1024 * 1024).await {
                    Ok(bytes) => serde_json::from_slice::<Value>(&bytes)
                        .ok()
                        .and_then(|value| {
                            value.pointer("/results/0/flagged").and_then(Value::as_bool)
                        }),
                    Err(_) => None,
                };
                let Some(flagged) = flagged else {
                    last_error = json_error(
                        StatusCode::BAD_GATEWAY,
                        "Invalid upstream moderation response",
                    );
                    continue;
                };
                if flagged {
                    return Err(json_error(
                        StatusCode::BAD_REQUEST,
                        "Content did not pass the moral check, please modify and try again.",
                    ));
                }
                return Ok(());
            }
            Err(failure) => {
                last_error = crate::transport::upstream_error::response(failure.status);
            }
        }
    }
    Err(last_error)
}

pub(crate) async fn default_model_for_path(
    state: &AppState,
    headers: &HeaderMap,
    path: &str,
) -> String {
    let Ok(models) = state.runtime.models_for_headers(headers).await else {
        return String::new();
    };
    let preferred = if path.contains("video")
        || path.contains("asset-groups")
        || path.starts_with("/v1/assets")
    {
        ["seedance", "sora", "video", "veo"].as_slice()
    } else {
        [].as_slice()
    };
    for token in preferred {
        if let Some(model) = models
            .iter()
            .find(|model| model.to_ascii_lowercase().contains(token))
        {
            return model.clone();
        }
    }
    models.into_iter().next().unwrap_or_default()
}
