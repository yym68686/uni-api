use crate::runtime::context::AppState;
use crate::transport::http::json_error;
use axum::body::{to_bytes, Body};
use axum::extract::Request;
use axum::http::{HeaderMap, HeaderValue, Method, Response, StatusCode, Uri};
use axum::response::IntoResponse;
use serde_json::{json, Value};
use std::time::{SystemTime, UNIX_EPOCH};

const MODEL_CREATED: u64 = 1_720_524_448_858;

pub async fn handle(
    state: &AppState,
    method: &Method,
    uri: &Uri,
    request_path: &str,
    headers: &HeaderMap,
) -> Option<Response<Body>> {
    let path = request_path.trim_end_matches('/');
    let path = if path.is_empty() { "/" } else { path };
    if *method == Method::GET
        && matches!(
            path,
            crate::control::route_groups::PATH | crate::control::route_groups::KEY_SECRET_PATH
        )
    {
        let result = if path == crate::control::route_groups::KEY_SECRET_PATH {
            state
                .runtime
                .calling_key_secret(headers, &query_value(uri, "key_id").unwrap_or_default())
                .await
        } else {
            state.runtime.route_groups(headers).await
        };
        let mut response = match result {
            Ok(value) => json_response(StatusCode::OK, value),
            Err((status, message)) => json_error(status, &message),
        };
        response
            .headers_mut()
            .insert("cache-control", HeaderValue::from_static("no-store"));
        return Some(response);
    }
    if *method == Method::GET && path.starts_with("/v1/channel-settings") {
        if let Err(response) = require_admin(state, headers).await {
            return Some(response);
        }
        let result = match path {
            "/v1/channel-settings/schema" => Ok(crate::control::settings::schema()),
            "/v1/channel-settings/secrets" => {
                state
                    .runtime
                    .settings_secrets(
                        &query_value(uri, "provider").unwrap_or_default(),
                        &query_value(uri, "revision").unwrap_or_default(),
                    )
                    .await
            }
            "/v1/channel-settings" => {
                state
                    .runtime
                    .settings_view(&query_value(uri, "provider").unwrap_or_default())
                    .await
            }
            "/v1/channel-settings/providers" => state.runtime.settings_providers().await,
            "/v1/channel-settings/export" => state.runtime.settings_export().await,
            "/v1/channel-settings/management-snapshot" => {
                state.runtime.management_snapshot(headers, false).await
            }
            "/v1/channel-settings/management-revision" => {
                state.runtime.management_snapshot(headers, true).await
            }
            _ => {
                state
                    .runtime
                    .settings_operation(
                        path.strip_prefix("/v1/channel-settings/operations/")
                            .unwrap_or(""),
                    )
                    .await
            }
        };
        let mut response = match result {
            Ok(v) => json_response(StatusCode::OK, v),
            Err((status, message)) => json_error(status, &message),
        };
        response
            .headers_mut()
            .insert("cache-control", HeaderValue::from_static("no-store"));
        return Some(response);
    }
    if *method == Method::GET
        && matches!(
            path,
            "/v1/observability/runtime"
                | "/v1/channel-controls"
                | "/v1/channel-controls/revision"
                | "/v1/api-keys"
                | "/v1/model-channels"
                | "/v1/channel-metrics"
                | "/v1/channel-metrics/timeseries"
                | "/v1/channel-balances"
                | "/v1/stats"
                | "/v1/token_usage"
                | "/v1/channel_key_rankings"
                | "/v1/api_keys_states"
                | "/v1/api_config"
                | "/v1/generate-api-key"
        )
    {
        if let Err(status) = state.runtime.authorize_catalog(headers).await {
            return Some(json_error(
                StatusCode::from_u16(status).unwrap_or(StatusCode::FORBIDDEN),
                if status == 503 {
                    "Runtime configuration is not ready"
                } else {
                    "Platform API requires the first configured key or an admin key"
                },
            ));
        }
    }
    if *method == Method::GET && (path == "/v1beta/models" || path.starts_with("/v1beta/models/")) {
        return Some(
            match state
                .runtime
                .models_for_endpoint(headers, "/v1/chat/completions")
                .await
            {
                Ok(models) => {
                    let models: Vec<Value> = models.into_iter().filter(|m| crate::providers::codex::models::is_conversational_model(m)).map(|m| json!({"name":format!("models/{m}"),"displayName":m,"supportedGenerationMethods":["generateContent","streamGenerateContent"]})).collect();
                    if let Some(model) = path.strip_prefix("/v1beta/models/") {
                        models
                            .into_iter()
                            .find(|m| m["name"] == format!("models/{model}"))
                            .map(|m| json_response(StatusCode::OK, m))
                            .unwrap_or_else(|| json_error(StatusCode::NOT_FOUND, "Model not found"))
                    } else {
                        json_response(StatusCode::OK, json!({"models":models}))
                    }
                }
                Err(status) => json_error(
                    StatusCode::from_u16(status).unwrap_or(StatusCode::FORBIDDEN),
                    "Invalid API key",
                ),
            },
        );
    }
    let mut response = match (method, path) {
        (&Method::GET, "/healthz") => Some(json_response(
            StatusCode::OK,
            json!({"status":"ok","version": app_version()}),
        )),
        (&Method::GET, "/readyz") => Some(if state.runtime.is_ready().await {
            json_response(StatusCode::OK, json!({"status":"ready"}))
        } else {
            json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Runtime configuration is not ready",
            )
        }),
        (&Method::GET, "/v1/configuration/export") => {
            Some(crate::config::managed::export_response(state, headers).await)
        }
        (&Method::GET, "/v1/observability/runtime") => {
            let (api_keys, providers, models) = state.runtime.runtime_counts().await;
            let details = state.runtime_observability().await;
            Some(json_response(
                StatusCode::OK,
                json!({
                    "runtime": "rust",
                    "native_version": env!("CARGO_PKG_VERSION"),
                    "source_commit": std::env::var("SOURCE_COMMIT").unwrap_or_else(|_| "unknown".into()),
                    "capabilities": {"responses_stream_collection":true,"gemini_native":true,"gemini_cross_protocol":true,"targeted_responses": true,"targeted_fingerprint_protocols":["gemini","chat"],"targeted_upstream_protocols":true,"targeted_unconfigured_models":true,"billing_receipt_correlation":true,"billing_error_evidence":true,"temporary_channel_controls":true,"temporary_channel_import":true},
                    "service_tier_probe_version": 1,
                    "persistent_probe_version": 1,
                    "audio_probe_version": 1,
                    "service_tier_settings_version": 1,
                    "request_body_limits": crate::transport::decompression::RequestBodyLimits::from_env(),
                    "configuration_ready": state.runtime.is_ready().await,
                    "managed_config_revision": state.managed_config.as_ref().and_then(|m| m.applied_revision()),
                    "database_disabled": state.persistence.disabled(),
                    "persistence": if state.persistence.disabled() { "disabled" } else { "rust" },
                    "api_key_count": api_keys,
                    "provider_count": providers,
                    "model_count": models,
                    "response_buffers":details.get("response_buffers").cloned().unwrap_or(Value::Null),
                    "resource_governor":details.get("resource_governor").cloned().unwrap_or(Value::Null),
                    "idempotency":details.get("idempotency").cloned().unwrap_or(Value::Null),
                    "upstream_http_clients":details.get("upstream_http_clients").cloned().unwrap_or(Value::Null),
                }),
            ))
        }
        (&Method::GET, "/v1/channel-controls/revision") => {
            let mut response = match state.runtime.management_observation_revision(headers).await {
                Ok(value) => json_response(StatusCode::OK, value),
                Err((status, message)) => json_error(status, &message),
            };
            response
                .headers_mut()
                .insert("cache-control", HeaderValue::from_static("no-store"));
            Some(response)
        }
        (&Method::GET, "/v1/channel-controls") => {
            let _managed_read = match &state.managed_config {
                Some(managed) => Some(managed.read_guard().await),
                None => None,
            };
            Some(match state.runtime.controls_view(headers).await {
                Ok(mut value) => {
                    if let Some(revision) = state
                        .managed_config
                        .as_ref()
                        .and_then(|m| m.applied_revision())
                    {
                        value["managed_config_revision"] = json!(revision);
                    }
                    json_response(StatusCode::OK, value)
                }
                Err(status) => json_error(
                    StatusCode::from_u16(status).unwrap_or(StatusCode::FORBIDDEN),
                    "Channel controls unavailable",
                ),
            })
        }
        (&Method::GET, "/v1/models") => Some(models_response(state, uri, headers).await),
        (&Method::GET, "/v1/codex/models") => Some(codex_models_response(state, headers).await),
        (&Method::GET, "/v1/model-channels") => {
            Some(model_channels_response(state, uri, headers).await)
        }
        (&Method::GET, "/v1/api-keys") => Some(api_keys_response(state, uri, headers).await),
        (&Method::GET, "/v1/channel-balances") => {
            Some(channel_balances_response(state, uri, headers).await)
        }
        (&Method::GET, "/v1/channel-metrics") => {
            Some(channel_metrics_response(state, uri, headers).await)
        }
        (&Method::GET, "/v1/channel-metrics/timeseries") => {
            Some(channel_metrics_timeseries_response(state, uri, headers).await)
        }
        (&Method::GET, "/v1/generate-api-key") => {
            if let Err(error) = state.runtime.authorize(headers).await {
                Some(json_error(error.status, &error.message))
            } else {
                Some(json_response(
                    StatusCode::OK,
                    json!({"api_key": generate_api_key()}),
                ))
            }
        }
        (&Method::GET, "/v1/stats") => Some(stats_response(state, uri, headers).await),
        (&Method::GET, "/v1/token_usage") => Some(token_usage_response(state, uri, headers).await),
        (&Method::GET, "/v1/channel_key_rankings") => {
            Some(channel_rankings_response(state, uri, headers).await)
        }
        (&Method::GET, "/v1/api_keys_states") => {
            Some(api_key_states_response(state, headers).await)
        }
        (&Method::GET, "/v1/api_config") => Some(api_config_response(state, headers).await),
        (&Method::GET, "/openapi.json") => Some(json_response(StatusCode::OK, openapi_document())),
        (&Method::GET, "/favicon.ico") => Some(binary_response(
            "image/x-icon",
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/static/favicon.ico"
            )),
        )),
        (&Method::GET, "/apple-touch-icon.png") => Some(binary_response(
            "image/png",
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/static/apple-touch-icon.png"
            )),
        )),
        (&Method::GET, "/apple-touch-icon-precomposed.png") => Some(binary_response(
            "image/png",
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/static/apple-touch-icon-precomposed.png"
            )),
        )),
        (&Method::GET, "/docs/markdown") => Some(text_response(
            StatusCode::OK,
            "text/markdown; charset=utf-8",
            include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/README.md")),
        )),
        (&Method::GET, "/docs") | (&Method::GET, "/redoc") => Some(text_response(
            StatusCode::OK,
            "text/html; charset=utf-8",
            r#"<!doctype html><meta charset="utf-8"><title>uni-api</title><script src="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-bundle.js"></script><link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css"><div id="swagger"></div><script>SwaggerUIBundle({url:'/openapi.json',dom_id:'#swagger'})</script>"#,
        )),
        (&Method::GET, "/") => Some(redirect_response("https://uni-api-web.pages.dev")),
        _ => None,
    };
    if let Some(response) = response.as_mut() {
        if path.starts_with("/v1/") && !response.headers().contains_key("cache-control") {
            response
                .headers_mut()
                .insert("cache-control", HeaderValue::from_static("no-store"));
        }
        insert_request_id(response.headers_mut(), headers);
        response
            .headers_mut()
            .insert("x-uni-api-runtime", HeaderValue::from_static("rust"));
    }
    response
}

async fn model_channels_response(
    state: &AppState,
    uri: &Uri,
    headers: &HeaderMap,
) -> Response<Body> {
    let model = query_value(uri, "model");
    let endpoint = query_value(uri, "endpoint").unwrap_or_else(|| "/v1/responses".into());
    let stream = query_value(uri, "stream")
        .map(|v| v != "false" && v != "all")
        .unwrap_or(true);
    let selected_key = query_value(uri, "api_key_id");
    let internal = query_value(uri, "scope").as_deref() == Some("internal");
    let (rows, revision, selected_key_id) = match state
        .runtime
        .channel_catalog_scoped(
            headers,
            &endpoint,
            stream,
            selected_key.as_deref(),
            internal,
        )
        .await
    {
        Ok(v) => v,
        Err(403) => {
            return json_error(
                StatusCode::FORBIDDEN,
                "Invalid API key or catalog access denied",
            );
        }
        Err(404) => {
            return json_error(
                StatusCode::NOT_FOUND,
                "Selected API key no longer exists; refresh the key list",
            );
        }
        Err(_) => {
            return json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Runtime configuration is not ready",
            );
        }
    };
    let all_streams = query_value(uri, "stream").as_deref() == Some("all");
    let rows: Vec<Value> = rows
        .into_iter()
        .filter(|row| {
            model
                .as_deref()
                .is_none_or(|m| row.get("model").and_then(Value::as_str) == Some(m))
        })
        .map(|mut row| {
            if all_streams {
                row["stream"] = Value::Null;
            }
            row
        })
        .collect();
    json_response(
        StatusCode::OK,
        json!({"data":rows,"snapshot_revision":revision,"order":if selected_key_id.is_empty() { "provider_config" } else { "api_key_config" },"api_key_id":selected_key_id,"generated_at":unix_seconds()}),
    )
}

async fn channel_balances_response(
    state: &AppState,
    uri: &Uri,
    headers: &HeaderMap,
) -> Response<Body> {
    let Some(name) = query_value(uri, "provider").filter(|name| !name.is_empty()) else {
        return json_error(StatusCode::BAD_REQUEST, "provider is required");
    };
    let today = crate::providers::balances::today_utc();
    let start_date = query_value(uri, "start_date").unwrap_or_else(|| today.clone());
    let end_date = query_value(uri, "end_date").unwrap_or_else(|| today.clone());
    if !crate::providers::balances::valid_date(&start_date)
        || !crate::providers::balances::valid_date(&end_date)
        || start_date > end_date
    {
        return json_error(
            StatusCode::BAD_REQUEST,
            "start_date and end_date must be valid ascending YYYY-MM-DD values",
        );
    }
    let model = query_value(uri, "model");
    match state.runtime.balance_provider(headers, &name).await {
        Ok((provider, proxy)) => json_response(
            StatusCode::OK,
            crate::providers::balances::query(
                &provider,
                proxy.as_deref(),
                &start_date,
                &end_date,
                model.as_deref(),
            )
            .await,
        ),
        Err(status) => json_error(
            StatusCode::from_u16(status).unwrap_or(StatusCode::SERVICE_UNAVAILABLE),
            if status == 404 {
                "Unknown provider"
            } else {
                "Balance access denied or configuration unavailable"
            },
        ),
    }
}

async fn channel_metrics_response(
    state: &AppState,
    uri: &Uri,
    headers: &HeaderMap,
) -> Response<Body> {
    channel_metrics_response_inner(state, uri, headers, false).await
}

async fn channel_metrics_response_inner(
    state: &AppState,
    uri: &Uri,
    headers: &HeaderMap,
    timeseries: bool,
) -> Response<Body> {
    let endpoint = query_value(uri, "endpoint").unwrap_or_else(|| "/v1/responses".into());
    let stream = query_value(uri, "stream")
        .map(|v| v != "false" && v != "all")
        .unwrap_or(true);
    let model = query_value(uri, "model");
    let window = crate::observability::metrics::parse_window(
        query_value(uri, "window").as_deref(),
        std::time::Duration::from_secs(900),
    );
    let selected_key = query_value(uri, "api_key_id");
    let (rows, revision, selected_key_id) = match state
        .runtime
        .channel_catalog(headers, &endpoint, stream, selected_key.as_deref())
        .await
    {
        Ok(v) => v,
        Err(403) => {
            return json_error(
                StatusCode::FORBIDDEN,
                "Invalid API key or catalog access denied",
            );
        }
        Err(404) => {
            return json_error(
                StatusCode::NOT_FOUND,
                "Selected API key no longer exists; refresh the key list",
            );
        }
        Err(_) => {
            return json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Runtime configuration is not ready",
            );
        }
    };
    let all_streams = query_value(uri, "stream").as_deref() == Some("all");
    let rows: Vec<Value> = rows
        .into_iter()
        .filter(|row| {
            model
                .as_deref()
                .is_none_or(|m| row.get("model").and_then(Value::as_str) == Some(m))
        })
        .map(|mut row| {
            if all_streams {
                row["stream"] = Value::Null;
            }
            row
        })
        .collect();
    let mut response = state.channel_metrics.query(
        rows,
        &revision,
        (window.as_secs().saturating_add(59) / 60).clamp(1, 60),
        timeseries,
    );
    response["order"] = json!(if selected_key_id.is_empty() {
        "provider_config"
    } else {
        "api_key_config"
    });
    response["statistics_scope"] = json!("channel_all_requests");
    response["filters"] = json!({"endpoint":endpoint,"stream":if all_streams { "all" } else if stream { "true" } else { "false" }});
    response["api_key_id"] = Value::String(selected_key_id);
    json_response(StatusCode::OK, response)
}

async fn api_keys_response(state: &AppState, uri: &Uri, headers: &HeaderMap) -> Response<Body> {
    let data = if query_value(uri, "scope").as_deref() == Some("internal") {
        state.runtime.api_key_catalog_scoped(headers, true).await
    } else {
        state.runtime.api_key_catalog(headers).await
    };
    match data {
        Ok(data) => json_response(StatusCode::OK, data),
        Err(403) => json_error(StatusCode::FORBIDDEN, "Invalid or missing API Key"),
        Err(_) => json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Runtime configuration is not ready",
        ),
    }
}

async fn channel_metrics_timeseries_response(
    state: &AppState,
    uri: &Uri,
    headers: &HeaderMap,
) -> Response<Body> {
    channel_metrics_response_inner(state, uri, headers, true).await
}

pub fn supports_mutation(method: &Method, path: &str) -> bool {
    (*method == Method::POST
        && matches!(
            path,
            crate::api::service_tier::PATH | crate::control::route_groups::PATH
        ))
        || ((*method == Method::PATCH || *method == Method::POST)
            && matches!(
                path,
                "/v1/channel-settings"
                    | "/v1/channel-settings/validate"
                    | "/v1/channel-settings/discover"
            ))
        || *method == Method::POST
            && matches!(
                path,
                "/v1/api_config/update"
                    | "/v1/add_credits"
                    | "/v1/channel-controls"
                    | "/v1/channel-controls/restore"
                    | "/v1/temporary-channels"
            )
}

pub async fn handle_mutation(state: &AppState, request: Request) -> Response<Body> {
    if request.uri().path().trim_end_matches('/') == crate::api::service_tier::PATH {
        return crate::api::service_tier::handle(state, request).await;
    }
    if let Some(managed) = &state.managed_config {
        let path = request.uri().path().trim_end_matches('/');
        if !matches!(
            path,
            "/v1/channel-settings/validate" | "/v1/channel-settings/discover"
        ) {
            return managed.mutate(state, request).await;
        }
    }
    handle_local_mutation(state, request).await
}

pub(crate) async fn handle_local_mutation(state: &AppState, request: Request) -> Response<Body> {
    let path = request.uri().path().trim_end_matches('/').to_owned();
    let headers = request.headers().clone();
    if path == crate::control::route_groups::PATH {
        let raw = match to_bytes(request.into_body(), crate::control::config_body_limit()).await {
            Ok(raw) => raw,
            Err(_) => {
                return json_error(StatusCode::PAYLOAD_TOO_LARGE, "Routing request too large");
            }
        };
        let input = match serde_json::from_slice(&raw) {
            Ok(input) => input,
            Err(_) => return json_error(StatusCode::BAD_REQUEST, "Invalid routing request"),
        };
        let mut response = match state.runtime.change_route_groups(&headers, input).await {
            Ok(value) => json_response(StatusCode::OK, value),
            Err((status, message)) => json_error(status, &message),
        };
        response
            .headers_mut()
            .insert("cache-control", HeaderValue::from_static("no-store"));
        return response;
    }
    if path == "/v1/channel-settings"
        || path == "/v1/channel-settings/validate"
        || path == "/v1/channel-settings/discover"
    {
        if let Err(response) = require_admin(state, &headers).await {
            return response;
        }
        let raw = match to_bytes(request.into_body(), crate::control::config_body_limit()).await {
            Ok(v) => v,
            Err(_) => {
                return json_error(StatusCode::PAYLOAD_TOO_LARGE, "Settings request too large");
            }
        };
        let input = match serde_json::from_slice::<crate::control::settings::Mutation>(&raw) {
            Ok(v) => v,
            Err(_) => return json_error(StatusCode::BAD_REQUEST, "Invalid settings request"),
        };
        let result = if path == "/v1/channel-settings/discover" {
            state.runtime.settings_discover(input).await
        } else {
            state
                .runtime
                .settings_change(input, path == "/v1/channel-settings")
                .await
        };
        return match result {
            Ok(v) => json_response(StatusCode::OK, v),
            Err((status, message)) => json_error(status, &message),
        };
    }
    if path == "/v1/channel-controls"
        || path == "/v1/temporary-channels"
        || path == "/v1/channel-controls/restore"
    {
        if let Err(status) = state.runtime.authorize_catalog(&headers).await {
            return json_error(
                StatusCode::from_u16(status).unwrap_or(StatusCode::FORBIDDEN),
                "Platform administrator key required",
            );
        }
        let keep_new_models_private =
            query_value(request.uri(), "keep_new_models_private").as_deref() == Some("true");
        let limit = crate::control::config_body_limit();
        let body = match to_bytes(request.into_body(), limit).await {
            Ok(body) => body,
            Err(_) => {
                return json_error(StatusCode::PAYLOAD_TOO_LARGE, "Control request too large");
            }
        };
        if path == "/v1/channel-controls/restore" {
            let input =
                match serde_json::from_slice::<crate::control::channels::RestoreMutation>(&body) {
                    Ok(v) => v,
                    Err(_) => {
                        return json_error(
                            StatusCode::BAD_REQUEST,
                            "Invalid retained configuration",
                        );
                    }
                };
            if keep_new_models_private
                || !input.snapshot.channel_settings.is_empty()
                || !input.snapshot.routing.is_empty()
                || input
                    .snapshot
                    .temporary_channels
                    .iter()
                    .any(|p| p.definition.is_some())
            {
                if let Err(response) = require_admin(state, &headers).await {
                    return response;
                }
            }
            return match state
                .runtime
                .restore_channel_import(&headers, input, keep_new_models_private)
                .await
            {
                Ok(v) => json_response(StatusCode::OK, v),
                Err((code, msg)) => json_error(code, &msg),
            };
        }
        if path == "/v1/temporary-channels" {
            let input =
                match serde_json::from_slice::<crate::control::channels::ImportMutation>(&body) {
                    Ok(v) => v,
                    Err(_) => {
                        return json_error(StatusCode::BAD_REQUEST, "Invalid temporary channel");
                    }
                };
            return match state
                .runtime
                .import_temporary_channel(&headers, input)
                .await
            {
                Ok(v) => json_response(StatusCode::OK, v),
                Err((code, message)) => json_error(code, &message),
            };
        }
        let input = match serde_json::from_slice::<crate::control::channels::Mutation>(&body) {
            Ok(input) => input,
            Err(_) => {
                return json_error(StatusCode::BAD_REQUEST, "Invalid channel control request");
            }
        };
        return match state.runtime.mutate_controls(&headers, input).await {
            Ok(value) => json_response(StatusCode::OK, value),
            Err((status, message)) => json_error(status, &message),
        };
    }
    if let Err(response) = require_admin(state, &headers).await {
        return response;
    }
    match path.as_str() {
        "/v1/api_config/update" => {
            let limit = crate::control::config_body_limit();
            let body = match to_bytes(request.into_body(), limit).await {
                Ok(body) => body,
                Err(error) => {
                    return json_error(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        &format!("Configuration update body is too large: {error}"),
                    );
                }
            };
            let patch = match serde_json::from_slice::<Value>(&body) {
                Ok(Value::Object(patch)) => Value::Object(patch),
                Ok(_) => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "Configuration patch must be an object",
                    );
                }
                Err(error) => {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        &format!("Invalid configuration patch: {error}"),
                    );
                }
            };
            match state.config_publisher.apply_patch(&patch).await {
                Ok(()) => {
                    let _ = state.runtime.refresh().await;
                    json_response(StatusCode::OK, json!({"message":"API config updated"}))
                }
                Err(error) => json_error(StatusCode::CONFLICT, &error),
            }
        }
        "/v1/add_credits" => {
            let paid_key = query_value(request.uri(), "paid_key").unwrap_or_default();
            let amount = query_value(request.uri(), "amount")
                .and_then(|value| value.parse::<f64>().ok())
                .unwrap_or(0.0);
            match state.config_publisher.add_credits(&paid_key, amount).await {
                Ok(credits) => {
                    let _ = state.runtime.refresh().await;
                    json_response(
                        StatusCode::OK,
                        json!({"paid_key":paid_key,"credits":credits}),
                    )
                }
                Err(error) if error == "Paid API key not found" => {
                    json_error(StatusCode::NOT_FOUND, &error)
                }
                Err(error) => json_error(StatusCode::BAD_REQUEST, &error),
            }
        }
        _ => json_error(StatusCode::NOT_FOUND, "Not found"),
    }
}

async fn models_response(state: &AppState, uri: &Uri, headers: &HeaderMap) -> Response<Body> {
    // Presence selects the rich response shape; the version value never selects
    // a different model set or metadata, including an explicitly empty value.
    if query_value(uri, "client_version").is_some() {
        return codex_models_response(state, headers).await;
    }
    let result = state.runtime.models_for_headers(headers).await;
    let models = match result {
        Ok(models) => models,
        Err(403) => return json_error(StatusCode::FORBIDDEN, "Invalid or missing API Key"),
        Err(_) => {
            return json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Runtime configuration is not ready",
            );
        }
    };
    let systemone_models = match state
        .runtime
        .models_for_endpoint(headers, "/v1/systemone")
        .await
    {
        Ok(models) => models,
        Err(403) => return json_error(StatusCode::FORBIDDEN, "Invalid or missing API Key"),
        Err(_) => {
            return json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Runtime configuration is not ready",
            );
        }
    };
    json_response(
        StatusCode::OK,
        json!({
            "object": "list",
            // The TypeSafe SDK reads `models`; OpenAI clients continue reading
            // `data`. These are configured names, not fabricated release dates.
            "models": systemone_models.iter().map(|model| json!({
                "name": model, "description": "Configured uni-api model", "release_date": ""
            })).collect::<Vec<_>>(),
            "data": models.into_iter().map(|model| {
                let mut item = json!({
                    "id": model.clone(),
                    "object": "model",
                    "created": MODEL_CREATED,
                    "owned_by": "uni-api",
                });
                if model == "gpt-6-astra" {
                    item["context_window"] = json!(600000);
                    item["max_context_window"] = json!(872000);
                }
                item
            }).collect::<Vec<_>>(),
        }),
    )
}

async fn codex_models_response(state: &AppState, headers: &HeaderMap) -> Response<Body> {
    let models = match state.runtime.codex_models_for_headers(headers).await {
        Ok(models) => models,
        Err(403) => return json_error(StatusCode::FORBIDDEN, "Invalid or missing API Key"),
        Err(_) => {
            return json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Runtime configuration is not ready",
            );
        }
    };
    crate::providers::codex::models::response(&models, headers)
}

async fn stats_response(state: &AppState, uri: &Uri, headers: &HeaderMap) -> Response<Body> {
    if let Err(response) = require_admin(state, headers).await {
        return response;
    }
    let hours = query_value(uri, "hours")
        .and_then(|value| value.parse::<i64>().ok())
        .unwrap_or(24)
        .clamp(1, 720);
    match state.persistence.stats_summary(hours).await {
        Ok(value) => json_response(StatusCode::OK, value),
        Err(error) => json_error(StatusCode::SERVICE_UNAVAILABLE, &error),
    }
}

async fn token_usage_response(state: &AppState, uri: &Uri, headers: &HeaderMap) -> Response<Body> {
    let auth = match state.runtime.authorize(headers).await {
        Ok(auth) => auth,
        Err(error) => return json_error(error.status, &error.message),
    };
    let requested_key = query_value(uri, "api_key_param");
    let filter_key = if auth.is_admin {
        requested_key.as_deref()
    } else {
        Some(auth.api_key.token.as_ref())
    };
    let model = query_value(uri, "model");
    let (start, end) = time_range(uri, 30);
    match state
        .persistence
        .token_usage(filter_key, model.as_deref(), start, end)
        .await
    {
        Ok(value) => json_response(StatusCode::OK, value),
        Err(error) => json_error(StatusCode::SERVICE_UNAVAILABLE, &error),
    }
}

async fn channel_rankings_response(
    state: &AppState,
    uri: &Uri,
    headers: &HeaderMap,
) -> Response<Body> {
    if let Err(response) = require_admin(state, headers).await {
        return response;
    }
    let provider = query_value(uri, "provider_name").unwrap_or_default();
    if provider.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "provider_name is required");
    }
    let (start, end) = time_range(uri, 1);
    match state
        .persistence
        .channel_key_rankings(&provider, start, end)
        .await
    {
        Ok(value) => json_response(StatusCode::OK, value),
        Err(error) => json_error(StatusCode::SERVICE_UNAVAILABLE, &error),
    }
}

async fn api_key_states_response(state: &AppState, headers: &HeaderMap) -> Response<Body> {
    if let Err(response) = require_admin(state, headers).await {
        return response;
    }
    json_response(
        StatusCode::OK,
        json!({"api_keys_states":state.runtime.paid_api_key_states(&state.persistence).await}),
    )
}

async fn api_config_response(state: &AppState, headers: &HeaderMap) -> Response<Body> {
    if let Err(response) = require_admin(state, headers).await {
        return response;
    }
    match state.runtime.api_config().await {
        Some(config) => json_response(StatusCode::OK, json!({"api_config":config})),
        None => json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Runtime configuration is not ready",
        ),
    }
}

pub(crate) async fn require_admin(
    state: &AppState,
    headers: &HeaderMap,
) -> Result<(), Response<Body>> {
    let auth = state
        .runtime
        .authorize(headers)
        .await
        .map_err(|error| json_error(error.status, &error.message))?;
    if !auth.is_admin {
        return Err(json_error(StatusCode::FORBIDDEN, "Permission denied"));
    }
    Ok(())
}

fn time_range(uri: &Uri, default_days: i64) -> (Option<i64>, Option<i64>) {
    if let Some(days) = query_value(uri, "last_n_days").and_then(|value| value.parse::<i64>().ok())
    {
        let end = unix_seconds();
        return (
            Some(end.saturating_sub(days.max(1).saturating_mul(86_400))),
            Some(end),
        );
    }
    let start = query_value(uri, "start_datetime").and_then(|value| parse_datetime(&value));
    let end = query_value(uri, "end_datetime").and_then(|value| parse_datetime(&value));
    if start.is_some() || end.is_some() {
        (start, end)
    } else {
        let end = unix_seconds();
        (
            Some(end.saturating_sub(default_days.saturating_mul(86_400))),
            Some(end),
        )
    }
}

fn parse_datetime(value: &str) -> Option<i64> {
    if let Ok(value) = value.parse::<f64>() {
        return value.is_finite().then_some(value as i64);
    }
    let value = value.trim_end_matches('Z');
    let (date, raw_time) = value.split_once('T').or_else(|| value.split_once(' '))?;
    let mut time = raw_time.split('+').next().unwrap_or(raw_time);
    if let Some(index) = time.rfind('-').filter(|index| *index > 2) {
        time = &time[..index];
    }
    let mut date = date
        .split('-')
        .filter_map(|value| value.parse::<i64>().ok());
    let (year, month, day) = (date.next()?, date.next()?, date.next()?);
    let mut time = time.split(':');
    let hour = time.next()?.parse::<i64>().ok()?;
    let minute = time.next()?.parse::<i64>().ok()?;
    let second = time.next()?.split('.').next()?.parse::<i64>().ok()?;
    Some(days_from_civil(year, month, day) * 86_400 + hour * 3600 + minute * 60 + second)
}

fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = year - i64::from(month <= 2);
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = year - era * 400;
    let month_prime = month + if month > 2 { -3 } else { 9 };
    let doy = (153 * month_prime + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn query_value(uri: &Uri, name: &str) -> Option<String> {
    url::form_urlencoded::parse(uri.query()?.as_bytes())
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.into_owned())
}

fn openapi_document() -> Value {
    let mut paths = serde_json::Map::new();
    for (method, path) in [
        ("post", "/v1/chat/completions"),
        ("post", "/v1/responses"),
        ("post", "/v1/interactions"),
        ("post", "/v1/responses/compact"),
        ("post", "/v1/messages"),
        ("post", "/v1/systemone"),
        ("get", "/v1/models"),
        ("get", "/v1/model-channels"),
        ("get", "/v1/api-keys"),
        ("get", "/v1/channel-balances"),
        ("get", "/v1/channel-metrics"),
        ("get", "/v1/channel-metrics/timeseries"),
        ("post", "/v1/images/generations"),
        ("post", "/v1/images/edits"),
        ("post", "/v1/embeddings"),
        ("post", "/v1/audio/speech"),
        ("post", "/v1/audio/transcriptions"),
        ("post", "/v1/moderations"),
        ("post", "/v1/video/tasks"),
        ("get", "/v1/video/tasks/{task_id}"),
        ("post", "/v1/asset-groups"),
        ("get", "/v1/asset-groups/{group_id}"),
        ("post", "/v1/assets"),
        ("get", "/v1/assets/{asset_id}"),
        ("get", "/v1/stats"),
        ("get", "/v1/token_usage"),
    ] {
        paths.entry(path).or_insert_with(|| json!({}))[method] =
            json!({"responses":{"200":{"description":"OK"}}});
    }
    json!({"openapi":"3.1.0","info":{"title":"uni-api","version":app_version()},"paths":paths})
}

pub(crate) fn json_response(status: StatusCode, value: Value) -> Response<Body> {
    (
        status,
        [("content-type", "application/json")],
        value.to_string(),
    )
        .into_response()
}

fn text_response(
    status: StatusCode,
    content_type: &'static str,
    value: &'static str,
) -> Response<Body> {
    (status, [("content-type", content_type)], value).into_response()
}

fn binary_response(content_type: &'static str, value: &'static [u8]) -> Response<Body> {
    (StatusCode::OK, [("content-type", content_type)], value).into_response()
}

fn redirect_response(location: &str) -> Response<Body> {
    let mut response = Response::new(Body::empty());
    *response.status_mut() = StatusCode::FOUND;
    if let Ok(value) = HeaderValue::from_str(location) {
        response.headers_mut().insert("location", value);
    }
    response
}

fn insert_request_id(output: &mut HeaderMap, input: &HeaderMap) {
    let request_id = input
        .get("traceparent")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split('-').nth(1))
        .filter(|value| value.len() == 32)
        .or_else(|| {
            input
                .get("x-request-id")
                .and_then(|value| value.to_str().ok())
        });
    if let Some(request_id) = request_id.and_then(|value| HeaderValue::from_str(value).ok()) {
        output.insert("x-request-id", request_id);
    }
}

fn generate_api_key() -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(std::process::id().to_le_bytes());
    hasher.update(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
            .to_le_bytes(),
    );
    let digest = format!("{:x}", hasher.finalize());
    format!("sk-{}", &digest[..48])
}

fn unix_seconds() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        .min(i64::MAX as u64) as i64
}

fn app_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_versions_match_native_build() {
        assert_eq!(app_version(), env!("CARGO_PKG_VERSION"));
        assert_eq!(
            openapi_document()["info"]["version"],
            env!("CARGO_PKG_VERSION")
        );
    }

    #[test]
    fn generated_keys_match_public_shape() {
        let key = generate_api_key();
        assert!(key.starts_with("sk-"));
        assert_eq!(key.len(), 51);
    }

    #[test]
    fn parses_unix_and_iso_time_ranges() {
        assert_eq!(parse_datetime("1700000000"), Some(1_700_000_000));
        assert_eq!(parse_datetime("1970-01-01T00:00:00Z"), Some(0));
    }
}
