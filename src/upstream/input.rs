use crate::providers::gemini::{is_mp4, MAX_INLINE_MP4_BYTES, MP4_DATA_URL_PREFIX};
use crate::providers::types::PreparedInput;
use crate::runtime::context::AppState;
use crate::runtime::resources::MemoryReservation;
use crate::transport::body::read_spooled_body;
use crate::transport::body::RequestBodySpoolError;
use crate::transport::http::json_error;
use crate::transport::spool::SpoolObservation;
use crate::upstream::generic::query_value;
use axum::body::Body;
use axum::extract::Request;
use axum::http::{Method, Response, StatusCode, Uri};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::time::Duration;
use url::Url;

pub(crate) const IMAGE_FETCH_TIMEOUT: Duration = Duration::from_secs(30);

pub(crate) const DEFAULT_IMAGE_MAX_BYTES: usize = 12 * 1024 * 1024;

pub(crate) async fn prepare_image_inputs(
    state: &AppState,
    mut input: PreparedInput,
    allow_mp4: bool,
) -> Result<(PreparedInput, Vec<MemoryReservation>, bool), (StatusCode, String)> {
    let Some(payload) = input.payload.as_mut() else {
        return Ok((input, Vec::new(), false));
    };
    let mut reservations = Vec::new();
    let mut has_mp4 = false;
    if let Some(messages) = payload.get_mut("messages").and_then(Value::as_array_mut) {
        for message in messages {
            let allow_mp4 = allow_mp4
                && message
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("user")
                    == "user";
            let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) else {
                continue;
            };
            for part in parts {
                if part.get("type").and_then(Value::as_str) != Some("image_url") {
                    continue;
                }
                let Some(Value::String(url)) = part.pointer_mut("/image_url/url") else {
                    continue;
                };
                *url =
                    normalize_image_url(state, std::mem::take(url), &mut reservations, allow_mp4)
                        .await?;
                has_mp4 |= url.starts_with(MP4_DATA_URL_PREFIX);
            }
        }
    }
    if let Some(items) = payload.get_mut("input").and_then(Value::as_array_mut) {
        for item in items {
            let Some(parts) = item.get_mut("content").and_then(Value::as_array_mut) else {
                continue;
            };
            for part in parts {
                if part.get("type").and_then(Value::as_str) != Some("input_image") {
                    continue;
                }
                let Some(Value::String(url)) = part.get_mut("image_url") else {
                    continue;
                };
                *url = normalize_image_url(state, std::mem::take(url), &mut reservations, false)
                    .await?;
            }
        }
    }
    Ok((input, reservations, has_mp4))
}

async fn normalize_image_url(
    state: &AppState,
    value: String,
    reservations: &mut Vec<MemoryReservation>,
    allow_mp4: bool,
) -> Result<String, (StatusCode, String)> {
    if value
        .get(..5)
        .is_some_and(|scheme| scheme.eq_ignore_ascii_case("data:"))
    {
        return normalize_image_data_url(state, value, allow_mp4).await;
    }
    let parsed =
        Url::parse(&value).map_err(|_| (StatusCode::BAD_REQUEST, "Invalid image URL".into()))?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return Err((StatusCode::BAD_REQUEST, "Invalid image URL".into()));
    }
    let client = state
        .upstream_client(None, false, None)
        .await
        .map_err(|error| (StatusCode::BAD_GATEWAY, error))?;
    let response = tokio::time::timeout(
        IMAGE_FETCH_TIMEOUT,
        client
            .get(value)
            .header("accept-encoding", "identity")
            .timeout(IMAGE_FETCH_TIMEOUT)
            .send(),
    )
    .await
    .map_err(|_| (StatusCode::REQUEST_TIMEOUT, "Image fetch timed out".into()))?
    .map_err(|_| (StatusCode::BAD_REQUEST, "Unable to fetch image URL".into()))?;
    if !response.status().is_success() {
        return Err((StatusCode::BAD_REQUEST, "Unable to fetch image URL".into()));
    }
    let maximum = image_max_bytes();
    if response
        .content_length()
        .is_some_and(|length| length > maximum as u64)
    {
        return Err((
            StatusCode::PAYLOAD_TOO_LARGE,
            "Image input exceeds the configured size limit".into(),
        ));
    }
    if let Some(length) = response.content_length() {
        let (_, reservation) = state
            .resource_governor
            .reserve_memory_capacity(length.saturating_mul(3))
            .await
            .map_err(|_| {
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Insufficient memory capacity for image input".into(),
                )
            })?;
        reservations.push(reservation);
    }
    let known_length = response.content_length().is_some();
    let mut bytes = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk =
            chunk.map_err(|_| (StatusCode::BAD_REQUEST, "Unable to fetch image URL".into()))?;
        if bytes.len().saturating_add(chunk.len()) > maximum {
            return Err((
                StatusCode::PAYLOAD_TOO_LARGE,
                "Image input exceeds the configured size limit".into(),
            ));
        }
        if !known_length {
            let (_, reservation) = state
                .resource_governor
                .reserve_memory_capacity((chunk.len() as u64).saturating_mul(3))
                .await
                .map_err(|_| {
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        "Insufficient memory capacity for image input".into(),
                    )
                })?;
            reservations.push(reservation);
        }
        bytes.extend_from_slice(&chunk);
    }
    let media_type = match inspect_image_media_type(&bytes) {
        ImageMediaTypeInspection::Supported(media_type) => media_type,
        ImageMediaTypeInspection::Unsupported if allow_mp4 && is_mp4(&bytes) => {
            if bytes.len() > MAX_INLINE_MP4_BYTES {
                return Err((
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "MP4 input exceeds the size limit".into(),
                ));
            }
            "video/mp4"
        }
        ImageMediaTypeInspection::AnimatedGif => {
            return Err((
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "Animated GIF image input is not supported".into(),
            ));
        }
        ImageMediaTypeInspection::InvalidGif => {
            return Err((StatusCode::BAD_REQUEST, "Invalid GIF image input".into()));
        }
        ImageMediaTypeInspection::Unsupported => {
            return Err((
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "Unsupported image media type".into(),
            ));
        }
    };
    let normalized = format!("data:{media_type};base64,{}", BASE64.encode(&bytes));
    for reservation in reservations.iter_mut() {
        reservation.materialize();
    }
    Ok(normalized)
}

async fn normalize_image_data_url(
    state: &AppState,
    mut value: String,
    allow_mp4: bool,
) -> Result<String, (StatusCode, String)> {
    let (header, encoded) = value
        .split_once(',')
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "Invalid image data URL".into()))?;
    if header.len() > 128
        || !header.to_ascii_lowercase().starts_with("data:")
        || !header.to_ascii_lowercase().ends_with(";base64")
    {
        return Err((
            StatusCode::BAD_REQUEST,
            "Image input must be a base64 data URL".into(),
        ));
    }
    let declared = header[5..header.len().saturating_sub(7)].to_ascii_lowercase();
    let declared_mp4 = allow_mp4 && declared == "video/mp4";
    if !(declared_mp4
        || matches!(
            declared.as_str(),
            "image/gif" | "image/jpeg" | "image/jpg" | "image/png" | "image/webp"
        ))
    {
        return Err((
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Unsupported image media type".into(),
        ));
    }
    let header_len = header.len();
    let encoded_len = encoded.len();
    let padding = (4 - encoded_len % 4) % 4;
    let predicted = encoded_len.saturating_add(padding) / 4 * 3;
    let maximum = if declared_mp4 {
        MAX_INLINE_MP4_BYTES.min(image_max_bytes())
    } else {
        image_max_bytes()
    };
    let decoded_size = if declared_mp4 {
        let existing_padding = encoded
            .bytes()
            .rev()
            .take(2)
            .take_while(|&b| b == b'=')
            .count();
        predicted.saturating_sub(existing_padding + padding)
    } else {
        predicted
    };
    if decoded_size > maximum {
        let detail = if declared_mp4 {
            "MP4 input exceeds the size limit"
        } else {
            "Image input exceeds the configured size limit"
        };
        return Err((StatusCode::PAYLOAD_TOO_LARGE, detail.into()));
    }
    let (_, mut reservation) = state
        .resource_governor
        .reserve_memory_capacity(predicted.saturating_add(encoded_len).saturating_add(4) as u64)
        .await
        .map_err(|_| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "Insufficient memory capacity for image input".into(),
            )
        })?;
    // Carry canonical padding into the outbound URL as well; a strict downstream
    // decoder should see the same base64 that was validated here.
    value.push_str(&"==="[..padding]);
    let decoded = BASE64
        .decode(&value.as_bytes()[header_len + 1..])
        .map_err(|_| {
            let detail = if declared_mp4 {
                "Invalid MP4 base64"
            } else {
                "Invalid image base64"
            };
            (StatusCode::BAD_REQUEST, detail.into())
        })?;
    reservation.materialize();
    let detected = match inspect_image_media_type(&decoded) {
        _ if declared_mp4 && is_mp4(&decoded) => "video/mp4",
        _ if declared_mp4 => {
            return Err((StatusCode::BAD_REQUEST, "Invalid MP4 video input".into()));
        }
        ImageMediaTypeInspection::Supported(media_type) => media_type,
        ImageMediaTypeInspection::AnimatedGif => {
            return Err((
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "Animated GIF image input is not supported".into(),
            ));
        }
        ImageMediaTypeInspection::InvalidGif => {
            return Err((StatusCode::BAD_REQUEST, "Invalid GIF image input".into()));
        }
        ImageMediaTypeInspection::Unsupported => {
            return Err((
                StatusCode::BAD_REQUEST,
                "Image bytes are not a recognized PNG, JPEG, WebP, or GIF".into(),
            ));
        }
    };
    // Carry the verified media type to protocol adapters even if the caller
    // used a different raster MIME type or noncanonical casing.
    let canonical = format!("data:{detected};base64");
    if &value[..header_len] != canonical.as_str() {
        value.replace_range(..header_len, &canonical);
    }
    Ok(value)
}

pub(crate) fn image_max_bytes() -> usize {
    std::env::var("RUST_IMAGE_INPUT_MAX_BYTES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_IMAGE_MAX_BYTES)
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ImageMediaTypeInspection {
    Supported(&'static str),
    AnimatedGif,
    InvalidGif,
    Unsupported,
}

pub(crate) fn inspect_image_media_type(bytes: &[u8]) -> ImageMediaTypeInspection {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return ImageMediaTypeInspection::Supported("image/png");
    }
    if bytes.starts_with(b"\xff\xd8\xff") {
        return ImageMediaTypeInspection::Supported("image/jpeg");
    }
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        return ImageMediaTypeInspection::Supported("image/webp");
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return match gif_frame_count(bytes) {
            Some(1) => ImageMediaTypeInspection::Supported("image/gif"),
            Some(frames) if frames > 1 => ImageMediaTypeInspection::AnimatedGif,
            _ => ImageMediaTypeInspection::InvalidGif,
        };
    }
    ImageMediaTypeInspection::Unsupported
}

pub(crate) fn gif_frame_count(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 13 || (!bytes.starts_with(b"GIF87a") && !bytes.starts_with(b"GIF89a")) {
        return None;
    }
    let mut cursor = 13usize;
    let logical_screen_packed = bytes[10];
    if logical_screen_packed & 0x80 != 0 {
        let table_bytes = 3usize.checked_mul(1usize << ((logical_screen_packed & 0x07) + 1))?;
        cursor = cursor.checked_add(table_bytes)?;
        if cursor > bytes.len() {
            return None;
        }
    }

    let mut frames = 0usize;
    loop {
        let introducer = *bytes.get(cursor)?;
        cursor += 1;
        match introducer {
            0x3B => return Some(frames),
            0x21 => {
                bytes.get(cursor)?;
                cursor += 1;
                skip_gif_subblocks(bytes, &mut cursor)?;
            }
            0x2C => {
                let descriptor_end = cursor.checked_add(9)?;
                let descriptor = bytes.get(cursor..descriptor_end)?;
                cursor = descriptor_end;
                let image_packed = descriptor[8];
                if image_packed & 0x80 != 0 {
                    let table_bytes = 3usize.checked_mul(1usize << ((image_packed & 0x07) + 1))?;
                    cursor = cursor.checked_add(table_bytes)?;
                    if cursor > bytes.len() {
                        return None;
                    }
                }
                let lzw_code_size = *bytes.get(cursor)?;
                if !(2..=12).contains(&lzw_code_size) {
                    return None;
                }
                cursor += 1;
                skip_gif_subblocks(bytes, &mut cursor)?;
                frames += 1;
                if frames > 1 {
                    return Some(frames);
                }
            }
            _ => return None,
        }
    }
}

pub(crate) fn skip_gif_subblocks(bytes: &[u8], cursor: &mut usize) -> Option<()> {
    loop {
        let block_size = *bytes.get(*cursor)? as usize;
        *cursor += 1;
        if block_size == 0 {
            return Some(());
        }
        *cursor = cursor.checked_add(block_size)?;
        if *cursor > bytes.len() {
            return None;
        }
    }
}

pub(crate) async fn prepare_input(
    state: &AppState,
    mut request: Request,
    method: &Method,
    uri: &Uri,
    path: &str,
    resource_wait: Duration,
) -> Result<PreparedInput, Response<Body>> {
    if let Some(prepared) = request
        .extensions_mut()
        .remove::<crate::routing::context::PreparedPayload>()
    {
        return Ok(PreparedInput {
            _memory_reservations: vec![prepared.reservation],
            payload: Some(std::sync::Arc::unwrap_or_clone(prepared.payload)),
            replay: None,
            observation: prepared.observation,
            default_model: String::new(),
            content_type: "application/json".into(),
        });
    }
    if *method == Method::GET {
        let payload = if matches!(path, "/search" | "/v1/search") {
            let query = query_value(uri, "q").unwrap_or_else(|| "Jina+AI".into());
            Some(json!({
                "model": "search",
                "messages": [{"role":"user","content":query}],
                "stream": false,
            }))
        } else {
            let model = query_value(uri, "model").unwrap_or_else(|| "video".into());
            Some(json!({"model": model}))
        };
        return Ok(PreparedInput {
            _memory_reservations: Vec::new(),
            payload,
            replay: None,
            observation: SpoolObservation::default(),
            default_model: if matches!(path, "/search" | "/v1/search") {
                "search".into()
            } else {
                String::new()
            },
            content_type: String::new(),
        });
    }

    let content_length = request
        .headers()
        .get("content-length")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok());
    let content_type = request
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("application/json")
        .to_owned();
    let normalized_content_type = content_type.to_ascii_lowercase();
    let (_, body) = request.into_parts();
    let spool = read_spooled_body(
        body,
        &state.request_spool,
        None,
        content_length,
        resource_wait,
    )
    .await
    .map_err(|error| match error {
        RequestBodySpoolError::Timeout => {
            json_error(StatusCode::REQUEST_TIMEOUT, "Request body upload timed out")
        }
        RequestBodySpoolError::Read => {
            json_error(StatusCode::BAD_REQUEST, "Request body upload failed")
        }
        RequestBodySpoolError::Spool(failure) => json_error(failure.status, &failure.message),
    })?;
    if normalized_content_type.starts_with("application/json") {
        let (payload, reservation) = spool
            .storage
            .parse_json_governed(&state.resource_governor)
            .await
            .map_err(|error| error.response(StatusCode::BAD_REQUEST))?;
        if !payload.is_object() {
            return Err(json_error(
                StatusCode::BAD_REQUEST,
                "JSON request body must be an object",
            ));
        }
        return Ok(PreparedInput {
            _memory_reservations: vec![std::sync::Arc::new(reservation)],
            payload: Some(payload),
            replay: None,
            observation: spool.observation,
            default_model: String::new(),
            content_type,
        });
    }
    let model = match query_value(uri, "model") {
        Some(model) => model,
        None if normalized_content_type.starts_with("multipart/form-data") => spool
            .storage
            .multipart_text_field(&content_type, "model", 4096)
            .await
            .map_err(|error| json_error(StatusCode::BAD_REQUEST, &error))?
            .unwrap_or_else(|| {
                if path == "/v1/images/edits" {
                    "gpt-image-2".into()
                } else {
                    String::new()
                }
            }),
        None => String::new(),
    };
    Ok(PreparedInput {
        _memory_reservations: Vec::new(),
        payload: Some(json!({"model": model})),
        replay: Some((spool.storage, spool.observation.clone())),
        observation: spool.observation,
        default_model: String::new(),
        content_type,
    })
}
