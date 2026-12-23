//! Inspect protocol media slots only. Opaque tool arguments, schemas and text
//! must never change routing or be copied into a capability receipt.
use serde_json::Value;

pub(crate) fn requested(endpoint: &str, body: Option<&Value>) -> bool {
    if endpoint.starts_with("/v1/audio/") {
        return true;
    }
    let Some(body) = body else { return false };
    ["messages", "input", "contents", "content"]
        .iter()
        .any(|key| part(&body[*key]))
        || !body["audio_url"].is_null()
        || body["audio"].is_object()
        || [
            &body["modalities"],
            &body["generationConfig"]["responseModalities"],
            &body["generation_config"]["response_modalities"],
        ]
        .iter()
        .any(|values| {
            values.as_array().is_some_and(|a| {
                a.iter()
                    .any(|v| v.as_str().is_some_and(|s| s.eq_ignore_ascii_case("audio")))
            })
        })
}

fn part(item: &Value) -> bool {
    if let Some(items) = item.as_array() {
        return items.iter().any(part);
    }
    if !item.is_object() {
        return false;
    }
    if matches!(
        item["type"].as_str(),
        Some("input_audio" | "audio" | "audio_url" | "output_audio")
    ) || item["audio"].is_object()
        && (item["role"] == "assistant" || item["type"] == "video_read_call_output")
    {
        return true;
    }
    for slot in [
        "inlineData",
        "inline_data",
        "fileData",
        "file_data",
        "source",
    ] {
        if let Some(data) = item.get(slot) {
            if ["mimeType", "mime_type", "media_type"].iter().any(|key| {
                data[*key]
                    .as_str()
                    .is_some_and(|s| s.get(..6).is_some_and(|p| p.eq_ignore_ascii_case("audio/")))
            }) {
                return true;
            }
        }
    }
    ["content", "parts", "output"]
        .iter()
        .any(|field| item.get(field).is_some_and(part))
}

// Only explicit protocol-level denials. A bad file, unsupported encoding,
// timeout, auth failure or generic bad request is not capability evidence.
pub(crate) fn rejected(value: &Value, status: u16) -> bool {
    if !matches!(status, 400 | 415 | 422) {
        return false;
    }
    let error = value
        .get("error")
        .or_else(|| value.pointer("/response/error"))
        .unwrap_or(value);
    if matches!(
        error["code"].as_str(),
        Some(
            "unsupported_audio"
                | "audio_not_supported"
                | "unsupported_input_audio"
                | "audio_input_not_supported"
                | "unsupported_audio_input"
        )
    ) {
        return true;
    }
    let Some(message) = error["message"].as_str().or_else(|| error.as_str()) else {
        return false;
    };
    let message = message.to_ascii_lowercase();
    if message.contains("format")
        || message.contains("codec")
        || message.contains("encoding")
        || message.contains("sample rate")
        || message.contains("base64")
        || message.contains("audio_url")
    {
        return false;
    }
    let normalized = message.replace(['\'', '"', '`'], "");
    [
        "audio input is not supported",
        "audio input not supported",
        "audio not supported",
        "unsupported audio input",
        "input_audio not supported",
        "input_audio is not a supported",
        "audio modality is not supported",
        "audio inputs are not supported",
        "audio is not supported",
        "input_audio is not supported",
        "does not support audio input",
        "does not support input_audio",
        "unsupported content type: input_audio",
        "unsupported input type: input_audio",
        "unsupported modality: audio",
        "does not support the audio modality",
        "不支持音频输入",
        "不支持输入音频",
    ]
    .iter()
    .any(|s| normalized.contains(s))
        || normalized
            .trim_end_matches(['.', '!', '。'])
            .ends_with("does not support audio")
        || normalized
            .trim_end_matches(['.', '!', '。'])
            .ends_with("不支持音频")
        || normalized.contains("invalid value: input_audio")
            && normalized.contains("supported values")
            && error["param"]
                .as_str()
                .is_some_and(|s| s.ends_with(".type"))
}

pub(crate) fn rejected_detail(detail: &str, status: u16) -> bool {
    matches!(status, 400 | 415 | 422)
        && serde_json::from_str::<Value>(detail).is_ok_and(|v| rejected(&v, status))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn only_protocol_audio_is_routed() {
        for body in [
            json!({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"abc","format":"wav"}}]}]}),
            json!({"input":[{"type":"input_audio","file_id":"id"}]}),
            json!({"input":[{"type":"function_call_output","output":[{"type":"input_audio","audio_url":"data:audio/wav;base64,abc"}]}]}),
            json!({"contents":[{"parts":[{"inlineData":{"mimeType":"audio/wav","data":"abc"}}]}]}),
            json!({"modalities":["text","audio"]}),
        ] {
            assert!(requested("/v1/responses", Some(&body)));
        }
        assert!(requested("/v1/audio/transcriptions", None));
        assert!(!requested(
            "/v1/chat/completions",
            Some(&json!({
                "messages":[{"content":"input_audio","tool_calls":[{"arguments":{"type":"audio"}}]}],
                "tools":[{"type":"input_audio"}],"metadata":{"audio":true},"input":[{"type":"input_video_reference"}]
            }))
        ));
    }

    #[test]
    fn only_explicit_unsupported_audio_counts() {
        let denied = json!({"error":{"message":"This model does not support audio inputs."}});
        assert!(rejected(&denied, 400));
        for status in [200, 401, 403, 429, 500, 503] {
            assert!(!rejected(&denied, status));
        }
        for text in [
            "Bad Request",
            "Unsupported audio format",
            "This model does not support audio input encoding",
            "invalid input_audio.data",
            "missing audio_url",
            "unsupported_value",
        ] {
            assert!(!rejected(
                &json!({"error":{"message":text,"param":"input_audio"}}),
                400
            ));
        }
    }
}
