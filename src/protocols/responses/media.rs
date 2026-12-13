//! Classify only Responses media fields, never opaque tool arguments or schemas.
use super::compaction::references_stored_history;
use crate::config::snapshot::Provider;
use serde_json::Value;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum Media {
    #[default]
    None,
    ChatAudio,
    Native,
    Stored,
}

pub(crate) fn native(provider: &Provider) -> bool {
    matches!(provider.engine.as_ref(), "codex" | "gpt")
        && crate::providers::stream_mode::responses_wire(&provider.engine, &provider.base_url)
}

pub(crate) fn astra(name: &str) -> bool {
    name.rsplit('/')
        .next()
        .is_some_and(|leaf| leaf.eq_ignore_ascii_case("gpt-6.3-astra"))
}

impl Media {
    pub(crate) fn classify(body: &Value) -> Self {
        let mut need = Self::None;
        if body["tools"]
            .as_array()
            .is_some_and(|tools| tools.iter().any(|t| t["type"] == "video_read"))
            || body["tool_choice"]["type"] == "video_read"
        {
            need = Self::Native;
        }
        for item in body["input"].as_array().into_iter().flatten() {
            if matches!(
                item["type"].as_str(),
                Some(
                    "video_metadata_call"
                        | "video_read_call"
                        | "video_metadata_call_output"
                        | "video_read_call_output"
                        | "input_video_reference"
                        | "input_audio"
                )
            ) {
                need = Self::Native;
            }
            if need == Self::Native {
                break;
            }
            for field in ["content", "output"] {
                for part in item[field].as_array().into_iter().flatten() {
                    match part["type"].as_str() {
                        Some("input_video_reference") => need = Self::Native,
                        Some("input_audio") => {
                            if field != "content"
                                || item["role"] != "user"
                                || chat_audio(part).is_none()
                            {
                                need = Self::Native;
                            } else if need == Self::None {
                                need = Self::ChatAudio;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if need != Self::None && references_stored_history(body) {
            Self::Stored
        } else {
            need
        }
    }

    pub(crate) fn accepts(self, provider: &Provider, model: &str) -> bool {
        if astra(model)
            && !provider
                .models
                .get(model)
                .is_some_and(|target| astra(target))
        {
            return false;
        }
        if native(provider) {
            // Codex is stateless and strips previous_response_id during compilation.
            return self != Self::Stored || provider.engine.as_ref() != "codex";
        }
        self == Self::ChatAudio
            && matches!(
                provider.engine.as_ref(),
                "gemini"
                    | "vertex"
                    | "vertex-gemini"
                    | "gpt"
                    | "openrouter"
                    | "azure"
                    | "azure-databricks"
            )
            && !crate::providers::stream_mode::responses_wire(&provider.engine, &provider.base_url)
    }
}

/// Chat user audio can carry inline WAV or MP3, never a remote URL or file ID.
/// Borrow the base64 until the chosen adapter actually needs a Chat request.
pub(crate) fn chat_audio(part: &Value) -> Option<(&str, &str)> {
    if !part["file_id"].is_null() {
        return None;
    }
    let (data, format) = if let Some(url) = part["audio_url"].as_str() {
        let (header, data) = url.split_once(',')?;
        if header.len() > 32 {
            return None;
        }
        let format = match header.to_ascii_lowercase().as_str() {
            "data:audio/wav;base64" | "data:audio/x-wav;base64" => "wav",
            "data:audio/mpeg;base64" | "data:audio/mp3;base64" => "mp3",
            _ => return None,
        };
        (data, format)
    } else {
        let input = part.get("input_audio").unwrap_or(part);
        (input["data"].as_str()?, input["format"].as_str()?)
    };
    (!data.trim().is_empty() && matches!(format, "wav" | "mp3")).then_some((data, format))
}
