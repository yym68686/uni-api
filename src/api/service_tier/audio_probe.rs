//! A fixed, synthetic clip, never user audio. A 200 alone cannot establish
//! support because compatibility proxies sometimes silently drop sound.
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};

fn clip() -> String {
    // Three separated 880 Hz beeps, mono PCM 16 kHz, 16 bits.
    let mut wav = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0".to_vec();
    wav.extend_from_slice(&16000u32.to_le_bytes());
    wav.extend_from_slice(&32000u32.to_le_bytes());
    wav.extend_from_slice(b"\x02\0\x10\0data");
    wav.extend_from_slice(&32000u32.to_le_bytes());
    for i in 0..16000 {
        let sample = if (800..15200).contains(&i) && (i - 800) % 4800 < 2400 {
            (12000.0 * (std::f64::consts::TAU * 880.0 * i as f64 / 16000.0).sin()) as i16
        } else {
            0
        };
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    let len = (wav.len() - 8) as u32;
    wav[4..8].copy_from_slice(&len.to_le_bytes());
    STANDARD.encode(wav)
}

pub(super) fn body(model: &str, chat: bool, stream: bool) -> Value {
    let prompt = "How many separate beeps are in the audio? Reply with one digit only.";
    let data = clip();
    if chat {
        json!({"model":model,"stream":false,"messages":[{"role":"user","content":[
            {"type":"text","text":prompt},{"type":"input_audio","input_audio":{"data":data,"format":"wav"}}
        ]}]})
    } else {
        json!({"model":model,"store":false,"stream":stream,"instructions":"Answer briefly.","input":[{"role":"user","content":[
            {"type":"input_text","text":prompt},{"type":"input_audio","audio_url":format!("data:audio/wav;base64,{data}")}
        ]}]})
    }
}

pub(super) fn completed(v: &Value, model: &str) -> (&'static str, Option<&'static str>) {
    let unknown = ("inconclusive", None);
    if v["model"] != model || !v["error"].is_null() || v["id"].as_str().is_none_or(str::is_empty) {
        return unknown;
    }
    let answer = if v["status"] == "completed" && v["output"].is_array() {
        v["output"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|item| item["type"] == "message")
            .flat_map(|item| item["content"].as_array().into_iter().flatten())
            .find(|part| part["type"] == "output_text")
            .and_then(|part| part["text"].as_str())
    } else if v["choices"][0]["finish_reason"] == "stop" {
        v["choices"][0]["message"]["content"].as_str()
    } else {
        return unknown;
    };
    if answer.is_some_and(|s| s.trim() == "3")
        || [
            "/usage/input_tokens_details/audio_tokens",
            "/usage/prompt_tokens_details/audio_tokens",
        ]
        .iter()
        .any(|p| v.pointer(p).and_then(Value::as_u64).is_some_and(|n| n > 0))
    {
        ("supported", Some("audio"))
    } else if answer.is_some_and(|s| !s.trim().is_empty()) {
        ("inconclusive", Some("completed"))
    } else {
        unknown
    }
}

pub(super) fn masked_invalid_request(value: &Value) -> bool {
    let err = value.get("error").unwrap_or(value);
    err["param"].is_null()
        && err["message"].as_str().is_some_and(|s| {
            matches!(
                s.trim().trim_end_matches('.').to_ascii_lowercase().as_str(),
                "bad request"
                    | "invalid request"
                    | "upstream invalid request"
                    | "invalid request body"
                    | "upstream_invalid_request"
            )
        })
}

#[test]
fn requires_audio_evidence() {
    let mut reply = json!({"id":"test","model":"m","choices":[{"finish_reason":"stop","message":{"content":"ok"}}]});
    assert_eq!(completed(&reply, "m").0, "inconclusive");
    reply["choices"][0]["message"]["content"] = json!("3");
    assert_eq!(completed(&reply, "m").0, "supported");
    assert_eq!(completed(&reply, "other").0, "inconclusive");
    let data = STANDARD.decode(clip()).unwrap();
    assert_eq!(data.len(), 32044);
    assert_eq!(&data[8..12], b"WAVE");
}
