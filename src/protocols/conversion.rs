use crate::config::snapshot::Provider;
use crate::protocols::content::content_text;
use crate::protocols::provider_stream;
use crate::runtime::clock::{unix_nanos, unix_seconds};
use axum::body::Body;
use axum::http::{HeaderValue, Response};
use serde_json::{json, Map, Value};
use url::Url;

pub(crate) fn responses_to_chat_request(
    input: &Value,
    original_model: &str,
) -> Result<Value, String> {
    responses_to_chat_request_inner(input, original_model, false)
}

// Only the Gemini adapter needs adjacent Responses calls grouped into one
// model turn. Do not change the Chat/Claude/GPT conversion contract globally.
pub(crate) fn responses_to_gemini_chat_request(
    input: &Value,
    original_model: &str,
) -> Result<Value, String> {
    responses_to_chat_request_inner(input, original_model, true)
}

// These desktop sideband outputs have no corresponding model tool call and
// cannot be represented as Chat tool messages. Match only known notifications;
// do not hide missing IDs in ordinary tool history.
pub(crate) fn is_codex_companion_notification(item: &Value) -> bool {
    item["type"] == "function_call_output"
        && item.get("call_id").is_none()
        && item["internal_chat_message_metadata_passthrough"].is_object()
        && match (item["namespace"].as_str(), item["name"].as_str()) {
            (Some("agent"), Some(name)) => {
                name == "browser_tabs" || name.starts_with("codex_apps_")
            }
            (Some("codex_app"), Some("create_thread")) => true,
            _ => false,
        }
}

fn responses_to_chat_request_inner(
    input: &Value,
    original_model: &str,
    gemini: bool,
) -> Result<Value, String> {
    let root = input
        .as_object()
        .ok_or_else(|| "responses request body must be an object".to_owned())?;
    use crate::protocols::responses::media::Media;
    if matches!(Media::classify(input), Media::Native | Media::Stored) {
        return Err("This media requires a native Responses route".into());
    }
    let mut messages = Vec::new();
    if let Some(instructions) = root
        .get("instructions")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
    {
        messages.push(json!({"role":"system","content":instructions}));
    }
    match root.get("input") {
        Some(Value::String(text)) => messages.push(json!({"role":"user","content":text})),
        Some(Value::Array(items)) => {
            let mut previous_call = false;
            let mut merging_interleaved_commentary = false;
            for item in items {
                let item_type = item.get("type").and_then(Value::as_str);
                if is_codex_companion_notification(item) {
                    continue;
                }
                match item_type {
                    Some("reasoning") if gemini => continue,
                    Some("function_call") => {
                        let mut call = json!({
                            "id":item.get("call_id").or_else(|| item.get("id")).cloned().unwrap_or(Value::Null),
                            "type":"function",
                            "function":{
                                "name":item.get("name").cloned().unwrap_or(Value::Null),
                                "arguments":item.get("arguments").cloned().unwrap_or_else(|| Value::String("{}".into())),
                            }
                        });
                        if gemini {
                            for key in ["extra_content", "thoughtSignature", "thought_signature"] {
                                if let Some(value) = item.get(key) { call[key] = value.clone(); }
                            }
                        }
                        if previous_call && (gemini || merging_interleaved_commentary) {
                            messages.last_mut().unwrap()["tool_calls"].as_array_mut().unwrap().push(call);
                        } else {
                            messages.push(json!({"role":"assistant","content":null,"tool_calls":[call]}));
                        }
                    }
                    Some("function_call_output") => messages.push(json!({
                        "role":"tool",
                        "tool_call_id":item.get("call_id").cloned().unwrap_or(Value::Null),
                        "content":item.get("output").cloned().unwrap_or_else(|| Value::String(String::new())),
                    })),
                    Some("message") | None if item.get("role").is_some() => {
                        let role = item.get("role").and_then(Value::as_str).unwrap_or("user");
                        let content = responses_input_to_chat_content(item.get("content"));
                        if previous_call && role == "assistant" {
                            // The translated wire can have text between calls in
                            // a parallel batch. Chat/Gemini need the call batch
                            // adjacent to its results, so replay the text with it.
                            // This includes whitespace-only chunks (no phase)
                            // and a provider-supplied phase, if present.
                            let assistant = messages.last_mut().expect("preceding tool call");
                            append_chat_content(&mut assistant["content"], content);
                            merging_interleaved_commentary = true;
                            continue;
                        }
                        messages.push(json!({
                            "role":role,
                            "content":content,
                        }));
                    }
                    _ => {}
                }
                previous_call = item_type == Some("function_call");
                if !previous_call {
                    merging_interleaved_commentary = false;
                }
            }
        }
        Some(value) if !value.is_null() => {
            messages.push(json!({"role":"user","content":value.clone()}));
        }
        _ => {}
    }
    if messages.is_empty() {
        return Err("responses request requires input".into());
    }

    let mut output = Map::new();
    output.insert("model".into(), Value::String(original_model.to_owned()));
    output.insert("messages".into(), Value::Array(messages));
    output.insert(
        "stream".into(),
        Value::Bool(root.get("stream").and_then(Value::as_bool).unwrap_or(false)),
    );
    if let Some(value) = root.get("max_output_tokens") {
        output.insert("max_tokens".into(), value.clone());
    }
    for name in [
        "temperature",
        "top_p",
        "parallel_tool_calls",
        "service_tier",
        "reasoning",
        "reasoning_effort",
        "modalities",
        "audio",
        "metadata",
        "user",
    ] {
        if let Some(value) = root.get(name) {
            output.insert(name.into(), value.clone());
        }
    }
    if let Some(format) = root.get("text").and_then(|text| text.get("format")) {
        output.insert(
            "response_format".into(),
            if format.get("type").and_then(Value::as_str) == Some("json_schema") {
                let mut schema = format.clone();
                schema
                    .as_object_mut()
                    .expect("format object")
                    .remove("type");
                json!({"type":"json_schema","json_schema":schema})
            } else {
                format.clone()
            },
        );
    }
    if let Some(tools) = root.get("tools").and_then(Value::as_array) {
        output.insert(
            "tools".into(),
            Value::Array(
                tools
                    .iter()
                    .filter_map(|tool| {
                        if tool.get("type").and_then(Value::as_str) != Some("function") {
                            return None;
                        }
                        let function = tool.get("function").unwrap_or(tool);
                        let mut definition = Map::new();
                        definition.insert(
                            "name".into(),
                            function.get("name").cloned().unwrap_or(Value::Null),
                        );
                        if let Some(value) = function.get("description") {
                            definition.insert("description".into(), value.clone());
                        }
                        definition.insert(
                            "parameters".into(),
                            function
                                .get("parameters")
                                .cloned()
                                .unwrap_or_else(|| json!({"type":"object","properties":{}})),
                        );
                        if let Some(value) = function.get("strict") {
                            definition.insert("strict".into(), value.clone());
                        }
                        Some(json!({"type":"function","function":definition}))
                    })
                    .collect(),
            ),
        );
    }
    if let Some(choice) = root.get("tool_choice") {
        let choice = if choice.get("type").and_then(Value::as_str) == Some("function") {
            json!({
                "type":"function",
                "function":{"name":choice.get("name").cloned().unwrap_or(Value::Null)}
            })
        } else {
            choice.clone()
        };
        output.insert("tool_choice".into(), choice);
    }
    Ok(Value::Object(output))
}

fn append_chat_content(target: &mut Value, incoming: Value) {
    if target.is_null() {
        *target = incoming;
    } else if let (Some(current), Some(next)) = (target.as_str(), incoming.as_str()) {
        *target = json!(format!("{current}{next}"));
    } else {
        let to_parts = |value: Value| match value {
            Value::Array(parts) => parts,
            Value::String(text) => vec![json!({"type":"text","text":text})],
            _ => Vec::new(),
        };
        let mut parts = to_parts(target.take());
        parts.extend(to_parts(incoming));
        *target = Value::Array(parts);
    }
}

pub(crate) fn responses_input_to_chat_content(content: Option<&Value>) -> Value {
    let Some(content) = content else {
        return Value::String(String::new());
    };
    if let Some(text) = content.as_str() {
        return Value::String(text.to_owned());
    }
    Value::Array(
        content
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|part| match part.get("type").and_then(Value::as_str) {
                Some("input_text" | "output_text" | "text") => Some(json!({
                    "type":"text",
                    "text":part.get("text").cloned().unwrap_or_else(|| Value::String(String::new())),
                })),
                Some("input_image") => Some(json!({
                    "type":"image_url",
                    "image_url":{"url":part.get("image_url").cloned().unwrap_or(Value::Null)},
                })),
                Some("input_audio") => crate::protocols::responses::media::chat_audio(part).map(|(data, format)| json!({
                    "type":"input_audio", "input_audio": {"data": data, "format": format}
                })),
                _ => None,
            })
            .collect(),
    )
}

pub(crate) fn chat_to_responses(input: &Value, original_model: &str) -> Result<Value, String> {
    let root = input
        .as_object()
        .ok_or_else(|| "chat request body must be an object".to_owned())?;
    let mut items = Vec::new();
    for message in root
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let Some(message) = message.as_object() else {
            continue;
        };
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user");
        if role == "tool" {
            // A scalar tool result stays a string. Only multipart results use
            // the Responses input block format, including images.
            let output = match message.get("content") {
                Some(content @ Value::Array(_)) => responses_content(content, role),
                Some(content) => content.clone(),
                None => Value::String(String::new()),
            };
            items.push(json!({
                "type":"function_call_output",
                "call_id": message.get("tool_call_id").cloned().unwrap_or(Value::Null),
                "output": output,
            }));
            continue;
        }
        if let Some(content) = message
            .get("content")
            .filter(|_| !is_empty_assistant_tool_placeholder(message))
        {
            items.push(json!({"role":role,"content":responses_content(content, role)}));
        }
        for tool in message
            .get("tool_calls")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            items.push(json!({
                "type":"function_call",
                "call_id":tool.get("id").cloned().unwrap_or(Value::Null),
                "name":tool.pointer("/function/name").cloned().unwrap_or(Value::Null),
                "arguments":tool.pointer("/function/arguments").cloned().unwrap_or(Value::String("{}".into())),
            }));
        }
    }
    let mut output = Map::new();
    output.insert("model".into(), Value::String(original_model.to_owned()));
    output.insert("input".into(), Value::Array(items));
    output.insert("stream".into(), Value::Bool(false));
    output.insert("store".into(), Value::Bool(false));
    if let Some(max_tokens) = root
        .get("max_completion_tokens")
        .or_else(|| root.get("max_tokens"))
    {
        output.insert("max_output_tokens".into(), max_tokens.clone());
    }
    if let Some(effort) = root.get("reasoning_effort") {
        output.insert("reasoning".into(), json!({"effort":effort}));
    }
    if let Some(format) = root.get("response_format") {
        let format = if format.get("type").and_then(Value::as_str) == Some("json_schema") {
            let mut schema = format
                .get("json_schema")
                .cloned()
                .unwrap_or_else(|| json!({}));
            schema["type"] = json!("json_schema");
            schema
        } else {
            format.clone()
        };
        output.insert("text".into(), json!({"format":format}));
    }
    for name in [
        "temperature",
        "top_p",
        "reasoning",
        "parallel_tool_calls",
        "service_tier",
    ] {
        if let Some(value) = root.get(name) {
            output.insert(name.into(), value.clone());
        }
    }
    if let Some(tools) = root.get("tools").and_then(Value::as_array) {
        output.insert(
            "tools".into(),
            Value::Array(
                tools
                    .iter()
                    .filter_map(|tool| {
                        let function = tool.get("function")?;
                        Some(json!({
                            "type":"function",
                            "name":function.get("name").cloned().unwrap_or(Value::Null),
                            "description":function.get("description").cloned().unwrap_or(Value::Null),
                            "parameters":function.get("parameters").cloned().unwrap_or_else(|| json!({"type":"object","properties":{}})),
                            "strict":function.get("strict").and_then(Value::as_bool).unwrap_or(false),
                        }))
                    })
                    .collect(),
            ),
        );
    }
    if let Some(choice) = root.get("tool_choice") {
        output.insert("tool_choice".into(), chat_tool_choice_to_responses(choice));
    }
    Ok(Value::Object(output))
}

// Responses function calls are independent Items. Do not manufacture a
// separate empty/null text message for an otherwise valid Chat tool-call turn.
// Standalone/whitespace text and malformed calls retain their existing validation.
fn is_empty_assistant_tool_placeholder(message: &Map<String, Value>) -> bool {
    message.get("role").and_then(Value::as_str) == Some("assistant")
        && message
            .get("content")
            .is_some_and(|content| content.is_null() || content.as_str() == Some(""))
        && message
            .get("tool_calls")
            .and_then(Value::as_array)
            .is_some_and(|calls| {
                !calls.is_empty()
                    && calls.iter().all(|call| {
                        call.get("type").and_then(Value::as_str) == Some("function")
                            && call
                                .get("id")
                                .and_then(Value::as_str)
                                .is_some_and(|id| !id.trim().is_empty())
                            && call
                                .pointer("/function/name")
                                .and_then(Value::as_str)
                                .is_some_and(|name| !name.trim().is_empty())
                            && call
                                .pointer("/function/arguments")
                                .and_then(Value::as_str)
                                .and_then(|args| serde_json::from_str::<Value>(args).ok())
                                .is_some_and(|args| args.is_object())
                    })
            })
}

pub(crate) fn chat_tool_choice_to_responses(choice: &Value) -> Value {
    let Some(root) = choice.as_object() else {
        return choice.clone();
    };
    match root.get("type").and_then(Value::as_str) {
        Some("function") => json!({
            "type":"function",
            "name":choice
                .pointer("/function/name")
                .or_else(|| choice.get("name"))
                .cloned()
                .unwrap_or(Value::Null),
        }),
        Some("allowed_tools") => {
            let allowed = root
                .get("allowed_tools")
                .and_then(Value::as_object)
                .unwrap_or(root);
            let tools = allowed
                .get("tools")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .map(|tool| {
                    if tool.get("type").and_then(Value::as_str) == Some("function") {
                        json!({
                            "type":"function",
                            "name":tool
                                .pointer("/function/name")
                                .or_else(|| tool.get("name"))
                                .cloned()
                                .unwrap_or(Value::Null),
                        })
                    } else {
                        tool.clone()
                    }
                })
                .collect::<Vec<_>>();
            json!({
                "type":"allowed_tools",
                "mode":allowed.get("mode").cloned().unwrap_or_else(|| Value::String("auto".into())),
                "tools":tools,
            })
        }
        _ => choice.clone(),
    }
}

pub(crate) fn responses_content(content: &Value, role: &str) -> Value {
    if let Some(text) = content.as_str() {
        return Value::Array(vec![json!({
            "type": if role == "assistant" { "output_text" } else { "input_text" },
            "text": text,
        })]);
    }
    let mut parts = Vec::new();
    for item in content.as_array().into_iter().flatten() {
        match item.get("type").and_then(Value::as_str) {
            Some("text") => parts.push(json!({
                "type": if role == "assistant" { "output_text" } else { "input_text" },
                "text": item.get("text").cloned().unwrap_or(Value::String(String::new())),
            })),
            Some("image_url") => {
                let image = &item["image_url"];
                let Some(url) = image["url"].as_str().or_else(|| image.as_str()) else {
                    parts.push(item.clone());
                    continue;
                };
                let mut part = json!({"type":"input_image","image_url":url});
                if let Some(detail) = image.get("detail").or_else(|| item.get("detail")) {
                    part["detail"] = detail.clone();
                }
                parts.push(part);
            }
            _ => parts.push(item.clone()),
        }
    }
    Value::Array(parts)
}

pub(crate) fn chat_to_cohere(input: &Value, original_model: &str) -> Result<Value, String> {
    let root = input
        .as_object()
        .ok_or_else(|| "chat request body must be an object".to_owned())?;
    let mut messages = Vec::new();
    for message in root
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let role = match message
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
        {
            "assistant" => "CHATBOT",
            "system" => "SYSTEM",
            _ => "USER",
        };
        if let Some(text) = content_text(message.get("content")) {
            messages.push(json!({"role":role,"message":text}));
        }
    }
    let last = messages
        .pop()
        .ok_or_else(|| "Cohere chat request requires at least one message".to_owned())?;
    let mut output = json!({
        "model":original_model,
        "message":last.get("message").cloned().unwrap_or(Value::String(String::new())),
    });
    if !messages.is_empty() {
        output
            .as_object_mut()
            .expect("Cohere payload object")
            .insert("chat_history".into(), Value::Array(messages));
    }
    Ok(output)
}

pub(crate) fn chat_to_doubao_translation(
    input: &Value,
    original_model: &str,
    request_model: &str,
    provider: &Provider,
) -> Result<Value, String> {
    let root = input
        .as_object()
        .ok_or_else(|| "chat request body must be an object".to_owned())?;
    let user_text = root
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .rev()
        .filter_map(Value::as_object)
        .find(|message| message.get("role").and_then(Value::as_str) == Some("user"))
        .and_then(|message| message.get("content"))
        .map(extract_translation_text)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| "No user message".to_owned())?;
    let translation_overrides = provider
        .preferences
        .get("post_body_parameter_overrides")
        .and_then(Value::as_object)
        .and_then(|overrides| overrides.get(request_model))
        .and_then(Value::as_object)
        .and_then(|overrides| overrides.get("translation_options"))
        .and_then(Value::as_object);
    let mut options = Map::from_iter([("target_language".into(), Value::String("zh".into()))]);
    if let Some(overrides) = translation_overrides {
        for key in ["source_language", "target_language"] {
            if let Some(value) = overrides
                .get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
            {
                options.insert(key.into(), Value::String(value.to_owned()));
            }
        }
    }
    let mut output = json!({
        "model":original_model,
        "input":[{
            "role":"user",
            "content":[{
                "type":"input_text",
                "text":user_text,
                "translation_options":options,
            }],
        }],
    });
    if root.get("stream").and_then(Value::as_bool) == Some(true) {
        output["stream"] = Value::Bool(true);
    }
    Ok(output)
}

pub(crate) fn extract_translation_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(items) => items
            .iter()
            .map(extract_translation_text)
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Object(item) => ["text", "content", "input"]
            .into_iter()
            .find_map(|key| item.get(key).map(extract_translation_text))
            .unwrap_or_default(),
        _ => String::new(),
    }
}

pub(crate) fn openai_tts_to_minimax(input: &Value, original_model: &str) -> Result<Value, String> {
    let root = input
        .as_object()
        .ok_or_else(|| "text-to-speech request body must be an object".to_owned())?;
    let text = root
        .get("input")
        .cloned()
        .ok_or_else(|| "text-to-speech input is required".to_owned())?;
    let voice = root
        .get("voice")
        .cloned()
        .ok_or_else(|| "text-to-speech voice is required".to_owned())?;
    let mut output = Map::from_iter([
        ("model".into(), Value::String(original_model.to_owned())),
        ("text".into(), text),
        ("voice_setting".into(), json!({"voice_id":voice})),
    ]);
    for key in ["response_format", "speed", "stream"] {
        if let Some(value) = root.get(key) {
            output.insert(key.into(), value.clone());
        }
    }
    Ok(Value::Object(output))
}

pub(crate) fn normalize_jina_embedding(
    input: &mut Value,
    original_model: &str,
) -> Result<(), String> {
    let root = input
        .as_object_mut()
        .ok_or_else(|| "embedding request body must be an object".to_owned())?;
    root.insert("model".into(), Value::String(original_model.to_owned()));
    if let Some(format) = root.remove("encoding_format") {
        root.insert("embedding_type".into(), format);
    }
    Ok(())
}

pub(crate) fn chat_to_cloudflare(input: &Value, include_history: bool) -> Result<Value, String> {
    let root = input
        .as_object()
        .ok_or_else(|| "chat request body must be an object".to_owned())?;
    let messages = root
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| "Cloudflare chat request requires a text message".to_owned())?;
    let prompt = if include_history {
        // The Cloudflare prompt-only adapter otherwise keeps just the latest
        // turn, dropping both the summary instruction and restored history.
        messages
            .iter()
            .filter_map(|message| {
                let role = message["role"].as_str().unwrap_or("user");
                content_text(message.get("content")).map(|text| format!("[{role}]\n{text}"))
            })
            .collect::<Vec<_>>()
            .join("\n\n")
    } else {
        messages
            .last()
            .and_then(|message| content_text(message.get("content")))
            .ok_or_else(|| "Cloudflare chat request requires a text message".to_owned())?
    };
    let mut output = json!({"prompt":prompt});
    if let Some(root) = output.as_object_mut() {
        for name in ["temperature", "top_p", "max_tokens", "seed"] {
            if let Some(value) = input.get(name) {
                root.insert(name.into(), value.clone());
            }
        }
    }
    Ok(output)
}

pub(crate) fn responses_refusal(value: &Value) -> Option<&str> {
    value["output"]
        .as_array()?
        .iter()
        .filter(|item| item["type"] == "message")
        .flat_map(|item| item["content"].as_array().into_iter().flatten())
        .filter(|part| part["type"] == "refusal")
        .filter_map(|part| part["refusal"].as_str())
        .find(|text| !text.trim().is_empty())
}

// Use the same inline image representation as the Gemini Chat adapter.
// Never copy arbitrary MIME strings or Markdown from a result field.
pub(crate) fn response_image(item: &Value) -> Option<[&str; 3]> {
    if item["type"] != "image_generation_call"
        || !item["error"].is_null()
        || item["status"].as_str().is_some_and(|s| s != "completed")
    {
        return None;
    }
    let data = item["result"].as_str()?.trim();
    let unpadded = data.trim_end_matches('=');
    if unpadded.is_empty()
        || data.len() - unpadded.len() > 2
        || unpadded.len() % 4 == 1
        || (data.len() != unpadded.len() && data.len() % 4 != 0)
        || !unpadded
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/'))
    {
        return None;
    }
    let prefix = match item["output_format"].as_str() {
        Some("jpeg" | "jpg") => "\n![image](data:image/jpeg;base64,",
        Some("webp") => "\n![image](data:image/webp;base64,",
        Some("png") => "\n![image](data:image/png;base64,",
        _ if data.starts_with("/9j/") => "\n![image](data:image/jpeg;base64,",
        _ if data.starts_with("UklGR") => "\n![image](data:image/webp;base64,",
        _ => "\n![image](data:image/png;base64,",
    };
    Some([prefix, data, ")"])
}

pub(crate) fn responses_to_chat(value: &Value, model: &str) -> Value {
    let mut text = String::new();
    let mut tool_calls = Vec::new();
    for item in value
        .get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        match item.get("type").and_then(Value::as_str) {
            Some("message") => {
                for content in item
                    .get("content")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    if let Some(delta) = content
                        .get("text")
                        .or_else(|| content.get("output_text"))
                        .and_then(Value::as_str)
                    {
                        text.push_str(delta);
                    }
                }
            }
            Some("image_generation_call") => {
                if let Some(parts) = response_image(item) {
                    text.extend(parts);
                }
            }
            Some("function_call") => tool_calls.push(json!({
                "id":item.get("call_id").or_else(|| item.get("id")).cloned().unwrap_or(Value::Null),
                "type":"function",
                "function":{"name":item.get("name").cloned().unwrap_or(Value::Null),"arguments":item.get("arguments").cloned().unwrap_or(Value::String("{}".into()))},
            })),
            _ => {}
        }
    }
    let has_tool_calls = !tool_calls.is_empty();
    let content = if text.is_empty() && has_tool_calls {
        Value::Null
    } else {
        Value::String(text)
    };
    let mut message = json!({"role":"assistant","content":content});
    if let Some(refusal) = responses_refusal(value) {
        message["refusal"] = json!(refusal);
    }
    if has_tool_calls {
        message
            .as_object_mut()
            .expect("chat message")
            .insert("tool_calls".into(), Value::Array(tool_calls));
    }
    let finish = if value["status"] == "incomplete" {
        match value["incomplete_details"]["reason"].as_str() {
            Some("max_output_tokens") => "length",
            Some("content_filter") => "content_filter",
            _ => {
                if has_tool_calls {
                    "tool_calls"
                } else {
                    "stop"
                }
            }
        }
    } else if has_tool_calls {
        "tool_calls"
    } else {
        "stop"
    };
    json!({
        "id":value.get("id").cloned().unwrap_or_else(|| Value::String(format!("chatcmpl-{}", unix_seconds()))),
        "object":"chat.completion",
        "created":unix_seconds(),
        "model":model,
        "choices":[{"index":0,"message":message,"finish_reason":finish}],
        "usage":provider_stream::responses_usage_to_chat(value.get("usage")),
    })
}

pub(crate) fn cohere_to_chat(value: &Value, model: &str) -> Value {
    let prompt_tokens = value
        .pointer("/meta/billed_units/input_tokens")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let completion_tokens = value
        .pointer("/meta/billed_units/output_tokens")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    json!({
        "id":value.get("generation_id").cloned().unwrap_or_else(|| Value::String(format!("chatcmpl-{}",unix_seconds()))),
        "object":"chat.completion",
        "created":unix_seconds(),
        "model":model,
        "choices":[{"index":0,"message":{"role":"assistant","content":value.get("text").cloned().unwrap_or(Value::String(String::new()))},"finish_reason":"stop"}],
        "usage":{"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens,"total_tokens":prompt_tokens + completion_tokens},
    })
}

pub(crate) fn cloudflare_to_chat(value: &Value, model: &str) -> Value {
    let text = value
        .pointer("/result/response")
        .or_else(|| value.get("response"))
        .cloned()
        .unwrap_or(Value::String(String::new()));
    json!({
        "id":format!("chatcmpl-{}",unix_seconds()),
        "object":"chat.completion",
        "created":unix_seconds(),
        "model":model,
        "choices":[{"index":0,"message":{"role":"assistant","content":text},"finish_reason":"stop"}],
        "usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0},
    })
}

// Only classify text the upstream actually sent. A completed request that
// hands off to tools is not the end of an agent turn.
pub(crate) fn assistant_phase<'a>(
    text: &str,
    supplied: Option<&'a str>,
    continues: bool,
    clean_finish: bool,
) -> Option<&'a str> {
    supplied.filter(|phase| !phase.is_empty()).or_else(|| {
        if text.trim().is_empty() {
            None
        } else if continues {
            Some("commentary")
        } else {
            clean_finish.then_some("final_answer")
        }
    })
}

pub(crate) fn translated_responses_usage(
    input_tokens: i64,
    output_tokens: i64,
    chat_usage: Option<&Value>,
) -> Value {
    let total_tokens = chat_usage
        .and_then(|usage| usage["total_tokens"].as_i64())
        .unwrap_or_else(|| input_tokens.saturating_add(output_tokens));
    let mut usage = json!({
        "input_tokens":input_tokens,
        "output_tokens":output_tokens,
        "total_tokens":total_tokens,
    });
    if let Some(chat_usage) = chat_usage {
        for (source, target, required_count) in [
            (
                "prompt_tokens_details",
                "input_tokens_details",
                "cached_tokens",
            ),
            (
                "completion_tokens_details",
                "output_tokens_details",
                "reasoning_tokens",
            ),
        ] {
            if let Some(mut details) = chat_usage[source]
                .as_object()
                .filter(|d| !d.is_empty())
                .cloned()
            {
                // Codex accepts absent detail objects, but requires these
                // counters inside present objects. Keep other reported details.
                if details
                    .get(required_count)
                    .and_then(Value::as_i64)
                    .is_none()
                {
                    details.insert(required_count.into(), json!(0));
                }
                usage[target] = Value::Object(details);
            }
        }
        if let Some(receipt) = chat_usage.get("oaix_settlement_receipt") {
            usage["oaix_settlement_receipt"] = receipt.clone();
        }
    }
    usage
}

pub(crate) fn chat_to_responses_response(
    value: &Value,
    model: &str,
    tool_text_offsets: &[usize],
) -> Value {
    let choice = &value["choices"][0];
    let message = &choice["message"];
    let finish = choice["finish_reason"].as_str();
    let unique = unix_nanos();
    let incomplete = matches!(finish, Some("length" | "content_filter"));
    let handing_off = matches!(finish, Some("tool_calls" | "function_call"));
    let mut output = Vec::new();
    let text = message
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if let Some(reasoning) = message
        .get("reasoning_content")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
    {
        output.push(json!({
            "id":format!("rs_{unique:x}"),
            "type":"reasoning",
            "summary":[{"type":"summary_text","text":reasoning}],
        }));
    }
    let push_message = |output: &mut Vec<Value>, text: &str, continues| {
        let mut item = json!({
            "id":format!("msg_{unique:x}_{}", output.len()),
            "type":"message",
            "status":"completed",
            "role":"assistant",
            "content":[{"type":"output_text","text":text,"annotations":[]}],
        });
        if let Some(phase) = assistant_phase(
            text,
            message["phase"].as_str(),
            continues,
            finish.is_some() && !incomplete,
        ) {
            item["phase"] = json!(phase);
        }
        output.push(item);
    };
    let mut text_start = 0;
    for (index, tool) in message
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        // Gemini returns ordered parts. A Chat response only has one content
        // field, which conventionally precedes its tool calls.
        let text_end = tool_text_offsets.get(index).copied().unwrap_or(text.len());
        if text_end > text_start {
            push_message(&mut output, &text[text_start..text_end], true);
            text_start = text_end;
        }
        output.push(json!({
            "id":tool.get("id").cloned().unwrap_or_else(|| Value::String(format!("fc_{unique:x}_{index}"))),
            "type":"function_call",
            "status":"completed",
            "call_id":tool.get("id").cloned().unwrap_or_else(|| Value::String(format!("call_{unique:x}_{index}"))),
            "name":tool.pointer("/function/name").cloned().unwrap_or(Value::Null),
            "arguments":tool.pointer("/function/arguments").cloned().unwrap_or_else(|| Value::String("{}".into())),
        }));
    }
    if text_start < text.len() || (text.is_empty() && message.get("tool_calls").is_none()) {
        push_message(&mut output, &text[text_start..], handing_off);
    }
    let chat_usage = value.get("usage");
    let input_tokens = chat_usage
        .and_then(|usage| usage.get("prompt_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let output_tokens = chat_usage
        .and_then(|usage| usage.get("completion_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let mut response = json!({
        "id":format!("resp_{unique:x}"),
        "object":"response",
        "created_at":unix_seconds(),
        "status":"completed",
        "model":model,
        "output":output,
        "output_text":text,
        "usage":translated_responses_usage(input_tokens, output_tokens, chat_usage),
        "error":Value::Null,
        "incomplete_details":Value::Null,
    });
    if let Some(reason @ ("length" | "content_filter")) = finish {
        response["status"] = json!("incomplete");
        response["incomplete_details"] = json!({"reason":if reason == "length" { "max_output_tokens" } else { "content_filter" }});
    }
    response
}

pub(crate) fn normalize_search_response(url: &str, value: &Value) -> Value {
    let host = Url::parse(url)
        .ok()
        .and_then(|url| url.host_str().map(str::to_ascii_lowercase))
        .unwrap_or_default();
    if value.is_object() && (host.ends_with("tavily.com") || value.get("results").is_some()) {
        let data = value
            .get("results")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|item| {
                let item = item.as_object()?;
                let mut normalized = item.clone();
                let content = item
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let description = if content.chars().count() > 240 {
                    format!("{}...", content.chars().take(237).collect::<String>())
                } else {
                    content.to_owned()
                };
                normalized.insert(
                    "title".into(),
                    item.get("title")
                        .cloned()
                        .unwrap_or_else(|| Value::String(String::new())),
                );
                normalized.insert(
                    "url".into(),
                    item.get("url")
                        .cloned()
                        .unwrap_or_else(|| Value::String(String::new())),
                );
                normalized.insert("description".into(), Value::String(description));
                normalized.insert("content".into(), Value::String(content.to_owned()));
                for name in ["usage", "score", "raw_content"] {
                    normalized.entry(name).or_insert(Value::Null);
                }
                Some(Value::Object(normalized))
            })
            .collect::<Vec<_>>();
        let mut meta = Map::new();
        meta.insert("provider".into(), Value::String("tavily".into()));
        if let Some(root) = value.as_object() {
            for (name, value) in root {
                if name != "results" {
                    meta.insert(name.clone(), value.clone());
                }
            }
        }
        return json!({"code":200,"status":20000,"data":data,"meta":meta});
    }
    if let Some(root) = value.as_object().filter(|root| root.contains_key("data")) {
        let mut output = root.clone();
        output.entry("code").or_insert(json!(200));
        output.entry("status").or_insert(json!(20000));
        let mut meta = output
            .remove("meta")
            .and_then(|value| value.as_object().cloned())
            .unwrap_or_default();
        meta.entry("provider")
            .or_insert_with(|| Value::String("jina".into()));
        output.insert("meta".into(), Value::Object(meta));
        let data = output
            .remove("data")
            .and_then(|value| value.as_array().cloned())
            .unwrap_or_default()
            .into_iter()
            .filter_map(|item| {
                let mut item = item.as_object()?.clone();
                for name in ["title", "url", "description", "content"] {
                    item.entry(name)
                        .or_insert_with(|| Value::String(String::new()));
                }
                for name in ["usage", "score", "raw_content"] {
                    item.entry(name).or_insert(Value::Null);
                }
                Some(Value::Object(item))
            })
            .collect();
        output.insert("data".into(), Value::Array(data));
        return Value::Object(output);
    }
    json!({
        "code":200,
        "status":20000,
        "data":[],
        "meta":{"provider":"unknown","raw":value},
    })
}

pub(crate) fn synthetic_chat_stream(value: Value) -> Response<Body> {
    let choices: Vec<_> = value["choices"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .map(|(index, choice)| {
            let mut delta = choice["message"].clone();
            if let Some(calls) = delta["tool_calls"].as_array_mut() {
                for (index, call) in calls.iter_mut().enumerate() {
                    if let Some(call) = call.as_object_mut() {
                        call.entry("index").or_insert(json!(index));
                    }
                }
            }
            json!({
                "index": choice.get("index").cloned().unwrap_or(json!(index)),
                "delta": delta,
                "finish_reason": choice["finish_reason"]
            })
        })
        .collect();
    let chunk = json!({
        "id":value.get("id").cloned().unwrap_or_else(|| Value::String(format!("chatcmpl-{}",unix_seconds()))),
        "object":"chat.completion.chunk",
        "created":value.get("created").cloned().unwrap_or_else(|| json!(unix_seconds())),
        "model":value.get("model").cloned().unwrap_or(Value::Null),
        "choices":choices,
        "usage":value.get("usage").cloned().unwrap_or(Value::Null),
    });
    let wire = format!("data: {}\n\ndata: [DONE]\n\n", chunk);
    let mut response = Response::new(Body::from(wire));
    response.headers_mut().insert(
        "content-type",
        HeaderValue::from_static("text/event-stream"),
    );
    response
}

pub(crate) fn synthetic_responses_stream(value: Value) -> Response<Body> {
    let mut created_response = value.clone();
    if let Some(root) = created_response.as_object_mut() {
        root.insert("status".into(), Value::String("in_progress".into()));
        root.insert("output".into(), Value::Array(Vec::new()));
        root.insert("output_text".into(), Value::String(String::new()));
    }
    let mut wire = String::new();
    let mut emit = |kind: &str, mut value: Value| {
        use std::fmt::Write;
        value["type"] = json!(kind);
        let _ = write!(wire, "event: {kind}\ndata: {value}\n\n");
    };
    emit("response.created", json!({"response":created_response}));
    if let Some(output) = value["output"].as_array() {
        // Codex consumes individual completed items, not just the terminal
        // array, even when the stream was synthesized from a buffered result.
        for (index, item) in output.iter().enumerate() {
            emit(
                "response.output_item.done",
                json!({"item":item,"output_index":index}),
            );
        }
    }
    let terminal = if value["status"] == "incomplete" {
        "response.incomplete"
    } else {
        "response.completed"
    };
    emit(terminal, json!({"response":value}));
    let mut response = Response::new(Body::from(wire));
    response.headers_mut().insert(
        "content-type",
        HeaderValue::from_static("text/event-stream"),
    );
    response
}
