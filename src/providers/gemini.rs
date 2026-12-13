use crate::runtime::clock::unix_seconds;
use base64::engine::general_purpose::{STANDARD as BASE64, URL_SAFE_NO_PAD};
use base64::Engine;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Mutex, OnceLock};
use url::Url;

pub(crate) const MP4_DATA_URL_PREFIX: &str = "data:video/mp4;base64,";
const MAX_INLINE_MEDIA_BASE64_BYTES: usize = 16 * 1024 * 1024;
pub(crate) const MAX_INLINE_MP4_BYTES: usize = MAX_INLINE_MEDIA_BASE64_BYTES / 4 * 3;

pub(crate) fn uses_native_api(engine: &str) -> bool {
    let engine = engine.trim();
    ["gemini", "vertex", "vertex-gemini"]
        .iter()
        .any(|native| engine.eq_ignore_ascii_case(native))
}

pub(crate) fn is_mp4(bytes: &[u8]) -> bool {
    let Some(header) = bytes.get(..16) else {
        return false;
    };
    if &header[4..8] != b"ftyp" {
        return false;
    }
    let size = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    let Some(brands) = bytes
        .get(8..size as usize)
        .filter(|brands| brands.len() >= 8)
    else {
        return false;
    };
    let major_brand = &brands[..4];
    let mp4_brand = |brand: &[u8]| {
        matches!(
            brand,
            b"isom"
                | b"iso2"
                | b"iso3"
                | b"iso4"
                | b"iso5"
                | b"iso6"
                | b"iso7"
                | b"iso8"
                | b"iso9"
                | b"mp41"
                | b"mp42"
                | b"avc1"
                | b"dash"
                | b"M4V "
        )
    };
    mp4_brand(major_brand) || brands[8..].chunks_exact(4).any(mp4_brand)
}

pub(crate) struct ThoughtSignatureCache {
    pub(crate) values: HashMap<String, String>,
    pub(crate) order: VecDeque<String>,
    pub(crate) bytes: usize,
}

pub(crate) static GEMINI_THOUGHT_SIGNATURES: OnceLock<Mutex<ThoughtSignatureCache>> =
    OnceLock::new();

pub(crate) fn chat_to_gemini(
    input: &Value,
    original_model: &str,
    allow_continuation: bool,
) -> Result<Value, String> {
    let root = input
        .as_object()
        .ok_or_else(|| "chat request body must be an object".to_owned())?;
    let mut contents = Vec::new();
    let mut system_parts = Vec::new();
    let mut batch = super::gemini_tools::Batch::default();
    let messages = root
        .get("messages")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let append_continuation = allow_continuation && should_append_gemini_continuation(messages);
    for (message_index, message) in messages.iter().enumerate() {
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user");
        let field = format!("messages[{message_index}]");
        if role == "tool" {
            if let Some(content) = batch.result(message, &format!("{field}.tool_call_id"))? {
                contents.push(content);
            }
            continue;
        }
        if batch.pending() {
            if role == "developer"
                && message_index.checked_sub(1).is_some_and(|previous| {
                    tool_image_resize_notice(message)
                        .is_some_and(|notice| batch.annotate_result(&messages[previous], notice))
                })
            {
                continue;
            }
            return Err(super::gemini_tools::error(
                &field,
                "missing tool results before the next message",
            ));
        }
        let mut parts = gemini_message_parts(message)
            .map_err(|message| format!("gemini_part: {field}.content: {message}"))?;
        if role == "system" {
            system_parts.extend(parts);
        } else {
            if let Some(tools) = message.get("tool_calls").filter(|v| !v.is_null()) {
                let tools = tools.as_array().ok_or_else(|| {
                    super::gemini_tools::error(
                        &format!("{field}.tool_calls"),
                        "tool_calls must be an array",
                    )
                })?;
                if !tools.is_empty() && role != "assistant" {
                    return Err(super::gemini_tools::error(
                        &format!("{field}.tool_calls"),
                        "function calls require an assistant message",
                    ));
                }
                parts.extend(batch.start(tools, &format!("{field}.tool_calls"))?);
            }
            if !parts.is_empty() {
                contents.push(json!({
                    "role": if role == "assistant" { "model" } else { "user" },
                    "parts": parts,
                }));
            }
        }
    }
    if batch.pending() {
        return Err(super::gemini_tools::error(
            "messages",
            "missing tool results at the end of history",
        ));
    }
    if contents.is_empty() {
        contents.push(json!({"role":"user","parts":[{"text":"No messages"}]}));
    }
    // Some Gemini providers reject requests ending with a model turn. Keep the
    // converted assistant history intact, then explicitly ask Gemini to
    // continue only when the final assistant turn is ordinary text and every
    // preceding tool call has a matching result. Native Gemini requests do not
    // pass through this converter and remain unchanged.
    if append_continuation {
        contents.push(json!({"role":"user","parts":[{"text":"Continue."}]}));
    }
    let mut generation = Map::new();
    if let Some(value) = root.get("temperature") {
        generation.insert("temperature".into(), value.clone());
    }
    if let Some(value) = root.get("top_p") {
        generation.insert("topP".into(), value.clone());
    }
    // Use the provider/model default unless the caller specified a budget.
    // Responses' max_output_tokens is already mapped to max_tokens.
    if let Some(value) = root.get("max_tokens").filter(|value| !value.is_null()) {
        generation.insert("maxOutputTokens".into(), value.clone());
    }
    let mut output = json!({
        "contents": contents,
        "generationConfig": generation,
        "safetySettings": [
            {"category":"HARM_CATEGORY_HARASSMENT","threshold":"BLOCK_NONE"},
            {"category":"HARM_CATEGORY_HATE_SPEECH","threshold":"BLOCK_NONE"},
            {"category":"HARM_CATEGORY_SEXUALLY_EXPLICIT","threshold":"BLOCK_NONE"},
            {"category":"HARM_CATEGORY_DANGEROUS_CONTENT","threshold":"BLOCK_NONE"}
        ],
        "_uni_api_model": original_model,
    });
    output
        .as_object_mut()
        .expect("Gemini payload object")
        .remove("_uni_api_model");
    if !system_parts.is_empty() {
        output
            .as_object_mut()
            .expect("Gemini payload object")
            .insert("systemInstruction".into(), json!({"parts":system_parts}));
    }
    if let Some(tools) = root.get("tools").and_then(Value::as_array) {
        let declarations = tools
            .iter()
            .filter_map(|tool| {
                let mut function = tool.get("function")?.clone();
                if let Some(function) = function.as_object_mut() {
                    function.remove("strict");
                    if let Some(parameters) = function.get_mut("parameters") {
                        sanitize_gemini_schema(parameters);
                    }
                }
                Some(function)
            })
            .collect::<Vec<_>>();
        if !declarations.is_empty() {
            output
                .as_object_mut()
                .expect("Gemini payload object")
                .insert(
                    "tools".into(),
                    json!([{"functionDeclarations":declarations}]),
                );
        }
    }
    apply_gemini_request_controls(&mut output, root, original_model);
    Ok(output)
}

fn tool_image_resize_notice(message: &Value) -> Option<&str> {
    let content = message.get("content")?;
    let text = match content.as_array().map(Vec::as_slice) {
        Some([part]) if part["type"] == "text" => part["text"].as_str()?,
        _ => content.as_str()?,
    };
    let lines = text
        .strip_prefix("<image_resize_notice>\n")?
        .strip_suffix("\n</image_resize_notice>")?;
    fn image_size(value: &str) -> bool {
        value.split_once('x').is_some_and(|(width, height)| {
            width.parse::<u32>().is_ok() && height.parse::<u32>().is_ok()
        })
    }
    let valid_line = |line: &str| -> Option<bool> {
        let (image, size) = line
            .strip_prefix("Image ")?
            .split_once(" in the preceding tool output was resized from ")?;
        let (index, count) = image.split_once(" of ")?;
        let (original, resized) = size.strip_suffix(" pixels.")?.split_once(" to ")?;
        Some(
            (1..=count.parse::<u32>().ok()?).contains(&index.parse().ok()?)
                && image_size(original)
                && image_size(resized),
        )
    };
    (!lines.is_empty() && lines.lines().all(|line| valid_line(line) == Some(true))).then_some(text)
}

// Responses conversion can omit unsupported items/parts. Never let such loss
// make an unsupported ending or tool history eligible for continuation.
pub(crate) fn responses_allow_gemini_continuation(input: &Value) -> bool {
    let Some(items) = input.get("input").and_then(Value::as_array) else {
        return false;
    };
    // These notifications are deliberately omitted by Responses-to-Chat and
    // do not change the last model turn or the validity of its tool history.
    let mut items = items
        .iter()
        .filter(|item| !crate::protocols::conversion::is_codex_companion_notification(item));
    let Some(last) = items.next_back() else {
        return false;
    };
    if !items.chain(std::iter::once(last)).all(|item| {
        match item.get("type").and_then(Value::as_str) {
            Some("message") | None => item.get("role").and_then(Value::as_str).is_some(),
            Some("function_call") => {
                ["call_id", "name"].iter().all(|key| {
                    item.get(*key)
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.trim().is_empty())
                }) && item
                    .get("arguments")
                    .and_then(Value::as_str)
                    .and_then(|s| serde_json::from_str::<Value>(s).ok())
                    .is_some_and(|v| v.is_object())
            }
            Some("function_call_output") => {
                item.get("call_id")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty())
                    && item.get("output").is_some_and(|v| !v.is_null())
            }
            _ => false,
        }
    }) {
        return false;
    }
    if last.get("role").and_then(Value::as_str) != Some("assistant")
        || !last.as_object().is_some_and(|o| {
            o.keys().all(|key| {
                matches!(
                    key.as_str(),
                    "type"
                        | "role"
                        | "content"
                        | "id"
                        | "status"
                        | "phase"
                        | "internal_chat_message_metadata_passthrough"
                )
            })
        })
        || last["phase"] == "commentary"
    {
        return false;
    }
    plain_text_content(last.get("content"), &["input_text", "output_text", "text"])
}

fn should_append_gemini_continuation(messages: &[Value]) -> bool {
    if !messages.last().is_some_and(is_plain_assistant_text_turn) {
        return false;
    }

    let mut pending = HashSet::new();
    let mut seen = HashSet::new();
    let mut receiving_results = false;
    for message in messages {
        if message.get("function_call").is_some_and(|v| !v.is_null()) {
            return false;
        }
        let calls = match message.get("tool_calls") {
            None | Some(Value::Null) => &[][..],
            Some(Value::Array(calls)) => calls.as_slice(),
            _ => return false,
        };
        match message.get("role").and_then(Value::as_str) {
            Some("assistant") if !calls.is_empty() => {
                // Responses serializes parallel calls as adjacent assistant
                // messages. Permit the batch until its first tool result.
                if !pending.is_empty() && receiving_results {
                    return false;
                }
                receiving_results = false;
                for call in calls {
                    let Some(id) = call.get("id").and_then(Value::as_str) else {
                        return false;
                    };
                    let valid_function = call.get("type").and_then(Value::as_str)
                        == Some("function")
                        && call
                            .pointer("/function/name")
                            .and_then(Value::as_str)
                            .is_some_and(|name| !name.trim().is_empty())
                        && call
                            .pointer("/function/arguments")
                            .and_then(Value::as_str)
                            .and_then(|args| serde_json::from_str::<Value>(args).ok())
                            .is_some_and(|args| args.is_object());
                    if id.trim().is_empty() || !valid_function || !seen.insert(id) {
                        return false;
                    }
                    pending.insert(id);
                }
            }
            Some("tool") if calls.is_empty() => {
                let Some(id) = message.get("tool_call_id").and_then(Value::as_str) else {
                    return false;
                };
                if !pending.remove(id) || message.get("content").is_none_or(Value::is_null) {
                    return false;
                }
                receiving_results = true;
            }
            Some("user" | "system" | "developer" | "assistant")
                if calls.is_empty() && pending.is_empty() => {}
            _ => return false,
        }
    }
    pending.is_empty()
}

fn is_plain_assistant_text_turn(message: &Value) -> bool {
    let Some(object) = message.as_object() else {
        return false;
    };
    if message.get("role").and_then(Value::as_str) != Some("assistant")
        || !object
            .keys()
            .all(|key| matches!(key.as_str(), "role" | "content" | "name" | "tool_calls"))
        || match message.get("tool_calls") {
            None | Some(Value::Null) => false,
            Some(Value::Array(calls)) => !calls.is_empty(),
            _ => true,
        }
    {
        return false;
    }
    plain_text_content(message.get("content"), &["text"])
}

fn plain_text_content(content: Option<&Value>, types: &[&str]) -> bool {
    match content {
        Some(Value::String(text)) => !text.trim().is_empty(),
        Some(Value::Array(parts)) => {
            !parts.is_empty()
                && parts.iter().all(|part| {
                    part.as_object().is_some_and(|o| o.len() == 2)
                        && part
                            .get("type")
                            .and_then(Value::as_str)
                            .is_some_and(|t| types.contains(&t))
                        && part.get("text").and_then(Value::as_str).is_some()
                })
                && parts.iter().any(|part| {
                    part.get("text")
                        .and_then(Value::as_str)
                        .is_some_and(|text| !text.trim().is_empty())
                })
        }
        _ => false,
    }
}

pub(crate) fn sanitize_gemini_schema(value: &mut Value) {
    let Some(object) = value.as_object_mut() else {
        return;
    };
    if object.get("$schema").is_some_and(Value::is_string) {
        object.remove("$schema");
    }
    // Gemini's typed Schema supports string enum values. Preserve malformed,
    // non-string and contradictory constraints for normal upstream validation.
    if object.get("type").and_then(Value::as_str) == Some("string") {
        if let Some(constant) = object.get("const").and_then(Value::as_str) {
            let compatible = match object.get("enum") {
                None => true,
                Some(Value::Array(items)) => {
                    items.iter().all(Value::is_string)
                        && items.iter().any(|v| v.as_str() == Some(constant))
                }
                _ => false,
            };
            if compatible {
                let constant = Value::String(constant.to_owned());
                object.remove("const");
                object.insert("enum".into(), Value::Array(vec![constant]));
            }
        }
    }
    object.remove("additionalProperties");
    if let Some(default) = object.remove("default") {
        let description = object
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or_default();
        object.insert(
            "description".into(),
            Value::String(format!("{description}\nDefault: {default}")),
        );
    }
    // Only descend through schema-bearing keywords. Property names and literal
    // values in enum/const/examples must never be treated as schema keywords.
    for key in [
        "properties",
        "patternProperties",
        "$defs",
        "definitions",
        "dependentSchemas",
        "dependencies",
    ] {
        if let Some(children) = object.get_mut(key).and_then(Value::as_object_mut) {
            for child in children.values_mut() {
                sanitize_gemini_schema(child);
            }
        }
    }
    for key in [
        "items",
        "additionalItems",
        "contains",
        "propertyNames",
        "not",
        "if",
        "then",
        "else",
        "unevaluatedItems",
        "unevaluatedProperties",
    ] {
        if let Some(child) = object.get_mut(key) {
            if key == "items" && child.is_array() {
                for item in child.as_array_mut().expect("tuple items") {
                    sanitize_gemini_schema(item);
                }
            } else {
                sanitize_gemini_schema(child);
            }
        }
    }
    for key in ["anyOf", "oneOf", "allOf", "prefixItems"] {
        if let Some(children) = object.get_mut(key).and_then(Value::as_array_mut) {
            for child in children {
                sanitize_gemini_schema(child);
            }
        }
    }
}

#[cfg(test)]
mod schema_tests {
    use super::sanitize_gemini_schema;
    use serde_json::json;

    #[test]
    fn normalizes_schema_nodes_without_editing_property_names_or_literal_data() {
        let literal = json!({"$schema":"literal", "const":"literal", "default":1,
            "additionalProperties":false, "properties":{"x":{"type":"string","const":"literal"}}});
        let mut schema = json!({"$schema":"https://json-schema.org/draft/2020-12/schema",
            "type":"object", "required":["$schema","const","default","additionalProperties"],
            "properties":{
                "$schema":{"type":"string","const":"dialect"},
                "const":{"type":"string","enum":["a","b"],"const":"a"},
                "default":{"type":"array","items":{"type":"string","const":"item"}},
                "additionalProperties":{"anyOf":[{"type":"string","const":"off"},{"type":"string","const":"worktree"}]},
                "args":{"description":"Arbitrary JSON"},
                "data":{"enum":[literal.clone()],"const":literal.clone(),"examples":[literal.clone()]}
            },
            "$defs":{"node":{"type":"string","const":"definition"}},
            "examples":[literal.clone()], "customAnnotation":literal.clone()});
        let literals = schema["properties"]["data"].clone();
        sanitize_gemini_schema(&mut schema);
        assert!(schema.get("$schema").is_none());
        assert_eq!(
            schema["properties"]["$schema"],
            json!({"type":"string","enum":["dialect"]})
        );
        assert_eq!(
            schema["properties"]["const"],
            json!({"type":"string","enum":["a"]})
        );
        assert_eq!(
            schema["properties"]["default"]["items"],
            json!({"type":"string","enum":["item"]})
        );
        assert_eq!(
            schema["properties"]["additionalProperties"]["anyOf"][1],
            json!({"type":"string","enum":["worktree"]})
        );
        assert_eq!(
            schema["properties"]["args"],
            json!({"description":"Arbitrary JSON"})
        );
        assert_eq!(schema["properties"]["data"], literals);
        assert_eq!(
            schema["$defs"]["node"],
            json!({"type":"string","enum":["definition"]})
        );
        assert_eq!(schema["examples"], json!([literal.clone()]));
        assert_eq!(schema["customAnnotation"], literal);
        assert_eq!(
            schema["required"],
            json!(["$schema", "const", "default", "additionalProperties"])
        );
        let once = schema.clone();
        sanitize_gemini_schema(&mut schema);
        assert_eq!(schema, once);
    }

    #[test]
    fn preserves_conflicting_malformed_and_non_string_constraints() {
        for mut schema in [
            json!({"type":"string","const":"a","enum":["b"]}),
            json!({"type":"string","const":"a","enum":[]}),
            json!({"type":"string","const":"a","enum":["a",1]}),
            json!({"type":"string","const":"a","enum":"a"}),
            json!({"type":"string","const":null}),
            json!({"type":"number","const":1}),
            json!({"type":"boolean","const":true}),
            json!({"type":["string","null"],"const":"a"}),
            json!({"const":"a"}),
            json!({"$schema":false}),
            json!([{"type":"string","const":"a"}]),
            json!(false),
        ] {
            let original = schema.clone();
            sanitize_gemini_schema(&mut schema);
            assert_eq!(schema, original);
        }
        let mut empty = json!({"type":"string","const":"","enum":["","other"],"minLength":1});
        sanitize_gemini_schema(&mut empty);
        assert_eq!(empty, json!({"type":"string","enum":[""],"minLength":1}));
    }

    #[test]
    fn visits_schema_applicators_and_keeps_existing_default_conversion() {
        let mut schema = json!({"type":"object", "additionalProperties":false,
            "default":{"const":"literal","additionalProperties":true},
            "description":"Parameters", "dependentRequired":{"default":["const"]}});
        let object = schema.as_object_mut().unwrap();
        for keyword in [
            "patternProperties",
            "definitions",
            "dependentSchemas",
            "dependencies",
        ] {
            object.insert(
                keyword.into(),
                json!({"const":{"type":"string","const":"map"}}),
            );
        }
        for keyword in [
            "items",
            "additionalItems",
            "contains",
            "propertyNames",
            "not",
            "if",
            "then",
            "else",
            "unevaluatedItems",
            "unevaluatedProperties",
        ] {
            object.insert(keyword.into(), json!({"type":"string","const":"single"}));
        }
        for keyword in ["anyOf", "oneOf", "allOf", "prefixItems"] {
            object.insert(keyword.into(), json!([{"type":"string","const":"array"}]));
        }
        sanitize_gemini_schema(&mut schema);
        assert!(schema.get("additionalProperties").is_none());
        assert!(schema.get("default").is_none());
        assert_eq!(
            schema["description"],
            "Parameters\nDefault: {\"additionalProperties\":true,\"const\":\"literal\"}"
        );
        assert_eq!(schema["dependentRequired"], json!({"default":["const"]}));
        for keyword in [
            "patternProperties",
            "definitions",
            "dependentSchemas",
            "dependencies",
        ] {
            assert_eq!(
                schema[keyword]["const"],
                json!({"type":"string","enum":["map"]})
            );
        }
        for keyword in [
            "items",
            "additionalItems",
            "contains",
            "propertyNames",
            "not",
            "if",
            "then",
            "else",
            "unevaluatedItems",
            "unevaluatedProperties",
        ] {
            assert_eq!(schema[keyword], json!({"type":"string","enum":["single"]}));
        }
        for keyword in ["anyOf", "oneOf", "allOf", "prefixItems"] {
            assert_eq!(schema[keyword], json!([{"type":"string","enum":["array"]}]));
        }
        let mut legacy = json!({"items":[{"type":"string","const":"tuple"}],"dependencies":{"x":["const","default"]}});
        sanitize_gemini_schema(&mut legacy);
        assert_eq!(
            legacy,
            json!({"items":[{"type":"string","enum":["tuple"]}],"dependencies":{"x":["const","default"]}})
        );
    }
}

// Empty Chat text alongside a real assistant tool call is a placeholder, not
// a Gemini data Part. Keep standalone/whitespace text, malformed inputs, native
// Gemini payloads and explicit wire overrides under their existing validation.
fn gemini_message_parts(message: &Value) -> Result<Vec<Value>, String> {
    let content = message.get("content").unwrap_or(&Value::Null);
    if content.as_str() != Some("")
        && !content
            .as_array()
            .is_some_and(|items| items.iter().any(empty_chat_text_part))
    {
        return gemini_parts(content);
    }
    let tool_turn = message.get("role").and_then(Value::as_str) == Some("assistant")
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
            });
    if tool_turn {
        if content.as_str() == Some("") {
            return Ok(Vec::new());
        }
        if let Some(items) = content.as_array() {
            let filtered = Value::Array(
                items
                    .iter()
                    .filter(|item| !empty_chat_text_part(item))
                    .cloned()
                    .collect(),
            );
            return gemini_parts(&filtered);
        }
    }
    gemini_parts(content)
}

fn empty_chat_text_part(item: &Value) -> bool {
    item.as_object().is_some_and(|object| object.len() == 2)
        && item.get("type").and_then(Value::as_str) == Some("text")
        && item.get("text").and_then(Value::as_str) == Some("")
}

pub(crate) fn gemini_parts(content: &Value) -> Result<Vec<Value>, String> {
    if let Some(text) = content.as_str() {
        return Ok(vec![json!({"text":text})]);
    }
    let mut parts = Vec::new();
    for (index, item) in content.as_array().into_iter().flatten().enumerate() {
        match item.get("type").and_then(Value::as_str) {
            Some("text") => parts.push(
                json!({"text":item.get("text").cloned().unwrap_or(Value::String(String::new()))}),
            ),
            Some("image_url") => {
                let url = item
                    .pointer("/image_url/url")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        format!("content[{index}].image_url.url must be a non-empty data URL")
                    })?;
                if let Some(part) = validated_data_url_part(url)
                    .map_err(|message| format!("content[{index}].image_url.url: {message}"))?
                {
                    parts.push(part);
                }
            }
            Some("input_audio") => {
                if let Some(part) = input_audio_part(item)? {
                    parts.push(part);
                }
            }
            _ => {}
        }
    }
    Ok(parts)
}

#[cfg(test)]
pub(crate) fn data_url_part(value: &str) -> Option<Value> {
    validated_data_url_part(value).ok().flatten()
}

fn validated_data_url_part(value: &str) -> Result<Option<Value>, String> {
    if let Some(body) = value.strip_prefix(MP4_DATA_URL_PREFIX) {
        if body.len() > MAX_INLINE_MEDIA_BASE64_BYTES
            || !BASE64.decode(body).is_ok_and(|bytes| is_mp4(&bytes))
        {
            return Err("invalid MP4 data URL".into());
        }
        return Ok(Some(
            json!({"inlineData":{"mimeType":"video/mp4","data":body}}),
        ));
    }
    let (mime, body) = validated_image_data_url(value)?;
    let mut part = json!({"inlineData":{"mimeType":mime,"data":body}});
    if let Some(signature) = gemini_image_thought_signature(body) {
        part.as_object_mut()
            .expect("Gemini image part")
            .insert("thoughtSignature".into(), Value::String(signature));
    }
    Ok(Some(part))
}

pub(super) fn validated_image_data_url(value: &str) -> Result<(&str, &str), String> {
    let Some(data) = value.strip_prefix("data:") else {
        return Err("only image data URLs are supported by this adapter".into());
    };
    let (metadata, body) = data.split_once(',').ok_or("invalid image data URL")?;
    let mime = metadata
        .split(';')
        .next()
        .unwrap_or("application/octet-stream");
    if !mime.starts_with("image/")
        || mime.len() <= 6
        || !metadata.split(';').any(|s| s == "base64")
        || !valid_inline_media(body)
    {
        return Err(
            "image data URL requires an image MIME type and non-empty valid base64 data".into(),
        );
    }
    Ok((mime, body))
}

fn valid_inline_media(data: &str) -> bool {
    !data.is_empty() && data.len() <= MAX_INLINE_MEDIA_BASE64_BYTES && BASE64.decode(data).is_ok()
}

pub(crate) fn compaction_compat_image(part: &Value) -> Option<Value> {
    if !matches!(
        part["type"].as_str(),
        Some("input_image" | "computer_screenshot")
    ) {
        return None;
    }
    let url = part["image_url"].as_str()?;
    let (mime, _) = validated_image_data_url(url).ok()?;
    if !matches!(mime, "image/png" | "image/jpeg" | "image/webp") {
        return None;
    }
    Some(json!({"type":"input_image","image_url":url}))
}

pub(crate) fn compaction_media_part(part: &Value) -> Option<Value> {
    match part["type"].as_str()? {
        "input_image" | "computer_screenshot" => {
            let (mime, data) = validated_image_data_url(part["image_url"].as_str()?).ok()?;
            if !matches!(
                mime,
                "image/png" | "image/jpeg" | "image/webp" | "image/heic" | "image/heif"
            ) {
                return None;
            }
            // A summary uses a fresh user turn. Old model signatures belong
            // to the original history, not to these user media parts.
            Some(json!({"inlineData":{"mimeType":mime,"data":data}}))
        }
        "input_audio" => {
            let normalized;
            let part = if part.get("input_audio").is_some() {
                part
            } else if let Some((data, format)) =
                crate::protocols::responses::media::chat_audio(part)
            {
                normalized = json!({"input_audio":{"data":data, "format":format}});
                &normalized
            } else {
                normalized =
                    json!({"input_audio":{"data":part.get("data")?, "format":part["format"]}});
                &normalized
            };
            let media = input_audio_part(part).ok().flatten()?;
            let mime = media
                .pointer("/inlineData/mimeType")
                .or_else(|| media.pointer("/fileData/mimeType"))?
                .as_str()?;
            mime.starts_with("audio/").then_some(media)
        }
        "input_file" => {
            let mime = "application/pdf";
            if let Some(file) = part["file_data"].as_str() {
                let data = file
                    .strip_prefix("data:application/pdf;base64,")
                    .or_else(|| {
                        let name = part["filename"].as_str()?;
                        (!file.starts_with("data:") && has_file_extension(name, "pdf"))
                            .then_some(file)
                    })?;
                return valid_inline_media(data)
                    .then(|| json!({"inlineData":{"mimeType":mime,"data":data}}));
            }
            let uri = part["file_url"].as_str()?;
            if uri.starts_with("gs://") && has_file_extension(uri, "pdf") {
                return Some(json!({"fileData":{"mimeType":mime,"fileUri":uri}}));
            }
            None
        }
        _ => None,
    }
}

fn has_file_extension(name: &str, extension: &str) -> bool {
    name.rsplit_once('.')
        .is_some_and(|(_, suffix)| suffix.eq_ignore_ascii_case(extension))
}

pub(crate) fn input_audio_part(item: &Value) -> Result<Option<Value>, String> {
    let Some(input) = item.get("input_audio") else {
        return Ok(None);
    };
    let Some(data) = input.get("data").and_then(Value::as_str) else {
        return Err("input_audio.data must be a non-empty string".into());
    };
    let format = input
        .get("format")
        .and_then(Value::as_str)
        .unwrap_or("wav")
        .to_ascii_lowercase();
    if matches!(
        Url::parse(data)
            .ok()
            .map(|url| url.scheme().to_owned())
            .as_deref(),
        Some("http" | "https" | "gs")
    ) {
        return Ok(Some(
            json!({"fileData":{"mimeType":audio_mime_type(&format),"fileUri":data}}),
        ));
    }
    let (mime, encoded) = if let Some(rest) = data.strip_prefix("data:") {
        let (metadata, encoded) = rest
            .split_once(',')
            .ok_or_else(|| "input_audio data URL is invalid".to_owned())?;
        (
            metadata.split(';').next().unwrap_or("audio/wav").to_owned(),
            encoded,
        )
    } else {
        (audio_mime_type(&format).to_owned(), data)
    };
    if encoded.is_empty() || encoded.len() > 8 * 1024 * 1024 {
        return Err("input_audio base64 exceeds the supported size limit".into());
    }
    let padded = format!("{encoded}{}", "=".repeat((4 - encoded.len() % 4) % 4));
    BASE64
        .decode(padded.as_bytes())
        .map_err(|_| "input_audio data must be valid base64".to_owned())?;
    Ok(Some(json!({"inlineData":{"mimeType":mime,"data":encoded}})))
}

pub(crate) fn audio_mime_type(format: &str) -> &'static str {
    match format {
        "mp3" | "mpeg" => "audio/mpeg",
        "ogg" => "audio/ogg",
        "flac" => "audio/flac",
        "aac" => "audio/aac",
        "opus" => "audio/opus",
        "webm" => "audio/webm",
        _ => "audio/wav",
    }
}

pub(crate) fn apply_gemini_request_controls(
    output: &mut Value,
    root: &Map<String, Value>,
    model: &str,
) {
    let output = output.as_object_mut().expect("Gemini payload object");
    if let Some(choice) = root.get("tool_choice") {
        let mut config = Map::new();
        match choice.as_str() {
            Some("none") => {
                config.insert("mode".into(), Value::String("NONE".into()));
            }
            Some("required" | "any") => {
                config.insert("mode".into(), Value::String("ANY".into()));
            }
            Some("auto") => {
                config.insert("mode".into(), Value::String("AUTO".into()));
            }
            _ if choice.get("type").and_then(Value::as_str) == Some("function") => {
                config.insert("mode".into(), Value::String("ANY".into()));
                if let Some(name) = choice
                    .pointer("/function/name")
                    .or_else(|| choice.get("name"))
                    .and_then(Value::as_str)
                {
                    config.insert(
                        "allowedFunctionNames".into(),
                        Value::Array(vec![Value::String(name.to_owned())]),
                    );
                }
            }
            _ => {}
        }
        if !config.is_empty() {
            output.insert("toolConfig".into(), json!({"functionCallingConfig":config}));
        }
    }
    if let Some(tier) = root
        .get("service_tier")
        .and_then(Value::as_str)
        .map(str::to_ascii_lowercase)
    {
        let tier = match tier.as_str() {
            "default" | "standard" => "STANDARD",
            "priority" => "PRIORITY",
            "flex" => "FLEX",
            value => value,
        };
        output.insert(
            "serviceTier".into(),
            Value::String(tier.to_ascii_uppercase()),
        );
    }
    if let Some(format) = root.get("response_format") {
        let generation = output
            .entry("generationConfig")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .expect("Gemini generation config");
        match format.get("type").and_then(Value::as_str) {
            Some("json_object") => {
                generation.insert("responseMimeType".into(), json!("application/json"));
            }
            Some("json_schema") => {
                if let Some(schema) = format.pointer("/json_schema/schema") {
                    generation.insert("responseMimeType".into(), json!("application/json"));
                    generation.insert("responseJsonSchema".into(), schema.clone());
                }
            }
            Some("text") | None => {}
            _ => {}
        }
    }
    let effort = root
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .or_else(|| {
            root.get("reasoning")
                .and_then(|value| value.get("effort"))
                .and_then(Value::as_str)
        })
        .map(|value| value.to_ascii_lowercase().replace('-', "_"));
    if let Some(effort) = effort {
        let generation = output
            .entry("generationConfig")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .expect("Gemini generation config");
        if model.to_ascii_lowercase().contains("gemini-3") {
            let level = match effort.as_str() {
                "minimal" | "low" => "low",
                "medium" => "medium",
                "high" | "extra_high" | "xhigh" => "high",
                _ => "minimal",
            };
            generation.insert("thinkingConfig".into(), json!({"thinkingLevel":level}));
        } else if model.to_ascii_lowercase().contains("gemini-2.5") {
            let maximum = if model.to_ascii_lowercase().contains("pro") {
                32768
            } else {
                24576
            };
            let budget = match effort.as_str() {
                "none" => 0,
                "minimal" | "low" => maximum / 4,
                "medium" => maximum / 2,
                "high" => maximum * 3 / 4,
                "extra_high" | "xhigh" => maximum,
                _ => 0,
            };
            generation.insert(
                "thinkingConfig".into(),
                json!({"includeThoughts":budget > 0,"thinkingBudget":budget}),
            );
        }
    }
    let wants_audio = root
        .get("modalities")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items.iter().any(|item| {
                item.as_str()
                    .is_some_and(|value| value.eq_ignore_ascii_case("audio"))
            })
        })
        || root.get("audio").is_some();
    if wants_audio {
        let voice = root
            .get("audio")
            .and_then(|value| value.get("voice"))
            .and_then(Value::as_str)
            .unwrap_or("Kore");
        let generation = output
            .entry("generationConfig")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .expect("Gemini generation config");
        generation.insert("responseModalities".into(), json!(["AUDIO"]));
        generation.insert(
            "speechConfig".into(),
            json!({"voiceConfig":{"prebuiltVoiceConfig":{"voiceName":voice}}}),
        );
    }
}

pub(crate) fn decode_gemini_thought_signature(call_id: &str) -> Option<String> {
    let encoded = call_id.strip_prefix("call_")?.split('.').next()?;
    if encoded.is_empty() || encoded.len() > super::gemini_tools::MAX_LEGACY_SIGNATURE_ENCODED_BYTES
    {
        return None;
    }
    let padded = format!("{encoded}{}", "=".repeat((4 - encoded.len() % 4) % 4));
    let decoded = URL_SAFE_NO_PAD
        .decode(encoded.as_bytes())
        .or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(padded.as_bytes()))
        .ok()?;
    (decoded.len() <= super::gemini_tools::MAX_SIGNATURE_BYTES)
        .then(|| String::from_utf8(decoded).ok())
        .flatten()
}

pub(crate) fn gemini_image_key(encoded: &str) -> Option<String> {
    if encoded.is_empty() || encoded.len() > 16 * 1024 * 1024 {
        return None;
    }
    let padded = format!("{encoded}{}", "=".repeat((4 - encoded.len() % 4) % 4));
    let decoded = BASE64.decode(padded.as_bytes()).ok()?;
    Some(format!("{:x}", Sha256::digest(decoded)))
}

pub(crate) fn gemini_image_thought_signature(encoded: &str) -> Option<String> {
    let key = gemini_image_key(encoded)?;
    let cache = GEMINI_THOUGHT_SIGNATURES.get_or_init(|| {
        Mutex::new(ThoughtSignatureCache {
            values: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
        })
    });
    cache.lock().ok()?.values.get(&key).cloned()
}

pub(crate) fn cache_gemini_image_thought_signature(encoded: &str, signature: &str) {
    if signature.is_empty() || signature.len() > 64 * 1024 {
        return;
    }
    let Some(key) = gemini_image_key(encoded) else {
        return;
    };
    let cache = GEMINI_THOUGHT_SIGNATURES.get_or_init(|| {
        Mutex::new(ThoughtSignatureCache {
            values: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
        })
    });
    let Ok(mut cache) = cache.lock() else {
        return;
    };
    if let Some(previous) = cache.values.remove(&key) {
        cache.bytes = cache.bytes.saturating_sub(previous.len());
        cache.order.retain(|item| item != &key);
    }
    cache.bytes = cache.bytes.saturating_add(signature.len());
    cache.order.push_back(key.clone());
    cache.values.insert(key, signature.to_owned());
    while cache.values.len() > 100 || cache.bytes > 4 * 1024 * 1024 {
        let Some(oldest) = cache.order.pop_front() else {
            break;
        };
        if let Some(value) = cache.values.remove(&oldest) {
            cache.bytes = cache.bytes.saturating_sub(value.len());
        }
    }
}

pub(crate) fn gemini_call_id(
    signature: Option<&str>,
    fallback_index: usize,
) -> Result<String, String> {
    if signature.is_some_and(|signature| signature.len() > super::gemini_tools::MAX_SIGNATURE_BYTES)
    {
        return Err("Gemini thought signature exceeds its bounded capacity".into());
    }
    Ok(signature
        .filter(|signature| !signature.is_empty())
        .map(|signature| {
            format!(
                "call_{}.{}",
                URL_SAFE_NO_PAD.encode(signature.as_bytes()),
                fallback_index
            )
        })
        .unwrap_or_else(|| format!("call_{fallback_index}")))
}

pub(crate) fn gemini_to_chat(
    value: &Value,
    model: &str,
) -> Result<Value, crate::protocols::gemini::ChatResponseError> {
    gemini_to_chat_with_tool_text_offsets(value, model, &mut Vec::new())
}

pub(crate) fn gemini_to_chat_with_tool_text_offsets(
    value: &Value,
    model: &str,
    tool_text_offsets: &mut Vec<usize>,
) -> Result<Value, crate::protocols::gemini::ChatResponseError> {
    use crate::protocols::gemini::{chat_prompt_block, finish_chat_response, ChatResponseError};

    if let Some(error) = chat_prompt_block(value) {
        return Err(error);
    }
    let candidate = value
        .pointer("/candidates/0")
        .filter(|candidate| candidate.is_object())
        .ok_or_else(|| ChatResponseError::invalid("Gemini response has no candidates"))?;
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    for part in candidate
        .pointer("/content/parts")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let Some(inline) = part.get("inlineData").or_else(|| part.get("inline_data")) {
            let data = inline
                .get("data")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let signature = part
                .get("thoughtSignature")
                .or_else(|| part.get("thought_signature"))
                .and_then(Value::as_str);
            if let Some(data) = data {
                if let Some(signature) = signature {
                    cache_gemini_image_thought_signature(data, signature);
                }
                let mime = inline
                    .get("mimeType")
                    .or_else(|| inline.get("mime_type"))
                    .and_then(Value::as_str)
                    .unwrap_or("image/png");
                if mime.starts_with("image/") {
                    use std::fmt::Write;
                    let _ = write!(text, "\n![image](data:{mime};base64,{data})");
                }
            }
        }
        if let Some(value) = part.get("text").and_then(Value::as_str) {
            if part
                .get("thought")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                reasoning.push_str(value);
            } else {
                text.push_str(value);
            }
        }
        if let Some(call) = part.get("functionCall") {
            tool_text_offsets.push(text.len());
            let name = call
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.trim().is_empty())
                .ok_or_else(|| {
                    ChatResponseError::invalid("Gemini returned a function call without a name")
                })?;
            let call_id = super::gemini_tools::call_id(
                call.get("id").and_then(Value::as_str),
                part.get("thoughtSignature")
                    .or_else(|| part.get("thought_signature"))
                    .and_then(Value::as_str),
                tool_calls.len() + 1,
            )
            .map_err(ChatResponseError::invalid)?;
            tool_calls.push(json!({
                "id":call_id,
                "type":"function",
                "function":{
                    "name":name,
                    "arguments":serde_json::to_string(call.get("args").unwrap_or(&json!({}))).unwrap_or_else(|_| "{}".into()),
                }
            }));
        }
    }
    let finish_reason = finish_chat_response(
        candidate
            .get("finishReason")
            .and_then(Value::as_str)
            .unwrap_or("STOP"),
        !tool_calls.is_empty(),
        !text.trim().is_empty() || !reasoning.trim().is_empty(),
    )?;
    let mut message = json!({"role":"assistant","content":text});
    if !reasoning.is_empty() {
        message
            .as_object_mut()
            .expect("chat message")
            .insert("reasoning_content".into(), Value::String(reasoning));
    }
    if !tool_calls.is_empty() {
        message
            .as_object_mut()
            .expect("chat message")
            .insert("tool_calls".into(), Value::Array(tool_calls));
    }
    let mut response = json!({
        "id":format!("chatcmpl-{}",unix_seconds()),
        "object":"chat.completion",
        "created":unix_seconds(),
        "model":model,
        "choices":[{"index":0,"message":message,"finish_reason":finish_reason}],
    });
    if let Some(usage) = value
        .get("usageMetadata")
        .filter(|usage| usage.as_object().is_some_and(|fields| !fields.is_empty()))
    {
        response["usage"] = crate::protocols::provider_stream::gemini_usage_to_chat(usage);
    }
    Ok(response)
}

pub(crate) fn gemini_url(
    base: &str,
    model: &str,
    key: &str,
    stream: bool,
) -> Result<String, String> {
    let mut url = Url::parse(base).map_err(|error| format!("invalid Gemini base URL: {error}"))?;
    let path = url
        .path()
        .split("/models/")
        .next()
        .unwrap_or(url.path())
        .trim_end_matches('/');
    url.set_path(&format!(
        "{path}/models/{model}:{}",
        if stream {
            "streamGenerateContent"
        } else {
            "generateContent"
        }
    ));
    url.query_pairs_mut().clear().append_pair("key", key);
    if stream {
        url.query_pairs_mut().append_pair("alt", "sse");
    }
    Ok(url.to_string())
}

#[cfg(test)]
mod gemini_model_turn_tests {
    use super::{
        chat_to_gemini, responses_allow_gemini_continuation, should_append_gemini_continuation,
    };
    use serde_json::{json, Value};

    fn assistant_text(text: &str) -> Value {
        json!({"role":"assistant","content":text})
    }

    #[test]
    fn omits_only_empty_tool_text_and_preserves_signed_function_and_parameters() {
        let id = super::gemini_call_id(Some("opaque-signature"), 0).unwrap();
        for content in [json!(""), json!([{"type":"text","text":""}])] {
            let input = json!({"messages":[
                {"role":"user","content":"start"},
                {"role":"assistant","content":content,"tool_calls":[{"id":id,"type":"function","function":{"name":"lookup","arguments":"{\"text\":\"\"}"}}]},
                {"role":"tool","tool_call_id":id,"content":""}],
                "temperature":0.2,"top_p":0.8,"max_tokens":77});
            let original = input.clone();
            let wire = chat_to_gemini(&input, "gemini", true).unwrap();
            assert_eq!(
                wire["contents"][1]["parts"],
                json!([{"functionCall":{"name":"lookup","args":{"text":""}},"thoughtSignature":"opaque-signature"}])
            );
            assert_eq!(
                wire["contents"][2]["parts"][0]["functionResponse"]["response"]["result"],
                ""
            );
            assert_eq!(
                wire["generationConfig"],
                json!({"temperature":0.2,"topP":0.8,"maxOutputTokens":77})
            );
            assert_eq!(input, original);
        }
    }

    #[test]
    fn does_not_remove_standalone_whitespace_or_malformed_text() {
        let call =
            json!({"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{}"}});
        for content in [
            json!(" \n"),
            json!("visible"),
            json!([{"type":"text","text":null}]),
            json!([{"type":"text"}]),
            json!([{"type":"text","text":"","extra":"metadata"}]),
        ] {
            let message = json!({"role":"assistant","content":content,"tool_calls":[call]});
            assert_eq!(
                super::gemini_message_parts(&message).unwrap(),
                super::gemini_parts(&content).unwrap()
            );
        }
        for message in [
            json!({"role":"assistant","content":""}),
            json!({"role":"user","content":"","tool_calls":[call]}),
            json!({"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"lookup","arguments":"bad json"}}]}),
        ] {
            assert_eq!(
                super::gemini_message_parts(&message).unwrap(),
                json!([{"text":""}]).as_array().unwrap().clone()
            );
        }
        let message = json!({"role":"assistant","tool_calls":[call],"content":[
            {"type":"text","text":""},{"type":"text","text":"visible"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]});
        assert_eq!(
            super::gemini_message_parts(&message).unwrap(),
            vec![
                json!({"text":"visible"}),
                json!({"inlineData":{"mimeType":"image/png","data":"AAAA"}})
            ]
        );
    }

    #[test]
    fn appends_user_turn_after_resolved_tool_history_and_preserves_every_turn() {
        let messages = vec![
            json!({"role":"user","content":"run the tool"}),
            json!({"role":"assistant","content":null,"tool_calls":[{"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}),
            json!({"role":"tool","tool_call_id":"call-1","content":"tool result"}),
            assistant_text("The result is ready."),
        ];
        assert!(should_append_gemini_continuation(&messages));
        let input = json!({"model":"gemini-test","messages":messages,"max_tokens":77,"tools":[{"function":{"name":"lookup","parameters":{"type":"object"}}}]});
        let output = chat_to_gemini(&input, "gemini-test", true).unwrap();
        let contents = output["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 5);
        assert_eq!(contents[0]["role"], "user");
        assert_eq!(contents[1]["role"], "model");
        assert_eq!(contents[1]["parts"][0]["functionCall"]["name"], "lookup");
        assert_eq!(contents[2]["role"], "user");
        assert_eq!(
            contents[2]["parts"][0]["functionResponse"]["name"],
            "lookup"
        );
        assert_eq!(contents[3]["role"], "model");
        assert_eq!(contents[3]["parts"][0]["text"], "The result is ready.");
        assert_eq!(contents[4]["role"], "user");
        assert_eq!(contents[4]["parts"][0]["text"], "Continue.");
        assert_eq!(output["generationConfig"]["maxOutputTokens"], 77);
        assert_eq!(
            output["tools"][0]["functionDeclarations"][0]["name"],
            "lookup"
        );
    }

    #[test]
    fn supports_parallel_responses_calls_and_keeps_signatures() {
        let signature = "test-signature";
        let id = super::gemini_call_id(Some(signature), 0).unwrap();
        let input = json!({"input":[
            {"type":"message","role":"user","content":"start"},
            {"type":"function_call","call_id":id,"name":"one","arguments":"{}"},
            {"type":"function_call","call_id":"b","name":"two","arguments":"{}"},
            {"type":"function_call_output","call_id":"b","output":"result b"},
            {"type":"function_call_output","call_id":id,"output":"result a"},
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"ready"}]}
        ]});
        assert!(responses_allow_gemini_continuation(&input));
        let chat =
            crate::protocols::conversion::responses_to_gemini_chat_request(&input, "gemini-test")
                .unwrap();
        let wire = chat_to_gemini(&chat, "gemini-test", true).unwrap();
        let turns = wire["contents"].as_array().unwrap();
        assert_eq!(turns.len(), 5);
        assert_eq!(turns[1]["parts"][0]["thoughtSignature"], signature);
        assert_eq!(turns[1]["parts"].as_array().unwrap().len(), 2);
        assert_eq!(turns[2]["parts"].as_array().unwrap().len(), 2);
        assert_eq!(turns[3]["parts"][0]["text"], "ready");
        assert_eq!(
            turns[4],
            json!({"role":"user","parts":[{"text":"Continue."}]})
        );
    }

    #[test]
    fn companion_notifications_do_not_change_responses_continuation() {
        let assistant = json!({"type":"message","role":"assistant","content":[{"type":"output_text","text":"ready"}]});
        for (namespace, name) in [
            ("codex_app", "create_thread"),
            ("agent", "codex_apps_open_page"),
            ("agent", "browser_tabs"),
        ] {
            let mut notification = json!({
                "type":"function_call_output", "namespace":namespace, "name":name,
                "output":"desktop notification",
                "internal_chat_message_metadata_passthrough":{"turn_id":"fixture"}
            });
            assert!(responses_allow_gemini_continuation(&json!({
                "input":[assistant.clone(), notification.clone()]
            })));
            assert!(!responses_allow_gemini_continuation(&json!({
                "input":[notification.clone()]
            })));
            notification["call_id"] = Value::Null;
            assert!(!responses_allow_gemini_continuation(&json!({
                "input":[notification, assistant.clone()]
            })));
        }
    }

    #[test]
    fn skips_unsupported_or_lossy_responses_endings_and_invalid_tools() {
        let plain = json!({"type":"message","role":"assistant","content":[{"type":"output_text","text":"ready"}]});
        for unsupported in [
            json!({"type":"custom_tool_call","call_id":"a"}),
            json!({"type":"reasoning","encrypted_content":"signature"}),
        ] {
            assert!(!responses_allow_gemini_continuation(
                &json!({"input":[unsupported,plain.clone()]})
            ));
        }
        let mut mixed = plain.clone();
        mixed["content"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type":"refusal","refusal":"no"}));
        assert!(!responses_allow_gemini_continuation(
            &json!({"input":[mixed]})
        ));
        for args in [Value::Null, json!("not json"), json!("[]")] {
            assert!(!responses_allow_gemini_continuation(&json!({"input":[
                {"type":"function_call","call_id":"a","name":"lookup","arguments":args},
                {"type":"function_call_output","call_id":"a","output":"ok"},plain.clone()]})));
        }
        let mut signed = plain.clone();
        signed["content"][0]["signature"] = json!("signature");
        assert!(!responses_allow_gemini_continuation(
            &json!({"input":[signed]})
        ));
    }

    #[test]
    fn leaves_nonplain_chat_endings_and_bad_tool_fields_unchanged() {
        for extra in [
            json!({"tool_calls":{}}),
            json!({"function_call":{"name":"legacy"}}),
            json!({"reasoning_content":"thought"}),
        ] {
            let mut message = assistant_text("ready");
            message
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            assert!(!should_append_gemini_continuation(&[message]));
        }
        let input = json!({"messages":[assistant_text("ready")]});
        let unchanged = chat_to_gemini(&input, "gemini-test", false).unwrap();
        assert_eq!(unchanged["contents"].as_array().unwrap().len(), 1);
        assert_eq!(unchanged["contents"][0]["role"], "model");
    }

    #[test]
    fn does_not_append_after_user_turn_or_without_assistant_text() {
        assert!(!should_append_gemini_continuation(&[
            json!({"role":"assistant","content":"answer"}),
            json!({"role":"user","content":"next"}),
        ]));
        assert!(!should_append_gemini_continuation(&[assistant_text(
            "  \n"
        )]));
        assert!(!should_append_gemini_continuation(&[json!({
            "role":"assistant","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]
        })]));
        assert!(!should_append_gemini_continuation(&[json!({
            "role":"assistant","content":null,"tool_calls":[{"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{}"}}]
        })]));
    }

    #[test]
    fn does_not_append_when_tool_history_is_unresolved_or_malformed() {
        let call = json!({"role":"assistant","content":null,"tool_calls":[{"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{}"}}]});
        let result = json!({"role":"tool","tool_call_id":"call-1","content":"result"});
        assert!(!should_append_gemini_continuation(&[
            call.clone(),
            assistant_text("done")
        ]));
        assert!(!should_append_gemini_continuation(&[
            result,
            assistant_text("done")
        ]));
        assert!(!should_append_gemini_continuation(&[
            call.clone(),
            json!({"role":"tool","tool_call_id":"call-1","content":"first"}),
            json!({"role":"tool","tool_call_id":"call-1","content":"duplicate"}),
            assistant_text("done"),
        ]));
        assert!(!should_append_gemini_continuation(&[
            call,
            json!({"role":"user","content":"interleaved before result"}),
            json!({"role":"tool","tool_call_id":"call-1","content":"late result"}),
            assistant_text("done"),
        ]));
    }
}
