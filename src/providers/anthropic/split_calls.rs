//! Older Claude streams could emit the name at tool index 0 and the arguments
//! at content block index N. Only repair the exact failed round trip, before
//! the Responses IDs disappear in the conversion to Chat.
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

fn output_id(item: &Value) -> Option<(&str, &str)> {
    let (output, index) = item["id"].as_str()?.strip_prefix("fc_")?.split_once('_')?;
    (output.len() == 16
        && output
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()))
    .then_some((output, index))
}

fn plain_call(item: &Value) -> bool {
    item["type"] == "function_call"
        && item["status"] == "completed"
        && item.as_object().is_some_and(|fields| fields.len() == 6)
}

fn plain_result(item: &Value, call: &Value) -> bool {
    item["type"] == "function_call_output"
        && item["call_id"] == call["call_id"]
        && item.as_object().is_some_and(|fields| {
            fields.len() == 3 || (fields.len() == 4 && item["id"].is_string())
        })
}

fn failed_pair(group: &[Value]) -> Option<&str> {
    let [head, tail, first, second] = group else {
        return None;
    };
    if !plain_call(head)
        || !plain_call(tail)
        || head["name"].as_str()?.trim().is_empty()
        || head["arguments"] != ""
        || tail["name"] != ""
        || head["call_id"].as_str()?.strip_prefix("toolu_")?.is_empty()
        || !plain_result(first, head)
        || !plain_result(second, tail)
    {
        return None;
    }
    let (output, "0") = output_id(head)? else {
        return None;
    };
    let (other, block) = output_id(tail)?;
    if output != other
        || !matches!(block.as_bytes().first(), Some(b'1'..=b'9'))
        || block.parse::<u64>().is_err()
        || tail["call_id"].as_str()?.strip_prefix("call_")?
            != tail["id"].as_str()?.strip_prefix("fc_")?
    {
        return None;
    }
    // A successful or unfamiliar result may represent a real side effect.
    // Do not infer failure from a substring in arbitrary tool output.
    match (first["output"].as_str()?, second["output"].as_str()?) {
        (
            "failed to parse function arguments: EOF while parsing a value at line 1 column 0",
            "unsupported call: ",
        )
        | (
            "Failed to parse tool arguments: unexpected end of JSON input.",
            "Unsupported tool: empty name.",
        ) => {}
        _ => return None,
    }
    let arguments = serde_json::from_str::<Value>(tail["arguments"].as_str()?).ok()?;
    arguments.is_object().then_some(output)
}

fn repairs(items: &[Value], tools: &[Value]) -> Vec<usize> {
    if !items
        .iter()
        .any(|v| v["type"] == "function_call" && v["name"] == "")
    {
        return Vec::new();
    }
    // Reject ambiguous IDs anywhere in the history, including a third call
    // from the same output. Keep the scan linear even after many broken turns.
    let mut outputs = HashMap::new();
    let mut references = HashMap::new();
    let mut declarations = HashMap::new();
    for item in items {
        if let Some((output, _)) = output_id(item) {
            *outputs.entry(output).or_insert(0usize) += 1;
        }
        if let Some(id) = item["call_id"].as_str() {
            *references.entry(id).or_insert(0usize) += 1;
        }
    }
    for tool in tools.iter().filter(|v| v["type"] == "function") {
        if let Some(name) = tool.get("function").unwrap_or(tool)["name"].as_str() {
            *declarations.entry(name).or_insert(0usize) += 1;
        }
    }
    items
        .windows(4)
        .enumerate()
        .filter_map(|(index, group)| {
            let output = failed_pair(group)?;
            (outputs.get(output) == Some(&2)
                && declarations.get(group[0]["name"].as_str()?) == Some(&1)
                && references.get(group[0]["call_id"].as_str()?) == Some(&2)
                && references.get(group[1]["call_id"].as_str()?) == Some(&2))
            .then_some(index)
        })
        .collect()
}

pub(crate) fn repair(payload: &mut Value) -> HashSet<String> {
    let mut failed = HashSet::new();
    let (Some(items), Some(tools)) = (payload["input"].as_array(), payload["tools"].as_array())
    else {
        return failed;
    };
    let matches = repairs(items, tools);
    if matches.is_empty() {
        return failed;
    }
    let items = payload["input"].as_array_mut().expect("checked array");
    for &i in &matches {
        failed.insert(
            items[i]["call_id"]
                .as_str()
                .expect("checked call ID")
                .to_owned(),
        );
        items[i]["arguments"] = items[i + 1]["arguments"].take();
        // Keep both failure texts and the two original call IDs. The client
        // already attempted these calls. This is history, never a new action.
        items[i + 2]["output"] = Value::String(
            json!({
                "status":"failed",
                "original_results":[
                    {"call_id":items[i+2]["call_id"],"output":items[i+2]["output"]},
                    {"call_id":items[i+3]["call_id"],"output":items[i+3]["output"]}
                ]
            })
            .to_string(),
        );
    }
    let mut removed = matches.into_iter().flat_map(|i| [i + 1, i + 3]).peekable();
    let mut index = 0;
    items.retain(|_| {
        let keep = removed.next_if_eq(&index).is_none();
        index += 1;
        keep
    });
    failed
}

// Do not infer is_error from the text of an arbitrary tool result. Only mark
// calls repaired on this attempt, before applying channel overrides.
pub(crate) fn mark_failures(payload: &mut Value, failed: &HashSet<String>) {
    if failed.is_empty() {
        return;
    }
    let Some(messages) = payload.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    for message in messages {
        let Some(blocks) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for block in blocks {
            if block["type"] == "tool_result"
                && block["tool_use_id"]
                    .as_str()
                    .is_some_and(|id| failed.contains(id))
            {
                block["is_error"] = json!(true);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Value {
        json!({"tools":[{"type":"function","name":"lookup"}],"input":[
            {"type":"function_call","id":"fc_18f46be1b015ae18_0","status":"completed","name":"lookup","arguments":"","call_id":"toolu_test"},
            {"type":"function_call","id":"fc_18f46be1b015ae18_2","status":"completed","name":"","arguments":"{\"q\":\" x \"}","call_id":"call_18f46be1b015ae18_2"},
            {"type":"function_call_output","id":"fco_1","call_id":"toolu_test","output":"failed to parse function arguments: EOF while parsing a value at line 1 column 0"},
            {"type":"function_call_output","id":"fco_2","call_id":"call_18f46be1b015ae18_2","output":"unsupported call: "}
        ]})
    }

    #[test]
    fn preserves_call_arguments_and_both_failures_across_turns() {
        let mut body = sample();
        let other: Value = serde_json::from_str(
            &body
                .to_string()
                .replace("18f46be1b015ae18", "18f46be1b015be19")
                .replace("toolu_test", "toolu_other")
                .replace("fco_", "fco_next_"),
        )
        .unwrap();
        let middle = json!({"type":"message","role":"user","content":"next"});
        let items = body["input"].as_array_mut().unwrap();
        items.push(middle.clone());
        items.extend(other["input"].as_array().unwrap().iter().cloned());
        let failed = repair(&mut body);
        assert_eq!(failed.len(), 2);
        assert_eq!(body["input"].as_array().unwrap().len(), 5);
        assert_eq!(body["input"][2], middle);
        for (i, original) in [(0, sample()), (3, other)] {
            let before = &original["input"];
            let mut expected = before[0].clone();
            expected["arguments"] = before[1]["arguments"].clone();
            assert_eq!(body["input"][i], expected);
            let result = &body["input"][i + 1];
            assert_eq!(result["id"], before[2]["id"]);
            assert_eq!(result["call_id"], expected["call_id"]);
            let content: Value = serde_json::from_str(result["output"].as_str().unwrap()).unwrap();
            assert_eq!(content["status"], "failed");
            for k in 0..2 {
                let saved = &content["original_results"][k];
                assert_eq!(saved["call_id"], before[2 + k]["call_id"]);
                assert_eq!(saved["output"], before[2 + k]["output"]);
            }
        }
        let before = body.clone();
        assert!(repair(&mut body).is_empty());
        assert_eq!(body, before);
        let chat = crate::protocols::conversion::responses_to_chat_request(&body, "model").unwrap();
        let mut wire = super::super::chat_to_claude(&chat, "model").unwrap();
        mark_failures(&mut wire, &failed);
        assert_eq!(
            wire["messages"][0]["content"][0]["input"],
            json!({"q":" x "})
        );
        for index in [1, 4] {
            assert_eq!(wire["messages"][index]["content"][0]["is_error"], true);
        }
    }

    fn unchanged(mut body: Value) {
        let before = body.clone();
        assert!(repair(&mut body).is_empty());
        assert_eq!(body, before);
    }

    #[test]
    fn never_merges_real_calls_extensions_or_ambiguous_failures() {
        for (i, key, value) in [
            (0, "status", json!("in_progress")),
            (0, "arguments", json!("{}")),
            (0, "name", json!("unknown")),
            (1, "name", json!("parallel")),
            (1, "id", json!("fc_18f46be1b015af19_2")),
            (1, "call_id", json!("call_unrelated")),
            (1, "arguments", json!("{")),
            (1, "arguments", json!("null")),
            (1, "arguments", json!("[1]")),
            (1, "signature", json!("signed")),
            (2, "call_id", json!("toolu_other")),
            (2, "output", json!("command succeeded")),
            (3, "output", json!("unsupported call: real_tool")),
            (
                3,
                "output",
                json!([{"type":"input_text","text":"unsupported call: "}]),
            ),
            (3, "extra", json!(true)),
        ] {
            let mut body = sample();
            body["input"][i][key] = value;
            unchanged(body);
        }
        for extra in [
            json!({"type":"function_call_output","call_id":"toolu_test","output":"extra"}),
            json!({"type":"function_call","id":"fc_18f46be1b015ae18_1","call_id":"other"}),
        ] {
            let mut body = sample();
            body["input"].as_array_mut().unwrap().push(extra);
            unchanged(body);
        }
        let mut body = sample();
        body["input"].as_array_mut().unwrap().swap(2, 3);
        unchanged(body);
        let mut body = sample();
        body["input"].as_array_mut().unwrap().pop();
        unchanged(body);
        let mut body = sample();
        body["tools"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type":"function","name":"lookup"}));
        unchanged(body);
    }
}
