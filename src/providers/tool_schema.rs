//! Opt-in, shallow compatibility for function declarations on the Responses wire.
use serde_json::{json, Map, Value};

pub(crate) const KEY: &str = "tool_schema_compatibility";
const LABEL: &str = "__labels__";
const MODE: &str = "labels_only";

pub(crate) fn validate(value: Option<&Value>) -> Result<(), String> {
    if value.is_none_or(|v| matches!(v.as_str(), Some("off" | MODE))) {
        Ok(())
    } else {
        Err(format!(
            "Invalid /preferences/{KEY}: expected off or labels_only"
        ))
    }
}

#[derive(Default, Debug, PartialEq)]
pub(crate) struct Repairs {
    tools: usize,
    removed: usize,
}

impl Repairs {
    pub(crate) fn record(
        &self,
        request: &str,
        attempt: &str,
        provider: &str,
        model: &str,
        path: &str,
    ) {
        if self.tools == 0 {
            return;
        }
        crate::observability::request_trace::log(json!({
            "kind":"log", "event":"tool_schema_repair", "event_type":"tool_schema_repair",
            "severity":"info", "source":"uni-api-ember", "fugue_table":"app_events",
            "request_id":request, "attempt_id":attempt, "provider":provider, "model":model, "path":path,
            "tool_schema_repaired":true, "tool_schema_repair_mode":MODE,
            "tool_schema_repaired_count":self.tools, "tool_schema_removed_required_count":self.removed,
        }));
    }
}

pub(crate) fn repair(
    root: &mut Value,
    channel: &Map<String, Value>,
    global: &Map<String, Value>,
) -> Repairs {
    let mut result = Repairs::default();
    if channel
        .get(KEY)
        .or_else(|| global.get(KEY))
        .and_then(Value::as_str)
        != Some(MODE)
    {
        return result;
    }
    let Some(tools) = root.get_mut("tools").and_then(Value::as_array_mut) else {
        return result;
    };
    for tool in tools {
        if tool.get("type").and_then(Value::as_str) != Some("function")
            || tool.get("strict").is_some_and(|v| v != false)
        {
            continue;
        }
        let Some(schema) = tool.get_mut("parameters").and_then(Value::as_object_mut) else {
            continue;
        };
        // Allow only simple object schemas. References, patternProperties, composition
        // and other constraints can change the meaning of an undeclared property.
        if schema.get("type").and_then(Value::as_str) != Some("object")
            || schema.get("additionalProperties").and_then(Value::as_bool) != Some(false)
            || schema
                .get("properties")
                .and_then(Value::as_object)
                .is_none_or(|p| p.contains_key(LABEL))
            || !schema.keys().all(|key| {
                matches!(
                    key.as_str(),
                    "type"
                        | "properties"
                        | "required"
                        | "additionalProperties"
                        | "title"
                        | "description"
                        | "$comment"
                )
            })
        {
            continue;
        }
        let Some(required) = schema.get_mut("required").and_then(Value::as_array_mut) else {
            continue;
        };
        if !required.iter().all(Value::is_string) {
            continue;
        }
        let before = required.len();
        required.retain(|key| key != LABEL);
        if required.len() < before {
            result.tools += 1;
            result.removed += before - required.len();
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn on() -> Map<String, Value> {
        Map::from_iter([(KEY.into(), json!(MODE))])
    }

    fn function() -> Value {
        json!({"type":"function","name":"arbitrary","strict":false,"description":"keep",
            "parameters":{"type":"object","title":"keep","additionalProperties":false,
            "properties":{"z":{"type":"object","properties":{},"required":[LABEL],"additionalProperties":false},
                          "a":{"anyOf":[{"type":"integer"},{"type":"null"}]}},
            "required":["z",LABEL,"a"]}})
    }

    #[test]
    fn shallow_exact_and_idempotent() {
        let mut empty = function();
        empty.as_object_mut().unwrap().remove("strict");
        empty["parameters"]["properties"] = json!({});
        empty["parameters"]["required"] = json!([LABEL]);
        let mut body =
            json!({"tools":[function(),empty],"input":[function()],"tool_choice":"auto"});
        let mut expected = body.clone();
        expected["tools"][0]["parameters"]["required"] = json!(["z", "a"]);
        expected["tools"][1]["parameters"]["required"] = json!([]);
        assert_eq!(
            repair(&mut body, &Map::new(), &on()),
            Repairs {
                tools: 2,
                removed: 2
            }
        );
        assert_eq!(body, expected);
        assert_eq!(repair(&mut body, &on(), &Map::new()), Repairs::default());
        assert_eq!(body, expected);
    }

    #[test]
    fn never_guess_on_strict_open_declared_malformed_or_complex_schemas() {
        let mut tools = vec![json!(null), json!("bad")];
        for patch in [
            json!({"type":"custom"}),
            json!({"strict":true}),
            json!({"strict":null}),
            json!({"strict":"false"}),
        ] {
            let mut tool = function();
            tool.as_object_mut()
                .unwrap()
                .extend(patch.as_object().unwrap().clone());
            tools.push(tool);
        }
        for patch in [
            json!({"properties":{"__labels__":{}}}),
            json!({"type":"array"}),
            json!({"properties":null}),
            json!({"additionalProperties":true}),
            json!({"additionalProperties":{}}),
            json!({"required":[LABEL,1]}),
            json!({"required":["labels","__labels__ ","other"]}),
            json!({"required":LABEL}),
            json!({"patternProperties":{".*":{}}}),
            json!({"$ref":"#/$defs/X"}),
            json!({"anyOf":[{}]}),
            json!({"oneOf":[{}]}),
            json!({"allOf":[{}]}),
            json!({"if":{}}),
            json!({"dependentRequired":{}}),
            json!({"minProperties":1}),
        ] {
            let mut tool = function();
            tool["parameters"]
                .as_object_mut()
                .unwrap()
                .extend(patch.as_object().unwrap().clone());
            tools.push(tool);
        }
        for field in ["type", "properties", "additionalProperties", "required"] {
            let mut tool = function();
            tool["parameters"].as_object_mut().unwrap().remove(field);
            tools.push(tool);
        }
        let original = json!({"tools":tools});
        let mut body = original.clone();
        assert_eq!(repair(&mut body, &on(), &Map::new()), Repairs::default());
        assert_eq!(body, original);
    }

    #[test]
    fn default_off_and_channel_precedence() {
        let unset = Map::new();
        let off = Map::from_iter([(KEY.into(), json!("off"))]);
        let original = json!({"tools":[function()]});
        let mut body = original.clone();
        assert_eq!(repair(&mut body, &unset, &unset), Repairs::default());
        assert_eq!(repair(&mut body, &off, &on()), Repairs::default());
        assert_eq!(body, original);
        assert_eq!(repair(&mut body, &on(), &off).tools, 1);
        assert_eq!(
            body["tools"][0]["parameters"]["required"],
            json!(["z", "a"])
        );
    }

    #[test]
    fn invalid_modes_rejected_in_both_config_scopes() {
        for mode in [
            json!(true),
            json!("safe"),
            json!(""),
            json!(null),
            json!({}),
        ] {
            let prefs = json!({KEY:mode});
            for config in [
                json!({"preferences":prefs}),
                json!({"providers":[{"preferences":prefs}]}),
            ] {
                let error =
                    crate::config::compiler::compile_config_document(config, true).unwrap_err();
                assert!(error.contains(KEY));
            }
        }
    }
}
