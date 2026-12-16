use crate::storage::facts::FactWriter;
use crate::transport::replay_body::ReplayBody;
use reqwest::Client;
use serde_json::Value;
use std::sync::OnceLock;
use std::time::Duration;
use tokio::sync::Semaphore;

const COUNT_URL: &str = "https://api.openai.com/v1/responses/input_tokens";
pub(crate) const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
static SLOTS: Semaphore = Semaphore::const_new(8);
static CLIENT: OnceLock<Option<Client>> = OnceLock::new();

pub(crate) fn submit(
    writer: FactWriter,
    key: &str,
    body: impl Into<ReplayBody>,
    mut fact: Value,
    reported: i64,
) {
    let body = body.into();
    if body.len() > MAX_BODY_BYTES || reported <= 0 {
        return;
    }
    let Ok(slot) = SLOTS.try_acquire() else {
        return;
    };
    let key = key.to_owned();
    tokio::spawn(async move {
        let _slot = slot;
        let Some(payload) = body.map_metadata(|bytes| count_payload(bytes)) else {
            return;
        };
        let Some(client) = CLIENT.get_or_init(|| {
            Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .no_proxy()
                .https_only(true)
                .connect_timeout(Duration::from_secs(3))
                .timeout(Duration::from_secs(12))
                .build()
                .ok()
        }) else {
            return;
        };
        let Some(official) = count(client, &key, &payload).await else {
            return;
        };
        let abnormal =
            reported - official >= 128 && i128::from(reported) * 5 >= i128::from(official) * 6;
        fact["outcome"] = if abnormal { "abnormal" } else { "normal" }.into();
        fact["trace_detail"] = serde_json::json!({
            "reported_input_tokens": reported,
            "official_input_tokens": official
        });
        writer.enqueue(fact);
    });
}

async fn count(client: &Client, key: &str, payload: &ReplayBody) -> Option<i64> {
    let mut response = payload
        .request(
            client
                .post(COUNT_URL)
                .bearer_auth(key)
                .header("content-type", "application/json"),
        )
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?;
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.ok()? {
        if bytes.len() + chunk.len() > 4096 {
            return None;
        }
        bytes.extend_from_slice(&chunk);
    }
    let count: Value = serde_json::from_slice(&bytes).ok()?;
    (count["object"] == "response.input_tokens")
        .then(|| count["input_tokens"].as_i64())
        .flatten()
        .filter(|n| *n > 0)
}

fn count_payload(body: impl AsRef<[u8]>) -> Option<Value> {
    let Value::Object(mut fields) = serde_json::from_slice(body.as_ref()).ok()? else {
        return None;
    };
    drop(body);
    if !fields.get("model").is_some_and(Value::is_string)
        || ["previous_response_id", "conversation"]
            .iter()
            .any(|field| fields.get(*field).is_some_and(|value| !value.is_null()))
    {
        return None;
    }
    if let Some(items) = fields.get_mut("input").and_then(Value::as_array_mut) {
        for item in items {
            if item["type"] == "item_reference" {
                return None;
            }
            if item["type"] == "message" && !item["content"].is_null() {
                if let Some(message) = item.as_object_mut() {
                    message.remove("id");
                }
            }
        }
    }
    fields.retain(|field, _| {
        matches!(
            field.as_str(),
            "model"
                | "input"
                | "instructions"
                | "tools"
                | "parallel_tool_calls"
                | "tool_choice"
                | "reasoning"
                | "text"
                | "truncation"
                | "access_programs"
                | "personality"
        )
    });
    Some(Value::Object(fields))
}

pub(crate) fn fact(
    key: &crate::observability::metrics::MetricKey,
    caller: &str,
    request: &str,
    attempt: &str,
) -> Value {
    serde_json::json!({
        "schema":1, "kind":"token_verification",
        "event_id":crate::storage::facts::new_event_id("token-verification"),
        "instance_id":crate::storage::facts::instance_id(),
        "at_ms":crate::storage::facts::now_ms(),
        "request_id":request, "attempt_id":attempt,
        "key_id":crate::routing::catalog::key_id(caller),
        "provider":key.provider, "model":key.model, "upstream_model":key.upstream_model,
        "endpoint":key.endpoint, "stream":key.stream,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn count_uses_only_self_contained_input_and_the_sent_model() {
        let body = json!({
            "model":"gpt-6.2-astra", "stream":true, "max_output_tokens":100,
            "input":[{"type":"message","role":"user","id":"item_relay","content":"hello"}],
            "tools":[{"type":"web_search"}]
        });
        assert_eq!(
            count_payload(body.to_string()),
            Some(json!({
                "model":"gpt-6.2-astra",
                "input":[{"type":"message","role":"user","content":"hello"}],
                "tools":[{"type":"web_search"}]
            }))
        );
        assert!(count_payload(
            json!({"model":"gpt-6.2-astra","previous_response_id":"resp_x"}).to_string()
        )
        .is_none());
        assert!(count_payload(
            json!({"model":"gpt-6.2-astra","input":[{"type":"item_reference","id":"x"}]})
                .to_string()
        )
        .is_none());
    }
}
