//! Fixed, attempt-local labels for Responses SSE. Never forward a response
//! identifier, an arbitrary field value, or any generated content to facts.
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) enum Policy {
    #[default]
    Off,
    Probe,
    Stream {
        requested_098: bool,
        sent_098: bool,
    },
}

impl Policy {
    pub(crate) fn new(
        path: &str,
        stream: bool,
        compact: bool,
        headers: &axum::http::HeaderMap,
        input: &Value,
        wire: &Value,
    ) -> Self {
        use crate::routing::planner::{FINGERPRINT_PROTOCOL_HEADER, TARGET_PROVIDER_HEADER};
        if headers.contains_key(TARGET_PROVIDER_HEADER)
            || headers.contains_key(FINGERPRINT_PROTOCOL_HEADER)
        {
            Self::Probe
        } else if stream && !compact && path == "/v1/responses" {
            Self::Stream {
                requested_098: sampling(input.get("top_p")) == TopP::Point98,
                sent_098: sampling(wire.get("top_p")) == TopP::Point98,
            }
        } else {
            Self::Off
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Access {
    #[default]
    Missing,
    Standard,
    Null,
    Empty,
    Other,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum TopP {
    #[default]
    Missing,
    #[serde(rename = "1")]
    One,
    #[serde(rename = "0.98")]
    Point98,
    Other,
}

fn sampling(v: Option<&Value>) -> TopP {
    match v {
        None => TopP::Missing,
        Some(v) if v.as_f64() == Some(0.98) || v == "0.98" => TopP::Point98,
        Some(v) if v.as_f64() == Some(1.) || v == "1" || v == "1.0" => TopP::One,
        _ => TopP::Other,
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Receipt {
    access: Access,
    top_p: TopP,
    requested_098: bool,
    sent_098: bool,
}

#[derive(Debug, Default)]
pub(crate) struct Tracker {
    pub(crate) policy: Policy,
    id: Option<String>,
    created: bool,
    mixed: bool,
    receipt: Option<Receipt>,
}

impl Tracker {
    pub(crate) fn new(policy: Policy) -> Self {
        Self {
            policy,
            ..Default::default()
        }
    }
    pub(crate) fn receipt(&self) -> Option<Receipt> {
        self.receipt.filter(|_| !self.mixed)
    }

    pub(crate) fn observe(&mut self, kind: &str, payload: &Value) {
        let Policy::Stream {
            requested_098,
            sent_098,
        } = self.policy
        else {
            return;
        };
        let Some(response) = payload.get("response").and_then(Value::as_object) else {
            return;
        };
        if self.mixed {
            return;
        }
        if kind == "response.created" && std::mem::replace(&mut self.created, true) {
            self.mixed = true;
            return;
        }
        if let Some(id) = response
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        {
            if id.len() > 512 || self.id.as_deref().is_some_and(|known| known != id) {
                self.mixed = true;
                return;
            }
            self.id.get_or_insert_with(|| id.to_owned());
        }
        let r = self.receipt.get_or_insert(Receipt {
            requested_098,
            sent_098,
            ..Default::default()
        });
        // Preserve hits across stages. Otherwise use the last present value.
        if r.access != Access::Null {
            r.access = match response.get("access_programs") {
                None => r.access,
                Some(Value::Null) => Access::Null,
                Some(Value::Object(m)) if m.is_empty() => Access::Empty,
                Some(Value::Object(m)) if m.get("cyber").is_some_and(|v| v == "standard") => {
                    Access::Standard
                }
                _ => Access::Other,
            };
        }
        if r.top_p != TopP::Point98 && response.contains_key("top_p") {
            r.top_p = sampling(response.get("top_p"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observability::stream::StreamStats;
    use serde_json::json;

    #[test]
    fn lifecycle_retains_hits_once_without_content() {
        let mut stats = StreamStats::new("one");
        stats.gaps.configure(Policy::new(
            "/v1/responses",
            true,
            false,
            &Default::default(),
            &json!({"top_p":0.98}),
            &json!({}),
        ));
        stats.observe_semantic_output(
            "response.created",
            &json!({"response":{"id":"secret", "access_programs":null,"input":"prompt"}}),
        );
        stats.observe_semantic_output(
            "response.in_progress",
            &json!({"response":{"top_p":"0.98"}}),
        );
        stats.observe_semantic_output(
            "response.completed",
            &json!({"response":{"id":"secret", "access_programs":{"cyber":"standard"},"top_p":1}}),
        );
        assert_eq!(
            json!(stats.transport_timing())["passive"],
            json!({"access":"null","top_p":"0.98","requested_098":true,"sent_098":false})
        );
        stats.observe_semantic_output("response.done", &json!({"response":{"id":"other"}}));
        assert!(json!(stats.transport_timing()).get("passive").is_none());
    }

    #[test]
    fn probes_deltas_and_absent_fields_are_not_hits() {
        let mut stats = StreamStats::new("new");
        stats.gaps.configure(Policy::Probe);
        let frame = json!({"response":{"access_programs":null,"top_p":0.98}});
        stats.observe_semantic_output("response.created", &frame);
        assert_eq!(json!(stats.transport_timing())["probe"], true);
        assert!(json!(stats.transport_timing()).get("passive").is_none());
        stats.gaps.configure(Policy::new(
            "/v1/responses",
            true,
            false,
            &Default::default(),
            &Value::Null,
            &json!({"top_p":"0.98"}),
        ));
        stats.observe_semantic_output("response.output_text.delta", &frame);
        stats.observe_semantic_output("response.created", &json!({"response":{}}));
        assert_eq!(
            json!(stats.transport_timing())["passive"],
            json!({"access":"missing","top_p":"missing","requested_098":false,"sent_098":true})
        );
        stats.observe_semantic_output(
            "response.in_progress",
            &json!({"response":{"access_programs":{},"top_p":0.981}}),
        );
        assert_eq!(
            json!(stats.transport_timing())["passive"]["access"],
            "empty"
        );
        assert_eq!(json!(stats.transport_timing())["passive"]["top_p"], "other");
        stats.observe_semantic_output("response.created", &frame);
        assert!(json!(stats.transport_timing()).get("passive").is_none());
    }
}
