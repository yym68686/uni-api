//! Some relays prime the stream with a single space in an assistant message,
//! then either start the real output at zero or finish the empty message and advance to
//! index one. Only the second form needs an index shift and terminal repair.
#[cfg(test)]
use bytes::Bytes;
use serde_json::Value;

#[derive(Default)]
enum State {
    #[default]
    Start,
    Message,
    Part(String),
    Space(String),
    Pending(String),
    Finished(String),
    Shift(String),
    Matched,
    Off,
}

#[derive(Default)]
pub(crate) struct Priming {
    state: State,
    keepalive_response: bool,
    placeholder_index: u64,
    discard: Vec<usize>,
}

impl Priming {
    fn observe(&mut self, kind: &str, e: &Value, index: usize) {
        // Use the actual buffer slot. Native and mixed routes retain different heartbeats.
        if !self.pending() || kind == "keepalive" {
            return;
        }
        let same_part = |id: &str| {
            e["item_id"] == id
                && e["output_index"] == self.placeholder_index
                && e["content_index"] == 0
        };
        let item = &e["item"];
        self.state = match (std::mem::take(&mut self.state), kind) {
            (State::Start, "response.created") => {
                self.keepalive_response = e["response"]["id"]
                    .as_str()
                    .is_some_and(|id| id.starts_with("resp_ka_"));
                State::Message
            }
            (State::Message, "response.output_item.added")
                if e["output_index"].is_u64()
                    && item["type"] == "message"
                    && item["role"] == "assistant"
                    && item["status"] == "in_progress"
                    && item["phase"].is_null()
                    && item["content"].as_array().is_some_and(Vec::is_empty) =>
            {
                match item["id"].as_str() {
                    Some(id) if id.starts_with("msg_") && id.len() <= 64 => {
                        self.placeholder_index = e["output_index"].as_u64().unwrap();
                        self.discard.push(index);
                        State::Part(id.to_owned())
                    }
                    _ => State::Off,
                }
            }
            (State::Part(id), "response.content_part.added")
                if same_part(&id)
                    && e["part"]["type"] == "output_text"
                    && e["part"]["text"] == ""
                    && unannotated(&e["part"]) =>
            {
                self.discard.push(index);
                State::Space(id)
            }
            (State::Space(id), "response.output_text.delta")
                if same_part(&id) && e["delta"] == " " =>
            {
                self.discard.push(index);
                State::Pending(id)
            }
            (State::Pending(id), "response.output_item.added")
                // Some relays park the first item at an out-of-order index
                // (observed 900) before starting the real stream at zero.
                if (self.keepalive_response || self.placeholder_index > 0)
                    && e["output_index"] == 0
                    && item["id"]
                        .as_str()
                        .is_some_and(|next| !next.is_empty() && next != id) =>
            {
                State::Matched
            }
            (state @ State::Pending(_), "response.output_text.delta")
                if e["delta"] == ""
                    && e["output_index"] == self.placeholder_index
                    && e["content_index"] == 0
                    && e.get("SSE-Keep-Alive").is_some() =>
            {
                self.discard.push(index);
                state
            }
            (State::Pending(id), "response.output_text.done" | "response.content_part.done")
                if same_part(&id)
                    && (if kind == "response.output_text.done" {
                        e["text"] == " "
                    } else {
                        blank_part(&e["part"])
                    }) =>
            {
                self.discard.push(index);
                State::Pending(id)
            }
            (State::Pending(id), "response.output_item.done")
                if self.placeholder_index == 0 && e["output_index"] == 0 && item["id"] == id && blank_message(item) =>
            {
                self.discard.push(index);
                State::Finished(id)
            }
            (State::Finished(id), "response.output_item.added")
                if e["output_index"] == 1
                    && item["id"]
                        .as_str()
                        .is_some_and(|next| !next.is_empty() && next != id) =>
            {
                State::Shift(id)
            }
            // Any other continuation, including real text after a leading
            // space, leaves the entire original stream intact.
            (
                _,
                "response.created" | "response.output_item.added" | "response.output_item.done",
            ) => State::Off,
            (_, event)
                if event.starts_with("response.output_text.")
                    || event.starts_with("response.content_part.")
                    || event.starts_with("response.refusal.") =>
            {
                State::Off
            }
            (state, _)
                if !super::events::is_reasoning_progress(kind, e)
                    && !super::events::has_real_output(kind, e) =>
            {
                state
            }
            _ => State::Off,
        };
    }

    pub(crate) fn shifting(&self) -> bool {
        matches!(self.state, State::Shift(_))
    }

    pub(crate) fn matched(&self) -> bool {
        matches!(self.state, State::Matched | State::Shift(_))
    }

    pub(crate) fn pending(&self) -> bool {
        !matches!(self.state, State::Off | State::Matched | State::Shift(_))
    }

    pub(crate) fn normalize(&mut self, kind: &str, e: &mut Value, slot: Option<usize>) -> bool {
        if let Some(index) = slot {
            self.observe(kind, e, index);
        }
        let State::Shift(id) = &self.state else {
            return false;
        };
        let mut changed = false;
        if let Some(index) = e["output_index"].as_u64().filter(|n| *n > 0) {
            e["output_index"] = (index - 1).into();
            changed = true;
        }
        if let Some(output) = e
            .pointer_mut("/response/output")
            .and_then(Value::as_array_mut)
        {
            if output
                .first()
                .is_some_and(|item| item["id"] == id.as_str() && blank_message(item))
            {
                output.remove(0);
                changed = true;
            }
        }
        changed
    }

    pub(crate) fn discard_candidate(&self, slot: usize) -> bool {
        self.discard.last() == Some(&slot)
    }
    pub(crate) fn discarded(&self) -> usize {
        if self.matched() {
            self.discard.len()
        } else {
            0
        }
    }

    #[cfg(test)]
    pub(crate) fn strip_placeholder(&self, wires: &mut Vec<Bytes>) -> usize {
        if !self.matched() {
            return 0;
        }
        let mut discard = self.discard.iter().copied().peekable();
        let mut index = 0;
        let before = wires.len();
        wires.retain(|_| {
            let remove = discard.next_if_eq(&index).is_some();
            index += 1;
            !remove
        });
        before - wires.len()
    }
}

// A finished placeholder has no displayable content, annotations or explicit
// message phase. Preserve refusals, annotated content and intentional whitespace.
fn unannotated(part: &Value) -> bool {
    part["annotations"].is_null() || part["annotations"].as_array().is_some_and(Vec::is_empty)
}

fn blank_part(part: &Value) -> bool {
    part["type"] == "output_text" && part["text"] == " " && unannotated(part)
}

fn blank_message(item: &Value) -> bool {
    item["type"] == "message"
        && item["role"] == "assistant"
        && item["status"] == "completed"
        && item["phase"].is_null()
        && item["content"]
            .as_array()
            .is_some_and(|parts| parts.len() == 1 && blank_part(&parts[0]))
}

pub(crate) fn normalize_json(payload: &mut Value) -> bool {
    let Some(items) = payload.get_mut("output").and_then(Value::as_array_mut) else {
        return false;
    };
    if items.len() > 1
        && blank_message(&items[0])
        && items[1..].iter().any(super::events::item_has_output)
    {
        items.remove(0);
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn blank() -> Value {
        json!({"id":"msg_prime","role":"assistant","type":"message","status":"completed",
               "content":[{"type":"output_text","text":" ","annotations":[]}]})
    }

    #[test]
    fn completed_prefix_requires_a_matching_successor_and_preserves_real_messages() {
        let events = [
            json!({"type":"response.created","response":{}}),
            json!({"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"msg_prime","role":"assistant","status":"in_progress","content":[]}}),
            json!({"type":"response.content_part.added","output_index":0,"content_index":0,"item_id":"msg_prime","part":{"type":"output_text","text":""}}),
            json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"item_id":"msg_prime","delta":" "}),
            json!({"type":"response.output_text.done","output_index":0,"content_index":0,"item_id":"msg_prime","text":" "}),
            json!({"type":"response.content_part.done","output_index":0,"content_index":0,"item_id":"msg_prime","part":blank()["content"][0]}),
            json!({"type":"response.output_item.done","output_index":0,"item":blank()}),
            json!({"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_real","name":"lookup"}}),
        ];
        let check = |events: &[Value], matched: bool| {
            let mut priming = Priming::default();
            let mut wires = Vec::new();
            for (i, e) in events.iter().enumerate() {
                let mut value = e.clone();
                let rewritten = priming.normalize(e["type"].as_str().unwrap(), &mut value, Some(i));
                if matched && i == 7 {
                    assert!(rewritten);
                    assert_eq!(value["output_index"], 0);
                } else {
                    assert!(!rewritten);
                    assert_eq!(value, *e);
                }
                wires.push(Bytes::from(i.to_string()));
            }
            assert_eq!(
                priming.strip_placeholder(&mut wires),
                if matched { 6 } else { 0 }
            );
            if matched {
                assert_eq!(wires.concat(), b"07");
            }
        };
        check(&events, true);
        check(&events[..7], false);
        for (i, path, value) in [
            (1, "/item/phase", json!("commentary")),
            (2, "/part/annotations", json!([{"type":"file_citation"}])),
            (3, "/delta", json!(" real")),
            (4, "/text", json!(" real")),
            (5, "/part/text", json!(" real")),
            (6, "/item/id", json!("msg_another")),
            (6, "/item/phase", json!("final_answer")),
            (
                6,
                "/item/content/0/annotations",
                json!([{"type":"file_citation"}]),
            ),
            (7, "/output_index", json!(2)),
            (7, "/item/id", json!("msg_prime")),
        ] {
            let mut variant = events.clone();
            let (parent, field) = path.rsplit_once('/').unwrap();
            variant[i].pointer_mut(parent).unwrap()[field] = value;
            check(&variant, false);
        }
        let mut leading_space = events.to_vec();
        leading_space.insert(4, events[3].clone());
        leading_space[4]["delta"] = json!("real");
        check(&leading_space, false);
    }

    #[test]
    fn json_only_removes_a_leading_placeholder_before_substantive_output() {
        let tool =
            json!({"type":"function_call","id":"fc_real","name":"lookup","call_id":"call_ok"});
        let mut payload = json!({"output":[blank(),tool],"usage":{"output_tokens":9}});
        assert!(normalize_json(&mut payload));
        assert_eq!(
            payload,
            json!({"output":[tool],"usage":{"output_tokens":9}})
        );
        assert!(!normalize_json(&mut payload));
        for mut value in [
            json!({"output":[blank()]}),
            json!({"output":[tool,blank()]}),
            json!({"output":[blank(),blank()]}),
        ] {
            let original = value.clone();
            assert!(!normalize_json(&mut value));
            assert_eq!(value, original);
        }
    }
}
