//! Some relays prime the stream with a single space in an assistant message,
//! then replace that unfinished item at output index zero. Only remove frames
//! belonging to the abandoned placeholder. Keep interleaved metadata intact.
use super::processor::frame_is_comment_only;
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
    Matched,
    Off,
}

#[derive(Default)]
pub(crate) struct Priming {
    state: State,
    data_index: usize,
    discard: Vec<usize>,
}

impl Priming {
    pub(crate) fn interrupt(&mut self) {
        if !matches!(self.state, State::Matched) {
            self.state = State::Off;
        }
    }

    pub(crate) fn observe(&mut self, kind: &str, e: &Value) {
        // Guarded relays send keepalives separately or suppress them.
        if matches!(self.state, State::Off | State::Matched) || kind == "keepalive" {
            return;
        }
        let index = self.data_index;
        self.data_index += 1;
        let same_part =
            |id: &str| e["item_id"] == id && e["output_index"] == 0 && e["content_index"] == 0;
        let item = &e["item"];
        self.state = match (std::mem::take(&mut self.state), kind) {
            (State::Start, "response.created")
                if e["response"]["id"]
                    .as_str()
                    .is_some_and(|id| id.starts_with("resp_ka_")) =>
            {
                State::Message
            }
            (State::Message, "response.output_item.added")
                if e["output_index"] == 0
                    && item["type"] == "message"
                    && item["role"] == "assistant"
                    && item["status"] == "in_progress"
                    && item["phase"].is_null()
                    && item["content"].as_array().is_some_and(Vec::is_empty) =>
            {
                match item["id"].as_str() {
                    Some(id) if id.starts_with("msg_") && id.len() <= 64 => {
                        self.discard.push(index);
                        State::Part(id.to_owned())
                    }
                    _ => State::Off,
                }
            }
            (State::Part(id), "response.content_part.added")
                if same_part(&id)
                    && e["part"]["type"] == "output_text"
                    && e["part"]["text"] == "" =>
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
                if e["output_index"] == 0
                    && item["id"]
                        .as_str()
                        .is_some_and(|next| !next.is_empty() && next != id) =>
            {
                State::Matched
            }
            (state @ State::Pending(_), "response.output_text.delta")
                if e["delta"] == ""
                    && e["output_index"] == 0
                    && e["content_index"] == 0
                    && e.get("SSE-Keep-Alive").is_some() =>
            {
                self.discard.push(index);
                state
            }
            // Any continuation or end of the text/item prevents removal.
            // The relay may interleave unrelated lifecycle or media events.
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

    pub(crate) fn strip_abandoned(&self, wires: &mut Vec<Bytes>) -> usize {
        if !matches!(self.state, State::Matched) {
            return 0;
        }
        let mut discard = self.discard.iter().copied().peekable();
        let mut index = 0;
        let before = wires.len();
        wires.retain(|wire| {
            if discard.peek().is_none() || frame_is_comment_only(wire) {
                return true;
            }
            let remove = discard.next_if_eq(&index).is_some();
            index += 1;
            !remove
        });
        before - wires.len()
    }
}
