//! Some relays start an assistant item with a single space, then abandon
//! it and restart output index zero. Codex shows the unfinished item between
//! tools. Only recognize this exact prefix, using already parsed events.
use super::processor::frame_is_comment_only;
use bytes::Bytes;
use serde_json::Value;

#[derive(Default)]
pub(crate) enum Priming {
    #[default]
    Start,
    Progress,
    Message,
    Part(String),
    Space(String),
    Restart(String, usize),
    Replacement(String, usize),
    Matched(usize),
    Off,
}

impl Priming {
    pub(crate) fn interrupt(&mut self) {
        if !matches!(self, Self::Matched(_)) {
            *self = Self::Off;
        }
    }

    pub(crate) fn observe(&mut self, kind: &str, e: &Value) {
        if matches!(self, Self::Off | Self::Matched(_)) {
            return;
        }
        let same_part =
            |id: &str| e["item_id"] == id && e["output_index"] == 0 && e["content_index"] == 0;
        let ka = || {
            e["response"]["id"]
                .as_str()
                .is_some_and(|id| id.starts_with("resp_ka_"))
        };
        let item = &e["item"];
        *self = match (std::mem::take(self), kind) {
            // The guarded relay sends these separately or suppresses them.
            (state, "keepalive") if super::events::is_canonical_keepalive(e) => state,
            (Self::Start, "response.created") if ka() => Self::Progress,
            (Self::Progress, "response.in_progress") if ka() => Self::Message,
            (Self::Message, "response.output_item.added")
                if e["output_index"] == 0
                    && item["type"] == "message"
                    && item["role"] == "assistant"
                    && item["status"] == "in_progress"
                    && item["phase"].is_null()
                    && item["content"].as_array().is_some_and(Vec::is_empty) =>
            {
                match item["id"].as_str() {
                    Some(id) if id.starts_with("msg_") && id.len() <= 64 => {
                        Self::Part(id.to_owned())
                    }
                    _ => Self::Off,
                }
            }
            (Self::Part(id), "response.content_part.added")
                if same_part(&id)
                    && e["part"]["type"] == "output_text"
                    && e["part"]["text"] == "" =>
            {
                Self::Space(id)
            }
            (Self::Space(id), "response.output_text.delta")
                if same_part(&id) && e["delta"] == " " =>
            {
                Self::Restart(id, 3)
            }
            (Self::Restart(id, n), "response.output_text.delta")
                if e["delta"] == ""
                    && e["output_index"] == 0
                    && e["content_index"] == 0
                    && e.get("SSE-Keep-Alive").is_some() =>
            {
                Self::Restart(id, n + 1)
            }
            (Self::Restart(id, n), "response.in_progress") if ka() => Self::Replacement(id, n),
            (Self::Replacement(id, n), "response.output_item.added")
                if e["output_index"] == 0
                    && item["id"]
                        .as_str()
                        .is_some_and(|next| !next.is_empty() && next != id) =>
            {
                Self::Matched(n)
            }
            _ => Self::Off,
        };
    }

    // Count only data events. Heartbeat comments may appear anywhere in
    // the prefix and must survive unchanged, including between empty deltas.
    pub(crate) fn strip_abandoned(&self, wires: &mut Vec<Bytes>) -> usize {
        let Self::Matched(n) = *self else {
            return 0;
        };
        let mut data_index = 0;
        let before = wires.len();
        wires.retain(|wire| {
            if data_index >= 2 + n || frame_is_comment_only(wire) {
                return true;
            }
            data_index += 1;
            data_index <= 2
        });
        before - wires.len()
    }
}
