//! Some relays start an assistant item with a single space, then abandon
//! it and restart output index zero. Codex shows the unfinished item between
//! tools. Only recognize this exact prefix, using already parsed events.
use serde_json::Value;
use std::ops::Range;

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
            (Self::Start, "keepalive") if super::events::is_canonical_keepalive(e) => Self::Start,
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

    // Before the replacement, each matched data event occupies exactly one
    // buffer slot. Keep created, both progress events and all real output.
    pub(crate) fn abandoned_range(&self, slots: usize) -> Option<Range<usize>> {
        match *self {
            Self::Matched(n) if slots >= n + 4 => Some(2..2 + n),
            _ => None,
        }
    }
}
