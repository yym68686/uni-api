pub(crate) mod collect;
pub(crate) mod compaction;
pub(crate) mod events;
pub(crate) mod item_ids;
pub(crate) mod media;
pub(crate) mod missing_item;
pub(crate) mod passthrough;
pub(crate) mod priming;
pub(crate) mod processor;
pub(crate) mod usage;

// These are gateway budget decisions, never inferred from upstream error text.
pub(crate) const PRECOMMIT_ITEM_LIMIT: &str = "responses_precommit_item_limit";
pub(crate) const PRECOMMIT_BYTE_LIMIT: &str = "responses_precommit_byte_limit";

pub(crate) const PRECOMMIT_EVENT_LIMIT: &str = "responses_precommit_event_byte_limit";
pub(crate) const STREAM_EVENT_LIMIT: &str = "responses_stream_event_byte_limit";
pub(crate) const STREAM_RESOURCE: &str = "responses_stream_resource_limit";

pub(crate) const PRECOMMIT_RESOURCE: &str = "responses_precommit_resource_limit";

pub(crate) fn is_precommit_limit(reason: Option<&str>) -> bool {
    matches!(
        reason,
        Some(
            PRECOMMIT_ITEM_LIMIT
                | PRECOMMIT_BYTE_LIMIT
                | PRECOMMIT_EVENT_LIMIT
                | PRECOMMIT_RESOURCE
        )
    )
}
