# All upstream HTTP 400 fallback

`preferences.unknown_upstream_400_retries` is the source-global 0–99 extra-channel
allowance. The persisted name remains unchanged for compatibility; it now
applies uniformly to upstream HTTP 400s rather than an error-message allowlist.
The default remains 0, so a release does not change production intent. An
attempt that succeeds ends fallback early; the configured count is a ceiling,
not a promise to dispatch that many extra requests. This budget is independent
of the caller key's `AUTO_RETRY` setting. The existing cap of 100 total attempts
and eligible channel availability still apply.

The policy uses upstream/protocol outcome status and the response commit
boundary, not error text, envelope fields, model, tool names, encrypted history,
or request-body features. It covers any upstream HTTP 400 and recognized SSE
semantic 400 that fails before substantive output is committed. The original
logical request is not repaired, stripped, truncated, or otherwise rewritten
for a retry. Each channel still uses its normal request compiler.

No retry occurs for local gateway validation, an explicitly targeted provider,
or a failure after substantive text/tool output has been committed; replaying
after output could duplicate work and cannot replace an already-started client
response. Existing opaque native streams retain their established commit
contract. Cooling or unavailable channels do not consume the extra allowance,
and a failed channel is not revisited under a second key. This policy does not
add a global provider/key cooldown or convert 400 into 502. Raw attempt and
billing status remain 400 (an SSE semantic 400 may have upstream HTTP 200); if
no eligible channel succeeds, the request ends with 400.

Tiny all-zero Responses audio deltas used as stream-priming markers are not
substantive output. A later failure can still advance to the next route if no
real output has been sent. After genuine output, upstream semantic failures
end the native stream with a sanitized SSE failure terminal, without replaying the
request or forwarding the original provider error body.

The console exposes this setting only when the gateway advertises
`all_upstream_400_retries`; it will not silently restore nonzero intent to an
older gateway. Existing persisted settings are preserved. The bootstrap header
`X-Uni-All-Upstream-400-Retries: 1` signals that capability during restore.
The gateway advertises the maximum in `all_upstream_400_retries_max` and sends
`X-Uni-All-Upstream-400-Retries-Max` at boot. A retained value above 3 is not
issued to a gateway that cannot honor it.

Fast and Ultrafast Responses routing is a separate policy enabled by default.
It tries verified channels for the requested tier first, then uses the ordinary
channel order without forwarding the tier. A structured rejection of
`service_tier` on an accelerated attempt can advance that route before any
substantive output, within the normal `AUTO_RETRY` budget. Other 400s retain the
policy above. Setting `preferences.service_tier_routing: false` retains legacy
tier forwarding. Targeted probes and ordinary requests keep their existing
behavior. Regression coverage uses loopback providers only.

## Optional Responses tool schema compatibility

Set `preferences.tool_schema_compatibility` to `labels_only` globally or on a
provider. The default is `"off"`. A provider value overrides the global setting.
Remove the provider value to inherit. Both settings accept hot updates through
`/v1/channel-settings`.

```yaml
preferences:
  tool_schema_compatibility: labels_only
```

Each Responses generation attempt, including one converted from Chat, starts
with the original input and applies its own channel settings. After conversion
and overrides, the compiler removes only the exact string `__labels__` from
the top-level `parameters.required` of a function when all of these hold.

- `strict` is absent or false.
- The schema is an object with `additionalProperties: false` and a
  `properties` map that omits `__labels__`.
- `required` is an array of strings. Apart from the four schema fields above,
  only `title`, `description`, and `$comment` are allowed at that level.

Other required names keep their order. Nested schemas, tool calls, history,
non-function tools, compaction and non-Responses wires are unchanged.
The first attempt uses the same rule as later attempts. This setting adds
no retries and leaves the HTTP 400 budget unchanged.

A changed attempt emits a `tool_schema_repair` trace with
`tool_schema_repaired`, `tool_schema_repair_mode`, `tool_schema_repaired_count`
(number of functions) and `tool_schema_removed_required_count` (number of
entries). Counts apply to the individual attempt. The event omits tool names,
parameters and message content. Configuration previews never emit this event.
