# Routing health and retries

Each gateway process keeps an in-memory health table. A failure can change
eligibility for later selections. Requests already sent continue running.
The retry policy separately decides whether to send another attempt. A local
failure before output can use a remaining attempt. A committed stream cannot
be replayed.

## Evidence and scope

| Evidence | Scope |
| --- | --- |
| HTTP 400, 413, validation 422, content policy, missing history objects, local response limits or gateway preparation errors | Current request only |
| Unsupported endpoint, method rejection, Messages dispatch denial, otherwise unclassified 403, 404 or 410 | Provider, upstream model and endpoint |
| Explicit model unavailable | Provider and upstream model, eligible for circuit votes |
| Transient upstream fault such as a 503 | Provider and upstream model, no circuit votes |
| Rejected credential or exhausted account balance on a multi-key provider | Affected key on that provider |
| 429 or an explicit rate limit on a multi-key provider | Affected key and upstream model on that provider |
| Credential, account or rate error on a single-key provider | Provider and upstream model |

The classifier checks structured error codes and recognized messages. For
example, a Messages 403 carrying INSUFFICIENT_BALANCE follows the balance rule.
The same status with content_policy_violation leaves the route available.
The gateway tags its own buffer failures internally. Upstream text cannot
supply these tags.

Public aliases resolving to the same upstream model share its health within
the same provider identity. Identity includes the destination, engine and
credential configuration. A late failure for a replaced destination cannot
block the new destination under the same provider name. Key rotation aliases
retain the configured credential bucket.

## Timing and selection

- The provider setting `cooldown_period` takes precedence over the global
  setting. The default is zero. A positive value enables provider/model and
  endpoint cooldown when an alternative route exists. Zero also disables
  model circuit voting. It leaves independent key timers in effect.
- The model circuit opens after `PROVIDER_MODEL_CIRCUIT_FAILURE_THRESHOLD`
  distinct failed requests (default 3, zero disables) within
  `PROVIDER_MODEL_CIRCUIT_WINDOW_SECONDS` (120). A successful business
  request clears pending votes. The circuit can open even on a sole provider.
  Each request instance votes at most once per provider/model, including
  retries. Client-supplied IDs can repeat.
- An open circuit lasts `PROVIDER_MODEL_CIRCUIT_OPEN_SECONDS` (300). Ordinary
  cooldown and circuit timers expire independently. A shorter block leaves
  a longer one intact. Selection checks live deadlines, including for repairs.
- For multiple keys, `api_key_cooldown_period` defaults to zero. A rejected
  key is still avoided for that request. Rate and quota timers retain their
  defaults of 1,800 and 21,600 seconds respectively when absent or zero.
  Set `api_key_rate_limit_cooldown_period` or `api_key_quota_cooldown_period`
  to a positive number to override. A valid upstream wait hint may extend
  a rate timer.
- A credential-specific failure can try an available sibling key under the
  original retry budget. This consumes an attempt and preserves the next
  fallback candidate. Rate admission, 400 and 413 rules, output commit,
  and the attempt ceiling still apply. The channel catalog reports
  `keys_cooldown` if all keys are blocked.
- Targeted requests with `X-Uni-API-Provider` consult live blocks but do
  not start or clear business cooldowns or votes. They still use real
  dispatch and rate accounting.

### Recovery when no peer can dispatch

When selection encounters a soft service cooldown, it checks other eligible
providers for a live route, a usable credential and available rate capacity
without consuming an admission. If none is ready, new business traffic may
try the affected route after two seconds. Each process admits at most one
such request per provider and upstream model at a time, no more often than
once every two seconds. A request can claim at most one trial. Success
clears that soft block. Cancellation releases the slot. No periodic paid
probes are scheduled.

This does not bypass model circuits, endpoint restrictions, authorization,
quota, rate limits, key rotation or the original retry and output rules.
A free-text rate hint longer than one day falls back to the configured
timer. The gateway still respects explicit upstream throttling.

## Investigation

Filter trace facts by `stage = 'cooldown_hit'`. Join
`trace_detail.cooldown_id` to the `cooldown_started` fact from the same
instance. Check `cooldown_scope`, `failure_class`, `expires_at_ms` and the
originating attempt ID. The start also records the duration and vote count.
A key hit can be followed by a successful send through a sibling key.
Use routing attempts and final request facts for the user-visible outcome.
The trace carries no key value, request body or raw error text.

Run `cargo test --locked`, then `cargo build --locked` and
`python3 tests/http/verify_cooldown_scope.py target/debug/uni-api-front`
for isolated regression cases.
