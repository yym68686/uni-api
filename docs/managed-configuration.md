# Console-managed configuration

Managed configuration is opt-in. Deploy a compatible `uni-api-web` analytics
backend first. Use two variables to select the backend and authenticate:

| Name | Value |
| --- | --- |
| `UNI_API_MANAGED_CONFIG_URL` | Private analytics backend URL ending in `/v1/runtime-config/<source-id>` |
| `UNI_API_MANAGED_CONFIG_ADMIN_KEY` | The source's existing administrator key; provision through the deployment's secret mechanism |
| `UNI_API_MANAGED_ALLOW_LOCAL_SEED` | Optional; defaults to `true` for a source that has never been configured. Set `false` for an already migrated deployment. |

Use HTTPS if the control-plane endpoint crosses an untrusted network. The
loader does not follow redirects or use proxy environment variables. The key
is not inserted into the model key catalogue and does not grant additional
gateway authorization. A complete bundle must contain the currently
configured administrator as an administrator, in addition to the existing
business keys and providers. When the managed URL is unset, standalone startup
and existing `UNI_API_CONTROL_RESTORE_*` behavior are unchanged.

While waiting for a validated initial bundle the process is alive, but the
business port is closed. This works with TCP readiness checks. The gateway
polls for versions, validates the base and overlay together, and switches
them together. Once initialized, a network/validation/revision error leaves
the last good version serving; an empty replacement will wait instead of
using stale YAML. Cold boot does not depend on the old PVC. Other workload
data, including spool files and local databases, are not configuration
and are not copied.

Legacy management URLs keep their authorization and, in managed mode,
commit configuration to the console before installing the change locally.
`POST /v1/add_credits` requires an `Idempotency-Key` in managed mode; use the
same value for retries of the same credit operation. Credit changes are
durably deduplicated in PostgreSQL.

For migration, first compare the online export against the expected base and
rules, then validate a no-YAML replacement using a real business probe.
Confirm the replacement's `managed_config_revision` on
`/v1/channel-controls` using authorized credentials. Do not remove the old
storage or change routing based only on the process starting.

## Route checks before publication

The gateway rejects a draft or local managed commit with no mapped routes
with credentials. It reports reductions in mapped provider counts through
`route_capacity_reduced`. Set `UNI_API_PROTECTED_MODELS` to a comma-separated
list of public model names to reject removal of the last such route for an
existing protected model. These checks use configuration, not network
probes. On startup the published version is installed before evaluating a
pending draft. The guard cannot roll back an already published revocation.

## Optional offline boot

Leave this disabled unless the deployment has an independent source for
the current authorization and configuration revisions. Set all three
variables to enable recovery.

| Variable | Required value |
| --- | --- |
| `UNI_API_MANAGED_RECOVERY_DIR` | Absolute path to an existing private, writable persistent directory reserved for this deployment |
| `UNI_API_MANAGED_RECOVERY_KEY` | Dedicated random 32-byte key encoded as 64 hex characters, stored in the deployment secret manager |
| `UNI_API_MANAGED_RECOVERY_AUTHORITY` | Absolute path to a read-only file outside the cache, maintained independently of the gateway and its cache |

The authority file contains a JSON object with exactly three unsigned
integers. For example, `{"revision":2,"credential_revision":0,"upstream_generation":0}`
identifies published configuration 2 with both credential generations at 0.
Use actual current values. The independent publisher must invalidate or
advance this file on changes, including revocations, and withdraw the file
if it cannot attest the current state. A static copy of the cache's own
version would allow a stale authorization to survive a revocation.

A successful synchronization writes an atomic AES-256-GCM checkpoint in
`managed.v1`, bound to the managed URL and its credential. An unavailable
control plane during boot permits recovery only after authentication of
the checkpoint, an exact version match and validation of the restored
configuration. Rejected credentials, mismatched versions, corruption and
in-progress upstream rotation prevent offline recovery. While serving
from this checkpoint the gateway checks the independent authority on
requests and continues polling for a live synchronization. Missing or
changed authority blocks traffic until authorization is confirmed.
