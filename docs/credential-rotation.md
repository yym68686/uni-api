# Versioned ingress credentials

Managed instances consume a monotonic credential policy alongside the current routing bundle. The existing key ID remains the caller ID. Versions share the same caller object, dispatch plan, limits and billing history. New versions are limited to inference and their own model directory. A retirement applies to new authentication immediately on installation. Existing replies keep their admission lease until the response body is released.

A successful GET /v1/credential-status reports the caller ID, version ID, scope and both applied revisions for the presented credential. It never dispatches inference. Authenticated runtime sync reports the process boot ID, accepted IDs, activity, completed business replies and errors. Model reads and status checks do not count as completed business requests.

Provision the new control receiver first. Pin UNI_API_MANAGED_ADMIN_ID to the configured administrator ID and UNI_API_MANAGEMENT_CALLER_ID to the observation caller ID. Use independent random service secrets in UNI_API_RUNTIME_CONFIG_TOKEN, UNI_API_MANAGEMENT_TOKEN, UNI_API_CONFIG_ACCESS_TOKEN, FACTS_INGEST_TOKEN and UNI_API_CONTROL_RESTORE_TOKEN. The same secrets must be configured on the receiving service with the appropriate roles. Never send them to a consumer. The dedicated bootstrap requires a policy from an authenticated controller and disallows local seeding.

Keep the policy and its revocation history when restoring a routing configuration. After a rotation use compatible versions only. A deployment without managed synchronization retains the legacy configuration behavior.

The PostgreSQL upgrade test accepts TEST_GATEWAY_DATABASE_URL pointing to a disposable database. It runs inside a rolled back transaction. The SQLite migration and cost test uses an isolated temporary file.
