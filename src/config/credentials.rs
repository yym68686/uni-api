//! Versioned ingress credentials for managed gateways. The existing caller owns
//! routing, rate admission, cost and history. A version never adds a caller.
use crate::api::{gateway, platform::json_response};
use crate::config::snapshot::Snapshot;
use crate::routing::{access::extract_api_key, catalog::key_id};
use crate::storage::facts::{instance_id, new_event_id, now_ms};
use axum::{
    body::Body,
    extract::Request,
    http::{HeaderValue, Method, Response, StatusCode},
};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use bytes::Bytes;
use http_body::{Body as HttpBody, Frame, SizeHint};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
};

#[derive(Clone, Default, Deserialize, Serialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Policy {
    pub revision: u64,
    #[serde(default)]
    versions: Vec<Version>,
    // Tombstones are never rolled back with a historical routing bundle.
    #[serde(default)]
    retired: BTreeSet<String>,
}

#[derive(Clone, Deserialize, Serialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
struct Version {
    binding: String,
    caller_id: String,
    credential_id: String,
    verifier: String,
}

fn verifier(token: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"uni-api/inference/v1\0");
    h.update(token.as_bytes());
    hex::encode(h.finalize())
}

fn valid_hash(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

fn valid_caller(value: &str) -> bool {
    value.strip_prefix("key-").is_some_and(valid_hash)
}

#[derive(Default, Clone, Serialize)]
struct Activity {
    requests: u64,
    completed: u64,
    rejected: u64,
    failed: u64,
    last_used_ms: i64,
    in_flight: u64,
}

#[derive(Default)]
struct Registry {
    policy: Policy,
    activity: BTreeMap<String, Activity>,
}

#[derive(Clone)]
pub(crate) struct Credentials {
    inner: Arc<Mutex<Registry>>,
    boot: Arc<str>,
    management: Option<(String, String)>,
    configuration: Option<(String, String)>,
}

impl Credentials {
    pub fn new(management: Option<(String, String)>) -> Result<Self, String> {
        if management
            .as_ref()
            .is_some_and(|(id, token)| !valid_caller(id) || token.len() < 32)
        {
            return Err("invalid management credential configuration".to_owned());
        }
        Ok(Self {
            inner: Arc::default(),
            boot: new_event_id("gateway").into(),
            configuration: None,
            management: management.map(|(id, token)| (id, verifier(&token))),
        })
    }

    pub fn with_configuration(mut self, id: String, token: String) -> Result<Self, String> {
        let digest = verifier(&token);
        if !valid_caller(&id)
            || token.len() < 32
            || self.management.as_ref().is_none_or(|(_, h)| h == &digest)
        {
            return Err("invalid configuration access binding".to_owned());
        }
        self.configuration = Some((id, digest));
        Ok(self)
    }

    pub(super) fn policy(&self) -> Policy {
        self.inner.lock().unwrap().policy.clone()
    }

    pub fn install(&self, policy: Policy) -> Result<(), ()> {
        let mut state = self.inner.lock().unwrap();
        let old = &state.policy;
        if *old == policy {
            return Ok(());
        }
        if policy.revision <= old.revision || !old.retired.is_subset(&policy.retired) {
            return Err(());
        }
        let mut ids = BTreeSet::new();
        let mut hashes = BTreeSet::new();
        let mut counts = BTreeMap::new();
        for v in &policy.versions {
            let count = counts.entry((&v.caller_id, &v.binding)).or_insert(
                if policy.retired.contains(&v.caller_id) {
                    0
                } else {
                    1
                },
            );
            *count += 1;
            if v.binding.is_empty()
                || v.binding.len() > 128
                || !valid_caller(&v.caller_id)
                || !valid_hash(&v.verifier)
                || !valid_hash(&v.credential_id)
                || v.credential_id == v.verifier
                || !ids.insert(&v.credential_id)
                || !hashes.insert(&v.verifier)
                || policy.retired.contains(&v.credential_id)
                || policy.retired.contains(&v.verifier)
                || *count > 2
                || self
                    .management
                    .as_ref()
                    .is_some_and(|(_, h)| v.verifier == *h)
                || self
                    .configuration
                    .as_ref()
                    .is_some_and(|(_, h)| v.verifier == *h)
                || old.versions.iter().any(|prior| {
                    (prior.credential_id == v.credential_id || prior.verifier == v.verifier)
                        && prior != v
                })
            {
                return Err(());
            }
        }
        for prev in &old.versions {
            if !ids.contains(&prev.credential_id)
                && (!policy.retired.contains(&prev.credential_id)
                    || !policy.retired.contains(&prev.verifier))
            {
                return Err(());
            }
        }
        state.policy = policy;
        Ok(())
    }

    pub fn report(
        &self,
        snapshot: Option<&Snapshot>,
        applied: u64,
        upstream: serde_json::Value,
    ) -> String {
        let state = self.inner.lock().unwrap();
        let mut accepted = BTreeSet::new();
        let mut callers = BTreeSet::new();
        let mut elevated = BTreeSet::new();
        if let Some(snapshot) = snapshot {
            for token in snapshot.api_key_order.iter() {
                if let Some(key) = snapshot.caller(token) {
                    let id = key_id(token);
                    if crate::routing::catalog::can_inspect_all(snapshot, key)
                        || key.role.to_ascii_lowercase().contains("admin")
                    {
                        elevated.insert(id.clone());
                    }
                    if !state.policy.retired.contains(&id) {
                        accepted.insert(id.clone());
                    }
                    callers.insert(id);
                }
            }
        }
        for version in &state.policy.versions {
            if callers.contains(&version.caller_id) {
                accepted.insert(version.credential_id.clone());
            }
        }
        let activity: BTreeMap<_, _> = accepted
            .iter()
            .map(|id| (id, state.activity.get(id).cloned().unwrap_or_default()))
            .chain(
                state
                    .activity
                    .iter()
                    .filter(|(id, a)| a.in_flight > 0 && !accepted.contains(*id))
                    .map(|(id, a)| (id, a.clone())),
            )
            .collect();
        let report = json!({"protocol":1,"upstream":upstream,"boot_id":self.boot.as_ref(),"instance_id":std::env::var("HOSTNAME").unwrap_or_else(|_|instance_id()),
            "revision":state.policy.revision,"applied_revision":applied,"accepted":accepted,
            "elevated":elevated,"activity":activity,"management_caller":self.management.as_ref().map(|v|&v.0),"config_admin":self.configuration.as_ref().map(|v|&v.0)});
        URL_SAFE_NO_PAD.encode(report.to_string())
    }

    // Resolve once, before tracing, idempotency, quotas and dispatch. Downstream
    // services only see the established policy selector, never the new secret.
    pub fn admit(
        &self,
        snapshot: &Snapshot,
        req: &mut Request,
        applied: u64,
    ) -> Result<Option<Lease>, Box<Response<Body>>> {
        let Some(token) = extract_api_key(req.headers()) else {
            return Ok(None);
        };
        let proof = verifier(&token);
        let path = req.uri().path().trim_end_matches('/');
        let inspect = req.method() == Method::GET && path == "/v1/credential-status";
        let inference = gateway::supports(req.method(), path)
            || (req.method() == Method::GET
                && matches!(path, "/v1/models" | "/v1/codex/models" | "/v1beta/models"));
        let targeted_diagnostic = targeted_diagnostic_request(req);
        let deny = || {
            Box::new(crate::transport::http::json_error(
                StatusCode::FORBIDDEN,
                "Invalid or unavailable credential",
            ))
        };
        let mut state = self.inner.lock().unwrap();
        let id = key_id(&token);
        if state.policy.retired.contains(&id) || state.policy.retired.contains(&proof) {
            return Err(deny());
        }
        let version = state.policy.versions.iter().find(|v| v.verifier == proof);
        let management = self.management.as_ref().filter(|(_, h)| h == &proof);
        let configuration = self.configuration.as_ref().filter(|(_, h)| h == &proof);
        let (caller_id, credential_id, scope) = if let Some(v) = version {
            if (!inference && !inspect)
                || req
                    .headers()
                    .keys()
                    .any(|n| n.as_str().starts_with("x-uni-api-"))
            {
                return Err(deny());
            }
            (
                v.caller_id.clone(),
                Some(v.credential_id.clone()),
                "inference",
            )
        } else if let Some((anchor, _)) = management {
            if inspect || inference && !targeted_diagnostic {
                return Err(deny());
            }
            (
                anchor.clone(),
                if targeted_diagnostic { None } else { Some(id) },
                if targeted_diagnostic {
                    "diagnostic"
                } else {
                    "management"
                },
            )
        } else if let Some((anchor, _)) = configuration {
            if inference || inspect {
                return Err(deny());
            }
            (anchor.clone(), Some(id), "management")
        } else {
            if !inference && !inspect {
                return Ok(None);
            }
            if snapshot.caller(&token).is_none() {
                return if inspect { Err(deny()) } else { Ok(None) };
            }
            (id.clone(), Some(id), "legacy")
        };
        if scope != "legacy" {
            let canonical = snapshot
                .api_key_order
                .iter()
                .find(|k| key_id(k) == caller_id && snapshot.caller(k).is_some())
                .ok_or_else(deny)?;
            if matches!(scope, "management" | "diagnostic")
                && !crate::routing::catalog::can_inspect_all(
                    snapshot,
                    snapshot.caller(canonical).unwrap(),
                )
            {
                return Err(deny());
            }
            let mut value =
                HeaderValue::from_str(&format!("Bearer {canonical}")).map_err(|_| deny())?;
            value.set_sensitive(true);
            req.headers_mut().remove("x-api-key");
            req.headers_mut().insert("authorization", value);
        }
        if inspect {
            let mut response = json_response(
                StatusCode::OK,
                json!({"caller_id":caller_id,"credential_id":credential_id,
                "scope":scope,"policy_revision":state.policy.revision,"applied_revision":applied}),
            );
            response
                .headers_mut()
                .insert("cache-control", HeaderValue::from_static("no-store"));
            return Err(Box::new(response));
        }
        if !inference {
            return Ok(None);
        }
        let activity_id = credential_id.clone().unwrap_or_else(|| caller_id.clone());
        let entry = state.activity.entry(activity_id.clone()).or_default();
        entry.requests = entry.requests.saturating_add(1);
        entry.last_used_ms = now_ms();
        entry.in_flight += 1;
        Ok(Some(Lease {
            inner: self.inner.clone(),
            id: activity_id,
            credential_id,
            business: gateway::supports(req.method(), req.uri().path().trim_end_matches('/')),
            status: None,
            complete: false,
        }))
    }
}

// The console's management credential may run only the protocols used for
// targeted channel checks. The route planner still validates the selected
// provider and protocol before choosing an upstream.
fn targeted_diagnostic_request(request: &Request) -> bool {
    if request.method() != Method::POST
        || !request
            .headers()
            .get(crate::routing::planner::TARGET_PROVIDER_HEADER)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| !value.is_empty() && value.len() <= 256 && !value.contains('/'))
    {
        return false;
    }
    let protocol = request
        .headers()
        .get(crate::routing::planner::FINGERPRINT_PROTOCOL_HEADER)
        .and_then(|value| value.to_str().ok());
    match (request.uri().path(), protocol) {
        ("/v1/responses", None | Some("endpoint-responses"))
        | ("/v1/chat/completions", Some("chat" | "endpoint-chat"))
        | ("/v1/messages", Some("endpoint-messages"))
        | ("/v1/systemone", Some("endpoint-systemone")) => true,
        (path, Some("gemini" | "endpoint-gemini")) => {
            request.uri().query() == Some("alt=sse")
                && crate::protocols::gemini::route(path)
                    .is_some_and(|(_, action)| action == "streamGenerateContent")
        }
        _ => false,
    }
}

pub(crate) struct Lease {
    inner: Arc<Mutex<Registry>>,
    id: String,
    credential_id: Option<String>,
    business: bool,
    status: Option<StatusCode>,
    complete: bool,
}
impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(activity) = self.inner.lock().unwrap().activity.get_mut(&self.id) {
            activity.in_flight -= 1;
            if self.business {
                match self.status {
                    Some(
                        StatusCode::UNAUTHORIZED
                        | StatusCode::FORBIDDEN
                        | StatusCode::TOO_MANY_REQUESTS,
                    ) => activity.rejected += 1,
                    Some(status) if status.is_success() && self.complete => activity.completed += 1,
                    Some(_) => activity.failed += 1,
                    None => {}
                }
            }
        }
    }
}
impl Lease {
    pub fn credential_id(&self) -> Option<&str> {
        self.credential_id.as_deref()
    }

    pub fn attach(mut self, body: Body, status: StatusCode) -> Body {
        self.status = Some(status);
        self.complete = body.is_end_stream();
        Body::new(LeasedBody { body, lease: self })
    }
}
struct LeasedBody {
    body: Body,
    lease: Lease,
}
impl HttpBody for LeasedBody {
    type Data = Bytes;
    type Error = axum::Error;
    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        let result = Pin::new(&mut self.body).poll_frame(cx);
        if matches!(&result, Poll::Ready(None))
            || (matches!(&result, Poll::Ready(Some(Ok(_)))) && self.body.is_end_stream())
        {
            self.lease.complete = true;
        }
        result
    }
    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::state::GatewayRuntime;

    fn request(token: &str, path: &str) -> Request {
        axum::http::Request::builder()
            .method(if path.ends_with("completions") {
                "POST"
            } else {
                "GET"
            })
            .uri(path)
            .header("Authorization", format!("Bearer {token}"))
            .body(Body::empty())
            .unwrap()
    }

    async fn fixture() -> (GatewayRuntime, Credentials, Policy) {
        let compiled=crate::config::compiler::compile_config_document(json!({
            "providers":[{"provider":"standard","base_url":"https://unused.invalid/v1/chat/completions","api":"provider-fixture","model":["m"]}],
            "api_keys":[{"api":"control-fixture","role":"admin","model":["standard/*"]},
                        {"api":"consumer-fixture","model":["standard/*"]}]
        }),true).unwrap();
        let runtime = GatewayRuntime::new();
        let snapshot = runtime
            .build_snapshot(GatewayRuntime::decode_snapshot(&compiled).unwrap())
            .await;
        *runtime.current.write().await = Some(snapshot);
        let control = key_id("control-fixture");
        let registry = Credentials::new(Some((control, "a".repeat(36)))).unwrap();
        let p = Policy {
            revision: 1,
            versions: vec![Version {
                binding: "example-binding".to_string(),
                credential_id: "1".repeat(64),
                verifier: verifier("next-fixture"),
                caller_id: key_id("consumer-fixture"),
            }],
            retired: BTreeSet::new(),
        };
        (runtime, registry, p)
    }

    #[tokio::test]
    async fn same_caller_across_versions_while_stream_pins_old_lease() {
        let (runtime, registry, mut p) = fixture().await;
        let snapshot = runtime.snapshot().await.unwrap();
        let original = registry
            .admit(
                &snapshot,
                &mut request("consumer-fixture", "/v1/chat/completions"),
                17,
            )
            .unwrap()
            .unwrap();
        let pending = original.attach(Body::from("stream"), StatusCode::OK);
        registry.install(p.clone()).unwrap();
        let mut next = request("next-fixture", "/v1/chat/completions");
        let _active = registry.admit(&snapshot, &mut next, 17).unwrap().unwrap();
        let old_key = snapshot.caller("consumer-fixture").unwrap();
        let new_key = snapshot
            .caller(&extract_api_key(next.headers()).unwrap())
            .unwrap();
        assert!(Arc::ptr_eq(old_key, new_key));
        let stats = || -> serde_json::Value {
            serde_json::from_slice(
                &URL_SAFE_NO_PAD
                    .decode(registry.report(Some(&snapshot), 17, json!(null)))
                    .unwrap(),
            )
            .unwrap()
        };
        let caller = key_id("consumer-fixture");
        assert_eq!(stats()["activity"][&caller]["in_flight"], 1);
        drop(pending);
        assert_eq!(stats()["activity"][&caller]["in_flight"], 0);
        let stale = p.clone();
        p.revision += 1;
        p.retired.insert(caller.clone());
        registry.install(p.clone()).unwrap();
        assert!(registry
            .admit(
                &snapshot,
                &mut request("consumer-fixture", "/v1/models"),
                17
            )
            .is_err());
        assert!(registry
            .admit(
                &snapshot,
                &mut request("consumer-fixture", "/v1/route-groups"),
                17
            )
            .is_err());
        assert!(registry
            .admit(&snapshot, &mut request("next-fixture", "/v1/models"), 17)
            .is_ok());
        assert!(registry.install(stale).is_err());
        p.revision += 1;
        p.retired.clear();
        assert!(registry.install(p).is_err());
        let raw = stats().to_string();
        assert!(
            !raw.contains("next-fixture")
                && !raw.contains("consumer-fixture")
                && !raw.contains(&verifier("next-fixture"))
        );
    }

    #[tokio::test]
    async fn inference_and_management_scopes_remain_separate() {
        let (runtime, registry, mut p) = fixture().await;
        let snapshot = runtime.snapshot().await.unwrap();
        p.versions[0].caller_id = key_id("control-fixture");
        p.retired.insert(key_id("control-fixture"));
        registry.install(p.clone()).unwrap();
        for path in [
            "/v1/api-keys",
            "/v1/channel-controls",
            "/v1/route-groups",
            "/v1/stats",
        ] {
            assert!(registry
                .admit(&snapshot, &mut request("next-fixture", path), 17)
                .is_err());
            assert!(registry
                .admit(&snapshot, &mut request("control-fixture", path), 17)
                .is_err());
            assert!(registry
                .admit(&snapshot, &mut request(&"a".repeat(36), path), 17)
                .is_ok());
        }
        assert!(registry
            .admit(
                &snapshot,
                &mut request(&"a".repeat(36), "/v1/chat/completions"),
                17
            )
            .is_err());
        let mut targeted = request("next-fixture", "/v1/chat/completions");
        targeted
            .headers_mut()
            .insert("x-uni-api-provider", HeaderValue::from_static("standard"));
        assert!(registry.admit(&snapshot, &mut targeted, 17).is_err());
        let status = registry
            .admit(
                &snapshot,
                &mut request("next-fixture", "/v1/credential-status"),
                17,
            )
            .err()
            .unwrap();
        assert_eq!(status.status(), 200);
        let value = axum::body::to_bytes(status.into_body(), 4096)
            .await
            .unwrap();
        let proof: serde_json::Value = serde_json::from_slice(&value).unwrap();
        assert_eq!(proof["scope"], "inference");
        assert_eq!(proof["credential_id"], "1".repeat(64));
        p.revision += 1;
        p.versions.push(p.versions[0].clone());
        assert!(registry.install(p).is_err());
    }

    #[tokio::test]
    async fn management_identity_can_run_only_targeted_diagnostics() {
        let (runtime, registry, _) = fixture().await;
        let snapshot = runtime.snapshot().await.unwrap();
        let management = "a".repeat(36);
        for (path, protocol, native_gemini) in [
            ("/v1/responses", None, false),
            ("/v1/chat/completions", Some("endpoint-chat"), false),
            ("/v1/messages", Some("endpoint-messages"), false),
            ("/v1/systemone", Some("endpoint-systemone"), false),
            (
                "/v1beta/models/m:streamGenerateContent?alt=sse",
                Some("gemini"),
                true,
            ),
        ] {
            let mut request = Request::builder()
                .method("POST")
                .uri(path)
                .header("content-type", "application/json")
                .header("x-uni-api-provider", "standard");
            request = if native_gemini {
                request.header("x-goog-api-key", &management)
            } else {
                request.header("authorization", format!("Bearer {management}"))
            };
            if let Some(protocol) = protocol {
                request = request.header("x-uni-api-fingerprint-protocol", protocol);
            }
            let mut request = request.body(Body::empty()).unwrap();
            if native_gemini {
                crate::protocols::gemini::normalize_auth(&mut request);
            }
            let _lease = registry
                .admit(&snapshot, &mut request, 17)
                .unwrap()
                .expect("targeted diagnostic should be admitted");
            assert!(_lease.credential_id().is_none());
            let auth = runtime
                .authorize(request.headers())
                .await
                .unwrap_or_else(|error| {
                    panic!("authorization failed: {} {}", error.status, error.message)
                });
            let selected = crate::routing::planner::diagnostic_key(
                &snapshot,
                &auth.api_key,
                request.headers(),
                request.uri().path(),
            )
            .unwrap_or_else(|error| {
                panic!(
                    "diagnostic route failed: {} {}",
                    error.status, error.message
                )
            });
            assert_eq!(
                selected
                    .preferences
                    .get("__diagnostic_provider")
                    .and_then(serde_json::Value::as_str),
                Some("standard")
            );
        }

        for path in [
            "/v1/chat/completions",
            "/v1/images/generations",
            "/v1beta/models/m:streamGenerateContent?alt=json",
        ] {
            let mut request = Request::builder()
                .method("POST")
                .uri(path)
                .header("authorization", format!("Bearer {management}"))
                .header("content-type", "application/json")
                .header("x-uni-api-provider", "standard")
                .body(Body::empty())
                .unwrap();
            assert!(
                registry.admit(&snapshot, &mut request, 17).is_err(),
                "{path}"
            );
        }

        let config_token = "b".repeat(36);
        let config_only = Credentials::new(Some((key_id("control-fixture"), management)))
            .unwrap()
            .with_configuration(key_id("control-fixture"), config_token.clone())
            .unwrap();
        let mut request = Request::builder()
            .method("POST")
            .uri("/v1/responses")
            .header("authorization", format!("Bearer {config_token}"))
            .header("content-type", "application/json")
            .header("x-uni-api-provider", "standard")
            .body(Body::empty())
            .unwrap();
        assert!(config_only.admit(&snapshot, &mut request, 17).is_err());

        let limited_management =
            Credentials::new(Some((key_id("consumer-fixture"), "c".repeat(36)))).unwrap();
        let mut request = Request::builder()
            .method("POST")
            .uri("/v1/responses")
            .header("authorization", format!("Bearer {}", "c".repeat(36)))
            .header("content-type", "application/json")
            .header("x-uni-api-provider", "standard")
            .body(Body::empty())
            .unwrap();
        assert!(limited_management
            .admit(&snapshot, &mut request, 17)
            .is_err());
    }
}
