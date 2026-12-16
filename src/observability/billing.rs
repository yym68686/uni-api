//! Receipt correlation facts only. No synchronous storage or billing decisions

//! run on the serving path. Every actually sent attempt emits once, even when a

//! hedge is cancelled or a response body fails after its headers arrived.

use crate::observability::metrics::MetricKey;
use axum::http::HeaderMap;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Default)]
struct Receipt {
    base: String,
    key_hash: String,
    ids: Vec<String>,
    status: u16,
    error_sha256: String,
    error_fields: Value,
    headers_ms: Option<i64>,
    refusal: Option<Value>,
}

impl std::fmt::Debug for Receipt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Receipt")
            .field("status", &self.status)
            .field("headers_ms", &self.headers_ms)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
pub(crate) struct BillingAttempt {
    key: MetricKey,
    request_id: String,
    attempt_id: String,
    caller_key_id: String,
    pub(crate) credential_id: String,
    started: OnceLock<i64>,
    receipt: Mutex<Receipt>,
}

impl BillingAttempt {
    pub(crate) fn new(
        key: MetricKey,
        request_id: String,
        attempt_id: String,
        caller_key_id: String,
    ) -> Self {
        Self {
            key,
            request_id,
            attempt_id,
            credential_id: caller_key_id.clone(),
            caller_key_id,
            started: OnceLock::new(),
            receipt: Mutex::new(Receipt::default()),
        }
    }
    pub(crate) fn start(&self) {
        self.started.get_or_init(now_ms);
    }
    pub(crate) fn target(&self, url: &str, secret: &str) {
        if let Ok(mut r) = self.receipt.lock() {
            r.base = billing_base(url);
            if !secret.is_empty() {
                r.key_hash = hex::encode(Sha256::digest(secret.as_bytes()));
            }
        }
    }
    pub(crate) fn headers(&self, headers: &HeaderMap, status: u16, secret: &str) {
        if let Ok(mut r) = self.receipt.lock() {
            r.status = status;
            r.headers_ms = Some(now_ms());
            // Preserve typed receipt candidates. The console selects the
            // namespace matching the bound site adapter, never both bills.
            r.ids.clear();
            if let Some(id) = safe_header(headers, "x-client-request-id", secret) {
                r.ids = vec![format!("client:{id}")];
            }
            if let Some(id) = safe_header(headers, "x-oneapi-request-id", secret) {
                r.ids.push(format!("newapi:{id}"));
            }
        }
    }
    // Observe already-buffered HTTP errors without changing reads, retries or
    // charging decisions. The digest retains evidence without response content.
    pub(crate) fn error_body(&self, status: u16, body: &[u8]) {
        if (400..600).contains(&status) && !body.is_empty() {
            if let Ok(mut r) = self.receipt.lock() {
                if r.status == status {
                    r.error_sha256 = hex::encode(Sha256::digest(body));
                    r.error_fields = crate::observability::request_trace::error_fields(body);
                }
            }
        }
    }
    pub(crate) fn refusal(
        &self,
        stop_details: Option<&Value>,
        usage: &crate::observability::usage::FactUsage,
    ) {
        if let Ok(mut r) = self.receipt.lock() {
            let mut detail = serde_json::Map::new();
            detail.insert(
                "reason".into(),
                json!(crate::protocols::messages::MODEL_REFUSAL),
            );
            if let Some(summary) = crate::protocols::messages::sanitize_stop_details(stop_details) {
                detail.insert("stop_details".into(), summary);
            }
            detail.insert(
                "usage".into(),
                json!({
                    "input_tokens": usage.input,
                    "output_tokens": usage.output,
                    "cache_read_tokens": usage.cache_read,
                    "cache_write_tokens": usage.cache_write,
                    "cache_write_1h_tokens": usage.cache_write_1h,
                }),
            );
            r.refusal = Some(Value::Object(detail));
        }
    }
    fn event(&self) -> Option<Value> {
        let started = self.started.get()?;
        let r = self.receipt.lock().ok()?;
        let mut event = crate::storage::facts::dispatch_event(
            &self.key,
            &self.request_id,
            &self.attempt_id,
            &self.caller_key_id,
            0.0,
        );
        event["kind"] = json!("billing");
        event["credential_id"] = json!(self.credential_id);
        event["started_ms"] = json!(started);
        event["upstream_base"] = json!(r.base);
        event["upstream_key_hash"] = json!(r.key_hash);
        event["billing_request_ids"] = json!(r.ids);
        event["status"] = json!(r.status);
        event["upstream_error_sha256"] = json!(r.error_sha256);
        let mut detail = serde_json::Map::new();
        detail.insert("headers_at_ms".into(), json!(r.headers_ms));
        detail.insert("error".into(), r.error_fields.clone());
        if let Some(refusal) = &r.refusal {
            detail.insert("refusal".into(), refusal.clone());
        }
        event["trace_detail"] = Value::Object(detail);
        event.as_object_mut()?.remove("dispatch_ms");
        Some(event)
    }
}

impl Drop for BillingAttempt {
    fn drop(&mut self) {
        if let Some(event) = self.event() {
            if let Some(writer) = crate::storage::facts::global() {
                writer.enqueue(event);
            }
        }
    }
}

pub(crate) fn request_key(headers: &HeaderMap, url: &str) -> String {
    headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split_once(' '))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
        .map(|(_, key)| key.trim().to_owned())
        .or_else(|| {
            headers
                .get("x-api-key")
                .or_else(|| headers.get("x-goog-api-key"))
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned)
        })
        .or_else(|| {
            url::Url::parse(url).ok().and_then(|u| {
                u.query_pairs()
                    .find(|(k, _)| k == "key")
                    .map(|(_, v)| v.into_owned())
            })
        })
        .unwrap_or_default()
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

fn safe_header(headers: &HeaderMap, name: &str, secret: &str) -> Option<String> {
    // Duplicate headers are ambiguous; never pick one arbitrarily.
    let mut values = headers.get_all(name).iter();
    let value = values.next()?.to_str().ok()?.trim();
    if values.next().is_some()
        || value.is_empty()
        || value.len() > 192
        || value.starts_with("sk-")
        || (!secret.is_empty() && value.contains(secret))
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.:".contains(&b))
    {
        return None;
    }
    Some(value.to_owned())
}

pub(crate) fn billing_base(raw: &str) -> String {
    let Ok(mut url) = url::Url::parse(raw) else {
        return String::new();
    };
    if !matches!(url.scheme(), "http" | "https")
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return String::new();
    }
    url.set_query(None);
    url.set_fragment(None);
    let path = url.path().trim_end_matches('/').to_owned();
    let base = if let Some((base, _)) = path.split_once("/v1beta/models/") {
        base.to_owned()
    } else {
        let mut base = path.clone();
        for suffix in [
            "/v1/chat/completions",
            "/v1/responses/compact",
            "/v1/responses",
            "/v1/messages",
            "/v1beta/models",
            "/v1/embeddings",
            "/v1beta",
            "/v1",
        ] {
            if let Some(v) = path.strip_suffix(suffix) {
                base = v.to_owned();
                break;
            }
        }
        base
    };
    url.set_path(&base);
    url.as_str().trim_end_matches('/').to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    fn attempt() -> BillingAttempt {
        BillingAttempt::new(
            MetricKey::new("p", "m", "up", "/v1/responses", true),
            "req".into(),
            "req-r1".into(),
            "key-fingerprint".into(),
        )
    }
    #[test]
    fn captures_direct_receipt_and_no_secret_or_body() {
        let a = attempt();
        assert!(a.event().is_none());
        a.start();
        a.target(
            "https://SITE.test:443/tenant/v1/responses?key=secret",
            "secret",
        );
        let mut headers = HeaderMap::new();
        headers.insert("x-client-request-id", "site-uuid".parse().unwrap());
        headers.insert("x-request-id", "other-upstream".parse().unwrap());
        a.headers(&headers, 200, "secret");
        let e = a.event().unwrap();
        assert_eq!(e["kind"], "billing");
        assert_eq!(e["billing_request_ids"], json!(["client:site-uuid"]));
        assert_eq!(e["upstream_base"], "https://site.test/tenant");
        assert_eq!(
            e["upstream_key_hash"],
            hex::encode(Sha256::digest(b"secret"))
        );
        assert!(!e.to_string().contains("secret"));
        assert!(e.get("dispatch_ms").is_none());
        assert_eq!(e["attempt_id"], "req-r1");
    }
    #[test]
    fn new_api_receipt_has_distinct_namespace_for_site_adapter_selection() {
        let a = attempt();
        a.start();
        let mut h = HeaderMap::new();
        h.insert("x-oneapi-request-id", "20260924-test".parse().unwrap());
        a.headers(&h, 200, "secret");
        assert_eq!(
            a.event().unwrap()["billing_request_ids"],
            json!(["newapi:20260924-test"])
        );
        h.insert("x-client-request-id", "direct-site".parse().unwrap());
        a.headers(&h, 200, "secret");
        assert_eq!(
            a.event().unwrap()["billing_request_ids"],
            json!(["client:direct-site", "newapi:20260924-test"])
        );
        let b = attempt();
        b.start();
        h.remove("x-client-request-id");
        h.append("x-oneapi-request-id", "ambiguous".parse().unwrap());
        b.headers(&h, 200, "secret");
        assert_eq!(b.event().unwrap()["billing_request_ids"], json!([]));
    }
    #[test]
    fn independent_attempts_and_cancelled_attempts_do_not_reuse_ids() {
        let first = Arc::new(attempt());
        let clone = first.clone();
        first.start();
        first.target("https://site.test/v1/responses", "k");
        let mut h = HeaderMap::new();
        h.insert("x-client-request-id", "first-id".parse().unwrap());
        first.headers(&h, 200, "k");
        drop(first);
        assert_eq!(
            clone.event().unwrap()["billing_request_ids"],
            json!(["client:first-id"])
        );
        let second = attempt();
        second.start();
        assert_eq!(second.event().unwrap()["billing_request_ids"], json!([]));
        assert_eq!(second.event().unwrap()["status"], 0);
    }
    #[test]
    fn error_evidence_requires_matching_http_failure_and_retains_no_body() {
        let a = attempt();
        a.start();
        let h = HeaderMap::new();
        a.headers(&h, 403, "secret");
        a.target("https://upstream.test/v1/responses", "private-upstream-key");
        assert!(!format!("{a:?}").contains("private-upstream-key"));
        let body = br#"{"code":"INSUFFICIENT_BALANCE","message":"Insufficient account balance"}"#;
        a.error_body(403, body);
        let e = a.event().unwrap();
        assert_eq!(
            e["upstream_error_sha256"],
            "7650844e093da022f530f60d448c6e401ca17d5efd97d38978acf34e43cdcb71"
        );
        assert_eq!(
            e["trace_detail"]["error"]["error_code"],
            "INSUFFICIENT_BALANCE"
        );
        assert!(e.get("body").is_none());
        let b = attempt();
        b.start();
        b.headers(&h, 200, "secret");
        b.error_body(200, body);
        b.error_body(403, body);
        assert_eq!(b.event().unwrap()["upstream_error_sha256"], "");
    }
    #[test]
    fn rejects_ambiguous_and_secret_response_identifiers() {
        let mut h = HeaderMap::new();
        h.append("x-client-request-id", "one".parse().unwrap());
        h.append("x-client-request-id", "two".parse().unwrap());
        assert!(safe_header(&h, "x-client-request-id", "secret").is_none());
        h.insert("x-client-request-id", "prefix-secret".parse().unwrap());
        assert!(safe_header(&h, "x-client-request-id", "secret").is_none());
        assert_eq!(
            billing_base("https://site.test/base/v1beta/models/m:streamGenerateContent?key=hidden"),
            "https://site.test/base"
        );
    }

    #[test]
    fn refusal_receipt_records_category_usage_and_upstream_ids() {
        let a = attempt();
        a.start();
        a.target("https://relay.example/v1/messages", "sk-secret");
        let mut h = HeaderMap::new();
        h.insert("x-client-request-id", "refusal-uuid".parse().unwrap());
        a.headers(&h, 200, "sk-secret");
        let usage = crate::observability::usage::FactUsage {
            input: Some(160),
            output: Some(1),
            cache_read: Some(100),
            cache_write: Some(50),
            cache_write_1h: Some(30),
        };
        let details = json!({"type":"refusal","category":"cyber"});
        a.refusal(Some(&details), &usage);
        let e = a.event().unwrap();
        assert_eq!(e["status"], 200);
        assert_eq!(e["billing_request_ids"], json!(["client:refusal-uuid"]));
        assert_eq!(e["trace_detail"]["refusal"]["reason"], "model_refusal");
        assert_eq!(
            e["trace_detail"]["refusal"]["stop_details"]["category"],
            "cyber"
        );
        assert_eq!(
            e["trace_detail"]["refusal"]["usage"]["cache_read_tokens"],
            100
        );
        assert_eq!(
            e["trace_detail"]["refusal"]["usage"]["cache_write_tokens"],
            50
        );
    }
}
