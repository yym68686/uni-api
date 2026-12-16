use crate::runtime::idempotency::RequestHasher;
use crate::runtime::idempotency::RequestIdentity;
use crate::runtime::resources::CapacityFailure;
use crate::runtime::resources::ResourceGovernor;
use crate::runtime::resources::ResourceKind;
use crate::transport::decompression::RequestBodyLimits;
use axum::body::Body;
use axum::http::StatusCode;
use bytes::Bytes;
use futures_util::Stream;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::fs::{File, OpenOptions};
use tokio::io::AsyncWriteExt;
use tokio_util::io::ReaderStream;

static NEXT_SPOOL_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, Default)]
pub struct SpoolObservation {
    pub body_bytes: u64,
    pub memory_peak_bytes: u64,
    pub local_disk_bytes: u64,
    pub local_free_bytes_at_start: u64,
    pub local_writable_bytes_at_start: u64,
    pub local_free_inodes_at_start: u64,
    pub local_writable_inodes_at_start: u64,
    pub resource_wait_ms: u64,
    pub final_tier: &'static str,
    pub failure_resource: Option<&'static str>,
}

#[derive(Debug)]
pub struct SpoolFailure {
    pub status: StatusCode,
    pub message: String,
    pub resource: Option<ResourceKind>,
    pub retry_after: bool,
    pub observation: SpoolObservation,
}

impl SpoolFailure {
    fn body_too_large(observation: SpoolObservation) -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            message: "request body too large".into(),
            resource: None,
            retry_after: false,
            observation,
        }
    }

    fn capacity(failure: CapacityFailure, mut observation: SpoolObservation) -> Self {
        observation.resource_wait_ms = observation
            .resource_wait_ms
            .saturating_add(duration_ms(failure.waited));
        observation.failure_resource = Some(failure.resource.as_str());
        Self {
            status: failure.resource.exhausted_status(),
            message: format!(
                "request spool resource wait timed out: {}",
                failure.resource.as_str()
            ),
            resource: Some(failure.resource),
            retry_after: true,
            observation,
        }
    }

    fn io(message: impl Into<String>, mut observation: SpoolObservation) -> Self {
        observation.failure_resource = Some(ResourceKind::LocalDisk.as_str());
        Self {
            status: StatusCode::INSUFFICIENT_STORAGE,
            message: message.into(),
            resource: Some(ResourceKind::LocalDisk),
            retry_after: true,
            observation,
        }
    }
}

#[derive(Clone)]
pub struct SpoolManager {
    root: Arc<PathBuf>,
    governor: ResourceGovernor,
    max_body_bytes: u64,
}

impl SpoolManager {
    pub fn new(governor: ResourceGovernor) -> Result<Self, String> {
        let root = PathBuf::from(
            std::env::var("RUST_REQUEST_SPOOL_DIRECTORY")
                .unwrap_or_else(|_| "/tmp/uni-api-request-spool".to_owned()),
        );
        std::fs::create_dir_all(&root)
            .map_err(|error| format!("create request spool directory: {error}"))?;
        Ok(Self {
            root: Arc::new(root),
            governor,
            max_body_bytes: RequestBodyLimits::from_env().max_bytes as u64,
        })
    }

    pub async fn begin(
        &self,
        request_hasher: Option<RequestHasher>,
        content_length: Option<u64>,
        initial_wait: Duration,
    ) -> Result<RequestSpoolWriter, SpoolFailure> {
        let mut observation = SpoolObservation {
            resource_wait_ms: duration_ms(initial_wait),
            ..SpoolObservation::default()
        };
        if content_length.is_some_and(|length| length > self.max_body_bytes) {
            return Err(SpoolFailure::body_too_large(observation));
        }
        let (wait, capacity) = self
            .governor
            .wait_for_local_capacity(&self.root, content_length.unwrap_or(0))
            .await
            .map_err(|failure| SpoolFailure::capacity(failure, observation.clone()))?;
        observation.resource_wait_ms = observation
            .resource_wait_ms
            .saturating_add(duration_ms(wait.waited));
        observation.local_free_bytes_at_start = capacity.free_bytes;
        observation.local_writable_bytes_at_start = capacity.writable_bytes;
        observation.local_free_inodes_at_start = capacity.free_inodes;
        observation.local_writable_inodes_at_start = capacity.writable_inodes;
        let writer = self.create_local_writer().await.map_err(|error| {
            SpoolFailure::io(
                format!("create local request spool: {error}"),
                observation.clone(),
            )
        })?;
        Ok(RequestSpoolWriter {
            manager: self.clone(),
            request_hasher,
            writer: Some(writer),
            observation,
        })
    }

    async fn create_local_writer(&self) -> std::io::Result<LocalWriter> {
        for _ in 0..16 {
            let path = self.root.join(unique_name());
            match OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&path)
                .await
            {
                Ok(file) => return Ok(LocalWriter { file, path }),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not allocate a unique spool path",
        ))
    }
}

pub struct RequestSpoolWriter {
    manager: SpoolManager,
    request_hasher: Option<RequestHasher>,
    writer: Option<LocalWriter>,
    observation: SpoolObservation,
}

impl RequestSpoolWriter {
    pub async fn append(&mut self, chunk: Bytes) -> Result<(), SpoolFailure> {
        if chunk.is_empty() {
            return Ok(());
        }
        self.observation.body_bytes = self
            .observation
            .body_bytes
            .saturating_add(chunk.len() as u64);
        if self.observation.body_bytes > self.manager.max_body_bytes {
            return Err(SpoolFailure::body_too_large(self.observation.clone()));
        }
        self.observation.memory_peak_bytes =
            self.observation.memory_peak_bytes.max(chunk.len() as u64);
        let (wait, _) = self
            .manager
            .governor
            .wait_for_local_capacity(&self.manager.root, chunk.len() as u64)
            .await
            .map_err(|failure| SpoolFailure::capacity(failure, self.observation.clone()))?;
        self.observation.resource_wait_ms = self
            .observation
            .resource_wait_ms
            .saturating_add(duration_ms(wait.waited));
        self.writer
            .as_mut()
            .expect("request spool writer missing")
            .file
            .write_all(&chunk)
            .await
            .map_err(|error| {
                SpoolFailure::io(
                    format!("write local request spool: {error}"),
                    self.observation.clone(),
                )
            })?;
        if let Some(request_hasher) = self.request_hasher.as_mut() {
            request_hasher.update(&chunk);
        }
        self.observation.local_disk_bytes = self
            .observation
            .local_disk_bytes
            .saturating_add(chunk.len() as u64);
        Ok(())
    }

    pub async fn finish(mut self) -> Result<RequestSpool, SpoolFailure> {
        // Keep ownership in self until flush succeeds. Error and cancellation
        // must run the same cleanup as an interrupted upload.
        self.writer
            .as_mut()
            .expect("request spool writer missing")
            .file
            .flush()
            .await
            .map_err(|error| {
                SpoolFailure::io(
                    format!("flush local request spool: {error}"),
                    self.observation.clone(),
                )
            })?;
        let writer = self.writer.take().expect("request spool writer missing");
        drop(writer.file);
        self.observation.final_tier = "local_disk";
        Ok(RequestSpool {
            identity: self.request_hasher.take().map(RequestHasher::finish),
            observation: self.observation.clone(),
            storage: StoredBody::local(writer.path),
        })
    }
}

impl Drop for RequestSpoolWriter {
    fn drop(&mut self) {
        if let Some(writer) = self.writer.take() {
            drop(writer.file);
            let _ = std::fs::remove_file(writer.path);
        }
    }
}

pub struct RequestSpool {
    pub identity: Option<RequestIdentity>,
    pub observation: SpoolObservation,
    pub storage: StoredBody,
}

#[derive(Clone)]
pub struct StoredBody {
    path: PathBuf,
    cleanup: Arc<LocalCleanup>,
}

pub struct MultipartFile {
    pub filename: String,
    pub content_type: Option<String>,
    pub storage: StoredBody,
    pub bytes: u64,
}

impl StoredBody {
    pub(super) async fn open(&self) -> std::io::Result<File> {
        File::open(&self.path).await
    }

    fn local(path: PathBuf) -> Self {
        Self {
            cleanup: Arc::new(LocalCleanup { path: path.clone() }),
            path,
        }
    }

    pub async fn into_body(self, observation: &SpoolObservation) -> Result<Body, SpoolFailure> {
        let file = File::open(&self.path).await.map_err(|error| {
            SpoolFailure::io(
                format!("open local request spool for replay: {error}"),
                observation.clone(),
            )
        })?;
        Ok(Body::from_stream(LocalBodyStream {
            inner: ReaderStream::new(file),
            _cleanup: self.cleanup,
        }))
    }

    pub async fn parse_json_governed(
        &self,
        governor: &ResourceGovernor,
    ) -> Result<
        (
            serde_json::Value,
            crate::runtime::resources::MemoryReservation,
        ),
        JsonReadFailure,
    > {
        self.read_json(governor, false)
            .await
            .map(|(value, guard, _)| (value, guard))
    }

    pub(crate) async fn read_json(
        &self,
        governor: &ResourceGovernor,
        project: bool,
    ) -> Result<
        (
            serde_json::Value,
            crate::runtime::resources::MemoryReservation,
            Option<Arc<super::replay_body::InputRanges>>,
        ),
        JsonReadFailure,
    > {
        let storage = self.clone();
        let estimate = tokio::task::spawn_blocking(move || {
            let file = std::fs::File::open(&storage.path)?;
            let wire_bytes = file.metadata()?.len();
            let configured_floor = std::env::var("RUST_RESPONSES_JSON_MEMORY_MULTIPLIER")
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or(0);
            crate::transport::json_memory::estimate(std::io::BufReader::with_capacity(
                64 * 1024,
                file,
            ))
            .map(|structural| structural.max(wire_bytes.saturating_mul(configured_floor)))
        })
        .await
        .map_err(|error| JsonReadFailure::Invalid(error.to_string()))?
        .map_err(|error| JsonReadFailure::Invalid(error.to_string()))?;
        let (_, mut reservation) = governor
            .reserve_memory_capacity(estimate)
            .await
            .map_err(JsonReadFailure::Capacity)?;
        let storage = self.clone();
        // A blocking parser outlives cancellation of its caller. Move both the
        // file owner and its reservation into that task, not its awaiter.
        tokio::task::spawn_blocking(move || {
            let file = std::fs::File::open(&storage.path)
                .map_err(|error| JsonReadFailure::Invalid(error.to_string()))?;
            let invalid = |e: std::io::Error| JsonReadFailure::Invalid(e.to_string());
            let size = file.metadata().map_err(invalid)?.len();
            let file = if project && size >= 256 * 1024 {
                let reader = std::io::BufReader::with_capacity(64 * 1024, file);
                if let Some((payload, ranges)) =
                    super::replay_body::InputRanges::project(storage.clone(), reader)
                {
                    reservation.materialize();
                    return Ok((payload, reservation, Some(Arc::new(ranges))));
                }
                std::fs::File::open(&storage.path).map_err(invalid)?
            } else {
                file
            };
            let payload = if size <= 4 * 1024 * 1024 {
                use std::io::Read;
                let mut raw = Vec::with_capacity(size as usize);
                file.take(size).read_to_end(&mut raw).map_err(invalid)?;
                serde_json::from_slice(&raw)
            } else {
                serde_json::from_reader(std::io::BufReader::with_capacity(64 * 1024, file))
            }
            .map_err(|error| {
                JsonReadFailure::Invalid(format!("invalid JSON request body: {error}"))
            })?;
            reservation.materialize();
            Ok((payload, reservation, None))
        })
        .await
        .map_err(|error| JsonReadFailure::Invalid(error.to_string()))?
    }

    pub fn clone_for_replay(&self) -> Self {
        self.clone()
    }

    pub async fn multipart_text_field(
        &self,
        content_type: &str,
        field_name: &str,
        max_value_bytes: usize,
    ) -> Result<Option<String>, String> {
        let boundary = multer::parse_boundary(content_type)
            .map_err(|error| format!("multipart request is missing a valid boundary: {error}"))?;
        let file = File::open(&self.path)
            .await
            .map_err(|error| format!("open multipart request spool: {error}"))?;
        let mut multipart = multer::Multipart::new(ReaderStream::new(file), boundary);
        while let Some(mut field) = multipart
            .next_field()
            .await
            .map_err(|error| format!("parse multipart request: {error}"))?
        {
            if field.name() != Some(field_name) {
                continue;
            }
            let mut value = Vec::new();
            while let Some(chunk) = field
                .chunk()
                .await
                .map_err(|error| format!("read multipart field {field_name}: {error}"))?
            {
                if value.len().saturating_add(chunk.len()) > max_value_bytes {
                    return Err(format!(
                        "multipart field {field_name} exceeds {max_value_bytes} bytes"
                    ));
                }
                value.extend_from_slice(&chunk);
            }
            return std::str::from_utf8(&value)
                .map(|value| Some(value.trim().to_owned()))
                .map_err(|error| format!("multipart field {field_name} is not UTF-8: {error}"));
        }
        Ok(None)
    }

    pub async fn multipart_file(
        &self,
        content_type: &str,
        field_name: &str,
    ) -> Result<Option<MultipartFile>, String> {
        let boundary = multer::parse_boundary(content_type)
            .map_err(|error| format!("multipart request is missing a valid boundary: {error}"))?;
        let file = File::open(&self.path)
            .await
            .map_err(|error| format!("open multipart request spool: {error}"))?;
        let mut multipart = multer::Multipart::new(ReaderStream::new(file), boundary);
        while let Some(mut field) = multipart
            .next_field()
            .await
            .map_err(|error| format!("parse multipart request: {error}"))?
        {
            if field.name() != Some(field_name) {
                continue;
            }
            let filename = field
                .file_name()
                .filter(|value| !value.is_empty())
                .unwrap_or("audio.bin")
                .to_owned();
            let content_type = field.content_type().map(ToString::to_string);
            let output_path = self.path.with_file_name(unique_name());
            let mut output = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&output_path)
                .await
                .map_err(|error| format!("create multipart file spool: {error}"))?;
            let output_storage = StoredBody::local(output_path);
            let mut bytes = 0u64;
            while let Some(chunk) = field
                .chunk()
                .await
                .map_err(|error| format!("read multipart file {field_name}: {error}"))?
            {
                bytes = bytes.saturating_add(chunk.len() as u64);
                output
                    .write_all(&chunk)
                    .await
                    .map_err(|error| format!("write multipart file spool: {error}"))?;
            }
            output
                .flush()
                .await
                .map_err(|error| format!("flush multipart file spool: {error}"))?;
            drop(output);
            return Ok(Some(MultipartFile {
                filename,
                content_type,
                storage: output_storage,
                bytes,
            }));
        }
        Ok(None)
    }
}

pub enum JsonReadFailure {
    Capacity(CapacityFailure),
    Invalid(String),
}

impl JsonReadFailure {
    pub fn response(self, invalid_status: StatusCode) -> axum::http::Response<Body> {
        match self {
            Self::Capacity(failure) => crate::api::handler::resource_capacity_response(failure),
            Self::Invalid(message) => crate::transport::http::json_error(invalid_status, &message),
        }
    }
}

struct LocalWriter {
    file: File,
    path: PathBuf,
}

struct LocalCleanup {
    path: PathBuf,
}

impl Drop for LocalCleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

struct LocalBodyStream {
    inner: ReaderStream<File>,
    _cleanup: Arc<LocalCleanup>,
}

impl Stream for LocalBodyStream {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}

fn unique_name() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let id = NEXT_SPOOL_ID.fetch_add(1, Ordering::Relaxed);
    format!("request-{}-{now}-{id}.spool", std::process::id())
}

fn duration_ms(duration: Duration) -> u64 {
    duration.as_millis().min(u128::from(u64::MAX)) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;
    use axum::http::{HeaderMap, HeaderValue, Method, Uri};

    #[tokio::test]
    async fn failed_flush_removes_its_spool_file() {
        let manager = SpoolManager::new(ResourceGovernor::unconstrained_for_test()).unwrap();
        let mut writer = manager.begin(None, None, Duration::ZERO).await.unwrap();
        let local = writer.writer.as_mut().unwrap();
        let path = local.path.clone();
        local.file = File::from_std(std::fs::File::open(&path).unwrap());
        // Tokio reports this real read-only-file write failure on flush.
        local.file.write_all(b"pending write").await.unwrap();
        let failure = writer
            .finish()
            .await
            .err()
            .expect("read-only file cannot flush writes");
        assert_eq!(failure.status, StatusCode::INSUFFICIENT_STORAGE);
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn json_parse_retains_and_releases_the_memory_claim() {
        let governor = ResourceGovernor::unconstrained_for_test();
        let manager = SpoolManager::new(governor.clone()).unwrap();
        for body in [
            b"{\"values\":[0,1,2]}".as_slice(),
            b"{\"invalid\":".as_slice(),
        ] {
            let mut writer = manager.begin(None, None, Duration::ZERO).await.unwrap();
            writer.append(Bytes::copy_from_slice(body)).await.unwrap();
            let stored = writer.finish().await.unwrap().storage;
            let result = stored.parse_json_governed(&governor).await;
            if body.ends_with(b"}") {
                let (value, reservation) = result.ok().unwrap();
                assert_eq!(value["values"][2], 2);
                assert!(
                    governor.observability_snapshot()["reserved_memory_bytes"]
                        .as_u64()
                        .unwrap()
                        > 0
                );
                assert_eq!(governor.observability_snapshot()["pending_memory_bytes"], 0);
                drop((value, reservation));
            } else {
                assert!(matches!(result, Err(JsonReadFailure::Invalid(_))));
            }
            assert_eq!(
                governor.observability_snapshot()["reserved_memory_bytes"],
                0
            );
        }
    }

    async fn stored_document(governor: &ResourceGovernor, raw: String) -> StoredBody {
        let manager = SpoolManager::new(governor.clone()).unwrap();
        let mut writer = manager.begin(None, None, Duration::ZERO).await.unwrap();
        writer.append(Bytes::from(raw)).await.unwrap();
        writer.finish().await.unwrap().storage
    }

    #[tokio::test]
    async fn projected_strings_replay_across_boundaries_and_in_new_key_order() {
        let governor = ResourceGovernor::unconstrained_for_test();
        // Object keys are serialized in a different order. Exercise backward
        // seeks, escaped quotes, split surrogate pairs and raw multibyte UTF-8.
        for boundary in 1..=11 {
            let pad = "x".repeat(65535 - boundary);
            let raw = format!(
                r#"{{"model":"old","input":[{{"text":"{pad}\uD83D\uDE80{}","arguments":"{}","content":"{}","output":"{}"}}]}}"#,
                "abc😀".repeat(44001),
                r#"a\\\"b"#.repeat(800),
                "中".repeat(4000),
                "c".repeat(6000)
            );
            let mut expected = serde_json::from_str::<serde_json::Value>(&raw).unwrap();
            let stored = stored_document(&governor, raw).await;
            let path = stored.path.clone();
            let (mut value, guard, ranges) = stored.read_json(&governor, true).await.ok().unwrap();
            let ranges = ranges.unwrap();
            assert!(ranges.disk_bytes() > 256 * 1024);
            value["model"] = "new".into();
            expected["model"] = "new".into();
            value["input"][0].as_object_mut().unwrap().remove("content");
            expected["input"][0]
                .as_object_mut()
                .unwrap()
                .remove("content");
            let body = ranges.render(Bytes::from(value.to_string())).unwrap();
            drop((stored, guard, ranges));
            assert!(path.exists());
            let (a, b) = tokio::join!(body.bytes(), body.bytes());
            let wire = a.unwrap();
            assert_eq!(wire.len(), body.len());
            assert_eq!(wire, b.unwrap());
            assert!(serde_json::from_slice::<serde_json::Value>(&wire).unwrap() == expected);
            let filtered = body
                .map_metadata(|raw| {
                    let mut v = serde_json::from_slice::<serde_json::Value>(raw).ok()?;
                    v["model"] = "verified".into();
                    Some(v)
                })
                .unwrap();
            expected["model"] = "verified".into();
            assert!(
                serde_json::from_slice::<serde_json::Value>(&filtered.bytes().await.unwrap())
                    .unwrap()
                    == expected
            );
            drop(filtered);
            assert!(!path.exists());
        }
    }

    #[tokio::test]
    async fn projection_never_hides_invalid_literals_or_non_input_fields() {
        let governor = ResourceGovernor::unconstrained_for_test();
        let long = "x".repeat(300000);
        for invalid in [r#"\uD800"#, r#"\uDC00"#, r#"\q"#, "\x01"] {
            let stored =
                stored_document(&governor, format!(r#"{{"input":"{long}{invalid}end"}}"#)).await;
            assert!(matches!(
                stored.read_json(&governor, true).await,
                Err(JsonReadFailure::Invalid(_))
            ));
        }
        for raw in [
            format!(r#"{{"input":"abc","tools":[{{"text":"{long}"}}]}}"#),
            format!(r#"{{"input":"{long}","input":"actual"}}"#),
            format!(
                r#"{{"input":[{{"type":"compaction","encrypted_content":"compact-v1:{long}"}}]}}"#
            ),
            String::from(r#"{"input":"tiny"}"#),
        ] {
            let expected = serde_json::from_str::<serde_json::Value>(&raw).unwrap();
            let stored = stored_document(&governor, raw).await;
            let (value, _, ranges) = stored.read_json(&governor, true).await.ok().unwrap();
            assert!(ranges.is_none());
            assert!(value == expected);
        }
    }

    fn request_hasher() -> RequestHasher {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", HeaderValue::from_static("Bearer test"));
        headers.insert("content-type", HeaderValue::from_static("application/json"));
        RequestHasher::new(
            &Method::POST,
            &Uri::from_static("/v1/responses"),
            &headers,
            "spool-test",
        )
        .unwrap()
    }

    #[tokio::test]
    async fn oversized_declared_body_is_rejected_before_disk_admission() {
        let mut manager = SpoolManager::new(ResourceGovernor::unconstrained_for_test()).unwrap();
        manager.max_body_bytes = 10;
        let error = manager
            .begin(None, Some(11), Duration::ZERO)
            .await
            .err()
            .unwrap();
        assert_eq!(error.status, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(!error.retry_after);
        assert_eq!(error.observation.local_disk_bytes, 0);
    }

    #[tokio::test]
    async fn chunked_and_underdeclared_bodies_are_bounded_and_partial_spools_cleaned() {
        let mut manager = SpoolManager::new(ResourceGovernor::unconstrained_for_test()).unwrap();
        manager.max_body_bytes = 10;
        for content_length in [None, Some(1), Some(10)] {
            let mut writer = manager
                .begin(None, content_length, Duration::ZERO)
                .await
                .unwrap();
            let path = writer.writer.as_ref().unwrap().path.clone();
            writer.append(Bytes::from_static(b"12345")).await.unwrap();
            writer.append(Bytes::from_static(b"67890")).await.unwrap();
            let error = writer.append(Bytes::from_static(b"x")).await.unwrap_err();
            assert_eq!(error.status, StatusCode::PAYLOAD_TOO_LARGE);
            assert_eq!(error.observation.local_disk_bytes, 10);
            assert!(!error.retry_after);
            drop(writer);
            assert!(!path.exists());
        }
    }

    #[tokio::test]
    async fn exact_body_limit_is_replayable() {
        let mut manager = SpoolManager::new(ResourceGovernor::unconstrained_for_test()).unwrap();
        manager.max_body_bytes = 10;
        let mut writer = manager
            .begin(Some(request_hasher()), None, Duration::ZERO)
            .await
            .unwrap();
        writer
            .append(Bytes::from_static(b"1234567890"))
            .await
            .unwrap();
        let spool = writer.finish().await.unwrap();
        assert!(spool.identity.is_some());
        let body = spool.storage.into_body(&spool.observation).await.unwrap();
        assert_eq!(to_bytes(body, 10).await.unwrap().as_ref(), b"1234567890");
    }

    #[tokio::test]
    async fn local_spool_is_streamed_without_whole_body_buffering() {
        let manager = SpoolManager::new(ResourceGovernor::unconstrained_for_test()).unwrap();
        let mut writer = manager
            .begin(Some(request_hasher()), Some(11), Duration::ZERO)
            .await
            .unwrap();
        writer.append(Bytes::from_static(b"hello ")).await.unwrap();
        writer.append(Bytes::from_static(b"world")).await.unwrap();
        let spool = writer.finish().await.unwrap();
        assert_eq!(spool.observation.body_bytes, 11);
        assert_eq!(spool.observation.local_disk_bytes, 11);
        assert_eq!(spool.observation.final_tier, "local_disk");
        let observation = spool.observation.clone();
        let body = spool.storage.into_body(&observation).await.unwrap();
        assert_eq!(
            to_bytes(body, 64).await.unwrap(),
            Bytes::from_static(b"hello world")
        );
    }

    #[tokio::test]
    async fn spool_streams_bodies_larger_than_legacy_16_mib_threshold() {
        let manager = SpoolManager::new(ResourceGovernor::unconstrained_for_test()).unwrap();
        let mut writer = manager
            .begin(Some(request_hasher()), None, Duration::ZERO)
            .await
            .unwrap();
        let chunk = Bytes::from(vec![b'x'; 1024 * 1024]);
        for _ in 0..17 {
            writer.append(chunk.clone()).await.unwrap();
        }
        let spool = writer.finish().await.unwrap();
        assert_eq!(spool.observation.body_bytes, 17 * 1024 * 1024);
        assert_eq!(spool.observation.local_disk_bytes, 17 * 1024 * 1024);
    }
}
