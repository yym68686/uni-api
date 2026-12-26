//! Private, pre-commit Responses bytes only. No cross-request replay or shared files.
mod disk;
#[cfg(test)]
mod tests;
use super::resources::{MemoryReservation, ResourceGovernor};
use crate::protocols::responses::{PRECOMMIT_BYTE_LIMIT, PRECOMMIT_ITEM_LIMIT, PRECOMMIT_RESOURCE};
use bytes::Bytes;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

const BLOCK: usize = 64 * 1024;
const MIB: u64 = 1024 * 1024;
const MAX_PROFILES: usize = 512;
const IO_TIMEOUT: Duration = Duration::from_secs(3);
const RAW_EVENT_LIMIT: usize = 65536;

fn setting(key: &str, default: u64, max: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
        .min(max)
}

#[derive(Clone)]
pub(crate) struct ResponsePool(Arc<Pool>);
struct Pool {
    governor: ResourceGovernor,
    memory: Counter,
    disk: Counter,
    directory: PathBuf,
    files: Arc<Semaphore>,
    max_files: usize,
    io: Arc<Semaphore>,
    replay: Arc<Semaphore>,
    pending_writes: Arc<Semaphore>,
    write_limit: usize,
    threshold: u64,
    retries: Mutex<RetryBudget>,
    profiles: Mutex<HashMap<u64, u64>>,
    stats: Stats,
}

#[derive(Default)]
struct Stats {
    prefixes: AtomicU64,
    events: AtomicU64,
    bytes: AtomicU64,
    peak_bytes: AtomicU64,
    peak_events: AtomicU64,
    peak_ms: AtomicU64,
    total_ms: AtomicU64,
    spills: AtomicU64,
    written: AtomicU64,
    replayed: AtomicU64,
    resource_denied: AtomicU64,
    item_limit: AtomicU64,
    byte_limit: AtomicU64,
    event_byte_limit: AtomicU64,
    io_errors: AtomicU64,
    io_ms: AtomicU64,
    retry_denied: AtomicU64,
    hedge_denied: AtomicU64,
    retry_allowed: AtomicU64,
    slow_clients: AtomicU64,
    sizes: [AtomicU64; 6],
}

#[derive(Default)]
struct Counter {
    used: AtomicU64,
    peak: AtomicU64,
    cap: u64,
}
impl Counter {
    fn new(cap: u64) -> Self {
        Self {
            cap,
            ..Self::default()
        }
    }
    fn take(&self, n: u64) -> bool {
        let Ok(before) = self.used.fetch_update(Relaxed, Relaxed, |used| {
            used.checked_add(n).filter(|v| *v <= self.cap)
        }) else {
            return false;
        };
        self.peak.fetch_max(before + n, Relaxed);
        true
    }
    fn percent(&self) -> u64 {
        self.used.load(Relaxed).saturating_mul(100) / self.cap.max(1)
    }
}

struct RetryBudget {
    tokens: f64,
    rate: u64,
    last: Instant,
}
impl RetryBudget {
    fn take(&mut self, pressure: u64, hedge: bool) -> bool {
        if self.rate == 0 || pressure >= 90 || (hedge && pressure >= 75) {
            return false;
        }
        let now = Instant::now();
        let rate = self.rate as f64;
        self.tokens =
            (self.tokens + now.duration_since(self.last).as_secs_f64() * rate).min(2.0 * rate);
        self.last = now;
        let cost = if pressure >= 75 {
            4.0
        } else if pressure >= 50 {
            2.0
        } else {
            1.0
        };
        if self.tokens < cost {
            return false;
        }
        self.tokens -= cost;
        true
    }
}

impl ResponsePool {
    pub(crate) fn new(governor: ResourceGovernor) -> Self {
        let budget = governor.response_budget();
        let rate = setting("RUST_RETRY_BUDGET_PER_SECOND", 128, 1_000_000);
        let max_files = setting("RUST_RESPONSE_SPOOL_MAX_FILES", 128, 4096) as usize;
        let directory = std::env::var_os("RUST_RESPONSE_SPOOL_DIRECTORY")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let max_files = if disk::supported(&directory) {
            max_files
        } else {
            0
        };
        // Bound the bytes held by writers awaiting the blocking pool separately
        // from allocated blocks. Allow at least one maximum-size event.
        let write_limit = (budget / 8).clamp(16 * MIB, 32 * MIB) as usize;
        Self(Arc::new(Pool {
            pending_writes: Arc::new(Semaphore::new(write_limit)),
            write_limit,
            memory: Counter::new(setting("RUST_RESPONSE_POOL_BYTES", budget, budget)),
            disk: Counter::new(setting(
                "RUST_RESPONSE_SPOOL_BYTES",
                512 * MIB,
                64 * 1024 * MIB,
            )),
            directory,
            threshold: setting("RUST_RESPONSE_SPILL_BYTES", MIB, 16 * MIB),
            files: Arc::new(Semaphore::new(max_files)),
            max_files,
            io: Arc::new(Semaphore::new(
                setting("RUST_RESPONSE_SPOOL_IO", 8, 128).max(1) as usize,
            )),
            replay: Arc::new(Semaphore::new(
                (budget / 8 / BLOCK as u64).clamp(1, 256) as usize
            )),
            retries: Mutex::new(RetryBudget {
                tokens: 2.0 * rate as f64,
                rate,
                last: Instant::now(),
            }),
            profiles: Mutex::new(HashMap::new()),
            stats: Stats::default(),
            governor,
        }))
    }

    fn pressure(&self) -> u64 {
        if self.0.governor.pressured() {
            100
        } else {
            self.0.memory.percent().max(self.0.disk.percent())
        }
    }

    pub(crate) fn allow_extra(&self, hedge: bool) -> bool {
        let pressure = self.pressure();
        let ok = self.0.retries.lock().unwrap().take(pressure, hedge);
        let s = &self.0.stats;
        let counter = if ok {
            &s.retry_allowed
        } else if hedge {
            &s.hedge_denied
        } else {
            &s.retry_denied
        };
        counter.fetch_add(1, Relaxed);
        ok
    }

    pub(crate) fn slow_client(&self) {
        self.0.stats.slow_clients.fetch_add(1, Relaxed);
    }

    pub(crate) fn prefix(&self, provider: &str, model: &str, mode: &str) -> Prefix {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (provider, model, mode).hash(&mut h);
        let key = h.finish();
        let large = self
            .0
            .profiles
            .lock()
            .unwrap()
            .get(&key)
            .is_some_and(|avg| *avg >= MIB / 2);
        Prefix {
            pool: self.clone(),
            key,
            large,
            started: Instant::now(),
            bytes: 0,
            events: 0,
            groups: 0,
            last_reasoning: false,
            memory: VecDeque::new(),
            partial: FrameBudget::new(self),
            file: None,
            discard: VecDeque::new(),
        }
    }

    pub(crate) fn snapshot(&self) -> Value {
        let p = &self.0;
        let s = &p.stats;
        json!({
            "memory_bytes":p.memory.used.load(Relaxed),"memory_limit_bytes":p.memory.cap,
            "peak_memory_bytes":p.memory.peak.load(Relaxed),
            "spool_bytes":p.disk.used.load(Relaxed),"spool_limit_bytes":p.disk.cap,
            "peak_spool_bytes":p.disk.peak.load(Relaxed),"open_files":p.max_files-p.files.available_permits(),
            "max_files":p.max_files,"write_queue_bytes":p.write_limit-p.pending_writes.available_permits(),
            "write_queue_limit_bytes":p.write_limit,"spill_threshold_bytes":p.threshold,
            "prefixes":s.prefixes.load(Relaxed),"events":s.events.load(Relaxed),"bytes":s.bytes.load(Relaxed),
            "max_bytes":s.peak_bytes.load(Relaxed),"max_events":s.peak_events.load(Relaxed),
            "total_ms":s.total_ms.load(Relaxed),"max_ms":s.peak_ms.load(Relaxed),
            "size_buckets":s.sizes.each_ref().map(|n|n.load(Relaxed)),
            "spills":s.spills.load(Relaxed),"written_bytes":s.written.load(Relaxed),"read_bytes":s.replayed.load(Relaxed),
            "io_errors":s.io_errors.load(Relaxed),"io_ms":s.io_ms.load(Relaxed),
            "resource_denied":s.resource_denied.load(Relaxed),"item_limit":s.item_limit.load(Relaxed),"byte_limit":s.byte_limit.load(Relaxed),
            "event_byte_limit":s.event_byte_limit.load(Relaxed),
            "retry_allowed":s.retry_allowed.load(Relaxed),"retry_denied":s.retry_denied.load(Relaxed),"hedge_denied":s.hedge_denied.load(Relaxed),
            "slow_clients":s.slow_clients.load(Relaxed)
        })
    }
}

// Charged capacity, including unused space. Bytes::from_owner keeps this claim
// alive even after a slice has been moved into the downstream send queue.
struct Block {
    data: Vec<u8>,
    _claim: Claim,
}
struct Claim {
    pool: ResponsePool,
    _reservation: MemoryReservation,
    charge: u64,
}
impl AsRef<[u8]> for Block {
    fn as_ref(&self) -> &[u8] {
        &self.data
    }
}
impl Drop for Claim {
    fn drop(&mut self) {
        self.pool.0.memory.used.fetch_sub(self.charge, Relaxed);
    }
}
impl Block {
    fn new(pool: &ResponsePool, capacity: usize) -> Option<Self> {
        let mut claim = Claim::new(pool, capacity as u64)?;
        let data = Vec::with_capacity(capacity);
        claim._reservation.materialize();
        Some(Self {
            data,
            _claim: claim,
        })
    }
}
impl Claim {
    fn new(pool: &ResponsePool, charge: u64) -> Option<Self> {
        if !pool.0.memory.take(charge) {
            return None;
        }
        let Some(reservation) = pool.0.governor.try_response_memory(charge) else {
            pool.0.memory.used.fetch_sub(charge, Relaxed);
            return None;
        };
        Some(Self {
            pool: pool.clone(),
            _reservation: reservation,
            charge,
        })
    }
}

// A translated stream continues parsing SSE after its private prefix is
// released. Carry only its current frame reservations across that boundary.
pub(crate) struct FrameBudget {
    pool: ResponsePool,
    partial: Vec<Claim>,
}

impl FrameBudget {
    fn new(pool: &ResponsePool) -> Self {
        Self {
            pool: pool.clone(),
            partial: Vec::new(),
        }
    }

    pub(crate) fn event_limit(&self) {
        self.pool.0.stats.event_byte_limit.fetch_add(1, Relaxed);
    }

    // A partial SSE event cannot spill until we know whether it commits.
    // Charge large unfinished events in chunks, releasing them at the next
    // frame boundary. The decoder still enforces its independent event limit.
    pub(crate) fn track(&mut self, len: usize) -> Result<(), &'static str> {
        let pages = if len <= BLOCK { 0 } else { len.div_ceil(BLOCK) };
        self.partial.truncate(pages);
        while self.partial.len() < pages {
            let Some(mut claim) = Claim::new(&self.pool, BLOCK as u64) else {
                self.pool.0.stats.resource_denied.fetch_add(1, Relaxed);
                return Err(PRECOMMIT_RESOURCE);
            };
            claim._reservation.materialize();
            self.partial.push(claim);
        }
        Ok(())
    }
}

pub(crate) struct Prefix {
    pool: ResponsePool,
    key: u64,
    large: bool,
    started: Instant,
    bytes: usize,
    events: usize,
    groups: usize,
    last_reasoning: bool,
    partial: FrameBudget,
    memory: VecDeque<Block>,
    file: Option<disk::Spill>,
    discard: VecDeque<Range<usize>>,
}

impl Prefix {
    #[cfg(test)]
    pub(crate) fn test_start(&self) -> &[u8] {
        self.memory.front().unwrap().as_ref()
    }
    pub(crate) fn len(&self) -> usize {
        self.bytes
    }
    pub(crate) fn events(&self) -> usize {
        self.events
    }
    pub(crate) fn check(
        &mut self,
        reasoning: bool,
        max_groups: usize,
        total: usize,
        max_bytes: usize,
    ) -> Result<(), &'static str> {
        self.events += 1;
        if !reasoning || !self.last_reasoning {
            self.groups += 1;
        }
        self.last_reasoning = reasoning;
        let s = &self.pool.0.stats;
        if self.groups > max_groups || self.events > RAW_EVENT_LIMIT {
            s.item_limit.fetch_add(1, Relaxed);
            Err(PRECOMMIT_ITEM_LIMIT)
        } else if total > max_bytes {
            s.byte_limit.fetch_add(1, Relaxed);
            Err(PRECOMMIT_BYTE_LIMIT)
        } else {
            Ok(())
        }
    }

    pub(crate) fn frame_budget(&self) -> FrameBudget {
        FrameBudget::new(&self.pool)
    }

    pub(crate) fn track_partial(&mut self, len: usize) -> Result<(), &'static str> {
        self.partial.track(len)
    }

    pub(crate) fn mark(&mut self, range: Range<usize>) {
        if let Some(last) = self.discard.back_mut() {
            if last.end == range.start {
                last.end = range.end;
                return;
            }
        }
        self.discard.push_back(range);
    }

    fn threshold(&self) -> u64 {
        let p = &self.pool.0;
        let normal = if self.large {
            p.threshold.min(MIB / 4)
        } else {
            p.threshold
        };
        match p.memory.percent() {
            90.. => 0,
            75.. => normal.min(BLOCK as u64),
            50.. => normal.min(MIB / 4),
            _ => normal,
        }
    }

    pub(crate) async fn append(&mut self, input: Bytes) -> Result<(), &'static str> {
        if input.is_empty() {
            return Ok(());
        }
        self.bytes = self.bytes.saturating_add(input.len());
        if self.store(input).await.is_err() {
            self.pool.0.stats.resource_denied.fetch_add(1, Relaxed);
            return Err(PRECOMMIT_RESOURCE);
        }
        Ok(())
    }

    async fn store(&mut self, mut input: Bytes) -> std::io::Result<()> {
        let p = &self.pool.0;
        let allow_disk = p.disk.cap > 0 && p.max_files > 0;
        if allow_disk && self.file.is_none() && self.bytes as u64 > self.threshold() {
            self.spill(input).await?;
            return Ok(());
        }
        while !input.is_empty() {
            if let Some(last) = self.memory.back_mut() {
                let room = last.data.capacity() - last.data.len();
                if room > 0 {
                    last.data
                        .extend_from_slice(&input.split_to(room.min(input.len())));
                    continue;
                }
            }
            if self.file.is_some() && (!self.memory.is_empty() || input.len() >= BLOCK) {
                return self.spill(input).await;
            }
            let capacity = if self.bytes <= 4096 && self.memory.is_empty() && self.file.is_none() {
                4096
            } else {
                BLOCK
            };
            if let Some(block) = Block::new(&self.pool, capacity) {
                self.memory.push_back(block);
            } else if allow_disk {
                return self.spill(input).await;
            } else {
                return Err(std::io::Error::other("response memory exhausted"));
            }
        }
        Ok(())
    }

    async fn spill(&mut self, input: Bytes) -> std::io::Result<()> {
        let blocks = std::mem::take(&mut self.memory);
        self.file = Some(disk::write(self.pool.clone(), self.file.take(), blocks, input).await?);
        Ok(())
    }

    pub(crate) fn into_reader(mut self, strip: bool) -> Reader {
        Reader {
            memory: std::mem::take(&mut self.memory),
            file: self.file.take(),
            offset: 0,
            remainder: Bytes::new(),
            discard: if strip {
                std::mem::take(&mut self.discard)
            } else {
                VecDeque::new()
            },
        }
    }
}
impl Drop for Prefix {
    fn drop(&mut self) {
        if self.bytes == 0 && self.events == 0 {
            return;
        }
        let s = &self.pool.0.stats;
        let bytes = self.bytes as u64;
        let elapsed = self.started.elapsed().as_millis() as u64;
        s.prefixes.fetch_add(1, Relaxed);
        s.events.fetch_add(self.events as u64, Relaxed);
        s.bytes.fetch_add(bytes, Relaxed);
        s.peak_events.fetch_max(self.events as u64, Relaxed);
        s.peak_bytes.fetch_max(bytes, Relaxed);
        s.total_ms.fetch_add(elapsed, Relaxed);
        s.peak_ms.fetch_max(elapsed, Relaxed);
        let bucket =
            [4096, 65536, 262144, 1048576, 8388608].partition_point(|limit| bytes > *limit);
        s.sizes[bucket].fetch_add(1, Relaxed);
        // Bounded history of prefix size per provider, model and response mode.
        let mut profiles = self.pool.0.profiles.lock().unwrap();
        if profiles.len() < MAX_PROFILES || profiles.contains_key(&self.key) {
            let avg = profiles.entry(self.key).or_insert(bytes);
            *avg = (*avg * 7 + bytes) / 8;
        }
    }
}

pub(crate) struct Reader {
    file: Option<disk::Spill>,
    memory: VecDeque<Block>,
    discard: VecDeque<Range<usize>>,
    offset: usize,
    remainder: Bytes,
}
impl Reader {
    pub(crate) async fn next(&mut self) -> std::io::Result<Option<Bytes>> {
        loop {
            let mut data = if !self.remainder.is_empty() {
                std::mem::take(&mut self.remainder)
            } else if let Some(file) = self.file.take() {
                let (next, bytes) = disk::read(file).await?;
                self.file = next;
                bytes
            } else if let Some(block) = self.memory.pop_front() {
                Bytes::from_owner(block)
            } else {
                return Ok(None);
            };
            // Preserve the original owner through slicing so queued bytes
            // never outlive their resource charge.
            let end = self.offset + data.len();
            let Some(range) = self.discard.front().filter(|r| r.start < end) else {
                self.offset = end;
                return Ok(Some(data));
            };
            let before = range.start.saturating_sub(self.offset);
            let skip_to = range.end.min(end);
            self.remainder = data.split_off(skip_to - self.offset);
            self.offset = skip_to;
            if range.end <= end {
                self.discard.pop_front();
            }
            if before > 0 {
                return Ok(Some(data.slice(..before)));
            }
        }
    }
}

// Mixed routes pull from an HTTP Body. There may be no next poll when a
// downstream stops reading. Keep a spilled descriptor in a separate owner
// that can release it on idle, without prefetching or holding replay pages.
type Reply = tokio::sync::oneshot::Sender<std::io::Result<Option<Bytes>>>;
pub(crate) enum RelayReader {
    Memory(Reader),
    Disk(tokio::sync::mpsc::Sender<Reply>),
}

impl Reader {
    pub(crate) fn for_relay(mut self) -> RelayReader {
        let Some(file) = self.file.as_ref() else {
            return RelayReader::Memory(self);
        };
        let pool = file.pool.clone();
        let (tx, mut requests) = tokio::sync::mpsc::channel::<Reply>(1);
        tokio::spawn(async move {
            let idle = crate::transport::body::downstream_write_timeout();
            loop {
                let reply = match tokio::time::timeout(idle, requests.recv()).await {
                    Ok(Some(reply)) => reply,
                    Ok(None) => break,
                    Err(_) => {
                        pool.slow_client();
                        break;
                    }
                };
                let next = self.next().await;
                let done = !matches!(next, Ok(Some(_)));
                if reply.send(next).is_err() || done {
                    break;
                }
            }
        });
        RelayReader::Disk(tx)
    }
}

impl RelayReader {
    pub(crate) async fn next(&mut self) -> std::io::Result<Option<Bytes>> {
        match self {
            Self::Memory(reader) => reader.next().await,
            Self::Disk(tx) => {
                let (reply, rx) = tokio::sync::oneshot::channel();
                tx.send(reply)
                    .await
                    .map_err(|_| std::io::ErrorKind::TimedOut)?;
                rx.await.map_err(|_| std::io::ErrorKind::UnexpectedEof)?
            }
        }
    }
}
