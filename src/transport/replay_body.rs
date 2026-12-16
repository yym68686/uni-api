//! Request bytes shared by an attempt, its retries and (optionally) token verification.
//! File ranges always refer to the immutable, already admitted request spool.
use super::spool::StoredBody;
use bytes::Bytes;
use futures_util::{stream, StreamExt};
use std::io::{self, BufRead, Read};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncSeekExt, BufReader};

const CHUNK: usize = 64 * 1024;

#[derive(Clone, Default)]
pub(crate) struct ReplayBody {
    data: Bytes,
    disk: Option<Arc<Disk>>,
}

struct Disk {
    source: Arc<InputRanges>,
    spans: Vec<Span>,
    length: usize,
}

struct Span {
    marker_start: usize,
    marker_end: usize,
    start: u64,
    len: usize,
}

impl std::fmt::Debug for ReplayBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReplayBody")
            .field("len", &self.len())
            .finish()
    }
}

impl From<String> for ReplayBody {
    fn from(body: String) -> Self {
        Self {
            data: body.into(),
            disk: None,
        }
    }
}

impl<'de> serde::Deserialize<'de> for ReplayBody {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d).map(Into::into)
    }
}

impl ReplayBody {
    pub(crate) fn len(&self) -> usize {
        self.disk.as_ref().map_or(self.data.len(), |d| d.length)
    }

    pub(crate) fn request(&self, builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        if self.disk.is_none() {
            return builder.body(self.data.clone());
        }
        builder
            .header("Content-Length", self.len())
            .body(reqwest::Body::wrap_stream(self.chunks()))
    }

    // One file cursor per send, even for simultaneous hedge attempts. A slow
    // consumer only retains the current chunk and the buffered file reader.
    fn chunks(&self) -> impl futures_util::Stream<Item = io::Result<Bytes>> + Send + 'static {
        let disk = self.disk.clone().expect("disk body");
        let data = self.data.clone();
        let initial = (None::<BufReader<tokio::fs::File>>, 0usize, 0usize, 0usize);
        stream::try_unfold(
            initial,
            move |(reader, mut index, mut offset, mut cursor)| {
                let disk = disk.clone();
                let data = data.clone();
                async move {
                    let mut file = match reader {
                        Some(file) => file,
                        None => BufReader::with_capacity(CHUNK, disk.source.storage.open().await?),
                    };
                    let mut out = Vec::with_capacity(CHUNK);
                    while out.len() < CHUNK {
                        let span = disk.spans.get(index);
                        let end = span.map_or(data.len(), |s| s.marker_start);
                        if cursor < end {
                            let next = end.min(cursor + CHUNK - out.len());
                            out.extend_from_slice(&data[cursor..next]);
                            cursor = next;
                            continue;
                        }
                        let Some(span) = span else { break };
                        if offset == 0 {
                            // Adjacent input items usually only have a few bytes of
                            // JSON between them. Keep read-ahead instead of issuing
                            // a seek and a blocking-pool dispatch for every field.
                            let previous = index.checked_sub(1).map_or(0, |i| {
                                let prev = &disk.spans[i];
                                prev.start + prev.len as u64
                            });
                            match span.start.checked_sub(previous) {
                                Some(gap) if gap <= CHUNK as u64 => {
                                    let mut skip = gap as usize;
                                    while skip > 0 {
                                        let n = skip.min(file.fill_buf().await?.len());
                                        if n == 0 {
                                            return Err(io::ErrorKind::UnexpectedEof.into());
                                        }
                                        file.consume(n);
                                        skip -= n;
                                    }
                                }
                                _ => {
                                    file.seek(io::SeekFrom::Start(span.start)).await?;
                                }
                            }
                        }
                        let size = (CHUNK - out.len()).min(span.len - offset);
                        let pos = out.len();
                        out.resize(pos + size, 0);
                        file.read_exact(&mut out[pos..]).await?;
                        offset += size;
                        if offset == span.len {
                            cursor = span.marker_end;
                            index += 1;
                            offset = 0;
                        }
                    }
                    Ok((!out.is_empty())
                        .then_some((Bytes::from(out), (Some(file), index, offset, cursor))))
                }
            },
        )
    }

    // The token counter only selects fields and removes IDs. It never needs
    // to decode the strings held by the request spool.
    pub(crate) fn map_metadata(
        self,
        filter: impl FnOnce(&[u8]) -> Option<serde_json::Value>,
    ) -> Option<Self> {
        let data = Bytes::from(serde_json::to_vec(&filter(&self.data)?).ok()?);
        match self.disk {
            Some(disk) => disk.source.render(data).ok(),
            None => Some(data.into()),
        }
    }

    pub(crate) async fn bytes(&self) -> io::Result<Bytes> {
        if self.disk.is_none() {
            return Ok(self.data.clone());
        }
        let mut output = Vec::with_capacity(self.len());
        let chunks = self.chunks();
        futures_util::pin_mut!(chunks);
        while let Some(chunk) = chunks.next().await {
            output.extend_from_slice(&chunk?)
        }
        Ok(output.into())
    }
}

// Only ordinary string values whose semantics are opaque to Responses routing
// may be left on disk. IDs, roles, compaction state, audio and schema remain visible.
const MIN_STRING: usize = 2048;
const MAX_SPANS: usize = 8192;
const MAX_METADATA: usize = 4 << 20;

fn valid_string(raw: &[u8]) -> bool {
    if memchr::memchr(b'\\', raw).is_none() {
        serde_json::from_slice::<&str>(raw).is_ok()
    } else {
        serde_json::from_slice::<String>(raw).is_ok()
    }
}

// Validate a long JSON string incrementally. At most 11 trailing bytes can
// belong to an incomplete scalar (two consecutive UTF-16 surrogate escapes).
// Keeping that suffix also preserves the parity of backslashes before a quote.
fn consume_prefix(raw: &mut Vec<u8>) -> Option<()> {
    let end = raw.len();
    raw.push(b'"');
    for split in (end - 11..=end).rev() {
        let saved = std::mem::replace(&mut raw[split], b'"');
        let ok = valid_string(&raw[..=split]);
        raw[split] = saved;
        if ok {
            raw.copy_within(split..end, 1);
            raw.truncate(1 + end - split);
            return Some(());
        }
    }
    None
}

pub(crate) struct InputRanges {
    storage: StoredBody,
    prefix: String,
    ranges: Vec<(u64, usize)>,
}

impl InputRanges {
    pub(crate) fn disk_bytes(&self) -> usize {
        self.ranges.iter().map(|(_, n)| n).sum()
    }

    // Strings are scanned with a bounded scratch buffer. serde_json validates
    // both the omitted literals (including surrogate pairs) and the remaining
    // document. Any unsupported shape takes the ordinary parser.
    pub(super) fn project(
        storage: StoredBody,
        mut file: impl io::BufRead,
    ) -> Option<(serde_json::Value, Self)> {
        use ring::rand::{SecureRandom, SystemRandom};
        let mut nonce = [0u8; 16];
        SystemRandom::new().fill(&mut nonce).ok()?;
        let prefix = format!("__uni_{}_", hex::encode(nonce));
        let mut ranges = Vec::new();
        let mut small = Vec::new();
        let mut literal = Vec::new();
        let mut pos = 0u64;
        let mut opaque = false;
        let mut encrypted = false;
        loop {
            let from = small.len();
            if from >= MAX_METADATA {
                return None;
            }
            let n = file
                .by_ref()
                .take((MAX_METADATA - from) as u64)
                .read_until(b'"', &mut small)
                .ok()?;
            pos += n as u64;
            if n == 0 {
                break;
            }
            if small.last() != Some(&b'"') {
                break;
            }
            let mut value = opaque
                && std::str::from_utf8(&small[from..small.len() - 1])
                    .ok()?
                    .trim_matches([' ', '\t', '\n', '\r'])
                    == ":";
            small.pop();
            let start = pos - 1;
            literal.clear();
            literal.push(b'"');
            loop {
                if value && literal.len() == CHUNK {
                    consume_prefix(&mut literal)?;
                }
                let limit = if value { CHUNK } else { MAX_METADATA };
                let left = limit.checked_sub(literal.len())?;
                let read = file
                    .by_ref()
                    .take(left as u64)
                    .read_until(b'"', &mut literal)
                    .ok()?;
                if read == 0 {
                    return None;
                }
                pos += read as u64;
                // The checkpoint prefix may itself contain JSON escapes.
                // Never hide it from restore_history, even across chunks.
                if value && encrypted && pos - start == literal.len() as u64 {
                    let head = &literal[1..literal.len().min(12)];
                    if head == b"compact-v1:" || head.contains(&b'\\') {
                        value = false;
                    }
                }
                if literal.last() != Some(&b'"') {
                    continue;
                }
                let slashes = literal
                    .iter()
                    .rev()
                    .skip(1)
                    .take_while(|&&ch| ch == b'\\')
                    .count();
                if slashes % 2 == 0 {
                    break;
                }
            }
            let len = usize::try_from(pos - start).ok()?;
            encrypted = literal == br#""encrypted_content""#;
            opaque = !value
                && matches!(
                    literal.as_slice(),
                    br#""input""#
                        | br#""content""#
                        | br#""output""#
                        | br#""text""#
                        | br#""arguments""#
                        | br#""image_url""#
                        | br#""file_data""#
                        | br#""encrypted_content""#
                );
            if value && len >= MIN_STRING {
                if ranges.len() >= MAX_SPANS {
                    return None;
                }
                // The original literal is replayed verbatim. Validate without
                // retaining a second decoded copy in the request object.
                if !valid_string(&literal) {
                    return None;
                }
                small.extend_from_slice(format!("\"{prefix}{}\"", ranges.len()).as_bytes());
                ranges.push((start, len));
            } else {
                if small.len() + literal.len() > MAX_METADATA {
                    return None;
                }
                small.extend_from_slice(&literal);
            }
        }
        if ranges.is_empty() || small.len() >= MAX_METADATA {
            return None;
        }
        let payload: serde_json::Value = serde_json::from_slice(&small).ok()?;
        let input = payload.get("input")?;
        if input.as_array().is_some_and(|items| {
            items
                .iter()
                .any(|item| item["type"] == "compaction_trigger")
        }) {
            return None;
        }
        // Never allow references into tools, instructions, or configuration.
        let mut found = 0;
        fn count(v: &serde_json::Value, prefix: &str, n: &mut usize) {
            match v {
                serde_json::Value::Object(o) => o.values().for_each(|v| count(v, prefix, n)),
                serde_json::Value::Array(a) => a.iter().for_each(|v| count(v, prefix, n)),
                serde_json::Value::String(s) if s.starts_with(prefix) => *n += 1,
                _ => {}
            }
        }
        count(input, &prefix, &mut found);
        if found != ranges.len() {
            return None;
        }
        Some((
            payload,
            Self {
                storage,
                prefix,
                ranges,
            },
        ))
    }

    pub(crate) fn render(self: &Arc<Self>, data: Bytes) -> Result<ReplayBody, String> {
        let mut spans = Vec::with_capacity(self.ranges.len());
        let marker = format!("\"{}", self.prefix);
        let mut length = data.len();
        for marker_start in memchr::memmem::find_iter(&data, marker.as_bytes()) {
            let digits = marker_start + marker.len();
            let marker_end = digits
                + memchr::memchr(b'"', &data[digits..]).ok_or("invalid input reference")?
                + 1;
            let index = std::str::from_utf8(&data[digits..marker_end - 1])
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or("invalid input reference")?;
            let &(start, len) = self.ranges.get(index).ok_or("invalid input range")?;
            length = length
                .checked_add(len)
                .and_then(|n| n.checked_sub(marker_end - marker_start))
                .ok_or("input size overflow")?;
            spans.push(Span {
                marker_start,
                marker_end,
                start,
                len,
            });
        }
        if spans.is_empty() {
            return Ok(ReplayBody::from(data));
        }
        Ok(ReplayBody {
            data,
            disk: Some(Arc::new(Disk {
                source: self.clone(),
                spans,
                length,
            })),
        })
    }
}

impl From<Bytes> for ReplayBody {
    fn from(data: Bytes) -> Self {
        Self { data, disk: None }
    }
}
