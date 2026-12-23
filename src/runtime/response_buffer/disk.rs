//! Sequential anonymous spill files. The worker owns the descriptor, disk
//! charge and I/O permit until the OS operation returns, even on cancellation.
use super::*;
use std::fs::File;
#[cfg(unix)]
use std::fs::OpenOptions;
use std::io::{self, Read, Seek, Write};
use tokio::sync::OwnedSemaphorePermit;
use tokio::time::timeout;

pub(super) struct Spill {
    file: File,
    pub(super) pool: ResponsePool,
    _slot: OwnedSemaphorePermit,
    bytes: u64,
    read: u64,
}
impl Drop for Spill {
    fn drop(&mut self) {
        self.pool.0.disk.used.fetch_sub(self.bytes, Relaxed);
    }
}

fn open(pool: ResponsePool, slot: OwnedSemaphorePermit) -> io::Result<Spill> {
    let p = &pool.0;
    std::fs::create_dir_all(&p.directory)?;
    let file = anonymous_file(&p.directory)?;
    p.stats.spills.fetch_add(1, Relaxed);
    Ok(Spill {
        file,
        pool,
        _slot: slot,
        bytes: 0,
        read: 0,
    })
}

#[cfg(target_os = "linux")]
pub(super) fn supported(directory: &std::path::Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    // A new directory inherits its closest existing parent's filesystem.
    let path = directory
        .ancestors()
        .find(|p| p.exists())
        .unwrap_or_else(|| std::path::Path::new("."));
    let Ok(path) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    let mut stats = std::mem::MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: path is NUL-terminated and statfs initializes stats on success.
    unsafe {
        libc::statfs(path.as_ptr(), stats.as_mut_ptr()) == 0
            && stats.assume_init().f_type != libc::TMPFS_MAGIC
    }
}

#[cfg(not(target_os = "linux"))]
pub(super) fn supported(_: &std::path::Path) -> bool {
    cfg!(unix)
}

#[cfg(unix)]
fn anonymous_file(directory: &std::path::Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    #[cfg(target_os = "linux")]
    {
        if !supported(directory) {
            return Err(io::Error::other(
                "response spool requires disk-backed storage",
            ));
        }
        if let Ok(file) = OpenOptions::new()
            .read(true)
            .write(true)
            .mode(0o600)
            .custom_flags(libc::O_TMPFILE)
            .open(directory)
        {
            return Ok(file);
        }
    }
    // Unlink before writing any bytes. A crash or abort closes the final fd.
    static ID: AtomicU64 = AtomicU64::new(0);
    let name = format!(
        ".uni-response-{}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        ID.fetch_add(1, Relaxed)
    );
    let path = directory.join(name);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)?;
    std::fs::remove_file(path)?;
    Ok(file)
}

#[cfg(not(unix))]
fn anonymous_file(_: &std::path::Path) -> io::Result<File> {
    Err(io::Error::other("anonymous response files unavailable"))
}

async fn run<T: Send + 'static>(
    pool: ResponsePool,
    job: impl FnOnce() -> io::Result<T> + Send + 'static,
) -> io::Result<T> {
    let start = Instant::now();
    let result = timeout(IO_TIMEOUT, async {
        let permit = pool
            .0
            .io
            .clone()
            .acquire_owned()
            .await
            .map_err(io::Error::other)?;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            job()
        })
        .await
        .map_err(io::Error::other)?
    })
    .await
    .unwrap_or_else(|_| Err(io::ErrorKind::TimedOut.into()));
    let s = &pool.0.stats;
    s.io_ms
        .fetch_add(start.elapsed().as_millis() as u64, Relaxed);
    if result.is_err() {
        s.io_errors.fetch_add(1, Relaxed);
    }
    result
}

pub(super) async fn write(
    pool: ResponsePool,
    file: Option<Spill>,
    blocks: VecDeque<Block>,
    input: Bytes,
) -> io::Result<Spill> {
    let slot = if file.is_none() {
        Some(
            pool.0
                .files
                .clone()
                .try_acquire_owned()
                .map_err(io::Error::other)?,
        )
    } else {
        None
    };
    let pending = pool
        .0
        .pending_writes
        .clone()
        .try_acquire_many_owned(u32::try_from(input.len()).map_err(io::Error::other)?)
        .map_err(io::Error::other)?;
    run(pool.clone(), move || {
        let _pending = pending;
        let size = blocks.iter().map(|b| b.data.len() as u64).sum::<u64>() + input.len() as u64;
        let p = &pool.0;
        let mut file = match file {
            Some(f) => f,
            None => open(pool.clone(), slot.expect("reserved new response file"))?,
        };
        if !p.disk.take(size) {
            return Err(io::Error::other("response disk budget exhausted"));
        }
        file.bytes += size;
        p.governor
            .local_capacity(&p.directory, size + 64 * MIB)
            .map_err(|_| io::Error::other("response disk headroom"))?;
        for b in blocks {
            file.file.write_all(&b.data)?;
        }
        file.file.write_all(&input)?;
        p.stats.written.fetch_add(size, Relaxed);
        Ok(file)
    })
    .await
}

struct Page {
    data: Vec<u8>,
    _permit: OwnedSemaphorePermit,
}
impl AsRef<[u8]> for Page {
    fn as_ref(&self) -> &[u8] {
        &self.data
    }
}

pub(super) async fn read(mut file: Spill) -> io::Result<(Option<Spill>, Bytes)> {
    let pool = file.pool.clone();
    // Never hold an I/O slot while waiting for a slow downstream to release a page.
    let page = timeout(
        crate::transport::body::downstream_write_timeout(),
        pool.0.replay.clone().acquire_owned(),
    )
    .await
    .map_err(|_| io::Error::from(io::ErrorKind::TimedOut))?
    .map_err(io::Error::other)?;
    run(pool, move || {
        if file.read == 0 {
            file.file.rewind()?;
        }
        let bytes = (file.bytes - file.read).min(BLOCK as u64) as usize;
        let mut data = vec![0u8; bytes];
        file.file.read_exact(&mut data)?;
        file.read += bytes as u64;
        file.pool.0.stats.replayed.fetch_add(bytes as u64, Relaxed);
        Ok((
            (file.read < file.bytes).then_some(file),
            Bytes::from_owner(Page {
                data,
                _permit: page,
            }),
        ))
    })
    .await
}
