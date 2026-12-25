//! Durable affinity for asynchronous work. Persist no task body, result URL,
//! bearer token or raw task ID. Resolve credentials from the current graph.
use crate::config::snapshot::Provider;
use crate::runtime::{clock::unix_seconds, state::GatewayRuntime};
use rusqlite::{params, Connection, OptionalExtension};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Mutex, OnceLock},
    time::Duration,
};

#[derive(Clone)]
pub(crate) struct VideoTaskRoute {
    pub provider_name: String,
    pub request_model: String,
    pub provider_key: String,
    pub video_tokens: Option<i64>,
}

#[derive(Clone)]
struct Record {
    target: String,
    model: String,
    binding: String,
    slot: String,
    owner: String,
    tokens: Option<i64>,
    seen: i64,
    finished: bool,
}

const RESULT_TTL: i64 = 86400;
const IDLE_TTL: i64 = 30 * 86400;

fn digest(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
}

fn binding(provider: &Provider, model: &str, key: &str) -> String {
    let prefs = &provider.preferences;
    let fields = serde_json::json!([
        provider.name.as_ref(),
        provider.engine.as_ref(),
        provider.base_url.as_ref(),
        model,
        provider.models.get(model),
        prefs.get("video_routes"),
        prefs.get("access_key"),
        prefs.get("secret_key"),
        prefs.get("headers"),
        prefs.get("proxy"),
        key
    ]);
    digest(&fields.to_string())
}

fn path() -> PathBuf {
    std::env::var_os("UNI_API_VIDEO_TASK_DB")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("./data/video-routes.sqlite3"))
}

fn open(path: &std::path::Path) -> Result<Connection, ()> {
    // Resolve the operator-owned directory (macOS /var is a symlink) but
    // never follow a symlink at the database leaf or enable SQLite URI parsing.
    use rusqlite::OpenFlags as Flags;
    let resolved = if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|_| ())?;
        parent
            .canonicalize()
            .map_err(|_| ())?
            .join(path.file_name().ok_or(())?)
    } else {
        path.to_path_buf()
    };
    let conn = Connection::open_with_flags(
        resolved,
        Flags::SQLITE_OPEN_READ_WRITE | Flags::SQLITE_OPEN_CREATE | Flags::SQLITE_OPEN_NOFOLLOW,
    )
    .map_err(|_| ())?;
    conn.busy_timeout(Duration::from_secs(2)).map_err(|_| ())?;
    conn.execute_batch("CREATE TABLE IF NOT EXISTS routes(
        task TEXT PRIMARY KEY, owner TEXT NOT NULL, target TEXT NOT NULL, model TEXT NOT NULL,
        binding TEXT NOT NULL, slot TEXT NOT NULL, tokens INTEGER, seen INTEGER NOT NULL, finished INTEGER NOT NULL
    ); CREATE INDEX IF NOT EXISTS route_age ON routes(finished,seen);
    CREATE INDEX IF NOT EXISTS route_slot ON routes(slot,finished,seen);").map_err(|_|())?;
    Ok(conn)
}

fn save(conn: &Connection, id: &str, r: &Record) -> Result<bool, ()> {
    conn.execute(
        "DELETE FROM routes WHERE (finished=1 AND seen<?1) OR (finished=0 AND seen<?2)",
        params![r.seen - RESULT_TTL, r.seen - IDLE_TTL],
    )
    .map_err(|_| ())?;
    conn.execute("INSERT INTO routes(task,owner,target,model,binding,slot,tokens,seen,finished)
        VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)
        ON CONFLICT(task) DO UPDATE SET seen=excluded.seen, finished=MAX(routes.finished,excluded.finished)
        WHERE routes.owner=excluded.owner AND routes.binding=excluded.binding",
        params![id,r.owner,r.target,r.model,r.binding,r.slot,r.tokens,r.seen,r.finished])
        .map_err(|_|()).map(|count| count==1)
}

fn read(conn: &Connection, id: &str) -> Result<Option<Record>, ()> {
    conn.query_row(
        "SELECT target,model,binding,slot,owner,tokens,seen,finished FROM routes WHERE task=?1",
        [id],
        |row| {
            Ok(Record {
                target: row.get(0)?,
                model: row.get(1)?,
                binding: row.get(2)?,
                slot: row.get(3)?,
                owner: row.get(4)?,
                tokens: row.get(5)?,
                seen: row.get(6)?,
                finished: row.get(7)?,
            })
        },
    )
    .optional()
    .map_err(|_| ())
}

// Keep a bounded emergency copy only on a failed disk write. Never ask the
// client to replay a paid creation after receiving an upstream task ID.
fn fallback() -> &'static Mutex<HashMap<String, Record>> {
    static PENDING: OnceLock<Mutex<HashMap<String, Record>>> = OnceLock::new();
    PENDING.get_or_init(Default::default)
}

pub(crate) enum VideoTaskEvent {
    Created(bool),
    Polled(bool),
}

pub(crate) async fn remember_video_task(
    task: &str,
    provider: &Provider,
    model: &str,
    key: &str,
    owner: &str,
    tokens: Option<i64>,
    event: VideoTaskEvent,
) {
    let id = digest(task);
    let finished = match event {
        VideoTaskEvent::Created(done) | VideoTaskEvent::Polled(done) => done,
    };
    let record = Record {
        target: provider.name.to_string(),
        model: model.to_owned(),
        slot: digest(key),
        binding: binding(provider, model, key),
        owner: owner.to_owned(),
        tokens,
        seen: unix_seconds(),
        finished,
    };
    let _ = tokio::task::spawn_blocking(move || {
        let conn = open(&path());
        // A legacy GET must never claim ownership of an unknown task.
        if matches!(event, VideoTaskEvent::Polled(_)) {
            let known = fallback()
                .lock()
                .unwrap()
                .get(&id)
                .cloned()
                .or_else(|| read(conn.as_ref().ok()?, &id).ok().flatten());
            if !known.is_some_and(|r| r.owner == record.owner && r.binding == record.binding) {
                return;
            }
        }
        let saved = conn.and_then(|conn| save(&conn, &id, &record));
        let mut pending = fallback().lock().unwrap();
        if let Ok(written) = saved {
            pending.remove(&id);
            if !written {
                eprintln!(r#"{{"event_type":"video_route_conflict"}}"#);
            }
            return;
        }
        pending
            .retain(|_, r| record.seen - r.seen <= if r.finished { RESULT_TTL } else { IDLE_TTL });
        if pending
            .get(&id)
            .is_some_and(|r| r.owner != record.owner || r.binding != record.binding)
        {
            return;
        }
        eprintln!(r#"{{"event_type":"video_route_write_failed"}}"#);
        if pending.len() >= 4096 {
            if let Some(old) = pending
                .iter()
                .min_by_key(|(_, r)| r.seen)
                .map(|(k, _)| k.clone())
            {
                pending.remove(&old);
            }
        }
        pending.insert(id, record);
    })
    .await;
}

pub(crate) async fn video_task_route_for_path(
    pathname: &str,
    runtime: &GatewayRuntime,
    owner: &str,
) -> Result<Option<VideoTaskRoute>, u16> {
    let Some(task) = pathname.strip_prefix("/v1/video/tasks/") else {
        return Ok(None);
    };
    let id = digest(task);
    let result = tokio::task::spawn_blocking(move || {
        if let Some(record) = fallback().lock().unwrap().get(&id).cloned() {
            return Ok(Some(record));
        }
        open(&path()).and_then(|conn| read(&conn, &id))
    })
    .await
    .map_err(|_| 503u16)?
    .map_err(|_| 503u16)?;
    let Some(record) = result else {
        return Ok(None);
    };
    if record.owner != owner {
        return Err(404);
    }
    let snapshot = runtime.snapshot().await.ok_or(503u16)?;
    let p = snapshot
        .providers_by_name
        .get(&record.target)
        .ok_or(503u16)?;
    let p = crate::config::model_protocol::effective(p.clone(), &record.model);
    let key = runtime
        .upstream
        .bound_video_key(&p, &record.slot)
        .filter(|k| binding(&p, &record.model, k) == record.binding)
        .ok_or(503u16)?;
    Ok(Some(VideoTaskRoute {
        provider_name: record.target,
        request_model: record.model,
        provider_key: key,
        video_tokens: record.tokens,
    }))
}

pub(crate) fn active_video_tasks(slot: &str) -> u64 {
    let now = unix_seconds();
    let count = fallback()
        .lock()
        .unwrap()
        .values()
        .filter(|r| !r.finished && r.slot == slot && r.seen >= now - IDLE_TTL)
        .count() as u64;
    let path = path();
    if !path.exists() {
        return count;
    }
    // Unknown drain state must not authorize retirement.
    count
        + open(&path)
            .and_then(|conn| {
                conn.query_row(
                    "SELECT count(*) FROM routes WHERE slot=?1 AND finished=0 AND seen>=?2",
                    params![slot, now - IDLE_TTL],
                    |row| row.get::<_, u64>(0),
                )
                .map_err(|_| ())
            })
            .unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retire_completed_routes_without_evicting_active_jobs() {
        let conn = open(std::path::Path::new(":memory:")).unwrap();
        let mut r = Record {
            target: "p".into(),
            model: "m".into(),
            binding: "b".into(),
            slot: "k".into(),
            owner: "u".into(),
            tokens: Some(123),
            seen: 1,
            finished: false,
        };
        assert!(save(&conn, "active", &r).unwrap());
        let mut other = r.clone();
        other.owner = "other".into();
        assert!(!save(&conn, "active", &other).unwrap());
        assert_eq!(read(&conn, "active").unwrap().unwrap().owner, "u");
        r.finished = true;
        save(&conn, "finished", &r).unwrap();
        r.seen += RESULT_TTL + 1;
        save(&conn, "later", &r).unwrap();
        assert!(read(&conn, "finished").unwrap().is_none());
        assert_eq!(read(&conn, "active").unwrap().unwrap().tokens, Some(123));
    }
}
