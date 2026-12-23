use super::*;

fn pool(memory: u64, threshold: u64) -> ResponsePool {
    let mut pool = ResponsePool::new(ResourceGovernor::unconstrained_for_test());
    let p = Arc::get_mut(&mut pool.0).unwrap();
    p.memory.cap = memory;
    p.threshold = threshold;
    p.disk.cap = 4 * MIB;
    p.max_files = 1;
    p.files = Arc::new(Semaphore::new(1));
    p.io = Arc::new(Semaphore::new(1));
    pool
}

fn empty(pool: &ResponsePool) {
    let snapshot = pool.snapshot();
    for key in [
        "memory_bytes",
        "spool_bytes",
        "open_files",
        "write_queue_bytes",
    ] {
        assert_eq!(snapshot[key], 0, "{key}");
    }
}

#[tokio::test]
async fn block_charge_follows_last_downstream_slice() {
    let pool = pool(MIB, MIB);
    let mut prefix = pool.prefix("p", "m", "raw");
    prefix.append(Bytes::from_static(b"12345")).await.unwrap();
    prefix.mark(1..3);
    let mut reader = prefix.into_reader(true);
    let first = reader.next().await.unwrap().unwrap();
    assert_eq!(first, "1");
    assert_eq!(reader.next().await.unwrap().unwrap(), "45");
    assert!(reader.next().await.unwrap().is_none());
    drop(reader);
    assert_eq!(pool.snapshot()["memory_bytes"], 4096);
    drop(first);
    empty(&pool);
}

#[cfg(unix)]
#[tokio::test]
async fn replay_crosses_disk_and_memory_and_only_strips_matching_priming() {
    let pool = pool(MIB, BLOCK as u64);
    for strip in [false, true] {
        let mut prefix = pool.prefix("p", "m", "mode");
        prefix.append(Bytes::from_static(b"begin")).await.unwrap();
        prefix.append(vec![b'x'; BLOCK * 2].into()).await.unwrap();
        prefix.append(Bytes::from_static(b"end")).await.unwrap();
        prefix.mark(5..BLOCK + 7);
        prefix.mark(BLOCK + 7..BLOCK * 2 + 6);
        assert_eq!(pool.snapshot()["open_files"], 1);
        let mut reader = prefix.into_reader(strip);
        let mut data = Vec::new();
        while let Some(part) = reader.next().await.unwrap() {
            data.extend_from_slice(&part);
        }
        let expected = if strip {
            "beginnd".to_owned()
        } else {
            format!("begin{}end", "x".repeat(BLOCK * 2))
        };
        assert_eq!(data.len(), expected.len());
        assert_eq!(data, expected.as_bytes());
        empty(&pool);
    }
}

#[cfg(unix)]
#[tokio::test]
async fn cancellation_and_quota_do_not_leak_claims() {
    let pool = pool(MIB, 0);
    let mut a = pool.prefix("p", "m", "mode");
    a.append(vec![1; BLOCK].into()).await.unwrap();
    let mut b = pool.prefix("p", "m", "mode");
    assert_eq!(
        b.append(vec![2; BLOCK].into()).await,
        Err(PRECOMMIT_RESOURCE)
    );
    assert_eq!(pool.snapshot()["spool_bytes"], BLOCK);
    drop(a);
    drop(b);
    empty(&pool);

    let mut a = pool.prefix("p", "m", "mode");
    let lock = pool.0.io.acquire().await.unwrap();
    let mut pending = Box::pin(a.append(vec![1; BLOCK].into()));
    assert!(futures_util::poll!(&mut pending).is_pending());
    assert_eq!(pool.snapshot()["open_files"], 1);
    assert_eq!(pool.snapshot()["write_queue_bytes"], BLOCK);
    drop(pending);
    drop(a);
    drop(lock);
    empty(&pool);
}

#[tokio::test]
async fn bounded_memory_only_and_partial_frames() {
    let mut pool = pool(BLOCK as u64 * 2, MIB);
    Arc::get_mut(&mut pool.0).unwrap().disk.cap = 0;
    let mut a = pool.prefix("p", "m", "mode");
    a.track_partial(BLOCK + 1).unwrap();
    assert_eq!(a.track_partial(BLOCK * 2 + 1), Err(PRECOMMIT_RESOURCE));
    assert!(!pool.allow_extra(false));
    a.track_partial(0).unwrap();
    empty(&pool);
    a.append(vec![1; BLOCK].into()).await.unwrap();
    assert_eq!(a.threshold(), MIB / 4);
    a.append(vec![2; BLOCK].into()).await.unwrap();
    assert_eq!(a.threshold(), 0);
    assert_eq!(
        a.append(Bytes::from_static(b"too large")).await,
        Err(PRECOMMIT_RESOURCE)
    );
    drop(a);
    empty(&pool);
}

#[tokio::test]
async fn profile_is_local_to_the_provider_model_and_mode() {
    let pool = pool(2 * MIB, MIB);
    let mut a = pool.prefix("p", "m", "mode");
    a.append(vec![1; MIB as usize / 2].into()).await.unwrap();
    drop(a);
    assert_eq!(pool.prefix("p", "m", "mode").threshold(), MIB / 4);
    for (p, m, mode) in [
        ("p2", "m", "mode"),
        ("p", "m2", "mode"),
        ("p", "m", "other"),
    ] {
        assert_eq!(pool.prefix(p, m, mode).threshold(), MIB);
    }
    empty(&pool);
}

#[test]
fn retry_tokens_scale_down_before_memory_is_exhausted() {
    let mut b = RetryBudget {
        tokens: 8.0,
        rate: 4,
        last: Instant::now(),
    };
    assert!(!b.take(90, false));
    assert!(!b.take(75, true));
    assert!(b.take(75, false));
    assert!(b.take(50, true));
    assert!(b.take(50, false));
    assert!(!b.take(0, false));
    b.last -= Duration::from_secs(3);
    assert!(b.take(0, true));
    b.rate = 0;
    assert!(!b.take(0, false));
}
