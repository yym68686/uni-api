//! Attempt-local silence, measured at the upstream HTTP body boundary.
//! Accumulate pending reads only. Time spent decoding, forwarding or waiting
//! for downstream capacity must not be charged to the provider.
use super::passive::{Policy, Receipt, Tracker};
use super::stream::TransportTiming;
use bytes::Bytes;
use futures_util::{stream::poll_fn, Stream};
use std::{
    pin::Pin,
    sync::{Arc, Mutex},
    task::Poll,
    time::Duration,
};
use tokio::time::Instant;

#[derive(Clone, Debug, Default)]
pub(crate) struct StreamGaps(Arc<Mutex<Clock>>);

#[derive(Debug, Default)]
struct Clock {
    tracker: Tracker,
    started: bool,
    pending: Option<Instant>,
    transport: Duration,
    output: Duration,
    max_transport: Duration,
    max_output: Duration,
}

impl Clock {
    fn ready(&mut self, now: Instant, nonempty: bool) {
        if let Some(start) = self.pending.take() {
            let wait = now.saturating_duration_since(start);
            self.transport += wait;
            self.output += wait;
            self.max_transport = self.max_transport.max(self.transport);
            self.max_output = self.max_output.max(self.output);
        }
        if nonempty {
            self.started = true;
            self.transport = Duration::ZERO;
        }
    }

    fn snapshot(&self, now: Instant) -> Option<(u64, u64)> {
        // A timeout/disconnect may end an attempt without another Ready.
        let tail = self
            .pending
            .map(|t| now.saturating_duration_since(t))
            .unwrap_or_default();
        self.started.then(|| {
            (
                self.max_transport.max(self.transport + tail).as_millis() as u64,
                self.max_output.max(self.output + tail).as_millis() as u64,
            )
        })
    }
}

impl StreamGaps {
    pub(crate) fn configure(&self, policy: Policy) {
        self.0.lock().unwrap().tracker = Tracker::new(policy);
    }
    pub(crate) fn observe_response(&self, kind: &str, payload: &serde_json::Value) {
        if matches!(
            kind,
            "response.created"
                | "response.in_progress"
                | "response.completed"
                | "response.done"
                | "response.failed"
                | "response.incomplete"
                | "response.cancelled"
                | "response.error"
                | "error"
        ) {
            self.0.lock().unwrap().tracker.observe(kind, payload);
        }
    }
    pub(crate) fn labels(&self) -> (Option<Receipt>, bool) {
        let clock = self.0.lock().unwrap();
        (
            clock.tracker.receipt(),
            matches!(clock.tracker.policy, Policy::Probe),
        )
    }
    pub(crate) fn from_response(response: &reqwest::Response) -> Self {
        response
            .extensions()
            .get::<Self>()
            .cloned()
            .unwrap_or_default()
    }

    pub(crate) fn observe<S, E>(
        &self,
        mut source: S,
    ) -> impl Stream<Item = Result<Bytes, E>> + Unpin
    where
        S: Stream<Item = Result<Bytes, E>> + Unpin,
    {
        let tracker = self.clone();
        poll_fn(move |cx| {
            let next = Pin::new(&mut source).poll_next(cx);
            let mut clock = tracker.0.lock().unwrap();
            match &next {
                Poll::Pending if clock.started => {
                    clock.pending.get_or_insert_with(Instant::now);
                }
                Poll::Pending => (),
                Poll::Ready(item) => clock.ready(
                    Instant::now(),
                    matches!(item, Some(Ok(bytes)) if !bytes.is_empty()),
                ),
            }
            next
        })
    }

    pub(crate) fn output(&self) {
        self.0.lock().unwrap().output = Duration::ZERO;
    }

    pub(crate) fn maxima(&self) -> (Option<u64>, Option<u64>) {
        self.0.lock().unwrap().snapshot(Instant::now()).unzip()
    }

    pub(crate) fn timing(&self) -> Option<TransportTiming> {
        let (max_transport_gap_ms, max_output_gap_ms) = self.maxima();
        let (passive, probe) = self.labels();
        if passive.is_none() {
            max_transport_gap_ms?;
        }
        Some(TransportTiming {
            passive,
            probe,
            schema: 1,
            origin: "upstream_stream_read".into(),
            max_transport_gap_ms,
            max_output_gap_ms,
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn heartbeat_resets_transport_only_and_timeout_includes_tail() {
        let gaps = StreamGaps::default();
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        {
            let mut c = gaps.0.lock().unwrap();
            c.ready(at(0), false);
            assert_eq!(c.snapshot(at(150)), None);
            c.ready(at(150), true);
            // 200s without polling for input does not count.
            c.pending = Some(at(350));
            c.ready(at(410), true);
            c.pending = Some(at(410));
            c.ready(at(430), false);
            c.pending = Some(at(430));
            c.ready(at(470), true);
            assert_eq!(c.snapshot(at(470)), Some((60_000, 120_000)));
        }
        gaps.output();
        let mut c = gaps.0.lock().unwrap();
        c.pending = Some(at(470));
        assert_eq!(c.snapshot(at(590)), Some((120_000, 120_000)));
        assert!(StreamGaps::default().timing().is_none());
    }
}
