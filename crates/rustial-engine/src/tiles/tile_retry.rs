//! Exponential retry backoff for failed tile fetches.
//!
//! [`TileManager`](crate::tiles::tile_manager::TileManager) and
//! [`TerrainManager`](crate::terrain::TerrainManager) request every desired
//! tile that has no payload.  Without a retry gate, a source that fails fast
//! (an HTTP 403/429 for a rejected API key, an offline network, a CORS
//! rejection in the browser) would receive a fresh request for every visible
//! tile on every frame.
//!
//! [`TileRetryBackoff`] records consecutive failures per tile and spaces
//! retries exponentially: one second after the first failure, doubling per
//! further failure, capped at one minute.  A successful response clears the
//! tile's history.
//!
//! Nothing is in flight while a backoff runs, so the map's idle gating asks
//! [`TileRetryBackoff::has_due_retry`] whether a retry for the current view
//! has come due; otherwise a stationary map would never issue it.

use rustial_math::TileId;
use std::collections::HashMap;
use std::time::Duration;
use web_time::Instant;

/// Delay before the first retry of a failed tile.
pub(crate) const BASE_RETRY_DELAY: Duration = Duration::from_secs(1);

/// Upper bound for the retry delay after repeated failures.
const MAX_RETRY_DELAY: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Copy)]
struct FailureRecord {
    consecutive_failures: u32,
    retry_at: Instant,
}

/// Per-tile exponential backoff for failed fetches.
#[derive(Debug)]
pub(crate) struct TileRetryBackoff {
    base_delay: Duration,
    max_delay: Duration,
    failures: HashMap<TileId, FailureRecord>,
    last_prune: Option<Instant>,
}

impl Default for TileRetryBackoff {
    fn default() -> Self {
        Self::with_delays(BASE_RETRY_DELAY, MAX_RETRY_DELAY)
    }
}

impl TileRetryBackoff {
    /// Create a backoff whose first retry waits `base_delay` and whose
    /// doubling delay never exceeds `max_delay`.
    pub(crate) fn with_delays(base_delay: Duration, max_delay: Duration) -> Self {
        Self {
            base_delay,
            max_delay,
            failures: HashMap::new(),
            last_prune: None,
        }
    }

    /// Record that a fetch of `tile` failed at `now`.
    pub(crate) fn record_failure(&mut self, tile: TileId, now: Instant) {
        self.prune(now);
        let record = self.failures.entry(tile).or_insert(FailureRecord {
            consecutive_failures: 0,
            retry_at: now,
        });
        record.consecutive_failures = record.consecutive_failures.saturating_add(1);
        let doublings = record.consecutive_failures.saturating_sub(1).min(31);
        let delay = self
            .base_delay
            .saturating_mul(1 << doublings)
            .min(self.max_delay);
        record.retry_at = now + delay;
    }

    /// Forget the failure history of `tile` after a successful fetch.
    pub(crate) fn record_success(&mut self, tile: TileId) {
        self.failures.remove(&tile);
    }

    /// Whether `tile` may be requested at `now`.
    pub(crate) fn is_due(&self, tile: TileId, now: Instant) -> bool {
        self.failures
            .get(&tile)
            .is_none_or(|record| now >= record.retry_at)
    }

    /// Whether a failed tile accepted by `is_wanted` may be retried at `now`.
    pub(crate) fn has_due_retry(&self, now: Instant, is_wanted: impl Fn(&TileId) -> bool) -> bool {
        self.failures
            .iter()
            .any(|(tile, record)| now >= record.retry_at && is_wanted(tile))
    }

    /// Drop records that became due more than `max_delay` ago without a new
    /// failure: those tiles are no longer being requested.  Runs at most once
    /// per `max_delay` so the map stays bounded without a per-frame scan.
    fn prune(&mut self, now: Instant) {
        if self
            .last_prune
            .is_some_and(|last| now.saturating_duration_since(last) < self.max_delay)
        {
            return;
        }
        self.last_prune = Some(now);
        let max_delay = self.max_delay;
        self.failures
            .retain(|_, record| now.saturating_duration_since(record.retry_at) < max_delay);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    #[test]
    fn failed_tile_waits_for_base_delay() {
        let mut backoff = TileRetryBackoff::default();
        let tile = TileId::new(3, 1, 2);
        let other = TileId::new(3, 2, 2);
        let now = Instant::now();

        backoff.record_failure(tile, now);

        assert!(!backoff.is_due(tile, now));
        assert!(!backoff.is_due(tile, now + BASE_RETRY_DELAY - MS));
        assert!(backoff.is_due(tile, now + BASE_RETRY_DELAY));
        assert!(backoff.is_due(other, now));
    }

    #[test]
    fn delay_doubles_per_consecutive_failure_up_to_cap() {
        let mut backoff = TileRetryBackoff::default();
        let tile = TileId::new(5, 7, 9);
        let now = Instant::now();

        let expected_secs = [1, 2, 4, 8, 16, 32, 60, 60];
        for secs in expected_secs {
            backoff.record_failure(tile, now);
            let delay = Duration::from_secs(secs);
            assert!(!backoff.is_due(tile, now + delay - MS), "delay {secs}s");
            assert!(backoff.is_due(tile, now + delay), "delay {secs}s");
        }
    }

    #[test]
    fn success_resets_failure_history() {
        let mut backoff = TileRetryBackoff::default();
        let tile = TileId::new(2, 1, 1);
        let now = Instant::now();

        backoff.record_failure(tile, now);
        backoff.record_failure(tile, now);
        backoff.record_success(tile);
        assert!(backoff.is_due(tile, now));

        backoff.record_failure(tile, now);
        assert!(backoff.is_due(tile, now + BASE_RETRY_DELAY));
    }

    #[test]
    fn abandoned_records_are_pruned() {
        let mut backoff = TileRetryBackoff::default();
        let abandoned = TileId::new(4, 0, 0);
        let active = TileId::new(4, 1, 0);
        let start = Instant::now();

        backoff.record_failure(abandoned, start);
        let later = start + BASE_RETRY_DELAY + MAX_RETRY_DELAY;
        backoff.record_failure(active, later);

        assert!(!backoff.failures.contains_key(&abandoned));
        assert!(backoff.failures.contains_key(&active));
    }
}
