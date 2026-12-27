//! Shared, sharded LRU cache of measured line-label text runs.

use super::*;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct LineLabelTextRunKey {
    pub(super) text: String,
    pub(super) font_stack: String,
    pub(super) size_px_bits: u32,
    pub(super) line_height_bits: u32,
    pub(super) letter_spacing_bits: u32,
    pub(super) writing_mode: SymbolWritingMode,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct LineLabelTextRunMetrics {
    pub(super) width_px: f64,
    pub(super) height_px: f64,
}

/// Runtime diagnostics for the shared line-label metrics cache.
///
/// These counters are intended for performance analysis and benchmarks so
/// maintainers can quantify cache behavior under representative workloads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LineLabelMetricsCacheDiagnostics {
    /// Number of cache hits observed by lookups.
    pub hits: u64,
    /// Number of cache misses observed by lookups.
    pub misses: u64,
    /// Number of new cache insertions.
    pub inserts: u64,
    /// Number of entries evicted by capacity pressure.
    pub evictions: u64,
    /// Number of entries currently resident across all shards.
    pub resident_entries: usize,
}

pub(super) struct LineLabelMetricsCacheShard {
    text_runs: HashMap<LineLabelTextRunKey, LineLabelTextRunMetrics>,
    lru_order: VecDeque<LineLabelTextRunKey>,
    capacity: usize,
}

impl LineLabelMetricsCacheShard {
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self {
            text_runs: HashMap::new(),
            lru_order: VecDeque::new(),
            capacity: capacity.max(1),
        }
    }

    pub(super) fn get(&mut self, key: &LineLabelTextRunKey) -> Option<LineLabelTextRunMetrics> {
        let metrics = self.text_runs.get(key).copied();
        if metrics.is_some() {
            // Refresh recency on hits so eviction is true LRU rather than
            // insertion-order FIFO within this cache shard.
            if let Some(position) = self.lru_order.iter().position(|entry| entry == key) {
                let key = self.lru_order.remove(position).expect("position exists");
                self.lru_order.push_back(key);
            }
        }
        metrics
    }

    pub(super) fn insert(
        &mut self,
        key: LineLabelTextRunKey,
        metrics: LineLabelTextRunMetrics,
    ) -> (bool, bool) {
        if let std::collections::hash_map::Entry::Occupied(mut entry) =
            self.text_runs.entry(key.clone())
        {
            entry.insert(metrics);
            if let Some(position) = self.lru_order.iter().position(|entry| entry == &key) {
                let key = self.lru_order.remove(position).expect("position exists");
                self.lru_order.push_back(key);
            }
            return (false, false);
        }
        self.text_runs.insert(key.clone(), metrics);
        self.lru_order.push_back(key);
        let mut evicted = false;
        while self.text_runs.len() > self.capacity {
            if let Some(evict_key) = self.lru_order.pop_front() {
                self.text_runs.remove(&evict_key);
                evicted = true;
            }
        }
        (true, evicted)
    }
}

const LINE_LABEL_METRICS_CACHE_SHARDS: usize = 16;

const LINE_LABEL_METRICS_CACHE_CAPACITY: usize = 4096;
static LINE_LABEL_METRICS_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static LINE_LABEL_METRICS_CACHE_MISSES: AtomicU64 = AtomicU64::new(0);
static LINE_LABEL_METRICS_CACHE_INSERTS: AtomicU64 = AtomicU64::new(0);
static LINE_LABEL_METRICS_CACHE_EVICTIONS: AtomicU64 = AtomicU64::new(0);

/// The cache is sharded because label candidate generation may run across
/// multiple threads. Each shard has an independent read/write lock and its
/// own bounded LRU; misses measure outside the cache, and hit updates remain
/// isolated to the selected shard.
fn global_line_label_metrics_shards(
) -> &'static [RwLock<LineLabelMetricsCacheShard>; LINE_LABEL_METRICS_CACHE_SHARDS] {
    static CACHE: OnceLock<[RwLock<LineLabelMetricsCacheShard>; LINE_LABEL_METRICS_CACHE_SHARDS]> =
        OnceLock::new();
    CACHE.get_or_init(|| {
        let shard_capacity =
            LINE_LABEL_METRICS_CACHE_CAPACITY.div_ceil(LINE_LABEL_METRICS_CACHE_SHARDS);
        std::array::from_fn(|_| {
            RwLock::new(LineLabelMetricsCacheShard::with_capacity(shard_capacity))
        })
    })
}

fn line_label_metrics_shard_index(key: &LineLabelTextRunKey) -> usize {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut hasher);
    (hasher.finish() as usize) & (LINE_LABEL_METRICS_CACHE_SHARDS - 1)
}

pub(super) fn line_label_metrics_cache_get(
    key: &LineLabelTextRunKey,
) -> Option<LineLabelTextRunMetrics> {
    let shard_index = line_label_metrics_shard_index(key);
    let metrics = global_line_label_metrics_shards()[shard_index]
        .write()
        .unwrap_or_else(|err| err.into_inner())
        .get(key);
    if metrics.is_some() {
        LINE_LABEL_METRICS_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
    } else {
        LINE_LABEL_METRICS_CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
    }
    metrics
}

pub(super) fn line_label_metrics_cache_insert(
    key: LineLabelTextRunKey,
    metrics: LineLabelTextRunMetrics,
) {
    let shard_index = line_label_metrics_shard_index(&key);
    let mut shard = global_line_label_metrics_shards()[shard_index]
        .write()
        .unwrap_or_else(|err| err.into_inner());
    let (inserted_new, evicted) = shard.insert(key, metrics);
    if inserted_new {
        LINE_LABEL_METRICS_CACHE_INSERTS.fetch_add(1, Ordering::Relaxed);
    }
    if evicted {
        LINE_LABEL_METRICS_CACHE_EVICTIONS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Returns aggregate counters for the global line-label metrics cache.
pub fn line_label_metrics_cache_diagnostics() -> LineLabelMetricsCacheDiagnostics {
    let resident_entries = global_line_label_metrics_shards()
        .iter()
        .map(|shard| {
            shard
                .read()
                .unwrap_or_else(|err| err.into_inner())
                .text_runs
                .len()
        })
        .sum();
    LineLabelMetricsCacheDiagnostics {
        hits: LINE_LABEL_METRICS_CACHE_HITS.load(Ordering::Relaxed),
        misses: LINE_LABEL_METRICS_CACHE_MISSES.load(Ordering::Relaxed),
        inserts: LINE_LABEL_METRICS_CACHE_INSERTS.load(Ordering::Relaxed),
        evictions: LINE_LABEL_METRICS_CACHE_EVICTIONS.load(Ordering::Relaxed),
        resident_entries,
    }
}

/// Resets aggregate line-label metrics cache counters.
pub fn reset_line_label_metrics_cache_diagnostics() {
    LINE_LABEL_METRICS_CACHE_HITS.store(0, Ordering::Relaxed);
    LINE_LABEL_METRICS_CACHE_MISSES.store(0, Ordering::Relaxed);
    LINE_LABEL_METRICS_CACHE_INSERTS.store(0, Ordering::Relaxed);
    LINE_LABEL_METRICS_CACHE_EVICTIONS.store(0, Ordering::Relaxed);
}

#[cfg(test)]
pub(super) fn clear_line_label_metrics_cache_for_tests() {
    for shard in global_line_label_metrics_shards() {
        let mut cache = shard.write().unwrap_or_else(|err| err.into_inner());
        cache.text_runs.clear();
        cache.lru_order.clear();
    }
}

#[cfg(test)]
pub(super) fn line_label_metrics_cache_keys_for_tests() -> Vec<LineLabelTextRunKey> {
    let mut keys = Vec::new();
    for shard in global_line_label_metrics_shards() {
        let cache = shard.read().unwrap_or_else(|err| err.into_inner());
        keys.extend(cache.text_runs.keys().cloned());
    }
    keys
}
