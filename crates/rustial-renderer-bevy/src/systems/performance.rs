//! Lightweight CPU-side performance timing for the Bevy renderer path.

use crate::plugin::MapStateResource;
use bevy::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use web_time::Instant;

// ---------------------------------------------------------------------------
// Per-system update-phase instrumentation
// ---------------------------------------------------------------------------
//
// A single-mutex, process-global vector of (system_name, elapsed_ms) samples
// recorded inside Bevy `Update` systems via the [`PhaseTimer`] RAII guard.
// The guard pushes its measurement on `Drop`, so a one-line addition at the
// top of each system body covers every early-return path automatically.
//
// On a spike frame (single-frame `update_stage` > [`SPIKE_THRESHOLD_MS`]),
// [`finish_update_stage`] drains the samples, sorts them by elapsed time
// descending, and emits a single `warn!` line with the top contributors.
// This pinpoints which `sync_*` system was responsible without needing
// `tracing` subscribers, `tracy`, or `puffin`.
//
// Storage is a `Mutex<Vec<(name, ms)>>` rather than a Bevy `Resource` so
// every instrumented system can record without claiming an extra
// `ResMut<>` borrow (which would collide with the many `ResMut<>` params
// the sync systems already hold).  Contention is negligible: each system
// locks once, for a single push of a 16-byte pair.

/// Process-global ring of per-system timing samples for the current
/// Bevy `Update` schedule.  Drained by [`finish_update_stage`] when a
/// spike is detected.
static UPDATE_PHASE_TIMINGS: Mutex<Vec<(&'static str, f64)>> = Mutex::new(Vec::new());

/// Process-global on/off switch for per-system `Update` profiling.
///
/// Set by [`set_phase_profiling_enabled`] from `setup_from_config`
/// based on [`DebugConfig::profile_update_systems`].  When `false`,
/// [`PhaseTimer::start`] returns immediately without sampling
/// `Instant::now()` and `Drop` is a no-op, so instrumented systems
/// pay only a single relaxed atomic load.
static PHASE_PROFILING_ENABLED: AtomicBool = AtomicBool::new(false);

/// Process-global ring of inter-set boundary timestamps for the current
/// Bevy `Update` schedule.
///
/// Each entry is `(boundary_name, timestamp)`; entries are pushed in
/// scheduling order by [`mark_update_boundary`] systems that run
/// `.before(PainterSet::X)` or `.after(PainterSet::X)`.  At the end of
/// `Update`, [`finish_update_stage`] computes the elapsed time between
/// consecutive boundaries and emits each gap as a named sample in
/// [`UPDATE_PHASE_TIMINGS`].
///
/// Bevy runs `.chain()`-ed system sets strictly sequentially, so any
/// non-trivial gap between two boundaries that spans no instrumented
/// system is `apply_deferred` command flushing or executor scheduling
/// overhead, not parallel work.
static UPDATE_BOUNDARY_TIMINGS: Mutex<Vec<(&'static str, Instant)>> = Mutex::new(Vec::new());

/// Record an instant for a single named boundary in the current
/// `Update` schedule.  Cheap to call: a single relaxed atomic load
/// when profiling is off, otherwise one mutex lock + `Vec::push`.
pub fn mark_update_boundary(name: &'static str) {
    if !phase_profiling_enabled() {
        return;
    }
    if let Ok(mut v) = UPDATE_BOUNDARY_TIMINGS.lock() {
        v.push((name, Instant::now()));
    }
}

fn clear_update_boundary_timings() {
    if let Ok(mut v) = UPDATE_BOUNDARY_TIMINGS.lock() {
        v.clear();
    }
}

/// Drain the boundary ring, compute the wall-clock gap between
/// consecutive entries, and push each into [`UPDATE_PHASE_TIMINGS`]
/// using the *second* boundary's name as the phase label.
///
/// E.g. with markers
/// `["begin", "after_sky", "after_terrain", "after_drape", "after_opaque", "after_hillshade"]`
/// this yields phases `after_sky`, `after_terrain`, ... whose elapsed
/// is the time spent inside that set plus any `apply_deferred` flush
/// at its leading edge.  No allocation, no leak.
fn fold_boundary_timings_into_phase_ring() {
    let drained = {
        if let Ok(mut v) = UPDATE_BOUNDARY_TIMINGS.lock() {
            std::mem::take(&mut *v)
        } else {
            return;
        }
    };
    if drained.len() < 2 {
        return;
    }
    if let Ok(mut phases) = UPDATE_PHASE_TIMINGS.lock() {
        for w in drained.windows(2) {
            let (_, a_t) = w[0];
            let (b_name, b_t) = w[1];
            let gap_ms = b_t.duration_since(a_t).as_secs_f64() * 1000.0;
            phases.push((b_name, gap_ms));
        }
    }
}

/// Enable or disable per-system `Update` profiling for the whole process.
///
/// Wired from `setup_from_config` so that
/// [`DebugConfig::profile_update_systems`] toggles all
/// [`PhaseTimer`] guards at once.
pub fn set_phase_profiling_enabled(enabled: bool) {
    PHASE_PROFILING_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Read the current value of the global profiling switch.
#[inline]
pub fn phase_profiling_enabled() -> bool {
    PHASE_PROFILING_ENABLED.load(Ordering::Relaxed)
}

/// Append a single (name, elapsed_ms) sample to the per-frame ring.
///
/// Called from [`PhaseTimer::drop`] -- normal code should construct a
/// `PhaseTimer` rather than call this function directly.
fn record_update_phase(name: &'static str, ms: f64) {
    if let Ok(mut v) = UPDATE_PHASE_TIMINGS.lock() {
        v.push((name, ms));
    }
}

fn clear_update_phase_timings() {
    if let Ok(mut v) = UPDATE_PHASE_TIMINGS.lock() {
        v.clear();
    }
}

fn drain_update_phase_timings() -> Vec<(&'static str, f64)> {
    UPDATE_PHASE_TIMINGS
        .lock()
        .map(|mut v| std::mem::take(&mut *v))
        .unwrap_or_default()
}

/// RAII guard that times a single Bevy `Update` system.
///
/// Construct one at the top of any instrumented `sync_*` system:
///
/// ```ignore
/// pub fn sync_tiles(/* params */) {
///     let _phase_timer = PhaseTimer::start("sync_tiles");
///     // ...existing body...
/// }
/// ```
///
/// The guard pushes its `(name, elapsed_ms)` measurement on `Drop`, so
/// early returns are handled automatically.  Drops are O(1) (single
/// mutex lock + `Vec::push`).
pub struct PhaseTimer {
    name: &'static str,
    /// `None` when profiling is disabled -- `Drop` becomes a no-op.
    start: Option<Instant>,
}

impl PhaseTimer {
    /// Start a new phase timer.  Call once at the top of a Bevy system.
    ///
    /// When [`DebugConfig::profile_update_systems`] is `false` (the
    /// default), this returns a "dormant" timer whose `Drop` records
    /// nothing, so the only cost in release builds is a single relaxed
    /// atomic load.
    #[inline]
    pub fn start(name: &'static str) -> Self {
        let start = if phase_profiling_enabled() {
            Some(Instant::now())
        } else {
            None
        };
        Self { name, start }
    }
}

impl Drop for PhaseTimer {
    #[inline]
    fn drop(&mut self) {
        if let Some(start) = self.start {
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            record_update_phase(self.name, elapsed_ms);
        }
    }
}

/// Single-frame stutter threshold in milliseconds.
///
/// One vsync interval at 60 Hz is 16.67 ms; any single stage that runs
/// longer than this guarantees a dropped present.  When the spike
/// detector is enabled it logs a `warn!` line for each over-budget
/// stage and prints a periodic summary of the worst frame seen.
const SPIKE_THRESHOLD_MS: f64 = 16.0;

/// Rolling CPU-side frame timing for the Bevy integration stages.
#[derive(Resource, Default)]
pub struct PerformanceTraceState {
    /// Whether periodic performance logging is enabled.
    pub enabled: bool,
    /// Whether the once-per-second `log::info!("perf_trace: …")` line is
    /// emitted.  Driven by [`DebugConfig::log_console`](crate::DebugConfig::log_console).  Independent of
    /// `enabled` so the spike detector can run without flooding the
    /// console with periodic summaries.
    pub periodic_trace_log_enabled: bool,
    /// Whether per-frame spike detection logging is enabled.
    ///
    /// When `true`, any single frame in which `engine_update`,
    /// `update_stage`, or `post_update_stage` exceeds `SPIKE_THRESHOLD_MS`
    /// is logged at `warn` level.  Useful for diagnosing the source of
    /// occasional animation stutters in production builds.
    pub spike_detector_enabled: bool,
    frame_count: u32,
    elapsed_seconds: f32,
    wall_window_start: Option<Instant>,
    engine_update_accum_ms: f64,
    update_stage_accum_ms: f64,
    post_update_accum_ms: f64,
    update_stage_start: Option<Instant>,
    post_update_start: Option<Instant>,
    // -- Spike tracking ------------------------------------------------
    /// Worst single-frame engine-update time in the current window.
    peak_engine_update_ms: f64,
    /// Worst single-frame Bevy Update stage time in the current window.
    peak_update_stage_ms: f64,
    /// Worst single-frame PostUpdate stage time in the current window.
    peak_post_update_ms: f64,
    /// Number of frames that breached [`SPIKE_THRESHOLD_MS`] this window.
    spike_frames: u32,
    /// Most recent engine-update sample (used by spike detector).
    last_engine_update_ms: f64,
    /// Most recent Bevy Update sample.
    last_update_stage_ms: f64,
    /// Most recent PostUpdate sample.
    last_post_update_ms: f64,
}

/// Read-only snapshot of the current Bevy frame-timing window.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PerformanceTraceSnapshot {
    /// Whether frame timing collection is enabled.
    pub enabled: bool,
    /// Number of frames in the current reporting window.
    pub sampled_frames: u32,
    /// Most recent engine update time in milliseconds.
    pub engine_update_ms: f64,
    /// Most recent Bevy `Update` stage time in milliseconds.
    pub update_stage_ms: f64,
    /// Most recent Bevy `PostUpdate` stage time in milliseconds.
    pub post_update_stage_ms: f64,
    /// Peak engine update time in the current window.
    pub peak_engine_update_ms: f64,
    /// Peak Bevy `Update` stage time in the current window.
    pub peak_update_stage_ms: f64,
    /// Peak Bevy `PostUpdate` stage time in the current window.
    pub peak_post_update_stage_ms: f64,
    /// Frames that exceeded the configured frame-time threshold.
    pub spike_frames: u32,
}

impl PerformanceTraceState {
    /// Copy the current measurements for host telemetry or an application UI.
    pub fn snapshot(&self) -> PerformanceTraceSnapshot {
        PerformanceTraceSnapshot {
            enabled: self.enabled,
            sampled_frames: self.frame_count,
            engine_update_ms: self.last_engine_update_ms,
            update_stage_ms: self.last_update_stage_ms,
            post_update_stage_ms: self.last_post_update_ms,
            peak_engine_update_ms: self.peak_engine_update_ms,
            peak_update_stage_ms: self.peak_update_stage_ms,
            peak_post_update_stage_ms: self.peak_post_update_ms,
            spike_frames: self.spike_frames,
        }
    }

    /// Enable or disable performance tracing.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.reset_window();
        }
    }

    fn reset_window(&mut self) {
        self.frame_count = 0;
        self.elapsed_seconds = 0.0;
        self.wall_window_start = None;
        self.engine_update_accum_ms = 0.0;
        self.update_stage_accum_ms = 0.0;
        self.post_update_accum_ms = 0.0;
        self.update_stage_start = None;
        self.post_update_start = None;
        self.peak_engine_update_ms = 0.0;
        self.peak_update_stage_ms = 0.0;
        self.peak_post_update_ms = 0.0;
        self.spike_frames = 0;
        self.last_engine_update_ms = 0.0;
        self.last_update_stage_ms = 0.0;
        self.last_post_update_ms = 0.0;
    }

    fn record_engine_update(&mut self, elapsed_ms: f64) {
        if self.enabled {
            self.engine_update_accum_ms += elapsed_ms;
            self.last_engine_update_ms = elapsed_ms;
            if elapsed_ms > self.peak_engine_update_ms {
                self.peak_engine_update_ms = elapsed_ms;
            }
        }
    }

    fn finish_update_stage(&mut self) {
        if !self.enabled {
            self.update_stage_start = None;
            return;
        }
        if let Some(start) = self.update_stage_start.take() {
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            self.update_stage_accum_ms += elapsed_ms;
            self.last_update_stage_ms = elapsed_ms;
            if elapsed_ms > self.peak_update_stage_ms {
                self.peak_update_stage_ms = elapsed_ms;
            }
        }
        // Fold inter-set boundary samples into the per-system phase ring
        // so the spike breakdown emitted in PostUpdate sees them as
        // ordinary `after_*` phases.  No-op when profiling is disabled
        // (boundary ring is guaranteed empty in that case).
        if phase_profiling_enabled() {
            fold_boundary_timings_into_phase_ring();
        }
    }

    fn finish_post_update_stage(&mut self) {
        if !self.enabled {
            self.post_update_start = None;
            return;
        }
        if let Some(start) = self.post_update_start.take() {
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            self.post_update_accum_ms += elapsed_ms;
            self.last_post_update_ms = elapsed_ms;
            if elapsed_ms > self.peak_post_update_ms {
                self.peak_post_update_ms = elapsed_ms;
            }
            // After PostUpdate has been measured, emit a spike warning
            // if this single frame breached the vsync budget anywhere.
            // We do it here (rather than after each stage) so a single
            // warning line attributes blame correctly to the worst stage.
            if self.spike_detector_enabled {
                let worst = self
                    .last_engine_update_ms
                    .max(self.last_update_stage_ms)
                    .max(self.last_post_update_ms);
                if worst > SPIKE_THRESHOLD_MS {
                    self.spike_frames += 1;
                    let stage = if self.last_post_update_ms >= self.last_engine_update_ms
                        && self.last_post_update_ms >= self.last_update_stage_ms
                    {
                        "post_update"
                    } else if self.last_update_stage_ms >= self.last_engine_update_ms {
                        "update_stage"
                    } else {
                        "engine_update"
                    };
                    log::warn!(
                        "perf_spike: stage={stage} engine={:.2}ms update={:.2}ms post={:.2}ms (threshold={:.2}ms)",
                        self.last_engine_update_ms,
                        self.last_update_stage_ms,
                        self.last_post_update_ms,
                        SPIKE_THRESHOLD_MS,
                    );
                    // When the spike is in `update_stage`, dump the per-system
                    // breakdown captured by `PhaseTimer` so we can attribute
                    // the cost to a specific `sync_*` system.  Only do this
                    // for update spikes >50 ms (3x vsync budget) to avoid
                    // flooding the log on borderline frames, and only when
                    // per-system profiling is actually enabled (otherwise
                    // the sample ring is empty and the line would be useless).
                    if self.last_update_stage_ms > 50.0 && phase_profiling_enabled() {
                        let mut samples = drain_update_phase_timings();
                        samples.sort_by(|a, b| {
                            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                        });
                        // Keep the top 8 contributors; the rest are typically
                        // sub-millisecond noise.
                        let top_n = samples.len().min(8);
                        let parts: Vec<String> = samples
                            .iter()
                            .take(top_n)
                            .map(|(name, ms)| format!("{name}={ms:.2}ms"))
                            .collect();
                        let other_ms: f64 = samples.iter().skip(top_n).map(|(_, ms)| ms).sum();
                        let revives = crate::systems::tile_sync::TILE_POOL_REVIVALS
                            .swap(0, std::sync::atomic::Ordering::Relaxed);
                        let spawns = crate::systems::tile_sync::TILE_POOL_SPAWNS
                            .swap(0, std::sync::atomic::Ordering::Relaxed);
                        log::warn!(
                            "perf_spike_breakdown: total_update={:.2}ms top=[{}] other={:.2}ms ({} more) tile_pool(revives={} spawns={})",
                            self.last_update_stage_ms,
                            parts.join(" "),
                            other_ms,
                            samples.len().saturating_sub(top_n),
                            revives,
                            spawns,
                        );
                    }

                    // When the spike is in `post_update`, dump the per-system
                    // breakdown so we can attribute the cost to a specific
                    // PostUpdate system (`upload_textures`, `sync_sky`, ...).
                    // The phase ring still holds this frame's samples because
                    // it is only cleared at the start of `Update`, so the sum
                    // of named phases that exceed the post window reveals
                    // whether the cost is in our systems or in Bevy's built-in
                    // PostUpdate passes (the unattributed remainder).
                    if stage == "post_update"
                        && self.last_post_update_ms > SPIKE_THRESHOLD_MS
                        && phase_profiling_enabled()
                    {
                        // The phase ring mixes Update and PostUpdate samples
                        // (it is cleared only at the start of Update), so
                        // restrict the post attribution to the systems that
                        // actually run inside the post window.
                        const POST_PHASES: [&str; 6] = [
                            "upload_textures",
                            "upload_hillshade_textures",
                            "sync_horizon_fade",
                            "sync_lights",
                            "sync_sky",
                            "advance_deferred_drop",
                        ];
                        let mut samples: Vec<(&'static str, f64)> = drain_update_phase_timings()
                            .into_iter()
                            .filter(|(name, _)| POST_PHASES.contains(name))
                            .collect();
                        samples.sort_by(|a, b| {
                            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                        });
                        let parts: Vec<String> = samples
                            .iter()
                            .map(|(name, ms)| format!("{name}={ms:.2}ms"))
                            .collect();
                        let accounted: f64 = samples.iter().map(|(_, ms)| ms).sum();
                        log::warn!(
                            "perf_spike_breakdown: total_post={:.2}ms accounted={:.2}ms top=[{}] unattributed={:.2}ms",
                            self.last_post_update_ms,
                            accounted,
                            parts.join(" "),
                            (self.last_post_update_ms - accounted).max(0.0),
                        );
                    }
                }
            }
        }
    }
}

/// Time the engine `MapState::update()` call.
pub fn update_map_state_timed(
    mut state: ResMut<MapStateResource>,
    mut perf: ResMut<PerformanceTraceState>,
    time: Res<Time<bevy::time::Real>>,
) {
    // Use real wall-clock dt so the camera animator advances in real time.
    //
    // We intentionally pull `Time<Real>` (raw wall-clock) instead of the
    // default `Res<Time>` (which mirrors `Time<Virtual>`).  `Time<Virtual>`
    // is clamped to a 250 ms `max_delta` and pauses when the window loses
    // focus, both of which produce visible "stop and go" behaviour for
    // fly-to / ease-to animations.  The animator is a wall-clock-driven
    // simulation, so it should be immune to virtual-time pause / scaling.
    //
    // On the very first frame Bevy may report dt=0; fall back to ~60 fps.
    let dt = {
        let raw = time.delta_secs_f64();
        if raw > 0.0 {
            raw
        } else {
            1.0 / 60.0
        }
    };

    if !perf.enabled {
        state.0.update_with_dt(dt);
        return;
    }

    let start = Instant::now();
    state.0.update_with_dt(dt);
    perf.record_engine_update(start.elapsed().as_secs_f64() * 1000.0);
}

/// Mark the beginning of the Bevy `Update` sync stage.
pub fn begin_update_stage_timing(mut perf: ResMut<PerformanceTraceState>) {
    // Clear the per-system ring at the start of Update so a spike
    // breakdown only reflects this frame's samples.  Skip when
    // profiling is disabled -- the ring is guaranteed empty in that
    // case (no `PhaseTimer` ever records) and avoiding the lock keeps
    // this system below 1 us on the hot path.
    if phase_profiling_enabled() {
        clear_update_phase_timings();
        clear_update_boundary_timings();
    }
    if perf.enabled {
        perf.update_stage_start = Some(Instant::now());
    }
}

/// Mark the end of the Bevy `Update` sync stage.
pub fn end_update_stage_timing(mut perf: ResMut<PerformanceTraceState>) {
    perf.finish_update_stage();
}

/// Mark the beginning of the Bevy `PostUpdate` upload stage.
pub fn begin_post_update_stage_timing(mut perf: ResMut<PerformanceTraceState>) {
    if perf.enabled {
        perf.post_update_start = Some(Instant::now());
    }
}

/// Mark the end of the Bevy `PostUpdate` upload stage.
pub fn end_post_update_stage_timing(mut perf: ResMut<PerformanceTraceState>) {
    perf.finish_post_update_stage();
}

/// Emit a once-per-second rolling performance summary.
pub fn report_performance_trace(
    time: Res<Time>,
    state: Res<MapStateResource>,
    mut perf: ResMut<PerformanceTraceState>,
) {
    if !perf.enabled {
        return;
    }

    perf.frame_count += 1;
    let now = Instant::now();
    let window_start = *perf.wall_window_start.get_or_insert(now);
    perf.elapsed_seconds += time.delta_secs();
    let wall_elapsed = now.duration_since(window_start).as_secs_f64();
    if wall_elapsed < 1.0 {
        return;
    }

    let fps = perf.frame_count as f64 / wall_elapsed;
    let frames = perf.frame_count.max(1) as f64;
    let engine_ms = perf.engine_update_accum_ms / frames;
    let update_ms = perf.update_stage_accum_ms / frames;
    let post_ms = perf.post_update_accum_ms / frames;
    let tile_diag = state.0.tile_pipeline_diagnostics();

    if !perf.periodic_trace_log_enabled {
        // Measurement is still running (so the spike detector and
        // breakdown dump have data), but the user did not request the
        // once-per-second info summary -- reset the window and bail
        // before emitting any log line.
        perf.reset_window();
        return;
    }

    if let Some(diag) = tile_diag {
        let source = diag
            .source_diagnostics
            .as_ref()
            .map(|source| {
                format!(
                    " queued={} inflight={}/{} known={} ghost={}",
                    source.queued_requests,
                    source.in_flight_requests,
                    source.max_concurrent_requests,
                    source.known_requests,
                    source.cancelled_in_flight_requests,
                )
            })
            .unwrap_or_default();

        log::info!(
            "perf_trace: fps={fps:.1} engine_update={engine_ms:.3}ms bevy_sync={update_ms:.3}ms post_update={post_ms:.3}ms breakdown(sel={:.2} req={:.2} cache={:.2} terr={:.2} vec={:.2}) visible_tiles={} terrain_meshes={} vector_meshes={} models={} symbols={} tile_layer={} thrash={} vc_ratio={:.2} pending_pressure={:.2} churn_rate={:.2} selection(raw={} vis={} exact={} fallback={} missing={} overzoom={} req={} hit={} miss={} cancel={} budget_hit={} drop={}) cache(total={} loaded={} expired={} reload={} pending={} failed={} renderable={} pinned={} ev_cap={} ev_undes={} ev_pend={} ev_desired={}) source({}) counters(frames={} req={} hit={} fallback={} miss={} stale_cancel={} evicted_cancel={})",
            diag.engine_update_breakdown_ms.selection,
            diag.engine_update_breakdown_ms.request,
            diag.engine_update_breakdown_ms.cache,
            diag.engine_update_breakdown_ms.terrain,
            diag.engine_update_breakdown_ms.vector,
            state.0.visible_tiles().len(),
            state.0.terrain_meshes().len(),
            state.0.vector_meshes().len(),
            state.0.model_draws().len(),
            state.0.placed_symbols().len(),
            diag.layer_name,
            diag.thrash_detected,
            diag.visible_to_cache_ratio,
            diag.pending_pressure,
            diag.request_churn_rate,
            diag.selection_stats.raw_candidate_tiles,
            diag.selection_stats.visible_tiles,
            diag.selection_stats.exact_visible_tiles,
            diag.selection_stats.fallback_visible_tiles,
            diag.selection_stats.missing_visible_tiles,
            diag.selection_stats.overzoomed_visible_tiles,
            diag.selection_stats.requested_tiles,
            diag.selection_stats.exact_cache_hits,
            diag.selection_stats.cache_misses,
            diag.selection_stats.cancelled_stale_pending,
            diag.selection_stats.budget_hit,
            diag.selection_stats.dropped_by_budget,
            diag.cache_stats.total_entries,
            diag.cache_stats.loaded_entries,
            diag.cache_stats.expired_entries,
            diag.cache_stats.reloading_entries,
            diag.cache_stats.pending_entries,
            diag.cache_stats.failed_entries,
            diag.cache_stats.renderable_entries,
            diag.cache_stats.pinned_entries,
            diag.cache_stats.evicted_for_capacity,
            diag.cache_stats.evicted_undesired,
            diag.cache_stats.evicted_pending,
            diag.cache_stats.evicted_desired,
            source,
            diag.counters.frames,
            diag.counters.requested_tiles,
            diag.counters.exact_cache_hits,
            diag.counters.fallback_hits,
            diag.counters.cache_misses,
            diag.counters.cancelled_stale_pending,
            diag.counters.cancelled_evicted_pending,
        );
    } else {
        log::info!(
            "perf_trace: fps={fps:.1} engine_update={engine_ms:.3}ms bevy_sync={update_ms:.3}ms post_update={post_ms:.3}ms visible_tiles={} terrain_meshes={} vector_meshes={} models={} symbols={} tile_layer=none",
            state.0.visible_tiles().len(),
            state.0.terrain_meshes().len(),
            state.0.vector_meshes().len(),
            state.0.model_draws().len(),
            state.0.placed_symbols().len(),
        );
    }

    // Peak / spike summary -- single-frame worst-case across the window.
    // This is the metric that correlates with perceived animation
    // smoothness (a single 30 ms frame in a stream of 4 ms frames reads
    // as a stutter even though the average looks excellent).
    log::info!(
        "perf_trace: peak_engine={:.2}ms peak_update={:.2}ms peak_post={:.2}ms spike_frames={}/{} (>{:.1}ms)",
        perf.peak_engine_update_ms,
        perf.peak_update_stage_ms,
        perf.peak_post_update_ms,
        perf.spike_frames,
        perf.frame_count,
        SPIKE_THRESHOLD_MS,
    );

    perf.reset_window();
}
