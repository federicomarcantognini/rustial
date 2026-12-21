use super::*;
use crate::tile_manager::ZoomPrefetchDirection;
use rustial_math::{
    visible_tiles, visible_tiles_flat_view_distance_capped_with_config, FlatTileSelectionConfig,
};

fn tile_has_candidate_ancestor(
    tile: rustial_math::TileId,
    candidates: &HashSet<rustial_math::TileId>,
) -> bool {
    let mut current = tile;
    while let Some(parent) = current.parent() {
        if candidates.contains(&parent) {
            return true;
        }
        current = parent;
    }
    false
}

fn candidate_ancestor_set(
    candidates: &HashSet<rustial_math::TileId>,
) -> HashSet<rustial_math::TileId> {
    let mut ancestors = HashSet::with_capacity(candidates.len() * 4);
    for candidate in candidates {
        let mut current = *candidate;
        while let Some(parent) = current.parent() {
            ancestors.insert(parent);
            current = parent;
        }
    }
    ancestors
}

fn push_terrain_tile_candidate(
    tile: rustial_math::TileId,
    terrain_tiles: &mut Vec<rustial_math::TileId>,
    seen: &mut HashSet<rustial_math::TileId>,
) -> bool {
    if seen.contains(&tile) {
        return false;
    }

    seen.insert(tile);
    terrain_tiles.push(tile);
    true
}

fn push_terrain_partition_for_tile(
    tile: rustial_math::TileId,
    candidates: &HashSet<rustial_math::TileId>,
    candidate_ancestors: &HashSet<rustial_math::TileId>,
    output: &mut Vec<rustial_math::TileId>,
) {
    if !candidate_ancestors.contains(&tile) {
        output.push(tile);
        return;
    }

    for child in tile.children() {
        if candidates.contains(&child) || candidate_ancestors.contains(&child) {
            push_terrain_partition_for_tile(child, candidates, candidate_ancestors, output);
        } else {
            output.push(child);
        }
    }
}

fn bridge_tile_neighborhood(tile: rustial_math::TileId) -> Vec<rustial_math::TileId> {
    let axis_tiles = rustial_math::TileId::axis_tiles(tile.zoom) as i64;
    let mut tiles = Vec::with_capacity(9);

    for y_offset in -1..=1 {
        let y_index = tile.y as i64 + y_offset;
        if !(0..axis_tiles).contains(&y_index) {
            continue;
        }

        for x_offset in -1..=1 {
            let x_index = (tile.x as i64 + x_offset).rem_euclid(axis_tiles) as u32;
            tiles.push(rustial_math::TileId::new(
                tile.zoom,
                x_index,
                y_index as u32,
            ));
        }
    }

    tiles
}

fn complete_terrain_tile_partition(
    terrain_tiles: Vec<rustial_math::TileId>,
) -> Vec<rustial_math::TileId> {
    if terrain_tiles.len() < 2 {
        return terrain_tiles;
    }

    let candidates: HashSet<_> = terrain_tiles.iter().copied().collect();
    let candidate_ancestors = candidate_ancestor_set(&candidates);
    let mut roots: Vec<_> = terrain_tiles
        .into_iter()
        .filter(|tile| !tile_has_candidate_ancestor(*tile, &candidates))
        .collect();
    roots.sort_by_key(|tile| (tile.zoom, tile.x, tile.y));

    let mut output = Vec::with_capacity(candidates.len());
    for root in roots {
        push_terrain_partition_for_tile(root, &candidates, &candidate_ancestors, &mut output);
    }
    output.sort_by_key(|tile| (tile.zoom, tile.x, tile.y));
    output.dedup();
    output
}

/// Build the non-overlapping terrain tile partition and drop any tile
/// that has no loaded raster ancestor.
///
/// `complete_terrain_tile_partition` can synthesize sibling tiles when
/// a coarser tile and a finer descendant are both candidates (so that
/// the output is a true non-overlapping partition).  Those synthetic
/// siblings bypass the per-candidate `has_raster_ancestor` filter, so
/// terrain meshes can spawn in mid-field areas where no raster tile
/// covers them -- they render with the white placeholder texture.
///
/// Filtering after the partition keeps coverage gap-free wherever the
/// raster layer has data while avoiding visible "white tile" gaps in
/// areas it does not.  Missing terrain is preferable to white terrain.
fn partition_and_filter_to_raster(
    terrain_tiles: Vec<rustial_math::TileId>,
    has_raster_ancestor: &dyn Fn(&rustial_math::TileId) -> bool,
) -> Vec<rustial_math::TileId> {
    let partition = complete_terrain_tile_partition(terrain_tiles);
    partition
        .into_iter()
        .filter(|tile| has_raster_ancestor(tile))
        .collect()
}

/// Memoised result of [`MapState::desired_terrain_tiles`].
///
/// The selection function is pure with respect to a small set of camera and
/// view inputs (camera pose, viewport bounds, zoom, visible-tile Arc identity,
/// tile-layer cache cap, terrain-enabled flag).  When the fingerprint of those
/// inputs matches the previous frame, the cached result is returned directly
/// and the (multi-millisecond) frustum + horizon-fill + bridge sampling work
/// is skipped entirely.  This is the dominant win on stationary frames and on
/// frames where the camera moved only sub-pixel amounts.
#[derive(Debug, Clone)]
pub(crate) struct DesiredTerrainCache {
    fingerprint: u64,
    result: Option<Vec<rustial_math::TileId>>,
    /// Wall-clock instant of the last full recompute.
    ///
    /// Used by [`MapState::desired_terrain_tiles`] to throttle recomputation
    /// to roughly 10 Hz even while the camera is moving.  MapLibre/Mapbox
    /// take a similar approach: tile coverage updates do not need to run at
    /// the render rate; delaying a terrain dispatch by ~100 ms is invisible
    /// to the eye, while running the (multi-ms) selection math every frame
    /// blows the 6 ms `engine_update` budget by itself.
    last_compute_at: web_time::Instant,
}

/// Minimum interval between two full recomputations of the desired-terrain
/// tile set.  Frames that fall inside this window will reuse the previous
/// result even if the fingerprint has drifted (camera moving).
const DESIRED_TERRAIN_MIN_RECOMPUTE_INTERVAL: std::time::Duration =
    std::time::Duration::from_millis(100);

/// Memoised result of
/// [`MapState::cached_shared_covering_tiles`](MapState::cached_shared_covering_tiles).
///
/// The pitch-aware covering traversal
/// ([`rustial_math::visible_tiles_covering`]) is the same class of
/// multi-millisecond selection math as [`DesiredTerrainCache`]: at steep
/// pitch the view frustum reaches the Mercator horizon and the quadtree
/// descent visits tens of thousands of tiles, costing 20-50 ms per call.
/// Running it on every render frame blows the engine-update budget on its
/// own.  This cache returns the previous covering when the camera is
/// stationary (fingerprint hit) and throttles recomputation to ~10 Hz while
/// the camera moves, exactly mirroring the terrain-selection path.
#[derive(Debug, Clone)]
pub(crate) struct CoveringTilesCache {
    fingerprint: u64,
    result: Vec<rustial_math::TileId>,
    /// Wall-clock instant of the last full recompute, used to throttle
    /// recomputation while the covering inputs drift frame to frame.
    last_compute_at: web_time::Instant,
}

/// Minimum interval between two full recomputations of the shared covering
/// tile set while the camera is moving.  See [`CoveringTilesCache`].
const COVERING_TILES_MIN_RECOMPUTE_INTERVAL: std::time::Duration =
    std::time::Duration::from_millis(100);

/// Fingerprint of every input consumed by
/// [`rustial_math::visible_tiles_covering`].  The traversal is pure with
/// respect to the covering camera, covering options, and frustum planes, so
/// an identical fingerprint guarantees an identical result.
fn covering_tiles_fingerprint(
    cam: &rustial_math::CoveringCamera,
    opts: &rustial_math::CoveringTilesOptions,
    frustum: &Frustum,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();

    cam.camera_x.to_bits().hash(&mut h);
    cam.camera_y.to_bits().hash(&mut h);
    cam.camera_to_center_z.to_bits().hash(&mut h);
    cam.center_x.to_bits().hash(&mut h);
    cam.center_y.to_bits().hash(&mut h);
    cam.pitch_rad.to_bits().hash(&mut h);
    cam.fov_deg.to_bits().hash(&mut h);
    cam.zoom.to_bits().hash(&mut h);
    cam.display_tile_size.hash(&mut h);

    opts.min_zoom.hash(&mut h);
    opts.max_zoom.hash(&mut h);
    opts.round_zoom.hash(&mut h);
    opts.tile_size.hash(&mut h);
    opts.max_tiles.hash(&mut h);
    opts.allow_variable_zoom.hash(&mut h);
    opts.render_world_copies.hash(&mut h);

    for plane in frustum.planes() {
        let n = plane.normal();
        n[0].to_bits().hash(&mut h);
        n[1].to_bits().hash(&mut h);
        n[2].to_bits().hash(&mut h);
        plane.d().to_bits().hash(&mut h);
    }

    h.finish()
}

/// Threshold above which an individual `compute_desired_terrain_tiles` call
/// emits a per-phase breakdown warn.  Single-digit milliseconds are noise;
/// 10 ms+ is meaningful for a 6 ms frame budget.
const COMPUTE_LOG_THRESHOLD_MS: f32 = 10.0;

thread_local! {
    static LAST_COMPUTE_LOG: std::cell::Cell<Option<web_time::Instant>> =
        const { std::cell::Cell::new(None) };
}

#[allow(clippy::too_many_arguments)]
fn log_compute_phases_if_slow(
    start: web_time::Instant,
    setup: f32,
    initial: f32,
    strict: f32,
    near: f32,
    cap: f32,
    bridge: f32,
    horizon: f32,
    partition: f32,
    n_strict: usize,
    n_bridge_calls: usize,
    n_horizon_levels: u8,
    out_len: usize,
) {
    let total_ms = start.elapsed().as_secs_f32() * 1000.0;
    if total_ms < COMPUTE_LOG_THRESHOLD_MS {
        return;
    }
    let now = web_time::Instant::now();
    let should_log = LAST_COMPUTE_LOG.with(|cell| match cell.get() {
        None => {
            cell.set(Some(now));
            true
        }
        Some(prev) if now.duration_since(prev).as_millis() >= 1000 => {
            cell.set(Some(now));
            true
        }
        _ => false,
    });
    if !should_log {
        return;
    }
    log::warn!(
        "compute_desired_terrain_tiles slow: total={:.2}ms phases [setup={:.2} initial={:.2} strict={:.2}(n={}) near={:.2} cap={:.2} bridge={:.2}(n={}) horizon={:.2}(levels={}) partition={:.2}] out={}",
        total_ms,
        setup, initial, strict, n_strict, near, cap, bridge, n_bridge_calls, horizon, n_horizon_levels, partition, out_len,
    );
}

fn desired_terrain_fingerprint(state: &MapState) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    state.terrain.enabled().hash(&mut h);
    state.zoom_level.hash(&mut h);
    // Content hash over visible_tiles.  We previously used Arc::as_ptr() but
    // the tile layer reallocates the Arc every frame regardless of content
    // equality, which made the fingerprint flip every frame and defeated the
    // cache.  Hashing the (target, actual, is_loaded) triple for each tile
    // costs ~2 \u00b5s for 130 tiles and matches the cache only when the
    // selection input genuinely changed.
    state.visible_tiles.len().hash(&mut h);
    for vt in state.visible_tiles.iter() {
        vt.target.zoom.hash(&mut h);
        vt.target.x.hash(&mut h);
        vt.target.y.hash(&mut h);
        vt.actual.zoom.hash(&mut h);
        vt.actual.x.hash(&mut h);
        vt.actual.y.hash(&mut h);
        vt.data.is_some().hash(&mut h);
    }
    state.tile_layer_cache_capacity_cap().hash(&mut h);
    (state.camera.mode() as u8).hash(&mut h);
    // Pitch is bucketed because the selection branches on thresholds 0.3 /
    // 0.4 / 0.5; continuous pitch values within a bucket produce visually
    // equivalent tile sets after partition + dedup.
    let pitch = state.camera.ground_pitch();
    let pitch_bucket: u8 = if pitch < 0.3 {
        0
    } else if pitch < 0.4 {
        1
    } else if pitch < 0.5 {
        2
    } else {
        3
    };
    pitch_bucket.hash(&mut h);
    h.finish()
}

impl MapState {
    /// Maximum union size (base + horizon + fallback) that the first tile
    /// layer's cache can host without thrashing.
    ///
    /// Returns `cache_capacity - reserved_headroom` (see docs/fix.md §2).
    pub(super) fn tile_layer_cache_capacity_cap(&self) -> Option<usize> {
        use crate::layers::TileLayer;
        for layer in self.layers.iter() {
            if let Some(tl) = layer.as_any().downcast_ref::<TileLayer>() {
                let cap = tl.cache_capacity();
                let reserved = crate::tile_manager::reserved_cache_headroom(cap);
                return Some(cap.saturating_sub(reserved).max(1));
            }
        }
        None
    }

    /// Run just the terrain update (used by tests and manual pipelines).
    pub fn update_terrain(&mut self) {
        if self.terrain.enabled() {
            let hillshade_required = self.hillshade().is_some();
            self.terrain.set_hillshade_required(hillshade_required);
            let cam_world = self.mercator_camera_world();
            let meshes = self.terrain.update(
                &self.viewport_bounds,
                self.zoom_level,
                cam_world,
                self.camera.projection(),
                self.camera.distance(),
                self.camera.ground_pitch(),
            );
            self.terrain_meshes = Arc::new(meshes);
            self.hillshade_rasters = Arc::new(self.terrain.visible_hillshade_rasters().to_vec());

            // Report terrain DEM demand to the coordinator.
            self.request_coordinator
                .report_demand(SourcePriority::Terrain, self.terrain.pending_count());
        }
    }

    /// Determine the terrain tile set for the current frame.
    ///
    /// Terrain follows the tile layer's raster-backed targets.  In steep-pitch
    /// terrain views, it also covers the stricter uncapped terrain footprint so
    /// mesh coverage does not clip at the frustum edge.
    ///
    /// When the camera is highly pitched the visible ground stretches far
    /// toward the horizon.  To avoid abrupt clipping where terrain tiles
    /// end, we supplement the base-zoom tiles with progressively coarser
    /// "horizon fill" tiles at lower zooms.
    pub(super) fn desired_terrain_tiles(&mut self) -> Option<Vec<rustial_math::TileId>> {
        // Memoisation: when none of the inputs that drive selection have
        // changed since the last call, return a clone of the previous result
        // and skip the multi-millisecond recomputation.  See
        // `DesiredTerrainCache` for the rationale.
        let fingerprint = desired_terrain_fingerprint(self);
        if let Some(cache) = self.desired_terrain_cache.as_ref() {
            // True hit: inputs identical -> reuse with zero cost.
            if cache.fingerprint == fingerprint {
                return cache.result.clone();
            }
            // Throttle: inputs drifted (camera moving) but we recomputed
            // recently.  Reuse the stale result rather than burning another
            // 10-40 ms of selection math.  Only honour throttling when the
            // previous compute actually produced a non-empty result --
            // otherwise an early-startup `None` could stick for 100 ms after
            // terrain becomes available.
            if cache.result.as_ref().is_some_and(|r| !r.is_empty())
                && cache.last_compute_at.elapsed() < DESIRED_TERRAIN_MIN_RECOMPUTE_INTERVAL
            {
                return cache.result.clone();
            }
        }

        let result = self.compute_desired_terrain_tiles();
        self.desired_terrain_cache = Some(DesiredTerrainCache {
            fingerprint,
            result: result.clone(),
            last_compute_at: web_time::Instant::now(),
        });
        result
    }

    fn compute_desired_terrain_tiles(&self) -> Option<Vec<rustial_math::TileId>> {
        if !self.terrain.enabled() || self.visible_tiles.is_empty() {
            return None;
        }

        // Phase-level timing for the multi-millisecond compute path.  When
        // the total exceeds COMPUTE_LOG_THRESHOLD_MS we emit a single warn
        // (throttled to ~1 Hz via a thread-local) so we can attribute spikes
        // to a specific stage (strict-footprint vs near-field vs bridge vs
        // horizon-fill vs partition).
        let _phase_start = web_time::Instant::now();
        #[allow(unused_assignments)]
        let mut t_setup_ms: f32 = 0.0;
        #[allow(unused_assignments)]
        let mut t_initial_ms: f32 = 0.0;
        let mut t_strict_ms: f32 = 0.0;
        let mut t_near_ms: f32 = 0.0;
        let mut t_cap_ms: f32 = 0.0;
        let mut t_bridge_ms: f32 = 0.0;
        let mut t_horizon_ms: f32 = 0.0;
        #[allow(unused_assignments)]
        let mut t_partition_ms: f32 = 0.0;
        let mut n_strict: usize = 0;
        let mut n_bridge_calls: usize = 0;
        let mut n_horizon_levels: u8 = 0;
        let phase_t0 = web_time::Instant::now();

        let use_covering = self.camera.ground_pitch() > 0.3
            && self.camera.mode() == crate::camera::CameraMode::Perspective;

        // Build a set of all raster tile actuals (with loaded data) so we
        // can verify that every candidate terrain tile has an ancestor
        // with a raster texture available.  This prevents spawning terrain
        // meshes that would render with the white placeholder because the
        // covering algorithm did not select a raster tile for that area
        // (e.g. tiles in the viewport-overscan zone beyond the frustum).
        let raster_actuals: HashSet<TileId> = self
            .visible_tiles
            .iter()
            .filter(|vt| vt.data.is_some())
            .map(|vt| vt.actual)
            .collect();

        let has_raster_ancestor = |tile: &TileId| -> bool {
            // Exact match among raster targets.
            if raster_actuals.contains(tile) {
                return true;
            }
            // Walk all the way to the root.  MAX_ZOOM is 22, so a 22→0
            // gap can exceed any fixed eight-level search; parent() already
            // supplies the exact quadtree termination at zoom 0.
            let mut current = *tile;
            while let Some(parent) = current.parent() {
                if raster_actuals.contains(&parent) {
                    return true;
                }
                current = parent;
            }
            false
        };

        let mut terrain_tiles: Vec<rustial_math::TileId> =
            Vec::with_capacity(self.visible_tiles.len());
        let mut seen = HashSet::with_capacity(self.visible_tiles.len());
        t_setup_ms = phase_t0.elapsed().as_secs_f32() * 1000.0;
        let phase_t1 = web_time::Instant::now();
        for tile in self
            .visible_tiles
            .iter()
            .filter(|tile| tile.data.is_some())
            .map(|tile| tile.target)
        {
            push_terrain_tile_candidate(tile, &mut terrain_tiles, &mut seen);
        }
        t_initial_ms = phase_t1.elapsed().as_secs_f32() * 1000.0;

        if !use_covering {
            let phase_pt = web_time::Instant::now();
            let out = partition_and_filter_to_raster(terrain_tiles, &has_raster_ancestor);
            t_partition_ms = phase_pt.elapsed().as_secs_f32() * 1000.0;
            log_compute_phases_if_slow(
                _phase_start,
                t_setup_ms,
                t_initial_ms,
                t_strict_ms,
                t_near_ms,
                t_cap_ms,
                t_bridge_ms,
                t_horizon_ms,
                t_partition_ms,
                n_strict,
                n_bridge_calls,
                n_horizon_levels,
                out.len(),
            );
            return Some(out);
        }

        let phase_t2 = web_time::Instant::now();
        // At steep pitch the viewport rectangle can enclose 1000+ tiles
        // that all get polygon-filtered against the ground footprint
        // (30-80 ms).  We only keep ~80 of them downstream anyway, so
        // pre-trim by ground distance to the camera before the polygon
        // filter runs.  See
        // `visible_tiles_flat_view_distance_capped_with_config` for the
        // rationale.
        let pre_filter_cap = terrain_base_tile_budget(self.visible_tiles.len())
            .saturating_mul(3)
            .max(256);
        let strict_tiles = if let Some(view) = self.camera.flat_tile_view() {
            visible_tiles_flat_view_distance_capped_with_config(
                &self.viewport_bounds,
                self.zoom_level,
                &view,
                &FlatTileSelectionConfig {
                    footprint_pitch_threshold_rad: 0.0,
                    footprint_min_tiles: 0,
                    ..FlatTileSelectionConfig::default()
                },
                pre_filter_cap,
            )
        } else {
            visible_tiles(&self.viewport_bounds, self.zoom_level)
        };

        for tile in strict_tiles {
            n_strict += 1;
            if has_raster_ancestor(&tile) {
                push_terrain_tile_candidate(tile, &mut terrain_tiles, &mut seen);
            }
        }
        t_strict_ms = phase_t2.elapsed().as_secs_f32() * 1000.0;

        let phase_t3 = web_time::Instant::now();
        // Near-field guarantee: at steep pitch the footprint polygon can
        // clip tiles at the bottom viewport corners. Ensure tiles around
        // the camera eye's ground projection are always included so the
        // near-field terrain is never missing.
        if self.camera.ground_pitch() > 0.4 {
            let target_world = self.camera.target_world();
            let eye = target_world + self.camera.eye_offset();
            let eye_ground = WorldCoord::new(eye.x, eye.y, 0.0);

            // Radius proportional to the camera altitude, covering at
            // least a few tiles in every direction below the eye.
            let altitude = (eye.z - target_world.z).abs().max(1.0);
            let half = altitude * 1.5;
            let near_bounds = WorldBounds::new(
                WorldCoord::new(
                    eye_ground.position.x - half,
                    eye_ground.position.y - half,
                    0.0,
                ),
                WorldCoord::new(
                    eye_ground.position.x + half,
                    eye_ground.position.y + half,
                    0.0,
                ),
            );
            for tile in visible_tiles(&near_bounds, self.zoom_level) {
                if has_raster_ancestor(&tile) {
                    push_terrain_tile_candidate(tile, &mut terrain_tiles, &mut seen);
                }
            }
        }
        t_near_ms = phase_t3.elapsed().as_secs_f32() * 1000.0;

        let phase_t4 = web_time::Instant::now();
        let cam = self.mercator_camera_world();

        // Cap fine terrain tiles, keeping closest first. Any dropped
        // strict-footprint tile is represented by the nearest coarser
        // parent that can still sample a loaded raster ancestor. This
        // preserves continuous mid-field coverage without forcing the
        // whole steep footprint to stay at the finest LOD.
        let max_base_tiles = terrain_base_tile_budget(terrain_tiles.len());
        if terrain_tiles.len() > max_base_tiles {
            terrain_tiles.sort_by(|a, b| {
                let da = tile_center_dist_sq(a, cam);
                let db = tile_center_dist_sq(b, cam);
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            });
            let dropped_tiles = terrain_tiles.split_off(max_base_tiles);
            seen.clear();
            seen.extend(terrain_tiles.iter().copied());

            let mut fallback_parent_budget =
                terrain_horizon_tile_budget(max_base_tiles, self.camera.ground_pitch())
                    .min(max_base_tiles / 2);
            for tile in dropped_tiles {
                if fallback_parent_budget == 0 {
                    break;
                }
                let mut fallback = tile;
                while let Some(parent) = fallback.parent() {
                    fallback = parent;
                    if has_raster_ancestor(&fallback) {
                        if push_terrain_tile_candidate(fallback, &mut terrain_tiles, &mut seen) {
                            fallback_parent_budget -= 1;
                        }
                        break;
                    }
                }
            }
        }
        t_cap_ms = phase_t4.elapsed().as_secs_f32() * 1000.0;

        let phase_t5 = web_time::Instant::now();
        if self.camera.ground_pitch() > 0.5 && self.zoom_level > 2 {
            let bridge_zoom = self.zoom_level.saturating_sub(2);
            let width = self.camera.viewport_width() as f64;
            let height = self.camera.viewport_height() as f64;
            let mut bridge_candidates = Vec::new();
            let mut bridge_seen = HashSet::new();
            const SAMPLE_FRACTIONS: [f64; 7] = [
                1.0 / 8.0,
                2.0 / 8.0,
                3.0 / 8.0,
                4.0 / 8.0,
                5.0 / 8.0,
                6.0 / 8.0,
                7.0 / 8.0,
            ];

            for fy in SAMPLE_FRACTIONS {
                for fx in SAMPLE_FRACTIONS {
                    n_bridge_calls += 1;
                    let Some(geo) = self.screen_to_geo(width * fx, height * fy) else {
                        continue;
                    };
                    let Some(coord) = rustial_math::geo_to_tile_checked(&geo, bridge_zoom) else {
                        continue;
                    };
                    let tile = coord.tile_id();
                    for bridge_tile in bridge_tile_neighborhood(tile) {
                        if has_raster_ancestor(&bridge_tile) {
                            push_terrain_tile_candidate(
                                bridge_tile,
                                &mut bridge_candidates,
                                &mut bridge_seen,
                            );
                        }
                    }
                }
            }

            bridge_candidates.sort_by(|a, b| {
                let da = tile_center_dist_sq(a, cam);
                let db = tile_center_dist_sq(b, cam);
                db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
            });
            let bridge_budget = max_base_tiles.max(1);
            for tile in bridge_candidates.into_iter().take(bridge_budget) {
                push_terrain_tile_candidate(tile, &mut terrain_tiles, &mut seen);
            }
        }
        t_bridge_ms = phase_t5.elapsed().as_secs_f32() * 1000.0;

        let phase_t6 = web_time::Instant::now();
        // Horizon fill: at steep pitch, add coarser tiles to cover the
        // distant ground that base-zoom tiles don't reach.  Each step
        // reduces zoom by 2, so a single tile covers 4× the area.
        // Only non-overlapping tiles are added (tiles that are NOT
        // ancestors of any existing tile).
        if self.camera.ground_pitch() > 0.5 && self.zoom_level > 2 {
            // Precompute ancestor lookups so per-candidate filtering runs
            // in O(1) instead of O(N) (where N is the number of base
            // tiles, ~100). At steep pitch the horizon loop calls the
            // predicate on thousands of coarse candidates per level — the
            // old `base_tiles.iter().any(...)` was responsible for ~40 ms
            // horizon-phase spikes during fly-through. We cache one
            // HashSet per candidate zoom level.
            let base_tiles: Vec<TileId> = terrain_tiles.clone();
            let max_dz = self.zoom_level;
            let mut ancestor_sets: Vec<Option<std::collections::HashSet<(u32, u32)>>> =
                (0..=max_dz as usize).map(|_| None).collect();
            // Hard cap on the union of base + horizon tiles based on
            // tile-layer cache capacity.  Prevents horizon expansion from
            // forcing the cache into thrash (see docs/fix.md §2).
            let cache_capacity_cap = self.tile_layer_cache_capacity_cap();
            let mut horizon_budget =
                terrain_horizon_tile_budget(max_base_tiles, self.camera.ground_pitch());
            if let Some(cap) = cache_capacity_cap {
                let remaining = cap.saturating_sub(terrain_tiles.len());
                horizon_budget = horizon_budget.min(remaining);
            }
            let mut hz = self.zoom_level.saturating_sub(2);
            while hz > 0 && horizon_budget > 0 {
                n_horizon_levels += 1;
                let coarse = visible_tiles(&self.viewport_bounds, hz);
                // Build ancestor lookup for this hz once outside the filter.
                let idx = hz as usize;
                if ancestor_sets[idx].is_none() {
                    let mut s = std::collections::HashSet::with_capacity(base_tiles.len());
                    for t in &base_tiles {
                        if t.zoom <= hz {
                            continue;
                        }
                        let dz = t.zoom - hz;
                        s.insert((t.x >> dz, t.y >> dz));
                    }
                    ancestor_sets[idx] = Some(s);
                }
                let anc_set = ancestor_sets[idx].as_ref().expect("just populated");
                let mut coarse_sorted: Vec<_> = coarse
                    .into_iter()
                    .filter(|t| {
                        !seen.contains(t)
                            && !anc_set.contains(&(t.x, t.y))
                            && has_raster_ancestor(t)
                    })
                    .map(|t| {
                        let d = tile_center_dist_sq(&t, cam);
                        (t, d)
                    })
                    .collect();
                // Farthest first — fill the horizon end.
                coarse_sorted
                    .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let take = coarse_sorted.len().min(horizon_budget);
                for (t, _) in coarse_sorted.into_iter().take(take) {
                    if push_terrain_tile_candidate(t, &mut terrain_tiles, &mut seen) {
                        horizon_budget -= 1;
                    }
                }
                hz = hz.saturating_sub(2);
            }
        }
        t_horizon_ms = phase_t6.elapsed().as_secs_f32() * 1000.0;

        let phase_t7 = web_time::Instant::now();
        let out = partition_and_filter_to_raster(terrain_tiles, &has_raster_ancestor);
        t_partition_ms = phase_t7.elapsed().as_secs_f32() * 1000.0;

        log_compute_phases_if_slow(
            _phase_start,
            t_setup_ms,
            t_initial_ms,
            t_strict_ms,
            t_near_ms,
            t_cap_ms,
            t_bridge_ms,
            t_horizon_ms,
            t_partition_ms,
            n_strict,
            n_bridge_calls,
            n_horizon_levels,
            out.len(),
        );

        Some(out)
    }

    /// Run the terrain update using a pre-computed tile set from the tile
    /// layer's covering-tiles selection.  This ensures the terrain manager
    /// generates meshes for exactly the same tiles that have raster textures
    /// available, preventing untextured grey patches.
    pub(super) fn update_terrain_with_tiles(&mut self, tiles: &[rustial_math::TileId]) {
        if self.terrain.enabled() {
            let hillshade_required = self.hillshade().is_some();
            self.terrain.set_hillshade_required(hillshade_required);
            let meshes =
                self.terrain
                    .update_with_tiles(tiles, self.zoom_level, self.camera.projection());
            self.terrain_meshes = Arc::new(meshes);
            self.hillshade_rasters = Arc::new(self.terrain.visible_hillshade_rasters().to_vec());

            // Report terrain DEM demand to the coordinator.
            self.request_coordinator
                .report_demand(SourcePriority::Terrain, self.terrain.pending_count());
        }
    }

    pub(super) fn covering_tile_params(
        &self,
    ) -> Option<(
        rustial_math::CoveringCamera,
        rustial_math::CoveringTilesOptions,
    )> {
        // MapLibre's `coveringTiles()` quadtree is used for every pitched
        // perspective view, not just terrain.  At steep pitch the flat-view
        // footprint stretches toward the horizon and its O(tiles × footprint
        // points) ground-intersection scan blows the engine-update budget,
        // whereas the covering traversal is bounded by `max_tiles` and emits
        // variable-zoom tiles (distant tiles at lower zoom).  The traversal is
        // additionally memoised/throttled by `cached_shared_covering_tiles`.
        if !(self.camera.ground_pitch() > 0.3
            && self.camera.mode() == crate::camera::CameraMode::Perspective)
        {
            return None;
        }

        let fzoom = self.fractional_zoom();
        self.camera.covering_camera(fzoom).map(|cam| {
            let opts = rustial_math::CoveringTilesOptions {
                min_zoom: 0,
                max_zoom: rustial_math::MAX_ZOOM,
                round_zoom: false,
                tile_size: 256,
                max_tiles: self.active_covering_tile_budget(),
                allow_variable_zoom: true,
                render_world_copies: true,
            };
            (cam, opts)
        })
    }

    pub(super) fn parallel_tile_frustum(&self) -> Option<Frustum> {
        if self.camera.mode() != CameraMode::Orthographic
            || self.camera.projection() != crate::CameraProjection::WebMercator
        {
            return None;
        }
        let vp = self.camera.absolute_view_projection_matrix();
        // Frustum extraction expects [-1, 1] depth; Camera uses [0, 1].
        let depth_remap = glam::DMat4::from_scale(glam::DVec3::new(1.0, 1.0, 2.0));
        let depth_remap = glam::DMat4::from_translation(-glam::DVec3::Z) * depth_remap;
        Some(Frustum::from_view_projection(&(depth_remap * vp)))
    }

    pub(super) fn active_covering_tile_budget(&self) -> usize {
        use crate::layers::TileLayer;

        let mut max_budget = 0usize;

        for layer in self.layers.iter() {
            if !layer.visible() {
                continue;
            }
            if let Some(tile_layer) = layer.as_any().downcast_ref::<TileLayer>() {
                max_budget = max_budget.max(
                    tile_layer
                        .selection_config()
                        .effective_visible_tile_budget(tile_layer.cache_capacity()),
                );
            }
        }

        for source_layer in self.streamed_vector_sources.values() {
            max_budget = max_budget.max(
                source_layer
                    .selection_config()
                    .effective_visible_tile_budget(source_layer.cache_capacity()),
            );
        }

        if max_budget == 0 {
            512
        } else {
            max_budget
        }
    }

    pub(super) fn shared_covering_tiles(
        &self,
        covering_params: Option<&(
            rustial_math::CoveringCamera,
            rustial_math::CoveringTilesOptions,
        )>,
    ) -> Option<Vec<rustial_math::TileId>> {
        let frustum = self.frustum.as_ref()?;
        let (cam, opts) = covering_params?;
        Some(rustial_math::visible_tiles_covering(frustum, cam, opts))
    }

    /// Async-offloaded, memoised wrapper around
    /// [`shared_covering_tiles`](Self::shared_covering_tiles).
    ///
    /// The covering traversal is the dominant `engine_update` cost while the
    /// camera is pitched (the frustum reaches the horizon, so the quadtree
    /// descent visits tens of thousands of tiles).  Recomputing it on the
    /// engine-update thread blows the frame budget on its own.
    ///
    /// On a fingerprint hit the previous covering is returned for free.  When
    /// the inputs drift and a [`DataTaskPool`](crate::DataTaskPool) is active,
    /// the traversal is dispatched to a worker thread and the previous result
    /// is returned for the current frame; the fresh result is swapped in once
    /// it completes.  At most one traversal is in flight at a time, and
    /// successive completions keep the covering fresher than a synchronous
    /// throttle could. Even the first-frame bootstrap is offloaded; until the
    /// worker delivers the initial set this returns `None`, and callers fall
    /// back to cheap view-based selection so coverage stays safe without
    /// blocking on the covering descent.
    /// Without a task pool (e.g. headless deterministic tests) the traversal
    /// runs inline, throttled to one call per
    /// [`COVERING_TILES_MIN_RECOMPUTE_INTERVAL`] while the camera moves.
    pub(super) fn cached_shared_covering_tiles(
        &mut self,
        covering_params: Option<&(
            rustial_math::CoveringCamera,
            rustial_math::CoveringTilesOptions,
        )>,
    ) -> Option<Vec<rustial_math::TileId>> {
        let (cam, opts) = covering_params?;

        // Fingerprint the traversal inputs in a scope so the immutable
        // borrow of `self.frustum` is released before the cache is mutated.
        let fingerprint = {
            let frustum = self.frustum.as_ref()?;
            covering_tiles_fingerprint(cam, opts, frustum)
        };

        // Install the result of any completed background traversal first so
        // the cache reflects the freshest available covering.
        let completed = self
            .covering_tiles_task
            .as_ref()
            .and_then(|task| task.try_recv());
        if let Some(output) = completed {
            self.covering_tiles_cache = Some(CoveringTilesCache {
                fingerprint: output.fingerprint,
                result: output.tiles,
                last_compute_at: web_time::Instant::now(),
            });
            self.covering_tiles_task = None;
        }

        // True hit: inputs identical -> reuse with zero traversal cost.
        if let Some(cache) = self.covering_tiles_cache.as_ref() {
            if cache.fingerprint == fingerprint {
                return Some(cache.result.clone());
            }
        }

        // Inputs drifted (camera moving), or no covering exists yet.  When a
        // task pool is available the traversal is always offloaded — including
        // the first-frame bootstrap — so the descent never blocks the engine
        // update.  The previous covering is returned while the worker runs.
        // Before the first result lands this returns `None` so callers can use
        // a safe view-based fallback instead of selecting from an empty set.
        if let Some(pool) = self
            .async_pipeline
            .as_ref()
            .map(|pipeline| pipeline.task_pool())
        {
            if self.covering_tiles_task.is_none() {
                let frustum = self.frustum.as_ref()?.clone();
                let cam = *cam;
                let opts = opts.clone();
                self.covering_tiles_task = Some(pool.spawn_covering(Box::new(move || {
                    crate::async_data::CoveringTaskOutput {
                        fingerprint,
                        tiles: rustial_math::visible_tiles_covering(&frustum, &cam, &opts),
                    }
                })));
            }
            return self
                .covering_tiles_cache
                .as_ref()
                .map(|cache| cache.result.clone());
        }

        // Synchronous mode (no task pool, e.g. headless tests): throttle full
        // recomputation while inputs drift.  Only honour throttling once a
        // non-empty covering has been produced, so an early-startup empty
        // result cannot stick for the whole interval.
        if let Some(cache) = self.covering_tiles_cache.as_ref() {
            if !cache.result.is_empty()
                && cache.last_compute_at.elapsed() < COVERING_TILES_MIN_RECOMPUTE_INTERVAL
            {
                return Some(cache.result.clone());
            }
        }

        let result = self.shared_covering_tiles(covering_params)?;
        self.covering_tiles_cache = Some(CoveringTilesCache {
            fingerprint,
            result: result.clone(),
            last_compute_at: web_time::Instant::now(),
        });
        Some(result)
    }

    /// Lightweight per-frame tile layer update: poll completed HTTP
    /// responses, recompute the visible tile set for the current camera
    /// position, and issue new tile requests.
    ///
    /// This is separated from the heavier terrain/vector/symbol/model
    /// processing so it can run unconditionally every frame, even during
    /// animation when the heavy layers are throttled.
    pub(super) fn update_tile_layers(&mut self) {
        use crate::layer::LayerKind;
        use crate::layers::TileLayer;

        // Begin a new coordinator frame so per-source budgets are
        // allocated from the global cap before any source updates.
        self.request_coordinator.begin_frame();

        let zoom_level = self.zoom_level;
        let camera_world = self.mercator_camera_world();
        let flat_view = self.camera.flat_tile_view();
        let camera_distance = self.camera.distance();
        let viewport_bounds = self.viewport_bounds;
        let predicted_viewport_bounds = *self.predicted_viewport_bounds();
        let predicted_target_world = self.camera_motion_state.predicted_target_world;
        let should_speculatively_prefetch =
            self.camera_motion_state.pan_velocity_world.length_squared() > 1e-9;
        let zoom_prefetch_direction = zoom_prefetch_direction(self.camera_zoom_delta);
        let prefetch_route = self.prefetch_route.clone();

        let covering_params = self.covering_tile_params();
        let parallel_frustum = self.parallel_tile_frustum();
        let shared_covering_tiles = self.cached_shared_covering_tiles(covering_params.as_ref());
        let pending_async_covering =
            self.async_pipeline.is_some() && self.covering_tiles_task.is_some();

        // -- Raster tile layers -------------------------------------------

        // Apply the coordinator's raster budget to each tile layer.
        let raster_budget = self.request_coordinator.budget_for(SourcePriority::Raster);
        // Churn-based backpressure: when the request churn rate is high,
        // halve the raster request budget for the current frame to give
        // the cache time to settle (see docs/fix.md §4).
        let churn_rate = self.churn_rate_per_second();
        let raster_budget = if churn_rate > 32.0 && raster_budget != usize::MAX {
            (raster_budget / 2).max(1)
        } else {
            raster_budget
        };

        let mut raster_desired = HashSet::new();
        let mut raster_requested = 0usize;
        let mut raster_pending_demand = 0usize;

        for layer in self.layers.iter_mut() {
            if !layer.visible() {
                continue;
            }
            if layer.kind() == LayerKind::Tile {
                if let Some(tile_layer) = layer.as_any_mut().downcast_mut::<TileLayer>() {
                    // Temporarily apply the coordinator's per-frame budget.
                    let original_selection = tile_layer.selection_config().clone();
                    let mut sel = original_selection.clone();
                    if raster_budget != usize::MAX {
                        sel.max_requests_per_frame =
                            sel.max_requests_per_frame.min(raster_budget).max(1);
                    }
                    tile_layer.set_selection_config(sel);

                    if let Some(frustum) = parallel_frustum.as_ref() {
                        tile_layer.update_with_parallel_view(frustum, zoom_level, camera_world);
                    } else if let Some(tiles) = shared_covering_tiles.as_deref() {
                        tile_layer.update_with_preselected_covering_tiles(tiles, camera_world);
                    } else if pending_async_covering {
                        // A background covering traversal is still running and
                        // no cached result is available yet. Keep tile coverage
                        // safe with the view-based path instead of blocking or
                        // selecting from an empty preselected covering set.
                        tile_layer.update_with_view(
                            &viewport_bounds,
                            zoom_level,
                            camera_world,
                            camera_distance,
                            flat_view.as_ref(),
                        );
                    } else if let (Some(frustum), Some((ref cam, ref opts))) =
                        (self.frustum.as_ref(), covering_params.as_ref())
                    {
                        tile_layer.update_with_covering(frustum, cam, opts, camera_world);
                    } else {
                        tile_layer.update_with_view(
                            &viewport_bounds,
                            zoom_level,
                            camera_world,
                            camera_distance,
                            flat_view.as_ref(),
                        );
                    }
                    tile_layer.set_selection_config(original_selection);

                    // Report raster results to the coordinator.
                    let stats = tile_layer.last_selection_stats();
                    raster_desired.extend(
                        tile_layer
                            .visible_tiles()
                            .tiles
                            .iter()
                            .map(|tile| tile.target),
                    );
                    let mut total_raster_requested = stats.requested_tiles;
                    let layer_pending_demand =
                        stats.fallback_visible_tiles + stats.missing_visible_tiles;
                    let mut remaining_speculative_budget =
                        speculative_prefetch_budget(raster_budget, stats.requested_tiles);

                    // 1. Viewport-prediction prefetch (pan momentum).
                    if remaining_speculative_budget > 0 && should_speculatively_prefetch {
                        let prefetched = tile_layer.prefetch_with_view(
                            &predicted_viewport_bounds,
                            zoom_level,
                            (predicted_target_world.x, predicted_target_world.y),
                            None,
                            remaining_speculative_budget,
                        );
                        total_raster_requested += prefetched;
                        remaining_speculative_budget =
                            remaining_speculative_budget.saturating_sub(prefetched);
                    }

                    // 2. Zoom-direction prefetch.
                    if remaining_speculative_budget > 0 {
                        if let Some(direction) = zoom_prefetch_direction {
                            let prefetched = tile_layer.prefetch_zoom_direction(
                                camera_world,
                                direction,
                                remaining_speculative_budget,
                            );
                            total_raster_requested += prefetched;
                            remaining_speculative_budget =
                                remaining_speculative_budget.saturating_sub(prefetched);
                        }
                    }

                    // 3. Route-aware prefetch.
                    if remaining_speculative_budget > 0 {
                        if let Some(ref route) = prefetch_route {
                            let prefetched = tile_layer.prefetch_route(
                                route,
                                zoom_level,
                                camera_world,
                                remaining_speculative_budget,
                            );
                            total_raster_requested += prefetched;
                        }
                    }

                    raster_requested = raster_requested.saturating_add(total_raster_requested);
                    raster_pending_demand =
                        raster_pending_demand.saturating_add(layer_pending_demand);
                }
            }
        }
        self.prepare_raster_tiles();
        self.request_coordinator.report(
            SourcePriority::Raster,
            raster_desired,
            raster_requested,
            raster_pending_demand,
        );

        // -- Streamed vector source layers --------------------------------

        self.update_streamed_vector_source_layers(
            zoom_level,
            camera_world,
            camera_distance,
            &viewport_bounds,
            flat_view.as_ref(),
            shared_covering_tiles.as_deref(),
            covering_params.as_ref(),
        );

        // Finish the coordinator frame and compute cross-source stats.
        self.request_coordinator.finish_frame();
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_streamed_vector_source_layers(
        &mut self,
        zoom_level: u8,
        camera_world: (f64, f64),
        camera_distance: f64,
        viewport_bounds: &WorldBounds,
        flat_view: Option<&rustial_math::FlatTileView>,
        shared_covering_tiles: Option<&[rustial_math::TileId]>,
        covering_params: Option<&(
            rustial_math::CoveringCamera,
            rustial_math::CoveringTilesOptions,
        )>,
    ) {
        let pending_async_covering =
            self.async_pipeline.is_some() && self.covering_tiles_task.is_some();
        // Apply the coordinator's vector budget to each streamed source.
        // The budget is shared across all vector sources (split evenly).
        let vector_budget = self.request_coordinator.budget_for(SourcePriority::Vector);
        let source_count = self.streamed_vector_sources.len().max(1);
        let per_source_budget = if vector_budget == usize::MAX {
            usize::MAX
        } else {
            // Give each vector source a fair share of the vector budget.
            (vector_budget / source_count).max(1)
        };

        let mut total_vector_requested = 0usize;
        let mut all_vector_desired = HashSet::new();
        let predicted_viewport_bounds = *self.predicted_viewport_bounds();
        let predicted_target_world = self.camera_motion_state.predicted_target_world;
        let should_speculatively_prefetch =
            self.camera_motion_state.pan_velocity_world.length_squared() > 1e-9;
        let zoom_prefetch_direction = zoom_prefetch_direction(self.camera_zoom_delta);
        let prefetch_route = self.prefetch_route.clone();

        for source_layer in self.streamed_vector_sources.values_mut() {
            // Temporarily apply the coordinator's per-source budget.
            let original_selection = source_layer.selection_config().clone();
            let mut sel = original_selection.clone();
            if per_source_budget != usize::MAX {
                sel.max_requests_per_frame =
                    sel.max_requests_per_frame.min(per_source_budget).max(1);
            }
            source_layer.set_selection_config(sel);

            if let Some(tiles) = shared_covering_tiles {
                source_layer.update_with_preselected_covering_tiles(tiles, camera_world);
            } else if pending_async_covering {
                // Mirror raster behavior: while covering recompute is in flight
                // and no cached covering exists, keep streamed-source coverage
                // moving with the view-based path.
                source_layer.update_with_view(
                    viewport_bounds,
                    zoom_level,
                    camera_world,
                    camera_distance,
                    flat_view,
                );
            } else if let (Some(frustum), Some((cam, opts))) =
                (self.frustum.as_ref(), covering_params)
            {
                source_layer.update_with_covering(frustum, cam, opts, camera_world);
            } else {
                source_layer.update_with_view(
                    viewport_bounds,
                    zoom_level,
                    camera_world,
                    camera_distance,
                    flat_view,
                );
            }
            source_layer.set_selection_config(original_selection);

            // Accumulate vector stats for the coordinator.
            let stats = source_layer.last_selection_stats();
            total_vector_requested += stats.requested_tiles;
            for tile in source_layer.visible_tiles().tiles.iter() {
                all_vector_desired.insert(tile.target);
            }

            let mut remaining_speculative_budget =
                speculative_prefetch_budget(per_source_budget, stats.requested_tiles);

            // 1. Viewport-prediction prefetch (pan momentum).
            if remaining_speculative_budget > 0 && should_speculatively_prefetch {
                let prefetched = source_layer.prefetch_with_view(
                    &predicted_viewport_bounds,
                    zoom_level,
                    (predicted_target_world.x, predicted_target_world.y),
                    None,
                    remaining_speculative_budget,
                );
                total_vector_requested += prefetched;
                remaining_speculative_budget =
                    remaining_speculative_budget.saturating_sub(prefetched);
            }

            // 2. Zoom-direction prefetch.
            if remaining_speculative_budget > 0 {
                if let Some(direction) = zoom_prefetch_direction {
                    let prefetched = source_layer.prefetch_zoom_direction(
                        camera_world,
                        direction,
                        remaining_speculative_budget,
                    );
                    total_vector_requested += prefetched;
                    remaining_speculative_budget =
                        remaining_speculative_budget.saturating_sub(prefetched);
                }
            }

            // 3. Route-aware prefetch.
            if remaining_speculative_budget > 0 {
                if let Some(ref route) = prefetch_route {
                    let prefetched = source_layer.prefetch_route(
                        route,
                        zoom_level,
                        camera_world,
                        remaining_speculative_budget,
                    );
                    total_vector_requested += prefetched;
                }
            }
        }

        // Report aggregate vector results.
        self.request_coordinator.report(
            SourcePriority::Vector,
            all_vector_desired,
            total_vector_requested,
            total_vector_requested,
        );
    }
}

/// Squared distance from the centre of a tile to a camera world position.
fn tile_center_dist_sq(tile: &rustial_math::TileId, cam: (f64, f64)) -> f64 {
    let b = rustial_math::tile_bounds_world(tile);
    let cx = (b.min.position.x + b.max.position.x) * 0.5;
    let cy = (b.min.position.y + b.max.position.y) * 0.5;
    let dx = cx - cam.0;
    let dy = cy - cam.1;
    dx * dx + dy * dy
}

fn speculative_prefetch_budget(total_budget: usize, visible_requests: usize) -> usize {
    if total_budget == 0 {
        return 0;
    }

    if total_budget == usize::MAX {
        return DEFAULT_SPECULATIVE_PREFETCH_REQUEST_BUDGET;
    }

    let remaining = total_budget.saturating_sub(visible_requests);
    if remaining == 0 {
        return 0;
    }

    let speculative_cap =
        ((total_budget as f64) * SPECULATIVE_PREFETCH_BUDGET_FRACTION).ceil() as usize;
    remaining.min(speculative_cap.max(1))
}

fn zoom_prefetch_direction(zoom_delta: f64) -> Option<ZoomPrefetchDirection> {
    if zoom_delta > ZOOM_DIRECTION_PREFETCH_THRESHOLD {
        Some(ZoomPrefetchDirection::In)
    } else if zoom_delta < -ZOOM_DIRECTION_PREFETCH_THRESHOLD {
        Some(ZoomPrefetchDirection::Out)
    } else {
        None
    }
}
