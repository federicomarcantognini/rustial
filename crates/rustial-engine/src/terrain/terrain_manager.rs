//! Terrain manager: fetches, caches, and generates terrain meshes.

use crate::camera::camera_projection::CameraProjection;
use crate::terrain::backfill::{expand_with_clamped_border, patch_changed_tiles, BackfillState};
use crate::terrain::config::TerrainConfig;
use crate::terrain::elevation_source::ElevationSourceDiagnostics;
use crate::terrain::hillshade::{prepare_hillshade_raster, PreparedHillshadeRaster};
use crate::terrain::mesh::{
    build_terrain_descriptor_with_source_data, skirt_height, TerrainMeshData,
};
use crate::tiles::tile_manager::TileTextureRegion;
use crate::tiles::tile_retry::TileRetryBackoff;
use rustial_math::{
    visible_tiles, visible_tiles_lod, ElevationGrid, GeoCoord, TileId, WorldBounds,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use web_time::Instant;

/// Snapshot diagnostics for the terrain pipeline.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TerrainDiagnostics {
    /// Whether terrain rendering is enabled.
    pub enabled: bool,
    /// Number of cached elevation tiles currently retained.
    pub cache_entries: usize,
    /// Number of elevation fetches currently pending.
    pub pending_tiles: usize,
    /// Number of terrain mesh descriptors visible in the most recent frame.
    pub visible_mesh_tiles: usize,
    /// Number of visible tiles whose elevation source data is cached.
    pub visible_loaded_tiles: usize,
    /// Number of visible tiles whose elevation source data is still pending.
    pub visible_pending_tiles: usize,
    /// Number of visible tiles currently using flat placeholder elevation.
    pub visible_placeholder_tiles: usize,
    /// Number of prepared hillshade rasters for the most recent visible terrain set.
    pub visible_hillshade_tiles: usize,
    /// Elevation source max zoom currently configured.
    pub source_max_zoom: u8,
    /// Most recent desired terrain zoom requested by the terrain manager.
    pub last_desired_zoom: u8,
    /// Terrain mesh resolution configured on the manager.
    pub mesh_resolution: u16,
    /// Terrain vertical exaggeration currently in effect.
    pub vertical_exaggeration: f64,
    /// Terrain skirt depth in meters.
    pub skirt_depth_m: f64,
    /// Minimum visible terrain elevation in rendered meters, if any visible mesh has elevation data.
    pub visible_min_elevation_m: Option<f64>,
    /// Maximum visible terrain elevation in rendered meters, if any visible mesh has elevation data.
    pub visible_max_elevation_m: Option<f64>,
    /// Number of visible terrain descriptors carrying an elevation texture payload.
    pub elevation_texture_tiles: usize,
    /// Total materialized terrain vertices currently present in the visible mesh set.
    pub materialized_vertex_count: usize,
    /// Total materialized terrain indices currently present in the visible mesh set.
    pub materialized_index_count: usize,
    /// Optional transport/failure diagnostics from the active elevation source.
    pub source_diagnostics: Option<ElevationSourceDiagnostics>,
}

/// Clamp a tile ID to a maximum zoom level by walking up to the
/// nearest ancestor at or below `max_zoom`.
///
/// If the tile is already at or below `max_zoom`, it is returned
/// unchanged.
fn clamp_tile_to_zoom(tile: TileId, max_zoom: u8) -> TileId {
    if tile.zoom <= max_zoom {
        return tile;
    }
    let dz = tile.zoom - max_zoom;
    let scale = 1u32 << dz;
    TileId::new(max_zoom, tile.x / scale, tile.y / scale)
}

const TERRAIN_MIN_BASE_TILE_BUDGET: usize = 24;
const TERRAIN_MAX_BASE_TILE_BUDGET: usize = 64;
const TERRAIN_MIN_HORIZON_TILE_BUDGET: usize = 8;
const TERRAIN_MAX_HORIZON_TILE_BUDGET: usize = 48;

fn terrain_base_tile_budget(required_tiles: usize) -> usize {
    required_tiles.clamp(TERRAIN_MIN_BASE_TILE_BUDGET, TERRAIN_MAX_BASE_TILE_BUDGET)
}

fn terrain_horizon_tile_budget(base_budget: usize, pitch: f64) -> usize {
    if pitch <= 0.5 {
        0
    } else {
        (base_budget / 4).clamp(
            TERRAIN_MIN_HORIZON_TILE_BUDGET,
            TERRAIN_MAX_HORIZON_TILE_BUDGET,
        )
    }
}

fn pending_placeholder_resolution(configured_resolution: u16) -> u16 {
    configured_resolution.clamp(2, 8)
}

fn tile_area_covered_by_selected_descendants(
    tile: TileId,
    selected: &HashSet<TileId>,
    max_zoom: u8,
) -> bool {
    if selected.contains(&tile) {
        return true;
    }
    if tile.zoom >= max_zoom {
        return false;
    }

    tile.children()
        .into_iter()
        .all(|child| tile_area_covered_by_selected_descendants(child, selected, max_zoom))
}

fn tile_fully_covered_by_finer_selection(
    tile: TileId,
    selected: &HashSet<TileId>,
    max_zoom: u8,
) -> bool {
    if tile.zoom >= max_zoom {
        return false;
    }

    tile.children()
        .into_iter()
        .all(|child| tile_area_covered_by_selected_descendants(child, selected, max_zoom))
}

fn remove_fully_covered_ancestor_tiles(tiles: &mut Vec<TileId>) {
    let selected: HashSet<TileId> = tiles.iter().copied().collect();
    let max_zoom = selected.iter().map(|tile| tile.zoom).max().unwrap_or(0);

    tiles.retain(|tile| !tile_fully_covered_by_finer_selection(*tile, &selected, max_zoom));
}

/// Manages terrain elevation data and mesh generation.
pub struct TerrainManager {
    config: TerrainConfig,
    /// Cached elevation grids keyed by tile ID.
    ///
    /// Grids are stored in **expanded** form: `(W+2) x (H+2)` with a
    /// 1-sample border that is initially clamped to the nearest interior
    /// sample and incrementally patched from neighbour data as it becomes
    /// available (see [`BackfillState`]).
    /// Elevation grids are stored as `Arc<ElevationGrid>` so the async
    /// terrain dispatch path can share them with worker closures via a
    /// cheap atomic refcount bump instead of a ~260 KB memcpy per tile.
    /// Mutations on the patch/backfill path use [`Arc::make_mut`] (a
    /// copy-on-write that is also a no-op when this `Arc` is unique).
    cache: HashMap<TileId, Arc<ElevationGrid>>,
    /// Tiles with pending fetch requests.
    pending: std::collections::HashSet<TileId>,
    /// Maximum cache entries.
    max_cache: usize,
    /// Monotonic access stamp used for cache eviction ordering.
    access_clock: u64,
    /// Last access stamp for each cached source tile.
    last_touched: HashMap<TileId, u64>,
    /// Last requested zoom level for elevation_at queries.
    last_desired_zoom: u8,
    /// Monotonic counter used to generate unique per-tile generations.
    next_generation: u64,
    /// Per-tile generation: tracks the generation of the elevation data
    /// that was used to build each tile's mesh.  Updated only when a
    /// specific tile's elevation data actually changes.
    tile_generations: HashMap<TileId, u64>,
    /// Per-tile backfill state tracking which neighbour borders have
    /// been patched.  Prevents redundant copies when nothing changes.
    backfill_states: HashMap<TileId, BackfillState>,
    /// Cached prepared hillshade rasters keyed by DEM source tile.
    hillshade_cache: HashMap<TileId, PreparedHillshadeRaster>,
    /// Shared elevation texture payloads keyed by DEM source tile.
    elevation_texture_data_cache: HashMap<TileId, (u64, Arc<Vec<f32>>)>,
    /// Cached terrain descriptors keyed by display/source tile and DEM generation.
    mesh_cache: HashMap<TerrainMeshCacheKey, TerrainMeshData>,
    /// Prepared hillshade rasters for the most recent visible terrain set.
    last_hillshade_rasters: Vec<PreparedHillshadeRaster>,
    /// Cached mesh set for the most recent visible terrain frame.
    last_meshes: Vec<TerrainMeshData>,
    /// Cache key for the most recent visible terrain frame.
    last_frame_key: Option<TerrainFrameKey>,
    /// Whether any visible `HillshadeLayer` requires prepared hillshade
    /// rasters this frame.  When `false`, `update_with_tiles` skips the
    /// ~258x258 per-pixel normal encoding pass per tile (`prepare_hillshade_raster`),
    /// which dominates terrain heavy-layer cost during fly-to animations
    /// when no hillshade overlay is active.  Defaults to `true` to keep
    /// existing test fixtures and external callers behaving as before.
    hillshade_required: bool,
    /// Monotonic counter bumped whenever the set or contents of cached
    /// elevation grids changes.  Combined with the terrain sampling settings
    /// in [`TerrainElevationSignature`] to invalidate vector elevation-context
    /// caches exactly when `elevation_at` results may have changed.
    elevation_data_version: u64,
    /// Exponential backoff for source tiles whose elevation fetch failed.
    retry_backoff: TileRetryBackoff,
    /// Source tiles of the most recent update's view.  Only their due
    /// retries count as outstanding work in [`needs_update`](Self::needs_update).
    view_source_tiles: HashSet<TileId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TerrainMeshCacheKey {
    tile: TileId,
    source_tile: TileId,
    generation: u64,
    resolution: u16,
    vertical_exaggeration_bits: u64,
}

impl TerrainMeshCacheKey {
    fn new(
        tile: TileId,
        source_tile: TileId,
        generation: u64,
        resolution: u16,
        vertical_exaggeration: f64,
    ) -> Self {
        Self {
            tile,
            source_tile,
            generation,
            resolution,
            vertical_exaggeration_bits: vertical_exaggeration.to_bits(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct TerrainFrameKey {
    desired_tiles: Vec<TileId>,
    source_tiles: Vec<TileId>,
    tile_generations: Vec<u64>,
    projection: CameraProjection,
    resolution: u16,
    vertical_exaggeration: f64,
    effective_skirt: f64,
}

impl TerrainFrameKey {
    fn new(
        desired_tiles: &[TileId],
        source_tiles: Vec<TileId>,
        tile_generations: Vec<u64>,
        projection: CameraProjection,
        resolution: u16,
        vertical_exaggeration: f64,
        effective_skirt: f64,
    ) -> Self {
        Self {
            desired_tiles: desired_tiles.to_vec(),
            source_tiles,
            tile_generations,
            projection,
            resolution,
            vertical_exaggeration,
            effective_skirt,
        }
    }
}

/// Inputs that determine `TerrainManager::elevation_at` results for a fixed
/// coordinate.  Vector layers cache their sampled elevation context against
/// this signature to avoid resampling unchanged geometry every frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TerrainElevationSignature {
    pub enabled: bool,
    pub source_max_zoom: u8,
    pub last_desired_zoom: u8,
    pub vertical_exaggeration_bits: u64,
    pub data_version: u64,
}

impl TerrainManager {
    fn cached_source_tile_or_ancestor(&self, source_tile: TileId) -> Option<TileId> {
        let mut current = source_tile;
        loop {
            if self.cache.contains_key(&current) {
                return Some(current);
            }
            let parent = current.parent()?;
            current = parent;
        }
    }

    #[inline]
    fn touch_tile(&mut self, tile: TileId) {
        let stamp = self.access_clock;
        self.access_clock = self.access_clock.saturating_add(1);
        self.last_touched.insert(tile, stamp);
    }

    /// Poll completed elevation fetches and fold them into the cache.
    ///
    /// New grids are expanded with a clamped 1-sample border before
    /// insertion (one allocation per tile, at load time only).  Borders of
    /// changed tiles and their neighbours are then patched in place, and
    /// every tile whose elevation changed -- from new source data or from
    /// border patching -- gets a fresh generation.  Failed fetches enter the
    /// retry backoff.  Returns the number of completed fetches.
    fn poll_completed(&mut self, now: Instant) -> usize {
        let completed = self.config.source.poll();
        let completed_count = completed.len();
        let mut changed_tiles = HashSet::new();
        for (id, result) in completed {
            self.pending.remove(&id);
            match result {
                Ok(grid) => {
                    self.retry_backoff.record_success(id);
                    let expanded = expand_with_clamped_border(&grid);
                    self.cache.insert(id, Arc::new(expanded));
                    self.touch_tile(id);
                    changed_tiles.insert(id);
                }
                Err(_) => self.retry_backoff.record_failure(id, now),
            }
        }

        if !changed_tiles.is_empty() {
            let backfill_modified =
                patch_changed_tiles(&mut self.cache, &mut self.backfill_states, &changed_tiles);
            let generation = self.next_generation;
            self.next_generation += 1;
            for tile_id in changed_tiles.iter().chain(backfill_modified.iter()) {
                self.tile_generations.insert(*tile_id, generation);
            }
            self.elevation_data_version = self.elevation_data_version.wrapping_add(1);
        }
        completed_count
    }

    /// Adopt `source_tiles` as the current view's source tiles and request
    /// every one that is neither cached nor in flight and whose retry backoff
    /// has elapsed.  Returns the number of new requests.
    fn request_view_source_tiles(&mut self, source_tiles: HashSet<TileId>, now: Instant) -> usize {
        let mut requested = 0;
        for source_tile in &source_tiles {
            if !self.cache.contains_key(source_tile)
                && !self.pending.contains(source_tile)
                && self.retry_backoff.is_due(*source_tile, now)
            {
                self.config.source.request(*source_tile);
                self.pending.insert(*source_tile);
                requested += 1;
            }
        }
        self.view_source_tiles = source_tiles;
        requested
    }

    /// Create a new terrain manager.
    pub fn new(config: TerrainConfig, max_cache: usize) -> Self {
        Self {
            config,
            cache: HashMap::new(),
            pending: std::collections::HashSet::new(),
            max_cache,
            access_clock: 1,
            last_touched: HashMap::new(),
            last_desired_zoom: 0,
            next_generation: 1,
            tile_generations: HashMap::new(),
            backfill_states: HashMap::new(),
            hillshade_cache: HashMap::new(),
            elevation_texture_data_cache: HashMap::new(),
            mesh_cache: HashMap::new(),
            last_hillshade_rasters: Vec::new(),
            last_meshes: Vec::new(),
            last_frame_key: None,
            hillshade_required: true,
            elevation_data_version: 0,
            retry_backoff: TileRetryBackoff::default(),
            view_source_tiles: HashSet::new(),
        }
    }

    /// Whether terrain is enabled.
    pub fn enabled(&self) -> bool {
        self.config.enabled
    }

    /// Whether [`update_with_tiles`](Self::update_with_tiles) still has work
    /// to do for an unchanged view: the mesh set must be rebuilt (terrain was
    /// just enabled or reconfigured), elevation requests are in flight, or a
    /// failed fetch for the current view has come due for retry.
    ///
    /// The map's synchronous pipeline only updates terrain while it is
    /// active, and consults this to keep running until terrain settles.
    pub(crate) fn needs_update(&self, now: Instant) -> bool {
        self.config.enabled
            && (self.last_frame_key.is_none()
                || !self.pending.is_empty()
                || self
                    .retry_backoff
                    .has_due_retry(now, |tile| self.view_source_tiles.contains(tile)))
    }

    /// Declare whether the renderer requires prepared hillshade rasters for
    /// the next terrain update.  When set to `false`, the per-tile
    /// `prepare_hillshade_raster` pass is skipped entirely and
    /// `visible_hillshade_rasters()` returns an empty slice.
    ///
    /// Toggling this flag invalidates the cached frame key so the next
    /// `update_with_tiles` call rebuilds the hillshade vector as needed.
    pub fn set_hillshade_required(&mut self, required: bool) {
        if self.hillshade_required != required {
            self.hillshade_required = required;
            self.last_frame_key = None;
            if !required {
                self.last_hillshade_rasters.clear();
                self.hillshade_cache.clear();
            }
        }
    }

    /// Set terrain enabled/disabled.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.config.enabled = enabled;
        if !enabled {
            self.last_meshes.clear();
            self.last_hillshade_rasters.clear();
            self.last_frame_key = None;
            self.mesh_cache.clear();
            self.elevation_texture_data_cache.clear();
            self.view_source_tiles.clear();
        }
    }

    /// Get the vertical exaggeration.
    pub fn vertical_exaggeration(&self) -> f64 {
        self.config.vertical_exaggeration
    }

    /// Set vertical exaggeration.
    pub fn set_vertical_exaggeration(&mut self, exaggeration: f64) {
        self.config.vertical_exaggeration = exaggeration;
        self.last_frame_key = None;
        self.mesh_cache.clear();
    }

    /// Mesh resolution (vertices per tile edge) from the current configuration.
    #[inline]
    pub fn mesh_resolution(&self) -> u16 {
        self.config.mesh_resolution
    }

    /// Number of tile elevation requests currently pending (sent but
    /// not yet received).
    ///
    /// Used by the [`TileRequestCoordinator`](crate::TileRequestCoordinator)
    /// to estimate terrain demand for global budget allocation.
    #[inline]
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Number of cached elevation tiles currently retained.
    #[inline]
    pub fn cache_entries(&self) -> usize {
        self.cache.len()
    }

    /// Current signature for `elevation_at` sampling results.
    #[inline]
    pub(crate) fn elevation_signature(&self) -> TerrainElevationSignature {
        TerrainElevationSignature {
            enabled: self.config.enabled,
            source_max_zoom: self.config.source_max_zoom,
            last_desired_zoom: self.last_desired_zoom,
            vertical_exaggeration_bits: self.config.vertical_exaggeration.to_bits(),
            data_version: self.elevation_data_version,
        }
    }

    /// Most recent desired terrain zoom requested by the manager.
    #[inline]
    pub fn last_desired_zoom(&self) -> u8 {
        self.last_desired_zoom
    }

    /// Snapshot diagnostics for the current terrain state.
    pub fn diagnostics(&self) -> TerrainDiagnostics {
        let mut diagnostics = TerrainDiagnostics {
            enabled: self.config.enabled,
            cache_entries: self.cache.len(),
            pending_tiles: self.pending.len(),
            visible_mesh_tiles: self.last_meshes.len(),
            visible_hillshade_tiles: self.last_hillshade_rasters.len(),
            source_max_zoom: self.config.source_max_zoom,
            last_desired_zoom: self.last_desired_zoom,
            mesh_resolution: self.config.mesh_resolution,
            vertical_exaggeration: self.config.vertical_exaggeration,
            skirt_depth_m: skirt_height(self.last_desired_zoom, self.config.vertical_exaggeration),
            source_diagnostics: self.config.source.diagnostics(),
            ..TerrainDiagnostics::default()
        };

        let mut min_elev = f64::INFINITY;
        let mut max_elev = f64::NEG_INFINITY;

        for mesh in &self.last_meshes {
            let source_tile = mesh.elevation_source_tile;
            if self.cache.contains_key(&source_tile) {
                diagnostics.visible_loaded_tiles += 1;
            } else if self
                .pending
                .contains(&clamp_tile_to_zoom(mesh.tile, self.config.source_max_zoom))
            {
                diagnostics.visible_pending_tiles += 1;
            } else {
                diagnostics.visible_placeholder_tiles += 1;
            }

            if let Some(elevation) = mesh.elevation_texture.as_ref() {
                diagnostics.elevation_texture_tiles += 1;
                let lo = elevation.min_elev as f64 * self.config.vertical_exaggeration;
                let hi = elevation.max_elev as f64 * self.config.vertical_exaggeration;
                min_elev = min_elev.min(lo);
                max_elev = max_elev.max(hi);
            }

            if mesh.positions.is_empty() {
                // GPU-displacement path: report theoretical grid size.
                let res = mesh.grid_resolution as usize;
                let grid_verts = res * res;
                let skirt_verts = 4 * 2 * (res - 1);
                diagnostics.materialized_vertex_count += grid_verts + skirt_verts;
                let grid_idx = (res - 1) * (res - 1) * 6;
                let skirt_idx = 4 * (res - 1) * 6;
                diagnostics.materialized_index_count += grid_idx + skirt_idx;
            } else {
                diagnostics.materialized_vertex_count += mesh.positions.len();
                diagnostics.materialized_index_count += mesh.indices.len();
            }
        }

        if min_elev.is_finite() && max_elev.is_finite() {
            diagnostics.visible_min_elevation_m = Some(min_elev);
            diagnostics.visible_max_elevation_m = Some(max_elev);
        }

        diagnostics
    }

    /// Update terrain data for the current frame.
    ///
    /// Returns terrain meshes for all visible tiles that have elevation data.
    pub fn update(
        &mut self,
        viewport_bounds: &WorldBounds,
        zoom: u8,
        camera_world: (f64, f64),
        projection: CameraProjection,
        camera_distance: f64,
        camera_pitch: f64,
    ) -> Vec<TerrainMeshData> {
        let desired = if camera_pitch > 0.3 {
            let near_threshold = camera_distance * 1.5;
            let mid_threshold = camera_distance * 4.0;
            // Terrain meshes are cheap; favor gap-free horizon coverage over a
            // tight tile budget.  An 80-tile cap was dropping distant tiles
            // selected at `far_zoom`, leaving visible white bands at the
            // horizon when no underlying raster basemap fills the gaps.
            let max_tiles = 256;

            let mut tiles = visible_tiles_lod(
                viewport_bounds,
                zoom,
                camera_world,
                near_threshold,
                mid_threshold,
                max_tiles,
            );

            // Remove only coarser tiles that are fully covered by selected
            // finer descendants.  Dropping a parent because of a single child
            // leaves visible holes in terrain-only views.
            remove_fully_covered_ancestor_tiles(&mut tiles);

            // Horizon fill: add coarser tiles to cover distant ground
            // beyond the base-zoom LOD set.  Only tiles that do NOT
            // overlap (are not an ancestor of) any existing tile are
            // added, preventing duplicate terrain geometry at different
            // zoom levels.
            if camera_pitch > 0.5 && zoom > 2 {
                use std::collections::HashSet;
                let seen: HashSet<TileId> = tiles.iter().copied().collect();
                let base_tiles: Vec<TileId> = tiles.clone();
                let is_ancestor_of_existing = |candidate: &TileId| -> bool {
                    base_tiles.iter().any(|t| {
                        if t.zoom <= candidate.zoom {
                            return false;
                        }
                        let dz = t.zoom - candidate.zoom;
                        (t.x >> dz) == candidate.x && (t.y >> dz) == candidate.y
                    })
                };
                let mut budget = terrain_horizon_tile_budget(max_tiles, camera_pitch);
                let mut hz = zoom.saturating_sub(2);
                while hz > 0 && budget > 0 {
                    let coarse = visible_tiles(viewport_bounds, hz);
                    let mut extras: Vec<_> = coarse
                        .into_iter()
                        .filter(|t| !seen.contains(t) && !is_ancestor_of_existing(t))
                        .map(|t| {
                            let b = rustial_math::tile_bounds_world(&t);
                            let cx = (b.min.position.x + b.max.position.x) * 0.5;
                            let cy = (b.min.position.y + b.max.position.y) * 0.5;
                            let dx = cx - camera_world.0;
                            let dy = cy - camera_world.1;
                            (t, dx * dx + dy * dy)
                        })
                        .collect();
                    extras
                        .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    let take = extras.len().min(budget);
                    tiles.extend(extras.into_iter().take(take).map(|(t, _)| t));
                    budget = budget.saturating_sub(take);
                    // Step one zoom level at a time so the coverage net
                    // does not skip over a band that contains gaps from
                    // the truncated LOD selection.
                    hz = hz.saturating_sub(1);
                }
            }

            tiles
        } else {
            visible_tiles(viewport_bounds, zoom)
        };

        self.update_with_tiles(&desired, zoom, projection)
    }

    /// Update terrain using an externally-provided tile set.
    ///
    /// This is used when the tile layer has already computed the desired
    /// visible tile set (e.g. via covering-tiles traversal) and the
    /// terrain manager should use the same tiles to ensure texture
    /// availability for every terrain mesh entity.
    pub fn update_with_tiles(
        &mut self,
        desired: &[TileId],
        zoom: u8,
        projection: CameraProjection,
    ) -> Vec<TerrainMeshData> {
        if !self.config.enabled {
            self.last_meshes.clear();
            self.last_hillshade_rasters.clear();
            self.last_frame_key = None;
            return Vec::new();
        }

        let source_max_zoom = self.config.source_max_zoom;

        let retry_now = Instant::now();
        self.poll_completed(retry_now);

        self.last_desired_zoom = zoom;

        // Build the set of *source* tiles we actually need to fetch
        // (clamped to source_max_zoom) plus keep track of the desired
        // tiles for eviction decisions.
        let desired_set: std::collections::HashSet<TileId> = desired.iter().copied().collect();
        let source_tiles: std::collections::HashSet<TileId> = desired
            .iter()
            .map(|t| clamp_tile_to_zoom(*t, source_max_zoom))
            .collect();
        let hot_cached_tiles: Vec<_> = source_tiles
            .iter()
            .filter(|tile| self.cache.contains_key(tile))
            .copied()
            .collect();
        for tile in hot_cached_tiles {
            self.touch_tile(tile);
        }

        // Prune stale queued DEM requests that are no longer relevant to the
        // current desired source-tile set. In-flight requests remain tracked
        // until completion, but unsent queued requests should not accumulate
        // across aggressive fly-to transitions.
        let stale_pending: Vec<_> = self
            .pending
            .iter()
            .copied()
            .filter(|tile| !source_tiles.contains(tile))
            .collect();
        for tile in stale_pending {
            if self.config.source.cancel(tile) {
                self.pending.remove(&tile);
            }
        }

        // Retain both desired display tiles and their source ancestors.
        let mut retain_set = desired_set.clone();
        retain_set.extend(source_tiles.iter().copied());
        for source_tile in &source_tiles {
            let mut current = *source_tile;
            while let Some(parent) = current.parent() {
                if self.cache.contains_key(&parent) {
                    retain_set.insert(parent);
                }
                current = parent;
            }
        }
        self.evict_outside(&retain_set);

        // Request elevation at the source zoom (clamped), not the
        // display zoom.  This ensures tiles beyond the source's max
        // zoom reuse parent elevation data instead of generating
        // failed/flat requests.
        self.request_view_source_tiles(source_tiles, retry_now);

        let resolution = self.config.mesh_resolution;
        let placeholder_resolution = pending_placeholder_resolution(resolution);

        let effective_skirt = skirt_height(zoom, self.config.vertical_exaggeration);

        let render_source_tiles: Vec<TileId> = desired
            .iter()
            .map(|tile| {
                let source_tile = clamp_tile_to_zoom(*tile, source_max_zoom);
                self.cached_source_tile_or_ancestor(source_tile)
                    .unwrap_or(source_tile)
            })
            .collect();
        let tile_generations: Vec<u64> = render_source_tiles
            .iter()
            .map(|source_tile| self.tile_generations.get(source_tile).copied().unwrap_or(0))
            .collect();
        let frame_key = TerrainFrameKey::new(
            desired,
            render_source_tiles.clone(),
            tile_generations,
            projection,
            resolution,
            self.config.vertical_exaggeration,
            effective_skirt,
        );

        if self.last_frame_key.as_ref() == Some(&frame_key) {
            return self.last_meshes.clone();
        }

        // The cache already holds border-expanded grids.  No per-frame
        // allocation is needed -- just read directly from the cache.
        let mut meshes = Vec::with_capacity(desired.len());
        let mut hillshade_rasters = Vec::with_capacity(desired.len());
        let mut active_mesh_keys = HashSet::with_capacity(desired.len());
        for (tile, source_tile) in desired.iter().zip(render_source_tiles.iter().copied()) {
            if self.cache.contains_key(&source_tile) {
                self.touch_tile(source_tile);
            }

            // Use the cached (border-expanded) grid by reference, or fall
            // back to a flat placeholder only when no cached ancestor is
            // available. Avoiding `.cloned()` here eliminates a ~260 KB deep
            // copy per tile.
            let fallback;
            let (elevation, mesh_resolution) = match self.cache.get(&source_tile) {
                Some(cached) => (cached.as_ref(), resolution),
                None => {
                    fallback = ElevationGrid::flat(
                        *tile,
                        placeholder_resolution as u32,
                        placeholder_resolution as u32,
                    );
                    (&fallback, placeholder_resolution)
                }
            };

            let tile_gen = self
                .tile_generations
                .get(&source_tile)
                .copied()
                .unwrap_or(0);
            let elevation_region = TileTextureRegion::from_tiles(tile, &source_tile);
            let mesh_key = TerrainMeshCacheKey::new(
                *tile,
                source_tile,
                tile_gen,
                mesh_resolution,
                self.config.vertical_exaggeration,
            );
            active_mesh_keys.insert(mesh_key);
            let mesh = match self.mesh_cache.get(&mesh_key) {
                Some(cached) => cached.clone(),
                None => {
                    let elevation_data = match self.elevation_texture_data_cache.get(&source_tile) {
                        Some((cached_generation, data)) if *cached_generation == tile_gen => {
                            Arc::clone(data)
                        }
                        _ => {
                            let data = Arc::new(elevation.data.clone());
                            self.elevation_texture_data_cache
                                .insert(source_tile, (tile_gen, Arc::clone(&data)));
                            data
                        }
                    };
                    let mesh = build_terrain_descriptor_with_source_data(
                        tile,
                        source_tile,
                        elevation_region,
                        elevation,
                        mesh_resolution,
                        self.config.vertical_exaggeration,
                        tile_gen,
                        elevation_data,
                    );
                    self.mesh_cache.insert(mesh_key, mesh.clone());
                    mesh
                }
            };
            meshes.push(mesh);

            if self.hillshade_required {
                let raster = match self.hillshade_cache.get(&source_tile) {
                    Some(cached) if cached.generation == tile_gen => cached.clone(),
                    _ => {
                        let prepared = prepare_hillshade_raster(
                            elevation,
                            self.config.vertical_exaggeration,
                            tile_gen,
                        );
                        self.hillshade_cache.insert(source_tile, prepared.clone());
                        prepared
                    }
                };
                hillshade_rasters.push(raster);
            }
        }

        let live_mesh_generations: HashSet<_> = retain_set
            .iter()
            .map(|source_tile| {
                (
                    *source_tile,
                    self.tile_generations.get(source_tile).copied().unwrap_or(0),
                )
            })
            .collect();
        let vertical_exaggeration_bits = self.config.vertical_exaggeration.to_bits();
        self.mesh_cache.retain(|key, _| {
            active_mesh_keys.contains(key)
                || (live_mesh_generations.contains(&(key.source_tile, key.generation))
                    && key.resolution == resolution
                    && key.vertical_exaggeration_bits == vertical_exaggeration_bits)
        });
        self.elevation_texture_data_cache
            .retain(|source_tile, (generation, _)| {
                live_mesh_generations.contains(&(*source_tile, *generation))
            });

        self.last_hillshade_rasters = hillshade_rasters;
        self.last_meshes = meshes.clone();
        self.last_frame_key = Some(frame_key);

        meshes
    }

    /// Lightweight source-only update: poll elevation fetches, determine
    /// visible tiles, request missing elevation data, and return the desired
    /// tile set with their cached elevation grids.
    ///
    /// This does **not** build terrain meshes or hillshade rasters.  It is
    /// the first half of the split pipeline used by the async data path,
    /// where mesh building is dispatched to background tasks.
    pub fn update_sources(
        &mut self,
        viewport_bounds: &WorldBounds,
        zoom: u8,
        camera_world: (f64, f64),
        camera_distance: f64,
        camera_pitch: f64,
    ) -> Vec<(TileId, u64)> {
        if !self.config.enabled {
            return Vec::new();
        }

        let retry_now = Instant::now();
        self.poll_completed(retry_now);

        let desired = if camera_pitch > 0.3 {
            let near_threshold = camera_distance * 1.5;
            let mid_threshold = camera_distance * 4.0;
            let strict_tiles = visible_tiles(viewport_bounds, zoom);
            let max_tiles = terrain_base_tile_budget(strict_tiles.len());
            visible_tiles_lod(
                viewport_bounds,
                zoom,
                camera_world,
                near_threshold,
                mid_threshold,
                max_tiles,
            )
        } else {
            visible_tiles(viewport_bounds, zoom)
        };

        let source_max_zoom = self.config.source_max_zoom;
        self.last_desired_zoom = zoom;

        let desired_set: std::collections::HashSet<TileId> = desired.iter().copied().collect();
        let source_tiles: std::collections::HashSet<TileId> = desired
            .iter()
            .map(|t| clamp_tile_to_zoom(*t, source_max_zoom))
            .collect();
        let hot_cached_tiles: Vec<_> = source_tiles
            .iter()
            .filter(|tile| self.cache.contains_key(tile))
            .copied()
            .collect();
        for tile in hot_cached_tiles {
            self.touch_tile(tile);
        }

        let stale_pending: Vec<_> = self
            .pending
            .iter()
            .copied()
            .filter(|tile| !source_tiles.contains(tile))
            .collect();
        for tile in stale_pending {
            if self.config.source.cancel(tile) {
                self.pending.remove(&tile);
            }
        }

        let mut retain_set = desired_set.clone();
        retain_set.extend(source_tiles.iter().copied());
        self.evict_outside(&retain_set);

        self.request_view_source_tiles(source_tiles, retry_now);

        // NOTE: do NOT clone elevation grids here.  Per-frame cloning of
        // ~256 KB Vec<f32> grids for every visible tile was the dominant
        // engine_update cost during fly-through.  The async dispatch path
        // calls `elevation_grid_for_dispatch` lazily and only for tiles
        // whose `(tile, generation, resolution)` is not already cached or
        // pending in the pipeline.
        let mut result = Vec::with_capacity(desired.len());
        for tile in &desired {
            let source_tile = clamp_tile_to_zoom(*tile, source_max_zoom);
            let tile_gen = self
                .tile_generations
                .get(&source_tile)
                .copied()
                .unwrap_or(0);
            result.push((*tile, tile_gen));
        }
        result
    }

    /// Lightweight source-only update using an externally-provided tile set.
    ///
    /// This mirrors [`update_with_tiles`](Self::update_with_tiles) for the
    /// async terrain path: poll elevation fetches, request missing source tiles,
    /// and return the desired tile set paired with cached (or flat fallback)
    /// elevation grids and per-tile generations.
    pub fn update_sources_with_tiles(
        &mut self,
        desired: &[TileId],
        zoom: u8,
    ) -> Vec<(TileId, u64)> {
        if !self.config.enabled {
            return Vec::new();
        }

        let fn_start = web_time::Instant::now();
        let phase_poll_start = web_time::Instant::now();
        let retry_now = Instant::now();
        let n_completed = self.poll_completed(retry_now);
        let t_poll_ms = phase_poll_start.elapsed().as_secs_f32() * 1000.0;

        self.last_desired_zoom = zoom;

        let phase_sets_start = web_time::Instant::now();
        let source_max_zoom = self.config.source_max_zoom;
        let desired_set: std::collections::HashSet<TileId> = desired.iter().copied().collect();
        let source_tiles: std::collections::HashSet<TileId> = desired
            .iter()
            .map(|tile| clamp_tile_to_zoom(*tile, source_max_zoom))
            .collect();
        let hot_cached_tiles: Vec<_> = source_tiles
            .iter()
            .filter(|tile| self.cache.contains_key(tile))
            .copied()
            .collect();
        for tile in hot_cached_tiles {
            self.touch_tile(tile);
        }
        let t_sets_ms = phase_sets_start.elapsed().as_secs_f32() * 1000.0;

        let phase_cancel_start = web_time::Instant::now();
        let stale_pending: Vec<_> = self
            .pending
            .iter()
            .copied()
            .filter(|tile| !source_tiles.contains(tile))
            .collect();
        let n_cancel = stale_pending.len();
        for tile in stale_pending {
            if self.config.source.cancel(tile) {
                self.pending.remove(&tile);
            }
        }
        let t_cancel_ms = phase_cancel_start.elapsed().as_secs_f32() * 1000.0;

        let phase_evict_start = web_time::Instant::now();
        let mut retain_set = desired_set.clone();
        retain_set.extend(source_tiles.iter().copied());
        self.evict_outside(&retain_set);
        let t_evict_ms = phase_evict_start.elapsed().as_secs_f32() * 1000.0;

        let phase_request_start = web_time::Instant::now();
        let n_request = self.request_view_source_tiles(source_tiles, retry_now);
        let t_request_ms = phase_request_start.elapsed().as_secs_f32() * 1000.0;

        let phase_build_start = web_time::Instant::now();
        // See note on `update_sources`: elevation grids are NOT cloned
        // here.  Callers fetch them lazily via `elevation_grid_for_dispatch`.
        let mut result = Vec::with_capacity(desired.len());
        for tile in desired {
            let source_tile = clamp_tile_to_zoom(*tile, source_max_zoom);
            let tile_gen = self
                .tile_generations
                .get(&source_tile)
                .copied()
                .unwrap_or(0);
            result.push((*tile, tile_gen));
        }
        let t_build_ms = phase_build_start.elapsed().as_secs_f32() * 1000.0;

        let total_ms = fn_start.elapsed().as_secs_f32() * 1000.0;
        if total_ms > 5.0 {
            thread_local! {
                static LAST_SOURCES_LOG: std::cell::Cell<Option<web_time::Instant>>
                    = const { std::cell::Cell::new(None) };
            }
            LAST_SOURCES_LOG.with(|cell| {
                let now = web_time::Instant::now();
                let should_log = match cell.get() {
                    None => true,
                    Some(prev) => now.duration_since(prev).as_millis() >= 1000,
                };
                if should_log {
                    cell.set(Some(now));
                    log::warn!(
                        "update_sources_with_tiles slow: total={:.2}ms phases [poll={:.2}(n={}) sets={:.2} cancel={:.2}(n={}) evict={:.2} request={:.2}(n={}) build={:.2}] desired={} cache_len={} pending={}",
                        total_ms, t_poll_ms, n_completed, t_sets_ms,
                        t_cancel_ms, n_cancel, t_evict_ms, t_request_ms, n_request,
                        t_build_ms, desired.len(), self.cache.len(), self.pending.len()
                    );
                }
            });
        }

        result
    }

    /// Clone the cached elevation grid for `tile` (or return a flat fallback
    /// if the source tile is not yet cached).  Intended to be called only by
    /// the async dispatch path, and only for tiles whose result is not
    /// already cached / pending in the pipeline.  Cloning is intentionally
    /// kept out of `update_sources` / `update_sources_with_tiles` because
    /// those run every frame for every visible tile.
    pub fn elevation_grid_for_dispatch(&self, tile: TileId) -> Arc<ElevationGrid> {
        let source_max_zoom = self.config.source_max_zoom;
        let source_tile = clamp_tile_to_zoom(tile, source_max_zoom);
        let resolution = self.config.mesh_resolution;
        // `Arc::clone` here is an atomic refcount bump, not a deep copy.
        // Replacing the previous `.cloned()` of a `~260 KB` `ElevationGrid`
        // was the single largest engine_update win in the dispatch loop.
        self.cache.get(&source_tile).cloned().unwrap_or_else(|| {
            Arc::new(ElevationGrid::flat(
                tile,
                resolution as u32,
                resolution as u32,
            ))
        })
    }

    /// Query elevation at a geographic coordinate.
    ///
    /// Uses a targeted tile lookup: computes which tile contains the
    /// coordinate at the most recent zoom level, then falls back to
    /// parent zoom levels if the exact tile is not cached.  This is
    /// O(zoom) instead of O(cache_size).
    ///
    /// Returns `None` if terrain is disabled or no cached tile covers
    /// the coordinate.
    pub fn elevation_at(&self, coord: &GeoCoord) -> Option<f64> {
        if !self.config.enabled {
            return None;
        }

        let max_z = self.last_desired_zoom.min(self.config.source_max_zoom);
        let mut z = max_z;
        loop {
            let tile_coord = rustial_math::geo_to_tile(coord, z);
            let tile = tile_coord.tile_id();
            if let Some(grid) = self.cache.get(&tile) {
                let region = crate::terrain::mesh::elevation_region_in_texture_space(
                    TileTextureRegion::FULL,
                    grid.width,
                    grid.height,
                );
                let horizontal = (tile_coord.x - tile.x as f64).clamp(0.0, 1.0);
                let vertical = (tile_coord.y - tile.y as f64).clamp(0.0, 1.0);
                if let Some(elev) = grid.sample(
                    region.u_min as f64 + horizontal * (region.u_max - region.u_min) as f64,
                    region.v_min as f64 + vertical * (region.v_max - region.v_min) as f64,
                ) {
                    return Some(elev as f64 * self.config.vertical_exaggeration);
                }
            }
            if z == 0 {
                break;
            }
            z -= 1;
        }

        None
    }

    /// Access the configuration.
    pub fn config(&self) -> &TerrainConfig {
        &self.config
    }

    /// Access the configuration mutably.
    pub fn config_mut(&mut self) -> &mut TerrainConfig {
        self.last_frame_key = None;
        &mut self.config
    }

    /// Prepared hillshade rasters for the most recently visible terrain set.
    pub fn visible_hillshade_rasters(&self) -> &[PreparedHillshadeRaster] {
        &self.last_hillshade_rasters
    }

    /// The source max zoom for elevation data.
    #[inline]
    pub fn source_max_zoom(&self) -> u8 {
        self.config.source_max_zoom
    }

    /// Return the DEM source tile used to back a visible terrain tile.
    #[inline]
    pub fn elevation_source_tile_for(&self, tile: TileId) -> TileId {
        let source_tile = clamp_tile_to_zoom(tile, self.config.source_max_zoom);
        self.cached_source_tile_or_ancestor(source_tile)
            .unwrap_or(source_tile)
    }

    /// Return the DEM sub-region sampled by a visible terrain tile.
    #[inline]
    pub fn elevation_region_for(&self, tile: TileId) -> TileTextureRegion {
        let source_tile = self.elevation_source_tile_for(tile);
        TileTextureRegion::from_tiles(&tile, &source_tile)
    }

    fn evict_outside(&mut self, desired: &std::collections::HashSet<TileId>) {
        if self.cache.len() <= self.max_cache {
            return;
        }

        // Collect all eviction-eligible keys with their `last_touched`
        // timestamps in a single pass, sort once, then drain in LRU order.
        //
        // Sorting once avoids scanning the entire cache for every eviction.
        // Once the cache reaches `max_cache`, evicting ~30 tiles must not cost
        // O(cache_len * evictions) HashMap walks during fly-through churn.
        let last_zoom = self.last_desired_zoom;
        let mut tier_a: Vec<(u64, TileId)> = Vec::new(); // not-desired AND not current zoom
        let mut tier_b: Vec<(u64, TileId)> = Vec::new(); // not-desired but on current zoom
        for key in self.cache.keys().copied() {
            if desired.contains(&key) {
                continue;
            }
            let ts = self.last_touched.get(&key).copied().unwrap_or(0);
            if key.zoom != last_zoom {
                tier_a.push((ts, key));
            } else {
                tier_b.push((ts, key));
            }
        }
        tier_a.sort_by_key(|(ts, _)| *ts);
        tier_b.sort_by_key(|(ts, _)| *ts);

        let mut iter = tier_a.into_iter().chain(tier_b);
        let mut evicted_any = false;
        while self.cache.len() > self.max_cache {
            let Some((_, key)) = iter.next() else {
                break;
            };
            evicted_any = true;
            self.cache.remove(&key);
            self.last_touched.remove(&key);
            self.tile_generations.remove(&key);
            self.hillshade_cache.remove(&key);
            self.elevation_texture_data_cache.remove(&key);
            self.mesh_cache
                .retain(|mesh_key, _| mesh_key.source_tile != key);
            self.backfill_states.remove(&key);
            self.last_frame_key = None;
        }
        if evicted_any {
            self.elevation_data_version = self.elevation_data_version.wrapping_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::camera_projection::CameraProjection;
    use crate::terrain::elevation_source::{ElevationSource, FlatElevationSource};
    use crate::terrain::error::TerrainError;
    use crate::tiles::tile_retry::BASE_RETRY_DELAY;
    use rustial_math::{WebMercator, WorldCoord};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::time::Duration;

    struct PendingElevationSource;

    impl ElevationSource for PendingElevationSource {
        fn request(&self, _id: TileId) {}

        fn poll(&self) -> Vec<(TileId, Result<ElevationGrid, TerrainError>)> {
            Vec::new()
        }
    }

    /// Fails every requested tile on the next poll and counts the requests.
    #[derive(Clone, Default)]
    struct FailingElevationSource {
        requests: Arc<AtomicUsize>,
        in_flight: Arc<Mutex<Vec<TileId>>>,
    }

    impl ElevationSource for FailingElevationSource {
        fn request(&self, id: TileId) {
            self.requests.fetch_add(1, Ordering::Relaxed);
            self.in_flight.lock().unwrap().push(id);
        }

        fn poll(&self) -> Vec<(TileId, Result<ElevationGrid, TerrainError>)> {
            std::mem::take(&mut *self.in_flight.lock().unwrap())
                .into_iter()
                .map(|id| (id, Err(TerrainError::Network("HTTP 503".into()))))
                .collect()
        }
    }

    fn full_world_bounds() -> WorldBounds {
        let extent = WebMercator::max_extent();
        WorldBounds::new(
            WorldCoord::new(-extent, -extent, 0.0),
            WorldCoord::new(extent, extent, 0.0),
        )
    }

    #[test]
    fn disabled_returns_empty() {
        let config = TerrainConfig::default();
        let mut mgr = TerrainManager::new(config, 100);
        let meshes = mgr.update(
            &full_world_bounds(),
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );
        assert!(meshes.is_empty());
    }

    #[test]
    fn failed_elevation_fetch_is_retried_only_after_backoff() {
        let source = FailingElevationSource::default();
        let config = TerrainConfig {
            enabled: true,
            source: Box::new(source.clone()),
            ..TerrainConfig::default()
        };
        let mut mgr = TerrainManager::new(config, 100);
        let desired = [TileId::new(0, 0, 0)];

        for _ in 0..4 {
            mgr.update_with_tiles(&desired, 0, CameraProjection::WebMercator);
        }
        assert_eq!(source.requests.load(Ordering::Relaxed), 1);

        mgr.retry_backoff = TileRetryBackoff::with_delays(Duration::ZERO, Duration::ZERO);
        mgr.update_with_tiles(&desired, 0, CameraProjection::WebMercator);
        assert_eq!(source.requests.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn needs_update_until_terrain_settles() {
        let source = FailingElevationSource::default();
        let config = TerrainConfig {
            enabled: false,
            source: Box::new(source.clone()),
            ..TerrainConfig::default()
        };
        let mut mgr = TerrainManager::new(config, 100);
        let desired = [TileId::new(0, 0, 0)];
        assert!(
            !mgr.needs_update(Instant::now()),
            "disabled terrain is idle"
        );

        mgr.set_enabled(true);
        assert!(
            mgr.needs_update(Instant::now()),
            "enabling needs a mesh build"
        );

        mgr.update_with_tiles(&desired, 0, CameraProjection::WebMercator);
        assert!(
            mgr.needs_update(Instant::now()),
            "elevation fetch in flight"
        );

        // The fetch fails on the next poll and backs off.
        mgr.update_with_tiles(&desired, 0, CameraProjection::WebMercator);
        let failed_at = Instant::now();
        assert!(
            !mgr.needs_update(failed_at),
            "idle while the retry backs off"
        );
        assert!(
            mgr.needs_update(failed_at + BASE_RETRY_DELAY),
            "the retry came due"
        );
    }

    #[test]
    fn enabled_with_flat_source() {
        let config = TerrainConfig {
            enabled: true,
            mesh_resolution: 4,
            source: Box::new(FlatElevationSource::new(4, 4)),
            ..TerrainConfig::default()
        };
        let mut mgr = TerrainManager::new(config, 100);

        let meshes = mgr.update(
            &full_world_bounds(),
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );
        assert_eq!(meshes.len(), 1);
        assert_eq!(meshes[0].tile, TileId::new(0, 0, 0));

        let meshes = mgr.update(
            &full_world_bounds(),
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );
        assert_eq!(meshes.len(), 1);
        assert_eq!(meshes[0].tile, TileId::new(0, 0, 0));
    }

    #[test]
    fn steady_state_reuses_cached_meshes() {
        let config = TerrainConfig {
            enabled: true,
            mesh_resolution: 8,
            source: Box::new(FlatElevationSource::new(8, 8)),
            ..TerrainConfig::default()
        };
        let mut mgr = TerrainManager::new(config, 100);

        mgr.update(
            &full_world_bounds(),
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );
        let first = mgr.update(
            &full_world_bounds(),
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );
        let second = mgr.update(
            &full_world_bounds(),
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );

        assert_eq!(first.len(), second.len());
        assert_eq!(first[0].tile, second[0].tile);
        assert_eq!(first[0].grid_resolution, second[0].grid_resolution);
        assert_eq!(
            first[0]
                .elevation_texture
                .as_ref()
                .map(|t| (t.width, t.height)),
            second[0]
                .elevation_texture
                .as_ref()
                .map(|t| (t.width, t.height)),
        );
        assert!(first[0].positions.is_empty());
        assert!(second[0].positions.is_empty());
    }

    #[test]
    fn pending_placeholders_use_capped_resolution() {
        let config = TerrainConfig {
            enabled: true,
            mesh_resolution: 64,
            source: Box::new(PendingElevationSource),
            ..TerrainConfig::default()
        };
        let mut mgr = TerrainManager::new(config, 100);
        let tile = TileId::new(8, 10, 12);

        let meshes = mgr.update_with_tiles(&[tile], 8, CameraProjection::WebMercator);

        assert_eq!(meshes.len(), 1);
        assert_eq!(meshes[0].grid_resolution, 8);
        assert_eq!(
            meshes[0]
                .elevation_texture
                .as_ref()
                .map(|texture| (texture.width, texture.height)),
            Some((8, 8)),
        );

        let diagnostics = mgr.diagnostics();
        assert_eq!(diagnostics.mesh_resolution, 64);
        assert_eq!(diagnostics.visible_pending_tiles, 1);
        assert_eq!(diagnostics.materialized_vertex_count, 120);
        assert_eq!(diagnostics.materialized_index_count, 462);
    }

    #[test]
    fn terrain_lod_pruning_keeps_partially_covered_parent() {
        let parent = TileId::new(8, 40, 72);
        let [child, ..] = parent.children();
        let mut tiles = vec![parent, child];

        remove_fully_covered_ancestor_tiles(&mut tiles);

        assert!(tiles.contains(&parent));
        assert!(tiles.contains(&child));
    }

    #[test]
    fn terrain_lod_pruning_removes_fully_covered_parent() {
        let parent = TileId::new(8, 40, 72);
        let mut tiles = vec![parent];
        tiles.extend(parent.children());

        remove_fully_covered_ancestor_tiles(&mut tiles);

        assert!(!tiles.contains(&parent));
        assert!(parent.children().iter().all(|child| tiles.contains(child)));
    }

    #[test]
    fn pitched_terrain_tile_budgets_are_bounded_for_realtime_rendering() {
        assert_eq!(terrain_base_tile_budget(1), TERRAIN_MIN_BASE_TILE_BUDGET);
        assert_eq!(terrain_base_tile_budget(512), TERRAIN_MAX_BASE_TILE_BUDGET);
        assert_eq!(terrain_horizon_tile_budget(64, 0.0), 0);
        assert_eq!(
            terrain_horizon_tile_budget(64, 0.75),
            TERRAIN_MIN_HORIZON_TILE_BUDGET.max(64 / 4)
        );
        assert_eq!(
            terrain_base_tile_budget(512) + terrain_horizon_tile_budget(512, 0.75),
            TERRAIN_MAX_BASE_TILE_BUDGET + TERRAIN_MAX_HORIZON_TILE_BUDGET
        );
    }

    #[test]
    fn changing_projection_invalidates_cached_meshes() {
        let config = TerrainConfig {
            enabled: true,
            mesh_resolution: 8,
            source: Box::new(FlatElevationSource::new(8, 8)),
            ..TerrainConfig::default()
        };
        let mut mgr = TerrainManager::new(config, 100);

        mgr.update(
            &full_world_bounds(),
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );
        let merc = mgr.update(
            &full_world_bounds(),
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );
        let eq = mgr.update(
            &full_world_bounds(),
            0,
            (0.0, 0.0),
            CameraProjection::Equirectangular,
            10_000_000.0,
            0.0,
        );

        assert_eq!(merc.len(), eq.len());
        assert_eq!(merc[0].tile, eq[0].tile);
        assert_eq!(merc[0].grid_resolution, eq[0].grid_resolution);
        assert!(merc[0].positions.is_empty());
        assert!(eq[0].positions.is_empty());
    }

    #[test]
    fn elevation_query_matches_border_remapped_render_sampling() {
        let tile = TileId::new(3, 4, 1);
        let mut manager = TerrainManager::new(
            TerrainConfig {
                enabled: true,
                vertical_exaggeration: 2.0,
                ..TerrainConfig::default()
            },
            16,
        );
        let grid = ElevationGrid::from_data(
            tile,
            4,
            4,
            (0..16).map(|index| index as f32 * 10.0).collect(),
        )
        .expect("height ramp");
        let expanded = expand_with_clamped_border(&grid);
        manager.cache.insert(tile, Arc::new(expanded.clone()));
        manager.last_desired_zoom = tile.zoom + 2;
        let region = crate::terrain::mesh::elevation_region_in_texture_space(
            TileTextureRegion::FULL,
            expanded.width,
            expanded.height,
        );
        for (horizontal, vertical) in [(0.25, 0.7), (0.02, 0.4), (0.9, 0.95)] {
            let coord = rustial_math::tile_xy_to_geo(
                tile.zoom,
                tile.x as f64 + horizontal,
                tile.y as f64 + vertical,
            );
            let expected = expanded
                .sample(
                    region.u_min as f64 + horizontal * (region.u_max - region.u_min) as f64,
                    region.v_min as f64 + vertical * (region.v_max - region.v_min) as f64,
                )
                .expect("render sample") as f64
                * 2.0;
            let actual = manager
                .elevation_at(&coord)
                .expect("cached ancestor elevation");
            assert!(
                (actual - expected).abs() < 0.001,
                "query={actual}, render={expected}"
            );
        }
    }

    #[test]
    fn elevation_at_flat() {
        let config = TerrainConfig {
            enabled: true,
            mesh_resolution: 4,
            source: Box::new(FlatElevationSource::new(4, 4)),
            ..TerrainConfig::default()
        };
        let mut mgr = TerrainManager::new(config, 100);
        mgr.update(
            &full_world_bounds(),
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );
        mgr.update(
            &full_world_bounds(),
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );

        let elev = mgr.elevation_at(&GeoCoord::from_lat_lon(0.0, 0.0));
        assert_eq!(elev, Some(0.0));
    }

    #[test]
    fn prepared_hillshade_is_emitted_for_visible_tiles() {
        let config = TerrainConfig {
            enabled: true,
            mesh_resolution: 4,
            source: Box::new(FlatElevationSource::new(4, 4)),
            ..TerrainConfig::default()
        };
        let mut mgr = TerrainManager::new(config, 100);
        mgr.update(
            &full_world_bounds(),
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );
        mgr.update(
            &full_world_bounds(),
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );

        let rasters = mgr.visible_hillshade_rasters();
        assert_eq!(rasters.len(), 1);
        assert_eq!(rasters[0].tile, TileId::new(0, 0, 0));
        // After DEM backfilling the elevation grid is expanded by a
        // 1-sample border on each edge, so the hillshade raster
        // dimensions are (original + 2) x (original + 2).
        assert_eq!(rasters[0].image.width, 6);
        assert_eq!(rasters[0].image.height, 6);
    }

    #[test]
    fn diagnostics_report_visible_and_cache_state() {
        let config = TerrainConfig {
            enabled: true,
            mesh_resolution: 4,
            vertical_exaggeration: 1.5,
            skirt_depth: 120.0,
            source: Box::new(FlatElevationSource::new(4, 4)),
            ..TerrainConfig::default()
        };
        let mut mgr = TerrainManager::new(config, 100);

        // First frame requests data and emits placeholder terrain.
        mgr.update(
            &full_world_bounds(),
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );
        let first = mgr.diagnostics();
        assert!(first.enabled);
        assert_eq!(first.visible_mesh_tiles, 1);
        assert_eq!(first.visible_pending_tiles, 1);
        assert_eq!(first.visible_loaded_tiles, 0);
        assert_eq!(first.cache_entries, 0);
        assert_eq!(first.pending_tiles, 1);
        assert_eq!(first.visible_hillshade_tiles, 1);
        assert_eq!(first.elevation_texture_tiles, 1);
        assert_eq!(first.mesh_resolution, 4);
        assert_eq!(first.vertical_exaggeration, 1.5);
        assert_eq!(first.skirt_depth_m, skirt_height(0, 1.5));

        // Second frame receives the flat DEM and reports it as loaded.
        mgr.update(
            &full_world_bounds(),
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );
        let second = mgr.diagnostics();
        assert_eq!(second.visible_mesh_tiles, 1);
        assert_eq!(second.visible_loaded_tiles, 1);
        assert_eq!(second.visible_pending_tiles, 0);
        assert_eq!(second.visible_placeholder_tiles, 0);
        assert_eq!(second.cache_entries, 1);
        assert_eq!(second.pending_tiles, 0);
        assert_eq!(second.visible_hillshade_tiles, 1);
        assert_eq!(second.visible_min_elevation_m, Some(0.0));
        assert_eq!(second.visible_max_elevation_m, Some(0.0));
        assert_eq!(second.last_desired_zoom, 0);
        assert_eq!(second.source_max_zoom, 15);
    }

    #[test]
    fn overzoomed_child_mesh_uses_parent_dem_subregion() {
        let config = TerrainConfig {
            enabled: true,
            mesh_resolution: 4,
            source_max_zoom: 15,
            source: Box::new(FlatElevationSource::new(4, 4)),
            ..TerrainConfig::default()
        };
        let mut mgr = TerrainManager::new(config, 100);
        let child = TileId::new(16, 1000, 2000);

        // First frame requests the clamped parent DEM tile.
        let _ = mgr.update_with_tiles(&[child], 16, CameraProjection::WebMercator);
        // Second frame receives it and builds the visible mesh.
        let meshes = mgr.update_with_tiles(&[child], 16, CameraProjection::WebMercator);

        assert_eq!(meshes.len(), 1);
        let mesh = &meshes[0];
        assert_eq!(mesh.tile, child);
        assert_eq!(mesh.elevation_source_tile, TileId::new(15, 500, 1000));
        assert_eq!(mesh.elevation_region.u_min, 0.0);
        assert_eq!(mesh.elevation_region.v_min, 0.0);
        assert_eq!(mesh.elevation_region.u_max, 0.5);
        assert_eq!(mesh.elevation_region.v_max, 0.5);
    }

    #[test]
    fn pending_child_mesh_uses_cached_parent_dem_subregion() {
        let config = TerrainConfig {
            enabled: true,
            mesh_resolution: 4,
            source_max_zoom: 16,
            source: Box::new(PendingElevationSource),
            ..TerrainConfig::default()
        };
        let mut mgr = TerrainManager::new(config, 100);
        let parent = TileId::new(15, 500, 1000);
        let child = TileId::new(16, 1000, 2000);
        let parent_elevation = ElevationGrid::flat(parent, 4, 4);
        mgr.cache.insert(
            parent,
            Arc::new(expand_with_clamped_border(&parent_elevation)),
        );
        mgr.tile_generations.insert(parent, 7);

        let meshes = mgr.update_with_tiles(&[child], 16, CameraProjection::WebMercator);

        assert_eq!(meshes.len(), 1);
        let mesh = &meshes[0];
        assert_eq!(mesh.tile, child);
        assert_eq!(mesh.elevation_source_tile, parent);
        assert_eq!(mesh.generation, 7);
        assert_eq!(mesh.elevation_region.u_min, 0.0);
        assert_eq!(mesh.elevation_region.v_min, 0.0);
        assert_eq!(mesh.elevation_region.u_max, 0.5);
        assert_eq!(mesh.elevation_region.v_max, 0.5);
        assert!(mgr.pending.contains(&child));
    }

    #[test]
    fn overlapping_updates_reuse_cached_descriptors_and_source_texture_data() {
        let config = TerrainConfig {
            enabled: true,
            mesh_resolution: 4,
            source_max_zoom: 15,
            source: Box::new(FlatElevationSource::new(4, 4)),
            ..TerrainConfig::default()
        };
        let mut mgr = TerrainManager::new(config, 100);
        let child_a = TileId::new(16, 1000, 2000);
        let child_b = TileId::new(16, 1001, 2000);

        let _ = mgr.update_with_tiles(&[child_a, child_b], 16, CameraProjection::WebMercator);
        let both = mgr.update_with_tiles(&[child_a, child_b], 16, CameraProjection::WebMercator);

        let texture_a = both
            .iter()
            .find(|mesh| mesh.tile == child_a)
            .and_then(|mesh| mesh.elevation_texture.as_ref())
            .expect("child A elevation texture")
            .data
            .clone();
        let texture_b = both
            .iter()
            .find(|mesh| mesh.tile == child_b)
            .and_then(|mesh| mesh.elevation_texture.as_ref())
            .expect("child B elevation texture")
            .data
            .clone();
        assert!(
            Arc::ptr_eq(&texture_a, &texture_b),
            "sibling overzoom descriptors should share their parent DEM payload"
        );

        let narrowed = mgr.update_with_tiles(&[child_a], 16, CameraProjection::WebMercator);
        let narrowed_texture = narrowed[0]
            .elevation_texture
            .as_ref()
            .expect("narrowed child elevation texture")
            .data
            .clone();
        assert!(
            Arc::ptr_eq(&texture_a, &narrowed_texture),
            "retained descriptor should survive overlapping terrain tile-set changes"
        );
    }

    #[test]
    fn evict_outside_prefers_least_recently_used_non_retained_tile() {
        let config = TerrainConfig {
            enabled: true,
            source: Box::new(FlatElevationSource::new(4, 4)),
            ..TerrainConfig::default()
        };
        let mut mgr = TerrainManager::new(config, 2);
        let a = TileId::new(3, 0, 0);
        let b = TileId::new(3, 1, 0);
        let c = TileId::new(3, 2, 0);

        mgr.cache.insert(a, Arc::new(ElevationGrid::flat(a, 4, 4)));
        mgr.touch_tile(a);
        mgr.cache.insert(b, Arc::new(ElevationGrid::flat(b, 4, 4)));
        mgr.touch_tile(b);
        mgr.cache.insert(c, Arc::new(ElevationGrid::flat(c, 4, 4)));
        mgr.touch_tile(c);

        let retain = std::collections::HashSet::from([c]);
        mgr.evict_outside(&retain);

        assert!(!mgr.cache.contains_key(&a));
        assert!(mgr.cache.contains_key(&b));
        assert!(mgr.cache.contains_key(&c));
        assert!(!mgr.last_touched.contains_key(&a));
    }
}
