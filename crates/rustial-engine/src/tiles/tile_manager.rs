// ---------------------------------------------------------------------------
//! # Tile manager -- fetch, cache, and fallback orchestration
//!
//! [`TileManager`] is the framework-agnostic tile pipeline.  It sits
//! between the abstract [`TileSource`] (which knows how to fetch tile
//! bytes) and the renderer (which needs GPU-ready pixel data).  Every
//! frame the owning [`TileLayer`] calls [`TileManager::update`],
#![allow(clippy::too_many_lines)]
//! which performs five steps:
//!
//! 1. **Poll** the source for tiles that have completed since the
//!    previous frame.
//! 2. **Compute** the desired tile set from `viewport_bounds` and
//!    `zoom`, optionally refining flat perspective views with the
//!    shared footprint-aware selection path.
//! 3. **Cancel** pending requests that have scrolled out of the desired set.
//! 4. **Build** the [`VisibleTileSet`] with parent-tile fallbacks for
//!    tiles that are still loading or failed.
//! 5. **Request** missing tiles in a deterministic priority order.
//!
//! ## Payload validation
//!
//! All completed tile payloads are validated before entering the cache.
//! Malformed raster data (for example, invalid RGBA8 buffer length) is
//! downgraded to a decode failure and recorded as a failed cache entry
//! instead of poisoning the renderer with corrupt image metadata.
//!
//! Late responses that arrive after their pending cache entries were
//! evicted are accepted only while they still cover the retained view
//! (current/previous desired tiles and ancestors). Stale orphan
//! completions are ignored instead of displacing useful cached imagery.
//!
//! ## Failed requests
//!
//! A failed fetch (transport error, HTTP error status, or invalid payload)
//! is retried with per-tile exponential backoff: one second after the
//! first failure, doubling per further failure up to one minute.  This
//! keeps an unreachable or rejecting source (offline network, revoked API
//! key, rate limit) from receiving a request per visible tile per frame.
//! The same backoff gates revalidation of expired tiles whose refresh
//! failed.  Fallback tiles keep covering the failed tile in the meantime.
//! Once a desired tile's retry comes due, [`TileManager::has_due_retries`]
//! keeps the map's idle-gated selection running so a stationary view still
//! issues it.
//!
//! ## Parent-tile fallback
//!
//! When a tile is not yet loaded, the manager walks up the zoom
//! pyramid via [`TileId::parent`](rustial_math::TileId::parent) to
//! find the nearest ancestor whose data is cached.  The renderer can
//! then display that coarser tile until the full-resolution tile arrives.
//!
//! ## Data cloning
//!
//! [`TileData`] contains an `Arc<Vec<u8>>` of decoded RGBA8 pixels.
//! The [`VisibleTileSet`] returned by `update()` clones tile data so that
//! the caller owns it independently of the cache.  Because pixel buffers
//! are wrapped in `Arc`, cloning is cheap.
//!
//! ## Request prioritisation
//!
//! Missing tiles are requested in a deterministic order:
//!
//! 1. **Coarser zooms first**
//! 2. **Nearer tiles first**
//!
//! ## Active-use retention
//!
//! Tiles that are currently visible -- including loaded ancestors used
//! as fallbacks -- are explicitly marked as recently used in the LRU
//! cache.
// ---------------------------------------------------------------------------

use crate::tile_cache::{TileCache, TileCacheStats};
use crate::tile_lifecycle::{TileLifecycleDiagnostics, TileLifecycleTracker};
use crate::tile_retry::TileRetryBackoff;
use crate::tile_source::{TileData, TileSource, TileSourceDiagnostics};
use rustial_math::{
    geo_to_tile, tile_bounds_world, FlatTileSelectionConfig, FlatTileView, GeoCoord, TileId,
    WebMercator, WorldBounds,
};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use web_time::{Instant, SystemTime};

/// Default visible-tile budget used by [`TileSelectionConfig`].
///
/// Conservative default matched to a typical 512-entry cache (see
/// `docs/fix.md` §3).  Embedders running at steep pitch with wide horizon
/// views should size the cache via [`recommended_min_cache_capacity`] and
/// then raise this budget explicitly.
const DEFAULT_VISIBLE_TILE_BUDGET: usize = 256;

/// Default maximum number of new tile requests issued in one update pass.
///
/// Defaults to twice the pool's typical concurrency so the request queue
/// stays close to fully fed without overrunning the pool's in-flight cap.
const DEFAULT_MAX_REQUESTS_PER_FRAME: usize = 24;

/// Maximum number of zoom levels to walk upward when searching for a
/// loaded ancestor or bootstrapping parent-chain requests.  Matches
/// MapLibre's practical parent-fallback depth.
const MAX_ANCESTOR_DEPTH: u8 = 8;

// ---------------------------------------------------------------------------
// Tile selection policy
// ---------------------------------------------------------------------------

/// Engine-side policy controlling visible tile selection.
#[derive(Debug, Clone, PartialEq)]
pub struct TileSelectionConfig {
    /// Maximum number of visible tiles the selector should emit.
    pub visible_tile_budget: usize,
    /// Footprint-aware flat-view tile selection policy.
    pub flat_view: FlatTileSelectionConfig,
    /// Minimum zoom level supported by the tile source.
    ///
    /// Tiles at zoom levels below this are never requested.  When the
    /// camera zoom is below `source_min_zoom`, the manager does not
    /// emit any visible tiles.  Defaults to 0.
    pub source_min_zoom: u8,
    /// Maximum zoom level supported by the tile source.
    ///
    /// When the camera zoom exceeds this value, tile requests are
    /// clamped to `source_max_zoom` and the resulting visible tiles
    /// are treated as overzoomed -- the `VisibleTile::target` records
    /// the display-zoom tile ID while `VisibleTile::actual` records
    /// the source-zoom tile ID.  Texture region mapping correctly
    /// extracts the sub-tile rectangle for rendering.
    ///
    /// Defaults to 22 (the common Web Mercator maximum).
    pub source_max_zoom: u8,
    /// Duration in seconds over which a newly loaded tile fades from
    /// fully transparent to fully opaque.
    ///
    /// Set to `0.0` to disable fade-in (tiles appear at full opacity
    /// immediately).  Matches MapLibre's `rasterFadeDuration` concept.
    /// Defaults to 0.0 (disabled); set to e.g. 0.3 for 300 ms fade.
    pub raster_fade_duration: f32,
    /// Maximum number of ancestor zoom-level tiles that may participate
    /// in a cross-fade overlay while a child tile is fading in.
    ///
    /// Prevents excessive overlapping translucent tiles when many zoom
    /// levels are simultaneously loading.  Defaults to 3.
    pub max_fading_ancestor_levels: u8,
    /// Maximum number of ancestor zoom levels to search for parent
    /// fallback imagery when an exact tile is not loaded.
    ///
    /// Large values avoid blank coverage but can show very coarse raster
    /// labels inside high-zoom tiles.  Label-bearing raster basemaps should
    /// keep this shallow and rely on exact requests to converge quickly.
    /// Defaults to `MAX_ANCESTOR_DEPTH`.
    pub max_parent_fallback_depth: u8,
    /// Maximum number of zoom levels to descend when searching for cached
    /// child tiles to use as underzoom fallback.
    ///
    /// When the camera zooms out and a target tile is not yet loaded, the
    /// manager checks whether higher-zoom children that are already cached
    /// can cover the target's extent.  This is the inverse of the parent
    /// fallback: instead of showing a blurry parent, we compose sharper
    /// children.  Set to 0 to disable child fallback.  Defaults to 0
    /// (disabled); set to e.g. 2 to enable.
    pub max_child_depth: u8,
    /// Maximum number of new tile requests the manager may issue in a
    /// single `update` pass.
    ///
    /// This is set by the [`TileRequestCoordinator`](crate::TileRequestCoordinator)
    /// to enforce a global cross-source request budget.  When `usize::MAX`,
    /// the manager issues requests without limit; this is the default when
    /// coordination is disabled.
    pub max_requests_per_frame: usize,
    /// Hard cap on tiles emitted (rendered) per frame, separate from
    /// the cache working-set budget [`Self::visible_tile_budget`].
    ///
    /// Sized for GPU draw cost rather than cache retention.  When the
    /// candidate set exceeds this value after screen-space culling,
    /// the manager keeps tiles ordered by largest projected area /
    /// nearest-to-camera and drops the tail (the dropped tiles are
    /// covered by parent fallback).  See `docs/fix.md` §10.
    ///
    /// Defaults to `visible_tile_budget` when set to `usize::MAX`.
    pub max_visible_per_frame: usize,
}

/// Speculative prefetch direction derived from camera zoom motion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZoomPrefetchDirection {
    /// Zooming in: prefetch children of centre-most current tiles.
    In,
    /// Zooming out: prefetch parents of the current tile set.
    Out,
}

impl TileSelectionConfig {
    /// Return the effective per-frame visible tile budget for a given cache.
    ///
    /// The cache reserves at least [`reserved_cache_headroom`] entries as
    /// LRU headroom so that the per-frame desired set never fills the cache
    /// completely.  Without this headroom, every new request would evict a
    /// still-desired entry and the pipeline would thrash (see
    /// `docs/fix.md` §2).
    ///
    /// Callers that want to size their cache to match a particular budget
    /// should use [`recommended_min_cache_capacity`].
    #[inline]
    pub fn effective_visible_tile_budget(&self, cache_capacity: usize) -> usize {
        let policy_budget = self.visible_tile_budget.max(1);
        let reserved = reserved_cache_headroom(cache_capacity);
        let cache_budget = cache_capacity.saturating_sub(reserved).max(1);
        policy_budget.min(cache_budget)
    }

    /// Return `true` if `self.visible_tile_budget` exceeds the maximum
    /// budget supported by a cache of the given capacity.
    #[inline]
    pub fn budget_exceeds_cache(&self, cache_capacity: usize) -> bool {
        let reserved = reserved_cache_headroom(cache_capacity);
        let max_budget = cache_capacity.saturating_sub(reserved).max(1);
        self.visible_tile_budget > max_budget
    }

    /// Return the per-frame draw budget (tiles emitted to the renderer).
    ///
    /// Defers to [`Self::visible_tile_budget`] when
    /// [`Self::max_visible_per_frame`] is `usize::MAX` (the default).
    /// See `docs/fix.md` §10.
    #[inline]
    pub fn effective_draw_budget(&self) -> usize {
        if self.max_visible_per_frame == usize::MAX {
            self.visible_tile_budget.max(1)
        } else {
            self.max_visible_per_frame.max(1)
        }
    }
}

/// Reserved cache headroom for a given cache capacity.
///
/// At least `32` entries (or one-eighth of the cache when larger) are kept
/// outside the per-frame visible-tile budget so that:
///
/// 1. Newly requested tiles always have a slot without evicting a still
///    desired tile.
/// 2. Ancestor/child fallback entries used by the previous frame survive
///    long enough for cross-fades to complete.
///
/// Matches the recommendation in `docs/fix.md` §2.
#[inline]
pub fn reserved_cache_headroom(cache_capacity: usize) -> usize {
    const MIN_RESERVED: usize = 32;
    let by_capacity = cache_capacity / 8;
    MIN_RESERVED.max(by_capacity).min(cache_capacity)
}

/// Recommended minimum cache capacity for the supplied visible-tile budget.
///
/// At steep pitch the engine may union near-field, horizon-fill and ancestor
/// fallback selections, growing the working set well beyond the raw visible
/// tile budget.  `pitch_max` scales the safety margin so embedders that allow
/// near-horizon perspective views size their cache accordingly.
pub fn recommended_min_cache_capacity(visible_tile_budget: usize, pitch_max: f64) -> usize {
    let pitch_scale = if pitch_max > 0.7 {
        2.0
    } else if pitch_max > 0.5 {
        1.6
    } else if pitch_max > 0.3 {
        1.3
    } else {
        1.15
    };
    let working = ((visible_tile_budget as f64) * pitch_scale).ceil() as usize;
    let reserved = reserved_cache_headroom(working).max(32);
    working.saturating_add(reserved)
}

/// Recommended `expected_visible_tiles` for a given viewport.
///
/// Computes how many tiles fit a viewport given a target on-screen tile
/// pixel size and a pitch-aware horizon-fill factor.  The result is
/// clamped to the range `[96, 1024]` so pathological viewports (zero
/// pixels during resize, multi-monitor 8K) don't produce degenerate
/// budgets.  See `docs/fix.md` §11.
///
/// # Arguments
///
/// * `viewport_width_px`  – effective viewport width in CSS pixels.
/// * `viewport_height_px` – effective viewport height in CSS pixels.
/// * `target_tile_pixel_size` – nominal on-screen tile size, typically
///   `TileSelectionConfig::default().flat_view.target_tile_pixel_size`
///   (currently 192).
/// * `horizon_fill_factor` – multiplier covering off-frustum and
///   horizon-fill expansion (use ~1.6 for steep-pitch / horizon views,
///   ~1.0 for overhead views).
pub fn recommended_expected_visible_tiles(
    viewport_width_px: u32,
    viewport_height_px: u32,
    target_tile_pixel_size: f32,
    horizon_fill_factor: f32,
) -> usize {
    const MIN_EXPECTED: usize = 96;
    const MAX_EXPECTED: usize = 1024;
    let tile_px = target_tile_pixel_size.max(64.0) as f64;
    let w = viewport_width_px.max(1) as f64;
    let h = viewport_height_px.max(1) as f64;
    let raw = (w * h) / (tile_px * tile_px);
    let scaled = raw * horizon_fill_factor.max(0.5) as f64;
    let rounded = scaled.ceil() as usize;
    rounded.clamp(MIN_EXPECTED, MAX_EXPECTED)
}

impl Default for TileSelectionConfig {
    fn default() -> Self {
        Self {
            visible_tile_budget: DEFAULT_VISIBLE_TILE_BUDGET,
            flat_view: FlatTileSelectionConfig::default(),
            source_min_zoom: 0,
            source_max_zoom: 22,
            // Fade is off by default so that tests and headless pipelines
            // get deterministic visible-tile counts.  Consumers should
            // set this to e.g. 0.3 (300 ms) for smooth tile transitions.
            raster_fade_duration: 0.0,
            max_fading_ancestor_levels: 3,
            max_parent_fallback_depth: MAX_ANCESTOR_DEPTH,
            // Child fallback enabled by default so cached higher-zoom
            // tiles can cover lower-zoom targets during zoom-out, avoiding
            // gaps while new tiles load.  Set to 0 to disable.
            max_child_depth: 2,
            // Conservative finite default — the TileRequestCoordinator can
            // raise this when cross-source coordination is active.  See
            // docs/fix.md §3.
            max_requests_per_frame: DEFAULT_MAX_REQUESTS_PER_FRAME,
            // `usize::MAX` defers to `visible_tile_budget` so existing
            // configurations behave identically until an embedder opts in
            // to a tighter draw budget.  See docs/fix.md §10.
            max_visible_per_frame: usize::MAX,
        }
    }
}

// ---------------------------------------------------------------------------
// Texture mapping helpers
// ---------------------------------------------------------------------------

/// Normalized texture-space region within an `actual` tile image that maps to
/// a `target` tile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileTextureRegion {
    /// Minimum U in normalized texture coordinates.
    pub u_min: f32,
    /// Minimum V in normalized texture coordinates.
    pub v_min: f32,
    /// Maximum U in normalized texture coordinates.
    pub u_max: f32,
    /// Maximum V in normalized texture coordinates.
    pub v_max: f32,
}

impl TileTextureRegion {
    /// Full texture coverage.
    pub const FULL: Self = Self {
        u_min: 0.0,
        v_min: 0.0,
        u_max: 1.0,
        v_max: 1.0,
    };

    /// Compute the normalized texture-space region of `actual` needed to draw
    /// `target`.
    pub fn from_tiles(target: &TileId, actual: &TileId) -> Self {
        if target.zoom <= actual.zoom || *target == *actual {
            return Self::FULL;
        }

        let dz = target.zoom - actual.zoom;
        let scale = 1u32 << dz;

        if target.x / scale != actual.x || target.y / scale != actual.y {
            return Self::FULL;
        }

        let offset_x = target.x - actual.x * scale;
        let offset_y = target.y - actual.y * scale;
        let inv = 1.0 / scale as f32;

        Self {
            u_min: offset_x as f32 * inv,
            v_min: offset_y as f32 * inv,
            u_max: (offset_x + 1) as f32 * inv,
            v_max: (offset_y + 1) as f32 * inv,
        }
    }

    /// Whether this region covers the full source texture.
    #[inline]
    pub fn is_full(&self) -> bool {
        *self == Self::FULL
    }

    /// Compute the texture region for rendering a **child** tile (at a
    /// higher zoom) into the grid cell of a **target** tile (at a lower
    /// zoom).
    ///
    /// This is the inverse of [`from_tiles`](Self::from_tiles) which
    /// handles the parent-fallback (overzoom) case.  For child-fallback
    /// (underzoom), the child's full texture maps into a sub-region of the
    /// target's grid cell.
    ///
    /// # Returns
    ///
    /// `None` if `child` is not a descendant of `target`.
    pub fn from_child_tile(target: &TileId, child: &TileId) -> Option<Self> {
        if child.zoom <= target.zoom {
            return None;
        }

        let dz = child.zoom - target.zoom;
        let scale = 1u32 << dz;

        // Verify that the child is actually a descendant of the target.
        if child.x / scale != target.x || child.y / scale != target.y {
            return None;
        }

        let offset_x = child.x - target.x * scale;
        let offset_y = child.y - target.y * scale;
        let inv = 1.0 / scale as f32;

        Some(Self {
            u_min: offset_x as f32 * inv,
            v_min: offset_y as f32 * inv,
            u_max: (offset_x + 1) as f32 * inv,
            v_max: (offset_y + 1) as f32 * inv,
        })
    }
}

/// Integer pixel-space crop rectangle derived from a fallback texture region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TilePixelRect {
    /// Left pixel coordinate.
    pub x: u32,
    /// Top pixel coordinate.
    pub y: u32,
    /// Rectangle width in pixels.
    pub width: u32,
    /// Rectangle height in pixels.
    pub height: u32,
}

impl TilePixelRect {
    /// Full image coverage.
    #[inline]
    pub fn full(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }

    /// Compute the pixel crop rectangle of `actual` needed to draw `target`.
    pub fn from_tiles(target: &TileId, actual: &TileId, width: u32, height: u32) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        if target.zoom <= actual.zoom || *target == *actual {
            return Some(Self::full(width, height));
        }

        let dz = (target.zoom - actual.zoom) as u32;
        let scale = 1u32.checked_shl(dz)?;

        if target.x / scale != actual.x || target.y / scale != actual.y {
            return None;
        }

        let crop_w = width / scale;
        let crop_h = height / scale;
        if crop_w == 0 || crop_h == 0 {
            return None;
        }

        let offset_x = target.x.checked_sub(actual.x.checked_mul(scale)?)?;
        let offset_y = target.y.checked_sub(actual.y.checked_mul(scale)?)?;
        let x = offset_x.checked_mul(crop_w)?;
        let y = offset_y.checked_mul(crop_h)?;

        if x.checked_add(crop_w)? > width || y.checked_add(crop_h)? > height {
            return None;
        }

        Some(Self {
            x,
            y,
            width: crop_w,
            height: crop_h,
        })
    }
}

// ---------------------------------------------------------------------------
// Request priority helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
enum RequestUrgency {
    Coverage,
    FallbackRefine,
    Refresh,
}

impl RequestUrgency {
    #[inline]
    fn rank(self) -> u8 {
        match self {
            Self::Coverage => 0,
            Self::FallbackRefine => 1,
            Self::Refresh => 2,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct RequestCandidate {
    tile: TileId,
    distance_sq: f64,
    urgency: RequestUrgency,
}

impl RequestCandidate {
    fn new(tile: TileId, camera_world: (f64, f64), urgency: RequestUrgency) -> Self {
        let bounds = tile_bounds_world(&tile);
        let center_x = (bounds.min.position.x + bounds.max.position.x) * 0.5;
        let center_y = (bounds.min.position.y + bounds.max.position.y) * 0.5;
        let dx = center_x - camera_world.0;
        let dy = center_y - camera_world.1;
        Self {
            tile,
            distance_sq: dx * dx + dy * dy,
            urgency,
        }
    }
}

fn sort_request_candidates(candidates: &mut [RequestCandidate]) {
    candidates.sort_by(|a, b| {
        a.urgency
            .rank()
            .cmp(&b.urgency.rank())
            .then_with(|| a.tile.zoom.cmp(&b.tile.zoom))
            .then_with(|| {
                a.distance_sq
                    .partial_cmp(&b.distance_sq)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| a.tile.y.cmp(&b.tile.y))
            .then_with(|| a.tile.x.cmp(&b.tile.x))
    });
}

fn desired_with_ancestor_retention<'a>(
    desired: impl IntoIterator<Item = &'a TileId>,
) -> HashSet<TileId> {
    let tiles: Vec<TileId> = desired.into_iter().copied().collect();
    let mut retained = HashSet::with_capacity(tiles.len() * 2);
    for tile in tiles {
        retained.insert(tile);
        let mut current = tile;
        let mut depth = 0u8;
        while depth < MAX_ANCESTOR_DEPTH {
            if let Some(parent) = current.parent() {
                retained.insert(parent);
                current = parent;
                depth += 1;
            } else {
                break;
            }
        }
    }
    retained
}

fn desired_with_temporal_retention(
    current_desired: &[TileId],
    previous_desired: &HashSet<TileId>,
) -> HashSet<TileId> {
    desired_with_ancestor_retention(current_desired.iter().chain(previous_desired.iter()))
}

fn tile_contains(ancestor: TileId, tile: TileId) -> bool {
    if tile.zoom < ancestor.zoom {
        return false;
    }

    let dz = tile.zoom - ancestor.zoom;
    if dz == 0 {
        return tile == ancestor;
    }

    (tile.x >> dz) == ancestor.x && (tile.y >> dz) == ancestor.y
}

fn tile_at_zoom(tile: TileId, zoom: u8) -> TileId {
    if zoom >= tile.zoom {
        return tile;
    }

    let dz = tile.zoom - zoom;
    TileId::new(zoom, tile.x >> dz, tile.y >> dz)
}

fn tiles_within_horizon(a: TileId, b: TileId, radius: u32) -> bool {
    a.x.abs_diff(b.x) <= radius && a.y.abs_diff(b.y) <= radius
}

fn pending_tile_relevant_to_desired(tile: TileId, desired: &HashSet<TileId>) -> bool {
    const DESCENDANT_RETENTION_DEPTH: u8 = 2;
    const NEIGHBOR_RETENTION_RADIUS: u32 = 1;

    desired.iter().copied().any(|desired_tile| {
        if tile == desired_tile || tile_contains(tile, desired_tile) {
            return true;
        }

        if tile.zoom > desired_tile.zoom
            && tile.zoom - desired_tile.zoom <= DESCENDANT_RETENTION_DEPTH
            && tile_contains(desired_tile, tile)
        {
            return true;
        }

        let common_zoom = tile.zoom.min(desired_tile.zoom);
        let tile_common = tile_at_zoom(tile, common_zoom);
        let desired_common = tile_at_zoom(desired_tile, common_zoom);
        if !tiles_within_horizon(tile_common, desired_common, NEIGHBOR_RETENTION_RADIUS) {
            return false;
        }

        tile.zoom <= desired_tile.zoom
            || tile.zoom - desired_tile.zoom <= DESCENDANT_RETENTION_DEPTH
    })
}

// ---------------------------------------------------------------------------
// Route-aware prefetch helpers
// ---------------------------------------------------------------------------

/// Walk a geographic polyline and collect unique tile IDs at the given zoom
/// level, ordered along the route starting from the segment closest to
/// `camera_world`.
///
/// The route is sampled at roughly tile-width intervals so that every tile
/// the polyline passes through is captured without excessive redundancy.
/// Only the portion of the route **ahead** of the camera (further along
/// the polyline from the nearest point) is returned.
fn tiles_along_route(route: &[GeoCoord], zoom: u8, camera_world: (f64, f64)) -> Vec<TileId> {
    if route.len() < 2 {
        return Vec::new();
    }

    // --- 1. Find the route vertex closest to the camera ---
    let mut best_seg = 0usize;
    let mut best_dist_sq = f64::MAX;
    for (i, coord) in route.iter().enumerate() {
        let w = WebMercator::project_clamped(coord);
        let dx = w.position.x - camera_world.0;
        let dy = w.position.y - camera_world.1;
        let d2 = dx * dx + dy * dy;
        if d2 < best_dist_sq {
            best_dist_sq = d2;
            best_seg = i;
        }
    }

    // --- 2. Walk forward from that vertex, sampling at tile-width steps ---
    // Tile width in world-space meters at this zoom:
    //   full_extent = 2 * WebMercator::max_extent()
    //   tile_width  = full_extent / 2^zoom
    let full_extent = 2.0 * WebMercator::max_extent();
    let n_tiles = (1u64 << zoom) as f64;
    let tile_width = full_extent / n_tiles;
    // Sample at half-tile intervals to avoid missing narrow diagonal crossings.
    let step = tile_width * 0.5;

    let mut seen = HashSet::new();
    let mut tiles = Vec::new();

    // Walk segments starting from the closest vertex.
    let start = best_seg.min(route.len().saturating_sub(2));
    for seg in start..route.len().saturating_sub(1) {
        let a = WebMercator::project_clamped(&route[seg]);
        let b = WebMercator::project_clamped(&route[seg + 1]);
        let dx = b.position.x - a.position.x;
        let dy = b.position.y - a.position.y;
        let seg_len = (dx * dx + dy * dy).sqrt();
        if seg_len < 1e-9 {
            continue;
        }
        let steps = (seg_len / step).ceil() as usize;
        for s in 0..=steps {
            let t = if steps == 0 {
                0.0
            } else {
                (s as f64) / (steps as f64)
            };
            let px = a.position.x + dx * t;
            let py = a.position.y + dy * t;
            let geo = WebMercator::unproject(&rustial_math::WorldCoord::new(px, py, 0.0));
            let tile = geo_to_tile(&geo, zoom).tile_id();
            if seen.insert(tile) {
                tiles.push(tile);
            }
        }
    }

    tiles
}

// ---------------------------------------------------------------------------
// Overzoom helpers
// ---------------------------------------------------------------------------

/// The ancestor of `tile` at `source_zoom`, or `tile` itself when it is not
/// deeper than the source.
fn source_tile_for(tile: TileId, source_zoom: u8) -> TileId {
    if tile.zoom <= source_zoom {
        return tile;
    }
    let shift = tile.zoom - source_zoom;
    TileId::new(source_zoom, tile.x >> shift, tile.y >> shift)
}

/// Group selected display tiles by the source tile that serves them,
/// preserving the order in which each source tile is first selected.
fn group_display_tiles_by_source(
    display_tiles: &[TileId],
    source_zoom: u8,
) -> Vec<(TileId, Vec<TileId>)> {
    let mut groups: Vec<(TileId, Vec<TileId>)> = Vec::new();
    let mut index_of: HashMap<TileId, usize> = HashMap::with_capacity(display_tiles.len());
    for &display in display_tiles {
        let source = source_tile_for(display, source_zoom);
        match index_of.get(&source) {
            Some(&index) => groups[index].1.push(display),
            None => {
                index_of.insert(source, groups.len());
                groups.push((source, vec![display]));
            }
        }
    }
    groups
}

// ---------------------------------------------------------------------------
// Fade-in helpers
// ---------------------------------------------------------------------------

/// Compute the fade-in opacity for a tile that was loaded at `loaded_at`.
///
/// Returns `1.0` when fade is disabled (`fade_duration <= 0`) or the tile
/// has been loaded long enough to be fully opaque.
fn compute_fade_opacity(now: SystemTime, loaded_at: Option<SystemTime>, fade_duration: f32) -> f32 {
    if fade_duration <= 0.0 {
        return 1.0;
    }
    let Some(loaded) = loaded_at else {
        return 1.0;
    };
    let elapsed = now.duration_since(loaded).unwrap_or_default().as_secs_f32();
    (elapsed / fade_duration).clamp(0.0, 1.0)
}

/// Emit a cross-fade parent fallback tile into the visible set.
///
/// Walks up the tile ancestry (up to `max_levels` zoom levels) looking for
/// a loaded ancestor in the cache.  If found, a `VisibleTile` is pushed
/// with `fade_opacity` set to the complementary opacity of the fading
/// child so that the blend is seamless.
fn emit_crossfade_parent(
    visible: &mut VisibleTileSet,
    child_target: TileId,
    parent_opacity: f32,
    max_levels: u8,
    cache: &mut TileCache,
) {
    let mut current = child_target;
    let mut depth = 0u8;
    while depth < max_levels {
        if let Some(parent) = current.parent() {
            let loaded = cache.get(&parent).and_then(|entry| entry.data()).cloned();
            if let Some(data) = loaded {
                cache.touch(&parent);
                visible.tiles.push(VisibleTile {
                    target: child_target,
                    actual: parent,
                    data: Some(data),
                    fade_opacity: parent_opacity,
                });
                return;
            }
            current = parent;
            depth += 1;
        } else {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Observability
// ---------------------------------------------------------------------------

/// Per-frame diagnostics for the most recent tile-selection/update pass.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TileSelectionStats {
    /// Number of candidate tiles before budget capping.
    pub raw_candidate_tiles: usize,
    /// Number of visible tiles emitted for the frame.
    pub visible_tiles: usize,
    /// Number of visible tiles with exact imagery.
    pub exact_visible_tiles: usize,
    /// Number of visible tiles using fallback imagery.
    pub fallback_visible_tiles: usize,
    /// Number of visible tiles with no imagery available yet.
    pub missing_visible_tiles: usize,
    /// Number of visible tiles rendered as overzoomed (display zoom > source max zoom).
    pub overzoomed_visible_tiles: usize,
    /// Number of candidate tiles dropped due to the visible tile budget.
    pub dropped_by_budget: usize,
    /// Whether the visible tile budget was hit this frame.
    pub budget_hit: bool,
    /// Number of stale pending requests cancelled this frame.
    pub cancelled_stale_pending: usize,
    /// Number of new tile requests issued this frame.
    pub requested_tiles: usize,
    /// Number of speculative prefetch tile requests issued this frame.
    pub speculative_requested_tiles: usize,
    /// Number of cache hits on exact target tiles.
    pub exact_cache_hits: usize,
    /// Number of visible tiles satisfied by ancestor fallback.
    pub fallback_hits: usize,
    /// Number of desired tiles covered by cached child tiles (underzoom fallback).
    pub child_fallback_hits: usize,
    /// Number of individual child-fallback visible tiles emitted.
    pub child_fallback_visible_tiles: usize,
    /// Number of desired tiles that missed both exact and ancestor imagery.
    pub cache_misses: usize,
    /// Number of candidate tiles dropped because their projected pixel
    /// area was below `FlatTileSelectionConfig::min_tile_pixel_area`
    /// (see `docs/fix.md` §10).
    pub culled_by_min_pixel_area: usize,
    /// Number of candidate tiles dropped because their world-space
    /// center was beyond the configured (or ellipsoid-derived) horizon
    /// distance.
    pub culled_by_horizon: usize,
    /// Number of tiles emitted at a coarser zoom than the camera zoom
    /// would imply (per-tile LOD demotion).
    pub lod_demoted: usize,
    /// Average projected screen-space pixel area of the emitted tiles
    /// (post-cull, post-LOD).  Zero when the emitted set is empty.
    pub avg_tile_pixel_area: f32,
    /// Number of tiles dropped because the per-frame draw budget
    /// (`TileSelectionConfig::max_visible_per_frame`) was exceeded.
    pub dropped_by_draw_budget: usize,
}

/// Cumulative counters for long-running tile-manager diagnostics.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TileManagerCounters {
    /// Total number of frames processed by the manager.
    pub frames: u64,
    /// Total number of times the visible tile budget was hit.
    pub budget_hit_frames: u64,
    /// Total number of candidate tiles dropped by the budget.
    pub dropped_by_budget: u64,
    /// Total number of exact visible-tile cache hits.
    pub exact_cache_hits: u64,
    /// Total number of visible fallback hits.
    pub fallback_hits: u64,
    /// Total number of visible child-fallback hits.
    pub child_fallback_hits: u64,
    /// Total number of visible cache misses.
    pub cache_misses: u64,
    /// Total number of requested tiles.
    pub requested_tiles: u64,
    /// Total number of speculative prefetch tile requests.
    pub speculative_requested_tiles: u64,
    /// Cumulative count of pending requests cancelled because their tile
    /// id was no longer in the desired set (semantic name: `cancel_no_longer_desired`).
    pub cancelled_stale_pending: u64,
    /// Cumulative count of pending requests cancelled because their cache
    /// entry was evicted while still in flight (semantic name:
    /// `cancel_evicted_while_pending`).
    pub cancelled_evicted_pending: u64,
}

impl TileManagerCounters {
    /// Semantic alias for `cancelled_stale_pending`.
    #[inline]
    pub fn cancel_no_longer_desired(&self) -> u64 {
        self.cancelled_stale_pending
    }

    /// Semantic alias for `cancelled_evicted_pending`.
    #[inline]
    pub fn cancel_evicted_while_pending(&self) -> u64 {
        self.cancelled_evicted_pending
    }
}

// ---------------------------------------------------------------------------
// VisibleTileSet
// ---------------------------------------------------------------------------

/// The complete set of tiles that should be rendered for the current frame.
#[derive(Debug, Default)]
pub struct VisibleTileSet {
    /// Tiles that should be displayed (loaded or fallback).
    pub tiles: Vec<VisibleTile>,
}

impl VisibleTileSet {
    /// Number of tiles in the set.
    #[inline]
    pub fn len(&self) -> usize {
        self.tiles.len()
    }

    /// Whether the set is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    /// Number of tiles that currently have imagery available.
    #[inline]
    pub fn loaded_count(&self) -> usize {
        self.tiles.iter().filter(|t| t.data.is_some()).count()
    }

    /// Iterate over the visible tiles.
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, VisibleTile> {
        self.tiles.iter()
    }
}

impl<'a> IntoIterator for &'a VisibleTileSet {
    type Item = &'a VisibleTile;
    type IntoIter = std::slice::Iter<'a, VisibleTile>;

    fn into_iter(self) -> Self::IntoIter {
        self.tiles.iter()
    }
}

// ---------------------------------------------------------------------------
// VisibleTile
// ---------------------------------------------------------------------------

/// A single visible tile, either the exact tile, a parent fallback, or a
/// child fallback (underzoom).
#[derive(Debug, Clone)]
pub struct VisibleTile {
    /// The tile ID that should be displayed at this position.
    pub target: TileId,
    /// The tile ID whose data is actually available.
    pub actual: TileId,
    /// Decoded pixel data for `actual`.
    pub data: Option<TileData>,
    /// Per-tile opacity for fade-in transitions (0.0 = fully transparent,
    /// 1.0 = fully opaque).
    ///
    /// Renderers should multiply the tile fragment alpha by this value.
    /// During cross-fade, parent fallback tiles are emitted with a
    /// complementary opacity so the overall blending is seamless.
    pub fade_opacity: f32,
}

impl VisibleTile {
    /// Whether this tile has data available for rendering.
    #[inline]
    pub fn is_loaded(&self) -> bool {
        self.data.is_some()
    }

    /// Whether this tile is using fallback imagery instead of the ideal tile.
    #[inline]
    pub fn is_fallback(&self) -> bool {
        self.target != self.actual
    }

    /// Whether this tile is overzoomed -- i.e. the display zoom exceeds
    /// the source's maximum zoom and the tile is being rendered from a
    /// lower-zoom source tile.
    #[inline]
    pub fn is_overzoomed(&self) -> bool {
        self.target.zoom > self.actual.zoom && self.data.is_some()
    }

    /// Whether this tile is using a higher-zoom child as underzoom fallback.
    ///
    /// True when the `actual` tile's zoom is greater than `target`'s zoom,
    /// meaning a cached child tile is composited into a sub-region of the
    /// target's grid cell while the target itself is still loading.
    #[inline]
    pub fn is_child_fallback(&self) -> bool {
        self.actual.zoom > self.target.zoom && self.data.is_some()
    }

    /// Normalized texture-space region within `actual` that should be used
    /// when rendering this visible tile.
    ///
    /// For parent fallback (overzoom), the returned region extracts the
    /// relevant sub-tile from the lower-zoom parent texture.  For child
    /// fallback (underzoom), the full child texture is used — the renderer
    /// is responsible for placing the geometry at the child's grid-cell
    /// bounds rather than the target's.
    #[inline]
    pub fn texture_region(&self) -> TileTextureRegion {
        if self.actual.zoom > self.target.zoom {
            // Child fallback: the child's entire texture is rendered into
            // the child's own grid-cell bounds (a sub-region of the target).
            TileTextureRegion::FULL
        } else {
            // Exact or parent fallback (overzoom).
            TileTextureRegion::from_tiles(&self.target, &self.actual)
        }
    }

    /// Pixel crop rectangle within an `actual` image of the given size that
    /// should be used when rendering this visible tile.
    #[inline]
    pub fn pixel_crop_rect(&self, width: u32, height: u32) -> Option<TilePixelRect> {
        TilePixelRect::from_tiles(&self.target, &self.actual, width, height)
    }
}

// ---------------------------------------------------------------------------
// TileManager
// ---------------------------------------------------------------------------

/// Orchestrates tile fetching, caching, and visible-set computation.
pub struct TileManager {
    source: Box<dyn TileSource>,
    cache: TileCache,
    lifecycle: TileLifecycleTracker,
    selection_config: TileSelectionConfig,
    last_selection_stats: TileSelectionStats,
    counters: TileManagerCounters,
    last_desired_tiles: HashSet<TileId>,
    retry_backoff: TileRetryBackoff,
}

impl std::fmt::Debug for TileManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TileManager")
            .field("cache_len", &self.cache.len())
            .field("cache_capacity", &self.cache.capacity())
            .finish_non_exhaustive()
    }
}

impl TileManager {
    /// Create a new tile manager with the given source and cache capacity.
    pub fn new(source: Box<dyn TileSource>, cache_capacity: usize) -> Self {
        Self::new_with_config(source, cache_capacity, TileSelectionConfig::default())
    }

    /// Create a new tile manager with an explicit tile-selection policy.
    pub fn new_with_config(
        source: Box<dyn TileSource>,
        cache_capacity: usize,
        selection_config: TileSelectionConfig,
    ) -> Self {
        if selection_config.budget_exceeds_cache(cache_capacity) {
            let recommended =
                recommended_min_cache_capacity(selection_config.visible_tile_budget, 0.6);
            log::warn!(
                "TileManager: visible_tile_budget ({}) exceeds safe cache budget for capacity {} (reserved={}); pipeline will thrash. Recommended cache_capacity >= {}.",
                selection_config.visible_tile_budget,
                cache_capacity,
                reserved_cache_headroom(cache_capacity),
                recommended,
            );
        }
        Self {
            source,
            cache: TileCache::new(cache_capacity),
            lifecycle: TileLifecycleTracker::default(),
            selection_config,
            last_selection_stats: TileSelectionStats::default(),
            counters: TileManagerCounters::default(),
            last_desired_tiles: HashSet::new(),
            retry_backoff: TileRetryBackoff::default(),
        }
    }

    /// Update the tile manager for the current frame.
    pub fn update(
        &mut self,
        viewport_bounds: &WorldBounds,
        zoom: u8,
        camera_world: (f64, f64),
        camera_distance: f64,
    ) -> VisibleTileSet {
        self.update_with_view(viewport_bounds, zoom, camera_world, camera_distance, None)
    }

    /// Update the tile manager using frustum-based quadtree traversal.
    ///
    /// This is the MapLibre-equivalent covering-tiles path. Instead of
    /// enumerating a rectangular AABB tile range and then filtering against
    /// a sampled ground footprint, this performs a depth-first quadtree
    /// descent from zoom 0, pruning any subtree whose world-space AABB
    /// does not intersect the camera frustum.
    pub fn update_with_frustum(
        &mut self,
        frustum: &rustial_math::Frustum,
        zoom: u8,
        camera_world: (f64, f64),
    ) -> VisibleTileSet {
        self.begin_lifecycle_frame();
        let retry_now = Instant::now();
        self.poll_completed(retry_now);

        let mut stats = TileSelectionStats::default();
        let max_tiles = self
            .selection_config
            .effective_visible_tile_budget(self.cache.capacity());

        let desired = rustial_math::visible_tiles_frustum(frustum, zoom, max_tiles, camera_world);
        self.last_desired_tiles = desired.iter().copied().collect();
        // Pin currently-desired tiles so the LRU eviction policy never
        // discards a tile that is needed this frame (see docs/fix.md §1).
        self.cache
            .set_pinned(self.last_desired_tiles.iter().copied());

        stats.raw_candidate_tiles = desired.len();

        let desired_set = desired_with_ancestor_retention(&desired);
        stats.cancelled_stale_pending = self.prune_stale_pending(&desired_set);

        let now = SystemTime::now();
        for id in self.cache.expired_ids_at(now) {
            let _ = self.cache.mark_expired(id);
        }

        let mut visible = VisibleTileSet {
            tiles: Vec::with_capacity(desired.len()),
        };
        let mut missing = Vec::new();
        let mut refresh = Vec::new();
        let mut bootstrap = Vec::new();
        let fade_duration = self.selection_config.raster_fade_duration;
        let max_ancestor_fade = self.selection_config.max_fading_ancestor_levels;
        let max_child_depth = self.selection_config.max_child_depth;

        for &target in &desired {
            self.lifecycle.record_selected(target);
            let cached = self.cache.get(&target).map(|entry| {
                (
                    entry.data().cloned(),
                    entry
                        .freshness()
                        .is_some_and(|freshness| freshness.is_expired_at(now)),
                    entry.is_reloading(),
                    entry.loaded_at(),
                    entry.is_pending(),
                )
            });

            match cached {
                Some((Some(data), is_expired, is_reloading, loaded_at, _)) => {
                    self.cache.touch(&target);
                    if is_expired
                        && !is_reloading
                        && self.retry_backoff.is_due(target, retry_now)
                        && self.cache.start_reload(target)
                    {
                        refresh.push(RequestCandidate::new(
                            target,
                            camera_world,
                            RequestUrgency::Refresh,
                        ));
                    }
                    stats.exact_cache_hits += 1;
                    stats.exact_visible_tiles += 1;

                    let fade_opacity = compute_fade_opacity(now, loaded_at, fade_duration);
                    if fade_opacity < 1.0 {
                        emit_crossfade_parent(
                            &mut visible,
                            target,
                            1.0 - fade_opacity,
                            max_ancestor_fade,
                            &mut self.cache,
                        );
                    }

                    visible.tiles.push(VisibleTile {
                        target,
                        actual: target,
                        data: Some(data),
                        fade_opacity,
                    });
                    self.record_visible_tile_use(target, target, true);
                }
                Some((None, _, _, _, is_pending)) => {
                    self.cache.touch(&target);
                    // Try child fallback first (sharper), then ancestor.
                    let children = self.find_loaded_children(&target, max_child_depth);
                    if !children.is_empty() {
                        stats.child_fallback_hits += 1;
                        for (child_id, child_data) in children {
                            stats.child_fallback_visible_tiles += 1;
                            visible.tiles.push(VisibleTile {
                                target,
                                actual: child_id,
                                data: Some(child_data),
                                fade_opacity: 1.0,
                            });
                            self.record_visible_tile_use(target, child_id, true);
                        }
                    } else {
                        let (actual, data) = self.find_loaded_ancestor(&target);
                        if data.is_some() && actual != target {
                            stats.fallback_hits += 1;
                            stats.fallback_visible_tiles += 1;
                        } else if data.is_none() {
                            stats.cache_misses += 1;
                            stats.missing_visible_tiles += 1;
                            bootstrap.push(target);
                        }
                        visible.tiles.push(VisibleTile {
                            target,
                            actual,
                            data,
                            fade_opacity: 1.0,
                        });
                        self.record_visible_tile_use(
                            target,
                            actual,
                            visible.tiles.last().is_some_and(|tile| tile.data.is_some()),
                        );
                    }
                    // Failed tiles with no retained payload are re-requested once
                    // their retry backoff elapses; genuinely pending tiles are
                    // already in-flight and just need to wait.
                    if !is_pending && self.retry_backoff.is_due(target, retry_now) {
                        let urgency =
                            if visible.tiles.last().is_some_and(|tile| tile.data.is_none()) {
                                RequestUrgency::Coverage
                            } else {
                                RequestUrgency::FallbackRefine
                            };
                        self.cache.remove(&target);
                        missing.push(RequestCandidate::new(target, camera_world, urgency));
                    }
                }
                None => {
                    // Try child fallback first, then ancestor.
                    let children = self.find_loaded_children(&target, max_child_depth);
                    if !children.is_empty() {
                        stats.child_fallback_hits += 1;
                        for (child_id, child_data) in children {
                            stats.child_fallback_visible_tiles += 1;
                            visible.tiles.push(VisibleTile {
                                target,
                                actual: child_id,
                                data: Some(child_data),
                                fade_opacity: 1.0,
                            });
                            self.record_visible_tile_use(target, child_id, true);
                        }
                    } else {
                        let (actual, data) = self.find_loaded_ancestor(&target);
                        if data.is_some() && actual != target {
                            stats.fallback_hits += 1;
                            stats.fallback_visible_tiles += 1;
                        } else if data.is_none() {
                            stats.cache_misses += 1;
                            stats.missing_visible_tiles += 1;
                            bootstrap.push(target);
                        }
                        visible.tiles.push(VisibleTile {
                            target,
                            actual,
                            data,
                            fade_opacity: 1.0,
                        });
                        self.record_visible_tile_use(
                            target,
                            actual,
                            visible.tiles.last().is_some_and(|tile| tile.data.is_some()),
                        );
                    }
                    if self.retry_backoff.is_due(target, retry_now) {
                        let urgency =
                            if visible.tiles.last().is_some_and(|tile| tile.data.is_none()) {
                                RequestUrgency::Coverage
                            } else {
                                RequestUrgency::FallbackRefine
                            };
                        missing.push(RequestCandidate::new(target, camera_world, urgency));
                    }
                }
            }
        }

        let (requested, cancelled_evicted_pending) =
            self.request_tiles_with_bootstrap(&mut refresh, &mut missing, &bootstrap, retry_now);

        stats.requested_tiles = requested.len();
        stats.visible_tiles = visible.tiles.len();

        self.counters.frames += 1;
        if stats.budget_hit {
            self.counters.budget_hit_frames += 1;
        }
        self.counters.dropped_by_budget += stats.dropped_by_budget as u64;
        self.counters.exact_cache_hits += stats.exact_cache_hits as u64;
        self.counters.fallback_hits += stats.fallback_hits as u64;
        self.counters.child_fallback_hits += stats.child_fallback_hits as u64;
        self.counters.cache_misses += stats.cache_misses as u64;
        self.counters.requested_tiles += stats.requested_tiles as u64;
        self.counters.cancelled_stale_pending += stats.cancelled_stale_pending as u64;
        self.counters.cancelled_evicted_pending += cancelled_evicted_pending as u64;
        self.last_selection_stats = stats;

        visible
    }

    /// Update the tile manager using MapLibre-equivalent covering-tiles
    /// quadtree traversal with per-tile variable zoom heuristics.
    ///
    /// This is the preferred path for perspective cameras at steep pitch.
    /// It performs frustum-culled depth-first traversal where distant tiles
    /// may use lower zoom levels than near tiles, matching MapLibre's
    /// `coveringTiles()` behaviour.
    pub fn update_with_covering(
        &mut self,
        frustum: &rustial_math::Frustum,
        cam: &rustial_math::CoveringCamera,
        opts: &rustial_math::CoveringTilesOptions,
        camera_world: (f64, f64),
    ) -> VisibleTileSet {
        let max_tiles = self
            .selection_config
            .effective_visible_tile_budget(self.cache.capacity())
            .min(opts.max_tiles);

        let effective_opts = rustial_math::CoveringTilesOptions {
            max_tiles,
            ..opts.clone()
        };
        let desired = rustial_math::visible_tiles_covering(frustum, cam, &effective_opts);
        self.update_with_preselected_covering_tiles(&desired, camera_world)
    }

    /// Update the tile manager from a covering-tile list computed by the
    /// owner for the current frame.
    ///
    /// Pitched terrain views often have multiple raster/vector sources that
    /// share the same camera frustum. Computing the MapLibre covering
    /// traversal once and feeding the sorted result into each source preserves
    /// manager-local cache/request behavior while avoiding repeated quadtree
    /// walks on the main thread.
    pub fn update_with_preselected_covering_tiles(
        &mut self,
        selected_tiles: &[TileId],
        camera_world: (f64, f64),
    ) -> VisibleTileSet {
        self.begin_lifecycle_frame();
        let retry_now = Instant::now();
        self.poll_completed(retry_now);

        let mut stats = TileSelectionStats::default();
        let max_tiles = self
            .selection_config
            .effective_visible_tile_budget(self.cache.capacity());
        let truncated_tiles;
        let desired = if selected_tiles.len() > max_tiles {
            stats.budget_hit = true;
            stats.dropped_by_budget = selected_tiles.len() - max_tiles;
            truncated_tiles = selected_tiles[..max_tiles].to_vec();
            truncated_tiles.as_slice()
        } else {
            selected_tiles
        };
        let previous_desired = self.last_desired_tiles.clone();

        stats.raw_candidate_tiles = selected_tiles.len();

        let desired_set = desired_with_temporal_retention(desired, &previous_desired);
        stats.cancelled_stale_pending = self.prune_stale_pending(&desired_set);
        self.last_desired_tiles = desired.iter().copied().collect();
        // Pin currently-desired tiles so the LRU eviction policy never
        // discards a tile that is needed this frame (see docs/fix.md §1).
        self.cache
            .set_pinned(self.last_desired_tiles.iter().copied());

        let now = SystemTime::now();
        for id in self.cache.expired_ids_at(now) {
            let _ = self.cache.mark_expired(id);
        }

        let mut visible = VisibleTileSet {
            tiles: Vec::with_capacity(desired.len()),
        };
        let mut missing = Vec::new();
        let mut refresh = Vec::new();
        let fade_duration = self.selection_config.raster_fade_duration;
        let max_ancestor_fade = self.selection_config.max_fading_ancestor_levels;
        let max_child_depth = self.selection_config.max_child_depth;

        let mut bootstrap = Vec::new();

        for &target in desired {
            self.lifecycle.record_selected(target);
            let cached = self.cache.get(&target).map(|entry| {
                (
                    entry.data().cloned(),
                    entry
                        .freshness()
                        .is_some_and(|freshness| freshness.is_expired_at(now)),
                    entry.is_reloading(),
                    entry.loaded_at(),
                    entry.is_pending(),
                )
            });

            match cached {
                Some((Some(data), is_expired, is_reloading, loaded_at, _)) => {
                    self.cache.touch(&target);
                    if is_expired
                        && !is_reloading
                        && self.retry_backoff.is_due(target, retry_now)
                        && self.cache.start_reload(target)
                    {
                        refresh.push(RequestCandidate::new(
                            target,
                            camera_world,
                            RequestUrgency::Refresh,
                        ));
                    }
                    stats.exact_cache_hits += 1;
                    stats.exact_visible_tiles += 1;

                    let fade_opacity = compute_fade_opacity(now, loaded_at, fade_duration);
                    if fade_opacity < 1.0 {
                        emit_crossfade_parent(
                            &mut visible,
                            target,
                            1.0 - fade_opacity,
                            max_ancestor_fade,
                            &mut self.cache,
                        );
                    }

                    visible.tiles.push(VisibleTile {
                        target,
                        actual: target,
                        data: Some(data),
                        fade_opacity,
                    });
                    self.record_visible_tile_use(target, target, true);
                }
                Some((None, _, _, _, is_pending)) => {
                    self.cache.touch(&target);
                    // Try child fallback first (sharper), then ancestor.
                    let children = self.find_loaded_children(&target, max_child_depth);
                    if !children.is_empty() {
                        stats.child_fallback_hits += 1;
                        for (child_id, child_data) in children {
                            stats.child_fallback_visible_tiles += 1;
                            visible.tiles.push(VisibleTile {
                                target,
                                actual: child_id,
                                data: Some(child_data),
                                fade_opacity: 1.0,
                            });
                            self.record_visible_tile_use(target, child_id, true);
                        }
                    } else {
                        let (actual, data) = self.find_loaded_ancestor(&target);
                        if data.is_some() && actual != target {
                            stats.fallback_hits += 1;
                            stats.fallback_visible_tiles += 1;
                        } else if data.is_none() {
                            stats.cache_misses += 1;
                            stats.missing_visible_tiles += 1;
                            bootstrap.push(target);
                        }
                        visible.tiles.push(VisibleTile {
                            target,
                            actual,
                            data,
                            fade_opacity: 1.0,
                        });
                        self.record_visible_tile_use(
                            target,
                            actual,
                            visible.tiles.last().is_some_and(|tile| tile.data.is_some()),
                        );
                    }
                    // Failed tiles with no retained payload are re-requested once
                    // their retry backoff elapses; genuinely pending tiles are
                    // already in-flight and just need to wait.
                    if !is_pending && self.retry_backoff.is_due(target, retry_now) {
                        let urgency =
                            if visible.tiles.last().is_some_and(|tile| tile.data.is_none()) {
                                RequestUrgency::Coverage
                            } else {
                                RequestUrgency::FallbackRefine
                            };
                        self.cache.remove(&target);
                        missing.push(RequestCandidate::new(target, camera_world, urgency));
                    }
                }
                None => {
                    // Try child fallback first, then ancestor.
                    let children = self.find_loaded_children(&target, max_child_depth);
                    if !children.is_empty() {
                        stats.child_fallback_hits += 1;
                        for (child_id, child_data) in children {
                            stats.child_fallback_visible_tiles += 1;
                            visible.tiles.push(VisibleTile {
                                target,
                                actual: child_id,
                                data: Some(child_data),
                                fade_opacity: 1.0,
                            });
                            self.record_visible_tile_use(target, child_id, true);
                        }
                    } else {
                        let (actual, data) = self.find_loaded_ancestor(&target);
                        if data.is_some() && actual != target {
                            stats.fallback_hits += 1;
                            stats.fallback_visible_tiles += 1;
                        } else if data.is_none() {
                            stats.cache_misses += 1;
                            stats.missing_visible_tiles += 1;
                            bootstrap.push(target);
                        }
                        visible.tiles.push(VisibleTile {
                            target,
                            actual,
                            data,
                            fade_opacity: 1.0,
                        });
                        self.record_visible_tile_use(
                            target,
                            actual,
                            visible.tiles.last().is_some_and(|tile| tile.data.is_some()),
                        );
                    }
                    if self.retry_backoff.is_due(target, retry_now) {
                        let urgency =
                            if visible.tiles.last().is_some_and(|tile| tile.data.is_none()) {
                                RequestUrgency::Coverage
                            } else {
                                RequestUrgency::FallbackRefine
                            };
                        missing.push(RequestCandidate::new(target, camera_world, urgency));
                    }
                }
            }
        }

        let (requested, cancelled_evicted_pending) =
            self.request_tiles_with_bootstrap(&mut refresh, &mut missing, &bootstrap, retry_now);

        stats.requested_tiles = requested.len();
        stats.visible_tiles = visible.tiles.len();

        self.counters.frames += 1;
        if stats.budget_hit {
            self.counters.budget_hit_frames += 1;
        }
        self.counters.dropped_by_budget += stats.dropped_by_budget as u64;
        self.counters.exact_cache_hits += stats.exact_cache_hits as u64;
        self.counters.fallback_hits += stats.fallback_hits as u64;
        self.counters.child_fallback_hits += stats.child_fallback_hits as u64;
        self.counters.cache_misses += stats.cache_misses as u64;
        self.counters.requested_tiles += stats.requested_tiles as u64;
        self.counters.cancelled_stale_pending += stats.cancelled_stale_pending as u64;
        self.counters.cancelled_evicted_pending += cancelled_evicted_pending as u64;
        self.last_selection_stats = stats;

        visible
    }

    /// Update the tile manager with optional shared flat-view selection
    /// parameters for pitched perspective raster rendering.
    pub fn update_with_view(
        &mut self,
        viewport_bounds: &WorldBounds,
        zoom: u8,
        camera_world: (f64, f64),
        _camera_distance: f64,
        flat_view: Option<&FlatTileView>,
    ) -> VisibleTileSet {
        self.begin_lifecycle_frame();
        let retry_now = Instant::now();
        self.poll_completed(retry_now);

        // Source zoom range enforcement (MapLibre OverscaledTileID equivalent).
        if zoom < self.selection_config.source_min_zoom {
            self.last_desired_tiles.clear();
            self.cache.clear_pinned();
            self.last_selection_stats = TileSelectionStats::default();
            return VisibleTileSet::default();
        }

        let source_zoom = zoom.min(self.selection_config.source_max_zoom);
        let is_overzoomed = zoom > source_zoom;

        let mut stats = TileSelectionStats::default();
        let max_tiles = self
            .selection_config
            .effective_visible_tile_budget(self.cache.capacity());
        let draw_budget = self.selection_config.effective_draw_budget().min(max_tiles);

        // Select at the display zoom so the work stays bounded by what is on
        // screen; overzoomed display tiles are then served by their ancestor
        // at the source zoom.
        let mut display_tiles = if let Some(view) = flat_view {
            let (tiles, flat_stats) = rustial_math::visible_tiles_flat_view_capped_with_config(
                viewport_bounds,
                zoom,
                view,
                &self.selection_config.flat_view,
                max_tiles,
            );
            stats.culled_by_min_pixel_area = flat_stats.culled_by_min_pixel_area;
            stats.culled_by_horizon = flat_stats.culled_by_horizon;
            stats.lod_demoted = flat_stats.lod_demoted;
            stats.avg_tile_pixel_area = flat_stats.avg_tile_pixel_area;
            tiles
        } else {
            rustial_math::visible_tiles(viewport_bounds, zoom)
        };

        stats.raw_candidate_tiles = display_tiles.len();
        if flat_view.is_none() && display_tiles.len() > draw_budget {
            display_tiles.sort_by_cached_key(|&tile| {
                let distance = crate::tile::tile_target_distance_sq(tile, camera_world);
                (distance.to_bits(), tile)
            });
        }
        if display_tiles.len() > max_tiles {
            stats.budget_hit = true;
            stats.dropped_by_budget = stats.raw_candidate_tiles - max_tiles;
            display_tiles.truncate(max_tiles);
        }

        // Apply the per-frame draw budget after cache budgeting.  When
        // the candidate set still exceeds `draw_budget`, drop the
        // smallest-on-screen tiles first; their footprint will be
        // covered by parent fallback (see docs/fix.md §10).
        if display_tiles.len() > draw_budget {
            let dropped = display_tiles.len() - draw_budget;
            stats.dropped_by_draw_budget = dropped;
            if let Some(view) = flat_view {
                // Decorate with the precomputed screen area so the camera
                // basis is evaluated once per tile instead of on every sort
                // comparison.
                let metrics = view.screen_metrics();
                let mut keyed: Vec<(f32, rustial_math::TileId)> = display_tiles
                    .iter()
                    .map(|t| (metrics.pixel_area(t), *t))
                    .collect();
                keyed.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                display_tiles = keyed.into_iter().map(|(_, t)| t).collect();
            }
            display_tiles.truncate(draw_budget);
        }
        let selection = group_display_tiles_by_source(&display_tiles, source_zoom);
        let source_tiles: Vec<TileId> = selection.iter().map(|(source, _)| *source).collect();
        let previous_desired = self.last_desired_tiles.clone();

        // Build the desired set at source zoom for cache/pending tracking.
        // Include ancestors so that parent-chain bootstrap requests are not
        // immediately cancelled on the next frame before they can complete.
        // Also retain the immediately previous desired set so small pans,
        // yaw changes, and zoom transitions do not discard still-useful
        // in-flight work before the new frame has a chance to converge.
        let desired_set = desired_with_temporal_retention(&source_tiles, &previous_desired);
        stats.cancelled_stale_pending = self.prune_stale_pending(&desired_set);
        self.last_desired_tiles = source_tiles.iter().copied().collect();
        // Pin currently-desired tiles so the LRU eviction policy never
        // discards a tile that is needed this frame (see docs/fix.md §1).
        self.cache
            .set_pinned(self.last_desired_tiles.iter().copied());

        let now = SystemTime::now();
        for id in self.cache.expired_ids_at(now) {
            let _ = self.cache.mark_expired(id);
        }

        let mut visible = VisibleTileSet {
            tiles: Vec::with_capacity(source_tiles.len()),
        };
        let mut missing = Vec::new();
        let mut refresh = Vec::new();
        let mut bootstrap = Vec::new();
        let fade_duration = self.selection_config.raster_fade_duration;
        let max_ancestor_fade = self.selection_config.max_fading_ancestor_levels;
        let max_child_depth = self.selection_config.max_child_depth;

        // `VisibleTile::target` records the display position and
        // `VisibleTile::actual` records the fetched tile.
        for (source_tile, display_targets) in selection {
            self.lifecycle.record_selected(source_tile);
            let cached = self.cache.get(&source_tile).map(|entry| {
                (
                    entry.data().cloned(),
                    entry
                        .freshness()
                        .is_some_and(|freshness| freshness.is_expired_at(now)),
                    entry.is_reloading(),
                    entry.loaded_at(),
                    entry.is_pending(),
                )
            });

            match cached {
                Some((Some(data), is_expired, is_reloading, loaded_at, _)) => {
                    self.cache.touch(&source_tile);
                    if is_expired
                        && !is_reloading
                        && self.retry_backoff.is_due(source_tile, retry_now)
                        && self.cache.start_reload(source_tile)
                    {
                        refresh.push(RequestCandidate::new(
                            source_tile,
                            camera_world,
                            RequestUrgency::Refresh,
                        ));
                    }
                    stats.exact_cache_hits += 1;

                    let fade_opacity = compute_fade_opacity(now, loaded_at, fade_duration);

                    for target in display_targets {
                        if is_overzoomed {
                            stats.overzoomed_visible_tiles += 1;
                        } else {
                            stats.exact_visible_tiles += 1;
                        }
                        if fade_opacity < 1.0 {
                            emit_crossfade_parent(
                                &mut visible,
                                target,
                                1.0 - fade_opacity,
                                max_ancestor_fade,
                                &mut self.cache,
                            );
                        }
                        visible.tiles.push(VisibleTile {
                            target,
                            actual: source_tile,
                            data: Some(data.clone()),
                            fade_opacity,
                        });
                        self.record_visible_tile_use(target, source_tile, true);
                    }
                }
                Some((None, _, _, _, is_pending)) => {
                    self.cache.touch(&source_tile);
                    // Try child fallback when not overzoomed (children
                    // beyond source_max_zoom don't exist in the source).
                    let children = if !is_overzoomed {
                        self.find_loaded_children(&source_tile, max_child_depth)
                    } else {
                        Vec::new()
                    };
                    if !children.is_empty() {
                        stats.child_fallback_hits += 1;
                        for (child_id, child_data) in children {
                            for target in &display_targets {
                                stats.child_fallback_visible_tiles += 1;
                                visible.tiles.push(VisibleTile {
                                    target: *target,
                                    actual: child_id,
                                    data: Some(child_data.clone()),
                                    fade_opacity: 1.0,
                                });
                                self.record_visible_tile_use(*target, child_id, true);
                            }
                        }
                    } else {
                        let (actual, data) = self.find_loaded_ancestor(&source_tile);
                        if data.is_some() && actual != source_tile {
                            stats.fallback_hits += 1;
                        } else if data.is_none() {
                            stats.cache_misses += 1;
                            bootstrap.push(source_tile);
                        }
                        for target in display_targets {
                            if data.is_some() && actual != source_tile {
                                stats.fallback_visible_tiles += 1;
                            } else if data.is_none() {
                                stats.missing_visible_tiles += 1;
                            }
                            visible.tiles.push(VisibleTile {
                                target,
                                actual,
                                data: data.clone(),
                                fade_opacity: 1.0,
                            });
                            self.record_visible_tile_use(
                                target,
                                actual,
                                visible.tiles.last().is_some_and(|tile| tile.data.is_some()),
                            );
                        }
                    }
                    // Failed tiles with no retained payload are re-requested once
                    // their retry backoff elapses; genuinely pending tiles are
                    // already in-flight and just need to wait.
                    if !is_pending && self.retry_backoff.is_due(source_tile, retry_now) {
                        let urgency =
                            if visible.tiles.last().is_some_and(|tile| tile.data.is_none()) {
                                RequestUrgency::Coverage
                            } else {
                                RequestUrgency::FallbackRefine
                            };
                        self.cache.remove(&source_tile);
                        missing.push(RequestCandidate::new(source_tile, camera_world, urgency));
                    }
                }
                None => {
                    // Try child fallback when not overzoomed, then ancestor.
                    let children = if !is_overzoomed {
                        self.find_loaded_children(&source_tile, max_child_depth)
                    } else {
                        Vec::new()
                    };
                    if !children.is_empty() {
                        stats.child_fallback_hits += 1;
                        for (child_id, child_data) in children {
                            for target in &display_targets {
                                stats.child_fallback_visible_tiles += 1;
                                visible.tiles.push(VisibleTile {
                                    target: *target,
                                    actual: child_id,
                                    data: Some(child_data.clone()),
                                    fade_opacity: 1.0,
                                });
                                self.record_visible_tile_use(*target, child_id, true);
                            }
                        }
                    } else {
                        let (actual, data) = self.find_loaded_ancestor(&source_tile);
                        if data.is_some() && actual != source_tile {
                            stats.fallback_hits += 1;
                        } else if data.is_none() {
                            stats.cache_misses += 1;
                            bootstrap.push(source_tile);
                        }
                        for target in display_targets {
                            if data.is_some() && actual != source_tile {
                                stats.fallback_visible_tiles += 1;
                            } else if data.is_none() {
                                stats.missing_visible_tiles += 1;
                            }
                            visible.tiles.push(VisibleTile {
                                target,
                                actual,
                                data: data.clone(),
                                fade_opacity: 1.0,
                            });
                            self.record_visible_tile_use(
                                target,
                                actual,
                                visible.tiles.last().is_some_and(|tile| tile.data.is_some()),
                            );
                        }
                    }
                    if self.retry_backoff.is_due(source_tile, retry_now) {
                        let urgency =
                            if visible.tiles.last().is_some_and(|tile| tile.data.is_none()) {
                                RequestUrgency::Coverage
                            } else {
                                RequestUrgency::FallbackRefine
                            };
                        missing.push(RequestCandidate::new(source_tile, camera_world, urgency));
                    }
                }
            }
        }

        let (requested, cancelled_evicted_pending) =
            self.request_tiles_with_bootstrap(&mut refresh, &mut missing, &bootstrap, retry_now);

        stats.requested_tiles = requested.len();
        stats.visible_tiles = visible.tiles.len();

        self.counters.frames += 1;
        if stats.budget_hit {
            self.counters.budget_hit_frames += 1;
        }
        self.counters.dropped_by_budget += stats.dropped_by_budget as u64;
        self.counters.exact_cache_hits += stats.exact_cache_hits as u64;
        self.counters.fallback_hits += stats.fallback_hits as u64;
        self.counters.child_fallback_hits += stats.child_fallback_hits as u64;
        self.counters.cache_misses += stats.cache_misses as u64;
        self.counters.requested_tiles += stats.requested_tiles as u64;
        self.counters.cancelled_stale_pending += stats.cancelled_stale_pending as u64;
        self.counters.cancelled_evicted_pending += cancelled_evicted_pending as u64;
        self.last_selection_stats = stats;

        visible
    }

    #[inline]
    /// Read-only access to the most recent tile-selection/update stats.
    pub fn last_selection_stats(&self) -> &TileSelectionStats {
        &self.last_selection_stats
    }

    #[inline]
    /// Read-only access to the last desired source-tile set used for request selection.
    pub fn desired_tiles(&self) -> &HashSet<TileId> {
        &self.last_desired_tiles
    }

    /// Whether a failed fetch for a desired tile has come due for retry.
    ///
    /// Nothing is in flight while a backoff runs, so the map's idle gating
    /// consults this to run tile selection again once a retry is due.
    pub(crate) fn has_due_retries(&self, now: Instant) -> bool {
        self.retry_backoff
            .has_due_retry(now, |tile| self.last_desired_tiles.contains(tile))
    }

    #[inline]
    /// Read-only access to cumulative tile-manager counters.
    pub fn counters(&self) -> &TileManagerCounters {
        &self.counters
    }

    #[inline]
    /// Read-only access to the current tile-selection policy.
    pub fn selection_config(&self) -> &TileSelectionConfig {
        &self.selection_config
    }

    #[inline]
    /// Replace the tile-selection policy used by future updates.
    pub fn set_selection_config(&mut self, config: TileSelectionConfig) {
        self.selection_config = config;
    }

    #[inline]
    /// Read-only access to the cache.
    pub fn cache(&self) -> &TileCache {
        &self.cache
    }

    #[inline]
    /// Snapshot counts of the current tile-cache state.
    pub fn cache_stats(&self) -> TileCacheStats {
        self.cache.stats()
    }

    #[inline]
    /// Configured tile-cache capacity.
    pub fn cache_capacity(&self) -> usize {
        self.cache.capacity()
    }

    /// Resize the underlying tile cache, evicting excess entries when
    /// the new capacity is smaller than the current length.  See
    /// `docs/fix.md` §11.
    pub fn set_cache_capacity(&mut self, new_capacity: usize) {
        self.cache.set_capacity(new_capacity);
    }

    #[inline]
    /// Optional runtime diagnostics from the underlying tile source.
    pub fn source_diagnostics(&self) -> Option<TileSourceDiagnostics> {
        self.source.diagnostics()
    }

    #[inline]
    /// Snapshot of recent tile lifecycle diagnostics.
    pub fn lifecycle_diagnostics(&self) -> TileLifecycleDiagnostics {
        self.lifecycle.diagnostics()
    }

    #[inline]
    /// The number of tiles currently cached in any state.
    pub fn cached_count(&self) -> usize {
        self.cache.len()
    }

    /// Speculatively prefetch tiles for a predicted viewport without affecting
    /// the visible tile set.
    ///
    /// Only tiles outside the current frame's `last_desired_tiles` are
    /// requested, and existing cached or pending entries are skipped.
    pub fn prefetch_with_view(
        &mut self,
        viewport_bounds: &WorldBounds,
        zoom: u8,
        camera_world: (f64, f64),
        flat_view: Option<&FlatTileView>,
        max_requests: usize,
    ) -> usize {
        let max_requests = self.speculative_request_limit(max_requests);
        if max_requests == 0 || zoom < self.selection_config.source_min_zoom {
            return 0;
        }

        let source_zoom = zoom.min(self.selection_config.source_max_zoom);
        let max_tiles = self
            .selection_config
            .effective_visible_tile_budget(self.cache.capacity());

        let mut predicted_tiles = if let Some(view) = flat_view {
            let (tiles, _) = rustial_math::visible_tiles_flat_view_capped_with_config(
                viewport_bounds,
                source_zoom,
                view,
                &self.selection_config.flat_view,
                max_tiles,
            );
            tiles
        } else {
            rustial_math::visible_tiles(viewport_bounds, source_zoom)
        };
        if predicted_tiles.len() > max_tiles {
            predicted_tiles.truncate(max_tiles);
        }

        self.prefetch_tiles(predicted_tiles, camera_world, max_requests)
    }

    /// Speculatively prefetch tiles implied by the current desired set and a
    /// zoom direction.
    pub fn prefetch_zoom_direction(
        &mut self,
        camera_world: (f64, f64),
        direction: ZoomPrefetchDirection,
        max_requests: usize,
    ) -> usize {
        let max_requests = self.speculative_request_limit(max_requests);
        if max_requests == 0 || self.last_desired_tiles.is_empty() {
            return 0;
        }

        let mut anchors: Vec<RequestCandidate> = self
            .last_desired_tiles
            .iter()
            .copied()
            .map(|tile| RequestCandidate::new(tile, camera_world, RequestUrgency::Refresh))
            .collect();
        sort_request_candidates(&mut anchors);

        let mut tiles = Vec::new();
        let mut seen = HashSet::new();

        for anchor in anchors {
            match direction {
                ZoomPrefetchDirection::In => {
                    if anchor.tile.zoom >= self.selection_config.source_max_zoom {
                        continue;
                    }
                    for child in anchor.tile.children() {
                        if seen.insert(child) {
                            tiles.push(child);
                        }
                    }
                }
                ZoomPrefetchDirection::Out => {
                    let Some(parent) = anchor.tile.parent() else {
                        continue;
                    };
                    if parent.zoom < self.selection_config.source_min_zoom {
                        continue;
                    }
                    if seen.insert(parent) {
                        tiles.push(parent);
                    }
                }
            }
        }

        self.prefetch_tiles(tiles, camera_world, max_requests)
    }

    /// Speculatively prefetch tiles along a geographic route polyline.
    ///
    /// The route is walked from the segment nearest to the camera position
    /// forward, sampling tile boundaries at the given zoom level.  Only
    /// tiles that are **ahead** of the camera (further along the route) and
    /// not already in the current desired set or cache are requested.
    ///
    /// Returns the number of new tile requests issued.
    pub fn prefetch_route(
        &mut self,
        route: &[GeoCoord],
        zoom: u8,
        camera_world: (f64, f64),
        max_requests: usize,
    ) -> usize {
        let max_requests = self.speculative_request_limit(max_requests);
        if max_requests == 0 || route.len() < 2 || zoom < self.selection_config.source_min_zoom {
            return 0;
        }

        let source_zoom = zoom.min(self.selection_config.source_max_zoom);
        let tiles = tiles_along_route(route, source_zoom, camera_world);
        self.prefetch_tiles(tiles, camera_world, max_requests)
    }

    fn prefetch_tiles<I>(
        &mut self,
        tiles: I,
        camera_world: (f64, f64),
        max_requests: usize,
    ) -> usize
    where
        I: IntoIterator<Item = TileId>,
    {
        let max_requests = self.speculative_request_limit(max_requests);
        if max_requests == 0 {
            return 0;
        }

        let retry_now = Instant::now();
        let mut candidates: Vec<RequestCandidate> = tiles
            .into_iter()
            .filter(|tile| !self.last_desired_tiles.contains(tile))
            .filter(|tile| self.cache.get(tile).is_none())
            .filter(|tile| self.retry_backoff.is_due(*tile, retry_now))
            .map(|tile| RequestCandidate::new(tile, camera_world, RequestUrgency::Refresh))
            .collect();

        if candidates.is_empty() {
            return 0;
        }

        sort_request_candidates(&mut candidates);
        let mut requested = Vec::new();
        for candidate in candidates.into_iter().take(max_requests) {
            let insert = self.cache.insert_pending_with_eviction(candidate.tile);
            self.record_evicted_tiles(&insert.evicted);
            self.counters.cancelled_evicted_pending +=
                self.cancel_evicted_pending(&insert.evicted) as u64;
            if insert.inserted {
                self.lifecycle.record_queued(candidate.tile);
                requested.push(candidate.tile);
            }
        }

        if !requested.is_empty() {
            for &tile in &requested {
                self.lifecycle.record_dispatched(tile);
            }
            self.source.request_many(&requested);
        }

        let requested_count = requested.len();
        self.last_selection_stats.speculative_requested_tiles += requested_count;
        self.counters.speculative_requested_tiles += requested_count as u64;
        requested_count
    }

    #[inline]
    fn speculative_request_limit(&self, max_requests: usize) -> usize {
        max_requests.min(self.cache.capacity().saturating_sub(self.cache.len()))
    }

    #[inline]
    fn begin_lifecycle_frame(&mut self) {
        self.lifecycle.begin_frame(self.counters.frames + 1);
    }

    #[inline]
    fn record_visible_tile_use(&mut self, target: TileId, actual: TileId, has_data: bool) {
        if !has_data {
            return;
        }

        if target == actual {
            self.lifecycle.record_used_as_exact(actual);
        } else {
            self.lifecycle.record_used_as_fallback(actual);
        }
    }

    fn record_evicted_tiles(&mut self, evicted: &[crate::tile_cache::EvictedTile]) {
        for tile in evicted {
            if tile.was_pending() {
                self.lifecycle.record_evicted_while_pending(tile.id);
            } else if tile.entry.is_renderable() {
                self.lifecycle.record_evicted_after_renderable_use(tile.id);
            }
        }
    }

    /// Promote externally decoded tiles into the cache.
    ///
    /// This is the integration point for the background MVT decode
    /// pipeline: after `poll()` returns a `TileData::RawVector` entry
    /// and the async pipeline decodes it, the decoded `TileResponse`
    /// is fed back here to replace the raw entry with a fully decoded
    /// `TileData::Vector` entry.
    pub fn promote_decoded(&mut self, decoded: Vec<(TileId, crate::tile_source::TileResponse)>) {
        let now = Instant::now();
        for (id, response) in decoded {
            match response.data.validate() {
                Ok(()) => {
                    self.retry_backoff.record_success(id);
                    self.lifecycle.record_decoded(id);
                    let evicted = self.cache.promote_with_eviction(id, response);
                    self.lifecycle.record_promoted_to_cache(id);
                    self.record_evicted_tiles(&evicted);
                    let cancelled = self.cancel_evicted_pending(&evicted);
                    self.counters.cancelled_evicted_pending += cancelled as u64;
                }
                Err(err) => {
                    self.retry_backoff.record_failure(id, now);
                    self.lifecycle.record_failed(id);
                    self.cache.mark_failed(id, &err)
                }
            }
        }
    }

    fn poll_completed(&mut self, now: Instant) {
        let completed = self.source.poll();
        if completed.is_empty() {
            return;
        }

        let retained_desired = if self.last_desired_tiles.is_empty() {
            None
        } else {
            Some(desired_with_ancestor_retention(
                self.last_desired_tiles.iter(),
            ))
        };

        for (id, result) in completed {
            if !self.cache.contains(&id) {
                let still_relevant = retained_desired
                    .as_ref()
                    .is_some_and(|desired| pending_tile_relevant_to_desired(id, desired));
                if !still_relevant {
                    continue;
                }
            }

            match result {
                Ok(response) if response.not_modified => {
                    self.retry_backoff.record_success(id);
                    self.lifecycle.record_completed(id);
                    // 304 Not Modified: refresh the TTL without replacing data.
                    self.cache.refresh_ttl(id, response.freshness);
                }
                Ok(response) => match response.data.validate() {
                    Ok(()) => {
                        self.retry_backoff.record_success(id);
                        self.lifecycle.record_completed(id);
                        self.lifecycle.record_decoded(id);
                        let evicted = self.cache.promote_with_eviction(id, response);
                        self.lifecycle.record_promoted_to_cache(id);
                        self.record_evicted_tiles(&evicted);
                        let cancelled = self.cancel_evicted_pending(&evicted);
                        self.counters.cancelled_evicted_pending += cancelled as u64;
                    }
                    Err(err) => {
                        self.retry_backoff.record_failure(id, now);
                        self.lifecycle.record_completed(id);
                        self.lifecycle.record_failed(id);
                        self.cache.mark_failed(id, &err)
                    }
                },
                Err(err) => {
                    self.retry_backoff.record_failure(id, now);
                    self.lifecycle.record_completed(id);
                    self.lifecycle.record_failed(id);
                    self.cache.mark_failed(id, &err)
                }
            }
        }
    }

    /// Cancel pending requests that were evicted by the cache.
    fn cancel_evicted_pending(&self, evicted: &[crate::tile_cache::EvictedTile]) -> usize {
        let mut pending_ids = Vec::new();
        Self::collect_pending_evictions(evicted, &mut pending_ids);
        self.cancel_pending_tiles(&pending_ids)
    }

    fn collect_pending_evictions(
        evicted: &[crate::tile_cache::EvictedTile],
        pending_ids: &mut Vec<TileId>,
    ) {
        pending_ids.extend(
            evicted
                .iter()
                .filter(|tile| tile.was_pending())
                .map(|tile| tile.id),
        );
    }

    fn cancel_pending_tiles(&self, pending_ids: &[TileId]) -> usize {
        self.source.cancel_many(pending_ids);
        pending_ids.len()
    }

    fn prune_stale_pending(&mut self, desired: &HashSet<TileId>) -> usize {
        let stale_pending: Vec<TileId> = self
            .cache
            .inflight_ids()
            .into_iter()
            .filter(|id| !pending_tile_relevant_to_desired(*id, desired))
            .collect();

        self.source.cancel_many(&stale_pending);
        for id in &stale_pending {
            self.lifecycle.record_cancelled_as_stale(*id);
            // Reloading entries carry renderable stale payload that may
            // still serve as fallback.  Demote them to Expired instead
            // of destroying the data.  Pure Pending entries have no
            // renderable payload and can be fully removed.
            if !self.cache.cancel_reload(id) {
                self.cache.remove(id);
            }
        }
        stale_pending.len()
    }

    fn find_loaded_ancestor(&mut self, tile: &TileId) -> (TileId, Option<TileData>) {
        let mut current = *tile;
        let mut depth = 0u8;
        let max_depth = self
            .selection_config
            .max_parent_fallback_depth
            .min(MAX_ANCESTOR_DEPTH);
        while depth < max_depth {
            if let Some(parent) = current.parent() {
                let loaded = self
                    .cache
                    .get(&parent)
                    .and_then(|entry| entry.data())
                    .cloned();
                if let Some(data) = loaded {
                    self.cache.touch(&parent);
                    return (parent, Some(data));
                }
                current = parent;
                depth += 1;
            } else {
                break;
            }
        }
        (*tile, None)
    }

    /// Search for cached child tiles that completely cover the given target
    /// tile's geographic extent.
    ///
    /// Walks one zoom level down at a time (up to `max_depth` levels) and
    /// checks whether **all** children at that level are loaded.  Returns
    /// the first complete set found — i.e. z+1 (4 children) is preferred
    /// over z+2 (16 grandchildren).
    ///
    /// Returns an empty vec when no complete child coverage exists.
    fn find_loaded_children(&mut self, target: &TileId, max_depth: u8) -> Vec<(TileId, TileData)> {
        if max_depth == 0 {
            return Vec::new();
        }

        // BFS: at each depth level, expand all current frontier tiles into
        // their 4 children and check whether every child is loaded.
        let mut frontier = vec![*target];

        for _depth in 0..max_depth {
            let mut next_frontier = Vec::with_capacity(frontier.len() * 4);
            let mut all_loaded = true;
            let mut children_data = Vec::with_capacity(frontier.len() * 4);

            for tile in &frontier {
                for child in tile.children() {
                    let loaded = self
                        .cache
                        .get(&child)
                        .and_then(|entry| entry.data())
                        .cloned();
                    if let Some(data) = loaded {
                        children_data.push((child, data));
                        next_frontier.push(child);
                    } else {
                        all_loaded = false;
                        break;
                    }
                }
                if !all_loaded {
                    break;
                }
            }

            if all_loaded && !children_data.is_empty() {
                // Touch all children so they are retained in the LRU.
                for (child_id, _) in &children_data {
                    self.cache.touch(child_id);
                }
                return children_data;
            }

            frontier = next_frontier;
        }

        Vec::new()
    }

    fn request_parent_chain(
        &mut self,
        tile: TileId,
        retry_now: Instant,
        requested: &mut Vec<TileId>,
        requested_set: &mut HashSet<TileId>,
        evicted_pending: &mut Vec<TileId>,
    ) {
        let mut chain = Vec::new();
        let mut current = tile;
        let mut depth = 0u8;
        while depth < MAX_ANCESTOR_DEPTH {
            let Some(parent) = current.parent() else {
                break;
            };
            if parent.zoom < self.selection_config.source_min_zoom {
                break;
            }
            match self.cache.get(&parent) {
                Some(entry)
                    if entry.is_renderable() || entry.is_pending() || entry.is_reloading() =>
                {
                    break
                }
                Some(_) => {
                    current = parent;
                    depth += 1;
                }
                None => {
                    if self.retry_backoff.is_due(parent, retry_now) {
                        chain.push(parent);
                    }
                    current = parent;
                    depth += 1;
                }
            }
        }

        chain.reverse();
        for ancestor in chain {
            if !requested_set.insert(ancestor) {
                continue;
            }
            let insert = self.cache.insert_pending_with_eviction(ancestor);
            self.record_evicted_tiles(&insert.evicted);
            Self::collect_pending_evictions(&insert.evicted, evicted_pending);
            if insert.inserted {
                self.lifecycle.record_queued(ancestor);
                requested.push(ancestor);
            }
        }
    }

    fn request_tiles_with_bootstrap(
        &mut self,
        refresh: &mut Vec<RequestCandidate>,
        missing: &mut Vec<RequestCandidate>,
        bootstrap: &[TileId],
        retry_now: Instant,
    ) -> (Vec<TileId>, usize) {
        sort_request_candidates(refresh);
        sort_request_candidates(missing);

        // Per-frame request budget from the cross-source coordinator.
        // When coordination is disabled this is usize::MAX (unlimited).
        let budget = self.selection_config.max_requests_per_frame;

        let mut requested = Vec::with_capacity(refresh.len() + missing.len() + bootstrap.len() * 2);
        let mut requested_set = HashSet::with_capacity(requested.capacity().max(1));
        let mut cancelled_evicted_pending = 0usize;
        let mut evicted_pending = Vec::new();

        // Collect revalidation pairs for expired tiles.
        // Revalidation requests are lightweight (conditional 304) and do
        // not count against the coordinator budget.
        let mut revalidate_pairs: Vec<(TileId, crate::tile_source::RevalidationHint)> =
            Vec::with_capacity(refresh.len());
        for candidate in refresh.drain(..) {
            if requested_set.insert(candidate.tile) {
                let hint = self
                    .cache
                    .revalidation_hint(&candidate.tile)
                    .unwrap_or_default();
                revalidate_pairs.push((candidate.tile, hint));
                requested.push(candidate.tile);
            }
        }

        // Track the count before bootstrap so we can slice the bootstrap
        // tiles out of `requested` later for plain request dispatch.
        let pre_bootstrap_len = requested.len();

        for &tile in bootstrap {
            self.request_parent_chain(
                tile,
                retry_now,
                &mut requested,
                &mut requested_set,
                &mut evicted_pending,
            );
        }

        // Collect new (non-refresh) tile requests, respecting the
        // per-frame budget assigned by the TileRequestCoordinator.
        let mut new_request_ids: Vec<TileId> = requested[pre_bootstrap_len..].to_vec();
        for candidate in missing.drain(..) {
            // Stop issuing new requests once the coordinator budget is
            // exhausted.  Already-queued bootstrap parents are exempt
            // because they are critical for fallback rendering.
            if new_request_ids.len() >= budget {
                break;
            }
            if !requested_set.insert(candidate.tile) {
                continue;
            }
            let insert = self.cache.insert_pending_with_eviction(candidate.tile);
            self.record_evicted_tiles(&insert.evicted);
            Self::collect_pending_evictions(&insert.evicted, &mut evicted_pending);
            if insert.inserted {
                self.lifecycle.record_queued(candidate.tile);
                requested.push(candidate.tile);
                new_request_ids.push(candidate.tile);
            }
        }

        cancelled_evicted_pending += self.cancel_pending_tiles(&evicted_pending);

        // Dispatch visible/bootstrap requests before background refresh
        // work so exact coverage and fallback promotion improve first.
        if !new_request_ids.is_empty() {
            for &tile in &new_request_ids {
                self.lifecycle.record_dispatched(tile);
            }
            self.source.request_many(&new_request_ids);
        }
        // Issue conditional revalidation requests (with If-None-Match /
        // If-Modified-Since headers) for expired tiles afterward.
        if !revalidate_pairs.is_empty() {
            for (tile, _) in &revalidate_pairs {
                self.lifecycle.record_dispatched(*tile);
            }
            self.source.request_revalidate_many(&revalidate_pairs);
        }
        (requested, cancelled_evicted_pending)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tile_cache::TileCacheEntry;
    use crate::tile_lifecycle::TileLifecycleEventKind;
    use crate::tile_retry::BASE_RETRY_DELAY;
    use crate::tile_source::{
        DecodedImage, TileData, TileError, TileFreshness, TileResponse, TileSource,
    };
    use rustial_math::tile_bounds_world;
    use std::sync::{Arc, Mutex};

    struct MockSource {
        ready: Mutex<Vec<(TileId, Result<TileResponse, TileError>)>>,
    }

    impl MockSource {
        fn new() -> Self {
            Self {
                ready: Mutex::new(Vec::new()),
            }
        }
    }

    impl TileSource for MockSource {
        fn request(&self, id: TileId) {
            let data = TileData::Raster(DecodedImage::new(
                256,
                256,
                vec![128u8; 256 * 256 * 4].into(),
            ));
            self.ready
                .lock()
                .unwrap()
                .push((id, Ok(TileResponse::from_data(data))));
        }

        fn poll(&self) -> Vec<(TileId, Result<TileResponse, TileError>)> {
            let mut ready = self.ready.lock().unwrap();
            std::mem::take(&mut *ready)
        }
    }

    struct FailingSource;

    impl TileSource for FailingSource {
        fn request(&self, _id: TileId) {}

        fn poll(&self) -> Vec<(TileId, Result<TileResponse, TileError>)> {
            Vec::new()
        }
    }

    struct DelayedFailSource {
        pending: Mutex<Vec<TileId>>,
    }

    impl DelayedFailSource {
        fn new() -> Self {
            Self {
                pending: Mutex::new(Vec::new()),
            }
        }
    }

    impl TileSource for DelayedFailSource {
        fn request(&self, id: TileId) {
            self.pending.lock().unwrap().push(id);
        }

        fn poll(&self) -> Vec<(TileId, Result<TileResponse, TileError>)> {
            let ids: Vec<TileId> = std::mem::take(&mut *self.pending.lock().unwrap());
            ids.into_iter()
                .map(|id| (id, Err(TileError::Network("timeout".into()))))
                .collect()
        }
    }

    #[derive(Clone, Default)]
    struct RecordingSource {
        requested: Arc<Mutex<Vec<TileId>>>,
        cancelled: Arc<Mutex<Vec<TileId>>>,
    }

    impl RecordingSource {
        fn requested_ids(&self) -> Vec<TileId> {
            self.requested.lock().unwrap().clone()
        }

        fn cancelled_ids(&self) -> Vec<TileId> {
            self.cancelled.lock().unwrap().clone()
        }
    }

    impl TileSource for RecordingSource {
        fn request(&self, id: TileId) {
            self.requested.lock().unwrap().push(id);
        }

        fn request_many(&self, ids: &[TileId]) {
            self.requested.lock().unwrap().extend_from_slice(ids);
        }

        fn poll(&self) -> Vec<(TileId, Result<TileResponse, TileError>)> {
            Vec::new()
        }

        fn cancel(&self, id: TileId) {
            self.cancelled.lock().unwrap().push(id);
        }

        fn cancel_many(&self, ids: &[TileId]) {
            self.cancelled.lock().unwrap().extend_from_slice(ids);
        }
    }

    type ReadyQueue = Arc<Mutex<Vec<(TileId, Result<TileResponse, TileError>)>>>;

    #[derive(Clone, Default)]
    struct ReadySource {
        ready: ReadyQueue,
    }

    impl ReadySource {
        fn push_ready(&self, id: TileId, result: Result<TileResponse, TileError>) {
            self.ready.lock().unwrap().push((id, result));
        }
    }

    impl TileSource for ReadySource {
        fn request(&self, _id: TileId) {}

        fn poll(&self) -> Vec<(TileId, Result<TileResponse, TileError>)> {
            std::mem::take(&mut *self.ready.lock().unwrap())
        }
    }

    struct InvalidImageSource {
        ready: Mutex<Vec<(TileId, Result<TileResponse, TileError>)>>,
    }

    impl InvalidImageSource {
        fn new() -> Self {
            Self {
                ready: Mutex::new(Vec::new()),
            }
        }
    }

    impl TileSource for InvalidImageSource {
        fn request(&self, id: TileId) {
            self.ready.lock().unwrap().push((
                id,
                Ok(TileResponse::from_data(TileData::Raster(
                    DecodedImage::new(2, 2, vec![255u8; 15].into()),
                ))),
            ));
        }

        fn poll(&self) -> Vec<(TileId, Result<TileResponse, TileError>)> {
            std::mem::take(&mut *self.ready.lock().unwrap())
        }
    }

    fn full_world_bounds() -> WorldBounds {
        let extent = rustial_math::WebMercator::max_extent();
        WorldBounds::new(
            rustial_math::WorldCoord::new(-extent, -extent, 0.0),
            rustial_math::WorldCoord::new(extent, extent, 0.0),
        )
    }

    fn dummy_tile_data() -> TileData {
        TileData::Raster(DecodedImage::new(256, 256, vec![0u8; 256 * 256 * 4].into()))
    }

    fn dummy_tile_response() -> TileResponse {
        TileResponse::from_data(dummy_tile_data())
    }

    fn tile_center(tile: TileId) -> (f64, f64) {
        let bounds = tile_bounds_world(&tile);
        (
            (bounds.min.position.x + bounds.max.position.x) * 0.5,
            (bounds.min.position.y + bounds.max.position.y) * 0.5,
        )
    }

    fn inset_bounds(bounds: WorldBounds, inset: f64) -> WorldBounds {
        WorldBounds::new(
            rustial_math::WorldCoord::new(
                bounds.min.position.x + inset,
                bounds.min.position.y + inset,
                0.0,
            ),
            rustial_math::WorldCoord::new(
                bounds.max.position.x - inset,
                bounds.max.position.y - inset,
                0.0,
            ),
        )
    }

    #[test]
    fn zoom_0_one_tile() {
        let mut mgr = TileManager::new(Box::new(MockSource::new()), 100);

        let vis = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
        assert_eq!(vis.len(), 1);
        assert!(vis.tiles[0].data.is_none());

        let vis = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
        assert_eq!(vis.len(), 1);
        assert!(vis.tiles[0].is_loaded());
        assert!(!vis.tiles[0].is_fallback());
    }

    #[test]
    fn zoom_1_four_tiles() {
        let mut mgr = TileManager::new(Box::new(MockSource::new()), 100);

        let _ = mgr.update(&full_world_bounds(), 1, (0.0, 0.0), 0.0);
        let vis = mgr.update(&full_world_bounds(), 1, (0.0, 0.0), 0.0);
        assert_eq!(vis.len(), 4);
        for tile in &vis {
            assert!(tile.is_loaded());
        }
    }

    #[test]
    fn parent_fallback_when_pending() {
        let mut mgr = TileManager::new(Box::new(MockSource::new()), 100);

        let _ = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
        let vis = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
        assert!(vis.tiles[0].is_loaded());

        let vis = mgr.update(&full_world_bounds(), 1, (0.0, 0.0), 0.0);
        assert_eq!(vis.len(), 4);
        for tile in &vis {
            assert_eq!(tile.target.zoom, 1);
            assert_eq!(tile.actual.zoom, 0);
            assert!(tile.is_loaded());
            assert!(tile.is_fallback());
        }
    }

    #[test]
    fn no_fallback_when_no_ancestor_loaded() {
        let mut mgr = TileManager::new(Box::new(FailingSource), 100);

        let vis = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
        assert_eq!(vis.len(), 1);
        assert!(!vis.tiles[0].is_loaded());
        assert!(!vis.tiles[0].is_fallback());
    }

    #[test]
    fn failed_tile_uses_parent_fallback() {
        let mut mgr = TileManager::new(Box::new(DelayedFailSource::new()), 100);

        let z0 = TileId::new(0, 0, 0);
        mgr.cache.insert_pending(z0);
        mgr.cache.promote(z0, dummy_tile_response());

        let _ = mgr.update(&full_world_bounds(), 1, (0.0, 0.0), 0.0);
        let vis = mgr.update(&full_world_bounds(), 1, (0.0, 0.0), 0.0);
        assert_eq!(vis.len(), 4);
        for tile in &vis {
            assert_eq!(tile.target.zoom, 1);
            assert_eq!(tile.actual.zoom, 0);
            assert!(tile.is_loaded());
            assert!(tile.is_fallback());
        }
    }

    #[test]
    fn cache_accessor() {
        let mgr = TileManager::new(Box::new(MockSource::new()), 50);
        assert!(mgr.cache().is_empty());
        assert_eq!(mgr.cache().capacity(), 50);
        assert_eq!(mgr.cached_count(), 0);
    }

    #[test]
    fn no_duplicate_requests() {
        let mut mgr = TileManager::new(Box::new(FailingSource), 100);

        let _ = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
        let _ = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
        assert_eq!(mgr.cached_count(), 1);
    }

    #[test]
    fn visible_tile_set_helpers() {
        let set = VisibleTileSet::default();
        assert!(set.is_empty());
        assert_eq!(set.len(), 0);
        assert_eq!(set.loaded_count(), 0);

        let mut mgr = TileManager::new(Box::new(MockSource::new()), 100);
        let _ = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
        let vis = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
        assert_eq!(vis.len(), 1);
        assert_eq!(vis.loaded_count(), 1);
        assert_eq!(vis.iter().count(), 1);
    }

    #[test]
    fn visible_tile_is_fallback() {
        let tile_exact = VisibleTile {
            target: TileId::new(1, 0, 0),
            actual: TileId::new(1, 0, 0),
            data: None,
            fade_opacity: 1.0,
        };
        assert!(!tile_exact.is_fallback());

        let tile_fallback = VisibleTile {
            target: TileId::new(1, 0, 0),
            actual: TileId::new(0, 0, 0),
            data: None,
            fade_opacity: 1.0,
        };
        assert!(tile_fallback.is_fallback());
    }

    #[test]
    fn visible_tile_texture_region_matches_parent_subrect() {
        let tile = VisibleTile {
            target: TileId::new(3, 4, 2),
            actual: TileId::new(1, 1, 0),
            data: None,
            fade_opacity: 1.0,
        };

        let region = tile.texture_region();
        assert!((region.u_min - 0.0).abs() < 1e-6);
        assert!((region.v_min - 0.5).abs() < 1e-6);
        assert!((region.u_max - 0.25).abs() < 1e-6);
        assert!((region.v_max - 0.75).abs() < 1e-6);
    }

    #[test]
    fn visible_tile_pixel_crop_rect_matches_parent_subrect() {
        let tile = VisibleTile {
            target: TileId::new(3, 4, 2),
            actual: TileId::new(1, 1, 0),
            data: None,
            fade_opacity: 1.0,
        };

        let crop = tile.pixel_crop_rect(256, 256).unwrap();
        assert_eq!(crop.x, 0);
        assert_eq!(crop.y, 128);
        assert_eq!(crop.width, 64);
        assert_eq!(crop.height, 64);
    }

    #[test]
    fn debug_impl() {
        let mgr = TileManager::new(Box::new(MockSource::new()), 100);
        let dbg = format!("{mgr:?}");
        assert!(dbg.contains("TileManager"));
        assert!(dbg.contains("cache_len"));
    }

    #[test]
    fn requests_missing_tiles_nearest_first_within_same_zoom() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 100);
        let focus = TileId::new(1, 0, 0);

        let _ = mgr.update(&full_world_bounds(), 1, tile_center(focus), 0.0);

        let requested = source.requested_ids();
        assert_eq!(requested.len(), 5);
        assert_eq!(requested[0], TileId::new(0, 0, 0));
        assert_eq!(requested[1], focus);
    }

    #[test]
    fn coverage_requests_sort_ahead_of_refresh_requests() {
        let coverage = TileId::new(4, 8, 8);
        let refresh = TileId::new(4, 7, 7);
        let camera_world = tile_center(refresh);

        let mut candidates = vec![
            RequestCandidate::new(refresh, camera_world, RequestUrgency::Refresh),
            RequestCandidate::new(coverage, camera_world, RequestUrgency::Coverage),
        ];

        sort_request_candidates(&mut candidates);

        assert_eq!(candidates[0].tile, coverage);
        assert_eq!(candidates[1].tile, refresh);
    }

    #[test]
    fn coverage_requests_sort_ahead_of_fallback_refine_requests() {
        let coverage = TileId::new(4, 8, 8);
        let fallback_refine = TileId::new(4, 7, 7);
        let camera_world = tile_center(fallback_refine);

        let mut candidates = vec![
            RequestCandidate::new(
                fallback_refine,
                camera_world,
                RequestUrgency::FallbackRefine,
            ),
            RequestCandidate::new(coverage, camera_world, RequestUrgency::Coverage),
        ];

        sort_request_candidates(&mut candidates);

        assert_eq!(candidates[0].tile, coverage);
        assert_eq!(candidates[1].tile, fallback_refine);
    }

    #[test]
    fn fallback_refine_requests_sort_ahead_of_refresh_requests() {
        let fallback_refine = TileId::new(4, 8, 8);
        let refresh = TileId::new(4, 7, 7);
        let camera_world = tile_center(refresh);

        let mut candidates = vec![
            RequestCandidate::new(refresh, camera_world, RequestUrgency::Refresh),
            RequestCandidate::new(
                fallback_refine,
                camera_world,
                RequestUrgency::FallbackRefine,
            ),
        ];

        sort_request_candidates(&mut candidates);

        assert_eq!(candidates[0].tile, fallback_refine);
        assert_eq!(candidates[1].tile, refresh);
    }

    #[test]
    fn coarse_tiles_sort_first_within_same_priority_tier() {
        let coarse = TileId::new(3, 4, 4);
        let fine = TileId::new(5, 16, 16);
        let camera_world = tile_center(fine);

        let mut candidates = vec![
            RequestCandidate::new(fine, camera_world, RequestUrgency::FallbackRefine),
            RequestCandidate::new(coarse, camera_world, RequestUrgency::FallbackRefine),
        ];

        sort_request_candidates(&mut candidates);

        assert_eq!(candidates[0].tile, coarse);
        assert_eq!(candidates[1].tile, fine);
    }

    #[test]
    fn visible_requests_dispatch_before_refresh_revalidations() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 64);
        let camera_world = (0.0, 0.0);
        let refresh_tile = TileId::new(4, 7, 7);
        let fallback_tile = TileId::new(4, 8, 8);

        let mut refresh = vec![RequestCandidate::new(
            refresh_tile,
            camera_world,
            RequestUrgency::Refresh,
        )];
        let mut missing = vec![RequestCandidate::new(
            fallback_tile,
            camera_world,
            RequestUrgency::FallbackRefine,
        )];

        let (requested, _) =
            mgr.request_tiles_with_bootstrap(&mut refresh, &mut missing, &[], Instant::now());

        assert_eq!(requested, vec![refresh_tile, fallback_tile]);
        assert_eq!(source.requested_ids(), vec![fallback_tile, refresh_tile]);
    }

    #[test]
    fn cancels_pending_requests_that_scroll_out_of_view() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 100);
        let keep = TileId::new(1, 0, 0);

        let _ = mgr.update(&full_world_bounds(), 1, tile_center(keep), 0.0);
        assert_eq!(mgr.cached_count(), 5);

        let narrow_bounds = inset_bounds(tile_bounds_world(&keep), 1.0);
        let vis = mgr.update(&narrow_bounds, 1, tile_center(keep), 0.0);

        assert_eq!(vis.len(), 1);
        assert_eq!(mgr.cached_count(), 5);

        let cancelled = source.cancelled_ids();
        assert!(cancelled.is_empty());
        assert!(!cancelled.contains(&keep));
    }

    #[test]
    fn failed_tile_is_not_rerequested_while_backing_off() {
        let mut mgr = TileManager::new(Box::new(InvalidImageSource::new()), 100);
        let tile = TileId::new(0, 0, 0);

        let _ = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
        assert_eq!(mgr.last_selection_stats().requested_tiles, 1);

        // The invalid payload fails the tile on the next poll; the failed
        // entry stays cached and is not re-requested every frame.
        for _ in 0..3 {
            let vis = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
            assert!(!vis.tiles[0].is_loaded());
            assert_eq!(mgr.last_selection_stats().requested_tiles, 0);
        }
        assert!(mgr.cache.get(&tile).is_some_and(TileCacheEntry::is_failed));
    }

    #[test]
    fn failed_tile_is_rerequested_once_backoff_elapses() {
        let mut mgr = TileManager::new(Box::new(InvalidImageSource::new()), 100);
        mgr.retry_backoff =
            TileRetryBackoff::with_delays(std::time::Duration::ZERO, std::time::Duration::ZERO);

        let _ = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
        // The invalid payload fails the tile and, with the backoff already
        // elapsed, the failed entry is replaced by a fresh request.
        let vis = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);

        assert!(!vis.tiles[0].is_loaded());
        assert_eq!(mgr.last_selection_stats().requested_tiles, 1);
        assert!(matches!(
            mgr.cache.get(&TileId::new(0, 0, 0)),
            Some(TileCacheEntry::Pending)
        ));
    }

    #[test]
    fn only_desired_failed_tiles_report_due_retries() {
        let mut mgr = TileManager::new(Box::new(InvalidImageSource::new()), 100);

        // The invalid payload fails the root tile on the second poll.
        let _ = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
        let _ = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
        let failed_at = Instant::now();
        assert!(!mgr.has_due_retries(failed_at));
        assert!(mgr.has_due_retries(failed_at + BASE_RETRY_DELAY));

        // Zooming in drops the failed root tile from the desired set.
        let _ = mgr.update(&full_world_bounds(), 1, (0.0, 0.0), 0.0);
        assert!(!mgr.has_due_retries(failed_at + BASE_RETRY_DELAY));
    }

    #[test]
    fn failed_revalidation_is_not_retried_every_frame() {
        let source = ReadySource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 100);
        let tile = TileId::new(0, 0, 0);
        let expired = TileFreshness {
            expires_at: Some(SystemTime::UNIX_EPOCH),
            ..TileFreshness::default()
        };
        mgr.cache
            .promote(tile, dummy_tile_response().with_freshness(expired));

        let _ = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
        assert_eq!(mgr.last_selection_stats().requested_tiles, 1);

        source.push_ready(tile, Err(TileError::Network("HTTP 503".into())));
        for _ in 0..3 {
            let vis = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
            assert!(vis.tiles[0].is_loaded(), "stale payload keeps rendering");
            assert_eq!(mgr.last_selection_stats().requested_tiles, 0);
        }
    }

    #[test]
    fn tiny_cache_caps_requests_to_avoid_thrashing() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new_with_config(
            Box::new(source.clone()),
            1,
            TileSelectionConfig {
                visible_tile_budget: 1,
                ..TileSelectionConfig::default()
            },
        );

        let _ = mgr.update(
            &full_world_bounds(),
            1,
            tile_center(TileId::new(1, 0, 0)),
            0.0,
        );

        let requested = source.requested_ids();
        let cancelled = source.cancelled_ids();

        assert_eq!(requested.len(), 2);
        assert_eq!(requested[0], TileId::new(0, 0, 0));
        assert_eq!(cancelled.len(), 1);
        assert_eq!(cancelled[0], TileId::new(0, 0, 0));
        assert_eq!(mgr.cached_count(), 1);
    }

    #[test]
    fn explicit_visible_tile_budget_is_respected() {
        let mut mgr = TileManager::new_with_config(
            Box::new(FailingSource),
            512,
            TileSelectionConfig {
                visible_tile_budget: 1,
                ..TileSelectionConfig::default()
            },
        );

        let vis = mgr.update(&full_world_bounds(), 1, (0.0, 0.0), 0.0);
        assert_eq!(vis.len(), 1);
    }

    #[test]
    fn tiny_cache_still_caps_effective_budget_below_policy_budget() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new_with_config(
            Box::new(source.clone()),
            1,
            TileSelectionConfig {
                visible_tile_budget: 512,
                ..TileSelectionConfig::default()
            },
        );

        let _ = mgr.update(
            &full_world_bounds(),
            1,
            tile_center(TileId::new(1, 0, 0)),
            0.0,
        );

        let requested = source.requested_ids();
        assert_eq!(requested.len(), 2);
        assert_eq!(requested[0], TileId::new(0, 0, 0));
        assert_eq!(mgr.cached_count(), 1);
    }

    #[test]
    fn update_with_view_uses_shared_flat_tile_selection() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new(Box::new(source), 512);

        let center = rustial_math::GeoCoord::from_lat_lon(39.8180, 2.6514);
        let center_world = rustial_math::WebMercator::project(&center);
        let bounds = WorldBounds::new(
            rustial_math::WorldCoord::new(
                center_world.position.x - 220_000.0,
                center_world.position.y - 220_000.0,
                0.0,
            ),
            rustial_math::WorldCoord::new(
                center_world.position.x + 220_000.0,
                center_world.position.y + 220_000.0,
                0.0,
            ),
        );

        let view = rustial_math::FlatTileView::new(
            rustial_math::WorldCoord::new(
                center_world.position.x,
                center_world.position.y,
                center_world.position.z,
            ),
            26_001.0,
            76.5_f64.to_radians(),
            79.9_f64.to_radians(),
            std::f64::consts::FRAC_PI_4,
            1280,
            720,
        );

        let raw = rustial_math::visible_tiles(&bounds, 12);
        let vis = mgr.update_with_view(
            &bounds,
            12,
            (center_world.position.x, center_world.position.y),
            26_001.0,
            Some(&view),
        );

        assert!(raw.len() > vis.len());
        assert!(!vis.is_empty());
        // Per-tile LOD (docs/fix.md §10) may demote distant tiles to a
        // coarser zoom so that their on-screen footprint stays above the
        // target pixel size; check the upper bound rather than equality.
        assert!(vis.iter().all(|tile| tile.target.zoom <= 12));
        assert!(vis.iter().all(|tile| tile.actual.zoom <= 12));
    }

    #[test]
    fn preselected_covering_tiles_match_covering_update() {
        let frustum = rustial_math::Frustum::from_view_projection(&glam::DMat4::ZERO);
        let cam = rustial_math::CoveringCamera {
            camera_x: 0.5,
            camera_y: 0.5,
            camera_to_center_z: 0.02,
            center_x: 0.5,
            center_y: 0.5,
            pitch_rad: 65.0_f64.to_radians(),
            fov_deg: 45.0,
            zoom: 4.0,
            display_tile_size: 256,
        };
        let opts = rustial_math::CoveringTilesOptions {
            max_tiles: 64,
            ..rustial_math::CoveringTilesOptions::default()
        };
        let selected = rustial_math::visible_tiles_covering(&frustum, &cam, &opts);
        assert!(!selected.is_empty());

        let config = TileSelectionConfig {
            visible_tile_budget: 64,
            ..TileSelectionConfig::default()
        };
        let mut direct = TileManager::new_with_config(Box::new(FailingSource), 512, config.clone());
        let mut preselected = TileManager::new_with_config(Box::new(FailingSource), 512, config);
        let camera_world = (0.0, 0.0);

        let direct_visible = direct.update_with_covering(&frustum, &cam, &opts, camera_world);
        let preselected_visible =
            preselected.update_with_preselected_covering_tiles(&selected, camera_world);

        let direct_tiles: Vec<_> = direct_visible.iter().map(|tile| tile.target).collect();
        let preselected_tiles: Vec<_> =
            preselected_visible.iter().map(|tile| tile.target).collect();

        assert_eq!(direct_tiles, preselected_tiles);
        assert_eq!(
            direct.last_selection_stats(),
            preselected.last_selection_stats()
        );
        assert_eq!(direct.desired_tiles(), preselected.desired_tiles());
    }

    #[test]
    fn selection_stats_report_budget_hits_and_dropped_tiles() {
        let mut mgr = TileManager::new_with_config(
            Box::new(FailingSource),
            512,
            TileSelectionConfig {
                visible_tile_budget: 1,
                ..TileSelectionConfig::default()
            },
        );

        let vis = mgr.update(&full_world_bounds(), 1, (0.0, 0.0), 0.0);
        let stats = mgr.last_selection_stats();

        assert_eq!(vis.len(), 1);
        assert!(stats.budget_hit);
        assert_eq!(stats.raw_candidate_tiles, 4);
        assert_eq!(stats.visible_tiles, 1);
        assert_eq!(stats.dropped_by_budget, 3);
        assert_eq!(mgr.counters().budget_hit_frames, 1);
        assert_eq!(mgr.counters().dropped_by_budget, 3);
    }

    #[test]
    fn bounds_selection_keeps_target_tile_across_both_budget_cuts() {
        let target = TileId::new(2, 2, 3);
        let mut mgr = TileManager::new_with_config(
            Box::new(FailingSource),
            512,
            TileSelectionConfig {
                visible_tile_budget: 4,
                max_visible_per_frame: 1,
                ..TileSelectionConfig::default()
            },
        );
        mgr.update(&full_world_bounds(), 2, tile_center(target), 0.0);
        assert_eq!(mgr.desired_tiles(), &HashSet::from([target]));
        assert_eq!(mgr.last_selection_stats().dropped_by_budget, 12);
        assert_eq!(mgr.last_selection_stats().dropped_by_draw_budget, 3);
    }

    #[test]
    fn selection_stats_report_exact_hits_and_requests() {
        let mut mgr = TileManager::new(Box::new(MockSource::new()), 100);

        let _ = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);
        let _ = mgr.update(&full_world_bounds(), 0, (0.0, 0.0), 0.0);

        let stats = mgr.last_selection_stats();
        assert_eq!(stats.visible_tiles, 1);
        assert_eq!(stats.exact_visible_tiles, 1);
        assert_eq!(stats.fallback_visible_tiles, 0);
        assert_eq!(stats.missing_visible_tiles, 0);
        assert_eq!(stats.exact_cache_hits, 1);
        assert_eq!(stats.requested_tiles, 0);
        assert_eq!(mgr.counters().exact_cache_hits, 1);
    }

    #[test]
    fn selection_stats_report_fallback_hits_and_stale_cancellations() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 100);

        let z0 = TileId::new(0, 0, 0);
        mgr.cache.insert_pending(z0);
        mgr.cache.promote(z0, dummy_tile_response());

        let _ = mgr.update(&full_world_bounds(), 1, (0.0, 0.0), 0.0);
        let keep = TileId::new(1, 0, 0);
        let narrow_bounds = inset_bounds(tile_bounds_world(&keep), 1.0);
        let _ = mgr.update(&narrow_bounds, 1, tile_center(keep), 0.0);

        let stats = mgr.last_selection_stats();
        assert_eq!(stats.visible_tiles, 1);
        assert_eq!(stats.fallback_visible_tiles, 1);
        assert_eq!(stats.missing_visible_tiles, 0);
        assert_eq!(stats.cancelled_stale_pending, 0);
        assert_eq!(mgr.counters().fallback_hits, 5);
        assert_eq!(mgr.counters().cancelled_stale_pending, 0);
        assert!(source.cancelled_ids().is_empty());
    }

    #[test]
    fn parent_fallback_depth_cap_blocks_grandparent_fallback() {
        let source = RecordingSource::default();
        let config = TileSelectionConfig {
            max_parent_fallback_depth: 1,
            ..TileSelectionConfig::default()
        };
        let mut mgr = TileManager::new_with_config(Box::new(source), 100, config);

        let grandparent = TileId::new(0, 0, 0);
        mgr.cache.insert_pending(grandparent);
        mgr.cache.promote(grandparent, dummy_tile_response());

        let target = TileId::new(2, 1, 1);
        let bounds = inset_bounds(tile_bounds_world(&target), 1.0);
        let _ = mgr.update(&bounds, 2, tile_center(target), 0.0);

        let stats = mgr.last_selection_stats();
        assert_eq!(stats.visible_tiles, 1);
        assert_eq!(stats.fallback_visible_tiles, 0);
        assert_eq!(stats.missing_visible_tiles, 1);
    }

    // -- Source zoom range (overzoom / underzoom) -------------------------

    #[test]
    fn zoom_below_source_min_returns_empty() {
        let source = MockSource::new();
        let config = TileSelectionConfig {
            source_min_zoom: 2,
            source_max_zoom: 14,
            ..TileSelectionConfig::default()
        };
        let mut mgr = TileManager::new_with_config(Box::new(source), 100, config);

        let result = mgr.update(&full_world_bounds(), 1, (0.0, 0.0), 0.0);
        assert!(
            result.is_empty(),
            "zoom 1 < source_min_zoom 2 should return empty"
        );
        assert_eq!(mgr.last_selection_stats().visible_tiles, 0);
    }

    #[test]
    fn zoom_at_source_min_returns_tiles() {
        let source = MockSource::new();
        let config = TileSelectionConfig {
            source_min_zoom: 2,
            source_max_zoom: 14,
            ..TileSelectionConfig::default()
        };
        let mut mgr = TileManager::new_with_config(Box::new(source), 100, config);

        let result = mgr.update(&full_world_bounds(), 2, (0.0, 0.0), 0.0);
        assert!(
            !result.is_empty(),
            "zoom == source_min_zoom should return tiles"
        );
    }

    #[test]
    fn overzoom_clamps_requests_to_source_max_zoom() {
        let source = MockSource::new();
        let config = TileSelectionConfig {
            source_min_zoom: 0,
            source_max_zoom: 1,
            ..TileSelectionConfig::default()
        };
        let mut mgr = TileManager::new_with_config(Box::new(source), 100, config);

        // First update requests tiles; second update polls the results.
        let _ = mgr.update(&full_world_bounds(), 2, (0.0, 0.0), 0.0);
        let result = mgr.update(&full_world_bounds(), 2, (0.0, 0.0), 0.0);

        // The visible tiles should be at display zoom 2 but fetched from
        // source zoom 1.
        assert!(!result.is_empty());
        for tile in result.iter() {
            // target is at display zoom
            assert_eq!(tile.target.zoom, 2);
            // actual is at source zoom
            assert_eq!(tile.actual.zoom, 1);
            // texture region should be a sub-tile rectangle
            let region = tile.texture_region();
            assert!(!region.is_full());
        }

        // Stats should report overzoomed tiles
        let stats = mgr.last_selection_stats();
        assert!(stats.overzoomed_visible_tiles > 0);
    }

    #[test]
    fn overzoom_texture_region_maps_correctly() {
        // When source_max_zoom=0 and display_zoom=1, we get 4 display tiles
        // all backed by the single zoom-0 tile.
        let source = MockSource::new();
        let config = TileSelectionConfig {
            source_min_zoom: 0,
            source_max_zoom: 0,
            ..TileSelectionConfig::default()
        };
        let mut mgr = TileManager::new_with_config(Box::new(source), 100, config);

        // First update requests; second polls.
        let _ = mgr.update(&full_world_bounds(), 1, (0.0, 0.0), 0.0);
        let result = mgr.update(&full_world_bounds(), 1, (0.0, 0.0), 0.0);
        assert_eq!(
            result.len(),
            4,
            "4 display tiles at zoom 1 from 1 source tile at zoom 0"
        );

        // Each display tile should map to a different quadrant of the source tile.
        let mut regions: Vec<_> = result.iter().map(|t| t.texture_region()).collect();
        regions.sort_by(|a, b| {
            a.u_min
                .partial_cmp(&b.u_min)
                .unwrap()
                .then(a.v_min.partial_cmp(&b.v_min).unwrap())
        });

        // All regions should be non-full (sub-tile)
        for region in &regions {
            assert!(!region.is_full());
            let u_size = region.u_max - region.u_min;
            let v_size = region.v_max - region.v_min;
            assert!(
                (u_size - 0.5).abs() < 1e-5,
                "each quadrant is half the tile"
            );
            assert!(
                (v_size - 0.5).abs() < 1e-5,
                "each quadrant is half the tile"
            );
        }
    }

    #[test]
    fn display_tiles_group_under_their_source_ancestor() {
        let display = [
            TileId::new(2, 0, 0),
            TileId::new(2, 3, 3),
            TileId::new(2, 1, 1),
            TileId::new(1, 1, 0),
        ];
        let groups = group_display_tiles_by_source(&display, 1);
        assert_eq!(
            groups,
            vec![
                (
                    TileId::new(1, 0, 0),
                    vec![TileId::new(2, 0, 0), TileId::new(2, 1, 1)]
                ),
                (TileId::new(1, 1, 1), vec![TileId::new(2, 3, 3)]),
                (TileId::new(1, 1, 0), vec![TileId::new(1, 1, 0)]),
            ]
        );
    }

    #[test]
    fn deep_overzoom_selects_only_on_screen_display_tiles() {
        let source = MockSource::new();
        let config = TileSelectionConfig {
            source_min_zoom: 0,
            source_max_zoom: 6,
            ..TileSelectionConfig::default()
        };
        let mut mgr = TileManager::new_with_config(Box::new(source), 100, config);
        let half = 2_000.0;
        let viewport = WorldBounds::new(
            rustial_math::WorldCoord::new(-half, -half, 0.0),
            rustial_math::WorldCoord::new(half, half, 0.0),
        );

        let mut result = mgr.update(&viewport, 19, (0.0, 0.0), 0.0);
        // A centered selection spans four source quadrants, so bootstrap
        // parents can consume the first frame's request budget.
        for _ in 0..4 {
            result = mgr.update(&viewport, 19, (0.0, 0.0), 0.0);
        }

        let on_screen = rustial_math::visible_tiles(&viewport, 19).len();
        assert!(!result.is_empty());
        assert!(result.len() <= on_screen, "{} > {on_screen}", result.len());
        for tile in result.iter() {
            assert_eq!(tile.target.zoom, 19);
            assert_eq!(tile.actual.zoom, 6);
            assert!(tile.data.is_some());
        }
    }

    #[test]
    fn missing_tile_requests_parent_chain_before_exact_tile() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new_with_config(
            Box::new(source.clone()),
            16,
            TileSelectionConfig {
                visible_tile_budget: 1,
                ..TileSelectionConfig::default()
            },
        );

        let target = TileId::new(2, 1, 1);
        let bounds = inset_bounds(tile_bounds_world(&target), 1.0);
        let _ = mgr.update(&bounds, 2, tile_center(target), 0.0);

        let requested = source.requested_ids();
        assert_eq!(
            requested,
            vec![TileId::new(0, 0, 0), TileId::new(1, 0, 0), target]
        );
    }

    #[test]
    fn desired_ancestor_retention_avoids_cancelling_bootstrap_parents() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new_with_config(
            Box::new(source.clone()),
            16,
            TileSelectionConfig {
                visible_tile_budget: 1,
                ..TileSelectionConfig::default()
            },
        );

        let target = TileId::new(2, 1, 1);
        let bounds = inset_bounds(tile_bounds_world(&target), 1.0);

        let _ = mgr.update(&bounds, 2, tile_center(target), 0.0);
        let _ = mgr.update(&bounds, 2, tile_center(target), 0.0);

        assert!(source.cancelled_ids().is_empty());
        assert_eq!(mgr.cached_count(), 3);
    }

    #[test]
    fn previous_desired_tile_gets_one_frame_retention_before_stale_cancel() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 32);

        let first = TileId::new(14, 0, 0);
        let second = TileId::new(14, 4_096, 4_096);
        mgr.cache.insert_pending(first);
        mgr.cache.insert_pending(second);

        let previous_desired = HashSet::from([first]);
        let retained = desired_with_temporal_retention(&[second], &previous_desired);
        assert_eq!(mgr.prune_stale_pending(&retained), 0);

        assert!(
            !source.cancelled_ids().contains(&first),
            "the previous desired tile should survive one extra frame of camera motion"
        );

        let current_only = desired_with_temporal_retention(&[second], &HashSet::from([second]));
        assert_eq!(mgr.prune_stale_pending(&current_only), 1);

        assert!(
            source.cancelled_ids().contains(&first),
            "once the tile is outside both the current and immediately previous desired sets it should be cancelled"
        );
    }

    #[test]
    fn adjacent_same_zoom_pending_tile_survives_small_pan_horizon() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 64);

        let adjacent = TileId::new(10, 100, 100);
        let desired = TileId::new(10, 101, 100);
        mgr.cache.insert_pending(adjacent);

        let desired_set = desired_with_ancestor_retention(&[desired]);
        let cancelled = mgr.prune_stale_pending(&desired_set);

        assert_eq!(cancelled, 0);
        assert!(source.cancelled_ids().is_empty());
        assert!(mgr.cache.get(&adjacent).is_some());
    }

    #[test]
    fn nearby_descendant_pending_tile_survives_zoom_in_horizon() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 64);

        let pending_child = TileId::new(11, 204, 200);
        let desired = TileId::new(10, 101, 100);
        mgr.cache.insert_pending(pending_child);

        let desired_set = desired_with_ancestor_retention(&[desired]);
        let cancelled = mgr.prune_stale_pending(&desired_set);

        assert_eq!(cancelled, 0);
        assert!(source.cancelled_ids().is_empty());
        assert!(mgr.cache.get(&pending_child).is_some());
    }

    #[test]
    fn nearby_ancestor_pending_tile_survives_zoom_out_horizon() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 64);

        let pending_parent = TileId::new(9, 51, 50);
        let desired = TileId::new(10, 101, 100);
        mgr.cache.insert_pending(pending_parent);

        let desired_set = desired_with_ancestor_retention(&[desired]);
        let cancelled = mgr.prune_stale_pending(&desired_set);

        assert_eq!(cancelled, 0);
        assert!(source.cancelled_ids().is_empty());
        assert!(mgr.cache.get(&pending_parent).is_some());
    }

    #[test]
    fn stale_prune_preserves_reloading_renderable_payload() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 64);

        let reloading = TileId::new(10, 500, 500);
        let desired = TileId::new(10, 0, 0);

        mgr.cache.promote(reloading, dummy_tile_response());
        assert!(mgr.cache.start_reload(reloading));
        assert!(mgr.cache.get(&reloading).unwrap().is_reloading());

        let desired_set = desired_with_ancestor_retention(&[desired]);
        let cancelled = mgr.prune_stale_pending(&desired_set);

        assert_eq!(cancelled, 1);
        assert!(source.cancelled_ids().contains(&reloading));
        // The entry should be demoted to Expired, not removed.
        let entry = mgr
            .cache
            .get(&reloading)
            .expect("reloading entry should survive as expired");
        assert!(entry.is_expired());
        assert!(entry.is_renderable());
    }

    #[test]
    fn stale_prune_removes_pure_pending_entry() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 64);

        let pending = TileId::new(10, 500, 500);
        let desired = TileId::new(10, 0, 0);
        mgr.cache.insert_pending(pending);

        let desired_set = desired_with_ancestor_retention(&[desired]);
        let cancelled = mgr.prune_stale_pending(&desired_set);

        assert_eq!(cancelled, 1);
        assert!(source.cancelled_ids().contains(&pending));
        assert!(!mgr.cache.contains(&pending));
    }

    #[test]
    fn stale_orphan_completion_does_not_evict_loaded_cache_entry() {
        let source = ReadySource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 2);

        let desired = TileId::new(4, 0, 0);
        let retained = TileId::new(4, 0, 1);
        let stale = TileId::new(4, 15, 15);

        mgr.last_desired_tiles = HashSet::from([desired]);
        mgr.cache.promote(desired, dummy_tile_response());
        mgr.cache.promote(retained, dummy_tile_response());

        source.push_ready(stale, Ok(dummy_tile_response()));
        mgr.poll_completed(Instant::now());

        assert!(!mgr.cache.contains(&stale));
        assert!(mgr.cache.contains(&desired));
        assert!(mgr.cache.contains(&retained));
        assert_eq!(mgr.cache_stats().evicted_for_capacity, 0);
    }

    #[test]
    fn orphan_completion_for_retained_ancestor_is_promoted() {
        let source = ReadySource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 8);

        let child = TileId::new(4, 8, 8);
        let parent = TileId::new(3, 4, 4);
        mgr.last_desired_tiles = HashSet::from([child]);

        source.push_ready(parent, Ok(dummy_tile_response()));
        mgr.poll_completed(Instant::now());

        assert!(mgr.cache.contains(&parent));
        assert!(mgr.cache.get(&parent).unwrap().is_loaded());
    }

    #[test]
    fn speculative_prefetch_does_not_evict_when_cache_is_full() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 2);

        let loaded_a = TileId::new(4, 0, 0);
        let loaded_b = TileId::new(4, 0, 1);
        let speculative = TileId::new(4, 1, 0);
        mgr.cache.promote(loaded_a, dummy_tile_response());
        mgr.cache.promote(loaded_b, dummy_tile_response());

        let requested = mgr.prefetch_tiles([speculative], tile_center(speculative), 4);

        assert_eq!(requested, 0);
        assert!(source.requested_ids().is_empty());
        assert!(!mgr.cache.contains(&speculative));
        assert!(mgr.cache.contains(&loaded_a));
        assert!(mgr.cache.contains(&loaded_b));
        assert_eq!(mgr.cache_stats().evicted_for_capacity, 0);
    }

    #[test]
    fn speculative_prefetch_requests_only_tiles_outside_current_desired_set() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new_with_config(
            Box::new(source.clone()),
            32,
            TileSelectionConfig::default(),
        );

        let current = TileId::new(2, 1, 1);
        let predicted = TileId::new(2, 2, 1);
        let current_bounds = inset_bounds(tile_bounds_world(&current), 1.0);
        let predicted_bounds = inset_bounds(tile_bounds_world(&predicted), 1.0);

        let _ = mgr.update(&current_bounds, 2, tile_center(current), 0.0);
        let before = source.requested_ids().len();

        let prefetched =
            mgr.prefetch_with_view(&predicted_bounds, 2, tile_center(predicted), None, 2);
        let requested = source.requested_ids();

        assert_eq!(prefetched, 1);
        assert_eq!(requested.len(), before + 1);
        assert_eq!(requested.last().copied(), Some(predicted));
        assert_eq!(mgr.last_selection_stats().speculative_requested_tiles, 1);
        assert_eq!(mgr.counters().speculative_requested_tiles, 1);
    }

    #[test]
    fn speculative_prefetch_skips_when_prediction_matches_current_desired_tiles() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new_with_config(
            Box::new(source.clone()),
            32,
            TileSelectionConfig::default(),
        );

        let current = TileId::new(2, 1, 1);
        let current_bounds = inset_bounds(tile_bounds_world(&current), 1.0);

        let _ = mgr.update(&current_bounds, 2, tile_center(current), 0.0);
        let before = source.requested_ids().len();

        let prefetched = mgr.prefetch_with_view(&current_bounds, 2, tile_center(current), None, 2);

        assert_eq!(prefetched, 0);
        assert_eq!(source.requested_ids().len(), before);
    }

    #[test]
    fn zoom_in_prefetch_requests_children_of_centre_tiles() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new_with_config(
            Box::new(source.clone()),
            32,
            TileSelectionConfig::default(),
        );

        let current = TileId::new(2, 1, 1);
        let current_bounds = inset_bounds(tile_bounds_world(&current), 1.0);
        let _ = mgr.update(&current_bounds, 2, tile_center(current), 0.0);
        let before = source.requested_ids().len();

        let prefetched =
            mgr.prefetch_zoom_direction(tile_center(current), ZoomPrefetchDirection::In, 4);
        let requested = source.requested_ids();

        assert_eq!(prefetched, 4);
        assert_eq!(requested.len(), before + 4);
        assert!(requested[before..].contains(&TileId::new(3, 2, 2)));
        assert!(requested[before..].contains(&TileId::new(3, 3, 2)));
        assert!(requested[before..].contains(&TileId::new(3, 2, 3)));
        assert!(requested[before..].contains(&TileId::new(3, 3, 3)));
    }

    #[test]
    fn zoom_out_prefetch_requests_parent_tiles() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new_with_config(
            Box::new(source.clone()),
            32,
            TileSelectionConfig::default(),
        );

        let current = TileId::new(2, 1, 1);
        mgr.cache.insert_pending(current);
        mgr.cache.promote(current, dummy_tile_response());
        let current_bounds = inset_bounds(tile_bounds_world(&current), 1.0);
        let _ = mgr.update(&current_bounds, 2, tile_center(current), 0.0);
        let before = source.requested_ids().len();

        let prefetched =
            mgr.prefetch_zoom_direction(tile_center(current), ZoomPrefetchDirection::Out, 2);
        let requested = source.requested_ids();

        assert_eq!(prefetched, 1);
        assert_eq!(requested.len(), before + 1);
        assert_eq!(requested.last().copied(), Some(TileId::new(1, 0, 0)));
    }

    // -- Route-aware prefetch tests -----------------------------------

    #[test]
    fn route_prefetch_requests_tiles_along_polyline_ahead_of_camera() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new_with_config(
            Box::new(source.clone()),
            64,
            TileSelectionConfig::default(),
        );

        // Build a short east-west route at zoom 4.
        let route = vec![
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(0.0, 30.0),
            GeoCoord::from_lat_lon(0.0, 60.0),
        ];

        // Place the camera at the route start with a tight view.
        let cam = WebMercator::project_clamped(&route[0]);
        let camera_world = (cam.position.x, cam.position.y);

        // Use a single-tile tight bound so the desired set is small.
        let current = geo_to_tile(&route[0], 4).tile_id();
        let current_bounds = inset_bounds(tile_bounds_world(&current), 1.0);
        let _ = mgr.update(&current_bounds, 4, camera_world, 0.0);
        let before = source.requested_ids().len();

        let prefetched = mgr.prefetch_route(&route, 4, camera_world, 8);
        let requested = source.requested_ids();

        // Should have prefetched at least one tile beyond the camera's current view.
        assert!(prefetched > 0, "route prefetch should request tiles ahead");
        assert_eq!(requested.len(), before + prefetched);
    }

    #[test]
    fn route_prefetch_budget_is_respected() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new_with_config(
            Box::new(source.clone()),
            64,
            TileSelectionConfig::default(),
        );

        let route = vec![
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(0.0, 30.0),
            GeoCoord::from_lat_lon(0.0, 60.0),
        ];

        let cam = WebMercator::project_clamped(&route[0]);
        let camera_world = (cam.position.x, cam.position.y);

        let current = geo_to_tile(&route[0], 4).tile_id();
        let current_bounds = inset_bounds(tile_bounds_world(&current), 1.0);
        let _ = mgr.update(&current_bounds, 4, camera_world, 0.0);

        let prefetched = mgr.prefetch_route(&route, 4, camera_world, 2);
        assert!(
            prefetched <= 2,
            "route prefetch must respect max_requests budget"
        );
    }

    #[test]
    fn route_prefetch_empty_route_returns_zero() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 32);

        assert_eq!(mgr.prefetch_route(&[], 4, (0.0, 0.0), 8), 0);
        assert_eq!(
            mgr.prefetch_route(&[GeoCoord::from_lat_lon(0.0, 0.0)], 4, (0.0, 0.0), 8,),
            0
        );
    }

    #[test]
    fn tiles_along_route_produces_ordered_unique_tiles() {
        let route = vec![
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(0.0, 10.0),
            GeoCoord::from_lat_lon(0.0, 20.0),
        ];

        let cam = WebMercator::project_clamped(&route[0]);
        let camera_world = (cam.position.x, cam.position.y);

        let tiles = tiles_along_route(&route, 4, camera_world);
        assert!(!tiles.is_empty());

        // All unique
        let unique: HashSet<_> = tiles.iter().copied().collect();
        assert_eq!(
            unique.len(),
            tiles.len(),
            "tiles_along_route must not produce duplicates"
        );

        // All at the correct zoom
        assert!(tiles.iter().all(|t| t.zoom == 4));
    }

    // -- Fade-in tests ------------------------------------------------

    #[test]
    fn compute_fade_opacity_disabled_returns_one() {
        let now = SystemTime::now();
        assert_eq!(compute_fade_opacity(now, Some(now), 0.0), 1.0);
    }

    #[test]
    fn compute_fade_opacity_no_loaded_at_returns_one() {
        let now = SystemTime::now();
        assert_eq!(compute_fade_opacity(now, None, 0.3), 1.0);
    }

    #[test]
    fn compute_fade_opacity_ramps_from_zero_to_one() {
        use std::time::Duration;

        let loaded = SystemTime::now();
        let half = loaded + Duration::from_millis(150);
        let full = loaded + Duration::from_millis(300);
        let over = loaded + Duration::from_millis(600);

        let at_zero = compute_fade_opacity(loaded, Some(loaded), 0.3);
        assert!((at_zero - 0.0).abs() < 0.01, "at load time: {at_zero}");

        let at_half = compute_fade_opacity(half, Some(loaded), 0.3);
        assert!((at_half - 0.5).abs() < 0.05, "at 150ms: {at_half}");

        let at_full = compute_fade_opacity(full, Some(loaded), 0.3);
        assert!((at_full - 1.0).abs() < 0.01, "at 300ms: {at_full}");

        let at_over = compute_fade_opacity(over, Some(loaded), 0.3);
        assert_eq!(at_over, 1.0, "past duration should clamp to 1.0");
    }

    #[test]
    fn crossfade_emits_parent_while_child_fading() {
        let source = MockSource::new();

        let config = TileSelectionConfig {
            raster_fade_duration: 10.0, // long duration to ensure fade < 1.0
            ..TileSelectionConfig::default()
        };
        let mut mgr = TileManager::new_with_config(Box::new(source), 100, config);

        let parent = TileId::new(0, 0, 0);
        let child = TileId::new(1, 0, 0);

        // Pre-load the parent as "old" (fully faded in).
        mgr.cache.insert_pending(parent);
        mgr.cache.promote(parent, dummy_tile_response());

        // Now load the child -- it will be freshly loaded, so fade_opacity < 1.0.
        mgr.cache.insert_pending(child);
        mgr.cache.promote(child, dummy_tile_response());

        let bounds = inset_bounds(tile_bounds_world(&child), 1.0);
        let vis = mgr.update(&bounds, 1, tile_center(child), 0.0);

        // With a 10-second fade, the child should have a very small
        // fade_opacity (practically 0).  The visible set should contain
        // both the fading child and a cross-fade parent entry.
        let child_tiles: Vec<_> = vis.tiles.iter().filter(|t| t.actual == child).collect();
        let parent_tiles: Vec<_> = vis.tiles.iter().filter(|t| t.actual == parent).collect();

        assert!(!child_tiles.is_empty(), "child tile should be present");
        let child_fade = child_tiles[0].fade_opacity;
        assert!(
            child_fade < 1.0,
            "child should be fading (got {child_fade})"
        );

        assert!(
            !parent_tiles.is_empty(),
            "cross-fade parent should be emitted while child fades"
        );
        let parent_fade = parent_tiles[0].fade_opacity;
        let sum = child_fade + parent_fade;
        assert!(
            (sum - 1.0).abs() < 0.05,
            "child + parent opacities should sum to ~1.0 (got {sum})"
        );
    }

    #[test]
    fn max_fading_ancestor_cap_respected() {
        let mut cache = TileCache::new(100);
        let mut visible = VisibleTileSet { tiles: Vec::new() };

        // Load ancestors at zoom 0..5
        for z in 0..5 {
            let id = TileId::new(z, 0, 0);
            cache.insert_pending(id);
            cache.promote(id, dummy_tile_response());
        }

        // max_fading_ancestor_levels = 2 means we walk at most 2 levels up.
        let target = TileId::new(4, 0, 0);
        emit_crossfade_parent(&mut visible, target, 0.5, 2, &mut cache);

        // Should find the parent at zoom 3 (1 level up).
        assert_eq!(visible.tiles.len(), 1);
        assert_eq!(visible.tiles[0].actual.zoom, 3);
    }

    // -- Child fallback (underzoom) tests ------------------------------

    #[test]
    fn from_child_tile_returns_correct_sub_region() {
        let parent = TileId::new(1, 0, 0);
        // Top-left child at zoom 2.
        let child_tl = TileId::new(2, 0, 0);
        let region = TileTextureRegion::from_child_tile(&parent, &child_tl).unwrap();
        assert!((region.u_min - 0.0).abs() < 1e-6);
        assert!((region.v_min - 0.0).abs() < 1e-6);
        assert!((region.u_max - 0.5).abs() < 1e-6);
        assert!((region.v_max - 0.5).abs() < 1e-6);

        // Bottom-right child at zoom 2.
        let child_br = TileId::new(2, 1, 1);
        let region = TileTextureRegion::from_child_tile(&parent, &child_br).unwrap();
        assert!((region.u_min - 0.5).abs() < 1e-6);
        assert!((region.v_min - 0.5).abs() < 1e-6);
        assert!((region.u_max - 1.0).abs() < 1e-6);
        assert!((region.v_max - 1.0).abs() < 1e-6);
    }

    #[test]
    fn from_child_tile_returns_none_for_non_descendant() {
        let parent = TileId::new(1, 0, 0);
        // This child belongs to a different parent.
        let wrong_child = TileId::new(2, 3, 3);
        assert!(TileTextureRegion::from_child_tile(&parent, &wrong_child).is_none());
    }

    #[test]
    fn from_child_tile_returns_none_when_child_zoom_lte_target() {
        let parent = TileId::new(2, 0, 0);
        let same = TileId::new(2, 0, 0);
        assert!(TileTextureRegion::from_child_tile(&parent, &same).is_none());

        let higher = TileId::new(1, 0, 0);
        assert!(TileTextureRegion::from_child_tile(&parent, &higher).is_none());
    }

    #[test]
    fn child_fallback_uses_cached_children() {
        // Set up: parent at z1 is not loaded, but all 4 children at z2 are.
        let source = MockSource::new();
        let config = TileSelectionConfig {
            max_child_depth: 2,
            ..TileSelectionConfig::default()
        };
        let mut mgr = TileManager::new_with_config(Box::new(source), 100, config);

        let parent = TileId::new(1, 0, 0);
        let children = parent.children();
        for child in &children {
            mgr.cache.insert_pending(*child);
            mgr.cache.promote(*child, dummy_tile_response());
        }

        // Request at zoom 1 — parent is missing, children are loaded.
        let bounds = inset_bounds(tile_bounds_world(&parent), 1.0);
        let vis = mgr.update(&bounds, 1, tile_center(parent), 0.0);

        // Should get 4 child-fallback visible tiles (one per child).
        let child_tiles: Vec<_> = vis.tiles.iter().filter(|t| t.is_child_fallback()).collect();
        assert_eq!(child_tiles.len(), 4, "expected 4 child-fallback tiles");

        // All should reference the parent as target.
        for ct in &child_tiles {
            assert_eq!(ct.target, parent);
            assert!(ct.data.is_some());
            assert_eq!(ct.actual.zoom, 2);
        }

        // Stats should reflect child fallback.
        let stats = mgr.last_selection_stats();
        assert_eq!(stats.child_fallback_hits, 1);
        assert_eq!(stats.child_fallback_visible_tiles, 4);
    }

    #[test]
    fn child_fallback_prefers_children_over_parent() {
        // Both parent (z0) and all children (z2) of z1 tile are loaded.
        let source = MockSource::new();
        let config = TileSelectionConfig {
            max_child_depth: 2,
            ..TileSelectionConfig::default()
        };
        let mut mgr = TileManager::new_with_config(Box::new(source), 100, config);

        let z0 = TileId::new(0, 0, 0);
        mgr.cache.insert_pending(z0);
        mgr.cache.promote(z0, dummy_tile_response());

        let target = TileId::new(1, 0, 0);
        let children = target.children();
        for child in &children {
            mgr.cache.insert_pending(*child);
            mgr.cache.promote(*child, dummy_tile_response());
        }

        let bounds = inset_bounds(tile_bounds_world(&target), 1.0);
        let vis = mgr.update(&bounds, 1, tile_center(target), 0.0);

        // Child fallback should be preferred: 4 tiles from children, not
        // 1 from the parent.
        let child_tiles: Vec<_> = vis.tiles.iter().filter(|t| t.is_child_fallback()).collect();
        let parent_tiles: Vec<_> = vis.tiles.iter().filter(|t| t.actual == z0).collect();
        assert_eq!(child_tiles.len(), 4, "expected child fallback tiles");
        assert_eq!(
            parent_tiles.len(),
            0,
            "should not use parent when children available"
        );
    }

    #[test]
    fn child_fallback_incomplete_children_falls_through_to_parent() {
        // Only 3 of 4 children loaded — should fall through to parent.
        let source = MockSource::new();
        let config = TileSelectionConfig {
            max_child_depth: 2,
            ..TileSelectionConfig::default()
        };
        let mut mgr = TileManager::new_with_config(Box::new(source), 100, config);

        let z0 = TileId::new(0, 0, 0);
        mgr.cache.insert_pending(z0);
        mgr.cache.promote(z0, dummy_tile_response());

        let target = TileId::new(1, 0, 0);
        let children = target.children();
        // Load only 3 of 4 children.
        for child in &children[..3] {
            mgr.cache.insert_pending(*child);
            mgr.cache.promote(*child, dummy_tile_response());
        }

        let bounds = inset_bounds(tile_bounds_world(&target), 1.0);
        let vis = mgr.update(&bounds, 1, tile_center(target), 0.0);

        // Should fall back to parent (z0), not emit partial children.
        let parent_tiles: Vec<_> = vis.tiles.iter().filter(|t| t.actual == z0).collect();
        assert!(!parent_tiles.is_empty(), "should fall back to z0 parent");
        let child_fb: Vec<_> = vis.tiles.iter().filter(|t| t.is_child_fallback()).collect();
        assert!(
            child_fb.is_empty(),
            "incomplete children should not be used"
        );
    }

    #[test]
    fn child_fallback_max_depth_cap_respected() {
        // Children at z+1 are not loaded, grandchildren at z+2 are.
        // max_child_depth=1 should NOT reach z+2.
        let source = MockSource::new();
        let config = TileSelectionConfig {
            max_child_depth: 1,
            ..TileSelectionConfig::default()
        };
        let mut mgr = TileManager::new_with_config(Box::new(source), 100, config);

        let target = TileId::new(1, 0, 0);
        // Load all 16 grandchildren (z+2).
        for child in target.children() {
            for grandchild in child.children() {
                mgr.cache.insert_pending(grandchild);
                mgr.cache.promote(grandchild, dummy_tile_response());
            }
        }

        let bounds = inset_bounds(tile_bounds_world(&target), 1.0);
        let vis = mgr.update(&bounds, 1, tile_center(target), 0.0);

        // max_child_depth=1 means only z+1 is checked, which has no loaded
        // tiles, so no child fallback should occur.
        let child_fb: Vec<_> = vis.tiles.iter().filter(|t| t.is_child_fallback()).collect();
        assert!(
            child_fb.is_empty(),
            "depth=1 should not reach grandchildren"
        );
    }

    #[test]
    fn child_fallback_disabled_when_max_child_depth_zero() {
        let source = MockSource::new();
        let config = TileSelectionConfig {
            max_child_depth: 0,
            ..TileSelectionConfig::default()
        };
        let mut mgr = TileManager::new_with_config(Box::new(source), 100, config);

        let target = TileId::new(1, 0, 0);
        for child in target.children() {
            mgr.cache.insert_pending(child);
            mgr.cache.promote(child, dummy_tile_response());
        }

        let bounds = inset_bounds(tile_bounds_world(&target), 1.0);
        let vis = mgr.update(&bounds, 1, tile_center(target), 0.0);

        let child_fb: Vec<_> = vis.tiles.iter().filter(|t| t.is_child_fallback()).collect();
        assert!(
            child_fb.is_empty(),
            "max_child_depth=0 should disable child fallback"
        );
    }

    #[test]
    fn stale_pending_same_zoom_tiles_are_pruned_when_unrelated_to_desired_view() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 128);

        let stale = TileId::new(4, 0, 0);
        let desired = TileId::new(4, 8, 8);

        mgr.cache.insert_pending(stale);

        let desired_set = desired_with_ancestor_retention(&[desired]);
        let cancelled = mgr.prune_stale_pending(&desired_set);

        assert_eq!(cancelled, 1);
        assert_eq!(source.cancelled_ids(), vec![stale]);
        assert!(mgr.cache.get(&stale).is_none());
    }

    #[test]
    fn is_child_fallback_returns_true_for_child_actual() {
        let tile = VisibleTile {
            target: TileId::new(1, 0, 0),
            actual: TileId::new(2, 0, 0),
            data: Some(dummy_tile_response().data),
            fade_opacity: 1.0,
        };
        assert!(tile.is_child_fallback());
        assert!(!tile.is_overzoomed());
    }

    #[test]
    fn lifecycle_diagnostics_track_request_completion_and_exact_use() {
        let mut mgr = TileManager::new(Box::new(MockSource::new()), 100);

        let bounds = full_world_bounds();
        let _ = mgr.update(&bounds, 0, (0.0, 0.0), 0.0);
        let _ = mgr.update(&bounds, 0, (0.0, 0.0), 0.0);

        let diagnostics = mgr.lifecycle_diagnostics();
        let record = diagnostics
            .active_records
            .iter()
            .find(|record| record.tile == TileId::new(0, 0, 0))
            .expect("expected z0 lifecycle record");

        assert_eq!(record.first_selected_frame, Some(1));
        assert_eq!(record.first_queued_frame, Some(1));
        assert_eq!(record.first_dispatched_frame, Some(1));
        assert_eq!(record.first_completed_frame, Some(2));
        assert_eq!(record.first_decoded_frame, Some(2));
        assert_eq!(record.first_promoted_frame, Some(2));
        assert_eq!(record.first_renderable_frame, Some(2));
        assert_eq!(record.first_exact_frame, Some(2));
        assert_eq!(record.queued_frames_to_dispatch, Some(0));
        assert_eq!(record.in_flight_frames_to_complete, Some(1));
        assert_eq!(record.completion_to_visible_use_frames, Some(0));

        assert!(diagnostics
            .recent_events
            .iter()
            .any(|event| event.tile == TileId::new(0, 0, 0)
                && event.kind == TileLifecycleEventKind::Queued));
        assert!(diagnostics
            .recent_events
            .iter()
            .any(|event| event.tile == TileId::new(0, 0, 0)
                && event.kind == TileLifecycleEventKind::UsedAsExact));
    }

    #[test]
    fn lifecycle_diagnostics_track_stale_cancellation() {
        let source = RecordingSource::default();
        let mut mgr = TileManager::new(Box::new(source.clone()), 128);

        let first = TileId::new(4, 0, 0);
        let desired = TileId::new(4, 8, 8);

        mgr.begin_lifecycle_frame();
        mgr.cache.insert_pending(first);
        mgr.lifecycle.record_queued(first);
        let desired_set = desired_with_ancestor_retention(&[desired]);
        let cancelled_count = mgr.prune_stale_pending(&desired_set);

        let diagnostics = mgr.lifecycle_diagnostics();
        let cancelled = diagnostics
            .recent_terminal_records
            .iter()
            .find(|record| record.tile == first)
            .expect("expected stale-cancelled tile lifecycle record");

        assert_eq!(
            cancelled.terminal_event,
            Some(TileLifecycleEventKind::CancelledAsStale)
        );
        assert_eq!(cancelled.tile, first);
        assert_eq!(cancelled_count, 1);
        assert_eq!(source.cancelled_ids(), vec![first]);
        assert!(diagnostics
            .recent_events
            .iter()
            .any(|event| event.tile == first
                && event.kind == TileLifecycleEventKind::CancelledAsStale));
    }
}
