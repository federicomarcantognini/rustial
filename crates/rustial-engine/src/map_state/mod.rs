// ---------------------------------------------------------------------------
//! # Map state -- the central per-frame state object
//!
//! [`MapState`] owns every piece of data the engine needs todescribe a
//! single frame of the map: camera, layers, terrain, animation, and
//! precomputed derived values (zoom level, viewport bounds, frustum).
//!
//! ## Lifecycle (host <-> engine <-> renderer)
//!
//! ```text
//!  Host application                    Engine (MapState)           Renderer
//!  +----------------+                  +--------------+           +----------+
//!  | winit / Bevy   |-- handle_input ->|              |           |          |
//!  | event loop     |-- fly_to ------->|  update()    |           |          |
//!  |                |                  |  update_     |           |          |
//!  |                |                  |  with_dt()   |           |          |
//!  |                |                  |              |           |          |
//!  |                |                  | frame_output +---------->| render() |
//!  +----------------+                  +--------------+           +----------+
//! ```
//!
//! 1. **Input** -- the host feeds [`InputEvent`]s via
//!    [`handle_input`](MapState::handle_input).
//! 2. **Update** -- the host calls [`update`](MapState::update) (or
//!    [`update_with_dt`](MapState::update_with_dt)) once per frame.
//!    This ticks the camera animator, recomputes the zoom level and
//!    viewport bounds, rebuilds terrain meshes, and iterates the layer
//!    stack to update tile, vector, and model data.
//! 3. **Read** -- the renderer reads derived state either through direct
//!    field access (`camera`, `vector_meshes`, `model_instances`) or
//!    through accessor methods (`visible_tiles()`, `terrain_meshes()`,
//!    `zoom_level()`).  Alternatively, call
//!    [`frame_output`](MapState::frame_output) to obtain a detached
//!    snapshot that can be sent to a render thread.
//! - **Derived state**:
//!    - `zoom_level` -- Current integer zoom level (0-22).
//!    - `viewport_bounds` -- Viewport bounding box in Web Mercator world space.
//!    - `scene_viewport_bounds` -- Viewport bounding box in the active planar scene projection.
//!    - `frustum` -- View frustum planes (derived from the camera VP matrix).
//!    - `terrain_meshes` -- Terrain meshes produced during this frame's `update()`.
//!    - `hillshade_rasters` -- Prepared hillshade rasters for the last `update()`.
//!    - `visible_tiles` -- Visible tiles produced by the tile layer (or set externally).
//! - **Per-frame layer output**:
//!    - `vector_meshes` -- Tessellated vector meshes from the last `update()`.
//!    - `model_instances` -- 3D model instances collected from all visible
//!      [`ModelLayer`](crate::layers::ModelLayer)s during the last `update()`.
//!    - `placed_symbols` -- Placed symbols after collision resolution.
//!
//! ## Thread safety
//!
//! `MapState` is `Send + Sync`.  The facade crate's [`MapHandle`]
//! wraps it in an `RwLock`, giving shared read access for renderers
//! and exclusive write access for the input / update path.
//!
//! ## Coordinate conventions
//!
//! All world-space positions are in **Web Mercator meters**, and the
//! camera uses a **camera-relative** origin to avoid f32 jitter at
//! large coordinates.  See the [`camera`](crate::camera) module docs
//! for the full coordinate-system description.
//!
//! [`MapHandle`]: https://docs.rs/rustial/latest/rustial/struct.MapHandle.html
// ---------------------------------------------------------------------------

use crate::async_data::{
    AsyncDataPipeline, AsyncDispatchBudget, AsyncDispatchLimits, DataTaskPool, TerrainTaskInput,
    VectorCacheKey, VectorTaskInput,
};
use crate::camera::{Camera, CameraConstraints, CameraController, CameraMode};
use crate::camera_animator::CameraAnimator;
use crate::camera_projection::CameraProjection;
use crate::geo_wrap::wrap_lon_180;
use crate::geometry::{FeatureCollection, PropertyValue};
use crate::input::InputEvent;
use crate::layer::Layer;
use crate::layer::LayerId;
use crate::layers::{LayerStack, VectorMeshData, VectorStyle};
use crate::loading_placeholder::{LoadingPlaceholder, PlaceholderGenerator, PlaceholderStyle};
use crate::models::ModelInstance;
use crate::picking::{HitCategory, HitProvenance, PickHit, PickOptions, PickQuery, PickResult};
use crate::query::{
    feature_id_for_feature, geometry_hit_distance, FeatureState, FeatureStateId, QueriedFeature,
    QueryOptions,
};
use crate::robustness::{require_finite, require_positive, require_viewport, RobustnessError};
use crate::streamed_payload::{
    collect_affected_symbol_payloads, fingerprint_streamed_vector_layer,
    prune_affected_symbol_payloads, resolve_streamed_vector_layer_refresh,
    symbol_query_payloads_from_optional, StreamedPayloadView, StreamedSymbolPayloadKey,
    StreamedVectorLayerRefreshSpec, SymbolDependencyPayload, SymbolQueryPayload, TileQueryPayload,
    VisiblePlacedSymbolView,
};
use crate::style::{MapStyle, StyleDocument, StyleError};
use crate::symbols::{PlacedSymbol, SymbolAssetRegistry, SymbolCandidate, SymbolPlacementEngine};
use crate::terrain::{
    PreparedHillshadeRaster, TerrainConfig, TerrainElevationSignature, TerrainManager,
    TerrainMeshData,
};
use crate::tile_cache::TileCacheStats;
use crate::tile_lifecycle::TileLifecycleDiagnostics;
use crate::tile_manager::{TileManagerCounters, TileSelectionStats};
use crate::tile_manager::{VisibleTile, ZoomPrefetchDirection};
use crate::tile_request_coordinator::{
    CoordinatorConfig, CoordinatorStats, SourcePriority, TileRequestCoordinator,
};
use crate::tile_source::TileSourceDiagnostics;
use rustial_math::{
    visible_tiles, visible_tiles_flat_view_distance_capped_with_config, FlatTileSelectionConfig,
    Frustum, GeoBounds, GeoCoord, TileId, WebMercator, WorldBounds, WorldCoord, MAX_ZOOM,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

mod async_pipeline;
mod heavy_layers;
mod picking;
#[cfg(test)]
mod tests;
mod tile_selection;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Earth's equatorial circumference in meters (2*pi * WGS-84 semi-major axis).
///
/// Used to convert between camera `meters_per_pixel` and slippy-map zoom
/// levels.  Matches the constant embedded in [`WebMercator::world_size()`].
const WGS84_CIRCUMFERENCE: f64 = 2.0 * std::f64::consts::PI * 6_378_137.0;

/// Standard raster tile edge length in pixels (universal slippy-map
/// convention).
const TILE_PX: f64 = 256.0;

/// Fraction of a source budget that may be spent on speculative prefetch.
const SPECULATIVE_PREFETCH_BUDGET_FRACTION: f64 = 0.25;

/// Fallback speculative request cap when global coordination is disabled.
const DEFAULT_SPECULATIVE_PREFETCH_REQUEST_BUDGET: usize = 8;

/// Minimum fractional zoom change treated as intentional zoom motion.
const ZOOM_DIRECTION_PREFETCH_THRESHOLD: f64 = 0.01;

fn viewport_sample_points(width: f64, height: f64) -> Vec<(f64, f64)> {
    const FRACTIONS: [f64; 7] = [0.0, 1.0 / 6.0, 2.0 / 6.0, 0.5, 4.0 / 6.0, 5.0 / 6.0, 1.0];
    let mut samples = Vec::with_capacity(FRACTIONS.len() * FRACTIONS.len());
    for fy in FRACTIONS {
        for fx in FRACTIONS {
            samples.push((width * fx, height * fy));
        }
    }
    samples
}

fn perspective_viewport_overscan(pitch: f64) -> f64 {
    let normalized_pitch = (pitch / std::f64::consts::FRAC_PI_2).clamp(0.0, 1.0);
    1.3 + 0.5 * normalized_pitch
}

/// Pitch-adaptive horizon-radius (meters) used to clamp the viewport
/// bounding box and the auto fog far-plane.
///
/// At low pitch the radius is a small multiple of the camera-to-target
/// distance (enough to cover the ground frustum plus overscan). As
/// pitch approaches the maximum, the multiplier grows quadratically so
/// the disc still contains the visible portion of the ground frustum.
///
/// The radius scales linearly with camera distance and has no absolute
/// upper bound: at low zoom (camera 100+ km above ground) the visible
/// ground stretches hundreds of km, but tile counts stay small because
/// each tile spans tens of km. At high zoom with a low camera the disc
/// shrinks proportionally, preventing the tens-of-thousands tile
/// enumeration that froze the engine at high pitch.
///
/// This is the single source of truth used by both
/// [`MapState::compute_viewport_bounds`] (raster tile selection) and
/// [`crate::style::compute_fog`] (atmospheric fade) so the cull edge
/// is fully hidden behind opaque fog when fog is enabled.
pub(crate) fn pitch_horizon_radius_m(distance_m: f64, pitch_rad: f64) -> f64 {
    let distance = distance_m.max(1.0);
    let normalized_pitch = (pitch_rad / std::f64::consts::FRAC_PI_2).clamp(0.0, 1.0);
    // Quadratic ramp: 1.6x at pitch=0, ~14x near max pitch.
    let factor = 1.6 + 12.5 * normalized_pitch * normalized_pitch;
    distance * factor
}

const TERRAIN_MIN_BASE_TILE_BUDGET: usize = 24;
const TERRAIN_MAX_BASE_TILE_BUDGET: usize = 64;
const TERRAIN_MIN_HORIZON_TILE_BUDGET: usize = 8;
const TERRAIN_MAX_HORIZON_TILE_BUDGET: usize = 24;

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

fn validate_fit_bounds_inputs(
    bounds: &GeoBounds,
    options: &FitBoundsOptions,
) -> Result<(), RobustnessError> {
    let sw = bounds.sw();
    let ne = bounds.ne();
    for (parameter, value) in [
        ("bounds.west", sw.lon),
        ("bounds.south", sw.lat),
        ("bounds.east", ne.lon),
        ("bounds.north", ne.lat),
        ("padding.top", options.padding.top),
        ("padding.bottom", options.padding.bottom),
        ("padding.left", options.padding.left),
        ("padding.right", options.padding.right),
    ] {
        require_finite(parameter, value)?;
    }
    if sw.lat > ne.lat {
        return Err(RobustnessError::InvalidBounds {
            reason: "south latitude must be less than or equal to north latitude",
        });
    }
    if let Some(max_zoom) = options.max_zoom {
        require_finite("max_zoom", max_zoom)?;
    }
    if let Some(duration) = options.duration {
        require_positive("duration", duration)?;
    }
    if let Some(bearing) = options.bearing {
        require_finite("bearing", bearing)?;
    }
    if let Some(pitch) = options.pitch {
        require_finite("pitch", pitch)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// FitBoundsOptions
// ---------------------------------------------------------------------------

/// Padding in logical pixels for [`MapState::fit_bounds`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitBoundsPadding {
    /// Top padding in logical pixels.
    pub top: f64,
    /// Bottom padding in logical pixels.
    pub bottom: f64,
    /// Left padding in logical pixels.
    pub left: f64,
    /// Right padding in logical pixels.
    pub right: f64,
}

impl Default for FitBoundsPadding {
    fn default() -> Self {
        Self {
            top: 0.0,
            bottom: 0.0,
            left: 0.0,
            right: 0.0,
        }
    }
}

impl FitBoundsPadding {
    /// Uniform padding on all sides.
    pub fn uniform(px: f64) -> Self {
        Self {
            top: px,
            bottom: px,
            left: px,
            right: px,
        }
    }
}

/// Options for [`MapState::fit_bounds`].
///
/// Mirrors MapLibre's `fitBounds` options.
#[derive(Debug, Clone)]
pub struct FitBoundsOptions {
    /// Padding in logical pixels.
    pub padding: FitBoundsPadding,
    /// Maximum zoom level to use. `None` = no cap.
    pub max_zoom: Option<f64>,
    /// Whether to animate the transition (fly-to). Default: `true`.
    pub animate: bool,
    /// Explicit animation duration in seconds. Only used when `animate` is `true`.
    pub duration: Option<f64>,
    /// Target bearing (yaw) in radians. `None` = keep current.
    pub bearing: Option<f64>,
    /// Target pitch in radians. `None` = keep current.
    pub pitch: Option<f64>,
}

impl Default for FitBoundsOptions {
    fn default() -> Self {
        Self {
            padding: FitBoundsPadding::default(),
            max_zoom: None,
            animate: true,
            duration: None,
            bearing: None,
            pitch: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Sync-path vector tessellation cache
// ---------------------------------------------------------------------------

/// Cache key for the sync-path per-layer vector tessellation cache.
///
/// When no async pipeline is active, `update_heavy_layers` uses this cache
/// to skip re-tessellation when neither the style, the feature data, nor the
/// projection have changed since the last frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SyncVectorCacheKey {
    /// Stable layer identity.
    layer_id: LayerId,
    /// Style fingerprint from [`VectorStyle::tessellation_fingerprint`].
    style_fingerprint: u64,
    /// Feature data generation counter.
    data_generation: u64,
    /// Feature-state generation when the layer style reads mutable feature state.
    feature_state_generation: u64,
    /// Fingerprint of the elevation samples / flat-map fallback used while tessellating.
    elevation_fingerprint: u64,
    /// Projection at tessellation time.
    projection: CameraProjection,
}

/// Cached tessellation result for a single vector layer in the sync path.
#[derive(Clone)]
struct SyncVectorCacheEntry {
    mesh: VectorMeshData,
}

// ---------------------------------------------------------------------------
// FrameOutput
// ---------------------------------------------------------------------------

/// Bundled per-frame snapshot produced by [`MapState::update`] for renderers.
///
/// Contains **everything** a renderer needs to draw a single frame,
/// avoiding the need to reach into `MapState` internals.  All data is
/// owned (`Clone`d from `MapState`), so the struct can be sent to a
/// render thread without holding a lock.
///
/// # Usage
///
/// ```rust,ignore
/// state.update();
/// let frame = state.frame_output();
/// // Send `frame` to the GPU thread ...
/// ```
#[derive(Debug, Default)]
pub struct FrameOutput {
    /// View-projection matrix (f64 precision, camera-relative origin).
    ///
    /// Cast to `glam::Mat4` (f32) when uploading to a GPU uniform buffer.
    /// The f64 source preserves precision for CPU-side picking and culling.
    pub view_projection: glam::DMat4,

    /// View frustum planes for CPU-side culling.
    ///
    /// `None` only before the first call to `update()`.
    pub frustum: Option<Frustum>,

    /// Visible tiles (loaded imagery or parent-tile fallbacks).
    ///
    /// Wrapped in `Arc` for zero-copy sharing with render threads.
    pub tiles: Arc<Vec<VisibleTile>>,

    /// Terrain meshes to render (one per visible tile with elevation data).
    ///
    /// Wrapped in `Arc` for zero-copy sharing with render threads.
    pub terrain: Arc<Vec<TerrainMeshData>>,

    /// Prepared DEM-derived hillshade rasters aligned to the visible terrain set.
    pub hillshade: Arc<Vec<PreparedHillshadeRaster>>,

    /// Tessellated vector meshes (polygons, lines, points).
    ///
    /// Wrapped in `Arc` for zero-copy sharing with render threads.
    pub vectors: Arc<Vec<VectorMeshData>>,

    /// Placed 3D model instances to render.
    ///
    /// Wrapped in `Arc` for zero-copy sharing with render threads.
    pub models: Arc<Vec<ModelInstance>>,

    /// Placed symbol instances after collision resolution.
    pub symbols: Arc<Vec<PlacedSymbol>>,

    /// Visualization overlay data (grids, columns, etc.) from the last update.
    pub visualization: Arc<Vec<crate::visualization::VisualizationOverlay>>,

    /// Loading placeholders for visible tiles that have no data yet.
    ///
    /// Renderers should draw styled rectangles at these world bounds
    /// before or behind the opaque tile pass so that loading areas
    /// never appear as blank gaps.
    pub placeholders: Arc<Vec<LoadingPlaceholder>>,

    /// Georeferenced image overlays (image/video/canvas sources).
    ///
    /// Each entry is a textured quad defined by four world-space corners
    /// plus RGBA8 pixel data.  Renderers should draw these between the
    /// tile and vector passes.
    pub image_overlays: Arc<Vec<crate::layers::ImageOverlayData>>,

    /// Current integer zoom level (0-22).
    pub zoom_level: u8,

    /// Whether terrain draping (render-to-texture) should be active this
    /// frame.  `true` when terrain is enabled and terrain meshes exist.
    /// When set, renderers should render drapeable layers (fill, line,
    /// raster, background, hillshade) into per-tile off-screen textures
    /// and sample those textures in the terrain mesh shader.
    pub drape_enabled: bool,

    /// Engine-side frame-budget diagnostics captured during the update that
    /// produced this frame.
    pub frame_budget: FrameBudgetDiagnostics,
}

/// Production frame-budget policy for core-engine update work.
///
/// This controls main-thread budget telemetry and async task admission. The
/// defaults target 60 FPS while leaving enough headroom for renderer work.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameBudgetConfig {
    /// Target total frame time in seconds. Defaults to `1.0 / 60.0`.
    pub target_frame_seconds: f64,
    /// Warn/mark over-budget when the engine update itself exceeds this many seconds.
    pub engine_update_budget_seconds: f64,
    /// Maximum new async data tasks admitted during one engine frame.
    pub max_async_tasks_per_frame: usize,
    /// Maximum terrain tasks allowed in flight.
    pub max_pending_terrain_tasks: usize,
    /// Maximum per-layer vector tasks allowed in flight.
    pub max_pending_vector_tasks: usize,
    /// Maximum per-tile vector bucket tasks allowed in flight.
    pub max_pending_vector_bucket_tasks: usize,
    /// Maximum MVT decode tasks allowed in flight.
    pub max_pending_decode_tasks: usize,
    /// Soft per-stage time budget for the tile-selection stage, in seconds.
    ///
    /// Stages that exceed their budget are reported via
    /// [`FrameBudgetDiagnostics::engine_update_breakdown_ms`] and surfaced in
    /// the [`thrash_detected`](TilePipelineDiagnostics::thrash_detected) flag
    /// when the overall update exceeds [`engine_update_budget_seconds`].
    pub selection_budget_seconds: f64,
    /// Soft per-stage time budget for the request-issuance stage, in seconds.
    pub request_budget_seconds: f64,
    /// Soft per-stage time budget for the cache-maintenance stage, in seconds.
    pub cache_budget_seconds: f64,
    /// Soft per-stage time budget for the terrain-mesh refresh stage, in seconds.
    pub terrain_budget_seconds: f64,
    /// Soft per-stage time budget for the vector tessellation stage, in seconds.
    pub vector_budget_seconds: f64,
}

impl Default for FrameBudgetConfig {
    fn default() -> Self {
        Self {
            target_frame_seconds: 1.0 / 60.0,
            engine_update_budget_seconds: 0.006,
            max_async_tasks_per_frame: 64,
            max_pending_terrain_tasks: 96,
            max_pending_vector_tasks: 32,
            max_pending_vector_bucket_tasks: 512,
            max_pending_decode_tasks: 96,
            // 8 ms per stage by default (docs/fix.md §5).  These are soft
            // budgets used for diagnostics today; selection/terrain/vector
            // honour them by yielding excess work to the next frame when
            // implemented in the heavy-layer path.
            selection_budget_seconds: 0.008,
            request_budget_seconds: 0.008,
            cache_budget_seconds: 0.008,
            terrain_budget_seconds: 0.008,
            vector_budget_seconds: 0.008,
        }
    }
}

impl FrameBudgetConfig {
    fn async_limits(self) -> AsyncDispatchLimits {
        AsyncDispatchLimits {
            max_new_tasks_per_frame: self.max_async_tasks_per_frame.max(1),
            max_pending_terrain: self.max_pending_terrain_tasks.max(1),
            max_pending_vectors: self.max_pending_vector_tasks.max(1),
            max_pending_buckets: self.max_pending_vector_bucket_tasks.max(1),
            max_pending_decodes: self.max_pending_decode_tasks.max(1),
        }
    }
}

/// Diagnostics for the most recent core-engine frame-budget pass.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FrameBudgetDiagnostics {
    /// Configured total frame target in seconds.
    pub target_frame_seconds: f64,
    /// Configured engine-update budget in seconds.
    pub engine_update_budget_seconds: f64,
    /// Measured `MapState::update_with_dt` wall-clock duration in seconds.
    pub engine_update_seconds: f64,
    /// Whether `engine_update_seconds` exceeded `engine_update_budget_seconds`.
    pub engine_update_over_budget: bool,
    /// New async tasks admitted this frame.
    pub async_tasks_admitted: usize,
    /// Candidate async tasks deferred by the admission budget this frame.
    pub async_tasks_deferred: usize,
    /// Terrain tasks admitted this frame.
    pub terrain_tasks_admitted: usize,
    /// Vector tasks admitted this frame.
    pub vector_tasks_admitted: usize,
    /// Vector bucket tasks admitted this frame.
    pub vector_bucket_tasks_admitted: usize,
    /// Decode tasks admitted this frame.
    pub decode_tasks_admitted: usize,
    /// Terrain tasks deferred this frame.
    pub terrain_tasks_deferred: usize,
    /// Vector tasks deferred this frame.
    pub vector_tasks_deferred: usize,
    /// Vector bucket tasks deferred this frame.
    pub vector_bucket_tasks_deferred: usize,
    /// Decode tasks deferred this frame.
    pub decode_tasks_deferred: usize,
    /// Terrain tasks still in flight after dispatch/poll.
    pub pending_terrain_tasks: usize,
    /// Per-layer vector tasks still in flight after dispatch/poll.
    pub pending_vector_tasks: usize,
    /// Per-tile vector bucket tasks still in flight after dispatch/poll.
    pub pending_vector_bucket_tasks: usize,
    /// Decode tasks still in flight after dispatch/poll.
    pub pending_decode_tasks: usize,
    /// Per-stage breakdown of the most recent `update_with_dt` invocation,
    /// in milliseconds (see docs/fix.md §5 / §6).
    pub engine_update_breakdown_ms: EngineUpdateBreakdownMs,
}

/// Per-stage wall-clock breakdown of one `MapState::update` invocation, in
/// milliseconds.  Captured when the synchronous tile-update path runs.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EngineUpdateBreakdownMs {
    /// Tile selection (visible set + ancestor retention).
    pub selection: f32,
    /// Request issuance (HTTP requests dispatched).
    pub request: f32,
    /// Cache maintenance (eviction, expiry sweep).
    pub cache: f32,
    /// Terrain mesh refresh.
    pub terrain: f32,
    /// Vector tessellation + symbol placement.
    pub vector: f32,
    /// Selection sub-bucket: tile-layer covering / view update.
    pub sel_tile: f32,
    /// Selection sub-bucket: terrain task gathering + dispatch.
    pub sel_terrain: f32,
    /// Selection sub-bucket: vector input gathering + dispatch.
    pub sel_vector: f32,
    /// Sub-bucket of `sel_vector`: `refresh_streamed_vector_layer_features()`
    /// — streamed-layer fingerprint scan plus the per-tile payload rebuild for
    /// changed layers (`build_streamed_vector_layer_payload`).
    pub vec_refresh: f32,
    /// Sub-bucket of `vec_refresh`: re-flattening changed streamed layers into
    /// a `FeatureCollection` (`rebuild_feature_inputs` +
    /// `set_features_with_provenance`) when `retain_flattened_features` holds.
    pub vec_flatten: f32,
    /// Sub-bucket of `sel_vector`: the per-layer dispatch loop and streamed
    /// vector-bucket dispatch that follow the refresh.
    pub vec_dispatch: f32,
    /// Sub-bucket of `sel_terrain`: `desired_terrain_tiles()` evaluation.
    pub terr_desired: f32,
    /// Sub-bucket of `sel_terrain`: `update_sources*` source bookkeeping.
    pub terr_sources: f32,
    /// Sub-bucket of `sel_terrain`: pipeline pre-filter + per-tile clone +
    /// `dispatch_terrain_with_budget`.
    pub terr_filter: f32,
    /// Sub-bucket of `sel_terrain`: `prune_terrain` pass.
    pub terr_prune: f32,
    /// Total visible terrain tiles considered this frame.
    pub terr_tiles_total: u32,
    /// Tiles that survived the `terrain_known` pre-filter and actually
    /// produced a `TerrainTaskInput` (elevation grid clone happened here).
    pub terr_tiles_dispatched: u32,
    /// Sub-bucket of `cache`: `AsyncDataPipeline::poll_*` calls (terrain,
    /// vector, vector buckets, decodes).
    pub cache_poll: f32,
    /// Sub-bucket of `cache`: decoded MVT tile promotion across all tile
    /// layers.
    pub cache_decode_promote: f32,
    /// Sub-bucket of `cache`: `collect_all_terrain` + assignment to
    /// `terrain_meshes`/`hillshade_rasters` (skipped on version-stable
    /// frames, see `last_terrain_cache_version`).
    pub cache_terrain: f32,
    /// Sub-bucket of `cache`: vector layer key resolution and result
    /// collection (`collect_vectors` + `collect_vector_buckets`).
    pub cache_vector: f32,
    /// Sub-bucket of `cache`: symbol placement on the main thread.
    pub cache_symbol: f32,
}

/// Event describing a change in the engine-managed scene world origin.
///
/// Emitted by [`MapState::origin_shift_since`] when the new origin has
/// drifted at least `threshold_meters` from the last sampled value.
/// Embedders that maintain scene-relative geometry (network meshes, agent
/// instances, debug overlays) can listen for this and apply `delta` to
/// their data instead of rebuilding from scratch (see `docs/fix.md` §9).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OriginShifted {
    /// Previously sampled scene origin (meters in the active projection).
    pub old: glam::DVec3,
    /// Newly sampled scene origin (meters in the active projection).
    pub new: glam::DVec3,
    /// `new - old` — apply the negation of this to relative geometry to
    /// re-anchor it to the new origin.
    pub delta: glam::DVec3,
}

/// Snapshot of the active tile-layer pipeline for debug/telemetry use.
#[derive(Debug, Clone, Default)]
pub struct TilePipelineDiagnostics {
    /// Name of the tile layer providing the snapshot.
    pub layer_name: String,
    /// Number of visible tiles in the layer's last visible set.
    pub visible_tiles: usize,
    /// Number of visible tiles with exact or fallback data loaded.
    pub visible_loaded_tiles: usize,
    /// Number of visible tiles currently using fallback imagery.
    pub visible_fallback_tiles: usize,
    /// Number of visible tiles with no imagery currently available.
    pub visible_missing_tiles: usize,
    /// Number of visible tiles rendered as overzoomed.
    pub visible_overzoomed_tiles: usize,
    /// Per-frame tile-selection stats from the last update.
    pub selection_stats: TileSelectionStats,
    /// Cumulative tile-manager counters.
    pub counters: TileManagerCounters,
    /// Current cache state counts.
    pub cache_stats: TileCacheStats,
    /// Optional source transport diagnostics.
    pub source_diagnostics: Option<TileSourceDiagnostics>,
    /// `visible_tiles / cache_capacity` — values approaching `1.0` indicate
    /// imminent thrashing.
    pub visible_to_cache_ratio: f64,
    /// `pending_entries / pending_cap` — values approaching `1.0` indicate
    /// pending pressure and signal that new requests may start being rejected.
    pub pending_pressure: f64,
    /// Rolling rate of pending-eviction cancellations per second.
    ///
    /// Computed by the engine across a sliding window. High values indicate
    /// the cache is too small for the visible-tile budget.
    pub request_churn_rate: f64,
    /// `true` when one of the thrash heuristics tripped this frame.
    ///
    /// Heuristics:
    ///   - `visible_to_cache_ratio >= 0.90`
    ///   - `request_churn_rate > 32.0` evictions/sec
    ///   - `cache_stats.evicted_desired > 0`
    pub thrash_detected: bool,
    /// Per-stage breakdown of the last engine update, in milliseconds.
    pub engine_update_breakdown_ms: EngineUpdateBreakdownMs,
    /// Approximate fraction of the viewport area covered by emitted tiles
    /// (sum of projected tile pixel areas / viewport pixel area).  Values above
    /// 1.0 indicate per-tile overlap (e.g. cross-fades).  See
    /// `docs/fix.md` §10.
    pub effective_screen_coverage: f32,
    /// Engine-recommended `expected_visible_tiles` for the current
    /// viewport, pitch, and observed selection statistics.  See
    /// `docs/fix.md` §11.
    pub recommended_visible_tiles: usize,
    /// `true` when the active `visible_tile_budget` / `max_visible_per_frame`
    /// has been undersized for the current viewport for several frames.
    ///
    /// Trips when, in a rolling window:
    ///   - `thrash_detected`,
    ///   - `selection_stats.dropped_by_draw_budget > 0`,
    ///   - or the engine update breaches its wall-time budget.
    pub visible_tile_budget_undersized: bool,
}

/// Configuration for camera-motion sampling and look-ahead prediction.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraVelocityConfig {
    /// Number of recent motion samples to retain.
    ///
    /// The effective velocity is computed from the oldest and newest retained
    /// samples, so larger windows smooth short spikes while smaller windows
    /// react more quickly to abrupt changes.
    pub sample_window: usize,
    /// Look-ahead time in seconds used to project the current pan motion.
    pub look_ahead_seconds: f64,
}

impl Default for CameraVelocityConfig {
    fn default() -> Self {
        Self {
            sample_window: 6,
            look_ahead_seconds: 0.5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct CameraMotionSample {
    time_seconds: f64,
    target_world: glam::DVec2,
}

/// Smoothed camera pan state derived from recent update frames.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraMotionState {
    /// Smoothed pan velocity in Web Mercator meters per second.
    pub pan_velocity_world: glam::DVec2,
    /// Predicted camera target in Web Mercator meters after the configured
    /// look-ahead interval.
    pub predicted_target_world: glam::DVec2,
    /// Predicted viewport bounds translated by the same look-ahead motion.
    pub predicted_viewport_bounds: WorldBounds,
}

impl Default for CameraMotionState {
    fn default() -> Self {
        let zero = WorldCoord::new(0.0, 0.0, 0.0);
        Self {
            pan_velocity_world: glam::DVec2::ZERO,
            predicted_target_world: glam::DVec2::ZERO,
            predicted_viewport_bounds: WorldBounds::new(zero, zero),
        }
    }
}

// ---------------------------------------------------------------------------
// MapState
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct VectorElevationContextCacheEntry {
    data_generation: u64,
    terrain_signature: TerrainElevationSignature,
    samples: Vec<(GeoCoord, f64)>,
    fallback_to_flat: bool,
    fingerprint: u64,
}

/// The central state object consumed by renderers each frame.
///
/// Owns the camera, layer stack, terrain manager, camera animator,
/// and all per-frame derived data (zoom level, viewport bounds,
/// frustum, mesh caches).
///
/// # Field visibility
///
/// All fields are private.  Use accessor methods for reads and
/// targeted setters for writes:
///
/// | Need | Method |
/// |------|--------|
/// | Read camera | [`camera()`](Self::camera) |
/// | Set viewport size | [`set_viewport`](Self::set_viewport) |
/// | Set camera target | [`set_camera_target`](Self::set_camera_target) |
/// | Set camera distance | [`set_camera_distance`](Self::set_camera_distance) |
/// | Set camera pitch/yaw | [`set_camera_pitch`](Self::set_camera_pitch), [`set_camera_yaw`](Self::set_camera_yaw) |
/// | Toggle projection | [`set_camera_mode`](Self::set_camera_mode) |
/// | Set camera FOV | [`set_camera_fov_y`](Self::set_camera_fov_y) |
/// | Read constraints | [`constraints()`](Self::constraints) |
/// | Set max pitch | [`set_max_pitch`](Self::set_max_pitch) |
/// | Add a layer | [`push_layer`](Self::push_layer) |
/// | Read layers | [`layers()`](Self::layers) |
/// | Read vector meshes | [`vector_meshes()`](Self::vector_meshes) |
/// | Read model instances | [`model_instances()`](Self::model_instances) |
/// | Dispatch input | [`handle_input`](Self::handle_input) |
/// | Animate camera | [`fly_to`](Self::fly_to) |
/// | Check animator | [`animator()`](Self::animator) |
/// | Replace terrain | [`set_terrain`](Self::set_terrain) |
/// | Read terrain state | [`terrain()`](Self::terrain) |
pub struct MapState {
    // -- Inputs -----------------------------------------------------------
    /// Camera controlling the view (target, orbit params, projection).
    camera: Camera,

    /// Per-frame clamps applied to the camera by [`CameraController`](crate::CameraController).
    constraints: CameraConstraints,

    /// Ordered layer stack (rendered bottom-to-top).
    pub(crate) layers: LayerStack,

    /// Optional style/runtime document that produced the current layer stack.
    style: Option<MapStyle>,

    /// Terrain elevation manager.
    pub(crate) terrain: TerrainManager,

    /// Camera animator for smooth zoom, rotation, and pan momentum.
    animator: CameraAnimator,

    // -- Animation-aware data update throttle ------------------------------
    /// Minimum interval (seconds) between heavy layer updates (terrain
    /// meshing, vector tessellation, symbol placement, model collection)
    /// while a coordinated camera animation (fly-to / ease-to) is active.
    ///
    /// Tile layer updates (HTTP response polling, visible tile selection,
    /// and tile request issuing) always run every frame regardless of this
    /// interval, since they are lightweight and essential for keeping the
    /// visible tile set in sync with the camera.
    ///
    /// Default: `0.15` (~6-7 heavy data updates per second during animation).
    /// Set to `0.0` to disable throttling (matches the MapLibre model of
    /// updating every frame, but may cause stutter with heavy layers).
    ///
    /// **Note:** When an async task pool is active (see
    /// [`set_task_pool`](Self::set_task_pool)), this interval is ignored
    /// because dispatch + poll is cheap regardless of animation state.
    data_update_interval: f64,

    /// Accumulated time since the last full data update during animation.
    data_update_elapsed: f64,

    /// Minimum interval (seconds) between tile-layer selection updates
    /// while a coordinated camera animation (fly-to / ease-to) is active.
    ///
    /// Default `0.0` -- tile selection runs every frame, matching the
    /// historical behaviour.  Set to a positive value (e.g. `0.05`) to
    /// reduce per-frame selection cost during long fly-to arcs where the
    /// raw candidate count is large (zoom-out apex).  A full selection +
    /// catch-up tick is always issued on the frame the animation ends.
    ///
    /// Applied on both the synchronous and async data paths.  Async result
    /// polling still runs every frame; only new tile/source selection and
    /// request dispatch are throttled.
    selection_update_interval: f64,

    /// Accumulated time since the last tile-layer selection during animation.
    selection_update_elapsed: f64,

    // -- Async retained data pipeline ------------------------------------
    /// Optional async data pipeline for offloading heavy CPU work.
    ///
    /// When set, `update_with_dt` dispatches terrain/vector/symbol work
    /// to background tasks and polls completed results each frame, matching
    /// the MapLibre/Mapbox web worker model.
    ///
    /// When `None`, the engine falls back to synchronous inline execution.
    async_pipeline: Option<AsyncDataPipeline>,

    /// Core engine frame-budget and async admission policy.
    frame_budget_config: FrameBudgetConfig,

    /// Diagnostics captured during the most recent update.
    frame_budget_diagnostics: FrameBudgetDiagnostics,

    /// Sliding window of (timestamp_seconds, evicted_pending_count) used to
    /// compute the rolling request churn rate (see docs/fix.md §4).
    churn_samples: std::collections::VecDeque<(f64, u64)>,
    /// Monotonic clock accumulator (in seconds) used to time-stamp churn samples.
    churn_clock_seconds: f64,
    /// Most recent observed engine-update breakdown stages (for §5 visibility).
    pending_engine_update_breakdown_ms: EngineUpdateBreakdownMs,
    /// Last time an `engine update over budget` warning was logged.  Used to
    /// throttle log spam to ~1 Hz when frames are persistently above the WARN threshold.
    last_over_budget_log_instant: Option<std::time::Instant>,
    /// Count of WARN-threshold over-budget frames suppressed since the last logged warning.
    suppressed_over_budget_frames: u32,
    /// Timestamps of recent over-budget frames within `OVER_BUDGET_WINDOW`.
    /// Used to suppress isolated single-frame hitches (GC, OS scheduling,
    /// async drops) and only WARN when the engine is sustained over budget.
    recent_over_budget_events: std::collections::VecDeque<std::time::Instant>,
    /// Rolling count of recent frames in which the visible-tile budget
    /// looked undersized (`thrash_detected`, `dropped_by_draw_budget > 0`,
    /// or the engine update breached its wall-time budget).  Used by
    /// `TilePipelineDiagnostics::visible_tile_budget_undersized`.  See
    /// `docs/fix.md` §11.
    budget_undersized_recent_frames: u32,

    // -- Per-frame derived state (private, recomputed by update) -----------
    /// Current integer zoom level (derived from `camera.meters_per_pixel()`).
    zoom_level: u8,

    /// Viewport bounding box in Web Mercator world space.
    viewport_bounds: WorldBounds,

    /// Viewport bounding box in the active planar scene projection.
    scene_viewport_bounds: WorldBounds,

    /// View frustum planes (derived from the camera VP matrix).
    frustum: Option<Frustum>,

    /// Terrain meshes produced during this frame's `update()`.
    terrain_meshes: Arc<Vec<TerrainMeshData>>,

    /// Last `AsyncDataPipeline::terrain_cache_version()` observed when
    /// `terrain_meshes`/`hillshade_rasters` were last rebuilt. Lets
    /// `poll_completed_results` skip the per-frame O(N) clone of every
    /// cached terrain mesh when the cache hasn't changed since last frame.
    pub(super) last_terrain_cache_version: u64,

    /// Manual terrain output override to apply after the next update cycle.
    pending_terrain_meshes: Option<Arc<Vec<TerrainMeshData>>>,

    /// Prepared hillshade rasters for the last `update()`.
    hillshade_rasters: Arc<Vec<PreparedHillshadeRaster>>,

    /// Visible tiles produced by the tile layer (or set externally).
    visible_tiles: Arc<Vec<VisibleTile>>,

    /// Cached result of [`desired_terrain_tiles`](Self::desired_terrain_tiles)
    /// keyed by a fingerprint of (camera pose, viewport, visible tiles Arc
    /// identity, zoom, cache cap, terrain-enabled).  On stationary frames the
    /// inputs don't change and the (expensive) selection recomputation is
    /// skipped entirely — `desired_terrain_tiles` returns a cheap clone of
    /// the cached vector.  Invalidated automatically when any input changes.
    pub(super) desired_terrain_cache: Option<crate::map_state::tile_selection::DesiredTerrainCache>,

    /// Cached result of
    /// [`cached_shared_covering_tiles`](Self::cached_shared_covering_tiles)
    /// keyed by a fingerprint of the pitch-aware covering inputs (covering
    /// camera, covering options, frustum planes).  At steep pitch the
    /// covering traversal reaches the horizon and costs tens of milliseconds;
    /// this cache skips the recomputation on stationary frames and throttles
    /// it to ~10 Hz while the camera moves, exactly like
    /// [`desired_terrain_cache`](Self::desired_terrain_cache).
    pub(super) covering_tiles_cache: Option<crate::map_state::tile_selection::CoveringTilesCache>,

    /// In-flight background covering-tiles traversal, if any.
    ///
    /// At most one runs at a time.  Its completed result is swapped into
    /// [`covering_tiles_cache`](Self::covering_tiles_cache) on a later frame,
    /// so the pitch-aware quadtree descent never blocks the engine update.
    /// Only populated when an async task pool is active; in synchronous mode
    /// the covering is computed inline.
    pub(super) covering_tiles_task: Option<
        Box<dyn crate::async_data::DataTaskResultReceiver<crate::async_data::CoveringTaskOutput>>,
    >,

    // -- Per-frame layer output -------------------------------------------
    /// Tessellated vector meshes from the last `update()`.
    pub(crate) vector_meshes: Arc<Vec<VectorMeshData>>,

    /// Last async vector cache version used to materialize `vector_meshes`.
    pub(super) last_vector_cache_version: u64,

    /// Stable signature of the local vector keys and streamed bucket keys used
    /// to materialize `vector_meshes` for `last_vector_cache_version`.
    pub(super) last_vector_collect_signature: u64,

    /// Symbol candidates collected with `vector_meshes`. Kept separately so
    /// stable frames can rerun placement without cloning candidates out of the
    /// retained async caches.
    vector_symbol_candidates: Arc<Vec<SymbolCandidate>>,

    /// Manual vector output override to apply after the next update cycle.
    pending_vector_meshes: Option<Arc<Vec<VectorMeshData>>>,

    /// 3D model instances collected from all visible
    /// [`ModelLayer`](crate::layers::ModelLayer)s during the last `update()`.
    pub(crate) model_instances: Arc<Vec<ModelInstance>>,

    /// Manual model output override to apply after the next update cycle.
    pending_model_instances: Option<Arc<Vec<ModelInstance>>>,

    /// Placed symbols after collision resolution.
    placed_symbols: Arc<Vec<PlacedSymbol>>,

    /// Symbol asset dependency state derived from placed symbols.
    symbol_assets: SymbolAssetRegistry,

    /// Stateful symbol placement engine.
    symbol_placement: SymbolPlacementEngine,

    /// Mutable per-feature state keyed by source id and feature id.
    feature_state: HashMap<FeatureStateId, FeatureState>,

    /// Monotonic generation bumped whenever mutable feature state changes.
    feature_state_generation: u64,

    /// Per-source feature-state generations. State-driven vector layers use
    /// this in cache keys so idle frames do not sort/hash every feature id.
    feature_state_source_generations: HashMap<String, u64>,

    /// Hidden style-owned streamed vector source runtimes keyed by source id.
    streamed_vector_sources: HashMap<String, crate::layers::TileLayer>,

    /// Last per-style-layer streamed vector fingerprint used to detect data changes.
    streamed_vector_layer_fingerprints: HashMap<String, u64>,

    /// Tracks the last-dispatched `data_generation` for each local (non-streamed)
    /// VectorLayer so the async pipeline can detect feature changes and re-tessellate.
    local_vector_dispatch_generations: HashMap<String, u64>,

    /// Per-layer cache of the most recently computed elevation-context result
    /// from `vector_elevation_context_for_features`.  Skips the
    /// O(n_features × n_coords) `elevation_at` scan when neither feature data
    /// nor terrain sampling inputs changed since the last frame.
    vector_elevation_context_cache: HashMap<String, VectorElevationContextCacheEntry>,

    /// Tile-owned query payloads for streamed vector style layers.
    streamed_vector_query_payloads: HashMap<String, Vec<TileQueryPayload>>,

    /// Per-layer, per-tile input fingerprints recorded alongside
    /// [`streamed_vector_query_payloads`].  A tile's built payload depends only
    /// on its own decoded content, the source-layer/filter selection, and the
    /// zoom band, so an unchanged fingerprint lets the next refresh reuse the
    /// previously built [`TileQueryPayload`] by move instead of re-cloning every
    /// feature geometry. This is what keeps a camera tilt — which only shifts
    /// the visible tile set at the horizon — from re-cloning the entire basemap.
    streamed_vector_tile_input_fingerprints: HashMap<String, HashMap<TileId, u64>>,

    /// Tile-owned symbol query payloads grouped by style layer.
    streamed_symbol_query_payloads: HashMap<String, Vec<SymbolQueryPayload>>,

    /// Tile-owned symbol dependency payloads grouped by style layer.
    streamed_symbol_dependency_payloads: HashMap<String, Vec<SymbolDependencyPayload>>,

    /// Streamed symbol layers that must regenerate on the next update.
    dirty_streamed_symbol_layers: HashSet<String>,

    /// Streamed symbol tiles that must regenerate on the next update.
    dirty_streamed_symbol_tiles: HashMap<String, HashSet<TileId>>,

    /// Visualization overlays collected from the layer stack.
    visualization_overlays: Arc<Vec<crate::visualization::VisualizationOverlay>>,

    /// Image overlays collected from the layer stack.
    image_overlays: Arc<Vec<crate::layers::ImageOverlayData>>,

    /// Active placeholder style applied to loading tiles.
    placeholder_style: PlaceholderStyle,

    /// Loading placeholders from the last update.
    loading_placeholders: Arc<Vec<LoadingPlaceholder>>,

    /// Monotonic time accumulator (seconds) for placeholder animation.
    placeholder_time: f64,

    /// Optional engine-owned interaction manager for automatic hover/leave/click
    /// lifecycle bookkeeping. Set via [`set_interaction_manager`](Self::set_interaction_manager).
    interaction_manager: Option<crate::interaction_manager::InteractionManager>,

    /// Sync-path per-layer vector tessellation cache.
    ///
    /// When no async pipeline is active, [`update_heavy_layers`](Self::update_heavy_layers)
    /// stores the most recent tessellation result per layer here and reuses it
    /// when neither the style, the feature data, nor the projection have changed.
    sync_vector_cache: HashMap<SyncVectorCacheKey, SyncVectorCacheEntry>,

    /// Cross-source tile request coordinator.
    ///
    /// Distributes a global per-frame request budget among raster, vector,
    /// and terrain tile sources so they don't compete for bandwidth.
    /// See [`TileRequestCoordinator`] for details.
    request_coordinator: TileRequestCoordinator,

    /// Camera-motion sampling and look-ahead configuration.
    camera_velocity_config: CameraVelocityConfig,

    /// Monotonic clock used for camera-motion sampling.
    camera_motion_time_seconds: f64,

    /// Recent camera-target samples in Web Mercator world space.
    camera_motion_samples: VecDeque<CameraMotionSample>,

    /// Smoothed camera pan velocity and translated viewport prediction.
    camera_motion_state: CameraMotionState,

    /// Per-frame fractional zoom delta used for zoom-direction prefetch.
    camera_zoom_delta: f64,

    /// Previous fractional zoom sample for zoom-direction tracking.
    previous_fractional_zoom: Option<f64>,

    /// Optional navigation route polyline for route-aware tile prefetch.
    ///
    /// When set, the tile update loop speculatively prefetches tiles along
    /// this route ahead of the camera position, spending any remaining
    /// speculative budget after viewport and zoom-direction prefetch.
    prefetch_route: Option<Vec<GeoCoord>>,

    /// `true` when the current `prefetch_route` was installed by
    /// [`Self::fly_to`] / [`Self::ease_to`] (so it should be cleared on
    /// animation end).  `false` when the user installed it directly via
    /// [`Self::set_prefetch_route`] (caller is responsible for clearing).
    prefetch_route_auto: bool,

    /// Callback-based event subscription emitter.
    ///
    /// Events drained from the [`InteractionManager`] are dispatched to
    /// registered listeners each frame, in addition to being available
    /// via the poll-based [`drain_events`] path.
    event_emitter: crate::event_emitter::EventEmitter,

    /// Multi-touch gesture recognizer.
    ///
    /// Converts raw [`TouchContact`](crate::input::TouchContact) events
    /// into pan / zoom / rotate [`InputEvent`]s.
    gesture_recognizer: crate::gesture::GestureRecognizer,

    /// Optional user fog/atmosphere override.
    fog_config: Option<crate::style::FogConfig>,

    /// Master enable flag for atmospheric fog.
    ///
    /// When `false`, [`Self::computed_fog`] is forced to a zero-density,
    /// background-tinted result regardless of `fog_config` or style fog,
    /// so renderers draw no atmospheric haze.  Defaults to `true`.
    auto_fog_enabled: bool,

    /// Pre-computed fog parameters for the current frame.
    computed_fog: crate::style::ComputedFog,

    /// Optional user lighting override.
    light_config: Option<crate::style::LightConfig>,

    /// Pre-computed lighting parameters for the current frame.
    computed_lighting: crate::style::ComputedLighting,

    /// Pre-computed shadow cascade parameters for the current frame.
    computed_shadow: crate::style::ComputedShadow,

    /// Optional user sky/atmosphere override.
    sky_config: Option<crate::style::SkyConfig>,

    /// Pre-computed sky parameters for the current frame.
    computed_sky: crate::style::ComputedSky,

    // -- Precipitation / weather ------------------------------------------
    /// Optional rain configuration override.
    rain_config: Option<crate::style::PrecipitationConfig>,
    /// Optional snow configuration override.
    snow_config: Option<crate::style::PrecipitationConfig>,
    /// Pre-computed rain parameters for the current frame.
    computed_rain: crate::style::ComputedPrecipitation,
    /// Pre-computed snow parameters for the current frame.
    computed_snow: crate::style::ComputedPrecipitation,
    /// Accumulated precipitation time in seconds (for GPU animation).
    precipitation_time: f64,

    // -- Raster-particle flow field ---------------------------------------
    /// Optional raster-particle configuration override.
    raster_particle_config: Option<crate::style::RasterParticleConfig>,
    /// Optional flow field data for raster-particle visualization.
    flow_field: Option<std::sync::Arc<crate::style::FlowField>>,
    /// Pre-computed raster-particle parameters for the current frame.
    computed_raster_particle: crate::style::ComputedRasterParticle,
    /// Accumulated raster-particle time in seconds (for GPU animation).
    raster_particle_time: f64,

    // -- Style transitions ------------------------------------------------
    /// Monotonic accumulated time (seconds) for style transitions.
    style_time: f64,

    /// Per-layer transition state for paint-property interpolation.
    layer_transitions:
        std::collections::HashMap<crate::style::StyleLayerId, crate::style::LayerTransitionState>,
}

// ---------------------------------------------------------------------------
// Default
// ---------------------------------------------------------------------------

impl Default for MapState {
    fn default() -> Self {
        let zero = WorldCoord::new(0.0, 0.0, 0.0);
        Self {
            camera: Camera::default(),
            constraints: CameraConstraints::default(),
            layers: LayerStack::new(),
            style: None,
            terrain: TerrainManager::new(TerrainConfig::default(), 256),
            animator: CameraAnimator::new(),
            data_update_interval: 0.15,
            data_update_elapsed: 0.0,
            selection_update_interval: 0.0,
            selection_update_elapsed: 0.0,
            async_pipeline: None,
            frame_budget_config: FrameBudgetConfig::default(),
            frame_budget_diagnostics: FrameBudgetDiagnostics::default(),
            churn_samples: std::collections::VecDeque::new(),
            churn_clock_seconds: 0.0,
            pending_engine_update_breakdown_ms: EngineUpdateBreakdownMs::default(),
            last_over_budget_log_instant: None,
            suppressed_over_budget_frames: 0,
            recent_over_budget_events: std::collections::VecDeque::new(),
            budget_undersized_recent_frames: 0,
            zoom_level: 0,
            viewport_bounds: WorldBounds::new(zero, zero),
            scene_viewport_bounds: WorldBounds::new(zero, zero),
            frustum: None,
            terrain_meshes: Arc::new(Vec::new()),
            last_terrain_cache_version: 0,
            pending_terrain_meshes: None,
            hillshade_rasters: Arc::new(Vec::new()),
            visible_tiles: Arc::new(Vec::new()),
            desired_terrain_cache: None,
            covering_tiles_cache: None,
            covering_tiles_task: None,
            vector_meshes: Arc::new(Vec::new()),
            last_vector_cache_version: u64::MAX,
            last_vector_collect_signature: 0,
            vector_symbol_candidates: Arc::new(Vec::new()),
            pending_vector_meshes: None,
            model_instances: Arc::new(Vec::new()),
            pending_model_instances: None,
            placed_symbols: Arc::new(Vec::new()),
            symbol_assets: SymbolAssetRegistry::new(),
            symbol_placement: SymbolPlacementEngine::new(),
            feature_state: HashMap::new(),
            feature_state_generation: 0,
            feature_state_source_generations: HashMap::new(),
            streamed_vector_sources: HashMap::new(),
            streamed_vector_layer_fingerprints: HashMap::new(),
            local_vector_dispatch_generations: HashMap::new(),
            vector_elevation_context_cache: HashMap::new(),
            streamed_vector_query_payloads: HashMap::new(),
            streamed_vector_tile_input_fingerprints: HashMap::new(),
            streamed_symbol_query_payloads: HashMap::new(),
            streamed_symbol_dependency_payloads: HashMap::new(),
            dirty_streamed_symbol_layers: HashSet::new(),
            dirty_streamed_symbol_tiles: HashMap::new(),
            visualization_overlays: Arc::new(Vec::new()),
            image_overlays: Arc::new(Vec::new()),
            placeholder_style: PlaceholderStyle::default(),
            loading_placeholders: Arc::new(Vec::new()),
            placeholder_time: 0.0,
            interaction_manager: None,
            sync_vector_cache: HashMap::new(),
            request_coordinator: TileRequestCoordinator::default(),
            camera_velocity_config: CameraVelocityConfig::default(),
            camera_motion_time_seconds: 0.0,
            camera_motion_samples: VecDeque::new(),
            camera_motion_state: CameraMotionState::default(),
            camera_zoom_delta: 0.0,
            previous_fractional_zoom: None,
            prefetch_route: None,
            prefetch_route_auto: false,
            event_emitter: crate::event_emitter::EventEmitter::new(),
            gesture_recognizer: crate::gesture::GestureRecognizer::new(),
            fog_config: None,
            auto_fog_enabled: true,
            computed_fog: crate::style::ComputedFog::default(),
            light_config: None,
            computed_lighting: crate::style::ComputedLighting::default(),
            computed_shadow: crate::style::ComputedShadow::default(),
            sky_config: None,
            computed_sky: crate::style::ComputedSky::default(),
            rain_config: None,
            snow_config: None,
            computed_rain: crate::style::ComputedPrecipitation::default(),
            computed_snow: crate::style::ComputedPrecipitation::default(),
            precipitation_time: 0.0,
            raster_particle_config: None,
            flow_field: None,
            computed_raster_particle: crate::style::ComputedRasterParticle::default(),
            raster_particle_time: 0.0,
            style_time: 0.0,
            layer_transitions: std::collections::HashMap::new(),
        }
    }
}

fn ensure_vector_elevation_context_cache_entry(
    terrain: &TerrainManager,
    cache: &mut HashMap<String, VectorElevationContextCacheEntry>,
    layer_id: &str,
    data_generation: u64,
    features: &FeatureCollection,
) {
    let terrain_signature = terrain.elevation_signature();
    let cache_hit = cache.get(layer_id).is_some_and(|entry| {
        entry.data_generation == data_generation && entry.terrain_signature == terrain_signature
    });
    if cache_hit {
        return;
    }

    let (samples, fallback_to_flat, fingerprint) =
        picking::vector_elevation_context_for_features(features, terrain);
    cache.insert(
        layer_id.to_owned(),
        VectorElevationContextCacheEntry {
            data_generation,
            terrain_signature,
            samples,
            fallback_to_flat,
            fingerprint,
        },
    );
}

pub(crate) fn vector_elevation_context_fingerprint(
    terrain: &TerrainManager,
    cache: &mut HashMap<String, VectorElevationContextCacheEntry>,
    layer_id: &str,
    data_generation: u64,
    features: &FeatureCollection,
) -> u64 {
    ensure_vector_elevation_context_cache_entry(
        terrain,
        cache,
        layer_id,
        data_generation,
        features,
    );
    cache
        .get(layer_id)
        .expect("vector elevation context cache entry must exist after ensure")
        .fingerprint
}

pub(crate) fn vector_elevation_context_owned(
    terrain: &TerrainManager,
    cache: &mut HashMap<String, VectorElevationContextCacheEntry>,
    layer_id: &str,
    data_generation: u64,
    features: &FeatureCollection,
) -> (Vec<(GeoCoord, f64)>, bool, u64) {
    ensure_vector_elevation_context_cache_entry(
        terrain,
        cache,
        layer_id,
        data_generation,
        features,
    );
    let entry = cache
        .get(layer_id)
        .expect("vector elevation context cache entry must exist after ensure");
    (
        entry.samples.clone(),
        entry.fallback_to_flat,
        entry.fingerprint,
    )
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

impl MapState {
    /// Create a new map state with default camera and no terrain.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a map state with terrain support.
    ///
    /// # Arguments
    ///
    /// - `terrain_config` -- Terrain settings (enabled flag, mesh resolution,
    ///   elevation source, vertical exaggeration, skirt depth).
    /// - `terrain_cache_size` -- Maximum number of elevation grids to keep
    ///   in the LRU cache.
    pub fn with_terrain(terrain_config: TerrainConfig, terrain_cache_size: usize) -> Self {
        Self {
            terrain: TerrainManager::new(terrain_config, terrain_cache_size),
            ..Self::default()
        }
    }

    // -- Accessors (derived state) ----------------------------------------

    /// Current integer zoom level (0-22).
    ///
    /// Derived from [`Camera::meters_per_pixel`] during [`update`](Self::update).
    /// Returns `0` before the first update.
    #[inline]
    pub fn zoom_level(&self) -> u8 {
        self.zoom_level
    }

    /// Continuous fractional zoom level (e.g. `8.73`).
    ///
    /// Derived from [`Camera::near_meters_per_pixel`] using the same
    /// formula as [`zoom_level`](Self::zoom_level), but without rounding
    /// to an integer.  Useful for debug displays and smooth zoom
    /// interpolation.
    #[inline]
    pub fn fractional_zoom(&self) -> f64 {
        let mpp = self.camera.near_meters_per_pixel();
        if mpp <= 0.0 || !mpp.is_finite() {
            return MAX_ZOOM as f64;
        }
        (WGS84_CIRCUMFERENCE / (mpp * TILE_PX))
            .log2()
            .clamp(0.0, MAX_ZOOM as f64)
    }

    /// Viewport bounding box in Web Mercator world space from the last
    /// [`update`](Self::update).
    ///
    /// Includes an overscan margin for tile prefetching.
    #[inline]
    pub fn viewport_bounds(&self) -> &WorldBounds {
        &self.viewport_bounds
    }

    /// Read-only access to the camera-motion prediction configuration.
    #[inline]
    pub fn camera_velocity_config(&self) -> &CameraVelocityConfig {
        &self.camera_velocity_config
    }

    /// Replace the camera-motion prediction configuration.
    pub fn set_camera_velocity_config(&mut self, config: CameraVelocityConfig) {
        self.camera_velocity_config = config;
        self.trim_camera_motion_samples();
        self.recompute_camera_motion_state();
    }

    /// Smoothed camera pan velocity and translated viewport prediction.
    #[inline]
    pub fn camera_motion_state(&self) -> &CameraMotionState {
        &self.camera_motion_state
    }

    /// Predicted viewport bounds after the configured look-ahead interval.
    #[inline]
    pub fn predicted_viewport_bounds(&self) -> &WorldBounds {
        &self.camera_motion_state.predicted_viewport_bounds
    }

    /// Viewport bounding box in the active planar scene projection.
    #[inline]
    pub fn scene_viewport_bounds(&self) -> &WorldBounds {
        &self.scene_viewport_bounds
    }

    /// View frustum from the last [`update`](Self::update).
    ///
    /// `None` only before the first `update()` call.
    #[inline]
    pub fn frustum(&self) -> Option<&Frustum> {
        self.frustum.as_ref()
    }

    /// Renderer/world origin used by the current raster/terrain render path.
    ///
    /// This remains Web Mercator backed for the current raster/terrain stack,
    /// even when the camera itself uses a different planar projection.
    #[inline]
    pub fn renderer_world_origin(&self) -> glam::DVec3 {
        let (x, y) = self.mercator_camera_world();
        glam::DVec3::new(x, y, 0.0)
    }

    /// Active scene origin in the camera's currently selected planar
    /// projection.
    ///
    /// Projection-specialized geometry paths such as terrain, vectors,
    /// symbols, models, and Bevy geo-entities should use this origin so
    /// their world coordinates remain aligned under non-Mercator planar
    /// projections.
    #[inline]
    pub fn scene_world_origin(&self) -> glam::DVec3 {
        self.camera.target_world()
    }

    /// Return an [`OriginShifted`] describing the change between the
    /// last sampled `scene_world_origin` and the current one, if it
    /// crossed the `threshold_meters` (squared) distance.
    ///
    /// Embedders that maintain scene-relative geometry can use this to
    /// incrementally translate their data instead of rebuilding it from
    /// scratch every time the origin moves (see `docs/fix.md` §9).
    pub fn origin_shift_since(
        &self,
        last_origin: glam::DVec3,
        threshold_meters: f64,
    ) -> Option<OriginShifted> {
        let now = self.scene_world_origin();
        let delta = now - last_origin;
        if delta.length_squared() >= threshold_meters * threshold_meters {
            Some(OriginShifted {
                old: last_origin,
                new: now,
                delta,
            })
        } else {
            None
        }
    }

    /// Terrain meshes produced during the last [`update`](Self::update).
    ///
    /// Empty when terrain is disabled or no elevation data is cached.
    #[inline]
    pub fn terrain_meshes(&self) -> &[TerrainMeshData] {
        &self.terrain_meshes
    }

    /// Prepared DEM-derived hillshade rasters from the last update.
    #[inline]
    pub fn hillshade_rasters(&self) -> &[PreparedHillshadeRaster] {
        &self.hillshade_rasters
    }

    /// Visible tiles from the last [`update`](Self::update).
    #[inline]
    pub fn visible_tiles(&self) -> &[VisibleTile] {
        &self.visible_tiles
    }

    /// Loading placeholders from the last [`update`](Self::update).
    ///
    /// One entry per visible tile that has no data yet.  Empty when all
    /// visible tiles are loaded.
    #[inline]
    pub fn loading_placeholders(&self) -> &[LoadingPlaceholder] {
        &self.loading_placeholders
    }

    /// Active placeholder style.
    #[inline]
    pub fn placeholder_style(&self) -> &PlaceholderStyle {
        &self.placeholder_style
    }

    /// Replace the placeholder style.
    pub fn set_placeholder_style(&mut self, style: PlaceholderStyle) {
        self.placeholder_style = style;
    }

    /// Read-only access to the cross-source tile request coordinator's
    /// most recent diagnostics.
    pub fn coordinator_stats(&self) -> &CoordinatorStats {
        self.request_coordinator.stats()
    }

    /// Read-only access to the cross-source coordinator configuration.
    pub fn coordinator_config(&self) -> &CoordinatorConfig {
        self.request_coordinator.config()
    }

    /// Replace the cross-source coordinator configuration.
    ///
    /// Takes effect on the next frame.  Set `global_request_budget` to
    /// 0 to disable coordination entirely.
    pub fn set_coordinator_config(&mut self, config: CoordinatorConfig) {
        self.request_coordinator.set_config(config);
    }

    /// Set an optional navigation route for route-aware tile prefetch.
    ///
    /// When set, the tile update loop will speculatively prefetch tiles
    /// along the route ahead of the current camera position, spending
    /// remaining speculative budget after viewport-prediction and
    /// zoom-direction prefetch.
    ///
    /// The route should be a polyline of geographic coordinates ordered
    /// from origin to destination.  Pass an empty slice or call
    /// [`clear_prefetch_route`](Self::clear_prefetch_route) to disable.
    pub fn set_prefetch_route(&mut self, route: Vec<GeoCoord>) {
        if route.len() < 2 {
            self.prefetch_route = None;
        } else {
            self.prefetch_route = Some(route);
        }
        // User-initiated installation; engine must not auto-clear it.
        self.prefetch_route_auto = false;
    }

    /// Clear the navigation route used for route-aware tile prefetch.
    pub fn clear_prefetch_route(&mut self) {
        self.prefetch_route = None;
        self.prefetch_route_auto = false;
    }

    /// Read-only access to the active prefetch route, if any.
    #[inline]
    pub fn prefetch_route(&self) -> Option<&[GeoCoord]> {
        self.prefetch_route.as_deref()
    }

    /// Return a diagnostics snapshot for the first visible tile layer, if any.
    pub fn tile_pipeline_diagnostics(&self) -> Option<TilePipelineDiagnostics> {
        use crate::layers::TileLayer;

        for layer in self.layers.iter() {
            if !layer.visible() {
                continue;
            }
            let Some(tile_layer) = layer.as_any().downcast_ref::<TileLayer>() else {
                continue;
            };

            let visible = tile_layer.visible_tiles();
            let visible_loaded_tiles = visible
                .tiles
                .iter()
                .filter(|tile| tile.data.is_some())
                .count();
            let visible_fallback_tiles = visible
                .tiles
                .iter()
                .filter(|tile| tile.is_fallback() && tile.data.is_some())
                .count();
            let visible_missing_tiles = visible
                .tiles
                .iter()
                .filter(|tile| tile.data.is_none())
                .count();
            let visible_overzoomed_tiles = visible
                .tiles
                .iter()
                .filter(|tile| tile.is_overzoomed())
                .count();

            let cache_stats = tile_layer.cache_stats();
            let counters = tile_layer.counters().clone();
            let cache_capacity = tile_layer.cache_capacity();
            let visible_to_cache_ratio = if cache_capacity > 0 {
                visible.len() as f64 / cache_capacity as f64
            } else {
                0.0
            };
            let pending_pressure = {
                let cap = (cache_capacity / 4).max(1) as f64;
                (cache_stats.pending_entries as f64 / cap).min(1.0)
            };
            let request_churn_rate = self.churn_rate_per_second();
            let thrash_detected = visible_to_cache_ratio >= 0.90
                || request_churn_rate > 32.0
                || cache_stats.evicted_desired > 0;

            // Effective screen coverage: Σ(tile_pixel_area) / viewport_area.
            // Uses the camera's flat tile view when available so the figure
            // tracks projected on-screen tile footprints (see docs/fix.md §10).
            let (effective_screen_coverage, recommended_visible_tiles) = if let Some(view) =
                self.camera.flat_tile_view()
            {
                let vw = view.viewport_width.max(1);
                let vh = view.viewport_height.max(1);
                let viewport_area = (vw as f32) * (vh as f32);
                let coverage = if viewport_area > 0.0 {
                    let total: f32 = visible
                        .tiles
                        .iter()
                        .map(|t| view.tile_screen_pixel_area(&t.target))
                        .sum();
                    total / viewport_area
                } else {
                    0.0
                };
                // Pitch-aware horizon fill factor: steeper pitch = more
                // tiles fanning toward the horizon (see docs/fix.md §11).
                let pitch = self.camera.pitch().abs();
                let fill = if pitch > 0.7 {
                    1.6
                } else if pitch > 0.4 {
                    1.3
                } else {
                    1.0
                };
                let rec =
                    crate::tile_manager::recommended_expected_visible_tiles(vw, vh, 192.0, fill);
                (coverage, rec)
            } else {
                (0.0, 0usize)
            };

            let visible_tile_budget_undersized = self.budget_undersized_recent_frames >= 15;

            return Some(TilePipelineDiagnostics {
                layer_name: tile_layer.name().to_owned(),
                visible_tiles: visible.len(),
                visible_loaded_tiles,
                visible_fallback_tiles,
                visible_missing_tiles,
                visible_overzoomed_tiles,
                selection_stats: tile_layer.last_selection_stats().clone(),
                counters,
                cache_stats,
                source_diagnostics: tile_layer.source_diagnostics(),
                visible_to_cache_ratio,
                pending_pressure,
                request_churn_rate,
                thrash_detected,
                engine_update_breakdown_ms: self
                    .frame_budget_diagnostics
                    .engine_update_breakdown_ms,
                effective_screen_coverage,
                recommended_visible_tiles,
                visible_tile_budget_undersized,
            });
        }

        None
    }

    /// Return recent tile lifecycle diagnostics for the first visible tile layer, if any.
    pub fn tile_lifecycle_diagnostics(&self) -> Option<TileLifecycleDiagnostics> {
        use crate::layers::TileLayer;

        for layer in self.layers.iter() {
            if !layer.visible() {
                continue;
            }
            let Some(tile_layer) = layer.as_any().downcast_ref::<TileLayer>() else {
                continue;
            };
            return Some(tile_layer.lifecycle_diagnostics());
        }

        None
    }

    /// Return the effective background Colour from the top-most visible
    /// [`BackgroundLayer`](crate::layers::BackgroundLayer), if any.
    ///
    /// This gives renderers a backend-owned clear colour similar to
    /// MapLibre's background layer instead of relying only on hard-coded
    /// renderer defaults.
    pub fn background_color(&self) -> Option<[f32; 4]> {
        use crate::layers::BackgroundLayer;

        let mut color = None;
        for layer in self.layers.iter() {
            if !layer.visible() {
                continue;
            }
            if let Some(background) = layer.as_any().downcast_ref::<BackgroundLayer>() {
                color = Some(background.effective_color());
            }
        }
        color
    }

    /// Return the effective hillshade parameters from the top-most visible
    /// [`HillshadeLayer`](crate::layers::HillshadeLayer), if any.
    pub fn hillshade(&self) -> Option<crate::layers::HillshadeParams> {
        use crate::layers::HillshadeLayer;

        let mut params = None;
        for layer in self.layers.iter() {
            if !layer.visible() {
                continue;
            }
            if let Some(hillshade) = layer.as_any().downcast_ref::<HillshadeLayer>() {
                params = Some(hillshade.effective_params());
            }
        }
        params
    }

    /// Set the fog/atmosphere configuration override.
    ///
    /// When set, the provided [`FogConfig`](crate::style::FogConfig) values
    /// override the automatic pitch-based fog computation.  `None` fields
    /// in the config fall back to the auto-computed defaults.
    ///
    /// Pass `None` to revert to fully automatic fog.
    pub fn set_fog(&mut self, config: Option<crate::style::FogConfig>) {
        self.fog_config = config;
    }

    /// Return the current fog configuration override, if any.
    pub fn fog(&self) -> Option<&crate::style::FogConfig> {
        self.fog_config.as_ref()
    }

    /// Enable or disable atmospheric fog entirely.
    ///
    /// When `false`, [`Self::computed_fog`] is forced to a zero-density
    /// result every frame, suppressing the pitch-based auto fog ramp,
    /// any [`FogConfig`](crate::style::FogConfig) override, and any
    /// style-document fog. Defaults to `true`.
    pub fn set_auto_fog_enabled(&mut self, enabled: bool) {
        self.auto_fog_enabled = enabled;
    }

    /// Return `true` if atmospheric fog is currently enabled.
    pub fn auto_fog_enabled(&self) -> bool {
        self.auto_fog_enabled
    }

    /// Return the pre-computed fog parameters for the current frame.
    ///
    /// These are recomputed each frame during [`update()`](Self::update)
    /// from camera state, the optional [`FogConfig`](crate::style::FogConfig),
    /// and the background colour.  Renderers should read these values
    /// directly instead of duplicating the fog math.
    pub fn computed_fog(&self) -> &crate::style::ComputedFog {
        &self.computed_fog
    }

    /// Set the lighting configuration override.
    ///
    /// When set, the provided [`LightConfig`](crate::style::LightConfig)
    /// values override the style document's `"lights"` configuration and
    /// the engine defaults.
    ///
    /// Pass `None` to revert to the style document's or default lighting.
    pub fn set_lights(&mut self, config: Option<crate::style::LightConfig>) {
        self.light_config = config;
    }

    /// Return the current lighting configuration override, if any.
    pub fn lights(&self) -> Option<&crate::style::LightConfig> {
        self.light_config.as_ref()
    }

    /// Return the pre-computed lighting parameters for the current frame.
    ///
    /// Recomputed each frame during [`update()`](Self::update).
    /// Renderers should read these values directly instead of hardcoding
    /// light directions.
    pub fn computed_lighting(&self) -> &crate::style::ComputedLighting {
        &self.computed_lighting
    }

    /// Return the pre-computed shadow cascade parameters for the current frame.
    ///
    /// [`ComputedShadow::enabled`](crate::style::ComputedShadow::enabled) is
    /// `true` only when the directional light has `cast_shadows = true` and
    /// lighting is not in flat mode.
    pub fn computed_shadow(&self) -> &crate::style::ComputedShadow {
        &self.computed_shadow
    }

    /// Set the sky / atmosphere configuration override.
    ///
    /// When set, the provided [`SkyConfig`](crate::style::SkyConfig)
    /// enables a procedural sky background.  Pass `None` to disable.
    pub fn set_sky(&mut self, config: Option<crate::style::SkyConfig>) {
        self.sky_config = config;
    }

    /// Return the current sky configuration override, if any.
    pub fn sky(&self) -> Option<&crate::style::SkyConfig> {
        self.sky_config.as_ref()
    }

    /// Return the pre-computed sky parameters for the current frame.
    ///
    /// Recomputed each frame during [`update()`](Self::update).
    pub fn computed_sky(&self) -> &crate::style::ComputedSky {
        &self.computed_sky
    }

    /// Set the rain precipitation configuration.
    ///
    /// Pass `None` to disable rain.
    pub fn set_rain(&mut self, config: Option<crate::style::PrecipitationConfig>) {
        self.rain_config = config;
    }

    /// Return the current rain configuration, if any.
    pub fn rain(&self) -> Option<&crate::style::PrecipitationConfig> {
        self.rain_config.as_ref()
    }

    /// Return the pre-computed rain parameters for the current frame.
    pub fn computed_rain(&self) -> &crate::style::ComputedPrecipitation {
        &self.computed_rain
    }

    /// Set the snow precipitation configuration.
    ///
    /// Pass `None` to disable snow.
    pub fn set_snow(&mut self, config: Option<crate::style::PrecipitationConfig>) {
        self.snow_config = config;
    }

    /// Return the current snow configuration, if any.
    pub fn snow(&self) -> Option<&crate::style::PrecipitationConfig> {
        self.snow_config.as_ref()
    }

    /// Return the pre-computed snow parameters for the current frame.
    pub fn computed_snow(&self) -> &crate::style::ComputedPrecipitation {
        &self.computed_snow
    }

    /// Return the accumulated precipitation animation time (seconds).
    pub fn precipitation_time(&self) -> f64 {
        self.precipitation_time
    }

    // -- Raster-particle flow field accessors ---------------------------------

    /// Set the raster-particle flow configuration.
    ///
    /// Pass `None` to disable.
    pub fn set_raster_particle(&mut self, config: Option<crate::style::RasterParticleConfig>) {
        self.raster_particle_config = config;
    }

    /// Return the current raster-particle configuration, if any.
    pub fn raster_particle(&self) -> Option<&crate::style::RasterParticleConfig> {
        self.raster_particle_config.as_ref()
    }

    /// Set the flow field data.
    ///
    /// Pass `None` to remove the flow field.
    pub fn set_flow_field(&mut self, flow: Option<std::sync::Arc<crate::style::FlowField>>) {
        self.flow_field = flow;
    }

    /// Return the current flow field, if any.
    pub fn flow_field(&self) -> Option<&std::sync::Arc<crate::style::FlowField>> {
        self.flow_field.as_ref()
    }

    /// Return the pre-computed raster-particle parameters for the current frame.
    pub fn computed_raster_particle(&self) -> &crate::style::ComputedRasterParticle {
        &self.computed_raster_particle
    }

    /// Return the accumulated raster-particle animation time (seconds).
    pub fn raster_particle_time(&self) -> f64 {
        self.raster_particle_time
    }

    /// Current monotonic style time (seconds), used for transition
    /// interpolation.
    pub fn style_time(&self) -> f64 {
        self.style_time
    }

    /// Per-layer transition state map.
    pub fn layer_transitions(
        &self,
    ) -> &std::collections::HashMap<crate::style::StyleLayerId, crate::style::LayerTransitionState>
    {
        &self.layer_transitions
    }

    /// Resolve current transitioned property values for a layer.
    ///
    /// Returns `None` if no transition state has been recorded for the
    /// given layer yet.
    pub fn resolved_transitions(
        &self,
        layer_id: &str,
    ) -> Option<crate::style::ResolvedTransitions> {
        self.layer_transitions
            .get(layer_id)
            .map(|ts| ts.resolve(self.style_time))
    }

    /// Override the visible tile set for this frame.
    pub fn set_visible_tiles(&mut self, tiles: Vec<VisibleTile>) {
        self.visible_tiles = Arc::new(tiles);
    }

    /// Override the terrain meshes for this frame (useful for testing).
    pub fn set_terrain_meshes(&mut self, meshes: Vec<TerrainMeshData>) {
        let meshes = Arc::new(meshes);
        self.pending_terrain_meshes = Some(meshes.clone());
        self.terrain_meshes = meshes;
    }

    /// Override the prepared hillshade rasters for this frame (useful for testing).
    pub fn set_hillshade_rasters(&mut self, rasters: Vec<PreparedHillshadeRaster>) {
        self.hillshade_rasters = Arc::new(rasters);
    }

    // -- Camera accessors -------------------------------------------------

    /// Immutable reference to the camera.
    #[inline]
    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    /// Fallibly set the camera viewport dimensions (logical pixels).
    pub fn try_set_viewport(&mut self, width: u32, height: u32) -> Result<(), RobustnessError> {
        require_viewport(width, height)?;
        self.camera.set_viewport(width, height);
        Ok(())
    }

    /// Set the camera viewport dimensions (logical pixels).
    ///
    /// Invalid zero-sized viewports are ignored; use
    /// [`try_set_viewport`](Self::try_set_viewport) to surface them as errors.
    pub fn set_viewport(&mut self, width: u32, height: u32) {
        let _ = self.try_set_viewport(width, height);
    }

    /// Set the camera target geographic coordinate.
    ///
    /// Longitude is normalized to `[-180, 180)` to prevent the camera
    /// from drifting into a different world copy, which would cause
    /// tile selection to diverge and tiles to stop rendering.
    pub fn try_set_camera_target(&mut self, target: GeoCoord) -> Result<(), RobustnessError> {
        if !target.lat.is_finite() || !target.lon.is_finite() {
            return Err(RobustnessError::NonFinite {
                parameter: "target",
            });
        }
        let wrapped = GeoCoord::from_lat_lon(target.lat, wrap_lon_180(target.lon));
        self.camera.set_target(wrapped);
        Ok(())
    }

    /// Set the camera target geographic coordinate.
    ///
    /// Invalid coordinates are ignored; use
    /// [`try_set_camera_target`](Self::try_set_camera_target) for explicit
    /// error reporting.
    pub fn set_camera_target(&mut self, target: GeoCoord) {
        let _ = self.try_set_camera_target(target);
    }

    /// Fallibly set the camera distance from the target in meters.
    pub fn try_set_camera_distance(&mut self, distance: f64) -> Result<(), RobustnessError> {
        self.camera.try_set_distance(distance)
    }

    /// Set the camera distance from the target in meters. Invalid distances
    /// are ignored.
    pub fn set_camera_distance(&mut self, distance: f64) {
        let _ = self.try_set_camera_distance(distance);
    }

    /// Fallibly set the camera pitch in radians.
    pub fn try_set_camera_pitch(&mut self, pitch: f64) -> Result<(), RobustnessError> {
        self.camera.try_set_pitch(pitch)
    }

    /// Set the camera pitch in radians. Invalid values are ignored.
    pub fn set_camera_pitch(&mut self, pitch: f64) {
        let _ = self.try_set_camera_pitch(pitch);
    }

    /// Fallibly set the camera yaw / bearing in radians.
    pub fn try_set_camera_yaw(&mut self, yaw: f64) -> Result<(), RobustnessError> {
        self.camera.try_set_yaw(yaw)
    }

    /// Set the camera yaw / bearing in radians. Invalid values are ignored.
    pub fn set_camera_yaw(&mut self, yaw: f64) {
        let _ = self.try_set_camera_yaw(yaw);
    }

    /// Set the camera projection mode (perspective / orthographic).
    pub fn set_camera_mode(&mut self, mode: CameraMode) {
        self.camera.set_mode(mode);
    }

    /// Set the camera geographic projection used by camera/world helpers.
    pub fn set_camera_projection(&mut self, projection: CameraProjection) {
        self.camera.set_projection(projection);
    }

    /// Fallibly set the vertical field-of-view in radians (perspective mode).
    pub fn try_set_camera_fov_y(&mut self, fov_y: f64) -> Result<(), RobustnessError> {
        self.camera.try_set_fov_y(fov_y)
    }

    /// Set the vertical field-of-view in radians (perspective mode). Invalid
    /// values are ignored.
    pub fn set_camera_fov_y(&mut self, fov_y: f64) {
        let _ = self.try_set_camera_fov_y(fov_y);
    }

    // -- Constraint accessors ---------------------------------------------

    /// Immutable reference to the camera constraints.
    #[inline]
    pub fn constraints(&self) -> &CameraConstraints {
        &self.constraints
    }

    /// Fallibly set the maximum camera pitch in radians.
    pub fn try_set_max_pitch(&mut self, max_pitch: f64) -> Result<(), RobustnessError> {
        require_positive("max_pitch", max_pitch)?;
        self.constraints.max_pitch = max_pitch;
        Ok(())
    }

    /// Set the maximum camera pitch in radians. Invalid values are ignored.
    pub fn set_max_pitch(&mut self, max_pitch: f64) {
        let _ = self.try_set_max_pitch(max_pitch);
    }

    /// Fallibly set the minimum camera distance in meters.
    pub fn try_set_min_distance(&mut self, min_distance: f64) -> Result<(), RobustnessError> {
        require_positive("min_distance", min_distance)?;
        if min_distance > self.constraints.max_distance {
            return Err(RobustnessError::InconsistentRange {
                min_parameter: "min_distance",
                max_parameter: "max_distance",
            });
        }
        self.constraints.min_distance = min_distance;
        Ok(())
    }

    /// Set the minimum camera distance in meters. Invalid values are ignored.
    pub fn set_min_distance(&mut self, min_distance: f64) {
        let _ = self.try_set_min_distance(min_distance);
    }

    /// Fallibly set the maximum camera distance in meters.
    pub fn try_set_max_distance(&mut self, max_distance: f64) -> Result<(), RobustnessError> {
        require_positive("max_distance", max_distance)?;
        if self.constraints.min_distance > max_distance {
            return Err(RobustnessError::InconsistentRange {
                min_parameter: "min_distance",
                max_parameter: "max_distance",
            });
        }
        self.constraints.max_distance = max_distance;
        Ok(())
    }

    /// Set the maximum camera distance in meters. Invalid values are ignored.
    pub fn set_max_distance(&mut self, max_distance: f64) {
        let _ = self.try_set_max_distance(max_distance);
    }

    // -- Layer accessors---------------------------------------------------

    /// Immutable reference to the layer stack.
    #[inline]
    pub fn layers(&self) -> &LayerStack {
        &self.layers
    }

    /// Mutable reference to the layer stack.
    ///
    /// Allows renderers to look up and mutate a specific layer (e.g.
    /// re-applying [`crate::TileSelectionConfig`] to the engine-owned
    /// built-in HTTP tile layer when the viewport size changes — see
    /// `docs/fix.md` §11).
    #[inline]
    pub fn layers_mut(&mut self) -> &mut LayerStack {
        // Re-applying a layer config invalidates any cached style snapshot.
        self.style = None;
        &mut self.layers
    }

    /// Add a layer to the top of the stack.
    pub fn push_layer(&mut self, layer: Box<dyn crate::layer::Layer>) {
        self.layers.push(layer);
        self.style = None;
    }

    /// Insert or replace a named grid-scalar visualization layer.
    pub fn set_grid_scalar(
        &mut self,
        name: impl Into<String>,
        grid: crate::visualization::GeoGrid,
        field: crate::visualization::ScalarField2D,
        ramp: crate::visualization::ColorRamp,
    ) {
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer
                    .as_any_mut()
                    .downcast_mut::<crate::visualization::GridScalarLayer>()
                {
                    existing.grid = grid;
                    existing.field = field;
                    existing.ramp = ramp;
                    self.style = None;
                    return;
                }
            }
        }
        let layer = Box::new(crate::visualization::GridScalarLayer::new(
            name.clone(),
            grid,
            field,
            ramp,
        ));
        self.replace_or_push_named_layer(&name, layer);
    }

    /// Insert or replace a named grid-extrusion visualization layer.
    pub fn set_grid_extrusion(
        &mut self,
        name: impl Into<String>,
        grid: crate::visualization::GeoGrid,
        field: crate::visualization::ScalarField2D,
        ramp: crate::visualization::ColorRamp,
        params: crate::visualization::ExtrusionParams,
    ) {
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer
                    .as_any_mut()
                    .downcast_mut::<crate::visualization::GridExtrusionLayer>()
                {
                    existing.grid = grid;
                    existing.field = field;
                    existing.ramp = ramp;
                    existing.params = params;
                    self.style = None;
                    return;
                }
            }
        }
        let layer = Box::new(
            crate::visualization::GridExtrusionLayer::new(name.clone(), grid, field, ramp)
                .with_params(params),
        );
        self.replace_or_push_named_layer(&name, layer);
    }

    /// Insert or replace a named instanced-column visualization layer.
    pub fn set_instanced_columns(
        &mut self,
        name: impl Into<String>,
        columns: crate::visualization::ColumnInstanceSet,
        ramp: crate::visualization::ColorRamp,
    ) {
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer
                    .as_any_mut()
                    .downcast_mut::<crate::visualization::InstancedColumnLayer>()
                {
                    existing.columns = columns;
                    existing.ramp = ramp;
                    self.style = None;
                    return;
                }
            }
        }
        let layer = Box::new(crate::visualization::InstancedColumnLayer::new(
            name.clone(),
            columns,
            ramp,
        ));
        self.replace_or_push_named_layer(&name, layer);
    }

    /// Insert or replace a named point-cloud visualization layer.
    pub fn set_point_cloud(
        &mut self,
        name: impl Into<String>,
        points: crate::visualization::PointInstanceSet,
        ramp: crate::visualization::ColorRamp,
    ) {
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer
                    .as_any_mut()
                    .downcast_mut::<crate::visualization::PointCloudLayer>()
                {
                    existing.points = points;
                    existing.ramp = ramp;
                    self.style = None;
                    return;
                }
            }
        }
        let layer = Box::new(crate::visualization::PointCloudLayer::new(
            name.clone(),
            points,
            ramp,
        ));
        self.replace_or_push_named_layer(&name, layer);
    }

    /// Insert or replace a named marker visualization layer.
    pub fn set_markers(
        &mut self,
        name: impl Into<String>,
        markers: crate::visualization::MapMarkerInstanceSet,
    ) {
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer
                    .as_any_mut()
                    .downcast_mut::<crate::visualization::MapMarkerLayer>()
                {
                    existing.markers = markers;
                    self.style = None;
                    return;
                }
            }
        }
        let layer = Box::new(crate::visualization::MapMarkerLayer::new(
            name.clone(),
            markers,
        ));
        self.replace_or_push_named_layer(&name, layer);
    }

    /// Insert or replace a named camera-facing halo visualization layer.
    pub fn set_halos(
        &mut self,
        name: impl Into<String>,
        halos: crate::visualization::HaloInstanceSet,
    ) {
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer
                    .as_any_mut()
                    .downcast_mut::<crate::visualization::HaloLayer>()
                {
                    existing.set_halos(halos);
                    self.style = None;
                    return;
                }
            }
        }
        let layer = Box::new(crate::visualization::HaloLayer::new(name.clone(), halos));
        self.replace_or_push_named_layer(&name, layer);
    }

    /// Insert or replace a named mobile-agent visualization layer.
    ///
    /// Designed for per-tick simulation updates at very large instance
    /// counts (hundreds of thousands to low millions): [`AgentInstanceSet`]
    /// stores its instances behind an `Arc`, so a host that builds a fresh
    /// `Arc<Vec<AgentInstance>>` each tick and calls this every frame pays
    /// only an `Arc` clone here, not a deep copy of the instance data.
    ///
    /// [`AgentInstanceSet`]: crate::visualization::AgentInstanceSet
    pub fn set_agents(
        &mut self,
        name: impl Into<String>,
        agents: crate::visualization::AgentInstanceSet,
    ) {
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer
                    .as_any_mut()
                    .downcast_mut::<crate::visualization::AgentInstanceLayer>()
                {
                    existing.agents = agents;
                    self.style = None;
                    return;
                }
            }
        }
        let layer = Box::new(crate::visualization::AgentInstanceLayer::new(
            name.clone(),
            agents,
        ));
        self.replace_or_push_named_layer(&name, layer);
    }

    /// Insert or replace a named vector layer, updating features and style in-place.
    ///
    /// If a [`VectorLayer`] with the same name already exists, its features and
    /// style are updated without removing or re-inserting the layer, so the
    /// existing tessellation cache entry can be reused when the data has not
    /// changed.  If no layer with that name exists, a new one is pushed to the
    /// top of the layer stack.
    ///
    /// [`VectorLayer`]: crate::layers::VectorLayer
    pub fn set_vector_layer(
        &mut self,
        name: impl Into<String>,
        features: crate::geometry::FeatureCollection,
        style: crate::layers::VectorStyle,
    ) {
        use crate::layers::VectorLayer;
        let name = name.into();
        if let Some(index) = self.layers.index_of(&name) {
            if let Some(layer) = self.layers.get_mut(index) {
                if let Some(existing) = layer.as_any_mut().downcast_mut::<VectorLayer>() {
                    existing.set_features_with_provenance(features, vec![]);
                    existing.style = style;
                    self.style = None;
                    return;
                }
            }
        }
        let layer = Box::new(VectorLayer::new(name.clone(), features, style));
        self.replace_or_push_named_layer(&name, layer);
    }

    /// Return the currently attached style, if any.
    #[inline]
    pub fn style(&self) -> Option<&MapStyle> {
        self.style.as_ref()
    }

    /// Return the currently attached style document, if any.
    #[inline]
    pub fn style_document(&self) -> Option<&StyleDocument> {
        self.style.as_ref().map(MapStyle::document)
    }

    /// Replace the current style runtime and re-evaluate terrain + layer state.
    pub fn set_style(&mut self, style: MapStyle) -> Result<(), StyleError> {
        self.apply_style_document(style.document())?;
        self.style = Some(style);
        Ok(())
    }

    /// Replace the current style document and re-evaluate terrain + layer state.
    pub fn set_style_document(&mut self, document: StyleDocument) -> Result<(), StyleError> {
        self.set_style(MapStyle::from_document(document))
    }

    /// Mutate the current style document in place and then re-apply it.
    pub fn with_style_mut<R>(
        &mut self,
        mutate: impl FnOnce(&mut StyleDocument) -> R,
    ) -> Result<Option<R>, StyleError> {
        let mut style: MapStyle = match self.style.take() {
            Some(s) => s,
            None => return Ok(None),
        };
        let result = mutate(style.document_mut());
        self.apply_style_document(style.document())?;
        self.style = Some(style);
        Ok(Some(result))
    }

    /// Re-evaluate the currently attached style document, if any.
    pub fn reapply_style(&mut self) -> Result<bool, StyleError> {
        let style: MapStyle = match self.style.take() {
            Some(s) => s,
            None => return Ok(false),
        };
        self.apply_style_document(style.document())?;
        self.style = Some(style);
        Ok(true)
    }

    // -- Terrain accessors ------------------------------------------------

    /// Immutable reference to the terrain manager.
    #[inline]
    pub fn terrain(&self) -> &TerrainManager {
        &self.terrain
    }

    /// Replace the terrain manager with a new configuration.
    pub fn set_terrain(&mut self, terrain: TerrainManager) {
        self.terrain = terrain;
        if self.style.is_some() {
            self.style = None;
        }
    }

    // -- Animator accessor ------------------------------------------------

    /// Immutable reference to the camera animator.
    #[inline]
    pub fn animator(&self) -> &CameraAnimator {
        &self.animator
    }

    /// Whether any camera animation is currently active.
    #[inline]
    pub fn is_animating(&self) -> bool {
        self.animator.is_active()
    }

    // -- Data update throttle during animation ----------------------------

    /// Set the minimum interval (seconds) between full terrain + layer
    /// updates while a coordinated camera animation is active.
    pub fn set_data_update_interval(&mut self, interval: f64) {
        self.data_update_interval = interval.max(0.0);
    }

    /// Current data-update throttle interval in seconds.
    #[inline]
    pub fn data_update_interval(&self) -> f64 {
        self.data_update_interval
    }

    /// Set the minimum interval (seconds) between tile-layer selection
    /// updates while a coordinated camera animation is active.
    ///
    /// Set to `0.0` (default) to disable the throttle and run selection
    /// every frame.  A non-zero value reduces per-frame CPU cost during
    /// long fly-to arcs at the expense of slightly delayed tile requests.
    /// A full selection runs on the frame the animation ends regardless
    /// of this setting.
    pub fn set_selection_update_interval(&mut self, interval: f64) {
        self.selection_update_interval = interval.max(0.0);
    }

    /// Current selection-update throttle interval in seconds.
    #[inline]
    pub fn selection_update_interval(&self) -> f64 {
        self.selection_update_interval
    }

    // -- Async task pool --------------------------------------------------

    /// Inject an async task pool for offloading heavy data pipeline work.
    pub fn set_task_pool(&mut self, pool: Arc<dyn DataTaskPool>) {
        self.async_pipeline = Some(AsyncDataPipeline::new(pool));
    }

    /// Remove the async task pool, reverting to synchronous execution.
    pub fn clear_task_pool(&mut self) {
        self.async_pipeline = None;
    }

    /// Whether an async task pool is currently active.
    #[inline]
    pub fn has_async_pipeline(&self) -> bool {
        self.async_pipeline.is_some()
    }

    // -- Frame budget ----------------------------------------------------

    /// Return the active core-engine frame-budget policy.
    #[inline]
    pub fn frame_budget_config(&self) -> &FrameBudgetConfig {
        &self.frame_budget_config
    }

    /// Replace the core-engine frame-budget policy.
    pub fn set_frame_budget_config(&mut self, config: FrameBudgetConfig) {
        self.frame_budget_config = FrameBudgetConfig {
            target_frame_seconds: config.target_frame_seconds.max(f64::EPSILON),
            engine_update_budget_seconds: config.engine_update_budget_seconds.max(0.0),
            max_async_tasks_per_frame: config.max_async_tasks_per_frame.max(1),
            max_pending_terrain_tasks: config.max_pending_terrain_tasks.max(1),
            max_pending_vector_tasks: config.max_pending_vector_tasks.max(1),
            max_pending_vector_bucket_tasks: config.max_pending_vector_bucket_tasks.max(1),
            max_pending_decode_tasks: config.max_pending_decode_tasks.max(1),
            selection_budget_seconds: config.selection_budget_seconds.max(0.0),
            request_budget_seconds: config.request_budget_seconds.max(0.0),
            cache_budget_seconds: config.cache_budget_seconds.max(0.0),
            terrain_budget_seconds: config.terrain_budget_seconds.max(0.0),
            vector_budget_seconds: config.vector_budget_seconds.max(0.0),
        };
    }

    /// Return diagnostics from the most recent engine update.
    #[inline]
    pub fn frame_budget_diagnostics(&self) -> &FrameBudgetDiagnostics {
        &self.frame_budget_diagnostics
    }

    pub(crate) fn record_async_dispatch_budget(&mut self, budget: &AsyncDispatchBudget) {
        self.frame_budget_diagnostics.async_tasks_admitted = budget.admitted_total();
        self.frame_budget_diagnostics.async_tasks_deferred = budget.deferred_total();
        self.frame_budget_diagnostics.terrain_tasks_admitted = budget.admitted_terrain();
        self.frame_budget_diagnostics.vector_tasks_admitted = budget.admitted_vectors();
        self.frame_budget_diagnostics.vector_bucket_tasks_admitted = budget.admitted_buckets();
        self.frame_budget_diagnostics.decode_tasks_admitted = budget.admitted_decodes();
        self.frame_budget_diagnostics.terrain_tasks_deferred = budget.deferred_terrain();
        self.frame_budget_diagnostics.vector_tasks_deferred = budget.deferred_vectors();
        self.frame_budget_diagnostics.vector_bucket_tasks_deferred = budget.deferred_buckets();
        self.frame_budget_diagnostics.decode_tasks_deferred = budget.deferred_decodes();
    }

    pub(crate) fn refresh_async_pending_budget_counts(&mut self) {
        let Some(pipeline) = self.async_pipeline.as_ref() else {
            self.frame_budget_diagnostics.pending_terrain_tasks = 0;
            self.frame_budget_diagnostics.pending_vector_tasks = 0;
            self.frame_budget_diagnostics.pending_vector_bucket_tasks = 0;
            self.frame_budget_diagnostics.pending_decode_tasks = 0;
            return;
        };
        let pending = pipeline.pending_counts();
        self.frame_budget_diagnostics.pending_terrain_tasks = pending.terrain;
        self.frame_budget_diagnostics.pending_vector_tasks = pending.vectors;
        self.frame_budget_diagnostics.pending_vector_bucket_tasks = pending.buckets;
        self.frame_budget_diagnostics.pending_decode_tasks = pending.decodes;
    }

    fn begin_frame_budget_diagnostics(&mut self) {
        self.frame_budget_diagnostics = FrameBudgetDiagnostics {
            target_frame_seconds: self.frame_budget_config.target_frame_seconds,
            engine_update_budget_seconds: self.frame_budget_config.engine_update_budget_seconds,
            ..FrameBudgetDiagnostics::default()
        };
    }

    fn finish_frame_budget_diagnostics(&mut self, elapsed_seconds: f64) {
        self.frame_budget_diagnostics.engine_update_seconds = elapsed_seconds;
        self.frame_budget_diagnostics.engine_update_over_budget =
            elapsed_seconds > self.frame_budget_config.engine_update_budget_seconds;
        self.frame_budget_diagnostics.engine_update_breakdown_ms =
            self.pending_engine_update_breakdown_ms;
        if self.frame_budget_diagnostics.engine_update_over_budget
            && elapsed_seconds >= self.engine_update_warn_threshold_seconds()
        {
            // Require sustained over-budget activity before emitting a WARN.
            // Isolated single-frame hitches (GC, OS scheduling jitter, async
            // drop cascades, first-frame setup) are expected and not
            // actionable; the user's diagnostics still capture them.
            // We only warn when at least `OVER_BUDGET_SUSTAINED_THRESHOLD`
            // over-budget frames occur within `OVER_BUDGET_WINDOW`.
            const OVER_BUDGET_WINDOW: std::time::Duration = std::time::Duration::from_secs(5);
            const OVER_BUDGET_SUSTAINED_THRESHOLD: usize = 3;

            let now = std::time::Instant::now();
            // Trim events older than the window.
            while let Some(&front) = self.recent_over_budget_events.front() {
                if now.duration_since(front) > OVER_BUDGET_WINDOW {
                    self.recent_over_budget_events.pop_front();
                } else {
                    break;
                }
            }
            self.recent_over_budget_events.push_back(now);

            let sustained = self.recent_over_budget_events.len() >= OVER_BUDGET_SUSTAINED_THRESHOLD;
            // Throttle warn-level log to ~1 Hz so persistent over-budget
            // frames don't flood the terminal.  Engine-slice budget misses that
            // stay inside the frame target remain visible through diagnostics.
            let throttle_ok = match self.last_over_budget_log_instant {
                None => true,
                Some(prev) => now.duration_since(prev).as_millis() >= 1000,
            };
            let should_log = sustained && throttle_ok;
            if should_log {
                let b = self.pending_engine_update_breakdown_ms;
                let total_ms = (elapsed_seconds * 1000.0) as f32;
                let accounted = b.selection + b.request + b.cache + b.terrain + b.vector;
                let misc = (total_ms - accounted).max(0.0);
                let suppressed = self.suppressed_over_budget_frames;
                let recent = self.recent_over_budget_events.len();
                let suppressed_suffix = if suppressed > 0 {
                    format!(
                        " (+{} similar frames suppressed; {} over-budget frames in last {}s)",
                        suppressed,
                        recent,
                        OVER_BUDGET_WINDOW.as_secs(),
                    )
                } else {
                    format!(
                        " ({} over-budget frames in last {}s)",
                        recent,
                        OVER_BUDGET_WINDOW.as_secs(),
                    )
                };
                log::warn!(
                    "engine update over budget: {:.3}ms (limit {:.3}ms) — breakdown: selection={:.2} (tile={:.2} terrain_dispatch={:.2} [desired={:.2} sources={:.2} filter={:.2} prune={:.2}; tiles {}/{} dispatched] vector_dispatch={:.2} [refresh={:.2} flatten={:.2} dispatch={:.2}]) request={:.2} cache={:.2} [poll={:.2} promote={:.2} terr={:.2} vec={:.2} sym={:.2}] terrain={:.2} vector={:.2} misc={:.2}{}",
                    elapsed_seconds * 1000.0,
                    self.frame_budget_config.engine_update_budget_seconds * 1000.0,
                    b.selection, b.sel_tile, b.sel_terrain,
                    b.terr_desired, b.terr_sources, b.terr_filter, b.terr_prune,
                    b.terr_tiles_dispatched, b.terr_tiles_total,
                    b.sel_vector, b.vec_refresh, b.vec_flatten, b.vec_dispatch,
                    b.request, b.cache,
                    b.cache_poll, b.cache_decode_promote, b.cache_terrain, b.cache_vector, b.cache_symbol,
                    b.terrain, b.vector, misc,
                    suppressed_suffix,
                );
                self.last_over_budget_log_instant = Some(now);
                self.suppressed_over_budget_frames = 0;
            } else {
                self.suppressed_over_budget_frames =
                    self.suppressed_over_budget_frames.saturating_add(1);
            }
        }
        // Reset so the next frame starts clean.
        self.pending_engine_update_breakdown_ms = EngineUpdateBreakdownMs::default();
        self.refresh_async_pending_budget_counts();
        self.sample_churn();
        self.sample_budget_undersized();
    }

    fn engine_update_warn_threshold_seconds(&self) -> f64 {
        self.frame_budget_config
            .target_frame_seconds
            .max(self.frame_budget_config.engine_update_budget_seconds)
    }

    /// Update the rolling "visible-tile budget undersized" indicator over a
    /// short window of recent frames.  See `docs/fix.md` §11.
    fn sample_budget_undersized(&mut self) {
        let mut tripped = self.frame_budget_diagnostics.engine_update_over_budget;
        if !tripped {
            if let Some((thrash, dropped)) = self.tile_pipeline_undersized_signals() {
                tripped = thrash || dropped > 0;
            }
        }
        const WINDOW: u32 = 30;
        if tripped {
            self.budget_undersized_recent_frames =
                (self.budget_undersized_recent_frames + 1).min(WINDOW);
        } else if self.budget_undersized_recent_frames > 0 {
            self.budget_undersized_recent_frames -= 1;
        }
    }

    /// Lightweight version of [`Self::tile_pipeline_diagnostics`] returning
    /// only `(thrash_detected, dropped_by_draw_budget)`.
    fn tile_pipeline_undersized_signals(&self) -> Option<(bool, usize)> {
        use crate::layers::TileLayer;
        for layer in self.layers.iter() {
            if !layer.visible() {
                continue;
            }
            let Some(tile_layer) = layer.as_any().downcast_ref::<TileLayer>() else {
                continue;
            };
            let visible = tile_layer.visible_tiles();
            let cache_stats = tile_layer.cache_stats();
            let cache_capacity = tile_layer.cache_capacity();
            let visible_to_cache_ratio = if cache_capacity > 0 {
                visible.len() as f64 / cache_capacity as f64
            } else {
                0.0
            };
            let request_churn_rate = self.churn_rate_per_second();
            let thrash_detected = visible_to_cache_ratio >= 0.90
                || request_churn_rate > 32.0
                || cache_stats.evicted_desired > 0;
            return Some((
                thrash_detected,
                tile_layer.last_selection_stats().dropped_by_draw_budget,
            ));
        }
        None
    }

    /// Append one churn sample to the rolling window and trim old samples.
    fn sample_churn(&mut self) {
        let evicted = self
            .tile_pipeline_diagnostics_inner_evicted_count()
            .unwrap_or(0);
        let now = self.churn_clock_seconds;
        self.churn_samples.push_back((now, evicted));
        // Retain ~2 seconds of samples.
        while let Some(&(t, _)) = self.churn_samples.front() {
            if now - t > 2.0 {
                self.churn_samples.pop_front();
            } else {
                break;
            }
        }
    }

    /// Cumulative `cancel_evicted_while_pending` across all tile layers, or `None`
    /// if no tile layer is present.
    fn tile_pipeline_diagnostics_inner_evicted_count(&self) -> Option<u64> {
        use crate::layers::TileLayer;
        for layer in self.layers.iter() {
            if let Some(tl) = layer.as_any().downcast_ref::<TileLayer>() {
                return Some(tl.counters().cancelled_evicted_pending);
            }
        }
        None
    }

    /// Compute the rolling request-churn rate (pending evictions per second)
    /// across the sample window.
    fn churn_rate_per_second(&self) -> f64 {
        if self.churn_samples.len() < 2 {
            return 0.0;
        }
        let &(t0, v0) = self
            .churn_samples
            .front()
            .expect("non-empty after len check");
        let &(t1, v1) = self
            .churn_samples
            .back()
            .expect("non-empty after len check");
        let dt = (t1 - t0).max(1e-3);
        let dv = v1.saturating_sub(v0) as f64;
        dv / dt
    }

    // -- Frame output accessors -------------------------------------------

    /// Tessellated vector meshes from the last update.
    #[inline]
    pub fn vector_meshes(&self) -> &[VectorMeshData] {
        &self.vector_meshes
    }

    /// 3D model instances from the last update.
    #[inline]
    pub fn model_instances(&self) -> &[ModelInstance] {
        &self.model_instances
    }

    /// Placed symbols from the last update.
    #[inline]
    pub fn placed_symbols(&self) -> &[PlacedSymbol] {
        &self.placed_symbols
    }

    /// Symbol asset dependency state for the last update.
    #[inline]
    pub fn symbol_assets(&self) -> &SymbolAssetRegistry {
        &self.symbol_assets
    }

    /// Look up feature state for a source-local feature id.
    pub fn feature_state(&self, source_id: &str, feature_id: &str) -> Option<&FeatureState> {
        self.feature_state
            .get(&FeatureStateId::new(source_id, feature_id))
    }

    /// Replace feature state for a source-local feature id.
    pub fn set_feature_state(
        &mut self,
        source_id: impl Into<String>,
        feature_id: impl Into<String>,
        state: FeatureState,
    ) {
        let source_id = source_id.into();
        let id = FeatureStateId::new(source_id.clone(), feature_id);
        if self.feature_state.get(&id) == Some(&state) {
            return;
        }
        self.feature_state.insert(id, state);
        self.bump_feature_state_generation_for_source(&source_id);
    }

    /// Set a single feature-state property.
    pub fn set_feature_state_property(
        &mut self,
        source_id: impl Into<String>,
        feature_id: impl Into<String>,
        key: impl Into<String>,
        value: crate::geometry::PropertyValue,
    ) {
        let source_id = source_id.into();
        let key = key.into();
        let id = FeatureStateId::new(source_id.clone(), feature_id);
        if self
            .feature_state
            .get(&id)
            .and_then(|state| state.get(&key))
            == Some(&value)
        {
            return;
        }
        self.feature_state.entry(id).or_default().insert(key, value);
        self.bump_feature_state_generation_for_source(&source_id);
    }

    /// Remove feature state for a source-local feature id.
    pub fn remove_feature_state(
        &mut self,
        source_id: &str,
        feature_id: &str,
    ) -> Option<FeatureState> {
        let removed = self
            .feature_state
            .remove(&FeatureStateId::new(source_id, feature_id));
        if removed.is_some() {
            self.bump_feature_state_generation_for_source(source_id);
        }
        removed
    }

    /// Clear all stored feature state.
    pub fn clear_feature_state(&mut self) {
        if !self.feature_state.is_empty() {
            self.feature_state.clear();
            self.feature_state_generation = self.feature_state_generation.wrapping_add(1);
            self.feature_state_source_generations.clear();
        }
    }

    fn bump_feature_state_generation_for_source(&mut self, source_id: &str) {
        self.feature_state_generation = self.feature_state_generation.wrapping_add(1);
        let generation = self
            .feature_state_source_generations
            .entry(source_id.to_owned())
            .or_insert(0);
        *generation = generation.wrapping_add(1);
    }

    pub(super) fn feature_state_generation_for_source(&self, source_id: Option<&str>) -> u64 {
        source_id
            .and_then(|source_id| {
                self.feature_state_source_generations
                    .get(source_id)
                    .copied()
            })
            .unwrap_or(0)
    }

    /// Resolve a style layer's paint properties for a specific feature's
    /// current state.
    ///
    /// This is the primary convenience method for hover/selection restyling:
    /// it looks up the named style layer, retrieves the feature's current
    /// state from the internal store, and evaluates all paint properties
    /// through the [`StyleEvalContextFull`] path.
    ///
    /// Returns `None` when:
    /// - no style document is attached
    /// - the layer id does not exist in the style document
    /// - the layer type does not produce a [`VectorStyle`] (background,
    ///   hillshade, raster, model)
    ///
    /// # Example
    ///
    /// ```ignore
    /// map.set_feature_state_property("source", "feat-42", "hover", PropertyValue::Bool(true));
    /// if let Some(style) = map.resolve_feature_style("buildings", "source", "feat-42") {
    ///     // `style` has paint values resolved with hover=true.
    /// }
    /// ```
    pub fn resolve_feature_style(
        &self,
        style_layer_id: &str,
        source_id: &str,
        feature_id: &str,
    ) -> Option<VectorStyle> {
        use crate::style::StyleEvalContextFull;

        let document = self.style_document()?;
        let style_layer = document.layer(style_layer_id)?;
        let empty_state: FeatureState = HashMap::new();
        let state = self
            .feature_state
            .get(&FeatureStateId::new(source_id, feature_id))
            .unwrap_or(&empty_state);
        let ctx = StyleEvalContextFull::new(self.fractional_zoom() as f32, state);
        style_layer.resolve_style_with_feature_state(&ctx)
    }

    /// Attach an interaction manager for automatic hover/leave/click lifecycle.
    ///
    /// Once set, the host feeds raw pointer events into the manager (via
    /// [`interaction_manager_mut`](Self::interaction_manager_mut)) and drains
    /// high-level [`InteractionEvent`](crate::InteractionEvent)s each frame.
    pub fn set_interaction_manager(
        &mut self,
        manager: crate::interaction_manager::InteractionManager,
    ) {
        self.interaction_manager = Some(manager);
    }

    /// Remove the attached interaction manager, returning it if present.
    pub fn take_interaction_manager(
        &mut self,
    ) -> Option<crate::interaction_manager::InteractionManager> {
        self.interaction_manager.take()
    }

    /// Read-only access to the attached interaction manager.
    pub fn interaction_manager(&self) -> Option<&crate::interaction_manager::InteractionManager> {
        self.interaction_manager.as_ref()
    }

    /// Mutable access to the attached interaction manager.
    ///
    /// Use this to feed pointer events and drain emitted interaction events.
    pub fn interaction_manager_mut(
        &mut self,
    ) -> Option<&mut crate::interaction_manager::InteractionManager> {
        self.interaction_manager.as_mut()
    }

    // -- Event subscription (callback-based) ------------------------------

    /// Subscribe to interaction events of a given kind.
    ///
    /// Returns a [`ListenerId`](crate::event_emitter::ListenerId) for
    /// later removal via [`off`](Self::off).
    pub fn on<F>(
        &mut self,
        kind: crate::interaction::InteractionEventKind,
        callback: F,
    ) -> crate::event_emitter::ListenerId
    where
        F: Fn(&crate::interaction::InteractionEvent) + Send + Sync + 'static,
    {
        self.event_emitter.on(kind, callback)
    }

    /// Subscribe to a single occurrence of an interaction event kind.
    ///
    /// The listener is automatically removed after the first dispatch.
    pub fn once<F>(
        &mut self,
        kind: crate::interaction::InteractionEventKind,
        callback: F,
    ) -> crate::event_emitter::ListenerId
    where
        F: Fn(&crate::interaction::InteractionEvent) + Send + Sync + 'static,
    {
        self.event_emitter.once(kind, callback)
    }

    /// Unsubscribe a previously registered event listener.
    pub fn off(&mut self, id: crate::event_emitter::ListenerId) -> bool {
        self.event_emitter.off(id)
    }

    /// Dispatch interaction events to registered listeners.
    ///
    /// Call this after draining events from the interaction manager.
    /// Events are forwarded to all matching `on` / `once` callbacks.
    pub fn dispatch_events(&mut self, events: &[crate::interaction::InteractionEvent]) {
        self.event_emitter.dispatch(events);
    }

    /// Mutable access to the event emitter for advanced use cases.
    pub fn event_emitter_mut(&mut self) -> &mut crate::event_emitter::EventEmitter {
        &mut self.event_emitter
    }

    /// Invalidate placed-symbol tiles that depend on the given image id.
    pub fn invalidate_symbol_image_dependency(&mut self, image_id: &str) -> usize {
        self.invalidate_symbol_dependency_tiles(|deps| deps.images.contains(image_id))
    }

    /// Invalidate placed-symbol tiles that depend on the given glyph.
    pub fn invalidate_symbol_glyph_dependency(
        &mut self,
        font_stack: &str,
        codepoint: char,
    ) -> usize {
        let glyph = crate::symbols::GlyphKey {
            font_stack: font_stack.to_owned(),
            codepoint,
        };
        self.invalidate_symbol_dependency_tiles(|deps| deps.glyphs.contains(&glyph))
    }

    /// Override the vector meshes for this frame (useful for testing).
    pub fn set_vector_meshes(&mut self, meshes: Vec<VectorMeshData>) {
        let meshes = Arc::new(meshes);
        self.pending_vector_meshes = Some(meshes.clone());
        self.vector_meshes = meshes;
    }

    /// Override the model instances for this frame (useful for testing).
    pub fn set_model_instances(&mut self, instances: Vec<ModelInstance>) {
        let instances = Arc::new(instances);
        self.pending_model_instances = Some(instances.clone());
        self.model_instances = instances;
    }

    /// Override the placed symbols for this frame (useful for testing).
    pub fn set_placed_symbols(&mut self, symbols: Vec<PlacedSymbol>) {
        self.placed_symbols = Arc::new(symbols);
        self.symbol_assets
            .rebuild_from_symbols(&self.placed_symbols);
    }

    // =====================================================================
    // Update cycle
    // =====================================================================

    fn should_run_selection_update(&mut self, animation_active: bool, dt: f64) -> bool {
        // During an active fly-to / ease-to animation, throttle tile/source
        // selection to `selection_update_interval` to reduce the per-frame
        // CPU cost of large raw-candidate sets at the zoom-out apex. A full
        // selection fires on the first frame after the animation ends.
        if animation_active && self.selection_update_interval > 0.0 {
            self.selection_update_elapsed += dt;
            if self.selection_update_elapsed >= self.selection_update_interval {
                self.selection_update_elapsed = 0.0;
                true
            } else {
                false
            }
        } else {
            self.selection_update_elapsed = 0.0;
            true
        }
    }

    /// Recompute all derived state with an explicit delta-time (seconds).
    pub fn update_with_dt(&mut self, dt: f64) {
        let update_started = std::time::Instant::now();
        self.churn_clock_seconds += dt.max(0.0);
        self.begin_frame_budget_diagnostics();
        let was_flying = self.animator.is_flying() || self.animator.is_easing();

        self.update_camera(dt);

        let is_flying = self.animator.is_flying() || self.animator.is_easing();
        let run_selection = self.should_run_selection_update(is_flying, dt);

        // -- Async path: dispatch + poll (cheap every frame) ----------------
        if self.async_pipeline.is_some() {
            // Tile selection + request issuance live inside
            // `dispatch_data_requests` on the async path; attribute their
            // cost to the `selection` bucket so the over-budget log is
            // informative when async is enabled.
            let dispatch_start = std::time::Instant::now();
            self.dispatch_data_requests(run_selection);
            self.pending_engine_update_breakdown_ms.selection +=
                dispatch_start.elapsed().as_secs_f32() * 1000.0;

            // Result reintegration (terrain meshes, vector buckets,
            // decoded tiles) writes into engine caches; attribute to the
            // `cache` bucket.
            let poll_start = std::time::Instant::now();
            self.poll_completed_results(dt);
            self.pending_engine_update_breakdown_ms.cache +=
                poll_start.elapsed().as_secs_f32() * 1000.0;

            // Visualization overlays (markers, points, columns, grids) and
            // image overlays are driven by host-side layer mutations
            // (`set_markers`, `set_points`, image layers, …) that are wholly
            // independent of tile streaming. On the synchronous path these are
            // refreshed inside `update_heavy_layers`, but that is never run
            // here, so collect them explicitly every frame — otherwise newly
            // added visualization layers never reach `frame_output()` and
            // never render while the async tile pipeline is active.
            self.collect_visualization_overlays();
            self.collect_image_overlays();
        } else {
            // -- Synchronous path (fallback) ---------------------------------
            let animation_active = is_flying;

            // Tile selection + request issuance are timed together as the
            // "selection" stage; see docs/fix.md §5.
            if run_selection {
                let stage_start = std::time::Instant::now();
                self.update_tile_layers();
                self.pending_engine_update_breakdown_ms.selection +=
                    stage_start.elapsed().as_secs_f32() * 1000.0;
            }

            let heavy_start = std::time::Instant::now();
            if animation_active && self.data_update_interval > 0.0 {
                self.data_update_elapsed += dt;
                if self.data_update_elapsed >= self.data_update_interval {
                    self.data_update_elapsed = 0.0;
                    self.update_heavy_layers(dt);
                }
            } else {
                self.data_update_elapsed = 0.0;
                self.update_heavy_layers(dt);
            }
            // Attribute heavy-layer time to terrain + vector evenly.  A more
            // granular split would require instrumenting `update_heavy_layers`
            // internally; until then this gives embedders a single combined
            // signal that is still useful for thrash detection.
            let heavy_ms = heavy_start.elapsed().as_secs_f32() * 1000.0;
            self.pending_engine_update_breakdown_ms.terrain += heavy_ms * 0.5;
            self.pending_engine_update_breakdown_ms.vector += heavy_ms * 0.5;
            self.refresh_async_pending_budget_counts();
        }

        // Post-animation catch-up: ensure a full data update fires on the
        // first frame after a fly-to / ease-to animation finishes.
        if was_flying && !is_flying && self.async_pipeline.is_none() {
            self.update_tile_layers();
            self.update_heavy_layers(dt);
        }

        // Auto-clear engine-installed prefetch route once the animation
        // that installed it ends.  User-installed routes are preserved.
        if was_flying && !is_flying && self.prefetch_route_auto {
            self.prefetch_route = None;
            self.prefetch_route_auto = false;
        }

        // -- Style transition clock (lightweight, every frame) -------------
        self.style_time += dt.max(0.0);

        // -- Loading placeholders (lightweight, every frame) ----------------
        self.placeholder_time += dt;
        self.loading_placeholders = Arc::new(PlaceholderGenerator::generate(
            &self.visible_tiles,
            &self.placeholder_style,
            self.placeholder_time,
        ));

        if let Err(e) = self.sync_attached_style_runtime() {
            log::warn!("style sync error: {e:?}");
        }

        self.apply_pending_frame_overrides();

        // -- Recompute fog params for this frame ----------------------------
        {
            let bg = self.background_color().unwrap_or([1.0, 1.0, 1.0, 1.0]);
            if self.auto_fog_enabled {
                let pitch = self.camera.pitch();
                let distance = self.camera.distance();
                let style_fog = self.style.as_ref().and_then(|s| s.document().fog());
                let effective_fog = self.fog_config.as_ref().or(style_fog);
                self.computed_fog = crate::style::compute_fog(pitch, distance, bg, effective_fog);
            } else {
                // Fog disabled: zero density, no horizon tint.
                self.computed_fog = crate::style::ComputedFog {
                    fog_color: bg,
                    fog_start: 0.0,
                    fog_end: 1.0,
                    fog_density: 0.0,
                    clear_color: bg,
                };
            }
        }

        // -- Recompute lighting params for this frame -----------------------
        {
            let style_lights = self.style.as_ref().and_then(|s| s.document().lights());
            let effective_lights = self.light_config.as_ref().or(style_lights);
            let default_lights = crate::style::LightConfig::default();
            let config = effective_lights.unwrap_or(&default_lights);
            self.computed_lighting = crate::style::compute_lighting(config);

            // -- Recompute shadow cascades when enabled ---------------------
            if self.computed_lighting.shadows_enabled {
                let vp = self.camera.view_projection_matrix();
                let dir = self.computed_lighting.directional_dir;
                let cam_dist = self.camera.distance();
                self.computed_shadow =
                    crate::style::compute_shadow_cascades(&vp, dir, cam_dist, &config.shadow);
            } else {
                self.computed_shadow = crate::style::ComputedShadow::default();
            }
        }

        // -- Recompute sky params for this frame ----------------------------
        {
            let style_sky = self.style.as_ref().and_then(|s| s.document().sky());
            let effective_sky = self.sky_config.as_ref().or(style_sky);
            if let Some(sky) = effective_sky {
                // Fallback sun direction from the effective light config.
                let style_lights = self.style.as_ref().and_then(|s| s.document().lights());
                let effective_lights = self.light_config.as_ref().or(style_lights);
                let fallback_sun = effective_lights
                    .map(|l| l.directional.direction)
                    .unwrap_or([210.0, 45.0]);
                self.computed_sky = crate::style::compute_sky(sky, fallback_sun);
            } else {
                self.computed_sky = crate::style::ComputedSky::default();
            }
        }

        // -- Recompute precipitation params for this frame ------------------
        {
            self.precipitation_time += dt.max(0.0);

            let style_rain = self.style.as_ref().and_then(|s| s.document().rain());
            let effective_rain = self.rain_config.as_ref().or(style_rain);
            self.computed_rain = match effective_rain {
                Some(cfg) => crate::style::compute_precipitation(cfg),
                None => crate::style::ComputedPrecipitation::default(),
            };

            let style_snow = self.style.as_ref().and_then(|s| s.document().snow());
            let effective_snow = self.snow_config.as_ref().or(style_snow);
            self.computed_snow = match effective_snow {
                Some(cfg) => crate::style::compute_precipitation(cfg),
                None => crate::style::ComputedPrecipitation::default(),
            };
        }

        // -- Recompute raster-particle params for this frame ----------------
        {
            self.raster_particle_time += dt.max(0.0);
            let effective_config = self.raster_particle_config.as_ref();
            let flow = self.flow_field.as_deref();
            self.computed_raster_particle = match effective_config {
                Some(cfg) => crate::style::compute_raster_particle(cfg, flow),
                None => crate::style::ComputedRasterParticle::default(),
            };
        }

        self.finish_frame_budget_diagnostics(update_started.elapsed().as_secs_f64());
    }

    /// Forward an input event to the camera controller.
    ///
    /// [`Touch`](InputEvent::Touch) events are routed through the
    /// built-in [`GestureRecognizer`](crate::gesture::GestureRecognizer),
    /// which converts multi-touch sequences into pan / zoom / rotate
    /// events before forwarding them to the camera controller.
    pub fn handle_input(&mut self, event: InputEvent) {
        if let InputEvent::Touch(contact) = event {
            let derived = self.gesture_recognizer.process(contact);
            for e in derived {
                CameraController::handle_event(&mut self.camera, e, &self.constraints);
            }
            return;
        }
        CameraController::handle_event(&mut self.camera, event, &self.constraints);
    }

    /// Access the gesture recognizer (e.g. to call [`reset`](crate::gesture::GestureRecognizer::reset)).
    pub fn gesture_recognizer(&self) -> &crate::gesture::GestureRecognizer {
        &self.gesture_recognizer
    }

    /// Convenience: calls `update_with_dt(1.0 / 60.0)`.
    pub fn update(&mut self) {
        self.update_with_dt(1.0 / 60.0);
    }

    /// Begin a fly-to animation.
    ///
    /// When [`FlyToOptions::prefetch_route`](crate::camera_animator::FlyToOptions::prefetch_route)
    /// is `true` (the default) and a target center is provided, the
    /// engine installs a great-circle prefetch polyline from the current
    /// camera target to the destination, then clears it automatically
    /// when the animation completes.  This causes the tile selection
    /// loop to start loading destination tiles mid-flight, hiding
    /// network latency at arrival.
    pub fn fly_to(&mut self, options: crate::camera_animator::FlyToOptions) {
        if options.prefetch_route {
            if let Some(dest) = options.center {
                let origin = *self.camera.target();
                let route = crate::geo_wrap::great_circle_polyline(
                    origin,
                    dest,
                    options.prefetch_route_samples,
                );
                self.set_prefetch_route(route);
                // Mark as engine-installed *after* set_prefetch_route
                // (which always clears the flag) so it can be auto-cleared
                // when the animation completes.
                self.prefetch_route_auto = self.prefetch_route.is_some();
            }
        }
        self.animator.start_fly_to(&mut self.camera, &options);
    }

    /// Begin an ease-to animation.
    ///
    /// When [`EaseToOptions::prefetch_route`](crate::camera_animator::EaseToOptions::prefetch_route)
    /// is `true` (the default) and a target center is provided, the
    /// engine installs a great-circle prefetch polyline -- see
    /// [`Self::fly_to`] for details.
    pub fn ease_to(&mut self, options: crate::camera_animator::EaseToOptions) {
        if options.prefetch_route {
            if let Some(dest) = options.center {
                let origin = *self.camera.target();
                let route = crate::geo_wrap::great_circle_polyline(
                    origin,
                    dest,
                    options.prefetch_route_samples,
                );
                self.set_prefetch_route(route);
                self.prefetch_route_auto = self.prefetch_route.is_some();
            }
        }
        self.animator.start_ease_to(&mut self.camera, &options);
    }

    /// Immediately jump the camera to the given state.
    pub fn try_jump_to(
        &mut self,
        target: GeoCoord,
        distance: f64,
        pitch: Option<f64>,
        yaw: Option<f64>,
    ) -> Result<(), RobustnessError> {
        self.try_set_camera_target(target)?;
        require_positive("distance", distance)?;
        if let Some(pitch) = pitch {
            require_finite("pitch", pitch)?;
        }
        if let Some(yaw) = yaw {
            require_finite("yaw", yaw)?;
        }

        self.animator.cancel();
        self.try_set_camera_distance(distance)?;
        if let Some(p) = pitch {
            self.try_set_camera_pitch(p)?;
        }
        if let Some(y) = yaw {
            self.try_set_camera_yaw(y)?;
        }
        Ok(())
    }

    /// Immediately jump the camera to the given state.
    ///
    /// Invalid values are ignored; use [`try_jump_to`](Self::try_jump_to) to
    /// receive validation errors.
    pub fn jump_to(
        &mut self,
        target: GeoCoord,
        distance: f64,
        pitch: Option<f64>,
        yaw: Option<f64>,
    ) {
        let _ = self.try_jump_to(target, distance, pitch, yaw);
    }

    /// Tick the camera animator and recompute zoom / viewport / frustum.
    pub fn update_camera(&mut self, dt: f64) {
        self.animator.tick(&mut self.camera, dt);

        // Normalize the camera longitude after every animation tick to
        // keep it within [-180, 180).  Without this, fly-to and ease-to
        // animations that cross the antimeridian can leave the camera in
        // a different world copy, causing viewport_bounds and tile
        // selection to diverge and tiles to stop rendering.  This matches
        // the Mapbox/MapLibre wrap-jump handling behavior.
        {
            let target = *self.camera.target();
            let wrapped_lon = wrap_lon_180(target.lon);
            if (wrapped_lon - target.lon).abs() > 1e-12 {
                self.camera
                    .set_target(GeoCoord::from_lat_lon(target.lat, wrapped_lon));
            }
        }

        let mpp = self.camera.meters_per_pixel();
        self.zoom_level = Self::mpp_to_zoom(mpp);
        self.viewport_bounds = self.compute_viewport_bounds();
        self.scene_viewport_bounds = self.compute_scene_viewport_bounds();
        self.frustum = Some(Frustum::from_view_projection(
            &self.camera.view_projection_matrix(),
        ));
        self.update_camera_motion_state(dt);

        let fractional_zoom = self.fractional_zoom();
        self.camera_zoom_delta = self
            .previous_fractional_zoom
            .map_or(0.0, |previous| fractional_zoom - previous);
        self.previous_fractional_zoom = Some(fractional_zoom);
    }

    /// Build a detached per-frame snapshot for renderers.
    pub fn frame_output(&self) -> FrameOutput {
        let terrain_active = self.terrain.enabled() && !self.terrain_meshes.is_empty();
        FrameOutput {
            view_projection: self.camera.view_projection_matrix(),
            frustum: self.frustum.clone(),
            tiles: Arc::clone(&self.visible_tiles),
            terrain: Arc::clone(&self.terrain_meshes),
            hillshade: Arc::clone(&self.hillshade_rasters),
            vectors: Arc::clone(&self.vector_meshes),
            models: Arc::clone(&self.model_instances),
            symbols: Arc::clone(&self.placed_symbols),
            visualization: Arc::clone(&self.visualization_overlays),
            placeholders: Arc::clone(&self.loading_placeholders),
            image_overlays: Arc::clone(&self.image_overlays),
            zoom_level: self.zoom_level,
            drape_enabled: terrain_active,
            frame_budget: self.frame_budget_diagnostics,
        }
    }

    /// Query the terrain elevation at a geographic coordinate.
    pub fn elevation_at(&self, coord: &GeoCoord) -> Option<f64> {
        self.terrain.elevation_at(coord)
    }

    /// Unproject a screen pixel to a geographic coordinate (flat ground).
    pub fn screen_to_geo(&self, px: f64, py: f64) -> Option<GeoCoord> {
        self.camera.screen_to_geo(px, py)
    }

    /// Project a geographic coordinate to a screen-space pixel position.
    ///
    /// Returns `(px, py)` in logical pixels with `(0, 0)` at the
    /// top-left corner of the viewport, or `None` if the point is
    /// behind the camera.
    pub fn geo_to_screen(&self, geo: &GeoCoord) -> Option<(f64, f64)> {
        self.camera.geo_to_screen(geo)
    }

    /// Fit the camera to a geographic bounding box.
    ///
    /// Computes the center and zoom level that make the entire bounding
    /// box visible, accounting for optional padding.  Depending on
    /// `options.animate`, the transition may be animated (`fly_to`) or
    /// instant (`jump_to`).
    pub fn try_fit_bounds(
        &mut self,
        bounds: &GeoBounds,
        options: &FitBoundsOptions,
    ) -> Result<(), RobustnessError> {
        validate_fit_bounds_inputs(bounds, options)?;
        let center = bounds.center();

        // Project SW and NE to world meters.
        let sw_world = WebMercator::project_clamped(&bounds.sw());
        let ne_world = WebMercator::project_clamped(&bounds.ne());

        let dx = (ne_world.position.x - sw_world.position.x).abs();
        let dy = (ne_world.position.y - sw_world.position.y).abs();

        // Subtract padding from the effective viewport.
        let vw =
            (self.camera.viewport_width() as f64 - options.padding.left - options.padding.right)
                .max(1.0);
        let vh =
            (self.camera.viewport_height() as f64 - options.padding.top - options.padding.bottom)
                .max(1.0);

        // Meters-per-pixel required to fit the bounds.
        let mpp_x = dx / vw;
        let mpp_y = dy / vh;
        let mpp = mpp_x.max(mpp_y);

        // Convert mpp to zoom.
        let zoom = if mpp <= 0.0 || !mpp.is_finite() {
            MAX_ZOOM as f64
        } else {
            (WGS84_CIRCUMFERENCE / (mpp * TILE_PX))
                .log2()
                .clamp(0.0, MAX_ZOOM as f64)
        };

        // Clamp to max_zoom.
        let zoom = match options.max_zoom {
            Some(mz) => zoom.min(mz),
            None => zoom,
        };

        if options.animate {
            let fly = crate::camera_animator::FlyToOptions {
                center: Some(center),
                zoom: Some(zoom),
                bearing: options.bearing,
                pitch: options.pitch,
                duration: options.duration,
                ..Default::default()
            };
            self.fly_to(fly);
        } else {
            // Convert zoom to distance.
            let is_perspective = matches!(self.camera.mode(), CameraMode::Perspective);
            let distance = {
                let mpp = WGS84_CIRCUMFERENCE / (2.0_f64.powf(zoom) * TILE_PX);
                let vis_h = mpp * self.camera.viewport_height().max(1) as f64;
                if is_perspective {
                    vis_h / (2.0 * (self.camera.fov_y() / 2.0).tan())
                } else {
                    vis_h / 2.0
                }
            };
            self.try_jump_to(center, distance, options.pitch, options.bearing)?;
        }
        Ok(())
    }

    /// Fit the camera to a geographic bounding box.
    ///
    /// Invalid bounds/options are ignored; use
    /// [`try_fit_bounds`](Self::try_fit_bounds) to surface validation errors.
    pub fn fit_bounds(&mut self, bounds: &GeoBounds, options: &FitBoundsOptions) {
        let _ = self.try_fit_bounds(bounds, options);
    }

    /// Cast a ray and intersect with the flat ground plane (z = 0).
    pub fn ray_to_geo(&self, origin: glam::DVec3, direction: glam::DVec3) -> Option<GeoCoord> {
        if direction.z.abs() < 1e-12 {
            return None;
        }
        let t = -origin.z / direction.z;
        if t < 0.0 {
            return None;
        }
        let hit = origin + direction * t;
        let world = self.camera.target_world();
        let world_hit = WorldCoord::new(hit.x + world.x, hit.y + world.y, 0.0);
        Some(self.camera.projection().unproject(&world_hit))
    }

    /// Cast a ray and intersect with the terrain surface.
    ///
    /// Falls back to flat ground intersection if terrain is disabled or
    /// no intersection is found.
    pub fn ray_to_geo_on_terrain(
        &self,
        origin: glam::DVec3,
        direction: glam::DVec3,
    ) -> Option<GeoCoord> {
        if !self.terrain.enabled() {
            return self.ray_to_geo(origin, direction);
        }

        let world = self.camera.target_world();
        let steps = 64;
        let max_t = self.camera.distance() * 4.0;
        let step = max_t / steps as f64;

        let mut prev_above = true;
        for i in 0..=steps {
            let t = step * i as f64;
            let p = origin + direction * t;
            let world_hit = WorldCoord::new(p.x + world.x, p.y + world.y, p.z);
            let geo = self.camera.projection().unproject(&world_hit);
            let elev = self.terrain.elevation_at(&geo).unwrap_or(0.0);
            let above = p.z >= elev;
            if !above && prev_above && i > 0 {
                // Linear interpolation between previous and current step.
                let prev_t = step * (i - 1) as f64;
                let prev_p = origin + direction * prev_t;
                let prev_world = WorldCoord::new(prev_p.x + world.x, prev_p.y + world.y, prev_p.z);
                let prev_geo = self.camera.projection().unproject(&prev_world);
                let prev_elev = self.terrain.elevation_at(&prev_geo).unwrap_or(0.0);
                let prev_height = prev_p.z - prev_elev;
                let curr_height = p.z - elev;
                let frac = prev_height / (prev_height - curr_height);
                let hit_t = prev_t + (t - prev_t) * frac;
                let hit = origin + direction * hit_t;
                let hit_world = WorldCoord::new(hit.x + world.x, hit.y + world.y, hit.z);
                return Some(self.camera.projection().unproject(&hit_world));
            }
            prev_above = above;
        }
        // Fallback to flat ground.
        self.ray_to_geo(origin, direction)
    }

    /// Cast a ray and intersect with the flat ground plane, ignoring terrain.
    pub fn ray_to_flat_geo(&self, origin: glam::DVec3, direction: glam::DVec3) -> Option<GeoCoord> {
        self.ray_to_geo(origin, direction)
    }

    /// Screen-to-geo through the terrain surface.
    pub fn screen_to_geo_on_terrain(&self, px: f64, py: f64) -> Option<GeoCoord> {
        let (origin, direction) = self.camera.screen_to_ray(px, py);
        self.ray_to_geo_on_terrain(origin, direction)
    }

    // =====================================================================
    // Synchronous layer update (fallback when no async pipeline)
    // =====================================================================

    // Full synchronous layer update (tile + heavy layers).
    //
    // Used by the non-animation path and the async dispatch path.
    // =====================================================================
    // Async dispatch + poll
    // =====================================================================

    // =====================================================================
    // Private helpers
    // =====================================================================

    /// Camera target in Web Mercator world coordinates.
    fn mercator_camera_world(&self) -> (f64, f64) {
        let w = WebMercator::project(self.camera.target());
        (w.position.x, w.position.y)
    }

    fn update_camera_motion_state(&mut self, dt: f64) {
        self.camera_motion_time_seconds += dt.max(0.0);

        let current_wrapped = self.mercator_camera_world();
        let current_target = if let Some(last) = self.camera_motion_samples.back() {
            glam::DVec2::new(
                last.target_world.x
                    + heavy_layers::wrapped_world_delta(current_wrapped.0 - last.target_world.x),
                current_wrapped.1,
            )
        } else {
            glam::DVec2::new(current_wrapped.0, current_wrapped.1)
        };

        self.camera_motion_samples.push_back(CameraMotionSample {
            time_seconds: self.camera_motion_time_seconds,
            target_world: current_target,
        });
        self.trim_camera_motion_samples();
        self.recompute_camera_motion_state();
    }

    fn trim_camera_motion_samples(&mut self) {
        let max_samples = self.camera_velocity_config.sample_window.max(1) + 1;
        while self.camera_motion_samples.len() > max_samples {
            self.camera_motion_samples.pop_front();
        }
    }

    fn recompute_camera_motion_state(&mut self) {
        let pan_velocity_world = if let (Some(first), Some(last)) = (
            self.camera_motion_samples.front(),
            self.camera_motion_samples.back(),
        ) {
            let dt = last.time_seconds - first.time_seconds;
            if dt > 1e-9 {
                (last.target_world - first.target_world) / dt
            } else {
                glam::DVec2::ZERO
            }
        } else {
            glam::DVec2::ZERO
        };

        let current_wrapped = self.mercator_camera_world();
        let current_target_world = glam::DVec2::new(current_wrapped.0, current_wrapped.1);
        let look_ahead = self.camera_velocity_config.look_ahead_seconds.max(0.0);
        let predicted_delta = pan_velocity_world * look_ahead;

        self.camera_motion_state = CameraMotionState {
            pan_velocity_world,
            predicted_target_world: current_target_world + predicted_delta,
            predicted_viewport_bounds: heavy_layers::translated_world_bounds(
                &self.viewport_bounds,
                predicted_delta,
            ),
        };
    }

    /// Camera target in the active scene projection.
    /// Convert meters-per-pixel to an integer zoom level.
    fn mpp_to_zoom(mpp: f64) -> u8 {
        if mpp <= 0.0 || !mpp.is_finite() {
            return MAX_ZOOM;
        }
        let z = (WGS84_CIRCUMFERENCE / (mpp * TILE_PX)).log2();
        (z.round() as u8).min(MAX_ZOOM)
    }

    /// Compute the viewport bounding box in Web Mercator world coordinates.
    fn compute_viewport_bounds(&self) -> WorldBounds {
        use rustial_math::WebMercator;

        let w = self.camera.viewport_width() as f64;
        let h = self.camera.viewport_height() as f64;

        if w <= 0.0 || h <= 0.0 {
            let zero = WorldCoord::new(0.0, 0.0, 0.0);
            return WorldBounds::new(zero, zero);
        }

        let cam = &self.camera;

        // Check if camera supports orthographic bounds directly.
        if cam.mode() == CameraMode::Orthographic {
            let half_w = cam.distance() * (w / h).max(1.0);
            let half_h = cam.distance() / (w / h).min(1.0);
            let target = WebMercator::project(cam.target());
            let overscan = 1.3;
            return WorldBounds::new(
                WorldCoord::new(
                    target.position.x - half_w * overscan,
                    target.position.y - half_h * overscan,
                    0.0,
                ),
                WorldCoord::new(
                    target.position.x + half_w * overscan,
                    target.position.y + half_h * overscan,
                    0.0,
                ),
            );
        }

        let mut min_x = f64::MAX;
        let mut min_y = f64::MAX;
        let mut max_x = f64::MIN;
        let mut max_y = f64::MIN;
        let mut any_hit = false;

        for (sx, sy) in viewport_sample_points(w, h) {
            if let Some(geo) = cam.screen_to_geo(sx, sy) {
                let world = WebMercator::project_clamped(&geo);
                min_x = min_x.min(world.position.x);
                min_y = min_y.min(world.position.y);
                max_x = max_x.max(world.position.x);
                max_y = max_y.max(world.position.y);
                any_hit = true;
            }
        }

        if !any_hit {
            let target = WebMercator::project(cam.target());
            let mpp = cam.meters_per_pixel();
            let half_w = mpp * w * 0.5;
            let half_h = mpp * h * 0.5;
            return WorldBounds::new(
                WorldCoord::new(target.position.x - half_w, target.position.y - half_h, 0.0),
                WorldCoord::new(target.position.x + half_w, target.position.y + half_h, 0.0),
            );
        }

        let overscan = perspective_viewport_overscan(cam.pitch());
        let cx = (min_x + max_x) * 0.5;
        let cy = (min_y + max_y) * 0.5;
        let hw = (max_x - min_x) * 0.5 * overscan;
        let hh = (max_y - min_y) * 0.5 * overscan;

        // Pitch-adaptive horizon clamp: intersect the perspective AABB
        // with a disc-bounding box centred on the camera target. This
        // both (a) prevents enumeration of millions of far-distance
        // tiles near the horizon and (b) guarantees the camera-target
        // neighbourhood stays inside the bounds even when the raw AABB
        // centroid is shifted forward by extreme pitch.
        let horizon_r = pitch_horizon_radius_m(cam.distance(), cam.pitch());
        let target_world = WebMercator::project(cam.target());
        let raw_min_x = cx - hw;
        let raw_max_x = cx + hw;
        let raw_min_y = cy - hh;
        let raw_max_y = cy + hh;
        let clamp_min_x = (target_world.position.x - horizon_r).max(raw_min_x);
        let clamp_max_x = (target_world.position.x + horizon_r).min(raw_max_x);
        let clamp_min_y = (target_world.position.y - horizon_r).max(raw_min_y);
        let clamp_max_y = (target_world.position.y + horizon_r).min(raw_max_y);
        WorldBounds::new(
            WorldCoord::new(clamp_min_x, clamp_min_y, 0.0),
            WorldCoord::new(clamp_max_x, clamp_max_y, 0.0),
        )
    }

    /// Compute the viewport bounding box in the active scene projection.
    fn compute_scene_viewport_bounds(&self) -> WorldBounds {
        let w = self.camera.viewport_width() as f64;
        let h = self.camera.viewport_height() as f64;

        if w <= 0.0 || h <= 0.0 {
            let zero = WorldCoord::new(0.0, 0.0, 0.0);
            return WorldBounds::new(zero, zero);
        }

        let cam = &self.camera;
        let proj = cam.projection();

        if cam.mode() == CameraMode::Orthographic {
            let half_w = cam.distance() * (w / h).max(1.0);
            let half_h = cam.distance() / (w / h).min(1.0);
            let target = proj.project(cam.target());
            let overscan = 1.3;
            return WorldBounds::new(
                WorldCoord::new(
                    target.position.x - half_w * overscan,
                    target.position.y - half_h * overscan,
                    0.0,
                ),
                WorldCoord::new(
                    target.position.x + half_w * overscan,
                    target.position.y + half_h * overscan,
                    0.0,
                ),
            );
        }

        let mut min_x = f64::MAX;
        let mut min_y = f64::MAX;
        let mut max_x = f64::MIN;
        let mut max_y = f64::MIN;
        let mut any_hit = false;

        for (sx, sy) in viewport_sample_points(w, h) {
            if let Some(geo) = cam.screen_to_geo(sx, sy) {
                let world = proj.project(&geo);
                min_x = min_x.min(world.position.x);
                min_y = min_y.min(world.position.y);
                max_x = max_x.max(world.position.x);
                max_y = max_y.max(world.position.y);
                any_hit = true;
            }
        }

        if !any_hit {
            let target = proj.project(cam.target());
            let mpp = cam.meters_per_pixel();
            let half_w = mpp * w * 0.5;
            let half_h = mpp * h * 0.5;
            return WorldBounds::new(
                WorldCoord::new(target.position.x - half_w, target.position.y - half_h, 0.0),
                WorldCoord::new(target.position.x + half_w, target.position.y + half_h, 0.0),
            );
        }

        let overscan = perspective_viewport_overscan(cam.pitch());
        let cx = (min_x + max_x) * 0.5;
        let cy = (min_y + max_y) * 0.5;
        let hw = (max_x - min_x) * 0.5 * overscan;
        let hh = (max_y - min_y) * 0.5 * overscan;

        // Pitch-adaptive horizon clamp (see `pitch_horizon_radius_m`):
        // intersect with a disc-bounding box around the camera target.
        let horizon_r = pitch_horizon_radius_m(cam.distance(), cam.pitch());
        let target_world = proj.project(cam.target());
        let raw_min_x = cx - hw;
        let raw_max_x = cx + hw;
        let raw_min_y = cy - hh;
        let raw_max_y = cy + hh;
        let clamp_min_x = (target_world.position.x - horizon_r).max(raw_min_x);
        let clamp_max_x = (target_world.position.x + horizon_r).min(raw_max_x);
        let clamp_min_y = (target_world.position.y - horizon_r).max(raw_min_y);
        let clamp_max_y = (target_world.position.y + horizon_r).min(raw_max_y);
        WorldBounds::new(
            WorldCoord::new(clamp_min_x, clamp_min_y, 0.0),
            WorldCoord::new(clamp_max_x, clamp_max_y, 0.0),
        )
    }

    /// Re-evaluate the attached style runtime at the current zoom.
    fn sync_attached_style_runtime(&mut self) -> Result<(), StyleError> {
        let Some(style) = self.style.as_ref() else {
            return Ok(());
        };
        let doc = style.document();
        let ctx = crate::style::StyleEvalContext {
            zoom: self.fractional_zoom() as f32,
        };
        let now = self.style_time;

        // Walk each style layer and update transition state.
        for style_layer in doc.layers() {
            let (layer_id, transition_spec, opacity, color, secondary_color, width, height, base) =
                extract_transition_props(style_layer, ctx, &doc.transition());
            let state = self
                .layer_transitions
                .entry(layer_id.to_owned())
                .or_insert_with(|| {
                    crate::style::LayerTransitionState::from_initial(
                        transition_spec,
                        opacity,
                        color,
                        secondary_color,
                        width,
                        height,
                        base,
                    )
                });
            state.update(now, opacity, color, secondary_color, width, height, base);
        }
        Ok(())
    }

    /// Replace an existing layer with the same name or push a new one.
    fn replace_or_push_named_layer(&mut self, name: &str, layer: Box<dyn crate::layer::Layer>) {
        if let Some(index) = self.layers.index_of(name) {
            let _ = self.layers.remove(index);
            self.layers.insert(index, layer);
        } else {
            self.layers.push(layer);
        }
        self.style = None;
    }
}

/// Extract the transitionable paint-property values from a [`StyleLayer`]
/// at the given zoom.
///
/// Returns `(id, spec, opacity, color, secondary_color, width, height, base)`.
fn extract_transition_props<'a>(
    layer: &'a crate::style::StyleLayer,
    ctx: crate::style::StyleEvalContext,
    global_transition: &crate::style::TransitionSpec,
) -> (
    &'a str,
    crate::style::TransitionSpec,
    f32,
    [f32; 4],
    [f32; 4],
    f32,
    f32,
    f32,
) {
    use crate::style::StyleLayer;

    let meta = layer.meta();
    let spec = if meta.transition.is_active() {
        meta.transition
    } else {
        *global_transition
    };
    let opacity = meta.opacity.evaluate_with_context(ctx);

    let transparent: [f32; 4] = [0.0, 0.0, 0.0, 0.0];
    let (color, secondary_color, width, height, base) = match layer {
        StyleLayer::Fill(f) => (
            f.fill_color.evaluate_with_context(ctx),
            f.outline_color.evaluate_with_context(ctx),
            f.outline_width.evaluate_with_context(ctx),
            0.0,
            0.0,
        ),
        StyleLayer::Line(l) => (
            l.color.evaluate_with_context(ctx),
            transparent,
            l.width.evaluate_with_context(ctx),
            0.0,
            0.0,
        ),
        StyleLayer::Circle(c) => (
            c.color.evaluate_with_context(ctx),
            c.stroke_color.evaluate_with_context(ctx),
            c.radius.evaluate_with_context(ctx),
            0.0,
            0.0,
        ),
        StyleLayer::FillExtrusion(e) => (
            e.color.evaluate_with_context(ctx),
            transparent,
            0.0,
            e.height.evaluate_with_context(ctx),
            e.base.evaluate_with_context(ctx),
        ),
        StyleLayer::Symbol(s) => (
            s.color.evaluate_with_context(ctx),
            s.halo_color.evaluate_with_context(ctx),
            s.size.evaluate_with_context(ctx),
            0.0,
            0.0,
        ),
        StyleLayer::Heatmap(h) => (
            h.color.evaluate_with_context(ctx),
            transparent,
            h.radius.evaluate_with_context(ctx),
            0.0,
            0.0,
        ),
        StyleLayer::Background(b) => (
            b.color.evaluate_with_context(ctx),
            transparent,
            0.0,
            0.0,
            0.0,
        ),
        _ => (transparent, transparent, 0.0, 0.0, 0.0),
    };

    (
        meta.id.as_str(),
        spec,
        opacity,
        color,
        secondary_color,
        width,
        height,
        base,
    )
}
