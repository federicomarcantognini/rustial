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
//!    field access (`camera`, `vector_meshes`, `model_placements`) or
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
//!    - `model_placements` -- 3D model placements collected from all visible
//!      [`ModelLayer`](crate::layers::ModelLayer)s during the last `update()`.
//!    - `placed_symbols` -- Placed symbols after collision resolution.
//!
//! ## Thread safety
//!
//! `MapState` is `Send + Sync`. Hosts that share it across threads wrap
//! it in their own lock, such as `RwLock`, giving shared read access for
//! renderers and exclusive write access for the input / update path.
//!
//! ## Coordinate conventions
//!
//! All world-space positions are in **Web Mercator meters**, and the
//! camera uses a **camera-relative** origin to avoid f32 jitter at
//! large coordinates.  See the [`camera`](crate::camera) module docs
//! for the full coordinate-system description.
// ---------------------------------------------------------------------------

use crate::async_data::{
    AsyncDataPipeline, AsyncDispatchBudget, AsyncDispatchLimits, DataTaskPool, TerrainTaskInput,
    VectorCacheKey, VectorTaskInput,
};
use crate::camera::camera_animator::CameraAnimator;
use crate::camera::camera_projection::CameraProjection;
use crate::camera::{Camera, CameraConstraints, CameraController, CameraMode};
use crate::contracts::robustness::{
    require_finite, require_positive, require_viewport, RobustnessError,
};
use crate::geo_wrap::wrap_lon_180;
use crate::geometry::{FeatureCollection, PropertyValue};
use crate::interaction::input::InputEvent;
use crate::interaction::picking::{
    HitCategory, HitProvenance, PickHit, PickOptions, PickQuery, PickResult,
};
use crate::interaction::query::{
    feature_id_for_feature, geometry_hit_distance, FeatureState, FeatureStateId, QueriedFeature,
    QueryOptions,
};
use crate::layer::Layer;
use crate::layer::LayerId;
use crate::layers::{LayerStack, VectorMeshData, VectorStyle};
use crate::loading_placeholder::{LoadingPlaceholder, PlaceholderGenerator, PlaceholderStyle};
use crate::models::{prepare_model_draws, ModelPlacement, PreparedModelDraw};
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
use crate::tiles::tile_cache::TileCacheStats;
use crate::tiles::tile_lifecycle::TileLifecycleDiagnostics;
use crate::tiles::tile_manager::{TileManagerCounters, TileSelectionStats, VisibleTile};
use crate::tiles::tile_request_coordinator::{
    CoordinatorConfig, CoordinatorStats, SourcePriority, TileRequestCoordinator,
};
use crate::tiles::tile_source::TileSourceDiagnostics;
use rustial_math::{
    Frustum, GeoBounds, GeoCoord, TileId, WebMercator, WorldBounds, WorldCoord, MAX_ZOOM,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

mod api;
mod async_pipeline;
mod construction_grid;
mod fit_bounds;
mod heavy_layers;
pub(crate) mod local_frame;
mod picking;
mod raster;
#[cfg(test)]
mod tests;
mod tile_selection;
mod update_cycle;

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

/// Frames the tile + heavy-layer pipeline keeps running after the camera stops
/// moving, so tiles requested on the final motion frame are still polled and
/// integrated instead of being orphaned by idle-gating.
const PIPELINE_SETTLE_FRAMES: u32 = 3;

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

/// View-aligned safety cap (as a multiple of camera distance) applied to the
/// orthographic viewport footprint. A parallel view pitched close to the
/// horizon projects its far viewport edge arbitrarily far; this cap keeps the
/// enumerated tile count bounded without affecting normal pitched views (whose
/// sampled footprint stays well under this multiple of the camera distance).
const ORTHOGRAPHIC_FOOTPRINT_CAP_FACTOR: f64 = 8.0;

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

/// How bounds should be scaled into the viewport.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FitBoundsMode {
    /// Keep every bound edge visible, potentially leaving unused viewport space.
    #[default]
    Contain,
    /// Fill the viewport, allowing the non-binding axis to extend beyond it.
    Cover,
}

/// Options for [`MapState::fit_bounds`].
///
/// Fits the supported planar projections (Web Mercator and equirectangular).
/// Experimental globe and vertical-perspective projections return an error.
#[derive(Debug, Clone)]
pub struct FitBoundsOptions {
    /// Padding in logical pixels.
    pub padding: FitBoundsPadding,
    /// Whether the bounds should be contained by or cover the viewport.
    pub mode: FitBoundsMode,
    /// Maximum zoom level to use. `None` uses the engine's maximum zoom.
    /// This cap takes precedence over filling the viewport in `Cover` mode.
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
            mode: FitBoundsMode::Contain,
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
    /// Process-unique style revision.
    style_revision: u64,
    /// Process-unique feature data revision.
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

    /// Visible raster imagery, composited in layer-stack order.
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

    /// Prepared camera-relative 3D model primitive draws.
    ///
    /// Wrapped in `Arc` for zero-copy sharing with render threads.
    pub models: Arc<Vec<PreparedModelDraw>>,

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

    /// Host-controlled animation time in seconds, used by animated line
    /// patterns. This value is not advanced by the engine.
    pub line_animation_time: f64,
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
    /// when the overall update exceeds [`engine_update_budget_seconds`](FrameBudgetConfig::engine_update_budget_seconds).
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
            engine_update_budget_seconds: 0.016,
            max_async_tasks_per_frame: 64,
            max_pending_terrain_tasks: 96,
            max_pending_vector_tasks: 32,
            max_pending_vector_bucket_tasks: 512,
            max_pending_decode_tasks: 96,
            // 8 ms per stage by default, about half of a 60 FPS frame.  These are soft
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
    /// in milliseconds, for checking each stage against its soft budget.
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
    /// Camera animator tick + derived viewport / frustum recompute.
    pub camera: f32,
    /// Visualization + image overlay collection.
    pub overlays: f32,
    /// Loading-placeholder regeneration.
    pub placeholders: f32,
    /// Attached style runtime / layer transition evaluation.
    pub style: f32,
    /// Fog, lighting, shadows, sky, precipitation, raster particles.
    pub atmosphere: f32,
    /// Pending frame overrides, churn sampling, budget undersized tracking.
    pub finalize: f32,
}

impl EngineUpdateBreakdownMs {
    /// Sum of pipeline buckets (selection through vector).
    #[inline]
    pub fn pipeline_accounted(&self) -> f32 {
        self.selection + self.request + self.cache + self.terrain + self.vector
    }

    /// Sum of all instrumented buckets.
    #[inline]
    pub fn frame_accounted(&self) -> f32 {
        self.pipeline_accounted()
            + self.camera
            + self.overlays
            + self.placeholders
            + self.style
            + self.atmosphere
            + self.finalize
    }

    /// Residual wall time not attributed to a bucket (should be near zero).
    #[inline]
    pub fn unaccounted(&self, total_ms: f32) -> f32 {
        (total_ms - self.frame_accounted()).max(0.0)
    }
}

/// Event describing a change in the engine-managed scene world origin.
///
/// Emitted by [`MapState::origin_shift_since`] when the new origin has
/// drifted at least `threshold_meters` from the last sampled value.
/// Embedders that maintain scene-relative geometry (network meshes, agent
/// instances, debug overlays) can listen for this and apply `delta` to
/// their data instead of rebuilding from scratch.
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
    /// 1.0 indicate per-tile overlap (e.g. cross-fades).
    pub effective_screen_coverage: f32,
    /// Engine-recommended `expected_visible_tiles` for the current
    /// viewport and camera pitch (steeper pitch uses a larger horizon-fill
    /// factor).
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
/// | Read model placements | [`model_placements()`](Self::model_placements) |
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
    /// Host-controlled time source for animated vector line flow.
    line_animation_time: f64,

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
    /// compute the rolling request churn rate, which drives raster request
    /// backpressure.
    churn_samples: std::collections::VecDeque<(f64, u64)>,
    /// Monotonic clock accumulator (in seconds) used to time-stamp churn samples.
    churn_clock_seconds: f64,
    /// Most recent observed engine-update breakdown stages (for §5 visibility).
    pending_engine_update_breakdown_ms: EngineUpdateBreakdownMs,
    /// Monotonic counter bumped whenever the layer stack or hosted overlay inputs change.
    layers_revision: u64,
    /// Last view fingerprint used for idle tile-selection gating.
    last_view_fingerprint: u64,
    /// Last atmosphere-input fingerprint used for idle atmosphere gating.
    last_atmosphere_fingerprint: u64,
    /// Layer revision observed at the last overlay collect.
    last_overlay_layers_revision: u64,
    /// Feature-state generation observed at the last overlay collect.
    last_overlay_feature_state_generation: u64,
    /// Visible-tile Arc identity observed at the last placeholder refresh.
    last_placeholder_visible_tiles_ptr: usize,
    /// One-shot request to force a tile-selection pass on the next update,
    /// even when the camera view is unchanged. Set by
    /// [`MapState::request_tile_reselection`] after a tile-source swap so the
    /// basemap reappears without waiting for a camera move.
    tile_reselection_requested: bool,
    /// Countdown of frames the tile + heavy-layer pipeline keeps running after
    /// the last camera movement, so in-flight tile requests are polled and
    /// integrated before idle-gating skips the pipeline.
    pipeline_settle_frames: u32,
    /// Last time an `engine update over budget` warning was logged.  Used to
    /// throttle log spam to ~1 Hz when frames are persistently above the WARN threshold.
    last_over_budget_log_instant: Option<web_time::Instant>,
    /// Count of WARN-threshold over-budget frames suppressed since the last logged warning.
    suppressed_over_budget_frames: u32,
    /// Timestamps of recent over-budget frames within `OVER_BUDGET_WINDOW`.
    /// Used to suppress isolated single-frame hitches (GC, OS scheduling,
    /// async drops) and only WARN when the engine is sustained over budget.
    recent_over_budget_events: std::collections::VecDeque<web_time::Instant>,
    /// Rolling count of recent frames in which the visible-tile budget
    /// looked undersized (`thrash_detected`, `dropped_by_draw_budget > 0`,
    /// or the engine update breached its wall-time budget).  Used by
    /// `TilePipelineDiagnostics::visible_tile_budget_undersized`.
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

    /// Visible raster imagery, composited in layer-stack order.
    visible_tiles: Arc<Vec<VisibleTile>>,

    raster_composer: raster::RasterComposer,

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

    /// 3D model placements collected from all visible
    /// [`ModelLayer`](crate::layers::ModelLayer)s during the last `update()`.
    pub(crate) model_placements: Arc<Vec<ModelPlacement>>,

    /// Engine-prepared primitive draws for the last `update()`.
    pub(crate) prepared_model_draws: Arc<Vec<PreparedModelDraw>>,

    /// Manual model output override to apply after the next update cycle.
    pending_model_placements: Option<Arc<Vec<ModelPlacement>>>,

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
    interaction_manager: Option<crate::interaction::interaction_manager::InteractionManager>,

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
    /// Converts raw [`TouchContact`](crate::interaction::input::TouchContact) events
    /// into pan / zoom / rotate [`InputEvent`]s.
    gesture_recognizer: crate::interaction::gesture::GestureRecognizer,

    /// Optional user fog/atmosphere override.
    fog_config: Option<crate::style::FogConfig>,

    /// Ground-surface translucency for subsurface inspection; `None` = opaque.
    ground_translucency: Option<crate::style::GroundTranslucency>,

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
            line_animation_time: 0.0,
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
            layers_revision: 1,
            last_view_fingerprint: 0,
            last_atmosphere_fingerprint: 0,
            last_overlay_layers_revision: 0,
            last_overlay_feature_state_generation: 0,
            last_placeholder_visible_tiles_ptr: 0,
            tile_reselection_requested: false,
            pipeline_settle_frames: 0,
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
            raster_composer: raster::RasterComposer::default(),
            desired_terrain_cache: None,
            covering_tiles_cache: None,
            covering_tiles_task: None,
            vector_meshes: Arc::new(Vec::new()),
            last_vector_cache_version: u64::MAX,
            last_vector_collect_signature: 0,
            vector_symbol_candidates: Arc::new(Vec::new()),
            pending_vector_meshes: None,
            model_placements: Arc::new(Vec::new()),
            prepared_model_draws: Arc::new(Vec::new()),
            pending_model_placements: None,
            placed_symbols: Arc::new(Vec::new()),
            symbol_assets: SymbolAssetRegistry::new(),
            symbol_placement: SymbolPlacementEngine::new(),
            feature_state: HashMap::new(),
            feature_state_generation: 0,
            feature_state_source_generations: HashMap::new(),
            streamed_vector_sources: HashMap::new(),
            streamed_vector_layer_fingerprints: HashMap::new(),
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
            gesture_recognizer: crate::interaction::gesture::GestureRecognizer::new(),
            fog_config: None,
            ground_translucency: None,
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
        use update_cycle::stage_ms;

        let update_started = web_time::Instant::now();
        self.churn_clock_seconds += dt.max(0.0);
        self.begin_frame_budget_diagnostics();
        let camera_start = web_time::Instant::now();
        self.update_camera(dt);
        self.pending_engine_update_breakdown_ms.camera = stage_ms(camera_start);

        let is_flying = self.animator.is_flying() || self.animator.is_easing();
        let view_fingerprint = self.compute_view_fingerprint();
        let view_changed = view_fingerprint != self.last_view_fingerprint;
        self.last_view_fingerprint = view_fingerprint;

        let selection_throttled = self.should_run_selection_update(is_flying, dt);
        let reselection_requested = std::mem::take(&mut self.tile_reselection_requested);

        // Idle-gating must keep driving the tile + heavy-layer pipeline while
        // work is still resolving. Keying it on camera movement alone orphaned
        // tiles that were requested on one frame but only polled on the next
        // stationary frame (streamed vector, async decode, sync sources that
        // respond on the following poll), leaving the map blank until the
        // camera moved. The settle window keeps polling for a few frames after
        // the camera stops; async task and streamed-symbol regeneration state
        // keep it alive until that work drains.
        if view_changed || reselection_requested {
            self.pipeline_settle_frames = PIPELINE_SETTLE_FRAMES;
        } else {
            self.pipeline_settle_frames = self.pipeline_settle_frames.saturating_sub(1);
        }
        let async_pending = self
            .async_pipeline
            .as_ref()
            .is_some_and(|pipeline| pipeline.has_pending_tasks());
        // Raster tile downloads run on a separate fetch path that is NOT
        // tracked by `async_pending`. Completed tiles are only integrated when
        // tile selection runs (it polls the source), so after a stationary
        // reselection — e.g. a theme swap that rebuilds the basemap source —
        // the settle window can expire before the network responds, leaving
        // the map blank until the camera moves. Keep the pipeline live while
        // any visible tile layer still has outstanding requests.
        let tiles_in_flight = self.has_tiles_in_flight();
        // A failed tile request leaves nothing in flight while its retry
        // backoff runs, so wake the pipeline once a retry for the current
        // view comes due; otherwise a stationary map never re-requests it.
        let fetch_now = web_time::Instant::now();
        let tile_retries_due = self.has_due_tile_retries(fetch_now);
        let pipeline_active = is_flying
            || view_changed
            || reselection_requested
            || self.pipeline_settle_frames > 0
            || async_pending
            || tiles_in_flight
            || tile_retries_due
            || self.raster_tiles_are_fading()
            || !self.dirty_streamed_symbol_layers.is_empty()
            || !self.dirty_streamed_symbol_tiles.is_empty();

        let run_tile_selection = reselection_requested || (selection_throttled && pipeline_active);

        // -- Async path: dispatch + poll -----------------------------------
        if self.async_pipeline.is_some() {
            let dispatch_start = web_time::Instant::now();
            self.dispatch_data_requests(run_tile_selection);
            self.pending_engine_update_breakdown_ms.selection += stage_ms(dispatch_start);

            let poll_start = web_time::Instant::now();
            self.poll_completed_results(dt);
            self.pending_engine_update_breakdown_ms.cache += stage_ms(poll_start);

            if self.overlay_inputs_changed() {
                let overlay_start = web_time::Instant::now();
                self.collect_visualization_overlays();
                self.collect_image_overlays();
                self.pending_engine_update_breakdown_ms.overlays = stage_ms(overlay_start);
                self.last_overlay_layers_revision = self.layers_revision;
                self.last_overlay_feature_state_generation = self.feature_state_generation;
            }
        } else {
            // -- Synchronous path (fallback) ---------------------------------
            if run_tile_selection {
                let stage_start = web_time::Instant::now();
                self.update_tile_layers();
                self.pending_engine_update_breakdown_ms.selection += stage_ms(stage_start);
            }

            // This path services terrain only inside the heavy pass (the
            // async path polls it every frame), so keep running it until
            // terrain settles: a mesh rebuild after enabling or reconfiguring
            // terrain, DEM responses still in flight, or a due DEM retry.
            let run_heavy_layers = pipeline_active || self.terrain.needs_update(fetch_now);
            let heavy_start = web_time::Instant::now();
            if run_heavy_layers {
                if is_flying && self.data_update_interval > 0.0 {
                    self.data_update_elapsed += dt;
                    if self.data_update_elapsed >= self.data_update_interval {
                        self.data_update_elapsed = 0.0;
                        self.update_heavy_layers(dt);
                    }
                } else {
                    self.data_update_elapsed = 0.0;
                    self.update_heavy_layers(dt);
                }
            } else {
                self.data_update_elapsed = 0.0;
            }
            let heavy_ms = stage_ms(heavy_start);
            self.pending_engine_update_breakdown_ms.terrain += heavy_ms * 0.5;
            self.pending_engine_update_breakdown_ms.vector += heavy_ms * 0.5;
            self.refresh_async_pending_budget_counts();
        }

        self.style_time += dt.max(0.0);

        if self.placeholders_need_refresh() {
            let placeholder_start = web_time::Instant::now();
            self.placeholder_time += dt;
            self.loading_placeholders = Arc::new(PlaceholderGenerator::generate(
                &self.visible_tiles,
                &self.placeholder_style,
                self.placeholder_time,
            ));
            self.pending_engine_update_breakdown_ms.placeholders = stage_ms(placeholder_start);
            self.last_placeholder_visible_tiles_ptr =
                std::sync::Arc::as_ptr(&self.visible_tiles) as usize;
        }

        if self.style_runtime_needs_sync() {
            let style_start = web_time::Instant::now();
            if let Err(e) = self.sync_attached_style_runtime() {
                log::warn!("style sync error: {e:?}");
            }
            self.pending_engine_update_breakdown_ms.style = stage_ms(style_start);
        }

        let atmosphere_fingerprint = self.compute_atmosphere_fingerprint();
        if atmosphere_fingerprint != self.last_atmosphere_fingerprint {
            let atmosphere_start = web_time::Instant::now();
            self.recompute_atmosphere(dt);
            self.pending_engine_update_breakdown_ms.atmosphere = stage_ms(atmosphere_start);
            self.last_atmosphere_fingerprint = atmosphere_fingerprint;
        }

        let finalize_start = web_time::Instant::now();
        self.apply_pending_frame_overrides();
        self.refresh_prepared_model_draws();
        self.sample_churn();
        self.sample_budget_undersized();
        self.pending_engine_update_breakdown_ms.finalize = stage_ms(finalize_start);

        self.finish_frame_budget_diagnostics(update_started.elapsed().as_secs_f64());
    }

    fn recompute_atmosphere(&mut self, dt: f64) {
        let bg = self.background_color().unwrap_or([1.0, 1.0, 1.0, 1.0]);
        if self.auto_fog_enabled {
            let pitch = self.camera.ground_pitch();
            let distance = self.camera.distance();
            let style_fog = self.style.as_ref().and_then(|s| s.document().fog());
            let effective_fog = self.fog_config.as_ref().or(style_fog);
            self.computed_fog = crate::style::compute_fog(pitch, distance, bg, effective_fog);
        } else {
            self.computed_fog = crate::style::ComputedFog {
                fog_color: bg,
                fog_start: 0.0,
                fog_end: 1.0,
                fog_density: 0.0,
                clear_color: bg,
                theme_darkness: crate::style::theme_darkness(bg),
            };
        }

        let style_lights = self.style.as_ref().and_then(|s| s.document().lights());
        let effective_lights = self.light_config.as_ref().or(style_lights);
        let default_lights = crate::style::LightConfig::default();
        let config = effective_lights.unwrap_or(&default_lights);
        self.computed_lighting = crate::style::compute_lighting(config);

        if self.computed_lighting.shadows_enabled {
            let vp = self.camera.view_projection_matrix();
            let dir = self.computed_lighting.directional_dir;
            let cam_dist = self.camera.distance();
            self.computed_shadow =
                crate::style::compute_shadow_cascades(&vp, dir, cam_dist, &config.shadow);
        } else {
            self.computed_shadow = crate::style::ComputedShadow::default();
        }

        let style_sky = self.style.as_ref().and_then(|s| s.document().sky());
        let effective_sky = self.sky_config.as_ref().or(style_sky);
        if let Some(sky) = effective_sky {
            let style_lights = self.style.as_ref().and_then(|s| s.document().lights());
            let effective_lights = self.light_config.as_ref().or(style_lights);
            let fallback_sun = effective_lights
                .map(|l| l.directional.direction)
                .unwrap_or([210.0, 45.0]);
            self.computed_sky = crate::style::compute_sky(sky, fallback_sun);
        } else {
            self.computed_sky = crate::style::ComputedSky::default();
        }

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

        self.raster_particle_time += dt.max(0.0);
        let effective_config = self.raster_particle_config.as_ref();
        let flow = self.flow_field.as_deref();
        self.computed_raster_particle = match effective_config {
            Some(cfg) => crate::style::compute_raster_particle(cfg, flow),
            None => crate::style::ComputedRasterParticle::default(),
        };
    }

    /// Forward an input event to the camera controller.
    ///
    /// [`Touch`](InputEvent::Touch) events are routed through the
    /// built-in [`GestureRecognizer`](crate::interaction::gesture::GestureRecognizer),
    /// which converts multi-touch sequences into pan / zoom / rotate
    /// events before forwarding them to the camera controller.
    pub fn handle_input(&mut self, event: InputEvent) {
        let before = (
            *self.camera.target(),
            self.camera.distance(),
            self.camera.yaw(),
            self.camera.pitch(),
        );
        if let InputEvent::Touch(contact) = event {
            let derived = self.gesture_recognizer.process(contact);
            for e in derived {
                CameraController::handle_event(&mut self.camera, e, &self.constraints);
            }
        } else {
            CameraController::handle_event(&mut self.camera, event, &self.constraints);
        }
        if before
            != (
                *self.camera.target(),
                self.camera.distance(),
                self.camera.yaw(),
                self.camera.pitch(),
            )
        {
            self.stop_camera_animation();
        }
    }

    /// Access the gesture recognizer (e.g. to call [`reset`](crate::interaction::gesture::GestureRecognizer::reset)).
    pub fn gesture_recognizer(&self) -> &crate::interaction::gesture::GestureRecognizer {
        &self.gesture_recognizer
    }

    /// Convenience: calls `update_with_dt(1.0 / 60.0)`.
    pub fn update(&mut self) {
        self.update_with_dt(1.0 / 60.0);
    }

    /// Begin a fly-to animation.
    ///
    /// When [`FlyToOptions::prefetch_route`](crate::camera::camera_animator::FlyToOptions::prefetch_route)
    /// is `true` (the default) and a target center is provided, the
    /// engine installs a great-circle prefetch polyline from the current
    /// camera target to the destination, then clears it automatically
    /// when the animation completes.  This causes the tile selection
    /// loop to start loading destination tiles mid-flight, hiding
    /// network latency at arrival.
    pub fn fly_to(&mut self, options: crate::camera::camera_animator::FlyToOptions) {
        if let Err(error) = self.try_fly_to(options) {
            log::warn!("Could not start camera flight: {error}");
        }
    }

    /// Begin a flight. Invalid options leave the current pose and animation unchanged.
    pub fn try_fly_to(
        &mut self,
        mut options: crate::camera::camera_animator::FlyToOptions,
    ) -> Result<(), RobustnessError> {
        options.pitch = self.ceil_option_pitch(options.pitch);
        let origin = *self.camera.target();
        self.animator.try_start_fly_to(&mut self.camera, &options)?;
        self.update_animation_prefetch(
            origin,
            options
                .center
                .filter(|_| options.prefetch_route && self.animator.is_flying()),
            options.prefetch_route_samples,
        );
        Ok(())
    }

    /// Begin an ease-to animation.
    ///
    /// When [`EaseToOptions::prefetch_route`](crate::camera::camera_animator::EaseToOptions::prefetch_route)
    /// is `true` (the default) and a target center is provided, the
    /// engine installs a great-circle prefetch polyline -- see
    /// [`Self::fly_to`] for details.
    pub fn ease_to(&mut self, options: crate::camera::camera_animator::EaseToOptions) {
        if let Err(error) = self.try_ease_to(options) {
            log::warn!("Could not start camera ease: {error}");
        }
    }

    /// Begin an ease. Invalid options leave the current pose and animation unchanged.
    pub fn try_ease_to(
        &mut self,
        mut options: crate::camera::camera_animator::EaseToOptions,
    ) -> Result<(), RobustnessError> {
        options.pitch = self.ceil_option_pitch(options.pitch);
        let origin = *self.camera.target();
        self.animator
            .try_start_ease_to(&mut self.camera, &options)?;
        self.update_animation_prefetch(
            origin,
            options
                .center
                .filter(|_| options.prefetch_route && self.animator.is_easing()),
            options.prefetch_route_samples,
        );
        Ok(())
    }

    /// Limit a finite animation pitch to the programmatic pitch ceiling.
    /// Non-finite values pass through so option validation reports them.
    fn ceil_option_pitch(&self, pitch: Option<f64>) -> Option<f64> {
        pitch.map(|p| {
            if p.is_finite() {
                p.min(self.constraints.pitch_ceiling())
            } else {
                p
            }
        })
    }

    fn clear_animation_prefetch(&mut self) {
        if self.prefetch_route_auto {
            self.prefetch_route = None;
            self.prefetch_route_auto = false;
        }
    }

    fn update_animation_prefetch(
        &mut self,
        origin: GeoCoord,
        center: Option<GeoCoord>,
        samples: usize,
    ) {
        self.clear_animation_prefetch();
        if self.prefetch_route.is_none() {
            if let Some(destination) =
                center.filter(|dest| origin.lat != dest.lat || origin.lon != wrap_lon_180(dest.lon))
            {
                self.set_prefetch_route(crate::geo_wrap::great_circle_polyline(
                    origin,
                    destination,
                    samples,
                ));
                self.prefetch_route_auto = self.prefetch_route.is_some();
            }
        }
    }

    /// Smoothly retarget yaw and pitch (radians) without changing the orbit
    /// center or distance. Yaw takes the shorter turn; pitch is clamped to
    /// the camera's range. Replaces any active camera animation.
    ///
    /// Call again to retarget from the current displayed orientation.
    /// Non-finite angles leave the previous animation unchanged.
    pub fn animate_rotate(&mut self, yaw: f64, pitch: f64) -> Result<(), RobustnessError> {
        require_finite("yaw", yaw)?;
        require_finite("pitch", pitch)?;
        self.stop_camera_animation();
        self.animator
            .animate_rotate(yaw, pitch.min(self.constraints.pitch_ceiling()));
        Ok(())
    }

    /// Stop camera animation at the current pose without snapping to the
    /// destination. Any explicitly installed prefetch route is preserved.
    pub fn stop_camera_animation(&mut self) {
        if self.animator.is_flying() || self.animator.is_easing() {
            self.tile_reselection_requested = true;
        }
        self.animator.cancel();
        self.clear_animation_prefetch();
    }

    /// Immediately jump the camera to the given state.
    pub fn try_jump_to(
        &mut self,
        target: GeoCoord,
        distance: f64,
        pitch: Option<f64>,
        yaw: Option<f64>,
    ) -> Result<(), RobustnessError> {
        let target = crate::camera::camera_animator::normalize_target(target)?;
        require_positive("distance", distance)?;
        if let Some(pitch) = pitch {
            require_finite("pitch", pitch)?;
        }
        if let Some(yaw) = yaw {
            require_finite("yaw", yaw)?;
        }

        self.stop_camera_animation();
        self.camera.set_target(target);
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
    /// Invalid input leaves the camera unchanged; use [`try_jump_to`](Self::try_jump_to) to
    /// receive validation errors.
    pub fn jump_to(
        &mut self,
        target: GeoCoord,
        distance: f64,
        pitch: Option<f64>,
        yaw: Option<f64>,
    ) {
        if let Err(error) = self.try_jump_to(target, distance, pitch, yaw) {
            log::warn!("Could not jump camera: {error}");
        }
    }

    /// Tick the camera animator and recompute zoom / viewport / frustum.
    ///
    /// [`Self::update_with_dt`] already calls this. Use this method for a
    /// camera-only update; zero seconds refreshes derived camera geometry
    /// without advancing animation or recording a new motion sample.
    pub fn update_camera(&mut self, dt: f64) {
        let was_transitioning = self.animator.is_flying() || self.animator.is_easing();
        self.animator.tick(&mut self.camera, dt);
        if was_transitioning && !self.animator.is_flying() && !self.animator.is_easing() {
            self.clear_animation_prefetch();
            // Force a full selection on arrival, bypassing the transition throttle.
            self.tile_reselection_requested = true;
        }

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
                self.camera.set_target(GeoCoord {
                    lon: wrapped_lon,
                    ..target
                });
            }
        }

        let mpp = self.camera.meters_per_pixel();
        self.zoom_level = Self::mpp_to_zoom(mpp);
        self.viewport_bounds = self.compute_viewport_bounds();
        self.scene_viewport_bounds = self.compute_scene_viewport_bounds();
        self.frustum = Some(Frustum::from_view_projection(
            &self.camera.view_projection_matrix(),
        ));
        if dt.is_finite() && dt > 0.0 {
            self.update_camera_motion_state(dt);
            let fractional_zoom = self.fractional_zoom();
            self.camera_zoom_delta = self
                .previous_fractional_zoom
                .map_or(0.0, |previous| fractional_zoom - previous);
            self.previous_fractional_zoom = Some(fractional_zoom);
        }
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
            models: Arc::clone(&self.prepared_model_draws),
            symbols: Arc::clone(&self.placed_symbols),
            visualization: Arc::clone(&self.visualization_overlays),
            placeholders: Arc::clone(&self.loading_placeholders),
            image_overlays: Arc::clone(&self.image_overlays),
            zoom_level: self.zoom_level,
            drape_enabled: terrain_active,
            frame_budget: self.frame_budget_diagnostics,
            line_animation_time: self.line_animation_time,
        }
    }

    fn refresh_prepared_model_draws(&mut self) {
        let result = prepare_model_draws(
            &self.model_placements,
            self.camera.projection(),
            self.camera.target_world(),
            |coord| self.terrain.elevation_at(coord),
        );
        match result {
            Ok(draws) => self.prepared_model_draws = Arc::new(draws),
            Err(error) => {
                log::warn!("model draw preparation failed: {error}");
                self.prepared_model_draws = Arc::new(Vec::new());
            }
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
    /// Fits projected bounds at the requested bearing and pitch, placing their
    /// projected center at the padded viewport center. Depending on
    /// `options.animate`, the transition may be animated (`fly_to`) or
    /// instant (`jump_to`).
    pub fn try_fit_bounds(
        &mut self,
        bounds: &GeoBounds,
        options: &FitBoundsOptions,
    ) -> Result<(), RobustnessError> {
        let fitted = fit_bounds::camera_for_bounds(
            &self.camera,
            bounds,
            options,
            self.constraints.pitch_ceiling(),
        )?;

        if options.animate {
            let zoom = (WGS84_CIRCUMFERENCE / (fitted.meters_per_pixel() * TILE_PX)).log2();
            let fly = crate::camera::camera_animator::FlyToOptions {
                center: Some(*fitted.target()),
                zoom: Some(zoom),
                bearing: Some(fitted.yaw()),
                pitch: Some(fitted.pitch()),
                duration: options.duration,
                ..Default::default()
            };
            self.try_fly_to(fly)?;
        } else {
            self.try_jump_to(
                *fitted.target(),
                fitted.distance(),
                Some(fitted.pitch()),
                Some(fitted.yaw()),
            )?;
        }
        Ok(())
    }

    /// Fit the camera to a geographic bounding box.
    ///
    /// Invalid bounds/options leave the camera unchanged and log a warning; use
    /// [`try_fit_bounds`](Self::try_fit_bounds) to surface validation errors.
    pub fn fit_bounds(&mut self, bounds: &GeoBounds, options: &FitBoundsOptions) {
        if let Err(error) = self.try_fit_bounds(bounds, options) {
            log::warn!("Could not fit camera bounds: {error}");
        }
    }

    /// Intersect a scene-relative ray with ground at absolute altitude zero.
    ///
    /// Uses a plane for planar projections and the WGS84 ellipsoid for Globe.
    pub fn ray_to_geo(&self, origin: glam::DVec3, direction: glam::DVec3) -> Option<GeoCoord> {
        if self.camera.projection() == CameraProjection::Globe {
            if !origin.is_finite() || !direction.is_finite() {
                return None;
            }
            let ellipsoid = rustial_math::Ellipsoid::WGS84;
            let axes = glam::DVec3::new(ellipsoid.a, ellipsoid.a, ellipsoid.b);
            let world_origin = origin + self.scene_world_origin();
            let scaled_origin = world_origin / axes;
            let scaled_direction = direction / axes;
            let a = scaled_direction.length_squared();
            let b = 2.0 * scaled_origin.dot(scaled_direction);
            let c = scaled_origin.length_squared() - 1.0;
            let discriminant = b * b - 4.0 * a * c;
            if a <= 0.0 || discriminant < 0.0 || !discriminant.is_finite() {
                return None;
            }
            let root = discriminant.sqrt();
            let near = (-b - root) / (2.0 * a);
            let far = (-b + root) / (2.0 * a);
            let t = if near >= 0.0 { near } else { far };
            if t < 0.0 || !t.is_finite() {
                return None;
            }
            return Some(self.camera.projection().unproject(&WorldCoord {
                position: world_origin + direction * t,
            }));
        }
        self.ray_to_geo_at_altitude(origin, direction, 0.0)
    }

    /// Intersect a scene-relative ray with a planar floor at absolute altitude
    /// `alt_m` in metres. The direction need not be normalized.
    ///
    /// Returns `None` for non-finite input, parallel/away-facing rays, or Globe
    /// projection (where constant altitude is not a plane).
    pub fn ray_to_geo_at_altitude(
        &self,
        origin: glam::DVec3,
        direction: glam::DVec3,
        alt_m: f64,
    ) -> Option<GeoCoord> {
        if !origin.is_finite()
            || !direction.is_finite()
            || !alt_m.is_finite()
            || direction.z.abs() < 1e-12
            || self.camera.projection() == CameraProjection::Globe
        {
            return None;
        }
        let world = self.scene_world_origin();
        let t = (alt_m - world.z - origin.z) / direction.z;
        if t < 0.0 || !t.is_finite() {
            return None;
        }
        let hit = origin + direction * t;
        let world_hit = WorldCoord::new(hit.x + world.x, hit.y + world.y, alt_m);
        if !world_hit.position.is_finite() {
            return None;
        }
        Some(self.camera.projection().unproject(&world_hit))
    }

    /// Cast a ray and intersect with the terrain surface.
    ///
    /// Falls back to flat ground intersection if terrain is disabled or
    /// no intersection is found. The direction is normalized internally, so
    /// its magnitude does not change the ray or its search distance.
    pub fn ray_to_geo_on_terrain(
        &self,
        origin: glam::DVec3,
        direction: glam::DVec3,
    ) -> Option<GeoCoord> {
        if !origin.is_finite() || !direction.is_finite() {
            return None;
        }
        let direction_scale = direction.abs().max_element();
        if direction_scale == 0.0 || !direction_scale.is_finite() {
            return None;
        }
        let scaled_direction = direction / direction_scale;
        let direction_length = scaled_direction.length();
        if direction_length == 0.0 || !direction_length.is_finite() {
            return None;
        }
        let direction = scaled_direction / direction_length;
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
            let world_hit = WorldCoord::new(p.x + world.x, p.y + world.y, p.z + world.z);
            let geo = self.camera.projection().unproject(&world_hit);
            let elev = self.terrain.elevation_at(&geo).unwrap_or(0.0);
            let above = geo.alt >= elev;
            if !above && prev_above && i > 0 {
                // Linear interpolation between previous and current step.
                let prev_t = step * (i - 1) as f64;
                let prev_p = origin + direction * prev_t;
                let prev_world =
                    WorldCoord::new(prev_p.x + world.x, prev_p.y + world.y, prev_p.z + world.z);
                let prev_geo = self.camera.projection().unproject(&prev_world);
                let prev_elev = self.terrain.elevation_at(&prev_geo).unwrap_or(0.0);
                let prev_height = prev_geo.alt - prev_elev;
                let curr_height = geo.alt - elev;
                let frac = prev_height / (prev_height - curr_height);
                let hit_t = prev_t + (t - prev_t) * frac;
                let hit = origin + direction * hit_t;
                let hit_world = WorldCoord::new(hit.x + world.x, hit.y + world.y, hit.z + world.z);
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
        self.ray_to_geo_on_terrain(origin - self.scene_world_origin(), direction)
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
    /// Ground-plane viewport bounds shared by [`Self::compute_viewport_bounds`]
    /// (Web Mercator, for raster tile selection) and
    /// [`Self::compute_scene_viewport_bounds`] (active scene projection).
    ///
    /// Works for both camera modes by unprojecting a set of viewport sample
    /// points to the ground plane via [`Camera::screen_to_geo`] and projecting
    /// them with `project`. This is correct for perspective *and* orthographic
    /// views: a parallel (orthographic) projection's visible ground is exactly
    /// the quad of the unprojected viewport corners, so the sampled AABB is the
    /// true footprint regardless of pitch or yaw.
    ///
    /// The perspective frustum widens toward the horizon, so its far extent is
    /// bounded by the pitch-adaptive [`pitch_horizon_radius_m`] disc clamp.
    /// Orthographic must NOT use that disc clamp: the disc radius is tuned to
    /// the (narrower) perspective footprint and would crop a pitched parallel
    /// view back into a band — the pre-refactor bug where the orthographic
    /// branch ignored pitch entirely and returned a fixed top-down box. A
    /// generous view-aligned safety cap bounds consumers of the viewport AABB
    /// near the horizon. The parallel Mercator raster cover instead uses the
    /// actual clipped frustum and its own refinement budget.
    fn ground_viewport_bounds(&self, project: impl Fn(&GeoCoord) -> WorldCoord) -> WorldBounds {
        let w = self.camera.viewport_width() as f64;
        let h = self.camera.viewport_height() as f64;

        if w <= 0.0 || h <= 0.0 {
            let zero = WorldCoord::new(0.0, 0.0, 0.0);
            return WorldBounds::new(zero, zero);
        }

        let cam = &self.camera;
        let target_world = project(cam.target());
        let parallel = cam.mode() == CameraMode::Orthographic;
        let (sin, cos) = if parallel {
            cam.yaw().sin_cos()
        } else {
            (0.0, 1.0)
        };

        let mut min_x = f64::MAX;
        let mut min_y = f64::MAX;
        let mut max_x = f64::MIN;
        let mut max_y = f64::MIN;
        let mut any_hit = false;

        for (sx, sy) in viewport_sample_points(w, h) {
            if let Some(geo) = cam.screen_to_geo(sx, sy) {
                let mut pos = project(&geo).position;
                if parallel {
                    pos -= target_world.position;
                    (pos.x, pos.y) = (cos * pos.x - sin * pos.y, sin * pos.x + cos * pos.y);
                }
                min_x = min_x.min(pos.x);
                min_y = min_y.min(pos.y);
                max_x = max_x.max(pos.x);
                max_y = max_y.max(pos.y);
                any_hit = true;
            }
        }

        if !any_hit {
            let mpp = cam.meters_per_pixel();
            let half_w = mpp * w * 0.5;
            let half_h = mpp * h * 0.5;
            return WorldBounds::new(
                WorldCoord::new(
                    target_world.position.x - half_w,
                    target_world.position.y - half_h,
                    0.0,
                ),
                WorldCoord::new(
                    target_world.position.x + half_w,
                    target_world.position.y + half_h,
                    0.0,
                ),
            );
        }

        let overscan = perspective_viewport_overscan(cam.ground_pitch());
        let cx = (min_x + max_x) * 0.5;
        let cy = (min_y + max_y) * 0.5;
        let hw = (max_x - min_x) * 0.5 * overscan;
        let hh = (max_y - min_y) * 0.5 * overscan;

        if parallel {
            let max_half = cam.distance() * ORTHOGRAPHIC_FOOTPRINT_CAP_FACTOR;
            let hw = hw.min(max_half);
            let hh = hh.min(max_half);
            let center = target_world.position
                + glam::DVec3::new(cos * cx + sin * cy, -sin * cx + cos * cy, 0.0);
            let dx = cos.abs() * hw + sin.abs() * hh;
            let dy = sin.abs() * hw + cos.abs() * hh;
            return WorldBounds::new(
                WorldCoord::new(center.x - dx, center.y - dy, 0.0),
                WorldCoord::new(center.x + dx, center.y + dy, 0.0),
            );
        }

        // Perspective: intersect the AABB with a pitch-adaptive disc centred on
        // the camera target to bound the frustum's runaway far extent near the
        // horizon while guaranteeing the target neighbourhood stays covered.
        let horizon_r = pitch_horizon_radius_m(cam.distance(), cam.ground_pitch());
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

    /// Compute the viewport bounding box in **Web Mercator** metres, used to
    /// drive raster tile selection.
    fn compute_viewport_bounds(&self) -> WorldBounds {
        use rustial_math::WebMercator;
        self.ground_viewport_bounds(WebMercator::project_clamped)
    }

    /// Compute the viewport bounding box in the active scene projection.
    fn compute_scene_viewport_bounds(&self) -> WorldBounds {
        let proj = self.camera.projection();
        self.ground_viewport_bounds(move |geo| proj.project(geo))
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
        self.touch_layers();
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
