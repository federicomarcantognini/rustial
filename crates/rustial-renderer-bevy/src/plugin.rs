// ---------------------------------------------------------------------------
//! # Bevy plugin that integrates the rustial engine
//!
//! [`RustialBevyPlugin`] is the single entry point for the Bevy
//! renderer.  Adding it to a Bevy `App` registers all systems,
//! resources, and (optionally) the built-in HTTP raster tile source.
//!
//! ## Resources registered
//!
//! | Resource | Purpose |
//! |----------|---------|
//! | [`MapStateResource`] | Wraps the engine [`MapState`]; read by every sync system. |
//! | [`RustialBevyConfig`] | Initial center / zoom / viewport and debug options; consumed once by `setup_from_config`. |
//! | `TileFetchConfig` | (http-tiles) built-in HTTP tile-source configuration. |
//! | `ModelInstanceCache` | in-memory model instance cache. |
//!
//! ## System schedule
//!
//! ```text
//! Startup
//!   setup_from_config              build MapState from config, spawn camera
//!   [http-tiles]
//!     init_http_client             create reqwest + tokio runtime bridge
//!     setup_engine_http_tile_layer install engine-owned TileLayer
//!
//! PreUpdate
//!   sync_viewport                  window size -> engine viewport
//!   handle_default_input           mouse/keyboard -> InputEvent
//!   update_map_state               tick engine (after input)
//!   sync_camera                    engine camera -> Bevy Transform (after update)
//!   [http-tiles]
//!     sync_builtin_tile_layer_visibility   built-in tile visibility hook
//!
//! Update
//!   sync_tiles                     tile quad entities
//!   sync_terrain                   terrain mesh entities
//!   sync_vectors                   vector geometry entities
//!   sync_models                    3D model entities
//!   sync_geo_entities              user MapEntity + GeoTransform
//!
//! PostUpdate
//!   upload_textures                decoded imagery -> tile materials
//!   sync_horizon_fade              pitch-based alpha fade on distant tiles
//! ```
//!
//! ## Engine-owned raster path
//!
//! With the `http-tiles` feature enabled, the Bevy renderer no longer computes
//! desired tiles or maintains a renderer-side tile image cache. Instead it:
//!
//! 1. creates a Bevy-backed [`rustial_engine::HttpClient`] adapter,
//! 2. installs a built-in engine [`rustial_engine::TileLayer`], and
//! 3. lets [`MapState::update`](rustial_engine::MapState::update) drive tile
//!    selection, fallback, overzoom, and polling exactly as the engine path
//!    intends.
//!
//! This keeps Bevy behavior aligned with the engine/WGPU tile pipeline.
//!
//! ## Zoom-to-distance formula
//!
//! `setup_from_config` converts the user's integer zoom level to a
//! camera `distance` (meters) using the standard slippy-map identity:
//!
//! ```text
//! tile_mpp  = C / (256 * 2^zoom)       -- meters per pixel at the equator
//! distance  = tile_mpp * vh / (2 * tan(fov_y / 2))
//! ```
//!
//! where `C = 2 * PI * 6 378 137` (WGS-84 equatorial circumference)
//! and `vh` is the viewport height in physical pixels.  The same
//! formula is used by [`MapState::fly_to`](rustial_engine::MapState::fly_to).
// ---------------------------------------------------------------------------

use bevy::asset::embedded_asset;
use bevy::pbr::MaterialPlugin;
use bevy::prelude::*;
use bevy::render::view::NoIndirectDrawing;
use rustial_engine::{GeoCoord, MapState, MAX_ZOOM};

use crate::components::DeferredAssetDrop;
use crate::components::MapCamera;
use crate::grid_scalar_material::GridScalarMaterial;
use crate::hillshade_material::HillshadeMaterial;
use crate::painter::{
    update_painter_plan, update_terrain_interaction_buffers, PainterPlanResource, PainterSet,
    TerrainInteractionBuffersResource,
};
use crate::systems::agent_sync::sync_agents;
use crate::systems::camera_sync::sync_camera;
use crate::systems::column_sync::{sync_columns, CachedColumnAssets, ColumnSyncState};
use crate::systems::debug_hud;
use crate::systems::distance_fog::sync_horizon_fade;
use crate::systems::distance_fog::FogDirtyState;
use crate::systems::frame_change_detection::{update_frame_change_detection, FrameChangeDetection};
use crate::systems::geo_entity_sync::sync_geo_entities;
use crate::systems::grid_extrusion_sync::{sync_grid_extrusions, GridExtrusionSyncState};
use crate::systems::grid_scalar_sync::{sync_grid_scalars, GridScalarSyncState};
use crate::systems::halo_sync::{sync_halos, HaloSyncState};
use crate::systems::hillshade_sync::sync_hillshade;
use crate::systems::image_overlay_sync::{sync_image_overlays, ImageOverlaySyncState};
use crate::systems::light_sync;
use crate::systems::map_input;
use crate::systems::marker_sync::{sync_markers, CachedMarkerAssets, MarkerSyncState};
use crate::systems::model_sync::{sync_models, CachedModelAssets, ModelSyncState};
use crate::systems::performance::{
    begin_post_update_stage_timing, begin_update_stage_timing, end_post_update_stage_timing,
    end_update_stage_timing, report_performance_trace, update_map_state_timed,
    PerformanceTraceState,
};
use crate::systems::placeholder_sync::sync_placeholders;
use crate::systems::point_cloud_sync::{
    sync_point_clouds, CachedPointCloudAssets, PointCloudSyncState,
};
use crate::systems::sky_sync;
use crate::systems::terrain_sync;
use crate::systems::terrain_sync::{
    sync_terrain, SharedTerrainGridMeshes, UploadedTerrainHeightTextures,
};
use crate::systems::texture_upload::{
    upload_hillshade_textures, upload_textures, UploadedHillshadeTextures, UploadedTileTextures,
};
use crate::systems::tile_sync::{sync_tiles, CachedTileAssets, TileEntityPool, TileSyncScratch};
use crate::systems::vector_sync::{sync_vectors, VectorSyncState};
use crate::tile_fog_material::TileFogMaterial;
use bevy::core_pipeline::tonemapping::Tonemapping;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Earth's equatorial circumference in metres (2 * PI * WGS-84 semi-major axis).
///
/// Used by [`setup_from_config`] to convert a slippy-map zoom level to
/// a camera distance.  Matches the constant in
/// [`MapState::fly_to`](rustial_engine::MapState::fly_to).
const WGS84_CIRCUMFERENCE: f64 = 2.0 * std::f64::consts::PI * 6_378_137.0;

/// Standard raster tile edge length in pixels (universal slippy-map
/// convention).
const TILE_PX: f64 = 256.0;

/// Default viewport dimensions used when neither
/// [`RustialBevyConfig::viewport`] nor the Bevy window provide a
/// valid size (e.g. headless tests).
const FALLBACK_VIEWPORT: (u32, u32) = (1280, 720);

/// Default terrain cache budget used when no raster-source policy is available.
const DEFAULT_TERRAIN_CACHE_SIZE: usize = 768;

#[cfg(feature = "http-tiles")]
fn terrain_cache_size(
    tile_fetch_config: Option<&crate::systems::tile_fetch::TileFetchConfig>,
) -> usize {
    tile_fetch_config.map_or(DEFAULT_TERRAIN_CACHE_SIZE, |config| {
        config.max_cached.max(1)
    })
}

#[cfg(not(feature = "http-tiles"))]
const fn terrain_cache_size() -> usize {
    DEFAULT_TERRAIN_CACHE_SIZE
}

// ---------------------------------------------------------------------------
// Plugin
// ---------------------------------------------------------------------------

/// Bevy plugin for the rustial 2.5D map.
///
/// Adds all systems needed to render a map: viewport sync, default
/// input handling (pan / rotate / zoom), tile fetching (with
/// `http-tiles` feature), camera sync, and ECS entity management.
///
/// See the [module-level documentation](self) for the full system
/// schedule and resource table.
///
/// # Minimal usage
///
/// ```rust,no_run
/// use bevy::prelude::*;
/// use rustial_renderer_bevy::{RustialBevyPlugin, RustialBevyConfig};
///
/// App::new()
///     .add_plugins(DefaultPlugins)
///     .insert_resource(RustialBevyConfig {
///         center: (51.1, 17.0),
///         zoom: 10,
///         ..default()
///     })
///     .add_plugins(RustialBevyPlugin)
///     .run();
/// ```
pub struct RustialBevyPlugin;

impl Plugin for RustialBevyPlugin {
    fn build(&self, app: &mut App) {
        // Ensure config resource exists (user may or may not insert one).
        if !app.world().contains_resource::<RustialBevyConfig>() {
            app.insert_resource(RustialBevyConfig::default());
        }

        // Drive the Bevy/winit runner continuously for interactive and
        // benchmark maps. `WinitSettings::game()` throttles unfocused
        // windows to ~1 Hz, while the map engine contract expects stable
        // frame progression during camera animation and profiling.
        {
            use bevy::winit::{UpdateMode, WinitSettings};
            // `Continuous` keeps Bevy draining the event queue and running
            // the schedule every iteration. The GPU/swap chain provides
            // the actual frame pacing.
            let mode = UpdateMode::Continuous;
            app.insert_resource(WinitSettings {
                focused_mode: mode,
                unfocused_mode: mode,
            });
        }

        // Register the custom tile fog material plugin when the render
        // pipeline is available.  Headless test apps (no DefaultPlugins /
        // RenderPlugin) skip this -- they only exercise ECS logic.
        if app.is_plugin_added::<bevy::render::RenderPlugin>() {
            app.add_plugins(MaterialPlugin::<TileFogMaterial>::default());
            app.add_plugins(MaterialPlugin::<HillshadeMaterial>::default());
            app.add_plugins(MaterialPlugin::<GridScalarMaterial>::default());
            app.add_plugins(MaterialPlugin::<crate::materials::VectorFillMaterial>::default());
            app.add_plugins(MaterialPlugin::<crate::materials::VectorLineMaterial>::default());
            app.add_plugins(MaterialPlugin::<crate::materials::VectorCircleMaterial>::default());
            app.add_plugins(MaterialPlugin::<crate::materials::VectorHeatmapMaterial>::default());
            app.add_plugins(MaterialPlugin::<
                crate::materials::VectorFillExtrusionMaterial,
            >::default());
            app.add_plugins(MaterialPlugin::<crate::materials::VectorSymbolMaterial>::default());
            app.add_plugins(MaterialPlugin::<crate::materials::MapMarkerMaterial>::default());
            app.add_plugins(MaterialPlugin::<crate::materials::DrapeMaterial>::default());
            embedded_asset!(app, "shaders/tile_fog.wgsl");
            embedded_asset!(app, "shaders/drape.wgsl");
            embedded_asset!(app, "shaders/hillshade_overlay.wgsl");
            embedded_asset!(app, "shaders/grid_scalar_overlay.wgsl");
            embedded_asset!(app, "shaders/vector_fill.wgsl");
            embedded_asset!(app, "shaders/vector_line.wgsl");
            embedded_asset!(app, "shaders/vector_circle.wgsl");
            embedded_asset!(app, "shaders/vector_heatmap.wgsl");
            embedded_asset!(app, "shaders/vector_fill_extrusion.wgsl");
            embedded_asset!(app, "shaders/vector_symbol.wgsl");
            embedded_asset!(app, "shaders/map_marker.wgsl");

            // Built-in instanced overlays (e.g. GPU-instanced bars).
            // The plugin is itself idempotent so repeat-adds are safe.
            app.add_plugins(crate::overlays::BarsRendererPlugin::default());

            // GPU-instanced mobile-agent overlay (vehicles, pedestrians,
            // cyclists, rail). Unlike bars this is wired directly here
            // rather than as a standalone `Plugin`, since agents are a
            // `GeoCoord`-anchored `VisualizationOverlay` variant like
            // markers/points/columns, not a scene-relative-only primitive.
            crate::systems::agent_sync::build(app);
            crate::systems::halo_sync::build(app);

            // Render-side diagnostics: gated on the `RUSTIAL_RENDER_DIAGNOSTICS`
            // env var so production builds and the 100+ headless tests
            // never pay the timestamp-query / log-spam cost.  When set,
            // installs Bevy's `RenderDiagnosticsPlugin` (per-pass CPU/GPU
            // timings on Vulkan+DX12) plus `LogDiagnosticsPlugin` to dump
            // them once per second to the same log file the spike detector
            // writes to.  Combined with the Phase-8 boundary timings this
            // attributes the ~150-270 ms `after_opaque` render-thread
            // cost we observed when `PipelinedRenderingPlugin` was off.
            let render_diag = std::env::var("RUSTIAL_RENDER_DIAGNOSTICS")
                .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON"))
                .unwrap_or(false);
            if render_diag {
                log::info!(
                    "rustial: RUSTIAL_RENDER_DIAGNOSTICS=1 \u{2192} \
                     installing RenderDiagnosticsPlugin + LogDiagnosticsPlugin (1 s cadence)"
                );
                app.add_plugins(bevy::render::diagnostic::RenderDiagnosticsPlugin);
                app.add_plugins(bevy::diagnostic::LogDiagnosticsPlugin {
                    debug: false,
                    wait_duration: std::time::Duration::from_secs(1),
                    filter: None,
                });
            }
        } else {
            // Headless: just register the asset store so systems can
            // query Assets<TileFogMaterial> without panicking.
            app.init_resource::<Assets<TileFogMaterial>>();
            app.init_resource::<Assets<HillshadeMaterial>>();
            app.init_resource::<Assets<GridScalarMaterial>>();
            app.init_resource::<Assets<crate::materials::VectorFillMaterial>>();
            app.init_resource::<Assets<crate::materials::VectorLineMaterial>>();
            app.init_resource::<Assets<crate::materials::VectorCircleMaterial>>();
            app.init_resource::<Assets<crate::materials::VectorHeatmapMaterial>>();
            app.init_resource::<Assets<crate::materials::VectorFillExtrusionMaterial>>();
            app.init_resource::<Assets<crate::materials::VectorSymbolMaterial>>();
        }

        // Ensure GlobalAmbientLight exists.  DefaultPlugins registers it
        // via PbrPlugin; headless test apps may not have it.
        if !app
            .world()
            .contains_resource::<bevy::light::GlobalAmbientLight>()
        {
            app.init_resource::<bevy::light::GlobalAmbientLight>();
        }

        // Ensure input infrastructure exists.  DefaultPlugins registers
        // these via InputPlugin / bevy_winit; headless tests may not have
        // them.  Bevy's `init_resource` and `add_message` are idempotent.
        use bevy::input::mouse::{MouseMotion, MouseWheel};
        if !app.world().contains_resource::<ButtonInput<MouseButton>>() {
            app.init_resource::<ButtonInput<MouseButton>>();
        }
        if !app.world().contains_resource::<ButtonInput<KeyCode>>() {
            app.init_resource::<ButtonInput<KeyCode>>();
        }
        app.add_message::<CursorMoved>();
        app.add_message::<MouseMotion>();
        app.add_message::<MouseWheel>();

        // Build the engine state and -- when running in a real Bevy
        // graphics app, not a headless ECS test -- inject a bounded
        // worker pool so terrain mesh, hillshade raster, vector
        // tessellation and MVT decode all run off the main thread.
        //
        // The pool is gated on `RenderPlugin` presence so the 100+
        // headless tests in this workspace don't pay the cost of
        // spawning OS threads per `App`. The worker count is sized to
        // leave the main thread + one core for Bevy's own task pools.
        let mut initial_state = MapState::new();
        if app.is_plugin_added::<bevy::render::RenderPlugin>() {
            let workers = std::thread::available_parallelism()
                .map(|n| n.get().saturating_sub(2).clamp(2, 8))
                .unwrap_or(4);
            initial_state.set_task_pool(std::sync::Arc::new(
                rustial_engine::BoundedThreadDataTaskPool::new(workers),
            ));
        }
        app.insert_resource(MapStateResource(initial_state))
            .init_resource::<PainterPlanResource>()
            .init_resource::<TerrainInteractionBuffersResource>()
            .init_resource::<PerformanceTraceState>()
            .init_resource::<map_input::PrevCursorPos>()
            .init_resource::<map_input::MapInputEnabled>()
            .init_resource::<DeferredAssetDrop>()
            .init_resource::<UploadedTileTextures>()
            .init_resource::<UploadedHillshadeTextures>()
            .init_resource::<CachedTileAssets>()
            .init_resource::<TileSyncScratch>()
            .init_resource::<TileEntityPool>()
            .init_resource::<SharedTerrainGridMeshes>()
            .init_resource::<UploadedTerrainHeightTextures>()
            .init_resource::<terrain_sync::LastSceneOrigin>()
            .init_resource::<CachedModelAssets>()
            .init_resource::<CachedColumnAssets>()
            .init_resource::<CachedPointCloudAssets>()
            .init_resource::<CachedMarkerAssets>()
            .init_resource::<ColumnSyncState>()
            .init_resource::<PointCloudSyncState>()
            .init_resource::<MarkerSyncState>()
            .init_resource::<HaloSyncState>()
            .init_resource::<ModelSyncState>()
            .init_resource::<FogDirtyState>()
            .init_resource::<VectorSyncState>()
            .init_resource::<ImageOverlaySyncState>()
            .init_resource::<GridExtrusionSyncState>()
            .init_resource::<GridScalarSyncState>()
            .init_resource::<debug_hud::DebugHudState>()
            .init_resource::<debug_hud::DebugFileTxtState>()
            .init_resource::<debug_hud::DebugFileCsvState>()
            .init_resource::<debug_hud::DebugFileJpgState>()
            .init_resource::<FrameChangeDetection>()
            .init_resource::<crate::drape::DrapeAtlas>()
            .configure_sets(
                Update,
                (
                    PainterSet::SkyAtmosphere,
                    PainterSet::TerrainData,
                    PainterSet::DrapeLayers,
                    PainterSet::OpaqueScene,
                    PainterSet::HillshadeOverlay,
                )
                    .chain(),
            )
            .configure_sets(
                PostUpdate,
                (
                    PainterSet::SkyAtmosphere,
                    PainterSet::TerrainData,
                    PainterSet::DrapeLayers,
                    PainterSet::OpaqueScene,
                    PainterSet::HillshadeOverlay,
                )
                    .chain(),
            )
            .add_systems(
                Startup,
                (
                    setup_from_config,
                    terrain_sync::init_placeholder_texture,
                    crate::drape::init_drape_atlas,
                ),
            )
            .add_systems(PreUpdate, map_input::sync_viewport)
            .add_systems(
                PreUpdate,
                map_input::handle_default_input.after(map_input::sync_viewport),
            )
            .add_systems(
                PreUpdate,
                update_map_state_timed.after(map_input::handle_default_input),
            )
            .add_systems(PreUpdate, update_painter_plan.after(update_map_state_timed))
            .add_systems(
                PreUpdate,
                update_frame_change_detection.after(update_map_state_timed),
            )
            .add_systems(
                PreUpdate,
                update_terrain_interaction_buffers.after(update_map_state_timed),
            )
            .add_systems(PreUpdate, sync_camera.after(update_map_state_timed))
            .add_systems(
                Update,
                begin_update_stage_timing.before(PainterSet::SkyAtmosphere),
            )
            // ---------------------------------------------------------------
            // Inter-set boundary markers for the spike-breakdown profiler.
            //
            // Each marker records `Instant::now()` into a process-global
            // ring; at the end of `Update`, the gaps between consecutive
            // markers are folded into the phase ring as `after_*` phases.
            // Because `PainterSet`s are `.chain()`-ed (configured above),
            // any gap that spans no instrumented system is necessarily
            // `apply_deferred` (command flush) or executor overhead, NOT
            // parallel work.  See [`mark_update_boundary`] docs.
            //
            // Marker scheduling is closed-form: each `mark_after_X` runs
            // `.after(PainterSet::X).before(PainterSet::next_set())` so
            // the marker itself lives in the gap window between sets.
            // ---------------------------------------------------------------
            .add_systems(
                Update,
                (
                    (|| crate::systems::performance::mark_update_boundary("begin"))
                        .before(PainterSet::SkyAtmosphere)
                        .after(begin_update_stage_timing),
                    (|| crate::systems::performance::mark_update_boundary("after_sky"))
                        .after(PainterSet::SkyAtmosphere)
                        .before(PainterSet::TerrainData),
                    (|| crate::systems::performance::mark_update_boundary("after_terrain"))
                        .after(PainterSet::TerrainData)
                        .before(PainterSet::DrapeLayers),
                    (|| crate::systems::performance::mark_update_boundary("after_drape"))
                        .after(PainterSet::DrapeLayers)
                        .before(PainterSet::OpaqueScene),
                    // First marker after OpaqueScene parallel pool drains.
                    // Non-exclusive: runs as soon as all parallel systems
                    // in OpaqueScene have returned, BEFORE apply_deferred.
                    (|| {
                        crate::systems::performance::mark_update_boundary("after_opaque_pre_flush")
                    })
                    .after(PainterSet::OpaqueScene)
                    .before(mark_after_opaque_exclusive),
                    (|| crate::systems::performance::mark_update_boundary("after_hillshade"))
                        .after(PainterSet::HillshadeOverlay)
                        .before(end_update_stage_timing),
                ),
            )
            // EXCLUSIVE marker — `&mut World` access forces the
            // multithreaded executor to apply ALL pending deferred
            // commands before this system runs.  The delta
            // `after_opaque_pre_flush -> after_opaque` therefore measures
            // the cost of the command-flush at the OpaqueScene boundary
            // (plus any executor barrier overhead).
            .add_systems(
                Update,
                mark_after_opaque_exclusive
                    .after(PainterSet::OpaqueScene)
                    .before(PainterSet::HillshadeOverlay),
            )
            .add_systems(
                Update,
                sync_background_clear_color.in_set(PainterSet::SkyAtmosphere),
            )
            .add_systems(
                Update,
                crate::drape::sync_drape_atlas.in_set(PainterSet::DrapeLayers),
            )
            .add_systems(Update, sync_tiles.in_set(PainterSet::OpaqueScene))
            .add_systems(Update, sync_placeholders.in_set(PainterSet::OpaqueScene))
            .add_systems(Update, sync_terrain.in_set(PainterSet::OpaqueScene))
            .add_systems(Update, sync_vectors.in_set(PainterSet::OpaqueScene))
            .add_systems(Update, sync_grid_extrusions.in_set(PainterSet::OpaqueScene))
            .add_systems(Update, sync_grid_scalars.in_set(PainterSet::OpaqueScene))
            .add_systems(Update, sync_columns.in_set(PainterSet::OpaqueScene))
            .add_systems(Update, sync_point_clouds.in_set(PainterSet::OpaqueScene))
            .add_systems(Update, sync_markers.in_set(PainterSet::OpaqueScene))
            .add_systems(Update, sync_agents.in_set(PainterSet::OpaqueScene))
            .add_systems(Update, sync_halos.in_set(PainterSet::OpaqueScene))
            .add_systems(Update, sync_models.in_set(PainterSet::OpaqueScene))
            .add_systems(Update, sync_image_overlays.in_set(PainterSet::OpaqueScene))
            .add_systems(Update, sync_geo_entities.in_set(PainterSet::OpaqueScene))
            .add_systems(
                Update,
                debug_hud::update_debug_hud
                    .after(mark_after_opaque_exclusive)
                    .before(PainterSet::HillshadeOverlay),
            )
            .add_systems(Update, sync_hillshade.in_set(PainterSet::HillshadeOverlay))
            .add_systems(
                Update,
                end_update_stage_timing.after(PainterSet::HillshadeOverlay),
            )
            .add_systems(
                PostUpdate,
                begin_post_update_stage_timing.before(PainterSet::SkyAtmosphere),
            )
            .add_systems(
                PostUpdate,
                sync_horizon_fade.in_set(PainterSet::SkyAtmosphere),
            )
            .add_systems(
                PostUpdate,
                light_sync::sync_lights.in_set(PainterSet::SkyAtmosphere),
            )
            .add_systems(
                PostUpdate,
                sky_sync::sync_sky
                    .in_set(PainterSet::SkyAtmosphere)
                    .after(light_sync::sync_lights),
            )
            .add_systems(PostUpdate, upload_textures.in_set(PainterSet::OpaqueScene))
            .add_systems(
                PostUpdate,
                upload_hillshade_textures.in_set(PainterSet::HillshadeOverlay),
            )
            .add_systems(
                PostUpdate,
                advance_deferred_drop.after(upload_hillshade_textures),
            )
            .add_systems(
                PostUpdate,
                debug_hud::cancel_debug_screenshot_on_window_close.after(advance_deferred_drop),
            )
            .add_systems(
                PostUpdate,
                end_post_update_stage_timing
                    .after(debug_hud::cancel_debug_screenshot_on_window_close),
            )
            .add_systems(
                PostUpdate,
                report_performance_trace.after(end_post_update_stage_timing),
            );

        // -- http-tiles feature: engine-owned HTTP tile layer ------------
        #[cfg(feature = "http-tiles")]
        {
            use crate::systems::tile_fetch;

            if !app
                .world()
                .contains_resource::<tile_fetch::TileFetchConfig>()
            {
                app.insert_resource(tile_fetch::TileFetchConfig::default());
            }
            app.add_systems(Startup, tile_fetch::init_http_client)
                .add_systems(
                    Startup,
                    tile_fetch::setup_engine_http_tile_layer.after(tile_fetch::init_http_client),
                )
                .add_systems(
                    PreUpdate,
                    tile_fetch::sync_builtin_tile_layer_visibility.after(update_map_state_timed),
                )
                .init_resource::<tile_fetch::AutoSizeTileBudgetState>()
                .add_systems(
                    PreUpdate,
                    tile_fetch::auto_resize_builtin_tile_layer
                        .after(tile_fetch::sync_builtin_tile_layer_visibility),
                );
        }
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Debug output switches for the Bevy renderer.
///
/// Keep this nested under [`RustialBevyConfig::debug`] so callers can enable
/// only the diagnostic surfaces they need without carrying unrelated top-level
/// flags in the map configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DebugConfig {
    /// Show the on-screen HUD overlay with camera, tile, terrain, and FPS data.
    pub overlay: bool,
    /// Emit once-per-second CPU-side stage timing and FPS lines to the log.
    pub log_console: bool,
    /// Append the debug snapshot text to `docs/debug/rustial_debug_values.txt`.
    pub log_file_txt: bool,
    /// Append structured debug snapshot rows to `docs/debug/rustial_debug_values.csv`.
    pub log_file_csv: bool,
    /// Capture once-per-second application-window screenshots under `docs/debug/`.
    pub log_file_jpg: bool,
    /// Emit a `perf_spike: …` `warn!` line for every frame whose
    /// `engine_update`, `update_stage`, or `post_update_stage` exceeds
    /// the single-vsync budget (~16 ms).
    ///
    /// Independent of [`Self::log_console`] so the once-per-second
    /// trace summary and the per-frame spike detector can be toggled
    /// separately when diagnosing stutters.
    pub spike_detector: bool,
    /// Record per-system CPU timings for every Bevy `Update` system
    /// instrumented with [`PhaseTimer`](crate::systems::performance::PhaseTimer),
    /// and emit a `perf_spike_breakdown: …` line on update-stage
    /// spikes > 50 ms.
    ///
    /// Off by default because each instrumented system pays a single
    /// relaxed atomic load even when this flag is `false`; enabling it
    /// also pays a `Mutex<Vec<_>>::lock()` per system per frame.
    /// Useful for attributing stalls to a specific `sync_*` system,
    /// but should be left off in shipping builds.
    pub profile_update_systems: bool,
}

/// Configuration resource for the initial map view.
///
/// Insert this **before** adding [`RustialBevyPlugin`] (or in the same
/// `App` builder) to control the starting centre, zoom, and viewport.
/// If not inserted, the plugin uses [`Default`] values (equator,
/// zoom 2, auto-detect window size).
///
/// # Example
///
/// ```rust,no_run
/// use bevy::prelude::*;
/// use rustial_renderer_bevy::{RustialBevyPlugin, RustialBevyConfig};
///
/// App::new()
///     .add_plugins(DefaultPlugins)
///     .insert_resource(RustialBevyConfig {
///         center: (51.1, 17.0),
///         zoom: 10,
///         ..default()
///     })
///     .add_plugins(RustialBevyPlugin)
///     .run();
/// ```
#[derive(Resource)]
pub struct RustialBevyConfig {
    /// Initial centre as `(latitude, longitude)` in WGS-84 degrees.
    pub center: (f64, f64),
    /// Initial slippy-map zoom level (0--22, clamped).
    pub zoom: u8,
    /// Initial viewport size `(width, height)` in **logical** pixels.
    ///
    /// `(0, 0)` (the default) means "read from the Bevy primary window
    /// at startup".  If no window is available either (e.g. headless
    /// tests), the plugin falls back to 1280 x 720.
    pub viewport: (u32, u32),
    /// Optional terrain configuration.
    ///
    /// When `Some`, terrain rendering is enabled at startup with the
    /// given configuration.  The pitch and max-pitch are automatically
    /// adjusted for 3D terrain viewing when not explicitly overridden.
    pub terrain: Option<rustial_engine::TerrainConfig>,
    /// Optional initial camera pitch in **degrees**.
    ///
    /// When `Some`, overrides the default zero-degree pitch. Useful for tilting
    /// the camera to see 3D terrain relief.
    pub pitch: Option<f64>,
    /// Optional maximum camera pitch in **degrees**.
    ///
    /// When `Some`, overrides the default max-pitch constraint.
    pub max_pitch: Option<f64>,
    /// Optional debug overlay, console trace, and file export controls.
    pub debug: DebugConfig,
    /// Automatically resize the built-in tile fetch budget (`max_cached`,
    /// `max_visible_per_frame`) when the viewport changes.
    ///
    /// When `true`, the plugin watches the primary window's logical size
    /// and, on a >=10% change, re-applies a freshly recommended
    /// [`TileFetchConfig::for_horizon_viewport`] (or `for_overhead_viewport`
    /// at low pitch) to the engine-owned tile layer.  See `docs/fix.md` §11.
    pub auto_size_tile_budget: bool,
    /// Enable atmospheric fog (pitch-adaptive horizon fade).
    ///
    /// When `true` (default) the engine recomputes fog parameters each
    /// frame from camera pitch / distance and an optional style /
    /// [`FogConfig`](rustial_engine::FogConfig) override. When `false`,
    /// the renderer draws no fog at all (zero density, no horizon tint).
    pub fog: bool,
}

impl Default for RustialBevyConfig {
    fn default() -> Self {
        Self {
            center: (0.0, 0.0),
            zoom: 2,
            viewport: (0, 0),
            terrain: None,
            pitch: None,
            max_pitch: None,
            debug: DebugConfig::default(),
            auto_size_tile_budget: false,
            fog: true,
        }
    }
}

impl Clone for RustialBevyConfig {
    fn clone(&self) -> Self {
        Self {
            center: self.center,
            zoom: self.zoom,
            viewport: self.viewport,
            terrain: None,
            pitch: self.pitch,
            max_pitch: self.max_pitch,
            debug: self.debug,
            auto_size_tile_budget: self.auto_size_tile_budget,
            fog: self.fog,
        }
    }
}

impl std::fmt::Debug for RustialBevyConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RustialBevyConfig")
            .field("center", &self.center)
            .field("zoom", &self.zoom)
            .field("viewport", &self.viewport)
            .field("terrain", &self.terrain.is_some())
            .field("pitch", &self.pitch)
            .field("max_pitch", &self.max_pitch)
            .field("debug", &self.debug)
            .field("auto_size_tile_budget", &self.auto_size_tile_budget)
            .field("fog", &self.fog)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// MapStateResource
// ---------------------------------------------------------------------------

/// Bevy resource wrapping the engine's [`MapState`].
///
/// All sync systems read this resource each frame to obtain camera
/// position, visible tiles, terrain meshes, vector data, and model
/// instances.  The `update_map_state` system ticks it once per frame
/// in `PreUpdate`.
///
/// The inner field is `pub` so that host-application systems can read
/// or mutate the engine state directly (e.g. calling
/// [`MapState::fly_to`](rustial_engine::MapState::fly_to) or
/// injecting layers).  For the typical "display a map" workflow the
/// plugin manages the resource automatically and users never need to
/// touch it.
#[derive(Resource)]
pub struct MapStateResource(pub MapState);

// ---------------------------------------------------------------------------
// Startup system
// ---------------------------------------------------------------------------

/// Build a [`MapState`] from [`RustialBevyConfig`] and spawn the Bevy
/// 3D camera entity.
///
/// ## Viewport resolution
///
/// 1. If `config.viewport` is non-zero, use it directly.
/// 2. Otherwise read the Bevy primary window's **logical** size.
/// 3. Fall back to [`FALLBACK_VIEWPORT`] (headless / pre-window).
///
/// Logical pixels are used because the engine's `meters_per_pixel`
/// and the pan deltas from `CursorMoved` are both in logical pixels.
/// Keeping the same unit system makes the cursor track the map
/// exactly regardless of DPI scale factor.
///
/// ## Zoom-to-distance
///
/// See the [module-level docs](self) for the formula.  The camera's
/// default `fov_y` (PI/4) is used for perspective projection.
fn setup_from_config(
    mut commands: Commands,
    mut state: ResMut<MapStateResource>,
    mut config: ResMut<RustialBevyConfig>,
    mut perf: ResMut<PerformanceTraceState>,
    windows: Query<&Window>,
    #[cfg(feature = "http-tiles")] tile_fetch_config: Option<
        Res<crate::systems::tile_fetch::TileFetchConfig>,
    >,
) {
    // -- Resolve viewport-------------------------------------------------
    let (vw, vh) = if config.viewport.0 > 0 && config.viewport.1 > 0 {
        config.viewport
    } else if let Ok(window) = windows.single() {
        let w = window.resolution.width() as u32;
        let h = window.resolution.height() as u32;
        if w > 0 && h > 0 {
            (w, h)
        } else {
            FALLBACK_VIEWPORT
        }
    } else {
        FALLBACK_VIEWPORT
    };

    // -- Apply config to the existing MapState ----------------------------
    // Only touch camera fields derived from the config.  Preserve
    // everything else (terrain, layers, constraints, animator) so that
    // user Startup systems that run before or after this one are not
    // clobbered.
    let fov_y = state.0.camera().fov_y();
    let z = config.zoom.min(MAX_ZOOM);
    let tile_mpp = WGS84_CIRCUMFERENCE / (TILE_PX * (1u64 << z) as f64);
    let distance = tile_mpp * vh.max(1) as f64 / (2.0 * (fov_y / 2.0).tan());

    state
        .0
        .set_camera_target(GeoCoord::from_lat_lon(config.center.0, config.center.1));
    state.0.set_camera_distance(distance);
    state.0.set_viewport(vw, vh);
    state.0.set_auto_fog_enabled(config.fog);

    // -- Apply terrain config if provided --------------------------------
    if let Some(terrain_config) = config.terrain.take() {
        let cache_size = {
            #[cfg(feature = "http-tiles")]
            {
                terrain_cache_size(tile_fetch_config.as_deref())
            }
            #[cfg(not(feature = "http-tiles"))]
            {
                terrain_cache_size()
            }
        };
        state.0.set_terrain(rustial_engine::TerrainManager::new(
            terrain_config,
            cache_size,
        ));

        // Default pitch for 3D terrain viewing (user can override).
        if config.pitch.is_none() {
            state.0.set_camera_pitch(60_f64.to_radians());
        }
        if config.max_pitch.is_none() {
            state.0.set_max_pitch(85_f64.to_radians());
        }
    }

    // -- Apply explicit camera overrides ---------------------------------
    if let Some(pitch_deg) = config.pitch {
        state.0.set_camera_pitch(pitch_deg.to_radians());
    }
    if let Some(max_pitch_deg) = config.max_pitch {
        state.0.set_max_pitch(max_pitch_deg.to_radians());
    }

    // The spike detector and per-system profiler both need the basic
    // CPU-stage measurement to be running; enable it whenever any of
    // the three perf-trace surfaces are switched on.
    let perf_enabled = config.debug.log_console
        || config.debug.spike_detector
        || config.debug.profile_update_systems;
    perf.set_enabled(perf_enabled);
    perf.spike_detector_enabled = config.debug.spike_detector;
    perf.periodic_trace_log_enabled = config.debug.log_console;
    crate::systems::performance::set_phase_profiling_enabled(config.debug.profile_update_systems);

    log::info!(
        "setup_from_config: center=({:.4}, {:.4}), zoom={}, viewport={}x{}, distance={:.0}m, pitch={:.1}\u{00B0}, debug={:?}",
        config.center.0,
        config.center.1,
        z,
        vw,
        vh,
        distance,
        state.0.camera().pitch().to_degrees(),
        config.debug,
    );

    let clear = state.0.background_color().unwrap_or([1.0, 1.0, 1.0, 1.0]);

    // -- Spawn the Bevy 3D camera ----------------------------------------
    commands.spawn((
        Camera3d::default(),
        Camera {
            clear_color: ClearColorConfig::Custom(Color::srgba(
                clear[0], clear[1], clear[2], clear[3],
            )),
            ..default()
        },
        Transform::default(),
        Tonemapping::None,
        NoIndirectDrawing,
        MapCamera,
    ));

    // -- Optionally spawn the debug HUD ----------------------------------
    if config.debug.overlay {
        debug_hud::spawn_debug_hud(commands);
    }
}

// ---------------------------------------------------------------------------
// Per-frame engine tick
// ---------------------------------------------------------------------------

/// Exclusive boundary marker scheduled between `PainterSet::OpaqueScene`
/// and `PainterSet::HillshadeOverlay`.
///
/// Because this is an exclusive `&mut World` system, the Bevy
/// multithreaded executor MUST apply all pending deferred command
/// buffers before granting access.  This means the delta from the
/// preceding `after_opaque_pre_flush` marker (non-exclusive) to this
/// marker measures the cost of the implicit `apply_deferred` at the
/// OpaqueScene → HillshadeOverlay set boundary, isolating it from the
/// HillshadeOverlay set work itself.
fn mark_after_opaque_exclusive(_world: &mut World) {
    crate::systems::performance::mark_update_boundary("after_opaque");
}

/// Keep the Bevy camera clear colour aligned with the top-most visible
/// engine [`BackgroundLayer`](rustial_engine::BackgroundLayer).
fn sync_background_clear_color(
    state: Res<MapStateResource>,
    mut cameras: Query<&mut Camera, With<MapCamera>>,
) {
    let clear = state.0.computed_fog().clear_color;
    for mut camera in &mut cameras {
        camera.clear_color =
            ClearColorConfig::Custom(Color::srgba(clear[0], clear[1], clear[2], clear[3]));
    }
}

/// Advance the deferred asset drop buffer by one frame.
///
/// Handles stashed during entity despawn are kept alive for one extra
/// frame so the GPU render pipeline can finish using the underlying
/// buffers before they are freed.
fn advance_deferred_drop(mut deferred: ResMut<DeferredAssetDrop>) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("advance_deferred_drop");
    deferred.advance_frame();
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::HillshadeEntity;
    use crate::components::{ModelEntity, TerrainEntity, TileEntity, VectorEntity};
    use bevy::camera::Projection;
    use bevy::mesh::VertexAttributeValues;
    use glam::DVec3;
    use rustial_engine::rustial_math::{GeoCoord, TileId};
    use rustial_engine::{
        build_terrain_descriptor, CameraMode, CameraProjection, ElevationGrid, Feature,
        FeatureCollection, Geometry, ModelLayer, Point, TerrainMeshData, VectorLayer, VectorStyle,
    };

    /// Build a minimal Bevy `App` with the plugin for headless testing.
    ///
    /// Inserts bare-minimum asset stores (`Mesh`, `StandardMaterial`,
    /// `Image`) and the `TaskPoolPlugin` so that
    /// systems requiring async task pools or frame tracking do not panic.
    /// Does **not** add the full `DefaultPlugins` -- there is no GPU,
    /// no window, and no render graph.  Systems that touch Bevy
    /// rendering internals beyond asset stores will fail; these tests
    /// only exercise the ECS + engine logic.
    fn test_app() -> App {
        let mut app = App::new();
        app.add_plugins(bevy::app::TaskPoolPlugin::default());
        app.add_plugins(bevy::time::TimePlugin);
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<StandardMaterial>>();
        app.init_resource::<Assets<Image>>();
        app.add_plugins(RustialBevyPlugin);
        app
    }

    fn flat_test_terrain_mesh(tile: TileId, resolution: u16) -> TerrainMeshData {
        let elevation = ElevationGrid::flat(tile, u32::from(resolution), u32::from(resolution));
        build_terrain_descriptor(&tile, &elevation, resolution, 1.0, 1)
    }

    fn pending_test_terrain_mesh(tile: TileId, resolution: u16) -> TerrainMeshData {
        let elevation = ElevationGrid::flat(tile, u32::from(resolution), u32::from(resolution));
        build_terrain_descriptor(&tile, &elevation, resolution, 1.0, 0)
    }

    struct PendingElevationSource;

    impl rustial_engine::ElevationSource for PendingElevationSource {
        fn request(&self, _id: TileId) {}

        fn poll(&self) -> Vec<(TileId, Result<ElevationGrid, rustial_engine::TerrainError>)> {
            Vec::new()
        }
    }

    struct ConstantElevationSource {
        elevation: f32,
        width: u32,
        height: u32,
        pending: std::sync::Mutex<Vec<TileId>>,
    }

    impl ConstantElevationSource {
        fn new(elevation: f32, width: u32, height: u32) -> Self {
            Self {
                elevation,
                width,
                height,
                pending: std::sync::Mutex::new(Vec::new()),
            }
        }
    }

    impl rustial_engine::ElevationSource for ConstantElevationSource {
        fn request(&self, id: TileId) {
            self.pending.lock().expect("pending mutex").push(id);
        }

        fn poll(&self) -> Vec<(TileId, Result<ElevationGrid, rustial_engine::TerrainError>)> {
            let tiles = std::mem::take(&mut *self.pending.lock().expect("pending mutex"));
            tiles
                .into_iter()
                .map(|id| {
                    let len = (self.width * self.height) as usize;
                    let grid = ElevationGrid::from_data(
                        id,
                        self.width,
                        self.height,
                        vec![self.elevation; len],
                    )
                    .expect("valid constant elevation grid");
                    (id, Ok(grid))
                })
                .collect()
        }
    }

    #[test]
    fn plugin_inserts_map_state_and_spawns_camera() {
        let mut app = test_app();
        app.update();

        assert!(app.world().contains_resource::<MapStateResource>());
        let camera_count = {
            let world = app.world_mut();
            world.query::<&MapCamera>().iter(world).count()
        };
        assert_eq!(camera_count, 1);
    }

    /// Regression: the plugin must force a non-blocking `WinitSettings`
    /// update mode for both focused and unfocused windows. Bevy 0.16+'s
    /// default `game()` profile throttles unfocused windows to ~1 Hz,
    /// which freezes the camera animator the moment the user clicks
    /// away to a terminal or devtools.
    ///
    /// We use `UpdateMode::Continuous` (which translates to winit's
    /// `ControlFlow::Poll`) so frame pacing is provided exclusively by
    /// the AutoNoVsync swap chain rather than any OS-driven event/timer
    /// wake-up, giving the highest achievable FPS for the map workload.
    #[test]
    fn plugin_forces_continuous_update_mode_for_unfocused_windows() {
        use bevy::winit::{UpdateMode, WinitSettings};
        let app = test_app();
        let settings = app
            .world()
            .get_resource::<WinitSettings>()
            .expect("RustialBevyPlugin must insert WinitSettings");
        assert!(
            matches!(settings.focused_mode, UpdateMode::Continuous),
            "focused_mode must be Continuous so the renderer is not \
             gated by the OS compositor, got {:?}",
            settings.focused_mode,
        );
        assert!(
            matches!(settings.unfocused_mode, UpdateMode::Continuous),
            "unfocused_mode must be Continuous so the camera animator \
             keeps ticking when focus is in another window, got {:?}",
            settings.unfocused_mode,
        );
    }

    #[test]
    fn plugin_sync_tiles_spawns_tile_entities() {
        let mut app = test_app();
        app.update();
        app.update();

        let tile_count = {
            let world = app.world_mut();
            world.query::<&TileEntity>().iter(world).count()
        };
        assert!(
            tile_count > 0,
            "expected at least one tile entity to be spawned"
        );
    }

    #[test]
    fn plugin_sync_terrain_with_enabled_terrain() {
        let mut app = test_app();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            use rustial_engine::{TerrainConfig, TerrainManager};
            let config = TerrainConfig {
                enabled: true,
                mesh_resolution: 4,
                source: Box::new(PendingElevationSource),
                ..TerrainConfig::default()
            };
            state.0.set_terrain(TerrainManager::new(config, 100));
            state
                .0
                .set_terrain_meshes(vec![flat_test_terrain_mesh(TileId::new(0, 0, 0), 4)]);
        }

        // The test seeds explicit terrain output for this frame.
        app.update();

        let terrain_count = {
            let world = app.world_mut();
            world.query::<&TerrainEntity>().iter(world).count()
        };
        assert!(terrain_count > 0, "expected at least one terrain entity");

        let hillshade_count = {
            let world = app.world_mut();
            world.query::<&HillshadeEntity>().iter(world).count()
        };
        assert_eq!(
            hillshade_count, 0,
            "no hillshade layer means no overlay entities"
        );
    }

    #[test]
    fn plugin_does_not_spawn_flat_tiles_when_terrain_is_enabled_without_meshes() {
        let mut app = test_app();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            use rustial_engine::{FlatElevationSource, TerrainConfig, TerrainManager};
            let config = TerrainConfig {
                enabled: true,
                mesh_resolution: 4,
                source: Box::new(FlatElevationSource::new(4, 4)),
                ..TerrainConfig::default()
            };
            state.0.set_terrain(TerrainManager::new(config, 100));
            state.0.set_terrain_meshes(Vec::new());
        }

        app.update();
        app.update();

        let tile_count = {
            let world = app.world_mut();
            world.query::<&TileEntity>().iter(world).count()
        };
        assert_eq!(tile_count, 0, "terrain mode should not spawn flat tiles");
    }

    #[test]
    fn plugin_does_not_spawn_flat_tiles_while_terrain_dem_is_pending() {
        let mut app = test_app();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            use rustial_engine::{TerrainConfig, TerrainManager};
            let config = TerrainConfig {
                enabled: true,
                mesh_resolution: 4,
                source: Box::new(PendingElevationSource),
                ..TerrainConfig::default()
            };
            state.0.set_terrain(TerrainManager::new(config, 100));
            state
                .0
                .set_terrain_meshes(vec![pending_test_terrain_mesh(TileId::new(0, 0, 0), 4)]);
        }

        app.update();
        app.update();

        let (tile_count, terrain_count) = {
            let world = app.world_mut();
            let tile_count = world.query::<&TileEntity>().iter(world).count();
            let terrain_count = world.query::<&TerrainEntity>().iter(world).count();
            (tile_count, terrain_count)
        };

        assert_eq!(tile_count, 0, "terrain mode should not spawn flat tiles");
        assert_eq!(
            terrain_count, 0,
            "pending zero-DEM terrain placeholders should not render"
        );
    }

    #[test]
    fn plugin_spawns_loaded_terrain_while_some_dem_is_pending() {
        let mut app = test_app();
        let loaded_tile = TileId::new(1, 0, 0);
        let pending_tile = TileId::new(1, 1, 1);

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            use rustial_engine::{TerrainConfig, TerrainManager};
            let config = TerrainConfig {
                enabled: true,
                mesh_resolution: 4,
                source: Box::new(PendingElevationSource),
                ..TerrainConfig::default()
            };
            state.0.set_terrain(TerrainManager::new(config, 100));
            state.0.set_terrain_meshes(vec![
                flat_test_terrain_mesh(loaded_tile, 4),
                pending_test_terrain_mesh(pending_tile, 4),
            ]);
        }

        app.update();

        let (tile_count, terrain_tiles) = {
            let world = app.world_mut();
            let tile_count = world.query::<&TileEntity>().iter(world).count();
            let terrain_tiles = world
                .query::<&TerrainEntity>()
                .iter(world)
                .map(|terrain| terrain.tile_id)
                .collect::<Vec<_>>();
            (tile_count, terrain_tiles)
        };

        assert_eq!(tile_count, 0, "terrain mode should not spawn flat tiles");
        assert_eq!(terrain_tiles, vec![loaded_tile]);
    }

    #[test]
    fn plugin_sync_vectors_with_data() {
        let mut app = test_app();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.push_layer(Box::new(VectorLayer::new(
                "test_vector",
                FeatureCollection {
                    features: vec![Feature {
                        geometry: Geometry::Point(Point {
                            coord: GeoCoord::from_lat_lon(48.8566, 2.3522),
                        }),
                        properties: Default::default(),
                    }],
                },
                VectorStyle::default(),
            )));
        }

        app.update();

        let vec_count = {
            let world = app.world_mut();
            world.query::<&VectorEntity>().iter(world).count()
        };
        assert!(vec_count > 0, "expected at least one vector entity");
    }

    #[test]
    fn plugin_sync_models_with_data() {
        let mut app = test_app();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            use rustial_engine::rustial_math::GeoCoord;
            use rustial_engine::{ModelInstance, ModelMesh};
            let mesh = ModelMesh {
                positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                normals: vec![[0.0, 0.0, 1.0]; 3],
                uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                indices: vec![0, 1, 2],
                material: rustial_engine::PbrMaterial::default(),
            };
            let instance = ModelInstance::new(GeoCoord::from_lat_lon(48.8566, 2.3522), mesh);
            let mut layer = ModelLayer::new("test_models");
            layer.add(instance);
            state.0.push_layer(Box::new(layer));
        }

        app.update();
        app.update();

        let model_count = {
            let world = app.world_mut();
            world.query::<&ModelEntity>().iter(world).count()
        };
        assert!(model_count > 0, "expected at least one model entity");
    }

    #[test]
    fn disabled_terrain_produces_no_terrain_entities() {
        let mut app = test_app();
        app.update();
        app.update();

        let terrain_count = {
            let world = app.world_mut();
            world.query::<&TerrainEntity>().iter(world).count()
        };
        assert_eq!(terrain_count, 0);
    }

    #[test]
    fn config_sets_center_and_zoom() {
        let mut app = App::new();
        app.add_plugins(bevy::app::TaskPoolPlugin::default());
        app.add_plugins(bevy::time::TimePlugin);
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<StandardMaterial>>();
        app.init_resource::<Assets<Image>>();
        app.insert_resource(RustialBevyConfig {
            center: (51.1, 17.0),
            zoom: 10,
            viewport: (1280, 720),
            ..default()
        });
        app.add_plugins(RustialBevyPlugin);
        app.update();

        let state = app.world().resource::<MapStateResource>();
        assert!((state.0.camera().target().lat - 51.1).abs() < 0.01);
        assert!((state.0.camera().target().lon - 17.0).abs() < 0.01);
    }

    #[test]
    fn plugin_sync_tiles_rebuilds_for_equirectangular_projection() {
        let mut app = test_app();
        app.update();
        app.update();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state
                .0
                .set_camera_projection(CameraProjection::Equirectangular);
        }

        app.update();
        app.update();

        let visible_count = app
            .world()
            .resource::<MapStateResource>()
            .0
            .visible_tiles()
            .len();
        assert!(
            visible_count > 0,
            "expected visible tiles after projection switch"
        );

        let world = app.world_mut();
        let mut query = world.query::<&TileEntity>();
        let tiles: Vec<_> = query.iter(world).collect();
        assert!(
            !tiles.is_empty(),
            "expected tile entities after projection switch"
        );
        assert!(tiles
            .iter()
            .all(|tile| tile.projection == CameraProjection::Equirectangular));
    }

    #[test]
    fn plugin_sync_camera_uses_orthographic_projection_component() {
        let mut app = test_app();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_camera_mode(CameraMode::Orthographic);
            state.0.set_camera_projection(CameraProjection::WebMercator);
        }

        app.update();
        app.update();

        let world = app.world_mut();
        let mut query = world.query::<(&MapCamera, &Projection)>();
        let (_, projection) = query.single(world).expect("map camera should exist");
        assert!(matches!(projection, Projection::Orthographic(_)));
    }

    #[test]
    fn plugin_sync_camera_orbits_loaded_terrain_surface() {
        // New contract: the orbital eye moves freely; sync_camera only
        // clamps the eye Z above the terrain when the camera is within
        // TERRAIN_CLEARANCE_METERS (50 m) of the loaded surface beneath
        // the orbit target.  This test covers both regimes.
        let mut app = test_app();
        let target = GeoCoord::from_lat_lon(45.8326, 6.8652);
        let source_elevation: f32 = 1_200.0;
        let exaggeration: f64 = 2.0;
        let terrain_z = source_elevation * exaggeration as f32; // 2400 m

        app.update();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            use rustial_engine::{TerrainConfig, TerrainManager};
            state.0.set_viewport(1280, 720);
            state.0.set_camera_target(target);
            // High-altitude regime: eye well above terrain, no clamp.
            state.0.set_camera_distance(10_000.0);
            state.0.set_camera_pitch(60.0_f64.to_radians());
            state.0.set_terrain(TerrainManager::new(
                TerrainConfig {
                    enabled: true,
                    mesh_resolution: 4,
                    vertical_exaggeration: exaggeration,
                    source: Box::new(ConstantElevationSource::new(source_elevation, 4, 4)),
                    ..TerrainConfig::default()
                },
                100,
            ));

            state.0.update_terrain();
            state.0.update_terrain();
            state
                .0
                .set_terrain_meshes(vec![flat_test_terrain_mesh(TileId::new(0, 0, 0), 4)]);
            assert!(state.0.elevation_at(&target).is_some());
        }

        use bevy::ecs::system::RunSystemOnce;
        app.world_mut()
            .run_system_once(crate::systems::camera_sync::sync_camera)
            .expect("sync_camera should run");

        // High-altitude: eye.z == cam.eye_offset().z (no terrain lift).
        let raw_eye_z_high = {
            let state = app.world().resource::<MapStateResource>();
            state.0.camera().eye_offset().z as f32
        };
        {
            let world = app.world_mut();
            let mut query = world.query::<(&MapCamera, &Transform)>();
            let (_, transform) = query.single(world).expect("map camera should exist");
            assert!(
                (transform.translation.z - raw_eye_z_high).abs() < 1e-3,
                "high-altitude eye should NOT be lifted by terrain elevation: \
                 actual_z={} raw_eye_z={} (terrain_z={terrain_z})",
                transform.translation.z,
                raw_eye_z_high,
            );
            assert!(
                transform.translation.z > terrain_z as f32 + 50.0,
                "high-altitude eye should sit well above the terrain surface \
                 (expected > {}, got {})",
                terrain_z + 50.0,
                transform.translation.z,
            );
        }

        // Low-altitude regime: shrink distance so the orbital eye Z
        // would sit below terrain_z + clearance; the clamp must lift
        // it to exactly `terrain_z + TERRAIN_CLEARANCE_METERS`.
        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            // distance * cos(60°) = distance * 0.5.  Pick a distance
            // small enough that raw eye Z < terrain_z + 50.
            state.0.set_camera_distance(100.0); // eye.z ≈ 50 m
        }
        app.world_mut()
            .run_system_once(crate::systems::camera_sync::sync_camera)
            .expect("sync_camera should run (low altitude)");

        let raw_eye_z_low = {
            let state = app.world().resource::<MapStateResource>();
            state.0.camera().eye_offset().z as f32
        };
        let expected_clamped_z = terrain_z as f32 + 50.0;
        assert!(
            raw_eye_z_low < expected_clamped_z,
            "test setup invalid: raw eye Z ({raw_eye_z_low}) should be below \
             clamp threshold ({expected_clamped_z})"
        );
        {
            let world = app.world_mut();
            let mut query = world.query::<(&MapCamera, &Transform)>();
            let (_, transform) = query.single(world).expect("map camera should exist");
            assert!(
                (transform.translation.z - expected_clamped_z).abs() < 1e-3,
                "low-altitude eye should be clamped to terrain_z + 50 m: \
                 actual_z={} expected={} raw_eye_z={raw_eye_z_low}",
                transform.translation.z,
                expected_clamped_z,
            );
        }
    }

    #[test]
    fn plugin_sync_camera_uses_perspective_projection_for_equirectangular() {
        let mut app = test_app();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_camera_mode(CameraMode::Perspective);
            state
                .0
                .set_camera_projection(CameraProjection::Equirectangular);
        }

        app.update();
        app.update();

        {
            let world = app.world_mut();
            let mut query = world.query::<(&MapCamera, &Projection)>();
            let (_, projection) = query.single(world).expect("map camera should exist");
            assert!(matches!(projection, Projection::Perspective(_)));
        }

        let state = app.world().resource::<MapStateResource>();
        assert_eq!(
            state.0.camera().projection(),
            CameraProjection::Equirectangular
        );
    }

    #[test]
    fn plugin_sync_camera_uses_orthographic_projection_for_equirectangular() {
        let mut app = test_app();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_camera_mode(CameraMode::Orthographic);
            state
                .0
                .set_camera_projection(CameraProjection::Equirectangular);
        }

        app.update();
        app.update();

        {
            let world = app.world_mut();
            let mut query = world.query::<(&MapCamera, &Projection)>();
            let (_, projection) = query.single(world).expect("map camera should exist");
            assert!(matches!(projection, Projection::Orthographic(_)));
        }

        let state = app.world().resource::<MapStateResource>();
        assert_eq!(
            state.0.camera().projection(),
            CameraProjection::Equirectangular
        );
    }

    #[test]
    fn plugin_sync_tiles_places_projected_equirectangular_geometry() {
        let mut app = test_app();
        app.update();
        app.update();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state
                .0
                .set_camera_projection(CameraProjection::Equirectangular);
        }

        app.update();
        app.update();

        let visible_count = app
            .world()
            .resource::<MapStateResource>()
            .0
            .visible_tiles()
            .len();
        assert!(
            visible_count > 0,
            "expected visible tiles after switching to equirectangular projection"
        );

        let tile_id = {
            let state = app.world().resource::<MapStateResource>();
            state
                .0
                .visible_tiles()
                .first()
                .map(|tile| tile.target)
                .expect("expected at least one visible tile")
        };

        let expected_sw = {
            let state = app.world().resource::<MapStateResource>();
            let camera_origin = state.0.scene_world_origin();
            DVec3::from_array(
                CameraProjection::Equirectangular.project_tile_corner(&tile_id, 0.0, 1.0),
            ) - camera_origin
        };

        let world = app.world_mut();
        let mut query = world.query::<(&TileEntity, &Mesh3d, &Transform)>();
        let (tile, mesh3d, transform) = query
            .iter(world)
            .find(|(tile, _, _)| tile.tile_id == tile_id)
            .expect("expected projected tile entity");

        assert_eq!(tile.projection, CameraProjection::Equirectangular);

        let meshes = world.resource::<Assets<Mesh>>();
        let mesh = meshes.get(&mesh3d.0).expect("tile mesh should exist");
        let positions = match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(VertexAttributeValues::Float32x3(values)) => values,
            other => panic!("unexpected tile position attribute: {other:?}"),
        };

        let actual_sw = [
            positions[0][0] + transform.translation.x,
            positions[0][1] + transform.translation.y,
            positions[0][2] + transform.translation.z,
        ];
        assert!((actual_sw[0] - expected_sw.x as f32).abs() < 1e-3);
        assert!((actual_sw[1] - expected_sw.y as f32).abs() < 1e-3);
        assert!((actual_sw[2] - expected_sw.z as f32).abs() < 1e-3);
    }

    #[test]
    fn plugin_sync_terrain_repositions_entities_when_scene_origin_changes() {
        let mut app = test_app();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            use rustial_engine::{FlatElevationSource, TerrainConfig, TerrainManager};
            state.0.set_terrain(TerrainManager::new(
                TerrainConfig {
                    enabled: true,
                    mesh_resolution: 2,
                    source: Box::new(FlatElevationSource::new(2, 2)),
                    ..TerrainConfig::default()
                },
                16,
            ));
            state
                .0
                .set_camera_projection(CameraProjection::Equirectangular);
            state
                .0
                .set_camera_target(GeoCoord::from_lat_lon(10.0, 20.0));
            state.0.update_camera(1.0 / 60.0);
            state
                .0
                .set_terrain_meshes(vec![flat_test_terrain_mesh(TileId::new(0, 0, 0), 2)]);
        }

        app.update();

        let terrain_mesh_count = app
            .world()
            .resource::<MapStateResource>()
            .0
            .terrain_meshes()
            .len();
        assert!(
            terrain_mesh_count > 0,
            "expected terrain meshes after initial sync"
        );

        let (tile_id, spawn_origin) = {
            let world = app.world_mut();
            let mut query = world.query::<&TerrainEntity>();
            query
                .iter(world)
                .map(|terrain| (terrain.tile_id, terrain.spawn_origin))
                .next()
                .expect("expected terrain entity after initial sync")
        };

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state
                .0
                .set_camera_target(GeoCoord::from_lat_lon(10.5, 20.5));
            state.0.update_camera(1.0 / 60.0);
            state
                .0
                .set_terrain_meshes(vec![flat_test_terrain_mesh(TileId::new(0, 0, 0), 2)]);
        }

        app.update();

        let current_origin = app
            .world()
            .resource::<MapStateResource>()
            .0
            .scene_world_origin();
        let expected = spawn_origin - current_origin;
        let world = app.world_mut();
        let mut query =
            world.query::<(&TerrainEntity, &Transform, &MeshMaterial3d<TileFogMaterial>)>();
        let (terrain, transform, material_handle) = query
            .iter(world)
            .find(|(terrain, _, _)| terrain.tile_id == tile_id)
            .expect("expected terrain entity");

        assert_eq!(terrain.spawn_origin, spawn_origin);

        if terrain.gpu_displaced {
            assert!(transform.translation.length() < 1e-6);

            let materials = world.resource::<Assets<TileFogMaterial>>();
            let material = materials
                .get(&material_handle.0)
                .expect("terrain material should exist");
            assert!((material.terrain.scene_origin.x - current_origin.x as f32).abs() < 1e-3);
            assert!((material.terrain.scene_origin.y - current_origin.y as f32).abs() < 1e-3);
            assert!((material.terrain.scene_origin.z - current_origin.z as f32).abs() < 1e-3);
        } else {
            assert!((transform.translation.x - expected.x as f32).abs() < 1e-3);
            assert!((transform.translation.y - expected.y as f32).abs() < 1e-3);
            assert!((transform.translation.z - expected.z as f32).abs() < 1e-3);
        }
    }

    #[cfg(feature = "http-tiles")]
    #[test]
    fn terrain_cache_size_matches_tile_fetch_budget() {
        let config = crate::systems::tile_fetch::TileFetchConfig {
            max_cached: 1024,
            ..Default::default()
        };

        assert_eq!(terrain_cache_size(Some(&config)), 1024);
    }

    #[cfg(not(feature = "http-tiles"))]
    #[test]
    fn terrain_cache_size_uses_default_without_http_tiles() {
        assert_eq!(terrain_cache_size(), DEFAULT_TERRAIN_CACHE_SIZE);
    }
}
