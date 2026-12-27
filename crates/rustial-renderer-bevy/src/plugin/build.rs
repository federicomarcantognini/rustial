//! System / resource registration for [`RustialBevyPlugin`].

use super::config::{DebugOutputDir, RustialBevyConfig};
use super::resource::MapStateResource;
use super::setup::{
    advance_deferred_drop, mark_after_opaque_exclusive, setup_from_config,
    sync_background_clear_color,
};
use crate::components::DeferredAssetDrop;
use crate::grid_scalar_material::GridScalarMaterial;
use crate::hillshade_material::HillshadeMaterial;
use crate::indoor;
use crate::painter::{
    update_painter_plan, update_terrain_interaction_buffers, PainterPlanResource, PainterSet,
    TerrainInteractionBuffersResource,
};
use crate::schedule::RustialSet;
use crate::systems::agent_sync::{sync_agents, AgentSyncState};
use crate::systems::camera_sync::sync_camera;
use crate::systems::column_sync::{sync_columns, CachedColumnAssets, ColumnSyncState};
use crate::systems::construction_grid_sync::{sync_construction_grids, ConstructionGridSyncState};
use crate::systems::debug_hud;
use crate::systems::distance_fog::sync_horizon_fade;
use crate::systems::frame_change_detection::{update_frame_change_detection, FrameChangeDetection};
use crate::systems::geo_entity_sync::{sync_geo_entities, sync_geo_frames};
use crate::systems::grid_extrusion_sync::{sync_grid_extrusions, GridExtrusionSyncState};
use crate::systems::grid_scalar_sync::{sync_grid_scalars, GridScalarSyncState};
use crate::systems::halo_sync::{sync_halos, HaloSyncState};
use crate::systems::hillshade_sync::sync_hillshade;
use crate::systems::image_overlay_sync::{sync_image_overlays, ImageOverlaySyncState};
use crate::systems::light_sync::{self, LightSyncState};
use crate::systems::map_input;
use crate::systems::marker_sync::{sync_markers, CachedMarkerAssets, MarkerSyncState};
use crate::systems::model_sync::{finalize_model_transforms, sync_models, CachedModelAssets};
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
use crate::systems::symbol_icon_sync::{
    sync_symbol_icons, SymbolIconProvider, SymbolIconSyncState,
};
use crate::systems::symbol_sync::{sync_symbol_text, SymbolGlyphProvider, SymbolSyncState};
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
use bevy::pbr::MaterialPlugin;
use bevy::prelude::*;
use rustial_engine::MapState;

/// Register all resources and systems for the Bevy map plugin.
pub(crate) fn register(app: &mut App) {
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
        // Embedded shaders must be registered before any `MaterialPlugin`:
        // Bevy 0.20 starts loading each material's `ShaderRef::Path` inside
        // `MaterialPlugin::build`, and an `embedded://` load issued before the
        // asset is inserted fails with "Path not found" and is never retried.
        crate::embed_shaders::register(app);
        crate::systems::distance_fog::register(app);
        app.add_plugins(MaterialPlugin::<TileFogMaterial>::default());
        app.add_plugins(MaterialPlugin::<HillshadeMaterial>::default());
        app.add_plugins(MaterialPlugin::<GridScalarMaterial>::default());
        app.add_plugins(MaterialPlugin::<crate::materials::VectorFillMaterial>::default());
        app.add_plugins(MaterialPlugin::<crate::materials::VectorLineMaterial>::default());
        app.add_plugins(MaterialPlugin::<crate::materials::VectorGenericMaterial>::default());
        app.add_plugins(MaterialPlugin::<crate::materials::VectorCircleMaterial>::default());
        app.add_plugins(MaterialPlugin::<crate::materials::VectorHeatmapMaterial>::default());
        app.add_plugins(MaterialPlugin::<
            crate::materials::VectorFillExtrusionMaterial,
        >::default());
        app.add_plugins(MaterialPlugin::<crate::materials::VectorSymbolMaterial>::default());
        app.add_plugins(MaterialPlugin::<crate::materials::VectorSymbolTextMaterial>::default());
        app.add_plugins(MaterialPlugin::<
            crate::materials::VectorSymbolTextOcclusionMaterial,
        >::default());
        app.add_plugins(MaterialPlugin::<crate::materials::VectorSymbolIconMaterial>::default());
        app.add_plugins(MaterialPlugin::<
            crate::materials::VectorSymbolIconOcclusionMaterial,
        >::default());
        app.add_plugins(MaterialPlugin::<crate::materials::MapMarkerMaterial>::default());
        app.add_plugins(MaterialPlugin::<crate::materials::ConstructionGridMaterial>::default());
        app.add_plugins(MaterialPlugin::<crate::materials::DrapeMaterial>::default());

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
        app.init_resource::<Assets<crate::materials::VectorGenericMaterial>>();
        app.init_resource::<Assets<crate::materials::VectorCircleMaterial>>();
        app.init_resource::<Assets<crate::materials::VectorHeatmapMaterial>>();
        app.init_resource::<Assets<crate::materials::VectorFillExtrusionMaterial>>();
        app.init_resource::<Assets<crate::materials::VectorSymbolMaterial>>();
        app.init_resource::<Assets<crate::materials::VectorSymbolTextMaterial>>();
        app.init_resource::<Assets<crate::materials::VectorSymbolTextOcclusionMaterial>>();
        app.init_resource::<Assets<crate::materials::VectorSymbolIconMaterial>>();
        app.init_resource::<Assets<crate::materials::VectorSymbolIconOcclusionMaterial>>();
        app.init_resource::<Assets<crate::materials::MapMarkerMaterial>>();
        app.init_resource::<Assets<crate::materials::ConstructionGridMaterial>>();
        app.init_resource::<Assets<crate::materials::DrapeMaterial>>();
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
    app.add_message::<TouchInput>();
    app.add_message::<bevy::window::WindowCloseRequested>();

    // Build the engine state and -- when running in a real Bevy
    // graphics app, not a headless ECS test -- inject a bounded
    // worker pool so terrain mesh, hillshade raster, vector
    // tessellation and MVT decode all run off the main thread.
    //
    // The pool is gated on `RenderPlugin` presence so the 100+
    // headless tests in this workspace don't pay the cost of
    // spawning OS threads per `App`. The worker count is sized to
    // leave the main thread + one core for Bevy's own task pools.
    // Browsers cannot spawn threads, so `wasm32` keeps the engine's
    // synchronous path.
    #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
    let mut initial_state = MapState::new();
    #[cfg(not(target_arch = "wasm32"))]
    if app.is_plugin_added::<bevy::render::RenderPlugin>() {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(2).clamp(2, 8))
            .unwrap_or(4);
        initial_state.set_task_pool(std::sync::Arc::new(
            rustial_engine::BoundedThreadDataTaskPool::new(workers),
        ));
    }
    app.insert_resource(MapStateResource::new(initial_state))
        .init_resource::<PainterPlanResource>()
        .init_resource::<TerrainInteractionBuffersResource>()
        .init_resource::<PerformanceTraceState>()
        .init_resource::<map_input::PrevCursorPos>()
        .init_resource::<map_input::MapInputEnabled>()
        .init_resource::<map_input::CooperativeGestures>()
        .init_resource::<map_input::CooperativeGestureStatus>()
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
        .init_resource::<LightSyncState>()
        .init_resource::<CachedMarkerAssets>()
        .init_resource::<ColumnSyncState>()
        .init_resource::<PointCloudSyncState>()
        .init_resource::<MarkerSyncState>()
        .init_resource::<AgentSyncState>()
        .init_resource::<HaloSyncState>()
        .init_resource::<crate::tile_fog_material::FogUniforms>()
        .init_resource::<VectorSyncState>()
        .init_resource::<SymbolSyncState>()
        .init_resource::<SymbolGlyphProvider>()
        .init_resource::<SymbolIconSyncState>()
        .init_resource::<SymbolIconProvider>()
        .init_resource::<ImageOverlaySyncState>()
        .init_resource::<GridExtrusionSyncState>()
        .init_resource::<GridScalarSyncState>()
        .init_resource::<ConstructionGridSyncState>()
        .init_resource::<debug_hud::DebugHudState>()
        .init_resource::<DebugOutputDir>()
        .init_resource::<debug_hud::DebugFileTxtState>()
        .init_resource::<debug_hud::DebugFileCsvState>()
        .init_resource::<debug_hud::DebugFileJpgState>()
        .init_resource::<FrameChangeDetection>()
        .init_resource::<crate::drape::DrapeAtlas>()
        .configure_sets(
            PreUpdate,
            (RustialSet::Host, RustialSet::Engine, RustialSet::PostEngine).chain(),
        )
        .configure_sets(
            Update,
            (
                PainterSet::SkyAtmosphere,
                PainterSet::TerrainData,
                PainterSet::DrapeLayers,
                PainterSet::OpaqueScene,
                PainterSet::CustomScene,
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
                PainterSet::CustomScene,
                PainterSet::HillshadeOverlay,
                RustialSet::AfterUpload,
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
        .add_systems(PreUpdate, map_input::sync_viewport.in_set(RustialSet::Host))
        .add_systems(
            PreUpdate,
            map_input::handle_default_input
                .in_set(RustialSet::Host)
                .after(map_input::sync_viewport),
        )
        .add_systems(
            PreUpdate,
            map_input::sync_cooperative_prompt
                .in_set(RustialSet::Host)
                .after(map_input::handle_default_input),
        )
        .add_systems(PreUpdate, update_map_state_timed.in_set(RustialSet::Engine))
        .add_systems(
            PreUpdate,
            update_painter_plan.in_set(RustialSet::PostEngine),
        )
        .add_systems(
            PreUpdate,
            update_frame_change_detection.in_set(RustialSet::PostEngine),
        )
        .add_systems(
            PreUpdate,
            update_terrain_interaction_buffers.in_set(RustialSet::PostEngine),
        )
        .add_systems(PreUpdate, sync_camera.in_set(RustialSet::PostEngine))
        .add_systems(
            PreUpdate,
            sync_geo_frames
                .in_set(RustialSet::PostEngine)
                .after(sync_camera),
        )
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
                (|| crate::systems::performance::mark_update_boundary("after_opaque_pre_flush"))
                    .after(PainterSet::OpaqueScene)
                    .before(mark_after_opaque_exclusive),
                (|| crate::systems::performance::mark_update_boundary("after_hillshade"))
                    .after(PainterSet::HillshadeOverlay)
                    .before(end_update_stage_timing),
            ),
        )
        // EXCLUSIVE marker â€” `&mut World` access forces the
        // multithreaded executor to apply ALL pending deferred
        // commands before this system runs.  The delta
        // `after_opaque_pre_flush -> after_opaque` therefore measures
        // the cost of the command-flush at the OpaqueScene boundary
        // (plus any executor barrier overhead).
        .add_systems(
            Update,
            mark_after_opaque_exclusive
                .after(PainterSet::OpaqueScene)
                .before(PainterSet::CustomScene),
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
        .add_systems(Update, indoor::build_floor_pickers)
        .add_systems(Update, indoor::update_floor_picker_interaction)
        .add_observer(indoor::select_floor)
        .add_systems(Update, sync_placeholders.in_set(PainterSet::OpaqueScene))
        .add_systems(Update, sync_terrain.in_set(PainterSet::OpaqueScene))
        .add_systems(Update, sync_vectors.in_set(PainterSet::OpaqueScene))
        .add_systems(Update, sync_symbol_text.in_set(PainterSet::OpaqueScene))
        .add_systems(Update, sync_symbol_icons.in_set(PainterSet::OpaqueScene))
        .add_systems(Update, sync_grid_extrusions.in_set(PainterSet::OpaqueScene))
        .add_systems(Update, sync_grid_scalars.in_set(PainterSet::OpaqueScene))
        .add_systems(
            Update,
            sync_construction_grids.in_set(PainterSet::OpaqueScene),
        )
        .add_systems(Update, sync_columns.in_set(PainterSet::OpaqueScene))
        .add_systems(Update, sync_point_clouds.in_set(PainterSet::OpaqueScene))
        .add_systems(Update, sync_markers.in_set(PainterSet::OpaqueScene))
        .add_systems(Update, sync_agents.in_set(PainterSet::OpaqueScene))
        .add_systems(Update, sync_halos.in_set(PainterSet::OpaqueScene))
        .add_systems(Update, sync_models.in_set(PainterSet::OpaqueScene))
        .add_systems(
            PostUpdate,
            finalize_model_transforms.after(TransformSystems::Propagate),
        )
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
            sync_horizon_fade
                .in_set(PainterSet::SkyAtmosphere)
                .before(bevy::asset::AssetEventSystems),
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
            crate::systems::distance_fog::sync_tile_phases
                .in_set(PainterSet::OpaqueScene)
                .after(upload_textures)
                .before(bevy::asset::AssetEventSystems),
        )
        .add_systems(
            PostUpdate,
            crate::systems::terrain_sync::sync_terrain_visibility
                .in_set(PainterSet::OpaqueScene)
                .after(upload_textures),
        )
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
            end_post_update_stage_timing.after(debug_hud::cancel_debug_screenshot_on_window_close),
        )
        .add_systems(
            PostUpdate,
            report_performance_trace.after(end_post_update_stage_timing),
        )
        .add_systems(
            PostUpdate,
            crate::systems::geo_ui_marker_sync::sync_geo_ui_markers
                .after(TransformSystems::Propagate)
                .before(bevy::camera::visibility::VisibilitySystems::VisibilityPropagate)
                .before(bevy::ui::UiSystems::Prepare),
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
                tile_fetch::sync_builtin_tile_layer_visibility.in_set(RustialSet::PostEngine),
            )
            .init_resource::<tile_fetch::BuiltinTileSourceKey>()
            .init_resource::<tile_fetch::AutoSizeTileBudgetState>()
            .add_systems(
                PreUpdate,
                tile_fetch::auto_resize_builtin_tile_layer
                    .in_set(RustialSet::PostEngine)
                    .after(tile_fetch::sync_builtin_tile_layer_visibility),
            );
        app.add_systems(
            PreUpdate,
            tile_fetch::reconfigure_engine_http_tile_layer_on_source_change
                .in_set(RustialSet::PostEngine)
                .after(tile_fetch::auto_resize_builtin_tile_layer),
        );
    }
}
