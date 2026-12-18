//! Startup and lightweight PostUpdate helper systems.

use super::config::RustialBevyConfig;
use super::resource::MapStateResource;
use crate::components::DeferredAssetDrop;
use crate::components::MapCamera;
use crate::systems::debug_hud;
use crate::systems::performance::PerformanceTraceState;
use bevy::core_pipeline::tonemapping::DebandDither;
use bevy::prelude::*;
use bevy::render::view::NoIndirectDrawing;
use rustial_engine::{GeoCoord, MAX_ZOOM};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Earth's equatorial circumference in metres (2 * PI * WGS-84 semi-major axis).
///
/// Used by [`setup_from_config`] to convert a slippy-map zoom level to
/// a camera distance.  Matches the constant in
/// [`MapState::fly_to`](rustial_engine::MapState::fly_to).
pub(crate) const WGS84_CIRCUMFERENCE: f64 = 2.0 * std::f64::consts::PI * 6_378_137.0;

/// Standard raster tile edge length in pixels (universal slippy-map
/// convention).
pub(crate) const TILE_PX: f64 = 256.0;

/// Default viewport dimensions used when neither
/// [`RustialBevyConfig::viewport`] nor the Bevy window provide a
/// valid size (e.g. headless tests).
pub(crate) const FALLBACK_VIEWPORT: (u32, u32) = (1280, 720);

/// Default terrain cache budget used when no raster-source policy is available.
pub(crate) const DEFAULT_TERRAIN_CACHE_SIZE: usize = 768;

#[cfg(feature = "http-tiles")]
pub(crate) fn terrain_cache_size(
    tile_fetch_config: Option<&crate::systems::tile_fetch::TileFetchConfig>,
) -> usize {
    tile_fetch_config.map_or(DEFAULT_TERRAIN_CACHE_SIZE, |config| {
        config.max_cached.max(1)
    })
}

#[cfg(not(feature = "http-tiles"))]
pub(crate) const fn terrain_cache_size() -> usize {
    DEFAULT_TERRAIN_CACHE_SIZE
}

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
pub(crate) fn setup_from_config(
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
    } else if state.0.camera().viewport_width() > 0 && state.0.camera().viewport_height() > 0 {
        (
            state.0.camera().viewport_width(),
            state.0.camera().viewport_height(),
        )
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
    // The ceiling goes first so a subsurface initial pitch (> 90°) is not
    // clamped by the default above-ground ceiling.
    if let Some(max_pitch_deg) = config.max_pitch {
        state.0.set_max_pitch(max_pitch_deg.to_radians());
    }
    if let Some(pitch_deg) = config.pitch {
        state.0.set_camera_pitch(pitch_deg.to_radians());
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
        config.tonemapping,
        config.exposure,
        // Map colours are written untonemapped; Bevy 0.20 warns when the
        // `Camera3d`-required `DebandDither::Enabled` is paired with
        // `Tonemapping::None` because dithering then has no effect.
        DebandDither::Disabled,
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
pub(crate) fn mark_after_opaque_exclusive(_world: &mut World) {
    crate::systems::performance::mark_update_boundary("after_opaque");
}

/// Keep the Bevy camera clear colour aligned with the top-most visible
/// engine [`BackgroundLayer`](rustial_engine::BackgroundLayer).
pub(crate) fn sync_background_clear_color(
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
pub(crate) fn advance_deferred_drop(mut deferred: ResMut<DeferredAssetDrop>) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("advance_deferred_drop");
    deferred.advance_frame();
}
