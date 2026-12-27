#![warn(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
// ---------------------------------------------------------------------------
//! # rustial-renderer-bevy
//!
//! Bevy renderer for the rustial 2.5D map engine.
//!
//! ## Host API
//!
//! | Item | Role |
//! |------|------|
//! | [`RustialBevyPlugin`] | Installs engine tick + ECS sync |
//! | [`RustialBevyConfig`] | Initial camera / terrain / debug |
//! | [`MapStateResource`] | Map handle (`Deref` â†’ [`MapState`](rustial_engine::MapState)) |
//! | [`RustialSet`] | Schedule hooks (`Host` â†’ `Engine` â†’ `PostEngine`, `AfterUpload`) |
//! | [`components::MapEntity`] + [`components::GeoTransform`] | Place Bevy entities on the map |
//! | [`components::GeoUiMarker`] | Place pickable Bevy UI node trees at geographic coordinates |
//! | [`PainterSet`] | Pass ordering within Update/PostUpdate |
//!
//! Mutate the map in [`RustialSet::Host`] (or earlier). Do **not** depend on
//! private `systems::*` function paths for ordering.
//!
//! ```rust,no_run
//! use bevy::prelude::*;
//! use rustial_renderer_bevy::{RustialBevyPlugin, RustialBevyConfig, RustialSet};
//!
//! App::new()
//!     .add_plugins(DefaultPlugins)
//!     .insert_resource(RustialBevyConfig {
//!         center: (51.1, 17.0),
//!         zoom: 10,
//!         ..default()
//!     })
//!     .add_plugins(RustialBevyPlugin)
//!     .add_systems(PreUpdate, my_layers.in_set(RustialSet::Host))
//!     .run();
//!
//! fn my_layers() {}
//! ```
// ---------------------------------------------------------------------------

/// Opt-in source attribution overlay.
pub mod attribution;
/// ECS marker components and host geo-placement types.
pub mod components;
/// Indoor-level picker UI for host applications.
pub mod indoor;
/// Debug / regression helpers (examples and CI only).
/// GPU-instanced overlay helpers (bars, etc.).
pub mod overlays;
/// Ordered painter / pass sets shared with host schedules.
pub mod painter;
/// Public schedule hooks ([`RustialSet`]).
pub mod schedule;

pub(crate) mod drape;
pub(crate) mod embed_shaders;
pub(crate) mod grid_scalar_material;
pub(crate) mod hillshade_material;
pub(crate) mod materials;
mod plugin;
pub(crate) mod systems;
pub(crate) mod tile_fog_material;

// ---------------------------------------------------------------------------
// Top-level re-exports â€” curated host surface
// ---------------------------------------------------------------------------

pub use attribution::{AttributionOverlay, AttributionPlugin, AttributionRoot, AttributionSources};
pub use components::{
    GeoAltitudeMode, GeoFrame, GeoFrameAxes, GeoTransform, GeoUiLabelRef, GeoUiMarker,
    GeoUiMarkerOccluder, HillshadeEntity, MapCamera, MapEntity, PlaceholderEntity,
    SymbolIconEntity, SymbolTextEntity, TerrainEntity, TileEntity,
};
pub use indoor::IndoorFloorPicker;
pub use painter::{PainterSet, TerrainInteractionBuffersResource};
pub use plugin::{
    DebugConfig, DebugOutputDir, MapStateResource, RustialBevyConfig, RustialBevyPlugin,
};
pub use rustial_engine::AltitudeMode;
pub use schedule::RustialSet;
pub use systems::light_sync::{RustialDirectionalLight, RustialFillLight};
pub use systems::map_input::{
    CooperativeGestureStatus, CooperativeGestures, CooperativePromptKind, MapInputEnabled,
};
pub use systems::performance::{PerformanceTraceSnapshot, PerformanceTraceState};
pub use systems::symbol_icon_sync::{
    SymbolIconProvider, SymbolIconTexture, SymbolIconTextureError,
};
pub use systems::symbol_sync::SymbolGlyphProvider;

#[cfg(feature = "http-tiles")]
pub use systems::tile_fetch::{SharedHttpClientResource, TileFetchConfig};

/// Prelude for Bevy host applications.
pub mod prelude {
    pub use crate::{
        default_plugins, geo_to_vec3, AltitudeMode, AttributionOverlay, AttributionPlugin,
        AttributionRoot, AttributionSources, CooperativeGestureStatus, CooperativeGestures,
        CooperativePromptKind, DebugConfig, DebugOutputDir, GeoAltitudeMode, GeoFrame,
        GeoFrameAxes, GeoTransform, GeoUiLabelRef, GeoUiMarker, GeoUiMarkerOccluder,
        HillshadeEntity, IndoorFloorPicker, MapCamera, MapEntity, MapInputEnabled,
        MapStateResource, PainterSet, PerformanceTraceSnapshot, PerformanceTraceState,
        PlaceholderEntity, RustialBevyConfig, RustialBevyPlugin, RustialDirectionalLight,
        RustialFillLight, RustialSet, SymbolIconProvider, SymbolIconTexture,
        SymbolIconTextureError, TerrainEntity, TileEntity,
    };

    #[cfg(feature = "http-tiles")]
    pub use crate::TileFetchConfig;
}

// ---------------------------------------------------------------------------
// Imports
// ---------------------------------------------------------------------------

use bevy::prelude::{DefaultPlugins, PluginGroup, Vec3, Window, WindowPlugin};
use bevy::render::settings::Backends;
use rustial_engine::GeoCoord;

// ---------------------------------------------------------------------------
// Coordinate helpers
// ---------------------------------------------------------------------------

/// Convert a geographic coordinate to a camera-relative Bevy [`Vec3`].
///
/// Uses the same projection + origin as the renderer so custom meshes stay
/// aligned with tiles and terrain.
///
/// Altitude is absolute physical metres, relative to the scene origin.
/// For terrain-aware placement prefer [`GeoTransform`] or [`GeoFrame`].
pub fn geo_to_vec3(state: &MapStateResource, coord: &GeoCoord) -> Vec3 {
    (state.camera().projection().project(coord).position - state.scene_world_origin()).as_vec3()
}

/// Read `RUSTIAL_BACKEND` and return the corresponding [`Backends`] flags.
///
/// Supported: `vulkan`, `metal`, `dx12`, `gl`, `browser-webgpu`, `all`.
/// Unknown or missing values fall back to [`Backends::PRIMARY`].
pub fn backends_from_env() -> Backends {
    let Ok(value) = std::env::var("RUSTIAL_BACKEND") else {
        return Backends::PRIMARY;
    };

    match value.trim().to_ascii_lowercase().as_str() {
        "vulkan" => Backends::VULKAN,
        "metal" => Backends::METAL,
        "dx12" | "d3d12" => Backends::DX12,
        "gl" => Backends::GL,
        "browser-webgpu" | "webgpu" => Backends::BROWSER_WEBGPU,
        "all" => Backends::all(),
        _ => Backends::PRIMARY,
    }
}

/// Opinionated [`DefaultPlugins`] for interactive map apps.
///
/// Disables wgpu validation by default (opt in with `RUSTIAL_WGPU_VALIDATION=1`)
/// and uses vsync unless `RUSTIAL_NO_VSYNC=1`.
pub fn default_plugins(title: impl Into<String>, size: (u32, u32)) -> impl PluginGroup {
    use bevy::render::settings::InstanceFlags;

    let validation_enabled = std::env::var("RUSTIAL_WGPU_VALIDATION")
        .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON"))
        .unwrap_or(false);
    let instance_flags = if validation_enabled {
        InstanceFlags::from_build_config()
    } else {
        InstanceFlags::from_build_config()
            .difference(InstanceFlags::VALIDATION | InstanceFlags::GPU_BASED_VALIDATION)
    };

    log::info!(
        "rustial: wgpu validation = {} (set RUSTIAL_WGPU_VALIDATION=1 to enable)",
        if validation_enabled {
            "ENABLED"
        } else {
            "disabled"
        }
    );

    let no_vsync = std::env::var("RUSTIAL_NO_VSYNC")
        .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON"))
        .unwrap_or(false);
    let present_mode = if no_vsync {
        bevy::window::PresentMode::AutoNoVsync
    } else {
        bevy::window::PresentMode::AutoVsync
    };
    log::info!(
        "rustial: present_mode = {:?} (set RUSTIAL_NO_VSYNC=1 for uncapped FPS)",
        present_mode
    );

    DefaultPlugins
        .set(WindowPlugin {
            primary_window: Some(Window {
                title: title.into(),
                resolution: (size.0, size.1).into(),
                present_mode,
                ..Default::default()
            }),
            ..Default::default()
        })
        .set(bevy::render::RenderPlugin {
            render_creation: bevy::render::settings::RenderCreation::Automatic(Box::new(
                bevy::render::settings::WgpuSettings {
                    backends: Some(backends_from_env()),
                    instance_flags,
                    ..Default::default()
                },
            )),
            ..Default::default()
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustial_engine::rustial_math::GeoCoord;
    use rustial_engine::{CameraProjection, MapState};

    #[test]
    fn geo_to_vec3_uses_scene_origin_for_non_mercator_camera() {
        let mut state = MapState::new();
        state.set_camera_projection(CameraProjection::Equirectangular);
        state.set_camera_target(GeoCoord::from_lat_lon(30.0, 20.0));

        let state = MapStateResource::new(state);
        let pos = geo_to_vec3(&state, &GeoCoord::from_lat_lon(30.0, 20.0));

        assert!(pos.x.abs() < 1e-3);
        assert!(pos.y.abs() < 1e-3);
    }

    #[test]
    fn map_state_resource_deref_exposes_engine_api() {
        let mut map = MapStateResource::new(MapState::new());
        map.set_camera_distance(1_000.0);
        assert!((map.camera().distance() - 1_000.0).abs() < f64::EPSILON);
    }
}
