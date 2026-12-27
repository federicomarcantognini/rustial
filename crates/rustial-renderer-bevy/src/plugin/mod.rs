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
//! | [`CachedModelAssets`](crate::systems::model_sync::CachedModelAssets) | exact immutable model asset cache. |
//!
//! ## System schedule
//!
//! ```text
//! Startup
//!   setup_from_config              build MapState from config, spawn camera
//!   [http-tiles]
//!     init_http_client             create the reqwest tile transport
//!                                  (Tokio runtime natively, `fetch` in browsers)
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

mod build;
mod config;
mod resource;
mod setup;

#[cfg(test)]
mod tests;

pub use config::{DebugConfig, DebugOutputDir, RustialBevyConfig};
pub use resource::MapStateResource;

/// Bevy plugin that integrates the rustial engine.
///
/// See the module-level documentation for resources and schedule.
pub struct RustialBevyPlugin;

impl bevy::prelude::Plugin for RustialBevyPlugin {
    fn build(&self, app: &mut bevy::prelude::App) {
        build::register(app);
    }
}
