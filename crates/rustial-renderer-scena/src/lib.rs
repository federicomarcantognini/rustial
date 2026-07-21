#![warn(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
// ---------------------------------------------------------------------------
//! # rustial-renderer-scena
//!
//! [Scena](https://github.com/johannesPettersson80/scena) scene-graph renderer
//! for the rustial 2.5D map engine.
//!
//! Provides [`ScenaMapRenderer`] -- an imperative host API that synchronises
//! the engine's [`MapState`](rustial_engine::MapState) into scena's
//! `Scene` / `Assets` / `Renderer` prepare-render lifecycle.
//!
//! ## Quick start
//!
//! ```rust,no_run
//! use rustial_engine::MapState;
//! use rustial_renderer_scena::ScenaMapRenderer;
//!
//! let mut state = MapState::new();
//! state.set_viewport(640, 480);
//! state.update();
//!
//! let mut renderer = ScenaMapRenderer::headless(640, 480).expect("scena");
//! renderer.render(&state).expect("render");
//! let _pixels = renderer.frame_rgba8();
//! ```
//!
//! ## Coordinate convention
//!
//! The scena backend keeps rustial's **Z-up, camera-relative** map space
//! (same convention as the Bevy renderer). Tile quads lie in the XY plane;
//! the camera looks toward the origin from `eye_offset()`.
// ---------------------------------------------------------------------------

pub mod painter;
mod renderer;
mod sync;

pub use painter::{PainterPass, PainterPlan};
pub use renderer::{ScenaMapRenderer, ScenaRendererError};
pub use scena::{PlatformSurface, SurfaceEvent};

use rustial_engine::GeoCoord;

/// Convert a geographic coordinate to a camera-relative scena [`scena::Vec3`].
///
/// The returned position uses the same Web Mercator (or active projection)
/// metres-relative-to-`scene_world_origin` space as tile / vector nodes.
pub fn geo_to_vec3(state: &rustial_engine::MapState, coord: &GeoCoord) -> scena::Vec3 {
    let world = state.camera().projection().project(coord);
    let origin = state.scene_world_origin();
    scena::Vec3::new(
        (world.position.x - origin.x) as f32,
        (world.position.y - origin.y) as f32,
        world.position.z as f32,
    )
}
