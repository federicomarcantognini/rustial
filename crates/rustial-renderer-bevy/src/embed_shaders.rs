//! Embed WGSL shaders for the Bevy renderer.
//!
//! Lives under `src/` (not `src/plugin/`) so `embedded_asset!` paths stay
//! `shaders/...` and match `embedded://rustial_renderer_bevy/shaders/...`
//! handles used by materials.

use bevy::asset::embedded_asset;
use bevy::prelude::*;

/// Register all map renderer shaders into Bevy's embedded asset registry.
pub(crate) fn register(app: &mut App) {
    embedded_asset!(app, "shaders/tile_fog.wgsl");
    embedded_asset!(app, "shaders/drape.wgsl");
    embedded_asset!(app, "shaders/hillshade_overlay.wgsl");
    embedded_asset!(app, "shaders/grid_scalar_overlay.wgsl");
    embedded_asset!(app, "shaders/vector_fill.wgsl");
    embedded_asset!(app, "shaders/vector_line.wgsl");
    embedded_asset!(app, "shaders/vector_generic.wgsl");
    embedded_asset!(app, "shaders/vector_circle.wgsl");
    embedded_asset!(app, "shaders/vector_heatmap.wgsl");
    embedded_asset!(app, "shaders/vector_fill_extrusion.wgsl");
    embedded_asset!(app, "shaders/vector_symbol.wgsl");
    embedded_asset!(app, "shaders/map_marker.wgsl");
}
