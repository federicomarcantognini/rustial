//! Embed WESL shaders for the Bevy renderer.
//!
//! Lives under `src/` (not `src/plugin/`) so `embedded_asset!` paths stay
//! `shaders/...` and match `embedded://rustial_renderer_bevy/shaders/...`
//! handles used by materials.
//!
//! Bevy 0.20 replaced the naga_oil preprocessor with WESL: shaders that
//! `import` Bevy modules or use `@if` conditional compilation must carry the
//! `.wesl` extension, otherwise Bevy hands the raw source to naga as plain
//! WGSL. Bevy modules are addressed by their crate path
//! (`bevy_pbr::render::forward_io`), and the material bind group index is
//! read from the `constants::MATERIAL_BIND_GROUP` shader def.

use bevy::asset::embedded_asset;
use bevy::prelude::*;

/// Register all map renderer shaders into Bevy's embedded asset registry.
pub(crate) fn register(app: &mut App) {
    embedded_asset!(app, "shaders/tile_fog.wesl");
    embedded_asset!(app, "shaders/drape.wesl");
    embedded_asset!(app, "shaders/hillshade_overlay.wesl");
    embedded_asset!(app, "shaders/grid_scalar_overlay.wesl");
    embedded_asset!(app, "shaders/vector_fill.wesl");
    embedded_asset!(app, "shaders/vector_line.wesl");
    embedded_asset!(app, "shaders/vector_generic.wesl");
    embedded_asset!(app, "shaders/vector_circle.wesl");
    embedded_asset!(app, "shaders/vector_heatmap.wesl");
    embedded_asset!(app, "shaders/vector_fill_extrusion.wesl");
    embedded_asset!(app, "shaders/vector_symbol.wesl");
    embedded_asset!(app, "shaders/vector_symbol_text.wesl");
    embedded_asset!(app, "shaders/vector_symbol_icon.wesl");
    embedded_asset!(app, "shaders/map_marker.wesl");
    embedded_asset!(app, "shaders/construction_grid.wesl");
}
