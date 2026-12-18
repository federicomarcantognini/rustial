//! Dedicated Bevy [`Material`] types per vector layer kind.
//!
//! Replaces the previous "everything collapses into `StandardMaterial`"
//! behaviour with one `Material` impl per render mode.  Each material
//! has its own WGSL shader, uniform block, and alpha mode -- mirroring
//! the WGPU renderer's dedicated pipelines.
//!
//! ## Current coverage (Phase C / Issue #1)
//!
//! | Render mode      | Material                         | Lit | Blend |
//! |------------------|----------------------------------|-----|-------|
//! | Circle           | [`circle::VectorCircleMaterial`] | no  | alpha |
//! | Fill             | [`fill::VectorFillMaterial`]     | no  | alpha |
//! | Line             | [`line::VectorLineMaterial`]     | no  | alpha |
//! | Heatmap          | [`heatmap::VectorHeatmapMaterial`] | no | add |
//! | FillExtrusion    | [`fill_extrusion::VectorFillExtrusionMaterial`] | yes | alpha |
//! | Symbol (markers) | [`symbol::VectorSymbolMaterial`] | no  | alpha |
//! | Symbol (text)    | [`symbol::VectorSymbolTextMaterial`] | no | alpha |
//! | Symbol (icons)   | [`symbol::VectorSymbolIconMaterial`] | no | alpha |
//! | Generic fallback | [`generic::VectorGenericMaterial`] | no | alpha |
//!
//! Generic layers now use a dedicated material so per-vertex colours are
//! rendered consistently with the engine mesh payload.

pub mod circle;
pub mod construction_grid;
pub mod drape;
pub mod fill;
pub mod fill_extrusion;
pub mod generic;
pub mod heatmap;
pub mod line;
pub mod marker;
pub mod symbol;

pub use circle::VectorCircleMaterial;
pub use construction_grid::ConstructionGridMaterial;
pub use drape::DrapeMaterial;
pub use fill::VectorFillMaterial;
pub use fill_extrusion::VectorFillExtrusionMaterial;
pub use generic::VectorGenericMaterial;
pub use heatmap::VectorHeatmapMaterial;
pub use line::VectorLineMaterial;
pub use marker::MapMarkerMaterial;
pub use symbol::{
    VectorSymbolIconMaterial, VectorSymbolIconOcclusionMaterial, VectorSymbolMaterial,
    VectorSymbolTextMaterial, VectorSymbolTextOcclusionMaterial,
};
