//! Style/runtime model for style-document-driven map construction.
//!
//! This module provides a small engine-owned style runtime inspired by
//! MapLibre's style system. It covers Rustial's current source families and
//! a broader style-layer taxonomy, while lowering geometry-centric layers onto
//! the existing engine primitives (`BackgroundLayer`, `HillshadeLayer`,
//! `TileLayer`, `VectorLayer`, and `ModelLayer`).

mod document;
mod error;
mod eval;
mod fog;
mod ground;
mod layers;
mod lighting;
mod shadow;
mod sky;
mod sources;
mod transition;
mod value;
mod weather;

#[cfg(feature = "style-json")]
pub mod style_json;

#[cfg(test)]
mod tests;

pub use document::{MapStyle, StyleDocument};
pub use error::{StyleError, StyleLayerId, StyleSourceId};
pub use eval::{StyleEvalContext, StyleEvalContextFull, StyleProjection};
pub use fog::{atmospheric_clear_color, compute_fog, theme_darkness, ComputedFog, FogConfig};
pub use ground::GroundTranslucency;
pub use layers::{
    circle_style_with_state, feature_matches_filter, fill_extrusion_style_with_state,
    fill_style_with_state, heatmap_style_with_state, line_style_with_state,
    symbol_style_with_state, vector_style_with_state,
};
pub use layers::{
    BackgroundStyleLayer, CircleStyleLayer, FillExtrusionStyleLayer, FillStyleLayer,
    HeatmapStyleLayer, HillshadeStyleLayer, LayerSlot, LineStyleLayer, ModelStyleLayer,
    RasterParticleStyleLayer, RasterStyleLayer, StyleLayer, StyleLayerMeta, SymbolStyleLayer,
    VectorStyleLayer,
};
pub use lighting::{
    compute_lighting, AmbientLight, ComputedDirectionalLight, ComputedLighting, DirectionalLight,
    LightConfig, LightingMode,
};
pub use shadow::{compute_shadow_cascades, ComputedShadow, ShadowConfig};
pub use sky::{compute_sky, ComputedSky, SkyConfig, SkyType};
pub use sources::{
    CanvasSource, GeoJsonSource, ImageSource, ModelSource, RasterArraySource, RasterSource,
    RasterSourceFactory, StyleSource, StyleSourceKind, TerrainSource, TerrainSourceFactory,
    VectorTileSource, VectorTileSourceFactory, VideoSource,
};
pub use transition::{LayerTransitionState, ResolvedTransitions, TransitionSpec, Transitioning};
pub use value::{FromFeatureStateProperty, LinearRgba, Srgba, StyleInterpolatable};
pub use weather::{
    compute_precipitation, compute_raster_particle, ComputedPrecipitation, ComputedRasterParticle,
    FlowField, PrecipitationConfig, PrecipitationType, RasterParticleConfig,
};
