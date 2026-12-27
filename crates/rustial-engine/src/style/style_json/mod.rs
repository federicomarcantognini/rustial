//! JSON style-spec parsing and resolution for the style runtime.
//!
//! This module adds a declarative style-document layer closer to MapLibre's
//! `style/style.ts`: JSON source and layer definitions are parsed into a
//! lightweight spec and then resolved through a host-provided runtime source
//! registry into an executable [`StyleDocument`].

use crate::expression::{BoolExpression, Expression, NumericExpression, StringExpression};
use crate::formats::tilejson::TileJson;
use crate::style::{
    BackgroundStyleLayer, CircleStyleLayer, FillExtrusionStyleLayer, FillStyleLayer,
    HeatmapStyleLayer, HillshadeStyleLayer, LightConfig, LineStyleLayer, ModelStyleLayer,
    PrecipitationConfig, RasterParticleStyleLayer, RasterStyleLayer, SkyConfig, StyleDocument,
    StyleError, StyleLayer, StyleLayerMeta, StyleProjection, StyleSource, StyleSourceId,
    StyleSourceKind, SymbolStyleLayer, VectorStyleLayer,
};
use crate::symbols::{
    SymbolAnchor, SymbolIconTextFit, SymbolPlacement, SymbolTextJustify, SymbolTextTransform,
    SymbolWritingMode,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::fmt;

mod compatibility;
mod environment;
mod expressions;
mod ingestion;
mod layer;
mod source;
mod values;

pub use self::compatibility::*;
pub use self::environment::*;
use self::expressions::*;
pub use self::ingestion::*;
pub use self::layer::*;
pub use self::source::*;
use self::values::*;

/// Errors produced while parsing or resolving a JSON style specification.
#[derive(Debug)]
pub enum StyleSpecError {
    /// Failed to parse JSON.
    Json(serde_json::Error),
    /// A style source required by the JSON spec has no runtime binding.
    MissingRuntimeSource(String),
    /// The runtime binding for a source does not match the declared source kind.
    RuntimeSourceKindMismatch {
        /// Source id being resolved.
        source_id: String,
        /// Declared spec kind.
        declared: StyleSourceKind,
        /// Actual bound runtime kind.
        actual: StyleSourceKind,
    },
    /// A layer references a source but omits the `source` field.
    MissingLayerSource(String),
    /// A JSON field had the wrong shape.
    InvalidField {
        /// Layer or source id for diagnostics.
        id: String,
        /// Field name.
        field: &'static str,
        /// Human-readable expectation.
        expected: &'static str,
    },
    /// The runtime style document rejected the resolved document.
    Runtime(StyleError),
}

impl fmt::Display for StyleSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StyleSpecError::Json(err) => write!(f, "style JSON parse error: {err}"),
            StyleSpecError::MissingRuntimeSource(id) => {
                write!(f, "missing runtime source binding for style source `{id}`")
            }
            StyleSpecError::RuntimeSourceKindMismatch {
                source_id,
                declared,
                actual,
            } => write!(
                f,
                "runtime source `{source_id}` kind mismatch: declared `{}`, bound `{}`",
                declared.as_str(),
                actual.as_str()
            ),
            StyleSpecError::MissingLayerSource(id) => {
                write!(f, "style layer `{id}` requires a `source` field")
            }
            StyleSpecError::InvalidField {
                id,
                field,
                expected,
            } => {
                write!(f, "invalid field `{field}` in `{id}`, expected {expected}")
            }
            StyleSpecError::Runtime(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for StyleSpecError {}

impl From<serde_json::Error> for StyleSpecError {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}

impl From<StyleError> for StyleSpecError {
    fn from(value: StyleError) -> Self {
        Self::Runtime(value)
    }
}

/// Declarative JSON style document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StyleSpecDocument {
    /// Style-spec version.
    #[serde(default = "default_style_version")]
    pub version: u8,
    /// Optional human-readable style name.
    #[serde(default)]
    pub name: Option<String>,
    /// Declared source definitions.
    #[serde(default)]
    pub sources: HashMap<StyleSourceId, StyleSpecSource>,
    /// Ordered layer definitions.
    #[serde(default)]
    pub layers: Vec<StyleSpecLayer>,
    /// Optional terrain configuration.
    #[serde(default)]
    pub terrain: Option<StyleSpecTerrain>,
    /// Optional top-level projection configuration.
    #[serde(default)]
    pub projection: Option<StyleSpecProjection>,
    /// Optional top-level lights configuration (Mapbox v3 style spec).
    #[serde(default)]
    pub lights: Option<Vec<StyleSpecLight>>,
    /// Optional top-level sky configuration (Mapbox style spec).
    #[serde(default)]
    pub sky: Option<StyleSpecSky>,
    /// Optional top-level rain precipitation configuration (Mapbox v3).
    #[serde(default)]
    pub rain: Option<StyleSpecPrecipitation>,
    /// Optional top-level snow precipitation configuration (Mapbox v3).
    #[serde(default)]
    pub snow: Option<StyleSpecPrecipitation>,
    /// Optional global transition timing (Mapbox style spec).
    ///
    /// Applies to all paint properties that do not have a per-layer or
    /// per-property transition override.
    #[serde(default)]
    pub transition: Option<StyleSpecTransition>,
    /// Optional glyph PBF URL template.
    #[serde(default)]
    pub glyphs: Option<String>,
    /// Optional sprite URL base.
    #[serde(default)]
    pub sprite: Option<String>,
    /// Optional arbitrary style metadata.
    #[serde(default)]
    pub metadata: HashMap<String, Value>,
    /// Optional initial map center `[longitude, latitude]`.
    #[serde(default)]
    pub center: Option<[f64; 2]>,
    /// Optional initial zoom.
    #[serde(default)]
    pub zoom: Option<f64>,
    /// Optional initial bearing in degrees.
    #[serde(default)]
    pub bearing: Option<f64>,
    /// Optional initial pitch in degrees.
    #[serde(default)]
    pub pitch: Option<f64>,
}

/// Transition timing as declared in a JSON style spec.
///
/// Matches Mapbox GL JS `TransitionSpecification`:
/// ```json
/// { "duration": 300, "delay": 0 }
/// ```
///
/// Both values are in **milliseconds** (they are converted to seconds at
/// resolution time).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct StyleSpecTransition {
    /// Duration in milliseconds. Default: `300`.
    #[serde(default = "default_transition_duration")]
    pub duration: f32,
    /// Delay in milliseconds. Default: `0`.
    #[serde(default)]
    pub delay: f32,
}

fn default_transition_duration() -> f32 {
    300.0
}

impl StyleSpecTransition {
    /// Convert to the runtime [`TransitionSpec`](crate::TransitionSpec) (seconds).
    pub fn to_runtime(&self) -> crate::style::TransitionSpec {
        crate::style::TransitionSpec {
            duration: self.duration / 1000.0,
            delay: self.delay / 1000.0,
        }
    }
}

impl StyleSpecDocument {
    /// Parse a JSON style string.
    pub fn from_json(json: &str) -> Result<Self, StyleSpecError> {
        Ok(serde_json::from_str(json)?)
    }

    /// Resolve the declarative style into a runtime [`StyleDocument`].
    pub fn resolve(&self, registry: &StyleSourceRegistry) -> Result<StyleDocument, StyleSpecError> {
        let mut document = StyleDocument::new();

        for (id, source_spec) in &self.sources {
            let runtime = registry
                .source(id)
                .ok_or_else(|| StyleSpecError::MissingRuntimeSource(id.to_string()))?;
            if runtime.kind() != source_spec.source_type.runtime_kind() {
                return Err(StyleSpecError::RuntimeSourceKindMismatch {
                    source_id: id.to_string(),
                    declared: source_spec.source_type.runtime_kind(),
                    actual: runtime.kind(),
                });
            }
            document.add_source(
                id.clone(),
                source_spec.apply_runtime_options(runtime.clone()),
            )?;
        }

        if let Some(terrain) = &self.terrain {
            document.set_terrain_source(Some(terrain.source.clone()));
        }

        if let Some(projection) = &self.projection {
            document.set_projection(projection.projection_type.runtime_projection());
        }

        if let Some(lights) = &self.lights {
            document.set_lights(Some(resolve_lights(lights)));
        }

        if let Some(sky) = &self.sky {
            document.set_sky(Some(resolve_sky(sky)));
        }

        if let Some(rain) = &self.rain {
            document.set_rain(Some(resolve_precipitation(
                rain,
                crate::style::PrecipitationType::Rain,
            )));
        }

        if let Some(snow) = &self.snow {
            document.set_snow(Some(resolve_precipitation(
                snow,
                crate::style::PrecipitationType::Snow,
            )));
        }

        if let Some(transition) = &self.transition {
            document.set_transition(transition.to_runtime());
        }

        for layer in &self.layers {
            document.add_layer(layer.to_runtime_layer()?)?;
        }

        Ok(document)
    }

    /// Build a production-ingestion preflight report for this style.
    pub fn preflight_ingestion(&self, bindings: &StyleIngestionBindings) -> StyleIngestionReport {
        StyleIngestionReport::for_document(self, bindings)
    }

    /// Resolve the style when all required ingestion bindings are available.
    ///
    /// If bindings are missing, the returned result contains `document: None`
    /// and a report describing the exact missing assets or sources.
    pub fn ingest(
        &self,
        bindings: &StyleIngestionBindings,
    ) -> Result<StyleIngestionResult, StyleSpecError> {
        let report = self.preflight_ingestion(bindings);
        let document = if report.is_runnable() {
            Some(self.resolve(bindings.runtime_sources())?)
        } else {
            None
        };
        Ok(StyleIngestionResult { report, document })
    }
}

fn default_style_version() -> u8 {
    8
}

/// Parse a JSON style string.
pub fn parse_style_json(json: &str) -> Result<StyleSpecDocument, StyleSpecError> {
    StyleSpecDocument::from_json(json)
}

/// Parse and preflight a JSON style string with production ingestion bindings.
pub fn ingest_style_json(
    json: &str,
    bindings: &StyleIngestionBindings,
) -> Result<StyleIngestionResult, StyleSpecError> {
    StyleSpecDocument::from_json(json)?.ingest(bindings)
}

#[cfg(test)]
mod tests;
