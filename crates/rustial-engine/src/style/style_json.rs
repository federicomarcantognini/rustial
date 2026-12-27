//! JSON style-spec parsing and resolution for the style runtime.
//!
//! This module adds a declarative style-document layer closer to MapLibre's
//! `style/style.ts`: JSON source and layer definitions are parsed into a
//! lightweight spec and then resolved through a host-provided runtime source
//! registry into an executable [`StyleDocument`].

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

/// Runtime source registry used while resolving JSON specs.
#[derive(Debug, Clone, Default)]
pub struct StyleSourceRegistry {
    sources: HashMap<StyleSourceId, StyleSource>,
}

impl StyleSourceRegistry {
    /// Create an empty source registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register or replace a runtime source binding.
    pub fn set_source(&mut self, id: impl Into<String>, source: StyleSource) {
        self.sources.insert(id.into(), source);
    }

    /// Look up a bound source.
    pub fn source(&self, id: &str) -> Option<&StyleSource> {
        self.sources.get(id)
    }

    /// Return true when a runtime source binding exists for `id`.
    pub fn contains_source(&self, id: &str) -> bool {
        self.sources.contains_key(id)
    }

    /// Resolve a parsed spec document into a runtime style document.
    pub fn resolve_document(
        &self,
        spec: &StyleSpecDocument,
    ) -> Result<StyleDocument, StyleSpecError> {
        spec.resolve(self)
    }
}

/// Host-provided bindings used to make a parsed style executable.
///
/// The core engine remains framework-agnostic: hosts still provide concrete
/// HTTP clients, decoders, glyph loaders, and sprite image decoders. This
/// catalog records those bindings in one place so Rustial can preflight a
/// style and resolve it without ad-hoc per-source checks at each call site.
#[derive(Debug, Clone, Default)]
pub struct StyleIngestionBindings {
    runtime_sources: StyleSourceRegistry,
    tilejson: HashMap<StyleSourceId, TileJson>,
    glyph_template: Option<String>,
    sprite_json_bound: bool,
    sprite_image_bound: bool,
    camera_state_bound: bool,
}

impl StyleIngestionBindings {
    /// Create an empty ingestion binding catalog.
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind or replace a runtime source.
    pub fn bind_source(mut self, id: impl Into<String>, source: StyleSource) -> Self {
        self.runtime_sources.set_source(id, source);
        self
    }

    /// Bind or replace TileJSON metadata for a style source.
    pub fn bind_tilejson(mut self, source_id: impl Into<String>, tilejson: TileJson) -> Self {
        self.tilejson.insert(source_id.into(), tilejson);
        self
    }

    /// Bind a glyph PBF URL template or host-specific glyph resolver key.
    pub fn bind_glyph_template(mut self, template: impl Into<String>) -> Self {
        self.glyph_template = Some(template.into());
        self
    }

    /// Mark the sprite JSON metadata as loaded and available to the renderer.
    pub fn bind_sprite_json(mut self) -> Self {
        self.sprite_json_bound = true;
        self
    }

    /// Mark the sprite image as decoded and available to the renderer.
    pub fn bind_sprite_image(mut self) -> Self {
        self.sprite_image_bound = true;
        self
    }

    /// Mark top-level camera state as consumed by the host application.
    pub fn bind_camera_state(mut self) -> Self {
        self.camera_state_bound = true;
        self
    }

    /// Access the runtime source registry.
    pub fn runtime_sources(&self) -> &StyleSourceRegistry {
        &self.runtime_sources
    }

    /// Access bound TileJSON metadata for a style source.
    pub fn tilejson(&self, source_id: &str) -> Option<&TileJson> {
        self.tilejson.get(source_id)
    }

    fn has_runtime_source(&self, source_id: &str) -> bool {
        self.runtime_sources.contains_source(source_id)
    }

    fn has_glyph_template(&self) -> bool {
        self.glyph_template.is_some()
    }
}

/// Kind of production asset or source binding required by a style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StyleIngestionRequirementKind {
    /// Runtime source object used by the style runtime.
    RuntimeSource,
    /// TileJSON metadata for a URL-backed tile source.
    TileJson,
    /// Inline tile URL templates from the style source declaration.
    TileTemplate,
    /// GeoJSON data or a host-provided GeoJSON runtime source.
    GeoJsonData,
    /// Glyph PBF URL template or glyph resolver binding.
    GlyphTemplate,
    /// Sprite JSON metadata binding.
    SpriteJson,
    /// Sprite image binding.
    SpriteImage,
    /// Host-consumed camera state binding.
    CameraState,
}

/// Binding status for a production ingestion requirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StyleIngestionRequirementStatus {
    /// The host supplied the required binding.
    Bound,
    /// The style declaration supplies the required value directly.
    ProvidedByStyle,
    /// The requirement is missing and the style is not fully runnable.
    Missing,
}

/// One production-ingestion requirement discovered in a style document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StyleIngestionRequirement {
    /// Requirement kind.
    pub kind: StyleIngestionRequirementKind,
    /// Optional source id or asset id associated with this requirement.
    pub id: Option<String>,
    /// Binding status.
    pub status: StyleIngestionRequirementStatus,
    /// Human-readable detail for diagnostics and release evidence.
    pub detail: String,
}

impl StyleIngestionRequirement {
    fn new(
        kind: StyleIngestionRequirementKind,
        id: Option<String>,
        status: StyleIngestionRequirementStatus,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            id,
            status,
            detail: detail.into(),
        }
    }

    /// Return true when this requirement is missing.
    pub fn is_missing(&self) -> bool {
        self.status == StyleIngestionRequirementStatus::Missing
    }
}

/// Production-ingestion preflight report for a parsed style document.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StyleIngestionReport {
    /// Requirements discovered in deterministic document order.
    pub requirements: Vec<StyleIngestionRequirement>,
}

impl StyleIngestionReport {
    fn for_document(document: &StyleSpecDocument, bindings: &StyleIngestionBindings) -> Self {
        let mut report = Self::default();
        let mut source_ids: Vec<_> = document.sources.keys().cloned().collect();
        source_ids.sort();

        for source_id in source_ids {
            if let Some(source) = document.sources.get(&source_id) {
                report.push_source_requirements(&source_id, source, bindings);
            }
        }

        report.push_asset_requirements(document, bindings);
        report
    }

    /// Return true when the style has all required bindings to resolve.
    pub fn is_runnable(&self) -> bool {
        !self
            .requirements
            .iter()
            .any(StyleIngestionRequirement::is_missing)
    }

    /// Count missing requirements.
    pub fn missing_count(&self) -> usize {
        self.requirements
            .iter()
            .filter(|requirement| requirement.is_missing())
            .count()
    }

    /// Iterate over missing requirements.
    pub fn missing_requirements(&self) -> impl Iterator<Item = &StyleIngestionRequirement> {
        self.requirements
            .iter()
            .filter(|requirement| requirement.is_missing())
    }

    fn push_source_requirements(
        &mut self,
        source_id: &str,
        source: &StyleSpecSource,
        bindings: &StyleIngestionBindings,
    ) {
        let runtime_status = if bindings.has_runtime_source(source_id) {
            StyleIngestionRequirementStatus::Bound
        } else {
            StyleIngestionRequirementStatus::Missing
        };
        self.requirements.push(StyleIngestionRequirement::new(
            StyleIngestionRequirementKind::RuntimeSource,
            Some(source_id.to_owned()),
            runtime_status,
            format!(
                "runtime `{}` source binding",
                source.source_type.runtime_kind().as_str()
            ),
        ));

        match source.source_type {
            StyleSpecSourceType::Raster
            | StyleSpecSourceType::RasterDem
            | StyleSpecSourceType::Vector
            | StyleSpecSourceType::RasterArray => {
                self.push_tile_requirements(source_id, source, bindings);
            }
            StyleSpecSourceType::GeoJson => {
                self.push_geojson_requirement(source_id, source, bindings);
            }
            StyleSpecSourceType::Image
            | StyleSpecSourceType::Video
            | StyleSpecSourceType::Canvas
            | StyleSpecSourceType::Model => {}
        }
    }

    fn push_tile_requirements(
        &mut self,
        source_id: &str,
        source: &StyleSpecSource,
        bindings: &StyleIngestionBindings,
    ) {
        if !source.tiles.is_empty() {
            self.requirements.push(StyleIngestionRequirement::new(
                StyleIngestionRequirementKind::TileTemplate,
                Some(source_id.to_owned()),
                StyleIngestionRequirementStatus::ProvidedByStyle,
                "inline tile URL templates are present",
            ));
            return;
        }

        if bindings.tilejson(source_id).is_some() {
            self.requirements.push(StyleIngestionRequirement::new(
                StyleIngestionRequirementKind::TileJson,
                Some(source_id.to_owned()),
                StyleIngestionRequirementStatus::Bound,
                "TileJSON metadata is bound for URL-backed source",
            ));
            return;
        }

        if source.url.is_some() {
            self.requirements.push(StyleIngestionRequirement::new(
                StyleIngestionRequirementKind::TileJson,
                Some(source_id.to_owned()),
                StyleIngestionRequirementStatus::Missing,
                "URL-backed source needs TileJSON metadata before runtime binding is production self-service",
            ));
        }
    }

    fn push_geojson_requirement(
        &mut self,
        source_id: &str,
        source: &StyleSpecSource,
        bindings: &StyleIngestionBindings,
    ) {
        let (status, detail) = if source.data.is_some() {
            (
                StyleIngestionRequirementStatus::ProvidedByStyle,
                "inline GeoJSON data is present",
            )
        } else if bindings.has_runtime_source(source_id) {
            (
                StyleIngestionRequirementStatus::Bound,
                "host-provided GeoJSON runtime source is bound",
            )
        } else {
            (
                StyleIngestionRequirementStatus::Missing,
                "GeoJSON source needs inline data or a host-provided runtime source",
            )
        };

        self.requirements.push(StyleIngestionRequirement::new(
            StyleIngestionRequirementKind::GeoJsonData,
            Some(source_id.to_owned()),
            status,
            detail,
        ));
    }

    fn push_asset_requirements(
        &mut self,
        document: &StyleSpecDocument,
        bindings: &StyleIngestionBindings,
    ) {
        if document.requires_glyphs() {
            let status = if bindings.has_glyph_template() || document.glyphs.is_some() {
                StyleIngestionRequirementStatus::Bound
            } else {
                StyleIngestionRequirementStatus::Missing
            };
            self.requirements.push(StyleIngestionRequirement::new(
                StyleIngestionRequirementKind::GlyphTemplate,
                None,
                status,
                "symbol text requires a glyph PBF template or resolver binding",
            ));
        }

        if document.requires_sprites() {
            self.requirements.push(StyleIngestionRequirement::new(
                StyleIngestionRequirementKind::SpriteJson,
                None,
                if bindings.sprite_json_bound {
                    StyleIngestionRequirementStatus::Bound
                } else {
                    StyleIngestionRequirementStatus::Missing
                },
                "symbol icons require loaded sprite JSON metadata",
            ));
            self.requirements.push(StyleIngestionRequirement::new(
                StyleIngestionRequirementKind::SpriteImage,
                None,
                if bindings.sprite_image_bound {
                    StyleIngestionRequirementStatus::Bound
                } else {
                    StyleIngestionRequirementStatus::Missing
                },
                "symbol icons require a decoded sprite image",
            ));
        }

        if document.has_camera_state() {
            self.requirements.push(StyleIngestionRequirement::new(
                StyleIngestionRequirementKind::CameraState,
                None,
                if bindings.camera_state_bound {
                    StyleIngestionRequirementStatus::Bound
                } else {
                    StyleIngestionRequirementStatus::Missing
                },
                "top-level center/zoom/bearing/pitch must be consumed by the host camera",
            ));
        }
    }
}

/// Result of production-style ingestion.
#[derive(Debug)]
pub struct StyleIngestionResult {
    /// Preflight report describing all required bindings.
    pub report: StyleIngestionReport,
    /// Resolved runtime style document when `report.is_runnable()` is true.
    pub document: Option<StyleDocument>,
}

/// Top-level terrain entry in a JSON style spec.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StyleSpecTerrain {
    /// Source id referenced by the terrain configuration.
    pub source: StyleSourceId,
}

/// Top-level projection entry in a JSON style spec.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StyleSpecProjection {
    /// Projection type.
    #[serde(rename = "type")]
    pub projection_type: StyleSpecProjectionType,
}

/// Projection kinds accepted by the current JSON style spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StyleSpecProjectionType {
    /// Web Mercator projection.
    #[serde(rename = "mercator")]
    Mercator,
    /// Equirectangular planar projection.
    #[serde(rename = "equirectangular")]
    Equirectangular,
    /// Globe / geocentric projection.
    #[serde(rename = "globe")]
    Globe,
    /// Near-sided vertical perspective projection.
    #[serde(rename = "vertical-perspective")]
    VerticalPerspective,
}

impl StyleSpecProjectionType {
    fn runtime_projection(self) -> StyleProjection {
        match self {
            StyleSpecProjectionType::Mercator => StyleProjection::Mercator,
            StyleSpecProjectionType::Equirectangular => StyleProjection::Equirectangular,
            StyleSpecProjectionType::Globe => StyleProjection::Globe,
            StyleSpecProjectionType::VerticalPerspective => StyleProjection::VerticalPerspective,
        }
    }
}

// ---------------------------------------------------------------------------
// Lights spec
// ---------------------------------------------------------------------------

/// A single light entry in the style-spec `"lights"` array.
///
/// Follows the Mapbox GL JS v3 convention:
/// ```json
/// "lights": [
///   { "type": "ambient", "properties": { "color": "white", "intensity": 0.5 } },
///   { "type": "directional", "properties": { "direction": [210, 45], "color": "white", "intensity": 0.5 } }
/// ]
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StyleSpecLight {
    /// Light type: `"ambient"`, `"directional"`, or `"flat"`.
    #[serde(rename = "type")]
    pub light_type: StyleSpecLightType,
    /// Light properties (optional; missing fields use defaults).
    #[serde(default)]
    pub properties: StyleSpecLightProperties,
}

/// Light type discriminant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StyleSpecLightType {
    /// Ambient hemisphere light.
    #[serde(rename = "ambient")]
    Ambient,
    /// Directional / sun light.
    #[serde(rename = "directional")]
    Directional,
    /// Flat / unlit mode.
    #[serde(rename = "flat")]
    Flat,
}

/// Unioned property bag for all light types.
///
/// Fields that do not apply to a given light type are silently ignored.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StyleSpecLightProperties {
    /// Light colour as a CSS colour string (e.g. `"white"`, `"#ff8800"`).
    ///
    /// Currently only `"white"` and `"#rrggbb"` hex are parsed.
    /// Unrecognised values fall back to white.
    #[serde(default)]
    pub color: Option<String>,
    /// Intensity multiplier.
    #[serde(default)]
    pub intensity: Option<f32>,
    /// `[azimuth_deg, altitude_deg]` for directional lights.
    #[serde(default)]
    pub direction: Option<[f32; 2]>,
    /// Whether the directional light casts shadows.
    #[serde(default, rename = "cast-shadows")]
    pub cast_shadows: Option<bool>,
}

/// Resolve a `"lights"` array from the JSON style spec into a
/// [`LightConfig`].
fn resolve_lights(lights: &[StyleSpecLight]) -> LightConfig {
    use crate::style::{AmbientLight, DirectionalLight, LightingMode};

    let mut config = LightConfig::default();
    let mut has_primary_directional = false;

    for light in lights {
        let color = light
            .properties
            .color
            .as_deref()
            .map(parse_light_color)
            .unwrap_or([1.0, 1.0, 1.0]);

        match light.light_type {
            StyleSpecLightType::Ambient => {
                config.ambient = AmbientLight {
                    color,
                    intensity: light.properties.intensity.unwrap_or(0.5),
                };
            }
            StyleSpecLightType::Directional => {
                let directional = DirectionalLight {
                    direction: light.properties.direction.unwrap_or([210.0, 45.0]),
                    color,
                    intensity: light.properties.intensity.unwrap_or(0.5),
                    cast_shadows: light.properties.cast_shadows.unwrap_or(false),
                };
                if has_primary_directional {
                    config.fills.push(directional);
                } else {
                    config.directional = directional;
                    has_primary_directional = true;
                }
            }
            StyleSpecLightType::Flat => {
                config.mode = LightingMode::Flat;
            }
        }
    }

    config
}

/// Parse a CSS-style colour string into linear RGB [0, 1].
///
/// Supports `"white"`, `"black"`, and `"#rrggbb"` hex notation.
/// Unknown values fall back to white.
fn parse_light_color(s: &str) -> [f32; 3] {
    match s.trim().to_lowercase().as_str() {
        "white" => [1.0, 1.0, 1.0],
        "black" => [0.0, 0.0, 0.0],
        hex if hex.starts_with('#') && hex.len() == 7 => {
            let r = u8::from_str_radix(&hex[1..3], 16).unwrap_or(255);
            let g = u8::from_str_radix(&hex[3..5], 16).unwrap_or(255);
            let b = u8::from_str_radix(&hex[5..7], 16).unwrap_or(255);
            // sRGB → linear (approximate).
            [
                (r as f32 / 255.0).powf(2.2),
                (g as f32 / 255.0).powf(2.2),
                (b as f32 / 255.0).powf(2.2),
            ]
        }
        _ => [1.0, 1.0, 1.0],
    }
}

// ---------------------------------------------------------------------------
// Sky spec
// ---------------------------------------------------------------------------

/// Top-level `"sky"` configuration in the style-spec.
///
/// Follows the Mapbox GL JS v3 convention:
/// ```json
/// "sky": {
///   "sky-type": "atmosphere",
///   "sky-atmosphere-sun": [210, 45],
///   "sky-atmosphere-sun-intensity": 10,
///   "sky-atmosphere-color": "white",
///   "sky-atmosphere-halo-color": "white",
///   "sky-opacity": 1.0
/// }
/// ```
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StyleSpecSky {
    /// `"atmosphere"` or `"gradient"`.  Default: `"atmosphere"`.
    #[serde(default, rename = "sky-type")]
    pub sky_type: Option<String>,
    /// Sun position as `[azimuth_deg, altitude_deg]`.
    #[serde(default, rename = "sky-atmosphere-sun")]
    pub sun_position: Option<[f32; 2]>,
    /// Sun brightness multiplier (0–100).
    #[serde(default, rename = "sky-atmosphere-sun-intensity")]
    pub sun_intensity: Option<f32>,
    /// Tint for Rayleigh scattering (CSS colour string).
    #[serde(default, rename = "sky-atmosphere-color")]
    pub atmosphere_color: Option<String>,
    /// Tint for Mie scattering / halo (CSS colour string).
    #[serde(default, rename = "sky-atmosphere-halo-color")]
    pub halo_color: Option<String>,
    /// Overall sky opacity (0–1).
    #[serde(default, rename = "sky-opacity")]
    pub opacity: Option<f32>,
}

/// Resolve a `"sky"` JSON object into a [`SkyConfig`].
fn resolve_sky(spec: &StyleSpecSky) -> SkyConfig {
    use crate::style::{SkyConfig, SkyType};

    let sky_type = match spec.sky_type.as_deref() {
        Some("gradient") => SkyType::Gradient,
        _ => SkyType::Atmosphere,
    };

    SkyConfig {
        sky_type,
        sun_position: spec.sun_position,
        sun_intensity: spec.sun_intensity.unwrap_or(10.0),
        atmosphere_color: spec
            .atmosphere_color
            .as_deref()
            .map(parse_light_color)
            .unwrap_or([1.0, 1.0, 1.0]),
        halo_color: spec
            .halo_color
            .as_deref()
            .map(parse_light_color)
            .unwrap_or([1.0, 1.0, 1.0]),
        opacity: spec.opacity.unwrap_or(1.0),
    }
}

/// Precipitation configuration as it appears in a JSON style spec.
///
/// Used for both `"rain"` and `"snow"` top-level keys. The `kind` field
/// distinguishes between rain and snow; when omitted the surrounding key
/// determines the mode (resolved at style-load time).
///
/// ```json
/// {
///   "density": 1.0,
///   "intensity": 0.5,
///   "color": "#ffffff",
///   "direction": [0.0, 80.0],
///   "vignette": 0.3,
///   "vignette-color": "#464646"
/// }
/// ```
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StyleSpecPrecipitation {
    /// Overall density (0–1).
    #[serde(default)]
    pub density: Option<f32>,
    /// Intensity / speed multiplier (0–1).
    #[serde(default)]
    pub intensity: Option<f32>,
    /// Particle tint as CSS colour string.
    #[serde(default)]
    pub color: Option<String>,
    /// Fall direction as `[azimuth_deg, polar_deg]`.
    #[serde(default)]
    pub direction: Option<[f32; 2]>,
    /// Vignette overlay opacity (0–1).
    #[serde(default)]
    pub vignette: Option<f32>,
    /// Vignette colour as CSS colour string.
    #[serde(default, rename = "vignette-color")]
    pub vignette_color: Option<String>,
    /// Center-thinning factor (0–1).
    #[serde(default, rename = "center-thinning")]
    pub center_thinning: Option<f32>,
    /// Particle size override `[width, height]`.
    #[serde(default, rename = "particle-size")]
    pub particle_size: Option<[f32; 2]>,
}

/// Resolve a JSON precipitation spec into a [`PrecipitationConfig`].
fn resolve_precipitation(
    spec: &StyleSpecPrecipitation,
    kind: crate::style::PrecipitationType,
) -> PrecipitationConfig {
    let mut cfg = match kind {
        crate::style::PrecipitationType::Rain => PrecipitationConfig::rain(),
        crate::style::PrecipitationType::Snow => PrecipitationConfig::snow(),
    };
    if let Some(d) = spec.density {
        cfg.density = d;
    }
    if let Some(i) = spec.intensity {
        cfg.intensity = i;
    }
    if let Some(ref c) = spec.color {
        let rgb = parse_light_color(c);
        cfg.color = [rgb[0], rgb[1], rgb[2], 1.0];
    }
    if let Some(dir) = spec.direction {
        cfg.direction = dir;
    }
    if let Some(v) = spec.vignette {
        cfg.vignette = v;
    }
    if let Some(ref vc) = spec.vignette_color {
        let rgb = parse_light_color(vc);
        cfg.vignette_color = [rgb[0], rgb[1], rgb[2], 1.0];
    }
    if let Some(ct) = spec.center_thinning {
        cfg.center_thinning = ct;
    }
    if let Some(ps) = spec.particle_size {
        cfg.particle_size = ps;
    }
    cfg
}

/// Source kinds accepted by the JSON style spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StyleSpecSourceType {
    /// Raster tile source.
    #[serde(rename = "raster")]
    Raster,
    /// Raster DEM / terrain source.
    #[serde(rename = "raster-dem")]
    RasterDem,
    /// GeoJSON source.
    #[serde(rename = "geojson")]
    GeoJson,
    /// Vector-tile-like source.
    #[serde(rename = "vector")]
    Vector,
    /// Image source.
    #[serde(rename = "image")]
    Image,
    /// Video source.
    #[serde(rename = "video")]
    Video,
    /// Canvas source.
    #[serde(rename = "canvas")]
    Canvas,
    /// Model source.
    #[serde(rename = "model")]
    Model,
    /// Raster-array source for multi-band flow data.
    #[serde(rename = "raster-array")]
    RasterArray,
}

impl StyleSpecSourceType {
    fn runtime_kind(self) -> StyleSourceKind {
        match self {
            StyleSpecSourceType::Raster => StyleSourceKind::Raster,
            StyleSpecSourceType::RasterDem => StyleSourceKind::Terrain,
            StyleSpecSourceType::GeoJson => StyleSourceKind::GeoJson,
            StyleSpecSourceType::Vector => StyleSourceKind::VectorTile,
            StyleSpecSourceType::Image => StyleSourceKind::Image,
            StyleSpecSourceType::Video => StyleSourceKind::Video,
            StyleSpecSourceType::Canvas => StyleSourceKind::Canvas,
            StyleSpecSourceType::Model => StyleSourceKind::Model,
            StyleSpecSourceType::RasterArray => StyleSourceKind::RasterArray,
        }
    }
}

/// Declarative source entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StyleSpecSource {
    /// Source type.
    #[serde(rename = "type")]
    pub source_type: StyleSpecSourceType,
    /// Optional URL.
    #[serde(default)]
    pub url: Option<String>,
    /// Optional tile URL templates.
    #[serde(default)]
    pub tiles: Vec<String>,
    /// Optional arbitrary metadata.
    #[serde(default)]
    pub metadata: HashMap<String, Value>,
    /// Optional inline data payload, typically GeoJSON.
    #[serde(default)]
    pub data: Option<Value>,
    /// Optional attribution string.
    #[serde(default)]
    pub attribution: Option<String>,
    /// Optional source tile size in pixels.
    #[serde(default, rename = "tileSize")]
    pub tile_size: Option<u16>,
    /// Optional minimum source zoom.
    #[serde(default)]
    pub minzoom: Option<f32>,
    /// Optional maximum source zoom.
    #[serde(default)]
    pub maxzoom: Option<f32>,
    /// Optional geographic source bounds `[west, south, east, north]`.
    #[serde(default)]
    pub bounds: Option<[f64; 4]>,
    /// Optional tile scheme such as `xyz` or `tms`.
    #[serde(default)]
    pub scheme: Option<String>,
    /// Optional georeferenced image/video/canvas coordinates.
    #[serde(default)]
    pub coordinates: Vec<[f64; 2]>,
    /// Whether GeoJSON point clustering is enabled.
    #[serde(default)]
    pub cluster: Option<bool>,
    /// Maximum zoom level at which GeoJSON clusters are generated.
    #[serde(default, rename = "clusterMaxZoom")]
    pub cluster_max_zoom: Option<u8>,
    /// Clustering radius in screen pixels.
    #[serde(default, rename = "clusterRadius")]
    pub cluster_radius: Option<f64>,
    /// Minimum point count required to form a cluster.
    #[serde(default, rename = "clusterMinPoints")]
    pub cluster_min_points: Option<usize>,
    /// Promote a feature property to the stable feature id.
    #[serde(default, rename = "promoteId")]
    pub promote_id: Option<Value>,
    /// Generate stable sequential feature ids when no id exists.
    #[serde(default, rename = "generateId")]
    pub generate_id: Option<bool>,
    /// Whether line metrics are required for line-gradient semantics.
    #[serde(default, rename = "lineMetrics")]
    pub line_metrics: Option<bool>,
    /// GeoJSON/vector tile buffer size in tile units.
    #[serde(default)]
    pub buffer: Option<f64>,
    /// GeoJSON simplification tolerance.
    #[serde(default)]
    pub tolerance: Option<f64>,
    /// Volatile cache hint.
    #[serde(default)]
    pub volatile: Option<bool>,
}

impl StyleSpecSource {
    /// Resolve inline tile metadata and fetched TileJSON for host source
    /// construction. Explicit style options override fetched metadata, matching
    /// MapLibre's `loadTileJson`; attribution HTML is retained verbatim.
    ///
    /// This does not fetch `url` or construct a runtime source. The host owns
    /// those operations. Only tiled source types are accepted.
    pub fn tilejson_metadata(
        &self,
        fetched: Option<&TileJson>,
    ) -> Result<TileJson, crate::TileJsonError> {
        use crate::{TileJsonError, TileScheme};
        if !matches!(
            self.source_type,
            StyleSpecSourceType::Raster
                | StyleSpecSourceType::RasterDem
                | StyleSpecSourceType::Vector
                | StyleSpecSourceType::RasterArray
        ) {
            return Err(TileJsonError::InvalidField {
                field: "type",
                reason: "expected a tiled source".into(),
            });
        }

        let mut metadata = fetched.cloned().unwrap_or_default();
        if !self.tiles.is_empty() {
            metadata.tiles.clone_from(&self.tiles);
        }
        if let Some(attribution) = &self.attribution {
            metadata.attribution = Some(attribution.clone());
        }
        for (field, value, destination) in [
            ("minzoom", self.minzoom, &mut metadata.min_zoom),
            ("maxzoom", self.maxzoom, &mut metadata.max_zoom),
        ] {
            if let Some(value) = value {
                if !value.is_finite() || !(0.0..=30.0).contains(&value) || value.fract() != 0.0 {
                    return Err(TileJsonError::InvalidField {
                        field,
                        reason: "expected an integer zoom in 0..=30".into(),
                    });
                }
                *destination = value as u8;
            }
        }
        if let Some(bounds) = self.bounds {
            metadata.bounds = Some(bounds);
        }
        if let Some(scheme) = &self.scheme {
            metadata.scheme = match scheme.as_str() {
                "xyz" => TileScheme::Xyz,
                "tms" => TileScheme::Tms,
                _ => {
                    return Err(TileJsonError::InvalidField {
                        field: "scheme",
                        reason: "expected xyz or tms".into(),
                    })
                }
            };
        }
        if metadata.tiles.is_empty() {
            return Err(TileJsonError::MissingField("tiles"));
        }
        if metadata.min_zoom > metadata.max_zoom {
            return Err(TileJsonError::InvalidField {
                field: "maxzoom",
                reason: "maxzoom must be >= minzoom".into(),
            });
        }
        Ok(metadata)
    }

    fn apply_runtime_options(&self, mut source: StyleSource) -> StyleSource {
        match &mut source {
            StyleSource::Raster(raster) => {
                apply_tile_selection_options(&mut raster.selection, self);
            }
            StyleSource::VectorTile(vector) => {
                apply_tile_selection_options(&mut vector.selection, self);
            }
            StyleSource::Image(image) => {
                apply_tile_selection_options(&mut image.selection, self);
            }
            StyleSource::GeoJson(geojson) => {
                if self.cluster.unwrap_or(false) && !geojson.is_clustered() {
                    let mut options = crate::cluster::ClusterOptions::default();
                    if let Some(max_zoom) = self.cluster_max_zoom {
                        options.max_zoom = max_zoom;
                    }
                    if let Some(radius) = self.cluster_radius {
                        options.radius = radius;
                    }
                    if let Some(min_points) = self.cluster_min_points {
                        options.min_points = min_points.max(1);
                    }
                    *geojson = geojson.clone().with_clustering(options);
                }
            }
            StyleSource::Terrain(_)
            | StyleSource::Video(_)
            | StyleSource::Canvas(_)
            | StyleSource::Model(_)
            | StyleSource::RasterArray(_) => {}
        }
        source
    }
}

#[cfg(test)]
mod attribution_metadata_tests {
    use super::*;

    #[test]
    fn explicit_style_metadata_overrides_tilejson_and_reaches_raster_config() {
        let source: StyleSpecSource = serde_json::from_value(serde_json::json!({
            "type": "raster",
            "url": "https://example.org/tiles.json",
            "tiles": ["https://override.example/{z}/{x}/{y}.png"],
            "attribution": "<a href=\"https://override.example\">Override</a>",
            "minzoom": 3, "maxzoom": 17, "scheme": "tms"
        }))
        .unwrap();
        let fetched = TileJson {
            tiles: vec!["https://old.example/{z}/{x}/{y}".into()],
            attribution: Some("Old credits".into()),
            max_zoom: 6,
            ..Default::default()
        };
        let resolved = source.tilejson_metadata(Some(&fetched)).unwrap();
        let config =
            crate::PooledRasterTileSourceConfig::from_style_source(&source, Some(&fetched))
                .unwrap();
        assert_eq!(config.attribution, resolved.attribution);
        assert_eq!(config.attribution, source.attribution);
        assert_eq!((config.source_min_zoom, config.source_max_zoom), (3, 17));
        assert_eq!(
            config.url_template,
            "https://override.example/{z}/{x}/{-y}.png"
        );
        assert_eq!(fetched.max_zoom, 6);
    }

    #[test]
    fn absent_style_attribution_inherits_tilejson_but_explicit_empty_clears() {
        let mut source: StyleSpecSource = serde_json::from_value(serde_json::json!({
            "type": "raster", "url": "https://example.org/tiles.json"
        }))
        .unwrap();
        let mut fetched = TileJson::with_tiles(vec!["https://example.org/{z}/{x}/{y}".into()]);
        fetched.attribution = Some("Provider".into());
        assert_eq!(
            source
                .tilejson_metadata(Some(&fetched))
                .unwrap()
                .attribution,
            fetched.attribution
        );
        source.attribution = Some(String::new());
        assert_eq!(
            source
                .tilejson_metadata(Some(&fetched))
                .unwrap()
                .attribution,
            Some(String::new())
        );
    }

    #[test]
    fn metadata_conversion_rejects_unresolved_or_invalid_sources() {
        let mut source: StyleSpecSource = serde_json::from_value(serde_json::json!({
            "type": "raster", "url": "https://example.org/tiles.json"
        }))
        .unwrap();
        assert!(source.tilejson_metadata(None).is_err());
        source.tiles = vec!["https://example.org/{z}/{x}/{y}".into()];
        source.minzoom = Some(3.5);
        assert!(source.tilejson_metadata(None).is_err());
        source.minzoom = Some(0.0);
        source.scheme = Some("invalid".into());
        assert!(source.tilejson_metadata(None).is_err());
    }
}

fn apply_tile_selection_options(
    selection: &mut crate::tiles::tile_manager::TileSelectionConfig,
    source: &StyleSpecSource,
) {
    if let Some(minzoom) = source.minzoom {
        selection.source_min_zoom = minzoom.floor().clamp(0.0, 22.0) as u8;
    }
    if let Some(maxzoom) = source.maxzoom {
        selection.source_max_zoom = maxzoom.ceil().clamp(0.0, 22.0) as u8;
    }
    if selection.source_min_zoom > selection.source_max_zoom {
        std::mem::swap(
            &mut selection.source_min_zoom,
            &mut selection.source_max_zoom,
        );
    }
}

/// Layer kinds accepted by the JSON style spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StyleSpecLayerType {
    #[serde(rename = "background")]
    /// Background style layer entry.
    Background,
    #[serde(rename = "hillshade")]
    /// Hillshade style layer entry.
    Hillshade,
    #[serde(rename = "raster")]
    /// Raster style layer entry.
    Raster,
    #[serde(rename = "vector")]
    /// Generic vector style layer entry.
    Vector,
    #[serde(rename = "fill")]
    /// Fill style layer entry.
    Fill,
    #[serde(rename = "line")]
    /// Line style layer entry.
    Line,
    #[serde(rename = "circle")]
    /// Circle style layer entry.
    Circle,
    #[serde(rename = "heatmap")]
    /// Heatmap style layer entry.
    Heatmap,
    #[serde(rename = "fill-extrusion")]
    /// Fill-extrusion style layer entry.
    FillExtrusion,
    #[serde(rename = "symbol")]
    /// Symbol style layer entry.
    Symbol,
    #[serde(rename = "model")]
    /// Model style layer entry.
    Model,
    #[serde(rename = "raster-particle")]
    /// Raster-particle flow visualization layer.
    RasterParticle,
}

/// Declarative layer entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StyleSpecLayer {
    /// Style layer id.
    pub id: String,
    /// Layer type.
    #[serde(rename = "type")]
    pub layer_type: StyleSpecLayerType,
    /// Optional source id.
    #[serde(default)]
    pub source: Option<StyleSourceId>,
    /// Optional source-layer id for vector-tile-like sources.
    #[serde(default, rename = "source-layer")]
    pub source_layer: Option<String>,
    /// Optional minimum zoom.
    #[serde(default)]
    pub minzoom: Option<f32>,
    /// Optional maximum zoom.
    #[serde(default)]
    pub maxzoom: Option<f32>,
    /// Optional slot name (`bottom` / `middle` / `top`) for Standard-style composability.
    #[serde(default)]
    pub slot: Option<String>,
    /// Layout properties.
    #[serde(default)]
    pub layout: Map<String, Value>,
    /// Paint properties.
    #[serde(default)]
    pub paint: Map<String, Value>,
    /// Optional MapLibre/Mapbox feature filter.
    #[serde(default)]
    pub filter: Option<Value>,
}

impl StyleSpecLayer {
    fn to_runtime_layer(&self) -> Result<StyleLayer, StyleSpecError> {
        let meta = self.meta()?;
        let layer = match self.layer_type {
            StyleSpecLayerType::Background => {
                let mut layer = BackgroundStyleLayer::new(
                    self.id.clone(),
                    paint_color(&self.paint, "background-color")?
                        .unwrap_or_else(|| [0.0, 0.0, 0.0, 1.0].into()),
                );
                layer.meta = meta;
                StyleLayer::Background(layer)
            }
            StyleSpecLayerType::Hillshade => {
                let mut layer = HillshadeStyleLayer::new(self.id.clone());
                layer.meta = meta;
                if let Some(value) = paint_color(&self.paint, "hillshade-highlight-color")? {
                    layer.highlight_color = value;
                }
                if let Some(value) = paint_color(&self.paint, "hillshade-shadow-color")? {
                    layer.shadow_color = value;
                }
                if let Some(value) = paint_color(&self.paint, "hillshade-accent-color")? {
                    layer.accent_color = value;
                }
                if let Some(value) = paint_f32(&self.paint, "hillshade-illumination-direction")? {
                    layer.illumination_direction_deg = value;
                }
                if let Some(value) = paint_f32(&self.paint, "hillshade-illumination-altitude")? {
                    layer.illumination_altitude_deg = value;
                }
                if let Some(value) = paint_f32(&self.paint, "hillshade-exaggeration")? {
                    layer.exaggeration = value;
                }
                StyleLayer::Hillshade(layer)
            }
            StyleSpecLayerType::Raster => {
                let source = self.required_source()?;
                let mut layer = RasterStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                StyleLayer::Raster(layer)
            }
            StyleSpecLayerType::Vector => {
                let source = self.required_source()?;
                let mut layer = VectorStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                layer.source_layer = self.source_layer.clone();
                if let Some(value) = paint_color(&self.paint, "fill-color")? {
                    layer.fill_color = value;
                }
                if let Some(value) = paint_color(&self.paint, "line-color")? {
                    layer.stroke_color = value;
                }
                if let Some(value) = paint_f32(&self.paint, "line-width")? {
                    layer.stroke_width = value;
                }
                StyleLayer::Vector(layer)
            }
            StyleSpecLayerType::Fill => {
                let source = self.required_source()?;
                let mut layer = FillStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                layer.source_layer = self.source_layer.clone();
                if let Some(value) = paint_color(&self.paint, "fill-color")? {
                    layer.fill_color = value;
                }
                if let Some(value) = paint_color(&self.paint, "fill-outline-color")? {
                    layer.outline_color = value;
                }
                if let Some(value) = paint_f32(&self.paint, "fill-outline-width")? {
                    layer.outline_width = value;
                }
                StyleLayer::Fill(layer)
            }
            StyleSpecLayerType::Line => {
                let source = self.required_source()?;
                let mut layer = LineStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                layer.source_layer = self.source_layer.clone();
                if let Some(value) = paint_color(&self.paint, "line-color")? {
                    layer.color = value;
                }
                if let Some(value) = paint_f32(&self.paint, "line-width")? {
                    layer.width = value;
                }
                StyleLayer::Line(layer)
            }
            StyleSpecLayerType::Circle => {
                let source = self.required_source()?;
                let mut layer = CircleStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                layer.source_layer = self.source_layer.clone();
                if let Some(value) = paint_color(&self.paint, "circle-color")? {
                    layer.color = value;
                }
                if let Some(value) = paint_f32(&self.paint, "circle-radius")? {
                    layer.radius = value;
                }
                if let Some(value) = paint_color(&self.paint, "circle-stroke-color")? {
                    layer.stroke_color = value;
                }
                if let Some(value) = paint_f32(&self.paint, "circle-stroke-width")? {
                    layer.stroke_width = value;
                }
                StyleLayer::Circle(layer)
            }
            StyleSpecLayerType::Heatmap => {
                let source = self.required_source()?;
                let mut layer = HeatmapStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                layer.source_layer = self.source_layer.clone();
                if let Some(value) = paint_color(&self.paint, "heatmap-color")? {
                    layer.color = value;
                }
                if let Some(value) = paint_f32(&self.paint, "heatmap-radius")? {
                    layer.radius = value;
                }
                if let Some(value) = paint_f32(&self.paint, "heatmap-intensity")? {
                    layer.intensity = value;
                }
                StyleLayer::Heatmap(layer)
            }
            StyleSpecLayerType::FillExtrusion => {
                let source = self.required_source()?;
                let mut layer = FillExtrusionStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                layer.source_layer = self.source_layer.clone();
                if let Some(value) = paint_color(&self.paint, "fill-extrusion-color")? {
                    layer.color = value;
                }
                if let Some(value) = paint_f32(&self.paint, "fill-extrusion-base")? {
                    layer.base = value;
                }
                if let Some(value) = paint_f32(&self.paint, "fill-extrusion-height")? {
                    layer.height = value;
                }
                StyleLayer::FillExtrusion(layer)
            }
            StyleSpecLayerType::Symbol => {
                let source = self.required_source()?;
                let mut layer = SymbolStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                layer.source_layer = self.source_layer.clone();
                if let Some(value) = paint_color(&self.paint, "text-color")?
                    .or_else(|| paint_color(&self.paint, "icon-color").ok().flatten())
                {
                    layer.color = value;
                }
                if let Some(value) = paint_color(&self.paint, "text-halo-color")? {
                    layer.halo_color = value;
                }
                if let Some(value) = paint_f32(&self.layout, "text-size")?
                    .or_else(|| paint_f32(&self.layout, "icon-size").ok().flatten())
                {
                    layer.size = value;
                }
                if let Some(value) = string_value(self.layout.get("text-field"))? {
                    layer.text_field = Some(value);
                }
                if let Some(value) = string_value(self.layout.get("icon-image"))? {
                    layer.icon_image = Some(value);
                }
                if let Some(value) = string_value(self.layout.get("text-font"))
                    .or_else(|_| first_string_from_array(self.layout.get("text-font")))?
                {
                    layer.font_stack = value;
                }
                if let Some(value) = paint_f32(&self.layout, "text-padding")? {
                    layer.padding = value;
                }
                if let Some(value) = bool_value(self.layout.get("text-allow-overlap"))? {
                    layer.text_allow_overlap = Some(value);
                }
                if let Some(value) = bool_value(self.layout.get("icon-allow-overlap"))? {
                    layer.icon_allow_overlap = Some(value);
                }
                if let Some(value) = bool_value(self.layout.get("text-optional"))? {
                    layer.text_optional = Some(value);
                }
                if let Some(value) = bool_value(self.layout.get("icon-optional"))? {
                    layer.icon_optional = Some(value);
                }
                if let Some(value) = bool_value(self.layout.get("text-ignore-placement"))? {
                    layer.text_ignore_placement = Some(value);
                }
                if let Some(value) = bool_value(self.layout.get("icon-ignore-placement"))? {
                    layer.icon_ignore_placement = Some(value);
                }
                if let Some(value) = paint_f32(&self.layout, "text-radial-offset")? {
                    layer.radial_offset = Some(value);
                }
                if let Some(value) =
                    symbol_anchor_offset_array(self.layout.get("text-variable-anchor-offset"))?
                {
                    layer.variable_anchor_offsets = Some(value);
                }
                if let Some(value) = symbol_anchor(self.layout.get("text-anchor"))? {
                    layer.anchor = value;
                }
                if let Some(value) = symbol_text_justify(self.layout.get("text-justify"))? {
                    layer.justify = value;
                }
                if let Some(value) = symbol_text_transform(self.layout.get("text-transform"))? {
                    layer.transform = value;
                }
                if let Some(value) = paint_f32(&self.layout, "text-max-width")? {
                    layer.max_width = Some(value);
                }
                if let Some(value) = paint_f32(&self.layout, "text-line-height")? {
                    layer.line_height = Some(value);
                }
                if let Some(value) = paint_f32(&self.layout, "text-letter-spacing")? {
                    layer.letter_spacing = Some(value);
                }
                if let Some(value) = symbol_icon_text_fit(self.layout.get("icon-text-fit"))? {
                    layer.icon_text_fit = value;
                }
                if let Some(value) = vec4_value(
                    self.layout.get("icon-text-fit-padding"),
                    "icon-text-fit-padding",
                )? {
                    layer.icon_text_fit_padding = value;
                }
                if let Some(value) = paint_f32(&self.layout, "symbol-sort-key")? {
                    layer.sort_key = Some(value);
                }
                if let Some(value) = symbol_placement(self.layout.get("symbol-placement"))? {
                    layer.placement = value;
                }
                if let Some(value) = paint_f32(&self.layout, "symbol-spacing")? {
                    layer.spacing = value;
                }
                if let Some(value) = paint_f32(&self.layout, "text-max-angle")? {
                    layer.max_angle = value;
                }
                if let Some(value) = bool_value(self.layout.get("text-keep-upright"))? {
                    layer.keep_upright = value;
                }
                if let Some(value) = symbol_anchor_array(self.layout.get("text-variable-anchor"))? {
                    layer.variable_anchors = value;
                }
                if let Some(value) = symbol_writing_mode(self.layout.get("text-writing-mode"))? {
                    layer.writing_mode = value;
                }
                if let Some(value) = vec2_value(self.layout.get("text-offset"))? {
                    layer.offset = value;
                }
                StyleLayer::Symbol(layer)
            }
            StyleSpecLayerType::Model => {
                let source = self.required_source()?;
                let mut layer = ModelStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                StyleLayer::Model(layer)
            }
            StyleSpecLayerType::RasterParticle => {
                let source = self.required_source()?;
                let mut layer = RasterParticleStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                let eval_ctx = crate::style::StyleEvalContext::new(0.0);
                if let Some(count) = paint_f32(&self.paint, "raster-particle-count")? {
                    layer.config.particle_count = count.evaluate_with_context(eval_ctx) as u32;
                }
                if let Some(speed) = paint_f32(&self.paint, "raster-particle-speed-factor")? {
                    layer.config.speed_factor = speed.evaluate_with_context(eval_ctx);
                }
                if let Some(fade) = paint_f32(&self.paint, "raster-particle-fade-opacity-factor")? {
                    layer.config.fade_opacity = fade.evaluate_with_context(eval_ctx);
                }
                if let Some(reset) = paint_f32(&self.paint, "raster-particle-reset-rate-factor")? {
                    layer.config.reset_rate = reset.evaluate_with_context(eval_ctx);
                }
                if let Some(max_speed) = paint_f32(&self.paint, "raster-particle-max-speed")? {
                    layer.config.max_speed = max_speed.evaluate_with_context(eval_ctx);
                }
                if let Some(color) = paint_color(&self.paint, "raster-particle-color")? {
                    layer.config.color = color.evaluate_with_context(eval_ctx);
                }
                StyleLayer::RasterParticle(layer)
            }
        };
        Ok(layer)
    }

    fn meta(&self) -> Result<StyleLayerMeta, StyleSpecError> {
        let mut meta = StyleLayerMeta::new(self.id.clone());
        meta.min_zoom = self.minzoom;
        meta.max_zoom = self.maxzoom;
        if let Some(filter) = &self.filter {
            meta.filter = Some(parse_style_filter(&self.id, filter)?);
        }
        if let Some(slot_str) = self.slot.as_deref() {
            meta.slot = match crate::style::LayerSlot::from_str_ci(slot_str) {
                Some(s) => Some(s),
                None => {
                    return Err(StyleSpecError::InvalidField {
                        id: self.id.clone(),
                        field: "slot",
                        expected: "`bottom`, `middle`, or `top`",
                    });
                }
            };
        }

        if let Some(value) = self.opacity_value()? {
            meta.opacity = value;
        }

        if let Some(visibility) = self.layout.get("visibility") {
            let visible = match visibility.as_str() {
                Some("visible") | None => true,
                Some("none") => false,
                Some(_) => {
                    return Err(StyleSpecError::InvalidField {
                        id: self.id.clone(),
                        field: "layout.visibility",
                        expected: "`visible` or `none`",
                    })
                }
            };
            meta.visible = visible.into();
        }

        Ok(meta)
    }

    fn opacity_value(&self) -> Result<Option<Expression<f32>>, StyleSpecError> {
        let keys = match self.layer_type {
            StyleSpecLayerType::Background => &["background-opacity"][..],
            StyleSpecLayerType::Hillshade => &["hillshade-opacity"],
            StyleSpecLayerType::Raster => &["raster-opacity"],
            StyleSpecLayerType::Vector => &["opacity"],
            StyleSpecLayerType::Fill => &["fill-opacity"],
            StyleSpecLayerType::Line => &["line-opacity"],
            StyleSpecLayerType::Circle => &["circle-opacity"],
            StyleSpecLayerType::Heatmap => &["heatmap-opacity"],
            StyleSpecLayerType::FillExtrusion => &["fill-extrusion-opacity"],
            StyleSpecLayerType::Symbol => &["text-opacity", "icon-opacity"],
            StyleSpecLayerType::Model => &["model-opacity"],
            StyleSpecLayerType::RasterParticle => &["raster-particle-fade-opacity-factor"],
        };

        for key in keys {
            if let Some(value) = self.paint.get(*key) {
                return Ok(Some(f32_value_from_json(&self.id, key, value)?));
            }
        }
        Ok(None)
    }

    fn required_source(&self) -> Result<String, StyleSpecError> {
        self.source
            .clone()
            .ok_or_else(|| StyleSpecError::MissingLayerSource(self.id.clone()))
    }
}

impl StyleSpecDocument {
    fn requires_glyphs(&self) -> bool {
        self.layers.iter().any(|layer| {
            layer.layer_type == StyleSpecLayerType::Symbol
                && (layer.layout.contains_key("text-field")
                    || layer.layout.contains_key("text-font"))
        })
    }

    fn requires_sprites(&self) -> bool {
        self.layers.iter().any(|layer| {
            layer.layer_type == StyleSpecLayerType::Symbol
                && layer.layout.contains_key("icon-image")
        })
    }

    fn has_camera_state(&self) -> bool {
        self.center.is_some()
            || self.zoom.is_some()
            || self.bearing.is_some()
            || self.pitch.is_some()
    }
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

/// Compatibility status for a MapLibre/Mapbox style-spec surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum StyleCompatibilityStatus {
    /// Fully parsed and resolved into runtime style state.
    Supported,
    /// Accepted by the loader but intentionally ignored with an audit warning.
    IgnoredWithWarning,
    /// Rejected by parsing or resolution because rendering would be misleading.
    Rejected,
    /// Recognized as a style-spec feature Rustial does not yet implement.
    Planned,
}

impl StyleCompatibilityStatus {
    /// Stable status label used by docs and audit output.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Supported => "supported",
            Self::IgnoredWithWarning => "ignored-with-warning",
            Self::Rejected => "rejected",
            Self::Planned => "planned",
        }
    }
}

/// One row in the committed style-spec compatibility matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StyleCompatibilityEntry {
    /// Matrix area, such as `top-level`, `sources`, `layers`, or `expressions`.
    pub area: &'static str,
    /// Style-spec item covered by the row.
    pub item: &'static str,
    /// Rustial's compatibility status for this item.
    pub status: StyleCompatibilityStatus,
    /// Short explanation of how the item is handled.
    pub notes: &'static str,
}

/// One finding emitted while auditing a concrete style JSON document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StyleCompatibilityFinding {
    /// JSON path or compatibility area where the finding was discovered.
    pub path: String,
    /// Style-spec item at that path.
    pub item: String,
    /// Compatibility status for the item.
    pub status: StyleCompatibilityStatus,
    /// Human-readable handling note.
    pub notes: String,
}

/// Compatibility audit for one concrete style JSON document.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StyleCompatibilityReport {
    /// Findings discovered in document order.
    pub findings: Vec<StyleCompatibilityFinding>,
}

impl StyleCompatibilityReport {
    /// Returns true when the audit emitted at least one finding with `status`.
    pub fn has_status(&self, status: StyleCompatibilityStatus) -> bool {
        self.findings.iter().any(|finding| finding.status == status)
    }

    /// Count findings by status.
    pub fn count_status(&self, status: StyleCompatibilityStatus) -> usize {
        self.findings
            .iter()
            .filter(|finding| finding.status == status)
            .count()
    }

    fn push(
        &mut self,
        path: impl Into<String>,
        item: impl Into<String>,
        status: StyleCompatibilityStatus,
        notes: impl Into<String>,
    ) {
        self.findings.push(StyleCompatibilityFinding {
            path: path.into(),
            item: item.into(),
            status,
            notes: notes.into(),
        });
    }
}

const STYLE_COMPATIBILITY_MATRIX: &[StyleCompatibilityEntry] = &[
    StyleCompatibilityEntry {
        area: "top-level",
        item: "version, name, sources, layers",
        status: StyleCompatibilityStatus::Supported,
        notes: "Parsed as the core declarative style document.",
    },
    StyleCompatibilityEntry {
        area: "top-level",
        item: "projection, terrain, lights, sky, rain, snow, transition",
        status: StyleCompatibilityStatus::Supported,
        notes: "Resolved into runtime camera, terrain, lighting, weather, and transition state.",
    },
    StyleCompatibilityEntry {
        area: "top-level",
        item: "glyphs, sprite, metadata, center, zoom, bearing, pitch",
        status: StyleCompatibilityStatus::Supported,
        notes: "Parsed and included in ingestion preflight; sprite image loading is host-provided. Bevy and WGPU draw registered sprite icons.",
    },
    StyleCompatibilityEntry {
        area: "top-level",
        item: "imports, config, featuresets, models",
        status: StyleCompatibilityStatus::Planned,
        notes: "Recognized Mapbox v3 surfaces that need dedicated runtime support before they can be rendered faithfully.",
    },
    StyleCompatibilityEntry {
        area: "sources",
        item: "raster, raster-dem, geojson, vector, image, video, canvas, model, raster-array",
        status: StyleCompatibilityStatus::Supported,
        notes: "Source declarations parse to Rustial source kinds; resolve still requires host-provided runtime bindings.",
    },
    StyleCompatibilityEntry {
        area: "sources",
        item: "url, tiles, data, attribution, tileSize, minzoom, maxzoom, bounds, scheme",
        status: StyleCompatibilityStatus::Supported,
        notes: "Parsed into source metadata; tile min/max zoom is applied to runtime tile selection. `StyleSpecSource::tilejson_metadata` resolves explicit style overrides over host-fetched TileJSON and retains attribution for tile configuration/UI. See [provider guidance](../guides/attribution-and-tile-sources.md) for the integer source-zoom contract and host responsibilities.",
    },
    StyleCompatibilityEntry {
        area: "sources",
        item: "cluster, clusterMaxZoom, clusterRadius, clusterMinPoints, promoteId, generateId, lineMetrics, buffer, tolerance, volatile",
        status: StyleCompatibilityStatus::Supported,
        notes: "GeoJSON cluster options are applied to runtime sources; remaining source options are parsed and audited for ingestion/source factories.",
    },
    StyleCompatibilityEntry {
        area: "layers",
        item: "background, hillshade, raster, fill, line, circle, heatmap, fill-extrusion, symbol, model, raster-particle",
        status: StyleCompatibilityStatus::Supported,
        notes: "Mapped into runtime style-layer variants.",
    },
    StyleCompatibilityEntry {
        area: "layers",
        item: "source, source-layer, minzoom, maxzoom, slot, layout.visibility",
        status: StyleCompatibilityStatus::Supported,
        notes: "Mapped into layer metadata and source-layer selection.",
    },
    StyleCompatibilityEntry {
        area: "paint/layout",
        item: "background, raster opacity, hillshade colors, fill, line, circle, heatmap, fill-extrusion, raster-particle paint",
        status: StyleCompatibilityStatus::Supported,
        notes: "Parsed as constants, zoom stops, or supported expressions where the runtime layer exposes equivalent state.",
    },
    StyleCompatibilityEntry {
        area: "paint/layout",
        item: "symbol text/icon fields, placement, spacing, overlap, anchors, writing mode, fit, offset, opacity",
        status: StyleCompatibilityStatus::Supported,
        notes: "Mapped into symbol layout and collision placement. Bevy and WGPU draw icons registered through their host-owned SymbolIconProvider APIs.",
    },
    StyleCompatibilityEntry {
        area: "paint/layout",
        item: "filter",
        status: StyleCompatibilityStatus::Supported,
        notes: "Parsed as executable boolean predicates and evaluated before vector rendering, tile query payload construction, and source-layer refresh.",
    },
    StyleCompatibilityEntry {
        area: "paint/layout",
        item: "unsupported paint/layout properties",
        status: StyleCompatibilityStatus::Planned,
        notes: "Detected by the audit so styles can degrade predictably instead of silently claiming full support.",
    },
    StyleCompatibilityEntry {
        area: "expressions",
        item: "literal, get, has, feature-state, zoom, pitch, interpolate, step, match, case, coalesce, numeric/string/bool conversion and arithmetic",
        status: StyleCompatibilityStatus::Supported,
        notes: "Parsed for the value types implemented by the current style runtime.",
    },
    StyleCompatibilityEntry {
        area: "expressions",
        item: "unsupported expression operators in parsed properties",
        status: StyleCompatibilityStatus::Rejected,
        notes: "Rejected with StyleSpecError instead of being rendered incorrectly.",
    },
    StyleCompatibilityEntry {
        area: "unknown spec items",
        item: "unknown source types and layer types",
        status: StyleCompatibilityStatus::Rejected,
        notes: "Rejected by the audit because Rustial cannot infer their render semantics.",
    },
];

const SUPPORTED_TOP_LEVEL_KEYS: &[&str] = &[
    "version",
    "name",
    "sources",
    "layers",
    "terrain",
    "projection",
    "lights",
    "sky",
    "rain",
    "snow",
    "transition",
];
const IGNORED_TOP_LEVEL_KEYS: &[&str] = &[
    "glyphs", "sprite", "metadata", "center", "zoom", "bearing", "pitch",
];
const PLANNED_TOP_LEVEL_KEYS: &[&str] = &["imports", "config", "featuresets", "models"];
const SUPPORTED_SOURCE_TYPES: &[&str] = &[
    "raster",
    "raster-dem",
    "geojson",
    "vector",
    "image",
    "video",
    "canvas",
    "model",
    "raster-array",
];
const SUPPORTED_SOURCE_FIELDS: &[&str] = &[
    "url",
    "tiles",
    "data",
    "attribution",
    "tileSize",
    "minzoom",
    "maxzoom",
    "bounds",
    "scheme",
    "volatile",
    "promoteId",
    "cluster",
    "clusterMaxZoom",
    "clusterRadius",
    "lineMetrics",
    "buffer",
    "tolerance",
    "generateId",
];
const IGNORED_SOURCE_FIELDS: &[&str] = &["metadata"];
const SUPPORTED_LAYER_TYPES: &[&str] = &[
    "background",
    "hillshade",
    "raster",
    "vector",
    "fill",
    "line",
    "circle",
    "heatmap",
    "fill-extrusion",
    "symbol",
    "model",
    "raster-particle",
];
const SUPPORTED_LAYER_FIELDS: &[&str] = &[
    "id",
    "type",
    "source",
    "source-layer",
    "minzoom",
    "maxzoom",
    "slot",
    "layout",
    "paint",
];
const SUPPORTED_PAINT_PROPERTIES: &[&str] = &[
    "background-color",
    "background-opacity",
    "hillshade-highlight-color",
    "hillshade-shadow-color",
    "hillshade-accent-color",
    "hillshade-illumination-direction",
    "hillshade-illumination-altitude",
    "hillshade-exaggeration",
    "hillshade-opacity",
    "raster-opacity",
    "opacity",
    "fill-color",
    "fill-outline-color",
    "fill-outline-width",
    "fill-opacity",
    "line-color",
    "line-width",
    "line-opacity",
    "circle-color",
    "circle-radius",
    "circle-stroke-color",
    "circle-stroke-width",
    "circle-opacity",
    "heatmap-color",
    "heatmap-radius",
    "heatmap-intensity",
    "heatmap-opacity",
    "fill-extrusion-color",
    "fill-extrusion-base",
    "fill-extrusion-height",
    "fill-extrusion-opacity",
    "text-color",
    "icon-color",
    "text-halo-color",
    "text-opacity",
    "icon-opacity",
    "model-opacity",
    "raster-particle-count",
    "raster-particle-speed-factor",
    "raster-particle-fade-opacity-factor",
    "raster-particle-reset-rate-factor",
    "raster-particle-max-speed",
    "raster-particle-color",
];
const SUPPORTED_LAYOUT_PROPERTIES: &[&str] = &[
    "visibility",
    "text-size",
    "icon-size",
    "text-field",
    "icon-image",
    "text-font",
    "text-padding",
    "text-allow-overlap",
    "icon-allow-overlap",
    "text-optional",
    "icon-optional",
    "text-ignore-placement",
    "icon-ignore-placement",
    "text-radial-offset",
    "text-variable-anchor-offset",
    "text-anchor",
    "text-justify",
    "text-transform",
    "text-max-width",
    "text-line-height",
    "text-letter-spacing",
    "icon-text-fit",
    "icon-text-fit-padding",
    "symbol-sort-key",
    "symbol-placement",
    "symbol-spacing",
    "text-max-angle",
    "text-keep-upright",
    "text-variable-anchor",
    "text-writing-mode",
    "text-offset",
];

/// Return the committed MapLibre/Mapbox style-spec compatibility matrix.
pub fn style_spec_compatibility_matrix() -> &'static [StyleCompatibilityEntry] {
    STYLE_COMPATIBILITY_MATRIX
}

/// Render the compatibility matrix as the committed Markdown document.
pub fn style_spec_compatibility_matrix_markdown() -> String {
    let mut output = String::from(
        "# Style Spec Compatibility Matrix\n\n\
Generated from `rustial_engine::style_json::style_spec_compatibility_matrix()`.\n\n\
| Area | Item | Status | Notes |\n\
| --- | --- | --- | --- |\n",
    );
    for entry in style_spec_compatibility_matrix() {
        output.push_str(&format!(
            "| {} | {} | {} | {} |\n",
            entry.area,
            entry.item,
            entry.status.as_str(),
            entry.notes
        ));
    }
    output.push('\n');
    output.push_str(
        "## Contract\n\n\
- `supported` means Rustial parses the field and resolves it into runtime style state.\n\
- `ignored-with-warning` means Rustial accepts the field for compatibility audits and reports that a host/runtime integration must handle it explicitly.\n\
- `rejected` means Rustial refuses the style surface because rendering it would be misleading.\n\
- `planned` means the audit recognizes the style-spec surface but the runtime does not yet implement it.\n\n\
The CI style-compatibility contract checks this document against the Rust matrix and runs fixture audits for representative MapLibre/Mapbox style JSON.\n",
    );
    output
}

/// Audit a concrete MapLibre/Mapbox style JSON document against Rustial's
/// compatibility matrix.
pub fn audit_style_json_compatibility(
    json: &str,
) -> Result<StyleCompatibilityReport, StyleSpecError> {
    let value: Value = serde_json::from_str(json)?;
    let mut report = StyleCompatibilityReport::default();
    let Some(root) = value.as_object() else {
        report.push(
            "$",
            "style document",
            StyleCompatibilityStatus::Rejected,
            "style root must be a JSON object",
        );
        return Ok(report);
    };

    for key in root.keys() {
        let (status, notes) = classify_top_level_key(key);
        report.push(format!("$.{key}"), key, status, notes);
    }

    if let Some(sources) = root.get("sources").and_then(Value::as_object) {
        audit_sources(sources, &mut report);
    }

    if let Some(layers) = root.get("layers").and_then(Value::as_array) {
        audit_layers(layers, &mut report);
    }

    Ok(report)
}

fn classify_top_level_key(key: &str) -> (StyleCompatibilityStatus, &'static str) {
    if SUPPORTED_TOP_LEVEL_KEYS.contains(&key) {
        (StyleCompatibilityStatus::Supported, "parsed or resolved")
    } else if IGNORED_TOP_LEVEL_KEYS.contains(&key) {
        (
            StyleCompatibilityStatus::IgnoredWithWarning,
            "accepted by audit; host/runtime integration must handle this explicitly",
        )
    } else if PLANNED_TOP_LEVEL_KEYS.contains(&key) {
        (
            StyleCompatibilityStatus::Planned,
            "recognized but not implemented",
        )
    } else {
        (
            StyleCompatibilityStatus::Planned,
            "unknown top-level style-spec item",
        )
    }
}

fn audit_sources(sources: &Map<String, Value>, report: &mut StyleCompatibilityReport) {
    for (source_id, source_value) in sources {
        let path = format!("$.sources.{source_id}");
        let Some(source) = source_value.as_object() else {
            report.push(
                path,
                source_id,
                StyleCompatibilityStatus::Rejected,
                "source definition must be an object",
            );
            continue;
        };

        match source.get("type").and_then(Value::as_str) {
            Some(source_type) if SUPPORTED_SOURCE_TYPES.contains(&source_type) => report.push(
                format!("{path}.type"),
                source_type,
                StyleCompatibilityStatus::Supported,
                "source type maps to a Rustial runtime source kind",
            ),
            Some(source_type) => report.push(
                format!("{path}.type"),
                source_type,
                StyleCompatibilityStatus::Rejected,
                "unknown source type",
            ),
            None => report.push(
                format!("{path}.type"),
                "type",
                StyleCompatibilityStatus::Rejected,
                "source type is required",
            ),
        }

        for (field, value) in source {
            if field == "type" {
                continue;
            }
            if SUPPORTED_SOURCE_FIELDS.contains(&field.as_str()) {
                report.push(
                    format!("{path}.{field}"),
                    field,
                    StyleCompatibilityStatus::Supported,
                    "parsed and available to runtime source resolution or host source factories",
                );
            } else if IGNORED_SOURCE_FIELDS.contains(&field.as_str()) {
                report.push(
                    format!("{path}.{field}"),
                    field,
                    StyleCompatibilityStatus::IgnoredWithWarning,
                    "accepted for audit; runtime source binding is still required",
                );
            } else {
                report.push(
                    format!("{path}.{field}"),
                    field,
                    StyleCompatibilityStatus::Planned,
                    "source field is recognized as compatibility surface but has no runtime binding yet",
                );
            }
            audit_value_expressions(&format!("{path}.{field}"), value, report);
        }
    }
}

fn audit_layers(layers: &[Value], report: &mut StyleCompatibilityReport) {
    for (index, layer_value) in layers.iter().enumerate() {
        let path = format!("$.layers[{index}]");
        let Some(layer) = layer_value.as_object() else {
            report.push(
                path,
                "layer",
                StyleCompatibilityStatus::Rejected,
                "layer entry must be an object",
            );
            continue;
        };

        let layer_id = layer
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("<missing-id>");
        match layer.get("type").and_then(Value::as_str) {
            Some(layer_type) if SUPPORTED_LAYER_TYPES.contains(&layer_type) => report.push(
                format!("{path}.type"),
                layer_type,
                StyleCompatibilityStatus::Supported,
                "layer type maps to a Rustial runtime style layer",
            ),
            Some(layer_type) => report.push(
                format!("{path}.type"),
                layer_type,
                StyleCompatibilityStatus::Rejected,
                "unknown layer type",
            ),
            None => report.push(
                format!("{path}.type"),
                layer_id,
                StyleCompatibilityStatus::Rejected,
                "layer type is required",
            ),
        }

        for (field, value) in layer {
            match field.as_str() {
                field if SUPPORTED_LAYER_FIELDS.contains(&field) => report.push(
                    format!("{path}.{field}"),
                    field,
                    StyleCompatibilityStatus::Supported,
                    "layer field is parsed",
                ),
                "filter" => match parse_style_filter(layer_id, value) {
                    Ok(_) => report.push(
                        format!("{path}.filter"),
                        "filter",
                        StyleCompatibilityStatus::Supported,
                        "style filter parses to an executable runtime predicate",
                    ),
                    Err(_) => report.push(
                        format!("{path}.filter"),
                        "filter",
                        StyleCompatibilityStatus::Rejected,
                        "filter expression is not supported by the runtime predicate parser",
                    ),
                },
                "metadata" => report.push(
                    format!("{path}.metadata"),
                    "metadata",
                    StyleCompatibilityStatus::IgnoredWithWarning,
                    "accepted for audit only",
                ),
                other => report.push(
                    format!("{path}.{other}"),
                    other,
                    StyleCompatibilityStatus::Planned,
                    "layer field is not mapped into runtime style state yet",
                ),
            }

            match field.as_str() {
                "paint" => audit_property_map(
                    &format!("{path}.paint"),
                    value,
                    SUPPORTED_PAINT_PROPERTIES,
                    report,
                ),
                "layout" => audit_property_map(
                    &format!("{path}.layout"),
                    value,
                    SUPPORTED_LAYOUT_PROPERTIES,
                    report,
                ),
                _ => audit_value_expressions(&format!("{path}.{field}"), value, report),
            }
        }
    }
}

fn audit_property_map(
    path: &str,
    value: &Value,
    supported_properties: &[&str],
    report: &mut StyleCompatibilityReport,
) {
    let Some(properties) = value.as_object() else {
        report.push(
            path,
            "properties",
            StyleCompatibilityStatus::Rejected,
            "paint/layout must be an object",
        );
        return;
    };

    for (property, property_value) in properties {
        let property_path = format!("{path}.{property}");
        if supported_properties.contains(&property.as_str()) {
            report.push(
                &property_path,
                property,
                StyleCompatibilityStatus::Supported,
                "property is mapped by the style-json resolver",
            );
        } else {
            report.push(
                &property_path,
                property,
                StyleCompatibilityStatus::Planned,
                "property is detected but not mapped into runtime style state yet",
            );
        }
        audit_value_expressions(&property_path, property_value, report);
    }
}

fn audit_value_expressions(path: &str, value: &Value, report: &mut StyleCompatibilityReport) {
    match value {
        Value::Array(array) if !array.is_empty() => {
            if let Some(op) = array[0].as_str() {
                if is_expression_array(array) {
                    report.push(
                        format!("{path}.expression"),
                        op,
                        StyleCompatibilityStatus::Supported,
                        "expression operator is recognized by the parser",
                    );
                } else {
                    report.push(
                        format!("{path}.expression"),
                        op,
                        StyleCompatibilityStatus::Rejected,
                        "expression operator is not supported",
                    );
                }
            }
            for (index, item) in array.iter().enumerate() {
                audit_value_expressions(&format!("{path}[{index}]"), item, report);
            }
        }
        Value::Object(object) => {
            for (key, child) in object {
                audit_value_expressions(&format!("{path}.{key}"), child, report);
            }
        }
        _ => {}
    }
}

fn paint_color(
    map: &Map<String, Value>,
    key: &'static str,
) -> Result<Option<Expression<[f32; 4]>>, StyleSpecError> {
    map.get(key)
        .map(|value| color_value_from_json(key, key, value))
        .transpose()
}

fn paint_f32(
    map: &Map<String, Value>,
    key: &'static str,
) -> Result<Option<Expression<f32>>, StyleSpecError> {
    map.get(key)
        .map(|value| f32_value_from_json(key, key, value))
        .transpose()
}

fn string_value(value: Option<&Value>) -> Result<Option<Expression<String>>, StyleSpecError> {
    value
        .map(|value| string_value_from_json("symbol", "text-field", value))
        .transpose()
}

fn bool_value(value: Option<&Value>) -> Result<Option<Expression<bool>>, StyleSpecError> {
    value
        .map(|value| bool_value_from_json("symbol", "allow-overlap", value))
        .transpose()
}

fn first_string_from_array(
    value: Option<&Value>,
) -> Result<Option<Expression<String>>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(array) = value.as_array() else {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-font",
            expected: "string or string array",
        });
    };
    let Some(first) = array.first() else {
        return Ok(None);
    };
    Ok(Some(string_value_from_json("symbol", "text-font", first)?))
}

fn vec2_value(value: Option<&Value>) -> Result<Option<[f32; 2]>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(array) = value.as_array() else {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-offset",
            expected: "two-element numeric array",
        });
    };
    if array.len() != 2 {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-offset",
            expected: "two-element numeric array",
        });
    }
    Ok(Some([
        array[0]
            .as_f64()
            .ok_or_else(|| StyleSpecError::InvalidField {
                id: "symbol".into(),
                field: "text-offset",
                expected: "two-element numeric array",
            })? as f32,
        array[1]
            .as_f64()
            .ok_or_else(|| StyleSpecError::InvalidField {
                id: "symbol".into(),
                field: "text-offset",
                expected: "two-element numeric array",
            })? as f32,
    ]))
}

fn symbol_anchor_array(value: Option<&Value>) -> Result<Option<Vec<SymbolAnchor>>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(array) = value.as_array() else {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-variable-anchor",
            expected: "string array",
        });
    };
    let mut anchors = Vec::with_capacity(array.len());
    for value in array {
        let Some(text) = value.as_str() else {
            return Err(StyleSpecError::InvalidField {
                id: "symbol".into(),
                field: "text-variable-anchor",
                expected: "string array",
            });
        };
        anchors.push(parse_symbol_anchor(text)?);
    }
    Ok(Some(anchors))
}

#[allow(clippy::type_complexity)]
fn symbol_anchor_offset_array(
    value: Option<&Value>,
) -> Result<Option<Vec<(SymbolAnchor, [f32; 2])>>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(array) = value.as_array() else {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-variable-anchor-offset",
            expected: "alternating anchor / [x, y] array",
        });
    };
    if array.len() % 2 != 0 {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-variable-anchor-offset",
            expected: "alternating anchor / [x, y] array",
        });
    }

    let mut parsed = Vec::with_capacity(array.len() / 2);
    for pair in array.chunks_exact(2) {
        let anchor_text = pair[0]
            .as_str()
            .ok_or_else(|| StyleSpecError::InvalidField {
                id: "symbol".into(),
                field: "text-variable-anchor-offset",
                expected: "anchor string in alternating anchor / [x, y] array",
            })?;
        let anchor = parse_symbol_anchor(anchor_text)?;
        let offset = parse_vec2_array(
            "symbol",
            "text-variable-anchor-offset",
            pair[1]
                .as_array()
                .ok_or_else(|| StyleSpecError::InvalidField {
                    id: "symbol".into(),
                    field: "text-variable-anchor-offset",
                    expected: "[x, y] offset array in alternating anchor / [x, y] array",
                })?,
        )?;
        parsed.push((anchor, offset));
    }

    Ok(Some(parsed))
}

fn symbol_writing_mode(value: Option<&Value>) -> Result<Option<SymbolWritingMode>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(text) = value.as_str() else {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-writing-mode",
            expected: "string value",
        });
    };
    Ok(Some(parse_symbol_writing_mode(text)?))
}

fn symbol_placement(value: Option<&Value>) -> Result<Option<SymbolPlacement>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(text) = value.as_str() else {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "symbol-placement",
            expected: "string value",
        });
    };
    Ok(Some(parse_symbol_placement(text)?))
}

fn symbol_anchor(value: Option<&Value>) -> Result<Option<SymbolAnchor>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(text) = value.as_str() else {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-anchor",
            expected: "string value",
        });
    };
    Ok(Some(parse_symbol_anchor(text)?))
}

fn symbol_text_justify(
    value: Option<&Value>,
) -> Result<Option<Expression<SymbolTextJustify>>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    Ok(Some(match value {
        Value::String(text) => Expression::Constant(parse_symbol_text_justify(text)?),
        Value::Object(object) => {
            parse_zoom_stops("symbol", "text-justify", object, |id, field, value| {
                let text = value.as_str().ok_or_else(|| StyleSpecError::InvalidField {
                    id: id.to_owned(),
                    field,
                    expected: "string value",
                })?;
                parse_symbol_text_justify(text)
            })?
        }

        _ => {
            return Err(StyleSpecError::InvalidField {
                id: "symbol".into(),
                field: "text-justify",
                expected: "string value or `{ stops: ... }`",
            })
        }
    }))
}

fn symbol_icon_text_fit(
    value: Option<&Value>,
) -> Result<Option<Expression<SymbolIconTextFit>>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    Ok(Some(match value {
        Value::String(text) => Expression::Constant(parse_symbol_icon_text_fit(text)?),
        Value::Object(object) => {
            parse_zoom_stops("symbol", "icon-text-fit", object, |id, field, value| {
                let text = value.as_str().ok_or_else(|| StyleSpecError::InvalidField {
                    id: id.to_owned(),
                    field,
                    expected: "string value",
                })?;
                parse_symbol_icon_text_fit(text)
            })?
        }
        _ => {
            return Err(StyleSpecError::InvalidField {
                id: "symbol".into(),
                field: "icon-text-fit",
                expected: "string value or `{ stops: ... }`",
            })
        }
    }))
}

fn symbol_text_transform(
    value: Option<&Value>,
) -> Result<Option<Expression<SymbolTextTransform>>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    Ok(Some(match value {
        Value::String(text) => Expression::Constant(parse_symbol_text_transform(text)?),
        Value::Object(object) => {
            parse_zoom_stops("symbol", "text-transform", object, |id, field, value| {
                let text = value.as_str().ok_or_else(|| StyleSpecError::InvalidField {
                    id: id.to_owned(),
                    field,
                    expected: "string value",
                })?;
                parse_symbol_text_transform(text)
            })?
        }
        _ => {
            return Err(StyleSpecError::InvalidField {
                id: "symbol".into(),
                field: "text-transform",
                expected: "string value or `{ stops: ... }`",
            })
        }
    }))
}

fn parse_symbol_anchor(text: &str) -> Result<SymbolAnchor, StyleSpecError> {
    match text {
        "center" => Ok(SymbolAnchor::Center),
        "top" => Ok(SymbolAnchor::Top),
        "bottom" => Ok(SymbolAnchor::Bottom),
        "left" => Ok(SymbolAnchor::Left),
        "right" => Ok(SymbolAnchor::Right),
        "top-left" => Ok(SymbolAnchor::TopLeft),
        "top-right" => Ok(SymbolAnchor::TopRight),
        "bottom-left" => Ok(SymbolAnchor::BottomLeft),
        "bottom-right" => Ok(SymbolAnchor::BottomRight),
        _ => Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-variable-anchor",
            expected: "known symbol-anchor string",
        }),
    }
}

fn parse_symbol_icon_text_fit(text: &str) -> Result<SymbolIconTextFit, StyleSpecError> {
    match text {
        "none" => Ok(SymbolIconTextFit::None),
        "width" => Ok(SymbolIconTextFit::Width),
        "height" => Ok(SymbolIconTextFit::Height),
        "both" => Ok(SymbolIconTextFit::Both),
        _ => Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "icon-text-fit",
            expected: "`none`, `width`, `height`, or `both`",
        }),
    }
}

fn parse_symbol_text_transform(text: &str) -> Result<SymbolTextTransform, StyleSpecError> {
    match text {
        "none" => Ok(SymbolTextTransform::None),
        "uppercase" => Ok(SymbolTextTransform::Uppercase),
        "lowercase" => Ok(SymbolTextTransform::Lowercase),
        _ => Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-transform",
            expected: "`none`, `uppercase`, or `lowercase`",
        }),
    }
}

fn parse_symbol_text_justify(text: &str) -> Result<SymbolTextJustify, StyleSpecError> {
    match text {
        "auto" => Ok(SymbolTextJustify::Auto),
        "left" => Ok(SymbolTextJustify::Left),
        "center" => Ok(SymbolTextJustify::Center),
        "right" => Ok(SymbolTextJustify::Right),
        _ => Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-justify",
            expected: "`auto`, `left`, `center`, or `right`",
        }),
    }
}

fn parse_symbol_placement(text: &str) -> Result<SymbolPlacement, StyleSpecError> {
    match text {
        "point" => Ok(SymbolPlacement::Point),
        "line" => Ok(SymbolPlacement::Line),
        _ => Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "symbol-placement",
            expected: "`point` or `line`",
        }),
    }
}

fn parse_symbol_writing_mode(text: &str) -> Result<SymbolWritingMode, StyleSpecError> {
    match text {
        "horizontal" => Ok(SymbolWritingMode::Horizontal),
        "vertical" => Ok(SymbolWritingMode::Vertical),
        _ => Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-writing-mode",
            expected: "`horizontal` or `vertical`",
        }),
    }
}

fn bool_value_from_json(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<Expression<bool>, StyleSpecError> {
    match value {
        Value::Bool(value) => Ok(Expression::Constant(*value)),
        Value::Object(object) => parse_zoom_stops(id, field, object, parse_bool_constant),
        Value::Array(arr) if is_expression_array(arr) => parse_expression_bool(id, field, arr),
        _ => Err(StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "boolean value, `{ stops: ... }`, or expression array",
        }),
    }
}

fn f32_value_from_json(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<Expression<f32>, StyleSpecError> {
    match value {
        Value::Number(number) => {
            Ok(Expression::Constant(
                number
                    .as_f64()
                    .ok_or_else(|| StyleSpecError::InvalidField {
                        id: id.to_owned(),
                        field,
                        expected: "numeric value",
                    })? as f32,
            ))
        }
        Value::Object(object) => parse_zoom_stops(id, field, object, parse_f32_constant),
        Value::Array(arr) if is_expression_array(arr) => parse_expression_f32(id, field, arr),
        _ => Err(StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "numeric value, `{ stops: ... }`, or expression array",
        }),
    }
}

fn string_value_from_json(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<Expression<String>, StyleSpecError> {
    match value {
        Value::String(text) => Ok(Expression::Constant(text.clone())),
        Value::Object(object) => parse_zoom_stops(id, field, object, parse_string_constant),
        Value::Array(arr) if is_expression_array(arr) => parse_expression_string(id, field, arr),
        _ => Err(StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "string value, `{ stops: ... }`, or expression array",
        }),
    }
}

fn color_value_from_json(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<Expression<[f32; 4]>, StyleSpecError> {
    match value {
        Value::String(text) => Ok(Expression::Constant(parse_color_string(id, field, text)?)),
        Value::Array(array) if is_expression_array(array) => {
            parse_expression_color(id, field, array)
        }
        Value::Array(array) => Ok(Expression::Constant(parse_color_array(id, field, array)?)),
        Value::Object(object) => {
            parse_zoom_stops(id, field, object, |id, field, value| match value {
                Value::String(text) => parse_color_string(id, field, text),
                Value::Array(array) => parse_color_array(id, field, array),
                _ => Err(StyleSpecError::InvalidField {
                    id: id.to_owned(),
                    field,
                    expected: "color string or RGBA array",
                }),
            })
        }
        _ => Err(StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "color string, RGBA array, or `{ stops: ... }`",
        }),
    }
}

fn parse_zoom_stops<T>(
    id: &str,
    field: &'static str,
    object: &Map<String, Value>,
    parse_value: impl Fn(&str, &'static str, &Value) -> Result<T, StyleSpecError>,
) -> Result<Expression<T>, StyleSpecError> {
    let Some(stops) = object.get("stops").and_then(Value::as_array) else {
        return Err(StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "object with `stops` array",
        });
    };

    let mut parsed = Vec::with_capacity(stops.len());
    for stop in stops {
        let pair = stop
            .as_array()
            .ok_or_else(|| StyleSpecError::InvalidField {
                id: id.to_owned(),
                field,
                expected: "stop tuple `[zoom, value]`",
            })?;
        if pair.len() != 2 {
            return Err(StyleSpecError::InvalidField {
                id: id.to_owned(),
                field,
                expected: "stop tuple `[zoom, value]`",
            });
        }
        let zoom = pair[0]
            .as_f64()
            .ok_or_else(|| StyleSpecError::InvalidField {
                id: id.to_owned(),
                field,
                expected: "numeric stop zoom",
            })? as f32;
        let value = parse_value(id, field, &pair[1])?;
        parsed.push((zoom, value));
    }
    Ok(Expression::ZoomStops(parsed))
}

fn parse_f32_constant(id: &str, field: &'static str, value: &Value) -> Result<f32, StyleSpecError> {
    value
        .as_f64()
        .map(|v| v as f32)
        .ok_or_else(|| StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "numeric value",
        })
}

fn parse_string_constant(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<String, StyleSpecError> {
    value
        .as_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "string value",
        })
}

fn parse_bool_constant(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<bool, StyleSpecError> {
    value.as_bool().ok_or_else(|| StyleSpecError::InvalidField {
        id: id.to_owned(),
        field,
        expected: "boolean value",
    })
}

fn vec4_value(
    value: Option<&Value>,
    field: &'static str,
) -> Result<Option<[f32; 4]>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let arr = value
        .as_array()
        .ok_or_else(|| StyleSpecError::InvalidField {
            id: "symbol".into(),
            field,
            expected: "array of 4 numbers",
        })?;
    if arr.len() != 4 {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field,
            expected: "array of 4 numbers",
        });
    }
    let mut out = [0.0f32; 4];
    for (i, v) in arr.iter().enumerate() {
        out[i] = v.as_f64().ok_or_else(|| StyleSpecError::InvalidField {
            id: "symbol".into(),
            field,
            expected: "numeric array element",
        })? as f32;
    }
    Ok(Some(out))
}

fn parse_vec2_array(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<[f32; 2], StyleSpecError> {
    if arr.len() != 2 {
        return Err(StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "[x, y] array of 2 numbers",
        });
    }
    let x = arr[0]
        .as_f64()
        .ok_or_else(|| StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "numeric value in [x, y] array",
        })? as f32;
    let y = arr[1]
        .as_f64()
        .ok_or_else(|| StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "numeric value in [x, y] array",
        })? as f32;
    Ok([x, y])
}

fn parse_color_array(
    id: &str,
    field: &'static str,
    array: &[Value],
) -> Result<[f32; 4], StyleSpecError> {
    if !(array.len() == 3 || array.len() == 4) {
        return Err(StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "RGB or RGBA array",
        });
    }
    let mut rgba = [0.0, 0.0, 0.0, 1.0];
    for (i, value) in array.iter().enumerate() {
        rgba[i] = value.as_f64().ok_or_else(|| StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "numeric RGB/RGBA components",
        })? as f32;
    }
    Ok(rgba)
}

fn parse_color_string(
    id: &str,
    field: &'static str,
    text: &str,
) -> Result<[f32; 4], StyleSpecError> {
    let hex = text
        .strip_prefix('#')
        .ok_or_else(|| StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "hex color string like `#RRGGBB` or `#RRGGBBAA`",
        })?;

    let rgba = match hex.len() {
        3 => {
            let r = u8::from_str_radix(&hex[0..1].repeat(2), 16).ok();
            let g = u8::from_str_radix(&hex[1..2].repeat(2), 16).ok();
            let b = u8::from_str_radix(&hex[2..3].repeat(2), 16).ok();
            [r, g, b, Some(255)]
        }
        4 => {
            let r = u8::from_str_radix(&hex[0..1].repeat(2), 16).ok();
            let g = u8::from_str_radix(&hex[1..2].repeat(2), 16).ok();
            let b = u8::from_str_radix(&hex[2..3].repeat(2), 16).ok();
            let a = u8::from_str_radix(&hex[3..4].repeat(2), 16).ok();
            [r, g, b, a]
        }
        6 => {
            let r = u8::from_str_radix(&hex[0..2], 16).ok();
            let g = u8::from_str_radix(&hex[2..4], 16).ok();
            let b = u8::from_str_radix(&hex[4..6], 16).ok();
            [r, g, b, Some(255)]
        }
        8 => {
            let r = u8::from_str_radix(&hex[0..2], 16).ok();
            let g = u8::from_str_radix(&hex[2..4], 16).ok();
            let b = u8::from_str_radix(&hex[4..6], 16).ok();
            let a = u8::from_str_radix(&hex[6..8], 16).ok();
            [r, g, b, a]
        }
        _ => [None, None, None, None],
    };

    match rgba {
        [Some(r), Some(g), Some(b), Some(a)] => Ok([
            r as f32 / 255.0,
            g as f32 / 255.0,
            b as f32 / 255.0,
            a as f32 / 255.0,
        ]),
        _ => Err(StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "hex color string like `#RRGGBB` or `#RRGGBBAA`",
        }),
    }
}

fn default_style_version() -> u8 {
    8
}

// ---------------------------------------------------------------------------
// MapLibre expression JSON parsing
// ---------------------------------------------------------------------------
//
// MapLibre expressions are JSON arrays where the first element is a string
// operator name. This parser converts them into the typed `Expression<T>`
// AST. For example:
//
//   ["get", "height"]          → Expression::GetProperty { key: "height", fallback }
//   ["interpolate", ["linear"], ["zoom"], 0, 1, 20, 10]
//                              → Expression::Interpolate { input: Zoom, stops }
//   ["match", ["get", "type"], "residential", "#00f", "commercial", "#f00", "#888"]
//                              → Expression::Match { input, cases, fallback }
//   ["step", ["zoom"], 1, 5, 2, 10, 3]
//                              → Expression::Step { input: Zoom, default, stops }
//   ["case", cond1, val1, ..., fallback]
//                              → Expression::Case { branches, fallback }

use crate::expression::{BoolExpression, Expression, NumericExpression, StringExpression};

/// Check whether a JSON array looks like a MapLibre expression (starts with a string operator).
fn is_expression_array(arr: &[Value]) -> bool {
    arr.first()
        .and_then(Value::as_str)
        .map(|op| {
            matches!(
                op,
                "get"
                    | "has"
                    | "!"
                    | "all"
                    | "any"
                    | "none"
                    | "=="
                    | "!="
                    | ">"
                    | ">="
                    | "<"
                    | "<="
                    | "+"
                    | "-"
                    | "*"
                    | "/"
                    | "%"
                    | "^"
                    | "abs"
                    | "ln"
                    | "sqrt"
                    | "min"
                    | "max"
                    | "interpolate"
                    | "step"
                    | "match"
                    | "case"
                    | "coalesce"
                    | "zoom"
                    | "pitch"
                    | "concat"
                    | "upcase"
                    | "downcase"
                    | "feature-state"
                    | "to-number"
                    | "to-string"
                    | "to-boolean"
                    | "in"
                    | "!in"
                    | "literal"
            )
        })
        .unwrap_or(false)
}

/// Parse a MapLibre expression array into an `Expression<f32>`.
fn parse_expression_f32(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<f32>, StyleSpecError> {
    let op = arr[0].as_str().unwrap_or("");
    match op {
        "literal" if arr.len() == 2 => {
            let v = arr[1]
                .as_f64()
                .ok_or_else(|| expr_err(id, field, "literal number"))? as f32;
            Ok(Expression::Constant(v))
        }
        "get" if arr.len() == 2 => {
            let key = arr[1]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "get property key"))?;
            Ok(Expression::GetProperty {
                key: key.to_owned(),
                fallback: 0.0,
            })
        }
        "feature-state" if arr.len() == 2 => {
            let key = arr[1]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "feature-state key"))?;
            Ok(Expression::FeatureState {
                key: key.to_owned(),
                fallback: 0.0,
            })
        }
        "interpolate" => parse_interpolate_f32(id, field, arr),
        "step" => parse_step_f32(id, field, arr),
        "case" => parse_case_f32(id, field, arr),
        "zoom" | "pitch" | "to-number" | "+" | "-" | "*" | "/" | "%" | "^" | "abs" | "ln"
        | "sqrt" | "min" | "max" => Ok(Expression::NumericInput {
            input: Box::new(parse_numeric_input(id, field, &Value::Array(arr.to_vec()))?),
            fallback: 0.0,
        }),
        "coalesce" => {
            let exprs: Result<Vec<_>, _> = arr[1..]
                .iter()
                .map(|v| match v {
                    Value::Number(n) => Ok(Expression::Constant(n.as_f64().unwrap_or(0.0) as f32)),
                    Value::Array(a) if is_expression_array(a) => parse_expression_f32(id, field, a),
                    _ => Err(expr_err(id, field, "coalesce sub-expression")),
                })
                .collect();
            Ok(Expression::Coalesce(exprs?))
        }
        _ => Err(expr_err(
            id,
            field,
            &format!("f32 expression (unsupported operator `{op}`)"),
        )),
    }
}

/// Parse a MapLibre expression array into an `Expression<[f32; 4]>` (color).
fn parse_expression_color(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<[f32; 4]>, StyleSpecError> {
    let op = arr[0].as_str().unwrap_or("");
    match op {
        "literal" if arr.len() == 2 => {
            if let Some(a) = arr[1].as_array() {
                let c = parse_color_array(id, field, a)?;
                Ok(Expression::Constant(c))
            } else {
                Err(expr_err(id, field, "literal color array"))
            }
        }
        "interpolate" => parse_interpolate_color(id, field, arr),
        "step" => parse_step_color(id, field, arr),
        "match" => parse_match_color(id, field, arr),
        "case" => parse_case_color(id, field, arr),
        _ => Err(expr_err(
            id,
            field,
            &format!("color expression (unsupported operator `{op}`)"),
        )),
    }
}

/// Parse a MapLibre expression array into an `Expression<String>`.
fn parse_expression_string(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<String>, StyleSpecError> {
    let op = arr[0].as_str().unwrap_or("");
    match op {
        "literal" if arr.len() == 2 => {
            let s = arr[1]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "literal string"))?;
            Ok(Expression::Constant(s.to_owned()))
        }
        "get" if arr.len() == 2 => {
            let key = arr[1]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "get property key"))?;
            Ok(Expression::GetProperty {
                key: key.to_owned(),
                fallback: String::new(),
            })
        }
        "feature-state" if arr.len() == 2 => {
            let key = arr[1]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "feature-state key"))?;
            Ok(Expression::FeatureState {
                key: key.to_owned(),
                fallback: String::new(),
            })
        }
        "concat" | "upcase" | "downcase" | "to-string" => {
            let input = parse_string_input(id, field, &Value::Array(arr.to_vec()))?;
            Ok(Expression::StringInput {
                input: Box::new(input),
                fallback: String::new(),
            })
        }
        _ => Err(expr_err(
            id,
            field,
            &format!("string expression (unsupported operator `{op}`)"),
        )),
    }
}

/// Parse a MapLibre expression array into an `Expression<bool>`.
fn parse_expression_bool(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<bool>, StyleSpecError> {
    let op = arr[0].as_str().unwrap_or("");
    match op {
        "literal" if arr.len() == 2 => {
            let b = arr[1]
                .as_bool()
                .ok_or_else(|| expr_err(id, field, "literal boolean"))?;
            Ok(Expression::Constant(b))
        }
        "get" if arr.len() == 2 => {
            let key = arr[1]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "get property key"))?;
            Ok(Expression::GetProperty {
                key: key.to_owned(),
                fallback: false,
            })
        }
        "feature-state" if arr.len() == 2 => {
            let key = arr[1]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "feature-state key"))?;
            Ok(Expression::FeatureState {
                key: key.to_owned(),
                fallback: false,
            })
        }
        "has" if arr.len() == 2 => {
            let key = arr[1]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "has property key"))?;
            Ok(Expression::Case {
                branches: vec![(BoolExpression::Has(key.to_owned()), true)],
                fallback: false,
            })
        }
        _ => Err(expr_err(
            id,
            field,
            &format!("boolean expression (unsupported operator `{op}`)"),
        )),
    }
}

// ---------------------------------------------------------------------------
// Expression sub-parsers
// ---------------------------------------------------------------------------

/// Parse a numeric sub-expression (used as input to interpolate/step).
fn parse_numeric_input(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<NumericExpression, StyleSpecError> {
    match value {
        Value::Number(n) => Ok(NumericExpression::Literal(n.as_f64().unwrap_or(0.0))),
        Value::Array(arr) if !arr.is_empty() => {
            let op = arr[0].as_str().unwrap_or("");
            match op {
                "zoom" => Ok(NumericExpression::Zoom),
                "pitch" => Ok(NumericExpression::Pitch),
                "get" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "get key"))?;
                    Ok(NumericExpression::GetProperty {
                        key: key.to_owned(),
                        fallback: 0.0,
                    })
                }
                "feature-state" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "feature-state key"))?;
                    Ok(NumericExpression::GetState {
                        key: key.to_owned(),
                        fallback: 0.0,
                    })
                }
                "to-number" if arr.len() == 2 => parse_to_number_input(id, field, &arr[1]),
                "+" if arr.len() == 3 => Ok(NumericExpression::Add(
                    Box::new(parse_numeric_input(id, field, &arr[1])?),
                    Box::new(parse_numeric_input(id, field, &arr[2])?),
                )),
                "-" if arr.len() == 3 => Ok(NumericExpression::Sub(
                    Box::new(parse_numeric_input(id, field, &arr[1])?),
                    Box::new(parse_numeric_input(id, field, &arr[2])?),
                )),
                "*" if arr.len() == 3 => Ok(NumericExpression::Mul(
                    Box::new(parse_numeric_input(id, field, &arr[1])?),
                    Box::new(parse_numeric_input(id, field, &arr[2])?),
                )),
                "/" if arr.len() == 3 => Ok(NumericExpression::Div(
                    Box::new(parse_numeric_input(id, field, &arr[1])?),
                    Box::new(parse_numeric_input(id, field, &arr[2])?),
                )),
                "%" if arr.len() == 3 => Ok(NumericExpression::Mod(
                    Box::new(parse_numeric_input(id, field, &arr[1])?),
                    Box::new(parse_numeric_input(id, field, &arr[2])?),
                )),
                "^" if arr.len() == 3 => Ok(NumericExpression::Pow(
                    Box::new(parse_numeric_input(id, field, &arr[1])?),
                    Box::new(parse_numeric_input(id, field, &arr[2])?),
                )),
                "abs" if arr.len() == 2 => Ok(NumericExpression::Abs(Box::new(
                    parse_numeric_input(id, field, &arr[1])?,
                ))),
                "ln" if arr.len() == 2 => Ok(NumericExpression::Ln(Box::new(parse_numeric_input(
                    id, field, &arr[1],
                )?))),
                "sqrt" if arr.len() == 2 => Ok(NumericExpression::Sqrt(Box::new(
                    parse_numeric_input(id, field, &arr[1])?,
                ))),
                "min" if arr.len() == 3 => Ok(NumericExpression::Min(
                    Box::new(parse_numeric_input(id, field, &arr[1])?),
                    Box::new(parse_numeric_input(id, field, &arr[2])?),
                )),
                "max" if arr.len() == 3 => Ok(NumericExpression::Max(
                    Box::new(parse_numeric_input(id, field, &arr[1])?),
                    Box::new(parse_numeric_input(id, field, &arr[2])?),
                )),
                _ => Err(expr_err(
                    id,
                    field,
                    &format!("numeric input (unsupported `{op}`)"),
                )),
            }
        }
        _ => Err(expr_err(id, field, "numeric input")),
    }
}

fn parse_to_number_input(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<NumericExpression, StyleSpecError> {
    match value {
        Value::Number(n) => Ok(NumericExpression::Literal(n.as_f64().unwrap_or(0.0))),
        Value::String(s) => Ok(NumericExpression::Literal(
            s.trim()
                .parse::<f64>()
                .map_err(|_| expr_err(id, field, "to-number string"))?,
        )),
        Value::Bool(b) => Ok(NumericExpression::Literal(if *b { 1.0 } else { 0.0 })),
        Value::Array(arr) if !arr.is_empty() => {
            let op = arr[0].as_str().unwrap_or("");
            match op {
                "get" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "to-number get key"))?;
                    Ok(NumericExpression::CoerceProperty {
                        key: key.to_owned(),
                        fallback: 0.0,
                    })
                }
                "feature-state" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "to-number feature-state key"))?;
                    Ok(NumericExpression::CoerceState {
                        key: key.to_owned(),
                        fallback: 0.0,
                    })
                }
                _ => parse_numeric_input(id, field, value)
                    .or_else(|_| {
                        parse_string_input(id, field, value)
                            .map(|expr| NumericExpression::CoerceString(Box::new(expr), 0.0))
                    })
                    .or_else(|_| {
                        parse_bool_condition(id, field, value)
                            .map(|expr| NumericExpression::CoerceBool(Box::new(expr)))
                    }),
            }
        }
        _ => Err(expr_err(id, field, "to-number input")),
    }
}

/// Parse a string sub-expression input (used as input to match).
fn parse_string_input(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<StringExpression, StyleSpecError> {
    match value {
        Value::String(s) => Ok(StringExpression::Literal(s.clone())),
        Value::Number(n) => Ok(StringExpression::Literal(n.to_string())),
        Value::Bool(b) => Ok(StringExpression::Literal(b.to_string())),
        Value::Null => Ok(StringExpression::Literal("null".to_string())),
        Value::Array(arr) if !arr.is_empty() => {
            let op = arr[0].as_str().unwrap_or("");
            match op {
                "literal" if arr.len() == 2 => parse_string_literal(id, field, &arr[1]),
                "get" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "get key"))?;
                    Ok(StringExpression::GetProperty {
                        key: key.to_owned(),
                        fallback: String::new(),
                    })
                }
                "feature-state" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "feature-state key"))?;
                    Ok(StringExpression::GetState {
                        key: key.to_owned(),
                        fallback: String::new(),
                    })
                }
                "upcase" if arr.len() == 2 => Ok(StringExpression::Upcase(Box::new(
                    parse_string_input(id, field, &arr[1])?,
                ))),
                "downcase" if arr.len() == 2 => Ok(StringExpression::Downcase(Box::new(
                    parse_string_input(id, field, &arr[1])?,
                ))),
                "to-string" if arr.len() == 2 => parse_to_string_input(id, field, &arr[1]),
                "concat" if arr.len() >= 2 => {
                    let mut parts = arr[1..]
                        .iter()
                        .map(|value| parse_string_input(id, field, value));
                    let Some(first) = parts.next() else {
                        return Ok(StringExpression::Literal(String::new()));
                    };
                    parts.try_fold(first?, |left, right| {
                        Ok(StringExpression::Concat(Box::new(left), Box::new(right?)))
                    })
                }
                _ => Err(expr_err(
                    id,
                    field,
                    &format!("string input (unsupported `{op}`)"),
                )),
            }
        }
        _ => Err(expr_err(id, field, "string input")),
    }
}

fn parse_string_literal(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<StringExpression, StyleSpecError> {
    match value {
        Value::String(s) => Ok(StringExpression::Literal(s.clone())),
        Value::Number(n) => Ok(StringExpression::Literal(n.to_string())),
        Value::Bool(b) => Ok(StringExpression::Literal(b.to_string())),
        Value::Null => Ok(StringExpression::Literal("null".to_string())),
        _ => Err(expr_err(id, field, "literal string scalar")),
    }
}

fn parse_to_string_input(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<StringExpression, StyleSpecError> {
    match value {
        Value::String(_) | Value::Number(_) | Value::Bool(_) | Value::Null => {
            parse_string_literal(id, field, value)
        }
        Value::Array(arr) if !arr.is_empty() => {
            let op = arr[0].as_str().unwrap_or("");
            match op {
                "get" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "to-string get key"))?;
                    Ok(StringExpression::StringifyProperty {
                        key: key.to_owned(),
                        fallback: String::new(),
                    })
                }
                "feature-state" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "to-string feature-state key"))?;
                    Ok(StringExpression::StringifyState {
                        key: key.to_owned(),
                        fallback: String::new(),
                    })
                }
                _ => parse_numeric_input(id, field, value)
                    .map(|expr| StringExpression::StringifyNumber(Box::new(expr)))
                    .or_else(|_| {
                        parse_bool_condition(id, field, value)
                            .map(|expr| StringExpression::StringifyBool(Box::new(expr)))
                    })
                    .or_else(|_| parse_string_input(id, field, value)),
            }
        }
        _ => Err(expr_err(id, field, "to-string input")),
    }
}

/// Parse a boolean condition expression.
fn parse_bool_condition(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<BoolExpression, StyleSpecError> {
    match value {
        Value::Bool(b) => Ok(BoolExpression::Literal(*b)),
        Value::Array(arr) if !arr.is_empty() => {
            let op = arr[0].as_str().unwrap_or("");
            match op {
                "has" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "has key"))?;
                    Ok(BoolExpression::Has(key.to_owned()))
                }
                "get" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "get key"))?;
                    Ok(BoolExpression::GetProperty {
                        key: key.to_owned(),
                        fallback: false,
                    })
                }
                "!" if arr.len() == 2 => Ok(BoolExpression::Not(Box::new(parse_bool_condition(
                    id, field, &arr[1],
                )?))),
                "all" => {
                    let exprs: Result<Vec<_>, _> = arr[1..]
                        .iter()
                        .map(|v| parse_bool_condition(id, field, v))
                        .collect();
                    Ok(BoolExpression::All(exprs?))
                }
                "any" => {
                    let exprs: Result<Vec<_>, _> = arr[1..]
                        .iter()
                        .map(|v| parse_bool_condition(id, field, v))
                        .collect();
                    Ok(BoolExpression::Any(exprs?))
                }
                "==" if arr.len() == 3 => {
                    // Try numeric comparison first, then string.
                    if let (Ok(a), Ok(b)) = (
                        parse_numeric_input(id, field, &arr[1]),
                        parse_numeric_input(id, field, &arr[2]),
                    ) {
                        Ok(BoolExpression::Eq(a, b))
                    } else if let (Ok(a), Ok(b)) = (
                        parse_string_input(id, field, &arr[1]),
                        parse_string_input(id, field, &arr[2]),
                    ) {
                        Ok(BoolExpression::StrEq(a, b))
                    } else {
                        Err(expr_err(id, field, "== operands"))
                    }
                }
                "!=" if arr.len() == 3 => {
                    let a = parse_numeric_input(id, field, &arr[1])?;
                    let b = parse_numeric_input(id, field, &arr[2])?;
                    Ok(BoolExpression::Neq(a, b))
                }
                ">" if arr.len() == 3 => {
                    let a = parse_numeric_input(id, field, &arr[1])?;
                    let b = parse_numeric_input(id, field, &arr[2])?;
                    Ok(BoolExpression::Gt(a, b))
                }
                ">=" if arr.len() == 3 => {
                    let a = parse_numeric_input(id, field, &arr[1])?;
                    let b = parse_numeric_input(id, field, &arr[2])?;
                    Ok(BoolExpression::Gte(a, b))
                }
                "<" if arr.len() == 3 => {
                    let a = parse_numeric_input(id, field, &arr[1])?;
                    let b = parse_numeric_input(id, field, &arr[2])?;
                    Ok(BoolExpression::Lt(a, b))
                }
                "<=" if arr.len() == 3 => {
                    let a = parse_numeric_input(id, field, &arr[1])?;
                    let b = parse_numeric_input(id, field, &arr[2])?;
                    Ok(BoolExpression::Lte(a, b))
                }
                _ => Err(expr_err(
                    id,
                    field,
                    &format!("boolean condition (unsupported `{op}`)"),
                )),
            }
        }
        _ => Err(expr_err(id, field, "boolean condition")),
    }
}

fn parse_style_filter(id: &str, value: &Value) -> Result<BoolExpression, StyleSpecError> {
    parse_style_filter_inner(id, "filter", value)
}

fn parse_style_filter_inner(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<BoolExpression, StyleSpecError> {
    match value {
        Value::Bool(value) => Ok(BoolExpression::Literal(*value)),
        Value::Array(arr) if !arr.is_empty() => {
            let op = arr[0].as_str().unwrap_or("");
            match op {
                "none" => Ok(BoolExpression::Not(Box::new(BoolExpression::Any(
                    parse_filter_children(id, field, &arr[1..])?,
                )))),
                "all" => Ok(BoolExpression::All(parse_filter_children(
                    id,
                    field,
                    &arr[1..],
                )?)),
                "any" => Ok(BoolExpression::Any(parse_filter_children(
                    id,
                    field,
                    &arr[1..],
                )?)),
                "!" if arr.len() == 2 => Ok(BoolExpression::Not(Box::new(
                    parse_style_filter_inner(id, field, &arr[1])?,
                ))),
                "has" if arr.len() == 2 => Ok(BoolExpression::Has(filter_key(id, field, &arr[1])?)),
                "!has" if arr.len() == 2 => Ok(BoolExpression::Not(Box::new(BoolExpression::Has(
                    filter_key(id, field, &arr[1])?,
                )))),
                "==" if arr.len() == 3 => parse_filter_equality(id, field, &arr[1], &arr[2], false),
                "!=" if arr.len() == 3 => parse_filter_equality(id, field, &arr[1], &arr[2], true),
                ">" | ">=" | "<" | "<=" if arr.len() == 3 => {
                    let left = parse_filter_numeric_operand(id, field, &arr[1], true)?;
                    let right = parse_filter_numeric_operand(id, field, &arr[2], false)?;
                    match op {
                        ">" => Ok(BoolExpression::Gt(left, right)),
                        ">=" => Ok(BoolExpression::Gte(left, right)),
                        "<" => Ok(BoolExpression::Lt(left, right)),
                        _ => Ok(BoolExpression::Lte(left, right)),
                    }
                }
                "in" if arr.len() >= 3 => parse_filter_in(id, field, &arr[1], &arr[2..], false),
                "!in" if arr.len() >= 3 => parse_filter_in(id, field, &arr[1], &arr[2..], true),
                _ => parse_bool_condition(id, field, value),
            }
        }
        _ => Err(expr_err(id, field, "style filter")),
    }
}

fn parse_filter_children(
    id: &str,
    field: &'static str,
    values: &[Value],
) -> Result<Vec<BoolExpression>, StyleSpecError> {
    values
        .iter()
        .map(|value| parse_style_filter_inner(id, field, value))
        .collect()
}

fn filter_key(id: &str, field: &'static str, value: &Value) -> Result<String, StyleSpecError> {
    value
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| expr_err(id, field, "filter property key"))
}

fn parse_filter_equality(
    id: &str,
    field: &'static str,
    left: &Value,
    right: &Value,
    negate: bool,
) -> Result<BoolExpression, StyleSpecError> {
    let expr = if let (Ok(a), Ok(b)) = (
        parse_filter_numeric_operand(id, field, left, true),
        parse_filter_numeric_operand(id, field, right, false),
    ) {
        BoolExpression::Eq(a, b)
    } else {
        BoolExpression::StrEq(
            parse_filter_string_operand(id, field, left, true)?,
            parse_filter_string_operand(id, field, right, false)?,
        )
    };
    if negate {
        Ok(BoolExpression::Not(Box::new(expr)))
    } else {
        Ok(expr)
    }
}

fn parse_filter_in(
    id: &str,
    field: &'static str,
    input: &Value,
    candidates: &[Value],
    negate: bool,
) -> Result<BoolExpression, StyleSpecError> {
    let input = parse_filter_string_operand(id, field, input, true)?;
    let comparisons: Result<Vec<_>, _> = candidates
        .iter()
        .map(|candidate| {
            Ok::<BoolExpression, StyleSpecError>(BoolExpression::StrEq(
                input.clone(),
                parse_filter_string_operand(id, field, candidate, false)?,
            ))
        })
        .collect();
    let expr = BoolExpression::Any(comparisons?);
    if negate {
        Ok(BoolExpression::Not(Box::new(expr)))
    } else {
        Ok(expr)
    }
}

fn parse_filter_numeric_operand(
    id: &str,
    field: &'static str,
    value: &Value,
    string_is_property_name: bool,
) -> Result<NumericExpression, StyleSpecError> {
    if string_is_property_name {
        if let Some(key) = value.as_str() {
            return Ok(NumericExpression::CoerceProperty {
                key: key.to_owned(),
                fallback: f64::NAN,
            });
        }
    }
    parse_to_number_input(id, field, value)
}

fn parse_filter_string_operand(
    id: &str,
    field: &'static str,
    value: &Value,
    string_is_property_name: bool,
) -> Result<StringExpression, StyleSpecError> {
    if string_is_property_name {
        if let Some(key) = value.as_str() {
            return Ok(StringExpression::StringifyProperty {
                key: key.to_owned(),
                fallback: String::new(),
            });
        }
    }
    parse_to_string_input(id, field, value)
}

// ---------------------------------------------------------------------------
// Interpolate / Step / Match / Case parsers (f32)
// ---------------------------------------------------------------------------

/// Parse `["interpolate", ["linear"], input, z0, v0, z1, v1, ...]` for f32.
fn parse_interpolate_f32(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<f32>, StyleSpecError> {
    // arr[0] = "interpolate", arr[1] = interpolation type, arr[2] = input, arr[3..] = stop pairs
    if arr.len() < 5 || !(arr.len() - 3).is_multiple_of(2) {
        return Err(expr_err(id, field, "interpolate with even stop pairs"));
    }
    let input = parse_numeric_input(id, field, &arr[2])?;
    let mut stops = Vec::with_capacity((arr.len() - 3) / 2);
    for chunk in arr[3..].chunks(2) {
        let z = chunk[0]
            .as_f64()
            .ok_or_else(|| expr_err(id, field, "interpolate stop zoom"))? as f32;
        let v = chunk[1]
            .as_f64()
            .ok_or_else(|| expr_err(id, field, "interpolate stop value"))? as f32;
        stops.push((z, v));
    }
    Ok(Expression::Interpolate {
        input: Box::new(input),
        stops,
    })
}

/// Parse `["step", input, default, z0, v0, z1, v1, ...]` for f32.
fn parse_step_f32(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<f32>, StyleSpecError> {
    if arr.len() < 3 {
        return Err(expr_err(id, field, "step expression"));
    }
    let input = parse_numeric_input(id, field, &arr[1])?;
    let default = arr[2]
        .as_f64()
        .ok_or_else(|| expr_err(id, field, "step default"))? as f32;
    let mut stops = Vec::new();
    for chunk in arr[3..].chunks(2) {
        if chunk.len() == 2 {
            let z = chunk[0]
                .as_f64()
                .ok_or_else(|| expr_err(id, field, "step threshold"))? as f32;
            let v = chunk[1]
                .as_f64()
                .ok_or_else(|| expr_err(id, field, "step value"))? as f32;
            stops.push((z, v));
        }
    }
    Ok(Expression::Step {
        input: Box::new(input),
        default,
        stops,
    })
}

/// Parse `["case", cond1, val1, ..., fallback]` for f32.
fn parse_case_f32(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<f32>, StyleSpecError> {
    // arr = ["case", cond1, val1, ..., condN, valN, fallback]
    // After "case": (arr.len()-1) interior elements = pairs + 1 fallback → must be odd, i.e. (arr.len()-1) is odd.
    if arr.len() < 4 || (arr.len() - 1).is_multiple_of(2) {
        return Err(expr_err(id, field, "case expression"));
    }
    // Last element is fallback, preceding pairs are (condition, value).
    let fallback = arr[arr.len() - 1]
        .as_f64()
        .ok_or_else(|| expr_err(id, field, "case fallback"))? as f32;
    let mut branches = Vec::new();
    for chunk in arr[1..arr.len() - 1].chunks(2) {
        let cond = parse_bool_condition(id, field, &chunk[0])?;
        let val = chunk[1]
            .as_f64()
            .ok_or_else(|| expr_err(id, field, "case value"))? as f32;
        branches.push((cond, val));
    }
    Ok(Expression::Case { branches, fallback })
}

// ---------------------------------------------------------------------------
// Interpolate / Step / Match / Case parsers (color)
// ---------------------------------------------------------------------------

/// Parse `["interpolate", ["linear"], input, z0, c0, z1, c1, ...]` for colors.
fn parse_interpolate_color(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<[f32; 4]>, StyleSpecError> {
    if arr.len() < 5 || !(arr.len() - 3).is_multiple_of(2) {
        return Err(expr_err(id, field, "interpolate with even stop pairs"));
    }
    let input = parse_numeric_input(id, field, &arr[2])?;
    let mut stops = Vec::with_capacity((arr.len() - 3) / 2);
    for chunk in arr[3..].chunks(2) {
        let z = chunk[0]
            .as_f64()
            .ok_or_else(|| expr_err(id, field, "interpolate stop zoom"))? as f32;
        let c = parse_json_color(id, field, &chunk[1])?;
        stops.push((z, c));
    }
    Ok(Expression::Interpolate {
        input: Box::new(input),
        stops,
    })
}

/// Parse `["step", input, default_color, z0, c0, z1, c1, ...]` for colors.
fn parse_step_color(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<[f32; 4]>, StyleSpecError> {
    if arr.len() < 3 {
        return Err(expr_err(id, field, "step expression"));
    }
    let input = parse_numeric_input(id, field, &arr[1])?;
    let default = parse_json_color(id, field, &arr[2])?;
    let mut stops = Vec::new();
    for chunk in arr[3..].chunks(2) {
        if chunk.len() == 2 {
            let z = chunk[0]
                .as_f64()
                .ok_or_else(|| expr_err(id, field, "step threshold"))? as f32;
            let c = parse_json_color(id, field, &chunk[1])?;
            stops.push((z, c));
        }
    }
    Ok(Expression::Step {
        input: Box::new(input),
        default,
        stops,
    })
}

/// Parse `["match", input, label1, color1, ..., fallback_color]`.
fn parse_match_color(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<[f32; 4]>, StyleSpecError> {
    if arr.len() < 4 {
        return Err(expr_err(id, field, "match expression"));
    }
    let input = parse_string_input(id, field, &arr[1])?;
    let fallback = parse_json_color(id, field, &arr[arr.len() - 1])?;
    let mut cases = Vec::new();
    // arr[2..last-1] are label/value pairs.
    let pairs = &arr[2..arr.len() - 1];
    for chunk in pairs.chunks(2) {
        if chunk.len() == 2 {
            let label = chunk[0]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "match label"))?;
            let color = parse_json_color(id, field, &chunk[1])?;
            cases.push((label.to_owned(), color));
        }
    }
    Ok(Expression::Match {
        input: Box::new(input),
        cases,
        fallback,
    })
}

/// Parse `["case", cond1, color1, ..., fallback_color]`.
fn parse_case_color(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<[f32; 4]>, StyleSpecError> {
    // arr = ["case", cond1, val1, ..., condN, valN, fallback] → need at least 4 elements
    if arr.len() < 4 || (arr.len() - 1).is_multiple_of(2) {
        return Err(expr_err(id, field, "case expression"));
    }
    let fallback = parse_json_color(id, field, &arr[arr.len() - 1])?;
    let mut branches = Vec::new();
    for chunk in arr[1..arr.len() - 1].chunks(2) {
        if chunk.len() == 2 {
            let cond = parse_bool_condition(id, field, &chunk[0])?;
            let color = parse_json_color(id, field, &chunk[1])?;
            branches.push((cond, color));
        }
    }
    Ok(Expression::Case { branches, fallback })
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Parse a color from a JSON value (string or array).
fn parse_json_color(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<[f32; 4], StyleSpecError> {
    match value {
        Value::String(s) => parse_color_string(id, field, s),
        Value::Array(a) => parse_color_array(id, field, a),
        _ => Err(expr_err(id, field, "color value")),
    }
}

/// Build a standardised expression parse error.
fn expr_err(id: &str, field: &'static str, expected: &str) -> StyleSpecError {
    StyleSpecError::InvalidField {
        id: id.to_owned(),
        field,
        expected: Box::leak(format!("expression: {expected}").into_boxed_str()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Feature, FeatureCollection, Geometry, Point};
    use crate::models::{
        ModelAsset, ModelGeometry, ModelGeometryId, ModelMaterialId, ModelNode, ModelNodeId,
        ModelPlacement, ModelPrimitive, ModelScene, ModelSceneId, PbrMaterial,
    };
    use crate::style::{GeoJsonSource, ModelSource, VectorTileSource};
    use crate::tiles::tile_source::{TileResponse, TileSource};
    use rustial_math::{GeoCoord, TileId};

    #[derive(Clone, Default)]
    struct StubTileSource;

    impl TileSource for StubTileSource {
        fn request(&self, _id: TileId) {}
        fn poll(&self) -> Vec<(TileId, Result<TileResponse, crate::TileError>)> {
            Vec::new()
        }
    }

    fn sample_features() -> FeatureCollection {
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::from_lat_lon(51.1, 17.0),
                }),
                properties: HashMap::new(),
            }],
        }
    }

    fn sample_model_asset() -> ModelAsset {
        ModelAsset::new(
            vec![ModelScene {
                name: None,
                roots: vec![ModelNodeId::new(0)],
            }],
            Some(ModelSceneId::new(0)),
            vec![ModelNode {
                name: None,
                local_transform: glam::DMat4::IDENTITY,
                geometry: Some(ModelGeometryId::new(0)),
                children: Vec::new(),
            }],
            vec![ModelGeometry {
                name: None,
                primitives: vec![ModelPrimitive {
                    positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    normals: vec![[0.0, 0.0, 1.0]; 3],
                    tangents: None,
                    texcoords: Vec::new(),
                    colors: Vec::new(),
                    indices: vec![0, 1, 2],
                    material: ModelMaterialId::new(0),
                }],
            }],
            vec![PbrMaterial::default()],
            Vec::new(),
            glam::DMat4::IDENTITY,
        )
        .expect("valid sample model")
    }

    fn production_ingestion_style_json() -> &'static str {
        r##"
                {
                    "version": 8,
                    "name": "production-style",
                    "glyphs": "https://assets.example.test/fonts/{fontstack}/{range}.pbf",
                    "sprite": "https://assets.example.test/sprites/basic",
                    "center": [17.0, 51.1],
                    "zoom": 12,
                    "sources": {
                        "streets": {
                            "type": "vector",
                            "url": "https://tiles.example.test/streets.json",
                            "attribution": "Example Maps",
                            "minzoom": 0,
                            "maxzoom": 14
                        },
                        "places": {
                            "type": "geojson",
                            "data": { "type": "FeatureCollection", "features": [] }
                        }
                    },
                    "layers": [
                        {
                            "id": "labels",
                            "type": "symbol",
                            "source": "streets",
                            "source-layer": "poi",
                            "layout": {
                                "text-field": ["get", "name"],
                                "text-font": ["Noto Sans Regular"],
                                "icon-image": "marker"
                            }
                        },
                        {
                            "id": "places",
                            "type": "circle",
                            "source": "places"
                        }
                    ]
                }
                "##
    }

    #[test]
    fn production_ingestion_preflight_reports_missing_bindings() {
        let spec = parse_style_json(production_ingestion_style_json()).expect("parse spec");
        let report = spec.preflight_ingestion(&StyleIngestionBindings::new());

        assert!(!report.is_runnable());
        assert!(report.missing_count() >= 5);
        assert!(report.missing_requirements().any(|requirement| {
            requirement.kind == StyleIngestionRequirementKind::RuntimeSource
                && requirement.id.as_deref() == Some("streets")
        }));
        assert!(report.missing_requirements().any(|requirement| {
            requirement.kind == StyleIngestionRequirementKind::TileJson
                && requirement.id.as_deref() == Some("streets")
        }));
        assert!(report
            .missing_requirements()
            .any(|requirement| requirement.kind == StyleIngestionRequirementKind::SpriteJson));
        assert!(report
            .missing_requirements()
            .any(|requirement| requirement.kind == StyleIngestionRequirementKind::SpriteImage));
        assert!(report
            .missing_requirements()
            .any(|requirement| requirement.kind == StyleIngestionRequirementKind::CameraState));
        assert!(!report
            .missing_requirements()
            .any(|requirement| requirement.kind == StyleIngestionRequirementKind::GlyphTemplate));
    }

    #[test]
    fn production_ingestion_resolves_when_bindings_are_complete() {
        let bindings = StyleIngestionBindings::new()
            .bind_source(
                "streets",
                StyleSource::VectorTile(VectorTileSource::new(sample_features())),
            )
            .bind_tilejson(
                "streets",
                TileJson::with_tiles(vec!["https://tiles.example.test/{z}/{x}/{y}.pbf".into()]),
            )
            .bind_source(
                "places",
                StyleSource::GeoJson(GeoJsonSource::new(sample_features())),
            )
            .bind_sprite_json()
            .bind_sprite_image()
            .bind_camera_state();

        let result =
            ingest_style_json(production_ingestion_style_json(), &bindings).expect("ingest style");

        assert!(result.report.is_runnable());
        assert_eq!(result.report.missing_count(), 0);
        assert!(result.document.is_some());
    }

    #[test]
    fn parses_and_resolves_style_json() {
        let json = r##"
        {
          "version": 8,
          "projection": { "type": "equirectangular" },
           "terrain": { "source": "dem" },
           "sources": {
             "base": { "type": "raster" },
             "dem": { "type": "raster-dem" },
             "places": { "type": "geojson" },
             "labels": { "type": "vector" },
             "hero": { "type": "model" }
           },
           "layers": [
             { "id": "bg", "type": "background", "paint": { "background-color": "#112233" } },
             { "id": "raster", "type": "raster", "source": "base", "paint": { "raster-opacity": 0.75 } },
             { "id": "fill", "type": "fill", "source": "places", "paint": { "fill-color": "#ff0000" } },
             { "id": "symbol", "type": "symbol", "source": "labels", "layout": { "text-field": "name", "text-size": 18 }, "paint": { "text-color": "#00ff00" } },
             { "id": "model", "type": "model", "source": "hero" }
           ]
        }
        "##;

        let spec = parse_style_json(json).expect("parse spec");
        let mut registry = StyleSourceRegistry::new();
        registry.set_source(
            "base",
            StyleSource::Raster(crate::style::RasterSource::new(|| Box::new(StubTileSource))),
        );
        registry.set_source(
            "dem",
            StyleSource::Terrain(crate::style::TerrainSource::new(|| {
                Box::new(crate::terrain::FlatElevationSource::new(4, 4))
            })),
        );
        registry.set_source(
            "places",
            StyleSource::GeoJson(GeoJsonSource::new(sample_features())),
        );
        registry.set_source(
            "labels",
            StyleSource::VectorTile(VectorTileSource::new(sample_features())),
        );
        registry.set_source(
            "hero",
            StyleSource::Model(ModelSource::new(vec![ModelPlacement::new(
                sample_model_asset(),
                GeoCoord::from_lat_lon(0.0, 0.0),
            )])),
        );

        let document = spec.resolve(&registry).expect("resolve");
        assert_eq!(document.layers().len(), 5);
        assert_eq!(document.terrain_source(), Some("dem"));
        assert_eq!(document.projection(), StyleProjection::Equirectangular);
    }

    #[test]
    fn parses_top_level_string_concat_expression() {
        let expr = string_value_from_json(
            "symbol",
            "text-field",
            &serde_json::json!([
                "concat",
                "Road ",
                ["get", "name"],
                " / ",
                ["upcase", ["get", "class"]]
            ]),
        )
        .expect("parse concat expression");

        let mut properties = HashMap::new();
        properties.insert(
            "name".to_string(),
            crate::geometry::PropertyValue::String("A1".to_string()),
        );
        properties.insert(
            "class".to_string(),
            crate::geometry::PropertyValue::String("primary".to_string()),
        );
        let ctx = crate::expression::ExprEvalContext::with_feature(10.0, &properties);

        assert_eq!(expr.evaluate_with_properties(&ctx), "Road A1 / PRIMARY");
        assert!(expr.is_data_driven());
    }

    #[test]
    fn parses_top_level_to_string_expression() {
        let expr = string_value_from_json(
            "symbol",
            "text-field",
            &serde_json::json!([
                "concat",
                "rank=",
                ["to-string", ["get", "rank"]],
                "; sum=",
                ["to-string", ["+", 2, 3]],
                "; visible=",
                ["to-string", ["has", "rank"]]
            ]),
        )
        .expect("parse to-string expression");

        let mut properties = HashMap::new();
        properties.insert(
            "rank".to_string(),
            crate::geometry::PropertyValue::Number(7.0),
        );
        let ctx = crate::expression::ExprEvalContext::with_feature(10.0, &properties);

        assert_eq!(
            expr.evaluate_with_properties(&ctx),
            "rank=7; sum=5; visible=true"
        );
        assert!(expr.is_data_driven());
    }

    #[test]
    fn parses_top_level_to_number_expression() {
        let expr = f32_value_from_json(
            "circle-radius",
            "circle-radius",
            &serde_json::json!(["+", ["to-number", ["get", "radius"]], ["to-number", true]]),
        )
        .expect("parse to-number expression");

        let mut properties = HashMap::new();
        properties.insert(
            "radius".to_string(),
            crate::geometry::PropertyValue::String("4.5".to_string()),
        );
        let ctx = crate::expression::ExprEvalContext::with_feature(10.0, &properties);

        assert!((expr.evaluate_with_properties(&ctx) - 5.5).abs() < f32::EPSILON);
        assert!(expr.is_data_driven());
    }

    #[test]
    fn parses_projection_from_json_without_layers() {
        let json = r##"
        {
          "version": 8,
          "projection": { "type": "globe" },
           "sources": {},
           "layers": []
         }
         "##;

        let spec = parse_style_json(json).expect("parse spec");
        assert!(matches!(
            spec.projection,
            Some(StyleSpecProjection {
                projection_type: StyleSpecProjectionType::Globe
            })
        ));

        let registry = StyleSourceRegistry::new();
        let document = spec.resolve(&registry).expect("resolve");
        assert_eq!(document.projection(), StyleProjection::Globe);
    }

    #[test]
    fn parses_vertical_perspective_projection_from_json() {
        let json = r##"
        {
          "version": 8,
          "projection": { "type": "vertical-perspective" },
          "sources": {},
          "layers": []
        }
        "##;

        let spec = parse_style_json(json).expect("parse spec");
        assert!(matches!(
            spec.projection,
            Some(StyleSpecProjection {
                projection_type: StyleSpecProjectionType::VerticalPerspective
            })
        ));

        let registry = StyleSourceRegistry::new();
        let document = spec.resolve(&registry).expect("resolve");
        assert_eq!(document.projection(), StyleProjection::VerticalPerspective);
    }

    #[test]
    fn resolves_additional_directional_lights_as_fills() {
        let lights = [
            StyleSpecLight {
                light_type: StyleSpecLightType::Directional,
                properties: StyleSpecLightProperties {
                    direction: Some([210.0, 45.0]),
                    ..Default::default()
                },
            },
            StyleSpecLight {
                light_type: StyleSpecLightType::Directional,
                properties: StyleSpecLightProperties {
                    direction: Some([40.0, 20.0]),
                    intensity: Some(0.25),
                    ..Default::default()
                },
            },
        ];
        let config = resolve_lights(&lights);
        assert_eq!(config.directional.direction, [210.0, 45.0]);
        assert_eq!(config.fills.len(), 1);
        assert_eq!(config.fills[0].direction, [40.0, 20.0]);
        assert_eq!(config.fills[0].intensity, 0.25);
    }

    #[test]
    fn parses_zoom_stop_values_from_json() {
        let json = r##"
        {
          "version": 8,
          "sources": { "places": { "type": "geojson" } },
          "layers": [
            {
              "id": "circles",
              "type": "circle",
              "source": "places",
              "paint": {
                "circle-radius": { "stops": [[5, 4], [10, 12]] },
                "circle-color": { "stops": [[5, "#000000"], [10, "#ffffff"]] }
              }
            }
          ]
        }
        "##;

        let spec = parse_style_json(json).expect("parse spec");
        let mut registry = StyleSourceRegistry::new();
        registry.set_source(
            "places",
            StyleSource::GeoJson(GeoJsonSource::new(sample_features())),
        );
        let document = spec.resolve(&registry).expect("resolve");

        match &document.layers()[0] {
            StyleLayer::Circle(layer) => {
                assert!(matches!(layer.radius, Expression::ZoomStops(_)));
                assert!(matches!(layer.color, Expression::ZoomStops(_)));
            }
            other => panic!("expected circle layer, got {other:?}"),
        }
    }

    #[test]
    fn parses_symbol_overlap_placement_spacing_max_angle_keep_upright_writing_mode_and_offset() {
        let json = r##"
        {
          "version": 8,
          "sources": { "labels": { "type": "vector" } },
          "layers": [
            {
              "id": "symbol",
              "type": "symbol",
              "source": "labels",
              "layout": {
                "symbol-placement": "line",
                "text-allow-overlap": true,
                "icon-allow-overlap": false,
                "text-optional": true,
                "icon-optional": false,
                "text-ignore-placement": true,
                "icon-ignore-placement": false,
                "text-radial-offset": 2,
                "text-anchor": "top-right",
                "text-justify": "auto",
                "text-transform": "uppercase",
                "text-max-width": 8,
                "text-line-height": 1.5,
                "text-letter-spacing": 0.25,
                "icon-text-fit": "both",
                "icon-text-fit-padding": [1, 2, 3, 4],
                "text-variable-anchor-offset": ["top", [1, 2], "bottom", [3, 4]],
                "symbol-sort-key": 7,
                "symbol-spacing": 320,
                "text-max-angle": 90,
                "text-keep-upright": false,
                "text-field": "name",
                "text-variable-anchor": ["center", "top"],
                "text-writing-mode": "vertical",
                "text-offset": [1, 2]
              }
            }
          ]
        }
        "##;

        let spec = parse_style_json(json).expect("parse spec");
        let mut registry = StyleSourceRegistry::new();
        registry.set_source(
            "labels",
            StyleSource::VectorTile(VectorTileSource::new(sample_features())),
        );
        let document = spec.resolve(&registry).expect("resolve");

        match &document.layers()[0] {
            StyleLayer::Symbol(layer) => {
                assert_eq!(
                    layer.text_allow_overlap.as_ref().map(Expression::evaluate),
                    Some(true)
                );
                assert_eq!(
                    layer.icon_allow_overlap.as_ref().map(Expression::evaluate),
                    Some(false)
                );
                assert_eq!(
                    layer.text_optional.as_ref().map(Expression::evaluate),
                    Some(true)
                );
                assert_eq!(
                    layer.icon_optional.as_ref().map(Expression::evaluate),
                    Some(false)
                );
                assert_eq!(
                    layer
                        .text_ignore_placement
                        .as_ref()
                        .map(Expression::evaluate),
                    Some(true)
                );
                assert_eq!(
                    layer
                        .icon_ignore_placement
                        .as_ref()
                        .map(Expression::evaluate),
                    Some(false)
                );
                assert_eq!(
                    layer.radial_offset.as_ref().map(Expression::evaluate),
                    Some(2.0)
                );
                assert_eq!(layer.anchor, SymbolAnchor::TopRight);
                assert_eq!(layer.justify.evaluate(), SymbolTextJustify::Auto);
                assert_eq!(layer.transform.evaluate(), SymbolTextTransform::Uppercase);
                assert_eq!(
                    layer.max_width.as_ref().map(Expression::evaluate),
                    Some(8.0)
                );
                assert_eq!(
                    layer.line_height.as_ref().map(Expression::evaluate),
                    Some(1.5)
                );
                assert_eq!(
                    layer.letter_spacing.as_ref().map(Expression::evaluate),
                    Some(0.25)
                );
                assert_eq!(layer.icon_text_fit.evaluate(), SymbolIconTextFit::Both);
                assert_eq!(layer.icon_text_fit_padding, [1.0, 2.0, 3.0, 4.0]);
                assert_eq!(
                    layer.variable_anchor_offsets,
                    Some(vec![
                        (SymbolAnchor::Top, [1.0, 2.0]),
                        (SymbolAnchor::Bottom, [3.0, 4.0]),
                    ])
                );
                assert_eq!(layer.sort_key.as_ref().map(Expression::evaluate), Some(7.0));
                assert_eq!(layer.placement, SymbolPlacement::Line);
                assert_eq!(layer.spacing.evaluate(), 320.0);
                assert_eq!(layer.max_angle.evaluate(), 90.0);
                assert!(!layer.keep_upright.evaluate());
                assert_eq!(
                    layer.variable_anchors,
                    vec![SymbolAnchor::Center, SymbolAnchor::Top]
                );
                assert_eq!(layer.writing_mode, SymbolWritingMode::Vertical);
                assert_eq!(layer.offset, [1.0, 2.0]);
            }
            other => panic!("expected symbol layer, got {other:?}"),
        }
    }

    #[test]
    fn parses_source_layer_for_vector_style_layers() {
        let json = r##"
        {
          "version": 8,
          "sources": { "labels": { "type": "vector" } },
          "layers": [
            {
              "id": "roads",
              "type": "line",
              "source": "labels",
              "source-layer": "transport"
            }
          ]
        }
        "##;

        let spec = parse_style_json(json).expect("parse spec");
        assert_eq!(spec.layers.len(), 1);
        assert_eq!(spec.layers[0].source_layer.as_deref(), Some("transport"));

        let mut registry = StyleSourceRegistry::new();
        let mut source_layers = HashMap::new();
        source_layers.insert(
            "transport".to_string(),
            FeatureCollection {
                features: vec![Feature {
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(1.0, 2.0),
                    }),
                    properties: HashMap::new(),
                }],
            },
        );
        registry.set_source(
            "labels",
            StyleSource::VectorTile(VectorTileSource::from_source_layers(source_layers)),
        );

        let document = spec.resolve(&registry).expect("resolve");
        match &document.layers()[0] {
            StyleLayer::Line(layer) => {
                assert_eq!(layer.source_layer.as_deref(), Some("transport"));
            }
            other => panic!("expected line layer, got {other:?}"),
        }
    }

    #[test]
    fn parses_and_applies_style_filters_to_vector_runtime_layers() {
        let json = r##"
        {
          "version": 8,
          "sources": { "roads": { "type": "vector" } },
          "layers": [
            {
              "id": "primary-roads",
              "type": "line",
              "source": "roads",
              "filter": ["all", ["==", ["get", "class"], "primary"], [">=", ["get", "lanes"], 2]]
            }
          ]
        }
        "##;

        let spec = parse_style_json(json).expect("parse spec");
        let mut registry = StyleSourceRegistry::new();
        let mut primary = Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::from_lat_lon(1.0, 2.0),
            }),
            properties: HashMap::new(),
        };
        primary.properties.insert(
            "class".to_owned(),
            crate::geometry::PropertyValue::String("primary".to_owned()),
        );
        primary.properties.insert(
            "lanes".to_owned(),
            crate::geometry::PropertyValue::Number(3.0),
        );
        let mut secondary = primary.clone();
        secondary.properties.insert(
            "class".to_owned(),
            crate::geometry::PropertyValue::String("secondary".to_owned()),
        );
        registry.set_source(
            "roads",
            StyleSource::VectorTile(VectorTileSource::new(FeatureCollection {
                features: vec![primary, secondary],
            })),
        );

        let document = spec.resolve(&registry).expect("resolve");
        assert!(document.layers()[0].meta().filter.is_some());
        let runtime = document.to_runtime_layers().expect("runtime layers");
        let vector = runtime[0]
            .as_any()
            .downcast_ref::<crate::layers::VectorLayer>()
            .expect("vector layer");
        assert_eq!(vector.features.features.len(), 1);
        assert_eq!(
            vector.features.features[0].properties.get("class"),
            Some(&crate::geometry::PropertyValue::String(
                "primary".to_owned()
            ))
        );
    }

    #[test]
    fn resolves_source_options_to_runtime_source_state() {
        let json = r##"
        {
          "version": 8,
          "sources": {
            "tiles": { "type": "vector", "minzoom": 3, "maxzoom": 12 },
            "points": { "type": "geojson", "cluster": true, "clusterMaxZoom": 10, "clusterRadius": 42 }
          },
          "layers": []
        }
        "##;

        let spec = parse_style_json(json).expect("parse spec");
        let mut registry = StyleSourceRegistry::new();
        registry.set_source(
            "tiles",
            StyleSource::VectorTile(VectorTileSource::new(sample_features())),
        );
        registry.set_source(
            "points",
            StyleSource::GeoJson(GeoJsonSource::new(sample_features())),
        );

        let document = spec.resolve(&registry).expect("resolve");
        match document.source("tiles") {
            Some(StyleSource::VectorTile(source)) => {
                assert_eq!(source.selection.source_min_zoom, 3);
                assert_eq!(source.selection.source_max_zoom, 12);
            }
            other => panic!("expected vector source, got {other:?}"),
        }
        match document.source("points") {
            Some(StyleSource::GeoJson(source)) => assert!(source.is_clustered()),
            other => panic!("expected geojson source, got {other:?}"),
        }
    }

    // -----------------------------------------------------------------------
    // Expression JSON parsing tests
    // -----------------------------------------------------------------------

    #[test]
    fn f32_expression_interpolate_on_zoom() {
        let json = r##"
        {
          "version": 8,
          "sources": { "s": { "type": "vector" } },
          "layers": [
            {
              "id": "l",
              "type": "line",
              "source": "s",
              "paint": {
                "line-width": ["interpolate", ["linear"], ["zoom"], 0, 1, 20, 10]
              }
            }
          ]
        }
        "##;
        let spec = parse_style_json(json).expect("parse");
        let mut registry = StyleSourceRegistry::new();
        registry.set_source(
            "s",
            StyleSource::VectorTile(VectorTileSource::new(sample_features())),
        );
        let doc = spec.resolve(&registry).expect("resolve");
        match &doc.layers()[0] {
            StyleLayer::Line(layer) => {
                let ctx = crate::style::StyleEvalContext::new(10.0);
                let width = layer.width.evaluate_with_context(ctx);
                assert!((width - 5.5).abs() < 0.1, "expected ~5.5, got {width}");
            }
            other => panic!("expected line, got {other:?}"),
        }
    }

    #[test]
    fn f32_expression_step_on_zoom() {
        let json = r##"
        {
          "version": 8,
          "sources": { "s": { "type": "vector" } },
          "layers": [
            {
              "id": "l",
              "type": "circle",
              "source": "s",
              "paint": {
                "circle-radius": ["step", ["zoom"], 2, 5, 4, 10, 8]
              }
            }
          ]
        }
        "##;
        let spec = parse_style_json(json).expect("parse");
        let mut registry = StyleSourceRegistry::new();
        registry.set_source(
            "s",
            StyleSource::VectorTile(VectorTileSource::new(sample_features())),
        );
        let doc = spec.resolve(&registry).expect("resolve");
        match &doc.layers()[0] {
            StyleLayer::Circle(layer) => {
                use crate::expression::ExprEvalContext;
                // Below first stop
                assert!(
                    (layer.radius.eval_full(&ExprEvalContext::zoom_only(3.0)) - 2.0).abs()
                        < f32::EPSILON
                );
                // At first stop
                assert!(
                    (layer.radius.eval_full(&ExprEvalContext::zoom_only(5.0)) - 4.0).abs()
                        < f32::EPSILON
                );
                // Between stops
                assert!(
                    (layer.radius.eval_full(&ExprEvalContext::zoom_only(7.0)) - 4.0).abs()
                        < f32::EPSILON
                );
                // At second stop
                assert!(
                    (layer.radius.eval_full(&ExprEvalContext::zoom_only(10.0)) - 8.0).abs()
                        < f32::EPSILON
                );
                // Above all stops
                assert!(
                    (layer.radius.eval_full(&ExprEvalContext::zoom_only(15.0)) - 8.0).abs()
                        < f32::EPSILON
                );
            }
            other => panic!("expected circle, got {other:?}"),
        }
    }

    #[test]
    fn color_expression_match_on_property() {
        let json = r##"
        {
          "version": 8,
          "sources": { "s": { "type": "vector" } },
          "layers": [
            {
              "id": "l",
              "type": "fill",
              "source": "s",
              "paint": {
                "fill-color": ["match", ["get", "type"], "residential", "#0000ff", "commercial", "#ff0000", "#888888"]
              }
            }
          ]
        }
        "##;
        let spec = parse_style_json(json).expect("parse");
        let mut registry = StyleSourceRegistry::new();
        registry.set_source(
            "s",
            StyleSource::VectorTile(VectorTileSource::new(sample_features())),
        );
        let doc = spec.resolve(&registry).expect("resolve");
        match &doc.layers()[0] {
            StyleLayer::Fill(layer) => {
                use crate::expression::ExprEvalContext;
                use crate::geometry::PropertyValue;

                let mut props = std::collections::HashMap::new();
                props.insert(
                    "type".to_string(),
                    PropertyValue::String("residential".to_string()),
                );
                let ctx = ExprEvalContext::with_feature(10.0, &props);
                let color = layer.fill_color.eval_full(&ctx);
                assert!((color[0] - 0.0).abs() < 0.01);
                assert!((color[2] - 1.0).abs() < 0.01);

                props.insert(
                    "type".to_string(),
                    PropertyValue::String("commercial".to_string()),
                );
                let ctx = ExprEvalContext::with_feature(10.0, &props);
                let color = layer.fill_color.eval_full(&ctx);
                assert!((color[0] - 1.0).abs() < 0.01);
                assert!((color[2] - 0.0).abs() < 0.01);

                // fallback
                props.insert(
                    "type".to_string(),
                    PropertyValue::String("industrial".to_string()),
                );
                let ctx = ExprEvalContext::with_feature(10.0, &props);
                let color = layer.fill_color.eval_full(&ctx);
                assert!((color[0] - 0.533).abs() < 0.01);
            }
            other => panic!("expected fill, got {other:?}"),
        }
    }

    #[test]
    fn f32_expression_get_property() {
        let json = r##"
        {
          "version": 8,
          "sources": { "s": { "type": "vector" } },
          "layers": [
            {
              "id": "l",
              "type": "fill-extrusion",
              "source": "s",
              "paint": {
                "fill-extrusion-height": ["get", "height"],
                "fill-extrusion-base": ["get", "base"]
              }
            }
          ]
        }
        "##;
        let spec = parse_style_json(json).expect("parse");
        let mut registry = StyleSourceRegistry::new();
        registry.set_source(
            "s",
            StyleSource::VectorTile(VectorTileSource::new(sample_features())),
        );
        let doc = spec.resolve(&registry).expect("resolve");
        match &doc.layers()[0] {
            StyleLayer::FillExtrusion(layer) => {
                use crate::expression::ExprEvalContext;
                use crate::geometry::PropertyValue;
                let mut props = std::collections::HashMap::new();
                props.insert("height".to_string(), PropertyValue::Number(50.0));
                props.insert("base".to_string(), PropertyValue::Number(10.0));
                let ctx = ExprEvalContext::with_feature(14.0, &props);
                assert!((layer.height.eval_full(&ctx) - 50.0).abs() < f32::EPSILON);
                assert!((layer.base.eval_full(&ctx) - 10.0).abs() < f32::EPSILON);
            }
            other => panic!("expected fill-extrusion, got {other:?}"),
        }
    }

    #[test]
    fn f32_expression_case_with_comparison() {
        let json = r##"
        {
          "version": 8,
          "sources": { "s": { "type": "vector" } },
          "layers": [
            {
              "id": "l",
              "type": "line",
              "source": "s",
              "paint": {
                "line-width": ["case", [">", ["get", "lanes"], 2], 8, 2]
              }
            }
          ]
        }
        "##;
        let spec = parse_style_json(json).expect("parse");
        let mut registry = StyleSourceRegistry::new();
        registry.set_source(
            "s",
            StyleSource::VectorTile(VectorTileSource::new(sample_features())),
        );
        let doc = spec.resolve(&registry).expect("resolve");
        match &doc.layers()[0] {
            StyleLayer::Line(layer) => {
                use crate::expression::ExprEvalContext;
                use crate::geometry::PropertyValue;

                // lanes = 4 > 2, so width = 8
                let mut props = std::collections::HashMap::new();
                props.insert("lanes".to_string(), PropertyValue::Number(4.0));
                let ctx = ExprEvalContext::with_feature(14.0, &props);
                assert!((layer.width.eval_full(&ctx) - 8.0).abs() < f32::EPSILON);

                // lanes = 1, not > 2, so width = 2 (fallback)
                props.insert("lanes".to_string(), PropertyValue::Number(1.0));
                let ctx = ExprEvalContext::with_feature(14.0, &props);
                assert!((layer.width.eval_full(&ctx) - 2.0).abs() < f32::EPSILON);
            }
            other => panic!("expected line, got {other:?}"),
        }
    }

    #[test]
    fn style_compatibility_matrix_doc_is_current() {
        let docs = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../docs/reference/style-spec-compatibility.md"
        ));
        assert_eq!(
            docs.replace("\r\n", "\n"),
            style_spec_compatibility_matrix_markdown()
        );
    }

    #[test]
    fn audits_real_mapbox_style_fixture_without_rejections() {
        // Vendored inline Mapbox-format render-test style (modeled on the
        // upstream `zoom-visibility/in-range` fixture). Kept self-contained
        // rather than reading the gitignored `resources/mapbox-gl-js` checkout,
        // so the audit contract builds and runs without any external fixture.
        let json = r##"
                {
                    "version": 8,
                    "name": "zoom-visibility-in-range",
                    "metadata": { "test": "render/zoom-visibility/in-range" },
                    "sprite": "https://example.test/sprite",
                    "glyphs": "https://example.test/fonts/{fontstack}/{range}.pbf",
                    "sources": {
                        "geojson": {
                            "type": "geojson",
                            "data": { "type": "FeatureCollection", "features": [] }
                        }
                    },
                    "layers": [
                        {
                            "id": "background",
                            "type": "background",
                            "paint": { "background-color": "#101418" }
                        },
                        {
                            "id": "water",
                            "type": "fill",
                            "source": "geojson",
                            "paint": {
                                "fill-color": "#1b3a5b",
                                "fill-opacity": 0.8
                            }
                        }
                    ]
                }
                "##;

        let report = audit_style_json_compatibility(json).expect("audit fixture");
        assert!(report.has_status(StyleCompatibilityStatus::Supported));
        assert!(report.has_status(StyleCompatibilityStatus::IgnoredWithWarning));
        assert!(!report.has_status(StyleCompatibilityStatus::Rejected));
    }

    #[test]
    fn audits_maplibre_mapbox_degradation_contract() {
        let json = r##"
                {
                    "version": 8,
                    "name": "compatibility-fixture",
                    "sprite": "https://example.test/sprite",
                    "glyphs": "https://example.test/fonts/{fontstack}/{range}.pbf",
                    "imports": [{ "id": "basemap", "url": "mapbox://styles/mapbox/standard" }],
                    "sources": {
                        "roads": {
                            "type": "vector",
                            "url": "mapbox://mapbox.mapbox-streets-v8"
                        }
                    },
                    "layers": [
                        {
                            "id": "road-casing",
                            "type": "line",
                            "source": "roads",
                            "source-layer": "road",
                            "filter": ["==", ["get", "class"], "primary"],
                            "layout": {
                                "line-cap": "round"
                            },
                            "paint": {
                                "line-color": ["interpolate", ["linear"], ["zoom"], 5, "#888888", 14, "#ffffff"],
                                "line-width": ["unsupported-op", ["zoom"]]
                            }
                        }
                    ]
                }
                "##;

        let report = audit_style_json_compatibility(json).expect("audit fixture");
        assert!(report.has_status(StyleCompatibilityStatus::Supported));
        assert!(report.has_status(StyleCompatibilityStatus::IgnoredWithWarning));
        assert!(report.has_status(StyleCompatibilityStatus::Planned));
        assert!(report.has_status(StyleCompatibilityStatus::Rejected));
        assert!(report
            .findings
            .iter()
            .any(|finding| finding.item == "filter"
                && finding.status == StyleCompatibilityStatus::Supported));
        assert!(report.findings.iter().any(|finding| {
            finding.item == "unsupported-op" && finding.status == StyleCompatibilityStatus::Rejected
        }));
    }
}
