//! Runtime source registry and production ingestion preflight.

use super::*;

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
    pub(super) fn for_document(
        document: &StyleSpecDocument,
        bindings: &StyleIngestionBindings,
    ) -> Self {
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
