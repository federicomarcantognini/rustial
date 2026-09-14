//! Style document and MapStyle runtime wrapper.

use super::error::{StyleError, StyleSourceId};
use super::eval::{StyleEvalContext, StyleProjection};
use super::fog::FogConfig;
use super::layers::{slot_rank, LayerSlot, StyleLayer};
use super::lighting::LightConfig;
use super::sky::SkyConfig;
use super::sources::StyleSource;
use super::transition::TransitionSpec;
use super::weather::PrecipitationConfig;
use crate::layer::Layer;
use crate::terrain::TerrainConfig;
use std::collections::HashMap;

/// A style document containing source registry, ordered layers, and optional terrain source.
#[derive(Debug, Default)]
pub struct StyleDocument {
    sources: HashMap<StyleSourceId, StyleSource>,
    layers: Vec<StyleLayer>,
    terrain_source: Option<StyleSourceId>,
    projection: StyleProjection,
    fog: Option<FogConfig>,
    lights: Option<LightConfig>,
    sky: Option<SkyConfig>,
    rain: Option<PrecipitationConfig>,
    snow: Option<PrecipitationConfig>,
    /// Global default transition timing.
    ///
    /// Per-layer `StyleLayerMeta::transition` overrides this.
    /// Matches Mapbox GL JS root `"transition"` object.
    transition: TransitionSpec,
}

impl StyleDocument {
    /// Create an empty style document.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a named source.
    pub fn add_source(
        &mut self,
        id: impl Into<String>,
        source: StyleSource,
    ) -> Result<(), StyleError> {
        let id = id.into();
        if self.sources.contains_key(&id) {
            return Err(StyleError::DuplicateSourceId(id));
        }
        self.sources.insert(id, source);
        Ok(())
    }

    /// Upsert a named source.
    pub fn set_source(&mut self, id: impl Into<String>, source: StyleSource) {
        self.sources.insert(id.into(), source);
    }

    /// Remove a source, returning it if present.
    pub fn remove_source(&mut self, id: &str) -> Option<StyleSource> {
        if self.terrain_source.as_deref() == Some(id) {
            self.terrain_source = None;
        }
        self.sources.remove(id)
    }

    /// Look up a source by id.
    pub fn source(&self, id: &str) -> Option<&StyleSource> {
        self.sources.get(id)
    }

    /// Iterate registered sources.
    pub fn sources(&self) -> impl Iterator<Item = (&str, &StyleSource)> {
        self.sources
            .iter()
            .map(|(id, source)| (id.as_str(), source))
    }

    /// Set the terrain source id used to configure `MapState` terrain.
    pub fn set_terrain_source(&mut self, source_id: Option<impl Into<String>>) {
        self.terrain_source = source_id.map(Into::into);
    }

    /// Return the configured terrain source id, if any.
    pub fn terrain_source(&self) -> Option<&str> {
        self.terrain_source.as_deref()
    }

    /// Set the top-level style projection.
    pub fn set_projection(&mut self, projection: StyleProjection) {
        self.projection = projection;
    }

    /// Return the top-level style projection.
    pub fn projection(&self) -> StyleProjection {
        self.projection
    }

    /// Set the fog/atmosphere configuration.
    pub fn set_fog(&mut self, fog: Option<FogConfig>) {
        self.fog = fog;
    }

    /// Return the fog/atmosphere configuration, if any.
    pub fn fog(&self) -> Option<&FogConfig> {
        self.fog.as_ref()
    }

    /// Set the lighting configuration.
    pub fn set_lights(&mut self, lights: Option<LightConfig>) {
        self.lights = lights;
    }

    /// Return the lighting configuration, if any.
    pub fn lights(&self) -> Option<&LightConfig> {
        self.lights.as_ref()
    }

    /// Set the sky / atmosphere configuration.
    pub fn set_sky(&mut self, sky: Option<SkyConfig>) {
        self.sky = sky;
    }

    /// Return the sky / atmosphere configuration, if any.
    pub fn sky(&self) -> Option<&SkyConfig> {
        self.sky.as_ref()
    }

    /// Set the rain precipitation configuration.
    pub fn set_rain(&mut self, rain: Option<PrecipitationConfig>) {
        self.rain = rain;
    }

    /// Return the rain precipitation configuration, if any.
    pub fn rain(&self) -> Option<&PrecipitationConfig> {
        self.rain.as_ref()
    }

    /// Set the snow precipitation configuration.
    pub fn set_snow(&mut self, snow: Option<PrecipitationConfig>) {
        self.snow = snow;
    }

    /// Return the snow precipitation configuration, if any.
    pub fn snow(&self) -> Option<&PrecipitationConfig> {
        self.snow.as_ref()
    }

    /// Set the global default transition timing.
    pub fn set_transition(&mut self, spec: TransitionSpec) {
        self.transition = spec;
    }

    /// Return the global default transition timing.
    pub fn transition(&self) -> TransitionSpec {
        self.transition
    }

    /// Append a style layer to the ordered layer stack.
    ///
    /// If the layer's `meta.slot` is set, the layer is inserted in
    /// slot order: `Bottom` → `Middle` → `Top` → un-slotted. Within a
    /// slot, insertion order is preserved. If `meta.slot` is `None`,
    /// the layer is appended to the end of the stack (preserving the
    /// pre-slot behaviour).
    pub fn add_layer(&mut self, layer: StyleLayer) -> Result<(), StyleError> {
        if self
            .layers
            .iter()
            .any(|existing| existing.id() == layer.id())
        {
            return Err(StyleError::DuplicateLayerId(layer.id().to_owned()));
        }
        let slot = layer.meta().slot;
        match slot {
            None => self.layers.push(layer),
            Some(_) => {
                let rank = slot_rank(slot);
                // Insert before the first existing layer whose rank is
                // strictly greater (i.e. at the end of equal-rank run).
                let idx = self
                    .layers
                    .iter()
                    .position(|l| slot_rank(l.meta().slot) > rank)
                    .unwrap_or(self.layers.len());
                self.layers.insert(idx, layer);
            }
        }
        Ok(())
    }

    /// Append a style layer into the given slot.
    ///
    /// Convenience over [`StyleDocument::add_layer`] that sets
    /// `layer.meta.slot = Some(slot)` before insertion.
    pub fn add_layer_in_slot(
        &mut self,
        mut layer: StyleLayer,
        slot: LayerSlot,
    ) -> Result<(), StyleError> {
        layer.meta_mut().slot = Some(slot);
        self.add_layer(layer)
    }

    /// Return the slot (if any) a layer is assigned to.
    pub fn layer_slot(&self, layer_id: &str) -> Option<LayerSlot> {
        self.layer(layer_id).and_then(|l| l.meta().slot)
    }

    /// Iterate over layer ids in the given slot, in insertion order.
    pub fn layer_ids_in_slot(&self, slot: LayerSlot) -> Vec<&str> {
        self.layers
            .iter()
            .filter(|l| l.meta().slot == Some(slot))
            .map(|l| l.id())
            .collect()
    }

    /// Insert a style layer before another style layer id.
    pub fn insert_layer_before(
        &mut self,
        before_id: &str,
        layer: StyleLayer,
    ) -> Result<(), StyleError> {
        if self
            .layers
            .iter()
            .any(|existing| existing.id() == layer.id())
        {
            return Err(StyleError::DuplicateLayerId(layer.id().to_owned()));
        }
        if let Some(index) = self.layer_index(before_id) {
            self.layers.insert(index, layer);
        } else {
            self.layers.push(layer);
        }
        Ok(())
    }

    /// Move an existing style layer before another style layer.
    pub fn move_layer_before(&mut self, layer_id: &str, before_id: &str) -> bool {
        let Some(from) = self.layer_index(layer_id) else {
            return false;
        };
        let layer = self.layers.remove(from);
        let to = self.layer_index(before_id).unwrap_or(self.layers.len());
        self.layers.insert(to, layer);
        true
    }

    /// Remove a style layer by id.
    pub fn remove_layer(&mut self, layer_id: &str) -> Option<StyleLayer> {
        self.layer_index(layer_id)
            .map(|index| self.layers.remove(index))
    }

    /// Get a style layer by id.
    pub fn layer(&self, layer_id: &str) -> Option<&StyleLayer> {
        self.layers.iter().find(|layer| layer.id() == layer_id)
    }

    /// Get a mutable style layer by id.
    pub fn layer_mut(&mut self, layer_id: &str) -> Option<&mut StyleLayer> {
        self.layers.iter_mut().find(|layer| layer.id() == layer_id)
    }

    /// Iterate style layers in render order.
    pub fn layers(&self) -> &[StyleLayer] {
        &self.layers
    }

    /// Evaluate the style document to a concrete runtime layer stack.
    pub fn to_runtime_layers(&self) -> Result<Vec<Box<dyn Layer>>, StyleError> {
        self.to_runtime_layers_with_context(StyleEvalContext::default())
    }

    /// Evaluate the style document to a concrete runtime layer stack using a context.
    pub fn to_runtime_layers_with_context(
        &self,
        ctx: StyleEvalContext,
    ) -> Result<Vec<Box<dyn Layer>>, StyleError> {
        self.layers
            .iter()
            .map(|layer| layer.to_runtime_layer_with_context(&self.sources, ctx))
            .collect()
    }

    /// Evaluate the configured terrain source to a concrete terrain config.
    pub fn to_terrain_config(&self) -> Result<Option<(TerrainConfig, usize)>, StyleError> {
        let Some(source_id) = self.terrain_source.as_deref() else {
            return Ok(None);
        };
        let Some(source) = self.sources.get(source_id) else {
            return Err(StyleError::MissingSource(source_id.to_owned()));
        };
        match source {
            StyleSource::Terrain(terrain) => {
                Ok(Some((terrain.to_terrain_config(), terrain.cache_capacity)))
            }
            other => Err(StyleError::SourceKindMismatch {
                layer_id: "<terrain>".to_owned(),
                source_id: source_id.to_owned(),
                expected: "terrain",
                actual: other.kind_name(),
            }),
        }
    }

    fn layer_index(&self, layer_id: &str) -> Option<usize> {
        self.layers.iter().position(|layer| layer.id() == layer_id)
    }

    /// Return `true` if any style layer or terrain configuration uses the
    /// given source id.
    pub fn source_is_used(&self, source_id: &str) -> bool {
        self.terrain_source.as_deref() == Some(source_id)
            || self.layers.iter().any(|layer| layer.uses_source(source_id))
    }

    /// Return the ordered list of style layer ids that reference the given
    /// source id.
    pub fn layer_ids_using_source(&self, source_id: &str) -> Vec<&str> {
        self.layers
            .iter()
            .filter(|layer| layer.uses_source(source_id))
            .map(|layer| layer.id())
            .collect()
    }
}

/// Mutable runtime wrapper around a [`StyleDocument`].
#[derive(Debug, Default)]
pub struct MapStyle {
    document: StyleDocument,
}

impl MapStyle {
    /// Create an empty map style.
    pub fn new() -> Self {
        Self::default()
    }

    /// Wrap an existing style document.
    pub fn from_document(document: StyleDocument) -> Self {
        Self { document }
    }

    /// Access the underlying document.
    pub fn document(&self) -> &StyleDocument {
        &self.document
    }

    /// Mutable access to the underlying document.
    pub fn document_mut(&mut self) -> &mut StyleDocument {
        &mut self.document
    }

    /// Consume and return the underlying document.
    pub fn into_document(self) -> StyleDocument {
        self.document
    }
}
