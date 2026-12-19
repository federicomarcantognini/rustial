//! Layer system for the map engine.

mod background_layer;
mod dynamic_image_overlay_layer;
mod hillshade_layer;
mod image_overlay_layer;
mod map_label;
mod model_layer;
mod pick_geometry_layer;
mod tile_layer;
mod vector_layer;

pub use background_layer::BackgroundLayer;
pub use dynamic_image_overlay_layer::{
    CallbackFrameProvider, DynamicImageOverlayLayer, FrameData, FrameProvider, FrameProviderFactory,
};
pub use hillshade_layer::{HillshadeLayer, HillshadeParams};
pub use image_overlay_layer::{ImageOverlayData, ImageOverlayLayer};
pub use map_label::{MapLabel, MapLabelError, MapLabelLayer};
pub use model_layer::ModelLayer;
pub use pick_geometry_layer::PickGeometryLayer;
pub use tile_layer::TileLayer;
pub(crate) use vector_layer::elevation_samples_fingerprint;
pub use vector_layer::{
    line_label_metrics_cache_diagnostics, reset_line_label_metrics_cache_diagnostics,
    CircleInstanceData, FeatureProvenance, LineCap, LineJoin, LineLabelMetricsCacheDiagnostics,
    Opacity, Paint, PatternImage, VectorEditBatch, VectorEditBatchResult,
    VectorEditTransactionResult, VectorElevationMode, VectorFeatureEdit, VectorFeatureEditError,
    VectorFeatureEditSummary, VectorLayer, VectorLayerSnapshot, VectorLayerSnapshotError,
    VectorMeshData, VectorRenderMode, VectorStyle, Width,
};

/// An ordered stack of map layers, rendered bottom-to-top.
pub struct LayerStack {
    layers: Vec<Box<dyn crate::layer::Layer>>,
}

impl LayerStack {
    /// Create an empty layer stack.
    pub fn new() -> Self {
        Self { layers: Vec::new() }
    }

    /// Create a layer stack from an existing vector of layers.
    pub fn from_vec(layers: Vec<Box<dyn crate::layer::Layer>>) -> Self {
        Self { layers }
    }

    /// Add a layer on top of the stack.
    pub fn push(&mut self, layer: Box<dyn crate::layer::Layer>) {
        self.layers.push(layer);
    }

    /// Insert a layer at a specific index (0 = bottom).
    pub fn insert(&mut self, index: usize, layer: Box<dyn crate::layer::Layer>) {
        let idx = index.min(self.layers.len());
        self.layers.insert(idx, layer);
    }

    /// Remove a layer by index. Returns it if valid.
    pub fn remove(&mut self, index: usize) -> Option<Box<dyn crate::layer::Layer>> {
        if index < self.layers.len() {
            Some(self.layers.remove(index))
        } else {
            None
        }
    }

    /// Remove a layer by name. Returns it if found.
    pub fn remove_by_name(&mut self, name: &str) -> Option<Box<dyn crate::layer::Layer>> {
        if let Some(idx) = self.layers.iter().position(|l| l.name() == name) {
            Some(self.layers.remove(idx))
        } else {
            None
        }
    }

    /// Remove all layers whose names start with `prefix`, preserving the
    /// relative order of remaining layers.
    ///
    /// Returns removed layers in their original bottom-to-top order.
    pub fn remove_prefix(&mut self, prefix: &str) -> Vec<Box<dyn crate::layer::Layer>> {
        let mut removed = Vec::new();
        let mut kept = Vec::with_capacity(self.layers.len());
        for layer in self.layers.drain(..) {
            if layer.name().starts_with(prefix) {
                removed.push(layer);
            } else {
                kept.push(layer);
            }
        }
        self.layers = kept;
        removed
    }

    /// Move a layer up (toward the top of the stack / rendered last).
    ///
    /// Returns `true` if the layer was moved.
    pub fn move_up(&mut self, index: usize) -> bool {
        if index + 1 < self.layers.len() {
            self.layers.swap(index, index + 1);
            true
        } else {
            false
        }
    }

    /// Move a layer down (toward the bottom of the stack / rendered first).
    ///
    /// Returns `true` if the layer was moved.
    pub fn move_down(&mut self, index: usize) -> bool {
        if index > 0 && index < self.layers.len() {
            self.layers.swap(index, index - 1);
            true
        } else {
            false
        }
    }

    /// Find a layer by name and return its index.
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.layers.iter().position(|l| l.name() == name)
    }

    /// Get a layer by index.
    pub fn get(&self, index: usize) -> Option<&dyn crate::layer::Layer> {
        self.layers.get(index).map(|l| l.as_ref())
    }

    /// Get a layer mutably by index.
    pub fn get_mut(&mut self, index: usize) -> Option<&mut Box<dyn crate::layer::Layer>> {
        self.layers.get_mut(index)
    }

    /// Number of layers.
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// Whether there are no layers.
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Iterate layers bottom-to-top.
    pub fn iter(&self) -> impl Iterator<Item = &dyn crate::layer::Layer> + '_ {
        self.layers.iter().map(|l| l.as_ref())
    }

    /// Iterate layers mutably.
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, Box<dyn crate::layer::Layer>> {
        self.layers.iter_mut()
    }
}

impl Default for LayerStack {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remove_prefix_removes_matching_layers_in_stack_order() {
        let mut stack = LayerStack::new();
        stack.push(Box::new(
            MapLabelLayer::new("base", Vec::new()).expect("valid layer"),
        ));
        stack.push(Box::new(
            MapLabelLayer::new("route-map/1", Vec::new()).expect("valid layer"),
        ));
        stack.push(Box::new(
            MapLabelLayer::new("route-map/2", Vec::new()).expect("valid layer"),
        ));
        stack.push(Box::new(
            MapLabelLayer::new("overlay", Vec::new()).expect("valid layer"),
        ));

        let removed = stack.remove_prefix("route-map/");
        assert_eq!(
            removed.iter().map(|layer| layer.name()).collect::<Vec<_>>(),
            ["route-map/1", "route-map/2"]
        );
        assert_eq!(stack.len(), 2);
        assert_eq!(stack.get(0).expect("base").name(), "base");
        assert_eq!(stack.get(1).expect("overlay").name(), "overlay");
        assert!(stack.remove_prefix("not-present").is_empty());
    }
}
