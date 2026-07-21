//! CPU-side geometry layer for map picking.
//!
//! [`PickGeometryLayer`] stores feature geometry in the layer stack so engine
//! picking can resolve application interaction targets without producing vector
//! meshes or draw calls.

use crate::geometry::FeatureCollection;
use crate::layer::{Layer, LayerId, LayerKind};
use std::any::Any;

/// A data-only feature layer that participates in Rustial picking.
pub struct PickGeometryLayer {
    id: LayerId,
    name: String,
    visible: bool,
    /// Optional logical layer id returned by query and pick metadata.
    pub query_layer_id: Option<String>,
    /// Optional logical source id returned by query and pick metadata.
    pub query_source_id: Option<String>,
    /// Optional logical source-layer id returned by query and pick metadata.
    pub query_source_layer: Option<String>,
    /// Feature geometry and properties used for CPU hit testing.
    pub features: FeatureCollection,
}

impl std::fmt::Debug for PickGeometryLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PickGeometryLayer")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("visible", &self.visible)
            .field("feature_count", &self.features.len())
            .finish()
    }
}

impl PickGeometryLayer {
    /// Create a new pick geometry layer.
    pub fn new(name: impl Into<String>, features: FeatureCollection) -> Self {
        Self {
            id: LayerId::next(),
            name: name.into(),
            visible: true,
            query_layer_id: None,
            query_source_id: None,
            query_source_layer: None,
            features,
        }
    }

    /// Attach logical layer/source identifiers used by query APIs.
    pub fn with_query_metadata(
        mut self,
        layer_id: Option<String>,
        source_id: Option<String>,
    ) -> Self {
        self.query_layer_id = layer_id;
        self.query_source_id = source_id;
        self
    }

    /// Attach a logical source-layer identifier used by query APIs.
    pub fn with_source_layer(mut self, source_layer: Option<String>) -> Self {
        self.query_source_layer = source_layer;
        self
    }
}

impl Layer for PickGeometryLayer {
    fn id(&self) -> LayerId {
        self.id
    }

    fn kind(&self) -> LayerKind {
        LayerKind::PickGeometry
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn visible(&self) -> bool {
        self.visible
    }

    fn set_visible(&mut self, visible: bool) {
        self.visible = visible;
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
