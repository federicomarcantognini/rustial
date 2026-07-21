//! Marker overlay layer.

use std::any::Any;

use super::MapMarkerInstanceSet;
use crate::layer::{Layer, LayerId, LayerKind};

/// A first-class marker / glyph visualization layer.
#[derive(Debug, Clone)]
pub struct MapMarkerLayer {
    id: LayerId,
    name: String,
    visible: bool,
    opacity: f32,
    z_index: i32,
    /// Marker instances.
    pub markers: MapMarkerInstanceSet,
}

impl MapMarkerLayer {
    /// Create a marker layer.
    pub fn new(name: impl Into<String>, markers: MapMarkerInstanceSet) -> Self {
        Self {
            id: LayerId::next(),
            name: name.into(),
            visible: true,
            opacity: 1.0,
            z_index: 0,
            markers,
        }
    }

    /// Replace the marker set.
    pub fn set_markers(&mut self, markers: MapMarkerInstanceSet) {
        self.markers = markers;
    }
}

impl Layer for MapMarkerLayer {
    fn id(&self) -> LayerId {
        self.id
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn kind(&self) -> LayerKind {
        LayerKind::Visualization
    }

    fn visible(&self) -> bool {
        self.visible
    }

    fn set_visible(&mut self, visible: bool) {
        self.visible = visible;
    }

    fn opacity(&self) -> f32 {
        self.opacity
    }

    fn set_opacity(&mut self, opacity: f32) {
        self.opacity = opacity.clamp(0.0, 1.0);
    }

    fn z_index(&self) -> i32 {
        self.z_index
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visualization::MapMarkerInstance;
    use rustial_math::GeoCoord;

    #[test]
    fn marker_layer_basics() {
        let markers = MapMarkerInstanceSet::new(vec![MapMarkerInstance::from_geo_pixels(
            GeoCoord::from_lat_lon(51.5, -0.12),
            18.0,
            18.0,
        )]);
        let layer = MapMarkerLayer::new("handles", markers);
        assert_eq!(layer.name(), "handles");
        assert_eq!(layer.markers.len(), 1);
    }

    #[test]
    fn marker_layer_downcast() {
        let layer: Box<dyn Layer> = Box::new(MapMarkerLayer::new(
            "markers",
            MapMarkerInstanceSet::default(),
        ));
        assert!(layer.as_any().downcast_ref::<MapMarkerLayer>().is_some());
    }
}
