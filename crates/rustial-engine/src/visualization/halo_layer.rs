//! Camera-facing halo overlay layer.

use std::any::Any;

use super::HaloInstanceSet;
use crate::layer::{Layer, LayerId, LayerKind};

/// A camera-facing selection-highlight halo visualization layer.
#[derive(Debug, Clone)]
pub struct HaloLayer {
    id: LayerId,
    name: String,
    visible: bool,
    opacity: f32,
    z_index: i32,
    /// Halo instances.
    pub halos: HaloInstanceSet,
}

impl HaloLayer {
    /// Create a halo layer.
    pub fn new(name: impl Into<String>, halos: HaloInstanceSet) -> Self {
        Self {
            id: LayerId::next(),
            name: name.into(),
            visible: true,
            opacity: 1.0,
            z_index: 0,
            halos,
        }
    }

    /// Replace the halo set.
    pub fn set_halos(&mut self, halos: HaloInstanceSet) {
        self.halos = halos;
    }
}

impl Layer for HaloLayer {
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
    use crate::visualization::HaloInstance;
    use rustial_math::GeoCoord;

    #[test]
    fn halo_layer_basics() {
        let halos = HaloInstanceSet::new(vec![HaloInstance::from_geo_pixels(
            GeoCoord::from_lat_lon(51.5, -0.12),
            32.0,
        )]);
        let layer = HaloLayer::new("selection", halos);
        assert_eq!(layer.name(), "selection");
        assert_eq!(layer.halos.len(), 1);
    }

    #[test]
    fn halo_layer_downcast() {
        let layer: Box<dyn Layer> = Box::new(HaloLayer::new("halos", HaloInstanceSet::default()));
        assert!(layer.as_any().downcast_ref::<HaloLayer>().is_some());
    }
}
