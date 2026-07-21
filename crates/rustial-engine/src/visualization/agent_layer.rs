//! Mobile agent overlay layer.

use std::any::Any;

use super::AgentInstanceSet;
use crate::layer::{Layer, LayerId, LayerKind};

/// A high-cardinality, GPU-instanced mobile agent visualization layer
/// (vehicles, pedestrians, cyclists, rail, ...).
#[derive(Debug, Clone)]
pub struct AgentInstanceLayer {
    id: LayerId,
    name: String,
    visible: bool,
    opacity: f32,
    z_index: i32,
    /// Agent instances.
    pub agents: AgentInstanceSet,
}

impl AgentInstanceLayer {
    /// Create an agent layer.
    pub fn new(name: impl Into<String>, agents: AgentInstanceSet) -> Self {
        Self {
            id: LayerId::next(),
            name: name.into(),
            visible: true,
            opacity: 1.0,
            z_index: 0,
            agents,
        }
    }

    /// Replace the agent set.
    pub fn set_agents(&mut self, agents: AgentInstanceSet) {
        self.agents = agents;
    }
}

impl Layer for AgentInstanceLayer {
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
    use crate::visualization::AgentInstance;
    use rustial_math::GeoCoord;

    #[test]
    fn agent_layer_basics() {
        let agents = AgentInstanceSet::from_vec(vec![AgentInstance::new(
            GeoCoord::from_lat_lon(51.5, -0.12),
            0.0,
            4.5,
            1.8,
        )]);
        let layer = AgentInstanceLayer::new("traffic", agents);
        assert_eq!(layer.name(), "traffic");
        assert_eq!(layer.agents.len(), 1);
    }

    #[test]
    fn agent_layer_downcast() {
        let layer: Box<dyn Layer> = Box::new(AgentInstanceLayer::new(
            "agents",
            AgentInstanceSet::default(),
        ));
        assert!(layer
            .as_any()
            .downcast_ref::<AgentInstanceLayer>()
            .is_some());
    }
}
