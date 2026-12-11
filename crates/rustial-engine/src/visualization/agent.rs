//! Mobile agent overlay descriptors (vehicles, pedestrians, cyclists, ...).
//!
//! [`AgentInstance`] is the engine's high-cardinality, heading-aware
//! visualization primitive. It is designed for simulation hosts (traffic,
//! crowd, fleet) that replace the entire instance set every tick and may
//! need to render hundreds of thousands to low millions of moving agents.
//!
//! This is deliberately a different shape from [`super::MapMarkerInstance`]:
//! markers are screen-stable, low-cardinality editing handles / POIs with
//! per-instance Bevy entities. Agents are bulk, GPU-instanced sprites with
//! a heading, rendered through one draw call per layer regardless of count.
//!
//! ## Why `Arc<Vec<AgentInstance>>`
//!
//! [`AgentInstanceSet`] is collected into [`super::VisualizationOverlay`]
//! every frame (see `MapState::collect_visualization_overlays`). At one
//! million instances, a per-frame `Vec` clone of the instance data would
//! be a multi-megabyte copy on every single frame even when nothing
//! changed. Wrapping the backing storage in `Arc` makes that collection
//! step, and every other clone of the set, an O(1) refcount bump. Hosts
//! should build a fresh `Arc<Vec<AgentInstance>>` once per simulation tick
//! and bump [`AgentInstanceSet::generation`] so renderers can cheaply
//! detect "nothing changed" via the existing frame-change-detection path.

use std::sync::Arc;

use crate::models::AltitudeMode;
use rustial_math::GeoCoord;

/// Coarse visual category for an agent, selecting the renderer's
/// procedural footprint shape and default proportions.
///
/// This is intentionally a closed, renderer-recognized set (not a free-form
/// string) so both the Bevy and WGPU backends can dispatch to a fixed,
/// efficient shader branch per kind rather than a per-instance lookup.
/// `Custom` exists so hosts are not blocked while a kind they need is
/// added; renderers fall back to a plain oriented rectangle for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum AgentKind {
    /// Car-sized motor vehicle. Rendered as a heading-oriented rounded
    /// rectangle with a front-facing notch.
    #[default]
    Car,
    /// Truck / bus-sized motor vehicle. Longer proportions than `Car`.
    Truck,
    /// Pedestrian. Rendered as a small heading-agnostic disc.
    Pedestrian,
    /// Cyclist. Rendered as a thin heading-oriented capsule.
    Cyclist,
    /// Rail vehicle / train car. Elongated heading-oriented rectangle.
    Train,
    /// Renderer-agnostic fallback shape (oriented rectangle) for agent
    /// kinds not yet modeled with a dedicated footprint.
    Custom,
}

impl AgentKind {
    /// Stable, renderer-facing discriminant. Used as the GPU-side shape
    /// selector so the value committed to a vertex/instance buffer does
    /// not depend on Rust's enum layout.
    #[inline]
    pub fn code(self) -> u32 {
        match self {
            Self::Car => 0,
            Self::Truck => 1,
            Self::Pedestrian => 2,
            Self::Cyclist => 3,
            Self::Train => 4,
            Self::Custom => 5,
        }
    }
}

/// One mobile agent anchored to a geographic coordinate with a heading.
///
/// Every field is `Copy`-friendly so large instance sets stay cheap to
/// build and iterate; there is no per-instance heap allocation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AgentInstance {
    /// Geographic anchor position.
    pub position: GeoCoord,
    /// Heading in radians, clockwise from north (0 = north), matching the
    /// convention used by [`crate::models::ModelPlacement::heading`].
    pub heading: f32,
    /// Footprint length in meters, along the heading direction.
    pub length_meters: f32,
    /// Footprint width in meters, across the heading direction.
    pub width_meters: f32,
    /// Visual category / footprint shape.
    pub kind: AgentKind,
    /// Altitude mode for the anchor.
    pub altitude_mode: AltitudeMode,
    /// Clearance above the resolved anchor altitude, in meters.
    pub clearance_meters: f32,
    /// RGBA colour in linear or renderer-native colour space.
    pub color: [f32; 4],
    /// Stable pick identifier returned by the picking system.
    pub pick_id: u64,
}

impl AgentInstance {
    /// Create an agent at a geographic position with a heading and footprint size.
    #[inline]
    pub fn new(position: GeoCoord, heading: f32, length_meters: f32, width_meters: f32) -> Self {
        Self {
            position,
            heading,
            length_meters,
            width_meters,
            kind: AgentKind::default(),
            altitude_mode: AltitudeMode::ClampToGround,
            clearance_meters: 0.0,
            color: [1.0, 1.0, 1.0, 1.0],
            pick_id: 0,
        }
    }

    /// Set the visual kind / footprint shape.
    #[inline]
    pub fn with_kind(mut self, kind: AgentKind) -> Self {
        self.kind = kind;
        self
    }

    /// Set altitude mode.
    #[inline]
    pub fn with_altitude_mode(mut self, altitude_mode: AltitudeMode) -> Self {
        self.altitude_mode = altitude_mode;
        self
    }

    /// Set clearance above the resolved anchor altitude.
    #[inline]
    pub fn with_clearance_meters(mut self, clearance_meters: f32) -> Self {
        self.clearance_meters = clearance_meters;
        self
    }

    /// Set RGBA colour.
    #[inline]
    pub fn with_color(mut self, color: [f32; 4]) -> Self {
        self.color = color;
        self
    }

    /// Set pick id.
    #[inline]
    pub fn with_pick_id(mut self, pick_id: u64) -> Self {
        self.pick_id = pick_id;
        self
    }

    /// Whether every field is finite and the footprint is positive-sized.
    /// Renderers skip instances that fail this check rather than upload
    /// degenerate geometry.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.position.lat.is_finite()
            && self.position.lon.is_finite()
            && self.position.alt.is_finite()
            && self.heading.is_finite()
            && self.length_meters.is_finite()
            && self.width_meters.is_finite()
            && self.length_meters > 0.0
            && self.width_meters > 0.0
            && self.clearance_meters.is_finite()
            && self.color.iter().all(|component| component.is_finite())
    }
}

/// A collection of [`AgentInstance`]s with a generation counter.
///
/// The backing storage is `Arc`-shared so collecting this set into a
/// per-frame [`super::VisualizationOverlay`] snapshot is O(1) regardless
/// of agent count. Hosts that mutate agents every tick should build a new
/// `Arc<Vec<AgentInstance>>` (e.g. by recycling a buffer with
/// `Arc::make_mut`, or producing a fresh one from the simulation step) and
/// call [`crate::MapState::set_agents`] with it.
#[derive(Debug, Clone)]
pub struct AgentInstanceSet {
    /// The agent instances.
    pub agents: Arc<Vec<AgentInstance>>,
    /// Structural generation counter. Bump when the number, identity, or
    /// any field of the agents changes so renderers know to re-upload.
    pub generation: u64,
}

impl AgentInstanceSet {
    /// Create a new set from existing agents.
    #[inline]
    pub fn new(agents: Arc<Vec<AgentInstance>>) -> Self {
        Self {
            agents,
            generation: 0,
        }
    }

    /// Create a new set from an owned `Vec`, wrapping it in `Arc`.
    #[inline]
    pub fn from_vec(agents: Vec<AgentInstance>) -> Self {
        Self::new(Arc::new(agents))
    }

    /// Number of agents.
    #[inline]
    pub fn len(&self) -> usize {
        self.agents.len()
    }

    /// Whether the set is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.agents.is_empty()
    }
}

impl Default for AgentInstanceSet {
    fn default() -> Self {
        Self::new(Arc::new(Vec::new()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_defaults_are_ground_clamped_cars() {
        let agent = AgentInstance::new(GeoCoord::from_lat_lon(51.5, -0.12), 0.0, 4.5, 1.8);
        assert_eq!(agent.kind, AgentKind::Car);
        assert_eq!(agent.altitude_mode, AltitudeMode::ClampToGround);
        assert!(agent.is_valid());
    }

    #[test]
    fn agent_builder_sets_kind_color_and_pick_id() {
        let agent = AgentInstance::new(GeoCoord::from_lat_lon(0.0, 0.0), 1.2, 12.0, 2.5)
            .with_kind(AgentKind::Truck)
            .with_altitude_mode(AltitudeMode::RelativeToGround)
            .with_clearance_meters(0.5)
            .with_color([0.1, 0.2, 0.3, 0.4])
            .with_pick_id(7);
        assert_eq!(agent.kind, AgentKind::Truck);
        assert_eq!(agent.altitude_mode, AltitudeMode::RelativeToGround);
        assert!((agent.clearance_meters - 0.5).abs() < 1e-6);
        assert_eq!(agent.color, [0.1, 0.2, 0.3, 0.4]);
        assert_eq!(agent.pick_id, 7);
    }

    #[test]
    fn agent_rejects_non_finite_and_non_positive_footprint() {
        let mut bad = AgentInstance::new(GeoCoord::from_lat_lon(0.0, 0.0), 0.0, 4.0, 2.0);
        bad.length_meters = 0.0;
        assert!(!bad.is_valid());

        let mut nan_heading = AgentInstance::new(GeoCoord::from_lat_lon(0.0, 0.0), 0.0, 4.0, 2.0);
        nan_heading.heading = f32::NAN;
        assert!(!nan_heading.is_valid());
    }

    #[test]
    fn agent_set_len_tracks_agents_and_shares_storage() {
        let agents = Arc::new(vec![AgentInstance::new(
            GeoCoord::from_lat_lon(0.0, 0.0),
            0.0,
            4.0,
            2.0,
        )]);
        let set = AgentInstanceSet::new(Arc::clone(&agents));
        assert_eq!(set.len(), 1);
        assert!(!set.is_empty());
        assert_eq!(Arc::strong_count(&agents), 2);

        // Cloning the set must not deep-copy the backing Vec.
        let cloned = set.clone();
        assert_eq!(Arc::strong_count(&agents), 3);
        assert!(Arc::ptr_eq(&set.agents, &cloned.agents));
    }

    #[test]
    fn agent_kind_codes_are_stable() {
        assert_eq!(AgentKind::Car.code(), 0);
        assert_eq!(AgentKind::Truck.code(), 1);
        assert_eq!(AgentKind::Pedestrian.code(), 2);
        assert_eq!(AgentKind::Cyclist.code(), 3);
        assert_eq!(AgentKind::Train.code(), 4);
        assert_eq!(AgentKind::Custom.code(), 5);
    }
}
