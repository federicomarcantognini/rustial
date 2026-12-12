//! Geographic model placement.

use super::{ModelAsset, ModelSceneId};
use rustial_math::GeoCoord;

/// How a model altitude is interpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AltitudeMode {
    /// Altitude is absolute meters above the WGS-84 ellipsoid.
    #[default]
    Absolute,
    /// Altitude is meters above the sampled terrain surface.
    RelativeToGround,
    /// Place the origin on the sampled terrain surface.
    ClampToGround,
}

/// A geographic placement of a shared immutable model asset.
#[derive(Debug, Clone)]
pub struct ModelPlacement {
    /// Shared model asset.
    pub asset: ModelAsset,
    /// Explicit scene selection, or the asset default when absent.
    pub scene: Option<ModelSceneId>,
    /// Geographic position of the model origin.
    pub position: GeoCoord,
    /// Altitude interpretation.
    pub altitude_mode: AltitudeMode,
    /// Rotation about the local vertical axis in radians.
    pub heading: f64,
    /// Rotation about the local east axis in radians.
    pub pitch: f64,
    /// Rotation about the local north axis in radians.
    pub roll: f64,
    /// Uniform source-unit-to-metre scale, before projection distortion.
    /// Planar horizontal axes receive the local projection scale; altitude and
    /// vertical model dimensions remain physical metres, matching terrain.
    pub scale: f64,
}

impl ModelPlacement {
    /// Place an asset's default scene at a geographic coordinate.
    pub fn new(asset: ModelAsset, position: GeoCoord) -> Self {
        Self {
            asset,
            scene: None,
            position,
            altitude_mode: AltitudeMode::default(),
            heading: 0.0,
            pitch: 0.0,
            roll: 0.0,
            scale: 1.0,
        }
    }

    /// Select a specific asset scene.
    pub fn with_scene(mut self, scene: ModelSceneId) -> Self {
        self.scene = Some(scene);
        self
    }

    /// Resolve final altitude in meters.
    pub fn resolve_altitude(&self, terrain_elevation: Option<f64>) -> f64 {
        match self.altitude_mode {
            AltitudeMode::Absolute => self.position.alt,
            AltitudeMode::RelativeToGround => terrain_elevation.unwrap_or(0.0) + self.position.alt,
            AltitudeMode::ClampToGround => terrain_elevation.unwrap_or(0.0),
        }
    }

    /// Resolve the scene used by this placement.
    pub fn scene_id(&self) -> Option<ModelSceneId> {
        self.scene.or_else(|| self.asset.default_scene())
    }
}
