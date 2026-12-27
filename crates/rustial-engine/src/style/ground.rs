//! Ground-surface translucency for subsurface inspection.
//!
//! Follows CesiumJS globe translucency (`frontFaceAlpha` / `backFaceAlpha`):
//! the ground surface (raster tiles, draped terrain, and their hillshade) is
//! blended with separate opacities for its upper and lower side, so content
//! buried below the ground or terrain stays visible from above and the
//! surface stays readable from below.

use crate::contracts::robustness::RobustnessError;

/// Opacity of the ground surface seen from above and from below.
///
/// Renderers draw opaque 3D content (models, extrusions, point clouds)
/// first, then blend the ground over it without writing depth, so buried
/// geometry shows through. Tile skirts are hidden while translucency is
/// active because they would read as vertical walls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundTranslucency {
    front_opacity: f32,
    back_opacity: f32,
}

impl GroundTranslucency {
    /// Create a translucency setting.
    ///
    /// `front_opacity` applies where the eye sees the upper side of the
    /// surface; `back_opacity` where it sees the underside. Both must lie in
    /// `[0, 1]`.
    pub fn try_new(front_opacity: f32, back_opacity: f32) -> Result<Self, RobustnessError> {
        for (parameter, value) in [
            ("front_opacity", front_opacity),
            ("back_opacity", back_opacity),
        ] {
            if !value.is_finite() {
                return Err(RobustnessError::NonFinite { parameter });
            }
            if !(0.0..=1.0).contains(&value) {
                return Err(RobustnessError::InvalidBounds {
                    reason: "ground translucency opacities must lie in [0, 1]",
                });
            }
        }
        Ok(Self {
            front_opacity,
            back_opacity,
        })
    }

    /// Opacity of the upper side of the ground surface.
    #[inline]
    pub fn front_opacity(&self) -> f32 {
        self.front_opacity
    }

    /// Opacity of the underside of the ground surface.
    #[inline]
    pub fn back_opacity(&self) -> f32 {
        self.back_opacity
    }

    /// Renderer uniform encoding: `[front, back, enabled, 0]`.
    ///
    /// `None` encodes the opaque ground as `[1, 1, 0, 0]`.
    #[inline]
    pub fn shader_params(setting: Option<Self>) -> [f32; 4] {
        match setting {
            Some(t) => [t.front_opacity, t.back_opacity, 1.0, 0.0],
            None => [1.0, 1.0, 0.0, 0.0],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_out_of_range_and_non_finite_opacities() {
        assert!(GroundTranslucency::try_new(0.5, 1.0).is_ok());
        assert!(GroundTranslucency::try_new(-0.1, 1.0).is_err());
        assert!(GroundTranslucency::try_new(0.5, 1.1).is_err());
        assert!(GroundTranslucency::try_new(f32::NAN, 1.0).is_err());
    }

    #[test]
    fn shader_params_encode_enabled_flag() {
        let t = GroundTranslucency::try_new(0.3, 0.8).unwrap();
        assert_eq!(
            GroundTranslucency::shader_params(Some(t)),
            [0.3, 0.8, 1.0, 0.0]
        );
        assert_eq!(
            GroundTranslucency::shader_params(None),
            [1.0, 1.0, 0.0, 0.0]
        );
    }
}
