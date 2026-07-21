//! Camera-facing halo overlay descriptors.

use crate::models::AltitudeMode;
use rustial_math::GeoCoord;

use super::{MarkerSizeMode, OverlayDepthPolicy};

/// One camera-facing halo anchored to a geographic coordinate.
#[derive(Debug, Clone, PartialEq)]
pub struct HaloInstance {
    /// Geographic anchor position.
    pub position: GeoCoord,
    /// Outer billboard size policy.
    pub size: MarkerSizeMode,
    /// Ring thickness in screen pixels.
    pub thickness_pixels: f32,
    /// Soft edge width in screen pixels.
    pub feather_pixels: f32,
    /// Depth behavior.
    pub depth_policy: OverlayDepthPolicy,
    /// Altitude mode for the anchor.
    pub altitude_mode: AltitudeMode,
    /// Clearance above the resolved anchor altitude, in meters.
    pub clearance_meters: f64,
    /// RGBA colour in linear or renderer-native colour space.
    pub color: [f32; 4],
    /// Stable pick identifier returned by the picking system.
    pub pick_id: u64,
}

impl HaloInstance {
    /// Create a halo anchored to a geographic coordinate.
    #[inline]
    pub fn new(position: GeoCoord, size: MarkerSizeMode) -> Self {
        Self {
            position,
            size,
            thickness_pixels: 3.0,
            feather_pixels: 1.0,
            depth_policy: OverlayDepthPolicy::AlwaysOnTop,
            altitude_mode: AltitudeMode::ClampToGround,
            clearance_meters: 0.0,
            color: [1.0, 0.84, 0.2, 0.9],
            pick_id: 0,
        }
    }

    /// Convenience builder for a meter-sized geographic halo.
    #[inline]
    pub fn from_geo_meters(position: GeoCoord, diameter: f64) -> Self {
        Self::new(position, MarkerSizeMode::meters(diameter, diameter))
    }

    /// Convenience builder for a pixel-sized geographic halo.
    #[inline]
    pub fn from_geo_pixels(position: GeoCoord, diameter: f32) -> Self {
        Self::new(position, MarkerSizeMode::pixels(diameter, diameter))
    }

    /// Set ring thickness in screen pixels.
    #[inline]
    pub fn with_thickness_pixels(mut self, thickness_pixels: f32) -> Self {
        self.thickness_pixels = thickness_pixels;
        self
    }

    /// Set soft edge width in screen pixels.
    #[inline]
    pub fn with_feather_pixels(mut self, feather_pixels: f32) -> Self {
        self.feather_pixels = feather_pixels;
        self
    }

    /// Set depth behavior.
    #[inline]
    pub fn with_depth_policy(mut self, depth_policy: OverlayDepthPolicy) -> Self {
        self.depth_policy = depth_policy;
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
    pub fn with_clearance_meters(mut self, clearance_meters: f64) -> Self {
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

    /// Whether every field is finite and the billboard has positive dimensions.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.position.lat.is_finite()
            && self.position.lon.is_finite()
            && self.position.alt.is_finite()
            && self.clearance_meters.is_finite()
            && self.thickness_pixels.is_finite()
            && self.thickness_pixels > 0.0
            && self.feather_pixels.is_finite()
            && self.feather_pixels >= 0.0
            && self.color.iter().all(|component| component.is_finite())
            && halo_size_is_valid(self.size)
    }
}

/// A collection of [`HaloInstance`]s with a generation counter.
#[derive(Debug, Clone)]
pub struct HaloInstanceSet {
    /// The halo instances.
    pub halos: Vec<HaloInstance>,
    /// Structural generation counter. Bump when the number, identity, or fields change.
    pub generation: u64,
}

impl HaloInstanceSet {
    /// Create a new set from existing halos.
    #[inline]
    pub fn new(halos: Vec<HaloInstance>) -> Self {
        Self {
            halos,
            generation: 0,
        }
    }

    /// Number of halos.
    #[inline]
    pub fn len(&self) -> usize {
        self.halos.len()
    }

    /// Whether the set is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.halos.is_empty()
    }
}

impl Default for HaloInstanceSet {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

#[inline]
fn halo_size_is_valid(size: MarkerSizeMode) -> bool {
    match size {
        MarkerSizeMode::Meters { width, height } => {
            width.is_finite() && width > 0.0 && height.is_finite() && height > 0.0
        }
        MarkerSizeMode::Pixels { width, height } => {
            width.is_finite() && width > 0.0 && height.is_finite() && height > 0.0
        }
        MarkerSizeMode::Hybrid {
            pixels_width,
            pixels_height,
            min_width_meters,
            min_height_meters,
        } => {
            pixels_width.is_finite()
                && pixels_width > 0.0
                && pixels_height.is_finite()
                && pixels_height > 0.0
                && min_width_meters.is_finite()
                && min_width_meters > 0.0
                && min_height_meters.is_finite()
                && min_height_meters > 0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halo_defaults_are_screen_highlights() {
        let halo = HaloInstance::from_geo_pixels(GeoCoord::from_lat_lon(51.5, -0.12), 32.0);
        assert_eq!(halo.depth_policy, OverlayDepthPolicy::AlwaysOnTop);
        assert_eq!(halo.altitude_mode, AltitudeMode::ClampToGround);
        assert!(halo.is_valid());
    }

    #[test]
    fn halo_builder_sets_depth_clearance_and_pick_id() {
        let halo = HaloInstance::from_geo_meters(GeoCoord::from_lat_lon(0.0, 0.0), 4.0)
            .with_depth_policy(OverlayDepthPolicy::DepthTest)
            .with_altitude_mode(AltitudeMode::RelativeToGround)
            .with_clearance_meters(2.5)
            .with_thickness_pixels(4.0)
            .with_feather_pixels(1.5)
            .with_color([0.1, 0.2, 0.3, 0.4])
            .with_pick_id(42);
        assert_eq!(halo.depth_policy, OverlayDepthPolicy::DepthTest);
        assert_eq!(halo.altitude_mode, AltitudeMode::RelativeToGround);
        assert_eq!(halo.clearance_meters, 2.5);
        assert_eq!(halo.thickness_pixels, 4.0);
        assert_eq!(halo.feather_pixels, 1.5);
        assert_eq!(halo.color, [0.1, 0.2, 0.3, 0.4]);
        assert_eq!(halo.pick_id, 42);
    }

    #[test]
    fn halo_rejects_invalid_sizes() {
        let mut bad = HaloInstance::from_geo_pixels(GeoCoord::from_lat_lon(0.0, 0.0), 0.0);
        assert!(!bad.is_valid());
        bad.size = MarkerSizeMode::hybrid(16.0, 16.0, 1.0, f64::NAN);
        assert!(!bad.is_valid());
    }
}
