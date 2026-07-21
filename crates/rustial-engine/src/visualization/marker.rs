//! Marker / glyph overlay descriptors.

use crate::expression::Expression;
use crate::geometry::PropertyValue;
use crate::models::AltitudeMode;
use rustial_math::GeoCoord;
use std::collections::HashMap;

/// Depth behavior for overlay primitives anchored in map space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OverlayDepthPolicy {
    /// Draw with normal depth testing.
    #[default]
    DepthTest,
    /// Draw with normal depth testing plus a renderer-selected bias toward the camera.
    DepthTestWithBias,
    /// Draw above terrain and scene geometry.
    AlwaysOnTop,
}

/// Marker orientation policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MarkerAlignment {
    /// Align the marker's local up axis to the active map projection's local up direction.
    #[default]
    LocalUp,
    /// Keep the marker facing the camera as a screen-stable billboard.
    ScreenAligned,
}

/// Marker size mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MarkerSizeMode {
    /// Width and height in world meters.
    Meters {
        /// Marker width in world meters.
        width: f64,
        /// Marker height in world meters.
        height: f64,
    },
    /// Width and height in screen pixels, resolved by renderers from the active camera.
    Pixels {
        /// Marker width in screen pixels.
        width: f32,
        /// Marker height in screen pixels.
        height: f32,
    },
    /// Pixel size with a meter-space lower bound so distant handles remain pickable.
    Hybrid {
        /// Width in screen pixels.
        pixels_width: f32,
        /// Height in screen pixels.
        pixels_height: f32,
        /// Minimum width in world meters.
        min_width_meters: f64,
        /// Minimum height in world meters.
        min_height_meters: f64,
    },
}

impl MarkerSizeMode {
    /// Create a meter-sized marker.
    #[inline]
    pub fn meters(width: f64, height: f64) -> Self {
        Self::Meters { width, height }
    }

    /// Create a pixel-sized marker.
    #[inline]
    pub fn pixels(width: f32, height: f32) -> Self {
        Self::Pixels { width, height }
    }

    /// Create a pixel-sized marker with a meter-space lower bound.
    #[inline]
    pub fn hybrid(
        pixels_width: f32,
        pixels_height: f32,
        min_width_meters: f64,
        min_height_meters: f64,
    ) -> Self {
        Self::Hybrid {
            pixels_width,
            pixels_height,
            min_width_meters,
            min_height_meters,
        }
    }

    /// Return this size mode scaled by a positive finite factor.
    #[inline]
    pub fn scaled(self, scale: f64) -> Self {
        debug_assert!(scale.is_finite() && scale > 0.0);
        match self {
            Self::Meters { width, height } => Self::Meters {
                width: width * scale,
                height: height * scale,
            },
            Self::Pixels { width, height } => Self::Pixels {
                width: width * scale as f32,
                height: height * scale as f32,
            },
            Self::Hybrid {
                pixels_width,
                pixels_height,
                min_width_meters,
                min_height_meters,
            } => Self::Hybrid {
                pixels_width: pixels_width * scale as f32,
                pixels_height: pixels_height * scale as f32,
                min_width_meters: min_width_meters * scale,
                min_height_meters: min_height_meters * scale,
            },
        }
    }
}

impl Default for MarkerSizeMode {
    fn default() -> Self {
        Self::Meters {
            width: 1.0,
            height: 1.0,
        }
    }
}

/// Optional glyph payload for a marker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MarkerGlyph {
    /// A built-in filled circle glyph.
    Circle,
    /// A built-in filled square glyph.
    Square,
    /// A built-in diamond glyph.
    Diamond,
}

impl Default for MarkerGlyph {
    fn default() -> Self {
        Self::Circle
    }
}

/// One marker anchored to a geographic coordinate.
#[derive(Debug, Clone)]
pub struct MapMarkerInstance {
    /// Geographic anchor position.
    pub position: GeoCoord,
    /// Marker size policy.
    pub size: MarkerSizeMode,
    /// Optional glyph payload.
    pub glyph: MarkerGlyph,
    /// Marker orientation policy.
    pub alignment: MarkerAlignment,
    /// Depth behavior.
    pub depth_policy: OverlayDepthPolicy,
    /// Altitude mode for the anchor.
    pub altitude_mode: AltitudeMode,
    /// Clearance above the resolved anchor altitude, in meters.
    pub clearance_meters: f64,
    /// RGBA colour in linear or renderer-native color space.
    pub color: [f32; 4],
    /// Stable pick identifier returned by the picking system.
    pub pick_id: u64,
    /// Optional source id used for feature-state lookup.
    pub source_id: Option<String>,
    /// Optional stable feature id used for feature-state lookup.
    pub feature_id: Option<String>,
    /// Marker properties available to data-driven marker paint expressions.
    pub properties: HashMap<String, PropertyValue>,
    /// Optional expression resolving marker color from properties and feature state.
    pub color_expr: Option<Expression<[f32; 4]>>,
    /// Optional expression resolving a positive multiplicative marker size scale.
    pub size_scale_expr: Option<Expression<f32>>,
}

impl MapMarkerInstance {
    /// Create a map marker anchored to a geographic coordinate.
    #[inline]
    pub fn new(position: GeoCoord, size: MarkerSizeMode) -> Self {
        Self {
            position,
            size,
            glyph: MarkerGlyph::default(),
            alignment: MarkerAlignment::default(),
            depth_policy: OverlayDepthPolicy::default(),
            altitude_mode: AltitudeMode::ClampToGround,
            clearance_meters: 0.0,
            color: [1.0, 1.0, 1.0, 1.0],
            pick_id: 0,
            source_id: None,
            feature_id: None,
            properties: HashMap::new(),
            color_expr: None,
            size_scale_expr: None,
        }
    }

    /// Convenience builder for a meter-sized geographic marker.
    #[inline]
    pub fn from_geo_meters(position: GeoCoord, width: f64, height: f64) -> Self {
        Self::new(position, MarkerSizeMode::meters(width, height))
    }

    /// Convenience builder for a pixel-sized geographic marker.
    #[inline]
    pub fn from_geo_pixels(position: GeoCoord, width: f32, height: f32) -> Self {
        Self::new(position, MarkerSizeMode::pixels(width, height))
    }

    /// Set the glyph payload.
    #[inline]
    pub fn with_glyph(mut self, glyph: MarkerGlyph) -> Self {
        self.glyph = glyph;
        self
    }

    /// Set marker alignment.
    #[inline]
    pub fn with_alignment(mut self, alignment: MarkerAlignment) -> Self {
        self.alignment = alignment;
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

    /// Set the source/feature identity used by feature-state lookup.
    #[inline]
    pub fn with_feature_identity(
        mut self,
        source_id: impl Into<String>,
        feature_id: impl Into<String>,
    ) -> Self {
        self.source_id = Some(source_id.into());
        self.feature_id = Some(feature_id.into());
        self
    }

    /// Set marker properties available to marker paint expressions and pick results.
    #[inline]
    pub fn with_properties(mut self, properties: HashMap<String, PropertyValue>) -> Self {
        self.properties = properties;
        self
    }

    /// Add or replace one marker property.
    #[inline]
    pub fn with_property(mut self, key: impl Into<String>, value: PropertyValue) -> Self {
        self.properties.insert(key.into(), value);
        self
    }

    /// Set a marker color expression evaluated during `MapState::update`.
    #[inline]
    pub fn with_color_expr(mut self, expr: Expression<[f32; 4]>) -> Self {
        self.color_expr = Some(expr);
        self
    }

    /// Set a marker size-scale expression evaluated during `MapState::update`.
    #[inline]
    pub fn with_size_scale_expr(mut self, expr: Expression<f32>) -> Self {
        self.size_scale_expr = Some(expr);
        self
    }

    /// Resolve the marker source id, defaulting to the owning layer name.
    #[inline]
    pub fn resolved_source_id(&self, layer_name: &str) -> String {
        self.source_id
            .clone()
            .unwrap_or_else(|| layer_name.to_owned())
    }

    /// Resolve the marker feature id from explicit identity or non-zero pick id.
    #[inline]
    pub fn resolved_feature_id(&self) -> Option<String> {
        self.feature_id.clone().or_else(|| {
            if self.pick_id == 0 {
                None
            } else {
                Some(format!("marker:{}", self.pick_id))
            }
        })
    }
}

/// A collection of [`MapMarkerInstance`]s with a generation counter.
#[derive(Debug, Clone)]
pub struct MapMarkerInstanceSet {
    /// The marker instances.
    pub markers: Vec<MapMarkerInstance>,
    /// Structural generation counter. Bump when the number or identity of markers changes.
    pub generation: u64,
}

impl MapMarkerInstanceSet {
    /// Create a new set from existing markers.
    #[inline]
    pub fn new(markers: Vec<MapMarkerInstance>) -> Self {
        Self {
            markers,
            generation: 0,
        }
    }

    /// Number of markers.
    #[inline]
    pub fn len(&self) -> usize {
        self.markers.len()
    }

    /// Whether the set is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.markers.is_empty()
    }
}

impl Default for MapMarkerInstanceSet {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marker_defaults_are_map_anchored() {
        let marker =
            MapMarkerInstance::from_geo_pixels(GeoCoord::from_lat_lon(51.5, -0.12), 20.0, 24.0);
        assert_eq!(marker.alignment, MarkerAlignment::LocalUp);
        assert_eq!(marker.depth_policy, OverlayDepthPolicy::DepthTest);
        assert_eq!(marker.altitude_mode, AltitudeMode::ClampToGround);
        assert_eq!(marker.glyph, MarkerGlyph::Circle);
    }

    #[test]
    fn marker_builder_sets_depth_clearance_and_pick_id() {
        let marker = MapMarkerInstance::from_geo_meters(GeoCoord::from_lat_lon(0.0, 0.0), 3.0, 4.0)
            .with_glyph(MarkerGlyph::Diamond)
            .with_alignment(MarkerAlignment::ScreenAligned)
            .with_depth_policy(OverlayDepthPolicy::AlwaysOnTop)
            .with_altitude_mode(AltitudeMode::RelativeToGround)
            .with_clearance_meters(2.5)
            .with_color([0.1, 0.2, 0.3, 0.4])
            .with_pick_id(42);
        assert_eq!(marker.glyph, MarkerGlyph::Diamond);
        assert_eq!(marker.alignment, MarkerAlignment::ScreenAligned);
        assert_eq!(marker.depth_policy, OverlayDepthPolicy::AlwaysOnTop);
        assert_eq!(marker.altitude_mode, AltitudeMode::RelativeToGround);
        assert!((marker.clearance_meters - 2.5).abs() < 1e-9);
        assert_eq!(marker.color, [0.1, 0.2, 0.3, 0.4]);
        assert_eq!(marker.pick_id, 42);
    }

    #[test]
    fn marker_set_len_tracks_markers() {
        let set = MapMarkerInstanceSet::new(vec![MapMarkerInstance::from_geo_meters(
            GeoCoord::from_lat_lon(0.0, 0.0),
            1.0,
            1.0,
        )]);
        assert_eq!(set.len(), 1);
        assert!(!set.is_empty());
    }
}
