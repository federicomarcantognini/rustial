//! Host-submitted, map-anchored text labels.

use std::any::Any;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};

use thiserror::Error;

use crate::contracts::robustness::{require_positive, RobustnessError};
use crate::layer::{Layer, LayerId, LayerKind};
use rustial_math::GeoCoord;

/// A fixed-screen-size label anchored at a geographic coordinate.
#[derive(Debug, Clone, PartialEq)]
pub struct MapLabel {
    /// Stable identity unique within its [`MapLabelLayer`].
    pub id: String,
    /// Geographic anchor in WGS-84.
    pub anchor: GeoCoord,
    /// Label text.
    pub text: String,
    /// Optional renderer-owned icon image identifier.
    pub icon_image: Option<String>,
    /// Constant label size in logical screen pixels.
    pub size_px: f32,
    /// Text/icon fill colour in linear RGBA.
    pub color: [f32; 4],
    /// Text halo colour in linear RGBA.
    pub halo_color: [f32; 4],
    /// Lower values are placed first and therefore have collision priority.
    pub priority: i32,
    /// Opacity of an optional always-on-top copy when depth-tested text is
    /// occluded. Zero disables the fallback; non-zero values are in `[0, 1]`.
    pub occluded_opacity: f32,
    /// Optional placement-only rectangle `[left, top, right, bottom]` in
    /// viewport logical pixels relative to the anchor, with Y pointing down.
    pub ui_bounds_px: Option<[f32; 4]>,
}

impl MapLabel {
    /// Create a label with white text, a black halo, and no occlusion fallback.
    pub fn new(id: impl Into<String>, anchor: GeoCoord, text: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            anchor,
            text: text.into(),
            icon_image: None,
            size_px: 16.0,
            color: [1.0; 4],
            halo_color: [0.0, 0.0, 0.0, 1.0],
            priority: 0,
            occluded_opacity: 0.0,
            ui_bounds_px: None,
        }
    }

    /// Reserve collision space for host-drawn UI without drawing a map label.
    ///
    /// Bounds use viewport logical pixels relative to the geographic anchor,
    /// in `[left, top, right, bottom]` order. Validated by [`MapLabelLayer`].
    pub fn for_ui(id: impl Into<String>, anchor: GeoCoord, bounds_px: [f32; 4]) -> Self {
        let mut label = Self::new(id, anchor, "");
        label.ui_bounds_px = Some(bounds_px);
        label
    }

    fn validate(&self) -> Result<(), MapLabelError> {
        if self.id.trim().is_empty() {
            return Err(MapLabelError::EmptyIdentity);
        }
        if let Some([left, top, right, bottom]) = self.ui_bounds_px {
            if ![left, top, right, bottom]
                .iter()
                .all(|edge| edge.is_finite())
                || left >= right
                || top >= bottom
            {
                return Err(MapLabelError::InvalidUiBounds {
                    id: self.id.clone(),
                });
            }
        } else if self.text.is_empty() {
            return Err(MapLabelError::EmptyText {
                id: self.id.clone(),
            });
        }
        if self.icon_image.as_deref().is_some_and(str::is_empty) {
            return Err(MapLabelError::EmptyIcon {
                id: self.id.clone(),
            });
        }
        GeoCoord::try_new(self.anchor.lat, self.anchor.lon, self.anchor.alt)?;
        require_positive("label.size_px", self.size_px as f64)?;
        validate_color("label.color", &self.color)?;
        validate_color("label.halo_color", &self.halo_color)?;
        if !self.occluded_opacity.is_finite() {
            return Err(RobustnessError::NonFinite {
                parameter: "label.occluded_opacity",
            }
            .into());
        }
        if !(0.0..=1.0).contains(&self.occluded_opacity) {
            return Err(MapLabelError::OutOfRange {
                parameter: "label.occluded_opacity",
                min: 0.0,
                max: 1.0,
            });
        }
        Ok(())
    }

    /// Stable fingerprint of all renderer- and placement-visible label data.
    ///
    /// The stable `id` remains separate so updating a label does not reset its
    /// symbol fade identity.
    pub fn fingerprint(&self) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.id.hash(&mut hasher);
        self.anchor.lat.to_bits().hash(&mut hasher);
        self.anchor.lon.to_bits().hash(&mut hasher);
        self.anchor.alt.to_bits().hash(&mut hasher);
        self.text.hash(&mut hasher);
        self.icon_image.hash(&mut hasher);
        self.size_px.to_bits().hash(&mut hasher);
        hash_color(&self.color, &mut hasher);
        hash_color(&self.halo_color, &mut hasher);
        self.priority.hash(&mut hasher);
        self.occluded_opacity.to_bits().hash(&mut hasher);
        self.ui_bounds_px
            .map(|bounds| bounds.map(f32::to_bits))
            .hash(&mut hasher);
        hasher.finish()
    }
}

fn validate_color(parameter: &'static str, color: &[f32; 4]) -> Result<(), MapLabelError> {
    for value in color {
        if !value.is_finite() {
            return Err(RobustnessError::NonFinite { parameter }.into());
        }
        if !(0.0..=1.0).contains(value) {
            return Err(MapLabelError::OutOfRange {
                parameter,
                min: 0.0,
                max: 1.0,
            });
        }
    }
    Ok(())
}

fn hash_color(color: &[f32; 4], hasher: &mut impl Hasher) {
    for component in color {
        component.to_bits().hash(hasher);
    }
}

/// Validation error for a host-submitted map label layer.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum MapLabelError {
    /// Label identities must be non-empty.
    #[error("map label identity must not be empty")]
    EmptyIdentity,
    /// Label identities must be unique within the layer.
    #[error("duplicate map label identity `{id}`")]
    DuplicateIdentity {
        /// Repeated label identity.
        id: String,
    },
    /// Label text is required.
    #[error("map label `{id}` must contain text")]
    EmptyText {
        /// Invalid label identity.
        id: String,
    },
    /// A placement-only UI rectangle must be finite and have positive area.
    #[error("map label `{id}` must have finite UI bounds with positive area")]
    InvalidUiBounds {
        /// Rejected label identity.
        id: String,
    },
    /// An icon image identifier cannot be empty.
    #[error("map label `{id}` has an empty icon identifier")]
    EmptyIcon {
        /// Invalid label identity.
        id: String,
    },
    /// A finite parameter fell outside its supported range.
    #[error("{parameter} must be in [{min}, {max}]")]
    OutOfRange {
        /// Parameter name.
        parameter: &'static str,
        /// Inclusive lower bound.
        min: f32,
        /// Inclusive upper bound.
        max: f32,
    },
    /// A numeric input violated the engine robustness contract.
    #[error(transparent)]
    InvalidInput(#[from] RobustnessError),
}

/// A host-managed layer of map-anchored labels.
#[derive(Debug, Clone)]
pub struct MapLabelLayer {
    id: LayerId,
    name: String,
    visible: bool,
    opacity: f32,
    z_index: i32,
    labels: Vec<MapLabel>,
}

impl MapLabelLayer {
    /// Create a validated label layer.
    pub fn new(name: impl Into<String>, labels: Vec<MapLabel>) -> Result<Self, MapLabelError> {
        validate_labels(&labels)?;
        Ok(Self {
            id: LayerId::next(),
            name: name.into(),
            visible: true,
            opacity: 1.0,
            z_index: 0,
            labels,
        })
    }

    /// Borrow the layer's labels.
    pub fn labels(&self) -> &[MapLabel] {
        &self.labels
    }

    /// Replace all labels after validating the complete new set.
    pub fn set_labels(&mut self, labels: Vec<MapLabel>) -> Result<(), MapLabelError> {
        validate_labels(&labels)?;
        self.labels = labels;
        Ok(())
    }

    /// Set the layer's relative symbol placement/rendering order.
    pub fn set_z_index(&mut self, z_index: i32) {
        self.z_index = z_index;
    }

    /// Fingerprint the layer ordering and all label inputs.
    pub fn fingerprint(&self) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.z_index.hash(&mut hasher);
        self.opacity.to_bits().hash(&mut hasher);
        for label in &self.labels {
            label.fingerprint().hash(&mut hasher);
        }
        hasher.finish()
    }

    pub(crate) fn symbol_candidates(&self) -> Vec<crate::symbols::SymbolCandidate> {
        self.labels
            .iter()
            .enumerate()
            .map(|(feature_index, label)| {
                let id = format!("host-label/{}/{}", self.id.as_u64(), label.id);
                crate::symbols::SymbolCandidate {
                    id: id.clone(),
                    layer_id: Some(self.name.clone()),
                    source_id: None,
                    source_layer: None,
                    source_tile: None,
                    feature_id: label.id.clone(),
                    feature_index,
                    placement_group_id: id.clone(),
                    placement: crate::symbols::SymbolPlacement::Point,
                    anchor: label.anchor,
                    text: label.ui_bounds_px.is_none().then(|| label.text.clone()),
                    icon_image: label
                        .ui_bounds_px
                        .is_none()
                        .then(|| label.icon_image.clone())
                        .flatten(),
                    ui_bounds_px: label.ui_bounds_px,
                    font_stack: "sans-serif".to_owned(),
                    cross_tile_id: id,
                    rotation_rad: 0.0,
                    size_px: label.size_px,
                    padding_px: 0.0,
                    allow_overlap: false,
                    ignore_placement: false,
                    sort_key: None,
                    placement_z_index: Some(self.z_index),
                    placement_priority: Some(label.priority),
                    radial_offset: None,
                    variable_anchor_offsets: None,
                    text_max_width: None,
                    text_line_height: None,
                    text_letter_spacing: None,
                    icon_text_fit: crate::symbols::SymbolIconTextFit::None,
                    icon_text_fit_padding: [0.0; 4],
                    anchors: vec![crate::symbols::SymbolAnchor::Center],
                    writing_mode: crate::symbols::SymbolWritingMode::Horizontal,
                    offset_px: [0.0; 2],
                    fill_color: [
                        label.color[0],
                        label.color[1],
                        label.color[2],
                        label.color[3] * self.opacity,
                    ],
                    halo_color: [
                        label.halo_color[0],
                        label.halo_color[1],
                        label.halo_color[2],
                        label.halo_color[3] * self.opacity,
                    ],
                    occluded_opacity: label.occluded_opacity,
                }
            })
            .collect()
    }
}

fn validate_labels(labels: &[MapLabel]) -> Result<(), MapLabelError> {
    let mut identities = HashSet::with_capacity(labels.len());
    for label in labels {
        label.validate()?;
        if !identities.insert(label.id.as_str()) {
            return Err(MapLabelError::DuplicateIdentity {
                id: label.id.clone(),
            });
        }
    }
    Ok(())
}

impl Layer for MapLabelLayer {
    fn id(&self) -> LayerId {
        self.id
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn kind(&self) -> LayerKind {
        LayerKind::Custom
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

    #[test]
    fn validates_label_inputs_and_unique_identity() {
        let anchor = GeoCoord::from_lat_lon(51.5, -0.12);
        let label = MapLabel::new("place", anchor, "Place");
        assert!(MapLabelLayer::new("labels", vec![label.clone(), label]).is_err());

        let mut invalid = MapLabel::new("bad", anchor, "Bad");
        invalid.occluded_opacity = f32::NAN;
        assert!(matches!(
            MapLabelLayer::new("labels", vec![invalid]),
            Err(MapLabelError::InvalidInput(RobustnessError::NonFinite {
                parameter: "label.occluded_opacity"
            }))
        ));
    }

    #[test]
    fn opacity_participates_in_layer_fingerprint() {
        let anchor = GeoCoord::from_lat_lon(51.5, -0.12);
        let original =
            MapLabelLayer::new("labels", vec![MapLabel::new("place", anchor, "Place")]).unwrap();
        let mut changed = original.clone();
        let mut label = changed.labels[0].clone();
        label.occluded_opacity = 0.4;
        changed.set_labels(vec![label]).unwrap();
        assert_ne!(original.fingerprint(), changed.fingerprint());
    }

    #[test]
    fn layer_opacity_scales_color_without_scaling_occlusion_opacity() {
        let mut label = MapLabel::new("place", GeoCoord::from_lat_lon(51.5, -0.12), "Place");
        label.occluded_opacity = 0.4;
        let mut layer = MapLabelLayer::new("labels", vec![label]).unwrap();
        layer.set_opacity(0.5);

        let candidate = layer.symbol_candidates().remove(0);
        assert_eq!(candidate.fill_color[3], 0.5);
        assert_eq!(candidate.occluded_opacity, 0.4);
    }
}
