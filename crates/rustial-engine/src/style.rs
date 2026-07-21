//! Style/runtime model for style-document-driven map construction.
//!
//! This module provides a small engine-owned style runtime inspired by
//! MapLibre's style system. It covers Rustial's current source families and
//! a broader style-layer taxonomy, while lowering geometry-centric layers onto
//! the existing engine primitives (`BackgroundLayer`, `HillshadeLayer`,
//! `TileLayer`, `VectorLayer`, and `ModelLayer`).

use crate::camera_projection::CameraProjection;
use crate::cluster::{ClusterOptions, PointCluster};
use crate::expression::{BoolExpression, ExprEvalContext};
use crate::geometry::{FeatureCollection, PropertyValue};
use crate::layer::Layer;
use crate::layers::{
    BackgroundLayer, DynamicImageOverlayLayer, FrameProviderFactory, HillshadeLayer, LineCap,
    LineJoin, ModelLayer, TileLayer, VectorLayer, VectorRenderMode, VectorStyle,
};
use crate::models::ModelInstance;
use crate::query::FeatureState;
use crate::symbols::{
    SymbolAnchor, SymbolIconTextFit, SymbolPlacement, SymbolTextJustify, SymbolTextTransform,
    SymbolWritingMode,
};
use crate::terrain::{ElevationSource, TerrainConfig};
use crate::tile_manager::TileSelectionConfig;
use crate::tile_source::TileSource;
use rustial_math::GeoCoord;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

/// Style/runtime errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StyleError {
    /// Attempted to add a source whose id already exists.
    DuplicateSourceId(String),
    /// Attempted to add a layer whose id already exists.
    DuplicateLayerId(String),
    /// A style layer referenced a source that does not exist.
    MissingSource(String),
    /// A style layer referenced a source of the wrong kind.
    SourceKindMismatch {
        /// Layer id being evaluated.
        layer_id: String,
        /// Source id being referenced.
        source_id: String,
        /// Expected source kind name.
        expected: &'static str,
        /// Actual source kind name.
        actual: &'static str,
    },
    /// A vector style layer referenced a source layer that does not exist.
    MissingSourceLayer {
        /// Layer id being evaluated.
        layer_id: String,
        /// Source id being referenced.
        source_id: String,
        /// Requested source-layer name.
        source_layer: String,
    },
    /// The layer type cannot be converted to a runtime layer.
    UnsupportedLayerType(String),
}

impl fmt::Display for StyleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StyleError::DuplicateSourceId(id) => write!(f, "duplicate style source id `{id}`"),
            StyleError::DuplicateLayerId(id) => write!(f, "duplicate style layer id `{id}`"),
            StyleError::MissingSource(id) => write!(f, "missing style source `{id}`"),
            StyleError::SourceKindMismatch {
                layer_id,
                source_id,
                expected,
                actual,
            } => write!(
                f,
                "style layer `{layer_id}` expected source `{source_id}` of kind `{expected}`, got `{actual}`"
            ),
            StyleError::MissingSourceLayer {
                layer_id,
                source_id,
                source_layer,
            } => write!(
                f,
                "style layer `{layer_id}` referenced missing source-layer `{source_layer}` on source `{source_id}`"
            ),
            StyleError::UnsupportedLayerType(kind) => {
                write!(f, "unsupported layer type `{kind}`")
            }
        }
    }
}

impl std::error::Error for StyleError {}

/// A style source identifier.
pub type StyleSourceId = String;

/// A style layer identifier.
pub type StyleLayerId = String;

/// Runtime evaluation context for paint/layout values.
///
/// This lightweight struct carries zoom-only state and is `Copy` so it can be
/// passed cheaply through the style-evaluation pipeline. For feature-state-aware
/// evaluation, use [`StyleEvalContextFull`] which borrows a [`FeatureState`]
/// map alongside the zoom level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StyleEvalContext {
    /// Current map zoom level.
    pub zoom: f32,
}

impl StyleEvalContext {
    /// Create a new evaluation context.
    pub fn new(zoom: f32) -> Self {
        Self { zoom }
    }

    /// Promote to a full evaluation context that includes per-feature state.
    ///
    /// This is the bridge between the fast zoom-only path and the richer
    /// feature-state-aware path used during hover/selection restyling.
    pub fn with_feature_state(self, feature_state: &FeatureState) -> StyleEvalContextFull<'_> {
        StyleEvalContextFull {
            zoom: self.zoom,
            feature_state,
        }
    }
}

impl Default for StyleEvalContext {
    fn default() -> Self {
        Self { zoom: 0.0 }
    }
}

/// Extended evaluation context that carries per-feature mutable state alongside
/// the current zoom level.
///
/// This is used when paint/layout values may depend on feature-state keys such
/// as `"hover"` or `"selected"`. The lifetime `'a` borrows the feature-state
/// map owned by [`MapState`](crate::MapState).
///
/// # Example
///
/// ```ignore
/// let ctx = StyleEvalContext::new(14.0)
///     .with_feature_state(&feature_state);
/// let color = fill_color.evaluate_with_full_context(&ctx);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StyleEvalContextFull<'a> {
    /// Current map zoom level.
    pub zoom: f32,
    /// Per-feature mutable state (e.g. `{"hover": true, "selected": false}`).
    pub feature_state: &'a FeatureState,
}

impl<'a> StyleEvalContextFull<'a> {
    /// Create a full evaluation context.
    pub fn new(zoom: f32, feature_state: &'a FeatureState) -> Self {
        Self {
            zoom,
            feature_state,
        }
    }

    /// Downgrade to a zoom-only context (discards feature-state).
    pub fn to_base(&self) -> StyleEvalContext {
        StyleEvalContext { zoom: self.zoom }
    }

    /// Look up a feature-state key, returning `None` if the key is absent.
    pub fn get_feature_state(&self, key: &str) -> Option<&PropertyValue> {
        self.feature_state.get(key)
    }

    /// Look up a feature-state key as a boolean, defaulting to `false`.
    pub fn feature_state_bool(&self, key: &str) -> bool {
        self.feature_state
            .get(key)
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    }

    /// Look up a feature-state key as an f64, returning a default when absent.
    pub fn feature_state_f64(&self, key: &str, default: f64) -> f64 {
        self.feature_state
            .get(key)
            .and_then(|v| v.as_f64())
            .unwrap_or(default)
    }
}

/// Top-level style-owned projection selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StyleProjection {
    /// Default Web Mercator map projection.
    #[default]
    Mercator,
    /// Equirectangular / Plate Carree planar projection.
    Equirectangular,
    /// Globe / geocentric projection.
    Globe,
    /// Near-sided vertical perspective projection.
    VerticalPerspective,
}

impl StyleProjection {
    /// Convert the style-owned projection to the camera-facing projection.
    pub fn to_camera_projection(self) -> CameraProjection {
        match self {
            StyleProjection::Mercator => CameraProjection::WebMercator,
            StyleProjection::Equirectangular => CameraProjection::Equirectangular,
            StyleProjection::Globe => CameraProjection::Globe,
            StyleProjection::VerticalPerspective => {
                CameraProjection::vertical_perspective(GeoCoord::default(), 10_000_000.0)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Lighting configuration
// ---------------------------------------------------------------------------

/// Lighting mode controlling how lit shaders compute surface illumination.
///
/// Mirrors Mapbox GL JS v3's `"lights"` style-spec model which supports
/// three light types:  ambient, directional, and flat.
///
/// Rustial always evaluates **one** lighting mode per frame.  The mode is
/// selected by [`LightConfig::mode`] (default: [`LightingMode::Default`]
/// which combines ambient + directional).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LightingMode {
    /// Ambient + directional (default).  This is the standard 3-D mode
    /// used by Mapbox GL JS when both ambient and directional lights are
    /// present in the `"lights"` array.
    #[default]
    Default,
    /// Flat / unlit.  Surfaces are rendered with no shading, using only
    /// the base colour.  Equivalent to Mapbox's `"flat"` light type.
    Flat,
}

/// Ambient light parameters.
///
/// Emulates sky-hemisphere illumination.  All surfaces receive at least
/// this much light regardless of their orientation.
#[derive(Debug, Clone, PartialEq)]
pub struct AmbientLight {
    /// Ambient light colour (linear RGB, 0–1).  Default: white.
    pub color: [f32; 3],
    /// Ambient intensity multiplier.  Default: `0.5`.
    pub intensity: f32,
}

impl Default for AmbientLight {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0],
            intensity: 0.5,
        }
    }
}

/// Directional (sun) light parameters.
///
/// A single infinitely-distant directional light source, equivalent to
/// Mapbox's `"directional"` light type.
#[derive(Debug, Clone, PartialEq)]
pub struct DirectionalLight {
    /// Light direction **toward** the light source, in world space.
    ///
    /// Encoded as `[azimuth_deg, altitude_deg]`:
    /// - `azimuth_deg`: compass bearing of the sun (0 = north, 90 = east).
    ///   Default: `210.0` (south-west, matching Mapbox's default).
    /// - `altitude_deg`: elevation angle above the horizon.
    ///   Default: `45.0`.
    pub direction: [f32; 2],
    /// Directional light colour (linear RGB, 0–1).  Default: white.
    pub color: [f32; 3],
    /// Directional intensity multiplier.  Default: `0.5`.
    pub intensity: f32,
    /// Whether this light should cast shadows (reserved for Phase 7
    /// cascaded shadow maps).  Default: `false`.
    pub cast_shadows: bool,
}

impl Default for DirectionalLight {
    fn default() -> Self {
        Self {
            direction: [210.0, 45.0],
            color: [1.0, 1.0, 1.0],
            intensity: 0.5,
            cast_shadows: false,
        }
    }
}

/// Top-level lighting configuration.
///
/// Combines an ambient and directional light into a single config that
/// can be set via the API or parsed from a style document's `"lights"`
/// array.
///
/// Default values produce the same visual result as the hardcoded sun
/// direction that was previously baked into the fill-extrusion and model
/// shaders.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LightConfig {
    /// Lighting mode.  Default: [`LightingMode::Default`].
    pub mode: LightingMode,
    /// Ambient light parameters.
    pub ambient: AmbientLight,
    /// Directional light parameters.
    pub directional: DirectionalLight,
    /// Shadow map configuration (used when [`DirectionalLight::cast_shadows`]
    /// is `true`).
    pub shadow: ShadowConfig,
}

/// Pre-computed lighting parameters ready for GPU uniform upload.
///
/// Computed once per frame from the [`LightConfig`] stored on
/// [`MapState`].  Both WGPU and Bevy renderers consume this struct
/// directly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComputedLighting {
    /// Ambient light colour scaled by intensity (linear RGB).
    pub ambient_color: [f32; 3],
    /// Unit direction vector **toward** the light source in world space.
    pub directional_dir: [f32; 3],
    /// Directional light colour scaled by intensity (linear RGB).
    pub directional_color: [f32; 3],
    /// `1.0` when using default (ambient+directional) mode, `0.0` for flat.
    pub lighting_enabled: f32,
    /// Whether shadow mapping is enabled for this frame.
    pub shadows_enabled: bool,
}

impl Default for ComputedLighting {
    fn default() -> Self {
        compute_lighting(&LightConfig::default())
    }
}

/// Compute GPU-ready lighting parameters from the user config.
pub fn compute_lighting(config: &LightConfig) -> ComputedLighting {
    let enabled = match config.mode {
        LightingMode::Default => 1.0,
        LightingMode::Flat => 0.0,
    };

    let ambient_color = [
        config.ambient.color[0] * config.ambient.intensity,
        config.ambient.color[1] * config.ambient.intensity,
        config.ambient.color[2] * config.ambient.intensity,
    ];

    let [azimuth_deg, altitude_deg] = config.directional.direction;
    let azimuth = azimuth_deg.to_radians();
    let altitude = altitude_deg.to_radians();
    let cos_alt = altitude.cos();
    // Convert compass bearing + altitude to a unit direction vector.
    // Mapbox convention: azimuth 0 = north (+Y), 90 = east (+X).
    let dir = [
        azimuth.sin() * cos_alt,
        azimuth.cos() * cos_alt,
        altitude.sin(),
    ];
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let directional_dir = if len > 1e-6 {
        [dir[0] / len, dir[1] / len, dir[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    };

    let directional_color = [
        config.directional.color[0] * config.directional.intensity,
        config.directional.color[1] * config.directional.intensity,
        config.directional.color[2] * config.directional.intensity,
    ];

    ComputedLighting {
        ambient_color,
        directional_dir,
        directional_color,
        lighting_enabled: enabled,
        shadows_enabled: enabled > 0.5 && config.directional.cast_shadows,
    }
}

// ---------------------------------------------------------------------------
// Cascaded shadow map configuration
// ---------------------------------------------------------------------------

/// Shadow map configuration parameters.
///
/// Controls cascaded shadow map (CSM) generation when
/// [`DirectionalLight::cast_shadows`] is `true`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowConfig {
    /// Number of shadow cascades (1–4).  Default: `2`.
    pub cascade_count: u32,
    /// Shadow map resolution per cascade (pixels).  Default: `2048`.
    pub map_resolution: u32,
    /// Shadow intensity in `[0, 1]`.  `0` = no shadow, `1` = fully dark.
    /// Default: `0.8`.
    pub intensity: f32,
    /// Normal-offset scale to reduce shadow acne (meters).  Default: `3.0`.
    pub normal_offset: f32,
}

impl Default for ShadowConfig {
    fn default() -> Self {
        Self {
            cascade_count: 2,
            map_resolution: 2048,
            intensity: 0.8,
            normal_offset: 3.0,
        }
    }
}

/// Pre-computed shadow parameters for the current frame.
///
/// Computed by the engine each frame when shadows are enabled, then
/// consumed by the WGPU renderer to build depth passes and upload
/// uniforms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComputedShadow {
    /// Whether shadows are enabled this frame.
    pub enabled: bool,
    /// Light-space view-projection matrices, one per cascade.
    /// Each transforms world-space positions into `[-1, 1]` NDC for
    /// the corresponding cascade depth texture.
    pub light_matrices: [[[f32; 4]; 4]; 4],
    /// Number of active cascades (1–4).
    pub cascade_count: u32,
    /// Shadow map resolution per cascade.
    pub map_resolution: u32,
    /// Shadow intensity `[0, 1]`.
    pub intensity: f32,
    /// Texel size = `1.0 / map_resolution`.
    pub texel_size: f32,
    /// Normal offset scale in world units.
    pub normal_offset: f32,
    /// Far distance of cascade 0 (used for cascade selection in shaders).
    pub cascade_split: f32,
}

impl Default for ComputedShadow {
    fn default() -> Self {
        Self {
            enabled: false,
            light_matrices: [[[0.0; 4]; 4]; 4],
            cascade_count: 2,
            map_resolution: 2048,
            intensity: 0.0,
            texel_size: 1.0 / 2048.0,
            normal_offset: 3.0,
            cascade_split: 0.0,
        }
    }
}

/// Compute cascade light-space matrices from the camera frustum and light
/// direction.
///
/// This is the core CSM algorithm: the camera frustum is split into
/// `cascade_count` slices, and for each slice an orthographic projection
/// from the light's point of view is computed that tightly encloses the
/// slice.
///
/// # Arguments
///
/// - `view_proj` — camera view-projection matrix.
/// - `light_dir` — unit direction **toward** the light source.
/// - `camera_distance` — distance from camera to the target point (meters).
/// - `config` — shadow configuration.
///
/// Returns a [`ComputedShadow`] with populated light matrices.
pub fn compute_shadow_cascades(
    view_proj: &glam::DMat4,
    light_dir: [f32; 3],
    camera_distance: f64,
    config: &ShadowConfig,
) -> ComputedShadow {
    use glam::{DMat4, DVec3};

    let cascade_count = config.cascade_count.clamp(1, 4) as usize;
    let resolution = config.map_resolution.max(256);

    // Cascade split distances.  Mapbox uses 1.5× camera distance for
    // cascade 0, 3× for cascade 1.
    let split0 = camera_distance * 1.5;
    let splits: [f64; 4] = [split0, split0 * 2.0, split0 * 4.0, split0 * 8.0];

    // Inverse VP to unproject frustum corners.
    let inv_vp = view_proj.inverse();

    // Light direction (toward light, world-space).
    let light = DVec3::new(
        light_dir[0] as f64,
        light_dir[1] as f64,
        light_dir[2] as f64,
    )
    .normalize_or_zero();
    if light.length_squared() < 0.5 {
        return ComputedShadow::default();
    }

    // Build a light-space basis.
    let up_hint = if light.z.abs() > 0.99 {
        DVec3::new(0.0, 1.0, 0.0)
    } else {
        DVec3::new(0.0, 0.0, 1.0)
    };
    let light_right = light.cross(up_hint).normalize();
    let light_up = light_right.cross(light).normalize();

    // Light view matrix (no translation yet — per-cascade centering).
    let light_view_rot = DMat4::from_cols(
        glam::DVec4::new(light_right.x, light_up.x, light.x, 0.0),
        glam::DVec4::new(light_right.y, light_up.y, light.y, 0.0),
        glam::DVec4::new(light_right.z, light_up.z, light.z, 0.0),
        glam::DVec4::new(0.0, 0.0, 0.0, 1.0),
    );

    let mut result = ComputedShadow {
        enabled: true,
        light_matrices: [[[0.0; 4]; 4]; 4],
        cascade_count: cascade_count as u32,
        map_resolution: resolution,
        intensity: config.intensity.clamp(0.0, 1.0),
        texel_size: 1.0 / resolution as f32,
        normal_offset: config.normal_offset,
        cascade_split: splits[0] as f32,
    };

    // NDC cube corners (near z = 0 in WGPU's [0,1] depth convention).
    let ndc_corners: [[f64; 3]; 8] = [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
    ];

    for cascade in 0..cascade_count {
        // Depth range for this cascade (in NDC Z).
        let near_frac = if cascade == 0 {
            0.0
        } else {
            splits[cascade - 1] / splits[cascade_count - 1]
        };
        let far_frac = splits[cascade] / splits[cascade_count - 1];

        // Unproject 8 frustum corners for this cascade slice.
        let mut world_corners = [DVec3::ZERO; 8];
        for (i, ndc) in ndc_corners.iter().enumerate() {
            // Lerp NDC Z by the cascade fraction.
            let z = if i < 4 { near_frac } else { far_frac };
            let ndc_pos = glam::DVec4::new(ndc[0], ndc[1], z, 1.0);
            let world_h = inv_vp * ndc_pos;
            world_corners[i] = DVec3::new(
                world_h.x / world_h.w,
                world_h.y / world_h.w,
                world_h.z / world_h.w,
            );
        }

        // Find bounding sphere center.
        let center: DVec3 = world_corners.iter().copied().sum::<DVec3>() / 8.0;

        // Find radius.
        let radius = world_corners
            .iter()
            .map(|c| (*c - center).length())
            .fold(0.0_f64, f64::max);

        // Snap to texel grid to reduce shadow shimmer.
        let texel_size = (radius * 2.0) / resolution as f64;
        let light_center = light_view_rot * glam::DVec4::new(center.x, center.y, center.z, 1.0);
        let snapped_x = (light_center.x / texel_size).floor() * texel_size;
        let snapped_y = (light_center.y / texel_size).floor() * texel_size;

        // Apply snapping offset to center (counter the sub-texel drift).
        let snap_offset_x = snapped_x - light_center.x;
        let snap_offset_y = snapped_y - light_center.y;
        let snapped_center = center + DVec3::new(snap_offset_x, snap_offset_y, 0.0);

        // Translate light view to cascade center.
        let light_pos = snapped_center - light * radius * 2.0;
        let light_view = DMat4::look_at_rh(light_pos, snapped_center, light_up);

        // Re-snap after look_at.
        let view_center = light_view * glam::DVec4::new(center.x, center.y, center.z, 1.0);
        let snap_offset_x = (view_center.x / texel_size).fract() * texel_size;
        let snap_offset_y = (view_center.y / texel_size).fract() * texel_size;
        let snap = DMat4::from_translation(DVec3::new(-snap_offset_x, -snap_offset_y, 0.0));
        let snapped_view = snap * light_view;

        // Orthographic projection covering the bounding sphere.
        // WGPU uses [0, 1] depth range, so near=0, far = 4*radius.
        let ortho = DMat4::orthographic_rh(-radius, radius, -radius, radius, 0.0, radius * 4.0);

        let light_vp = ortho * snapped_view;

        // Store as f32 column-major.
        let m32 = light_vp.as_mat4();
        result.light_matrices[cascade] = m32.to_cols_array_2d();
    }

    result
}

// ---------------------------------------------------------------------------
// Sky / atmosphere configuration
// ---------------------------------------------------------------------------

/// Rendering mode for the sky background.
///
/// Mirrors Mapbox GL JS v3's `sky-type` style property.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SkyType {
    /// Physically-based Rayleigh + Mie atmospheric scattering (default).
    #[default]
    Atmosphere,
    /// Simple radial gradient (cheaper, stylised look).
    Gradient,
}

/// User-facing sky / atmosphere configuration.
///
/// When attached to a [`StyleDocument`] or set directly on [`MapState`],
/// this enables a procedural sky background rendered behind all scene
/// geometry.
///
/// Default values produce a physically-plausible Earth-like atmosphere
/// with the sun matching the directional light position from
/// [`LightConfig`].
#[derive(Debug, Clone, PartialEq)]
pub struct SkyConfig {
    /// Rendering mode.  Default: [`SkyType::Atmosphere`].
    pub sky_type: SkyType,

    /// Sun position as `[azimuth_deg, altitude_deg]`.
    ///
    /// - `azimuth_deg`: compass bearing (0 = north, 90 = east).
    /// - `altitude_deg`: elevation above the horizon (0 = horizon, 90 = zenith).
    ///
    /// When `None`, inherits from the directional light direction in
    /// [`LightConfig`].
    pub sun_position: Option<[f32; 2]>,

    /// Sun brightness multiplier (0–100).  Default: `10.0`.
    pub sun_intensity: f32,

    /// Tint for Rayleigh scattering (linear RGB, 0–1).  Default: white.
    pub atmosphere_color: [f32; 3],

    /// Tint for Mie scattering / halo (linear RGB, 0–1).  Default: white.
    pub halo_color: [f32; 3],

    /// Overall sky opacity (0–1).  Default: `1.0`.
    ///
    /// At `0.0` the sky pass is skipped entirely (clear-colour only).
    pub opacity: f32,
}

impl Default for SkyConfig {
    fn default() -> Self {
        Self {
            sky_type: SkyType::default(),
            sun_position: None,
            sun_intensity: 10.0,
            atmosphere_color: [1.0, 1.0, 1.0],
            halo_color: [1.0, 1.0, 1.0],
            opacity: 1.0,
        }
    }
}

/// Pre-computed sky parameters ready for GPU uniform upload.
///
/// Computed once per frame from the [`SkyConfig`] stored on
/// [`MapState`].  Both WGPU and Bevy renderers consume this struct.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComputedSky {
    /// Unit direction vector **toward** the sun in world space.
    pub sun_direction: [f32; 3],
    /// Sun brightness multiplier.
    pub sun_intensity: f32,
    /// Rayleigh scattering tint (linear RGB).
    pub rayleigh_color: [f32; 3],
    /// Mie scattering tint (linear RGB).
    pub mie_color: [f32; 3],
    /// `1.0` when sky rendering is enabled, `0.0` when disabled.
    pub sky_enabled: f32,
}

impl Default for ComputedSky {
    fn default() -> Self {
        Self {
            sun_direction: [0.0, 0.0, 1.0],
            sun_intensity: 0.0,
            rayleigh_color: [1.0, 1.0, 1.0],
            mie_color: [1.0, 1.0, 1.0],
            sky_enabled: 0.0, // disabled by default (no SkyConfig set)
        }
    }
}

/// Compute GPU-ready sky parameters from the user config.
///
/// `fallback_sun` is the directional light direction `[azimuth_deg, altitude_deg]`
/// used when the sky config does not specify an explicit sun position.
pub fn compute_sky(config: &SkyConfig, fallback_sun: [f32; 2]) -> ComputedSky {
    let enabled = if config.opacity > 0.0 { 1.0 } else { 0.0 };

    let [azimuth_deg, altitude_deg] = config.sun_position.unwrap_or(fallback_sun);
    let azimuth = azimuth_deg.to_radians();
    let altitude = altitude_deg.to_radians();
    let cos_alt = altitude.cos();
    let dir = [
        azimuth.sin() * cos_alt,
        azimuth.cos() * cos_alt,
        altitude.sin(),
    ];
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let sun_direction = if len > 1e-6 {
        [dir[0] / len, dir[1] / len, dir[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    };

    ComputedSky {
        sun_direction,
        sun_intensity: config.sun_intensity,
        rayleigh_color: config.atmosphere_color,
        mie_color: config.halo_color,
        sky_enabled: enabled,
    }
}

// ---------------------------------------------------------------------------
// Fog / atmosphere configuration
// ---------------------------------------------------------------------------

/// User-facing fog/atmosphere configuration.
///
/// Mirrors MapLibre's `sky` / Mapbox's `fog` style properties.
/// When attached to a [`StyleDocument`] or set directly on [`MapState`],
/// these values override the default pitch-based atmospheric fog.
///
/// Omitted fields (`None`) fall back to the automatic camera-derived
/// defaults so users can override only the aspects they care about.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FogConfig {
    /// Fog tint colour (RGBA, linear).
    ///
    /// When `None`, derived automatically from the background colour and
    /// camera pitch (the existing atmospheric-clear-colour behaviour).
    pub color: Option<[f32; 4]>,

    /// Fog range as `[start, end]` — fractions of the camera visible range.
    ///
    /// `0.0` = at the camera eye, `1.0` = at the computed visible-range
    /// horizon.  Default: `[0.55, 1.05]`.
    pub range: Option<[f32; 2]>,

    /// Peak fog density `[0.0, 1.0]`.
    ///
    /// When `None`, the density is computed from camera pitch (0 at
    /// top-down, ramping to 0.9 near the horizon).
    pub density: Option<f32>,

    /// Horizon / sky colour (RGBA, linear).
    ///
    /// Used as the clear-colour background when the camera is pitched
    /// toward the horizon.  When `None`, derived from the base
    /// background colour.
    pub horizon_color: Option<[f32; 4]>,

    /// Horizon blend factor `[0.0, 1.0]`.
    ///
    /// Controls how strongly the horizon colour mixes into the
    /// background as pitch increases.  When `None`, automatic.
    pub horizon_blend: Option<f32>,
}

/// Pre-computed fog parameters ready for GPU uniform upload.
///
/// Computed by the engine each frame from camera state, the optional
/// [`FogConfig`], and the background colour.  Both WGPU and Bevy
/// renderers consume this struct directly instead of duplicating the
/// fog math.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComputedFog {
    /// Fog / horizon tint colour (RGBA, linear).
    pub fog_color: [f32; 4],
    /// Distance from the camera eye at which fog begins (meters).
    pub fog_start: f32,
    /// Distance from the camera eye at which fog reaches full density (meters).
    pub fog_end: f32,
    /// Peak fog density `[0.0, 1.0]`.
    pub fog_density: f32,
    /// Background clear colour after atmospheric tinting.
    pub clear_color: [f32; 4],
}

impl Default for ComputedFog {
    fn default() -> Self {
        Self {
            fog_color: [1.0; 4],
            fog_start: 10_000.0,
            fog_end: 20_000.0,
            fog_density: 0.0,
            clear_color: [1.0; 4],
        }
    }
}

/// Blend `base` toward a slightly lifted "horizon" colour as `pitch`
/// increases past 0.25 rad.
///
/// This is the canonical implementation used by both WGPU and Bevy
/// renderers.
pub fn atmospheric_clear_color(base: [f32; 4], pitch: f64) -> [f32; 4] {
    let t = (((pitch - 0.25) / 1.0).clamp(0.0, 1.0)) as f32;
    let horizon = [
        (base[0] * 0.92 + 0.05).clamp(0.0, 1.0),
        (base[1] * 0.95 + 0.06).clamp(0.0, 1.0),
        (base[2] * 0.98 + 0.08).clamp(0.0, 1.0),
        base[3],
    ];
    [
        base[0] * (1.0 - t) + horizon[0] * t,
        base[1] * (1.0 - t) + horizon[1] * t,
        base[2] * (1.0 - t) + horizon[2] * t,
        base[3],
    ]
}

/// Compute fog parameters from camera state and optional user config.
///
/// This centralises the fog math that was previously duplicated in the
/// WGPU and Bevy renderers.
pub fn compute_fog(
    pitch: f64,
    camera_distance: f64,
    background_color: [f32; 4],
    config: Option<&FogConfig>,
) -> ComputedFog {
    let auto_clear = atmospheric_clear_color(background_color, pitch);

    // Fog density: stays at 0 until the camera is meaningfully pitched
    // (≥ 0.75 rad ≈ 43°) and tops out at 0.7 so the foreground never
    // looks like it is sitting inside a milk-white blanket. The cull
    // edge is still hidden because the fog *range* terminates near the
    // horizon-cull radius (see below).
    let auto_density = (((pitch - 0.75) / 0.45).clamp(0.0, 1.0) as f32) * 0.7;

    // Auto fog range mirrors the pitch-adaptive horizon radius used by
    // the raster tile selector (`pitch_horizon_radius_m` in map_state):
    //   factor = 1.6 + 12.5 * (pitch / PI/2)^2
    // Fog starts at 55% of the horizon distance (so the near foreground
    // stays crisp) and reaches full density at ~98% -- just inside the
    // cull edge so tiles fade rather than pop.
    let normalized_pitch = (pitch / std::f64::consts::FRAC_PI_2).clamp(0.0, 1.0);
    let horizon_factor = 1.6 + 12.5 * normalized_pitch * normalized_pitch;
    let horizon_distance = camera_distance * horizon_factor;
    let auto_start = (horizon_distance * 0.55) as f32;
    let auto_end = (horizon_distance * 0.98) as f32;

    let (fog_start, fog_end) = match config.and_then(|c| c.range) {
        Some([s, e]) => ((horizon_distance as f32) * s, (horizon_distance as f32) * e),
        None => (auto_start, auto_end),
    };

    let fog_density = config.and_then(|c| c.density).unwrap_or(auto_density);

    let fog_color = config.and_then(|c| c.color).unwrap_or(auto_clear);

    let clear_color = match config.and_then(|c| c.horizon_color) {
        Some(horizon) => {
            let blend = config
                .and_then(|c| c.horizon_blend)
                .unwrap_or_else(|| ((pitch - 0.25) / 1.0).clamp(0.0, 1.0) as f32);
            [
                background_color[0] * (1.0 - blend) + horizon[0] * blend,
                background_color[1] * (1.0 - blend) + horizon[1] * blend,
                background_color[2] * (1.0 - blend) + horizon[2] * blend,
                background_color[3],
            ]
        }
        None => auto_clear,
    };

    ComputedFog {
        fog_color,
        fog_start,
        fog_end,
        fog_density,
        clear_color,
    }
}

// ---------------------------------------------------------------------------
// Precipitation / weather configuration
// ---------------------------------------------------------------------------

/// Type of precipitation effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PrecipitationType {
    /// Rainfall with velocity-aligned elongated droplets.
    #[default]
    Rain,
    /// Snowfall with screen-aligned flakes and horizontal oscillation.
    Snow,
}

/// User-facing precipitation configuration.
///
/// Follows the Mapbox GL JS v3 style-spec for `"rain"` and `"snow"`.
/// When attached to a [`StyleDocument`] or set directly on [`MapState`],
/// these values drive the GPU particle precipitation effect.
///
/// Multiple precipitation layers can coexist (e.g. rain + snow).
#[derive(Debug, Clone, PartialEq)]
pub struct PrecipitationConfig {
    /// Precipitation type.
    pub kind: PrecipitationType,
    /// Particle density `[0, 1]`.  Controls how many of the 16 000
    /// particles are visible.  Default: `0.5`.
    pub density: f32,
    /// Speed / intensity multiplier `[0, 1]`.  Default: `0.5`.
    pub intensity: f32,
    /// Particle colour (linear RGBA).  Default: rain = `[0.66, 0.68, 0.74, 0.7]`,
    /// snow = `[1.0, 1.0, 1.0, 0.8]`.
    pub color: [f32; 4],
    /// Fall direction as `[azimuth_deg, polar_deg]`.
    ///
    /// - `azimuth_deg`: compass bearing of the wind (0 = north, 90 = east).
    /// - `polar_deg`: tilt from vertical (0 = straight down, 90 = horizontal).
    ///
    /// Default: rain = `[0, 80]`, snow = `[0, 50]`.
    pub direction: [f32; 2],
    /// Screen-space vignette strength `[0, 1]`.  Darkens screen edges for
    /// atmospheric effect.  Default: `0.3`.
    pub vignette: f32,
    /// Vignette tint colour (linear RGBA).  Default: `[0.27, 0.27, 0.27, 1.0]`.
    pub vignette_color: [f32; 4],
    /// Screen-center thinning intensity `[0, 1]`.  Reduces particle
    /// density near the viewport center (focus area).  Default: `0.57`.
    pub center_thinning: f32,
    /// Particle size.
    ///
    /// - Rain: `[width, height]` in world units.  Default: `[1.0, 10.0]`.
    /// - Snow: billboard radius in world units (only `.x` used).  Default: `[4.0, 4.0]`.
    pub particle_size: [f32; 2],
}

impl PrecipitationConfig {
    /// Default configuration for rain.
    pub fn rain() -> Self {
        Self {
            kind: PrecipitationType::Rain,
            density: 0.5,
            intensity: 0.5,
            color: [0.66, 0.68, 0.74, 0.7],
            direction: [0.0, 80.0],
            vignette: 0.3,
            vignette_color: [0.27, 0.27, 0.27, 1.0],
            center_thinning: 0.57,
            particle_size: [1.0, 10.0],
        }
    }

    /// Default configuration for snow.
    pub fn snow() -> Self {
        Self {
            kind: PrecipitationType::Snow,
            density: 0.5,
            intensity: 0.5,
            color: [1.0, 1.0, 1.0, 0.8],
            direction: [0.0, 50.0],
            vignette: 0.3,
            vignette_color: [0.27, 0.27, 0.27, 1.0],
            center_thinning: 0.57,
            particle_size: [4.0, 4.0],
        }
    }
}

impl Default for PrecipitationConfig {
    fn default() -> Self {
        Self::rain()
    }
}

/// Pre-computed precipitation parameters ready for GPU uniform upload.
///
/// Computed each frame from [`PrecipitationConfig`] and the current
/// camera state.  Both WGPU and Bevy renderers consume this struct.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComputedPrecipitation {
    /// `0` = rain, `1` = snow.
    pub mode: u32,
    /// Number of particles to render (0..16000).
    pub particle_count: u32,
    /// Fall direction unit vector in world space.
    pub direction: [f32; 3],
    /// Velocity (world units per second).
    pub velocity: f32,
    /// Velocity cone half-aperture (degrees).
    pub cone_aperture: f32,
    /// Particle colour (linear RGBA).
    pub color: [f32; 4],
    /// Particle size `[width, height]` or `[radius, radius]`.
    pub particle_size: [f32; 2],
    /// Box half-extent around the camera.
    pub box_size: f32,
    /// Center-thinning parameters: `[start, range, fade_power]`.
    pub thinning_shape: [f32; 3],
    /// Ratio of particles affected by center thinning.
    pub thinning_affected_ratio: f32,
    /// Per-particle random offset for thinning.
    pub thinning_particle_offset: f32,
    /// Horizontal oscillation radius (snow only).
    pub oscillation_radius: f32,
    /// Horizontal oscillation rate (snow only).
    pub oscillation_rate: f32,
    /// Billboard size for snow (world units).
    pub billboard_size: f32,
    /// Vignette parameters: `[strength, color_r, color_g, color_b]`.
    pub vignette: [f32; 4],
    /// Whether precipitation is enabled.
    pub enabled: bool,
}

impl Default for ComputedPrecipitation {
    fn default() -> Self {
        Self {
            mode: 0,
            particle_count: 0,
            direction: [0.0, 0.0, -1.0],
            velocity: 0.0,
            cone_aperture: 0.0,
            color: [0.0; 4],
            particle_size: [0.0; 2],
            box_size: 0.0,
            thinning_shape: [0.0; 3],
            thinning_affected_ratio: 0.0,
            thinning_particle_offset: 0.0,
            oscillation_radius: 0.0,
            oscillation_rate: 0.0,
            billboard_size: 0.0,
            vignette: [0.0; 4],
            enabled: false,
        }
    }
}

/// Compute GPU-ready precipitation parameters from the user config.
pub fn compute_precipitation(config: &PrecipitationConfig) -> ComputedPrecipitation {
    let is_snow = config.kind == PrecipitationType::Snow;

    // Direction from [azimuth_deg, polar_deg] → world-space unit vector.
    // Azimuth: compass bearing (0 = north, 90 = east).
    // Polar: angle from zenith (0 = straight down, 90 = horizontal).
    let azimuth = config.direction[0].to_radians();
    let polar = config.direction[1].to_radians();
    let sin_polar = polar.sin();
    let direction = [
        azimuth.sin() * sin_polar,
        azimuth.cos() * sin_polar,
        -polar.cos(), // negative Z = downward
    ];
    let len =
        (direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2])
            .sqrt();
    let direction = if len > 1e-6 {
        [direction[0] / len, direction[1] / len, direction[2] / len]
    } else {
        [0.0, 0.0, -1.0]
    };

    let (velocity, box_size, cone_aperture) = if is_snow {
        (40.0 * config.intensity.max(0.01), 2000.0, 25.0)
    } else {
        (300.0 * config.intensity.max(0.01), 2500.0, 0.0)
    };

    let particle_count = ((config.density * 16_000.0).round() as u32).min(16_000);

    // Center-thinning shape: [start, range, fade_power].
    let thinning_intensity = config.center_thinning;
    let thinning_shape = [
        0.46 * thinning_intensity,
        1.17 * thinning_intensity,
        0.17_f32.max(0.01),
    ];

    ComputedPrecipitation {
        mode: if is_snow { 1 } else { 0 },
        particle_count,
        direction,
        velocity,
        cone_aperture,
        color: config.color,
        particle_size: config.particle_size,
        box_size,
        thinning_shape,
        thinning_affected_ratio: 1.0,
        thinning_particle_offset: -0.2,
        oscillation_radius: if is_snow { 25.0 } else { 0.0 },
        oscillation_rate: if is_snow { 1.5 } else { 0.0 },
        billboard_size: if is_snow {
            config.particle_size[0]
        } else {
            0.0
        },
        vignette: [
            config.vignette,
            config.vignette_color[0],
            config.vignette_color[1],
            config.vignette_color[2],
        ],
        enabled: particle_count > 0,
    }
}

// ===========================================================================
// Raster particle / flow field visualization
// ===========================================================================

/// A 2-D velocity field (u, v) on a regular geographic grid.
///
/// Used as input for raster-particle flow visualization.  The grid is
/// oriented row-major, bottom-to-top (south → north), and each cell
/// stores an eastward (`u`) and northward (`v`) velocity component in
/// arbitrary units.
#[derive(Debug, Clone)]
pub struct FlowField {
    /// Grid width (number of columns).
    pub width: u32,
    /// Grid height (number of rows).
    pub height: u32,
    /// Eastward velocity component per cell (row-major, south-to-north).
    pub u_data: Vec<f32>,
    /// Northward velocity component per cell (row-major, south-to-north).
    pub v_data: Vec<f32>,
    /// Geographic bounds of the grid (south-west to north-east).
    pub bounds: rustial_math::GeoBounds,
    /// Maximum representable speed — used to normalise velocity to `[0, 1]`.
    /// If `0.0`, the maximum is derived from the data.
    pub max_speed: f32,
}

impl FlowField {
    /// Derive the actual maximum speed from the data.
    pub fn derived_max_speed(&self) -> f32 {
        if self.max_speed > 0.0 {
            return self.max_speed;
        }
        let mut mx: f32 = 0.0;
        for i in 0..self.u_data.len() {
            let spd = (self.u_data[i] * self.u_data[i] + self.v_data[i] * self.v_data[i]).sqrt();
            if spd > mx {
                mx = spd;
            }
        }
        mx.max(1e-6)
    }
}

/// User-facing configuration for raster-particle flow visualization.
///
/// Follows the Mapbox GL JS v3 style-spec for `"raster-particle"` layers.
#[derive(Debug, Clone, PartialEq)]
pub struct RasterParticleConfig {
    /// Number of particles.  Rounded up to the nearest perfect square
    /// for the position texture.  Default: `4096`.
    pub particle_count: u32,
    /// Velocity multiplier `[0, 10]`.  Default: `0.25`.
    pub speed_factor: f32,
    /// Trail fade opacity per frame `(0, 1]`.  Lower = longer trails.
    /// Default: `0.96`.
    pub fade_opacity: f32,
    /// Per-frame probability of resetting a particle to a new random
    /// position `[0, 1]`.  Higher = less coherent trails.  Default: `0.004`.
    pub reset_rate: f32,
    /// Particle colour (linear RGBA).  When a colour ramp is desired the
    /// renderer can override this with speed-mapped colours.
    /// Default: `[1.0, 1.0, 1.0, 1.0]`.
    pub color: [f32; 4],
    /// Maximum speed used to normalise velocity.  `0.0` = auto-derive
    /// from the flow field.  Default: `0.0`.
    pub max_speed: f32,
    /// Point-sprite size in pixels.  Default: `2.0`.
    pub particle_size: f32,
}

impl Default for RasterParticleConfig {
    fn default() -> Self {
        Self {
            particle_count: 4096,
            speed_factor: 0.25,
            fade_opacity: 0.96,
            reset_rate: 0.004,
            color: [1.0, 1.0, 1.0, 1.0],
            max_speed: 0.0,
            particle_size: 2.0,
        }
    }
}

/// Pre-computed, GPU-ready raster-particle parameters for one frame.
#[derive(Debug, Clone)]
pub struct ComputedRasterParticle {
    /// Number of particles.
    pub particle_count: u32,
    /// Side length of the square position texture (`ceil(sqrt(count))`).
    pub tex_size: u32,
    /// Velocity multiplier.
    pub speed_factor: f32,
    /// Trail fade opacity.
    pub fade_opacity: f32,
    /// Per-frame reset probability.
    pub reset_rate: f32,
    /// Base particle colour (linear RGBA).
    pub color: [f32; 4],
    /// Maximum speed (normalisation denominator).
    pub max_speed: f32,
    /// Point-sprite size in pixels.
    pub particle_size: f32,
    /// Whether the flow visualization is enabled.
    pub enabled: bool,
}

impl Default for ComputedRasterParticle {
    fn default() -> Self {
        Self {
            particle_count: 0,
            tex_size: 0,
            speed_factor: 0.25,
            fade_opacity: 0.96,
            reset_rate: 0.004,
            color: [1.0; 4],
            max_speed: 1.0,
            particle_size: 2.0,
            enabled: false,
        }
    }
}

/// Compute GPU-ready raster-particle parameters from user configuration.
pub fn compute_raster_particle(
    config: &RasterParticleConfig,
    flow: Option<&FlowField>,
) -> ComputedRasterParticle {
    let count = config.particle_count.max(1);
    let tex_size = (count as f32).sqrt().ceil() as u32;
    let max_speed = if config.max_speed > 0.0 {
        config.max_speed
    } else {
        flow.map(|f| f.derived_max_speed()).unwrap_or(1.0)
    };
    ComputedRasterParticle {
        particle_count: tex_size * tex_size,
        tex_size,
        speed_factor: config.speed_factor,
        fade_opacity: config.fade_opacity.clamp(0.0, 1.0),
        reset_rate: config.reset_rate.clamp(0.0, 1.0),
        color: config.color,
        max_speed: max_speed.max(1e-6),
        particle_size: config.particle_size.max(0.5),
        enabled: count > 0 && flow.is_some(),
    }
}

/// Interpolation behaviour for style values.
///
/// Implementors must also provide [`FromFeatureStateProperty`] so that
/// feature-state-driven [`StyleValue::FeatureState`] variants can attempt
/// conversion from [`PropertyValue`] during evaluation.
pub trait StyleInterpolatable: Clone + FromFeatureStateProperty {
    /// Sample between two stop values.
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self;
}

impl StyleInterpolatable for f32 {
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        *a + (*b - *a) * t.clamp(0.0, 1.0)
    }
}

impl StyleInterpolatable for [f32; 4] {
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            a[3] + (b[3] - a[3]) * t,
        ]
    }
}

impl StyleInterpolatable for bool {
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        if t < 1.0 {
            *a
        } else {
            *b
        }
    }
}

impl StyleInterpolatable for String {
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        if t < 1.0 {
            a.clone()
        } else {
            b.clone()
        }
    }
}

impl StyleInterpolatable for SymbolTextJustify {
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        if t < 1.0 {
            *a
        } else {
            *b
        }
    }
}

impl StyleInterpolatable for SymbolTextTransform {
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        if t < 1.0 {
            *a
        } else {
            *b
        }
    }
}

impl StyleInterpolatable for SymbolIconTextFit {
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        if t < 1.0 {
            *a
        } else {
            *b
        }
    }
}

// ---------------------------------------------------------------------------
// Style transitions
// ---------------------------------------------------------------------------

/// Transition timing specification.
///
/// Mirrors Mapbox GL JS `TransitionSpecification`:
/// ```json
/// { "duration": 300, "delay": 0 }
/// ```
///
/// Both values are in **seconds** (Mapbox uses milliseconds — we convert
/// at the JSON-parsing boundary).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransitionSpec {
    /// Transition duration in seconds.  Default: `0.3` (300 ms).
    pub duration: f32,
    /// Delay before the transition begins, in seconds.  Default: `0.0`.
    pub delay: f32,
}

impl Default for TransitionSpec {
    fn default() -> Self {
        Self {
            duration: 0.3,
            delay: 0.0,
        }
    }
}

impl TransitionSpec {
    /// A zero-duration transition (instant snap).
    pub const INSTANT: Self = Self {
        duration: 0.0,
        delay: 0.0,
    };

    /// Returns `true` when `duration + delay > 0`.
    pub fn is_active(&self) -> bool {
        self.duration > 0.0 || self.delay > 0.0
    }
}

/// Cubic ease-in-out curve matching Mapbox's `easeCubicInOut`.
///
/// Maps `t ∈ [0, 1]` to a smoothly accelerating/decelerating value.
fn ease_cubic_in_out(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    if t < 0.5 {
        4.0 * t * t * t
    } else {
        let f = 2.0 * t - 2.0;
        0.5 * f * f * f + 1.0
    }
}

/// A single property undergoing a timed transition.
///
/// Holds the prior value, the target value, and the timing window.
/// Call [`resolve`](Self::resolve) each frame to get the interpolated
/// output.
#[derive(Debug, Clone)]
pub struct Transitioning<T: StyleInterpolatable> {
    /// Value we are transitioning **from** (captured at the moment the
    /// property changed).
    prior: T,
    /// Value we are transitioning **to**.
    target: T,
    /// Monotonic time (seconds) at which the transition begins (after delay).
    begin: f64,
    /// Monotonic time (seconds) at which the transition ends.
    end: f64,
}

impl<T: StyleInterpolatable> Transitioning<T> {
    /// Create a new transition.
    ///
    /// - `prior`: the value before the change.
    /// - `target`: the new value.
    /// - `now`: current monotonic time (seconds).
    /// - `spec`: transition timing.
    pub fn new(prior: T, target: T, now: f64, spec: &TransitionSpec) -> Self {
        let begin = now + spec.delay as f64;
        let end = begin + spec.duration as f64;
        Self {
            prior,
            target,
            begin,
            end,
        }
    }

    /// Create a completed (instant) transition.
    pub fn settled(value: T) -> Self {
        Self {
            prior: value.clone(),
            target: value,
            begin: 0.0,
            end: 0.0,
        }
    }

    /// Resolve the current interpolated value.
    pub fn resolve(&self, now: f64) -> T {
        if now >= self.end {
            return self.target.clone();
        }
        if now < self.begin {
            return self.prior.clone();
        }
        let duration = self.end - self.begin;
        if duration <= 0.0 {
            return self.target.clone();
        }
        let t = ((now - self.begin) / duration) as f32;
        T::interpolate(&self.prior, &self.target, ease_cubic_in_out(t))
    }

    /// Returns `true` when the transition is still in progress.
    pub fn is_active(&self, now: f64) -> bool {
        now < self.end
    }

    /// The target value (what we're transitioning toward).
    pub fn target(&self) -> &T {
        &self.target
    }

    /// Update the target, restarting the transition from the current
    /// interpolated value.
    pub fn retarget(&mut self, new_target: T, now: f64, spec: &TransitionSpec) {
        let current = self.resolve(now);
        self.prior = current;
        self.target = new_target;
        self.begin = now + spec.delay as f64;
        self.end = self.begin + spec.duration as f64;
    }
}

/// Per-layer transition state for all transitionable paint properties.
///
/// Stores a [`Transitioning`] wrapper for each property that supports
/// transitions.  The engine updates this state each frame in the
/// style-evaluation loop.
#[derive(Debug, Clone)]
pub struct LayerTransitionState {
    /// The transition spec to use for this layer's properties.
    pub spec: TransitionSpec,
    /// Layer opacity transition.
    pub opacity: Transitioning<f32>,
    /// Primary fill/stroke/circle colour transition.
    pub color: Transitioning<[f32; 4]>,
    /// Secondary colour (outline, stroke).
    pub secondary_color: Transitioning<[f32; 4]>,
    /// Primary width (line width, circle radius, outline width).
    pub width: Transitioning<f32>,
    /// Fill-extrusion height.
    pub height: Transitioning<f32>,
    /// Fill-extrusion base.
    pub base: Transitioning<f32>,
}

impl LayerTransitionState {
    /// Create initial (settled) state from evaluated property values.
    pub fn from_initial(
        spec: TransitionSpec,
        opacity: f32,
        color: [f32; 4],
        secondary_color: [f32; 4],
        width: f32,
        height: f32,
        base: f32,
    ) -> Self {
        Self {
            spec,
            opacity: Transitioning::settled(opacity),
            color: Transitioning::settled(color),
            secondary_color: Transitioning::settled(secondary_color),
            width: Transitioning::settled(width),
            height: Transitioning::settled(height),
            base: Transitioning::settled(base),
        }
    }

    /// Update a property, starting a transition if the value changed.
    fn update_f32(trans: &mut Transitioning<f32>, new_val: f32, now: f64, spec: &TransitionSpec) {
        if (trans.target() - new_val).abs() > 1e-6 {
            trans.retarget(new_val, now, spec);
        }
    }

    fn update_color(
        trans: &mut Transitioning<[f32; 4]>,
        new_val: [f32; 4],
        now: f64,
        spec: &TransitionSpec,
    ) {
        let old = trans.target();
        let diff = (old[0] - new_val[0]).abs()
            + (old[1] - new_val[1]).abs()
            + (old[2] - new_val[2]).abs()
            + (old[3] - new_val[3]).abs();
        if diff > 1e-5 {
            trans.retarget(new_val, now, spec);
        }
    }

    /// Update all properties from freshly evaluated values.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        now: f64,
        opacity: f32,
        color: [f32; 4],
        secondary_color: [f32; 4],
        width: f32,
        height: f32,
        base: f32,
    ) {
        let spec = self.spec;
        Self::update_f32(&mut self.opacity, opacity, now, &spec);
        Self::update_color(&mut self.color, color, now, &spec);
        Self::update_color(&mut self.secondary_color, secondary_color, now, &spec);
        Self::update_f32(&mut self.width, width, now, &spec);
        Self::update_f32(&mut self.height, height, now, &spec);
        Self::update_f32(&mut self.base, base, now, &spec);
    }

    /// Resolve all transitioned values for the current time.
    pub fn resolve(&self, now: f64) -> ResolvedTransitions {
        ResolvedTransitions {
            opacity: self.opacity.resolve(now),
            color: self.color.resolve(now),
            secondary_color: self.secondary_color.resolve(now),
            width: self.width.resolve(now),
            height: self.height.resolve(now),
            base: self.base.resolve(now),
        }
    }

    /// Returns `true` if any property is still mid-transition.
    pub fn has_active_transitions(&self, now: f64) -> bool {
        self.opacity.is_active(now)
            || self.color.is_active(now)
            || self.secondary_color.is_active(now)
            || self.width.is_active(now)
            || self.height.is_active(now)
            || self.base.is_active(now)
    }
}

/// Snapshot of all resolved transition values for a single layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedTransitions {
    /// Resolved opacity.
    pub opacity: f32,
    /// Resolved primary colour.
    pub color: [f32; 4],
    /// Resolved secondary colour (e.g. outline).
    pub secondary_color: [f32; 4],
    /// Resolved width.
    pub width: f32,
    /// Resolved height.
    pub height: f32,
    /// Resolved base height.
    pub base: f32,
}

/// Factory for constructing a fresh raster tile source when a style document is applied.
pub type RasterSourceFactory = Arc<dyn Fn() -> Box<dyn TileSource> + Send + Sync>;

/// Factory for constructing a fresh streamed vector tile source when a style document is applied.
pub type VectorTileSourceFactory = Arc<dyn Fn() -> Box<dyn TileSource> + Send + Sync>;

/// Factory for constructing a fresh terrain elevation source when a style document is applied.
pub type TerrainSourceFactory = Arc<dyn Fn() -> Box<dyn ElevationSource> + Send + Sync>;

/// Enumerates style/runtime source families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StyleSourceKind {
    /// Raster tile source.
    Raster,
    /// Terrain / raster-dem source.
    Terrain,
    /// In-memory GeoJSON-like feature source.
    GeoJson,
    /// Vector-tile-like feature source resolved into vector features by the host.
    VectorTile,
    /// Image source lowered onto raster rendering.
    Image,
    /// Video source — georeferenced dynamic overlay.
    Video,
    /// Canvas source — georeferenced dynamic overlay.
    Canvas,
    /// Model instance source.
    Model,
    /// Raster-array source for multi-band data (e.g. wind u/v components).
    RasterArray,
}

impl StyleSourceKind {
    /// Stable string name for diagnostics and JSON interop.
    pub fn as_str(self) -> &'static str {
        match self {
            StyleSourceKind::Raster => "raster",
            StyleSourceKind::Terrain => "terrain",
            StyleSourceKind::GeoJson => "geojson",
            StyleSourceKind::VectorTile => "vector",
            StyleSourceKind::Image => "image",
            StyleSourceKind::Video => "video",
            StyleSourceKind::Canvas => "canvas",
            StyleSourceKind::Model => "model",
            StyleSourceKind::RasterArray => "raster-array",
        }
    }
}

/// Source registry entry.
#[derive(Clone)]
pub enum StyleSource {
    /// Raster tile source.
    Raster(RasterSource),
    /// Terrain/elevation source.
    Terrain(TerrainSource),
    /// In-memory vector feature source.
    GeoJson(GeoJsonSource),
    /// Vector-tile-like source represented as resolved features.
    VectorTile(VectorTileSource),
    /// Image source lowered onto raster rendering.
    Image(ImageSource),
    /// Video source — georeferenced dynamic overlay.
    Video(VideoSource),
    /// Canvas source — georeferenced dynamic overlay.
    Canvas(CanvasSource),
    /// In-memory model instance source.
    Model(ModelSource),
    /// Raster-array source for multi-band flow data.
    RasterArray(RasterArraySource),
}

impl StyleSource {
    /// Human-readable source kind.
    pub fn kind_name(&self) -> &'static str {
        self.kind().as_str()
    }

    /// Enumerated source kind.
    pub fn kind(&self) -> StyleSourceKind {
        match self {
            StyleSource::Raster(_) => StyleSourceKind::Raster,
            StyleSource::Terrain(_) => StyleSourceKind::Terrain,
            StyleSource::GeoJson(_) => StyleSourceKind::GeoJson,
            StyleSource::VectorTile(_) => StyleSourceKind::VectorTile,
            StyleSource::Image(_) => StyleSourceKind::Image,
            StyleSource::Video(_) => StyleSourceKind::Video,
            StyleSource::Canvas(_) => StyleSourceKind::Canvas,
            StyleSource::Model(_) => StyleSourceKind::Model,
            StyleSource::RasterArray(_) => StyleSourceKind::RasterArray,
        }
    }
}

impl fmt::Debug for StyleSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StyleSource::Raster(src) => f.debug_tuple("Raster").field(src).finish(),
            StyleSource::Terrain(src) => f.debug_tuple("Terrain").field(src).finish(),
            StyleSource::GeoJson(src) => f.debug_tuple("GeoJson").field(src).finish(),
            StyleSource::VectorTile(src) => f.debug_tuple("VectorTile").field(src).finish(),
            StyleSource::Image(src) => f.debug_tuple("Image").field(src).finish(),
            StyleSource::Video(src) => f.debug_tuple("Video").field(src).finish(),
            StyleSource::Canvas(src) => f.debug_tuple("Canvas").field(src).finish(),
            StyleSource::Model(src) => f.debug_tuple("Model").field(src).finish(),
            StyleSource::RasterArray(src) => f.debug_tuple("RasterArray").field(src).finish(),
        }
    }
}

/// Raster tile source entry.
#[derive(Clone)]
pub struct RasterSource {
    /// Maximum tile-cache capacity used by the created tile layer.
    pub cache_capacity: usize,
    /// Tile-selection policy for the created tile layer.
    pub selection: TileSelectionConfig,
    /// Factory used to build a fresh tile source each time the style is applied.
    pub factory: RasterSourceFactory,
}

impl RasterSource {
    /// Create a raster source from a tile-source factory.
    pub fn new(factory: impl Fn() -> Box<dyn TileSource> + Send + Sync + 'static) -> Self {
        Self {
            cache_capacity: 256,
            selection: TileSelectionConfig::default(),
            factory: Arc::new(factory),
        }
    }

    /// Set tile cache capacity.
    pub fn with_cache_capacity(mut self, cache_capacity: usize) -> Self {
        self.cache_capacity = cache_capacity;
        self
    }

    /// Set tile-selection policy.
    pub fn with_selection(mut self, selection: TileSelectionConfig) -> Self {
        self.selection = selection;
        self
    }
}

impl fmt::Debug for RasterSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RasterSource")
            .field("cache_capacity", &self.cache_capacity)
            .field("selection", &self.selection)
            .finish_non_exhaustive()
    }
}

/// Raster-array source for multi-band velocity data.
///
/// Holds a [`FlowField`] that provides the u/v velocity grid.  The
/// associated raster-particle layer will visualise this as an animated
/// flow-field particle overlay.
#[derive(Debug, Clone)]
pub struct RasterArraySource {
    /// The velocity field driving the particle advection.
    pub flow: std::sync::Arc<FlowField>,
}

impl RasterArraySource {
    /// Create from an owned flow field.
    pub fn new(flow: FlowField) -> Self {
        Self {
            flow: std::sync::Arc::new(flow),
        }
    }
}

/// Terrain source entry.
#[derive(Clone)]
pub struct TerrainSource {
    /// Whether terrain is enabled.
    pub enabled: bool,
    /// Terrain vertical exaggeration.
    pub vertical_exaggeration: f64,
    /// Terrain mesh resolution.
    pub mesh_resolution: u16,
    /// Terrain skirt depth in meters.
    pub skirt_depth: f64,
    /// Terrain cache capacity.
    pub cache_capacity: usize,
    /// Factory used to build a fresh elevation source each time the style is applied.
    pub factory: TerrainSourceFactory,
}

impl TerrainSource {
    /// Create a terrain source from an elevation-source factory.
    pub fn new(factory: impl Fn() -> Box<dyn ElevationSource> + Send + Sync + 'static) -> Self {
        Self {
            enabled: true,
            vertical_exaggeration: 1.0,
            mesh_resolution: 64,
            skirt_depth: 100.0,
            cache_capacity: 256,
            factory: Arc::new(factory),
        }
    }

    /// Set terrain cache capacity.
    pub fn with_cache_capacity(mut self, cache_capacity: usize) -> Self {
        self.cache_capacity = cache_capacity;
        self
    }

    /// Convert this style terrain source to a terrain config using a fresh source instance.
    pub fn to_terrain_config(&self) -> TerrainConfig {
        TerrainConfig {
            enabled: self.enabled,
            vertical_exaggeration: self.vertical_exaggeration,
            mesh_resolution: self.mesh_resolution,
            skirt_depth: self.skirt_depth,
            source_max_zoom: TerrainConfig::default().source_max_zoom,
            source: (self.factory)(),
        }
    }
}

impl fmt::Debug for TerrainSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TerrainSource")
            .field("enabled", &self.enabled)
            .field("vertical_exaggeration", &self.vertical_exaggeration)
            .field("mesh_resolution", &self.mesh_resolution)
            .field("skirt_depth", &self.skirt_depth)
            .field("cache_capacity", &self.cache_capacity)
            .finish_non_exhaustive()
    }
}

/// In-memory vector feature source with optional point clustering.
#[derive(Clone)]
pub struct GeoJsonSource {
    /// Features exposed by the source.
    pub data: FeatureCollection,
    /// Pre-built cluster index.  When present, layers referencing this
    /// source receive clustered features based on the current zoom level.
    cluster_index: Option<Arc<PointCluster>>,
}

impl fmt::Debug for GeoJsonSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeoJsonSource")
            .field("features", &self.data.len())
            .field("clustered", &self.cluster_index.is_some())
            .finish()
    }
}

impl GeoJsonSource {
    /// Create a new in-memory vector source.
    pub fn new(data: FeatureCollection) -> Self {
        Self {
            data,
            cluster_index: None,
        }
    }

    /// Enable point clustering on this source.
    ///
    /// Builds the cluster index immediately from the current `data`.
    /// Layers that reference this source will receive clustered features
    /// at the appropriate zoom level instead of the raw point data.
    pub fn with_clustering(mut self, options: ClusterOptions) -> Self {
        let mut cluster = PointCluster::new(options);
        cluster.load(&self.data);
        self.cluster_index = Some(Arc::new(cluster));
        self
    }

    /// Returns `true` if this source has clustering enabled.
    pub fn is_clustered(&self) -> bool {
        self.cluster_index.is_some()
    }

    /// Resolve features for a given zoom level.
    ///
    /// If clustering is enabled, returns zoom-appropriate clustered features.
    /// Otherwise returns a borrowed reference to the raw data.
    pub fn features_at_zoom(&self, zoom: u8) -> Cow<'_, FeatureCollection> {
        if let Some(ref cluster) = self.cluster_index {
            Cow::Owned(cluster.get_clusters_for_zoom(zoom))
        } else {
            Cow::Borrowed(&self.data)
        }
    }
}

/// Vector-tile-like feature source.
#[derive(Clone)]
pub struct VectorTileSource {
    /// Flattened features exposed by the source.
    ///
    /// Flattened feature collection used by resolved-source and query paths.
    pub data: FeatureCollection,
    /// Optional source-layer partitioning for style/runtime resolution.
    ///
    /// When present, vector style layers may select a specific source layer via
    /// their `source_layer` field, mirroring MapLibre's `source-layer`
    /// behavior. When absent, the flattened `data` collection is used.
    pub source_layers: HashMap<String, FeatureCollection>,
    /// Optional streamed tile source factory.
    ///
    /// When present, the style/runtime path builds a source-owned hidden tile
    /// manager that fetches binary vector tiles at runtime. The in-memory
    /// `data` and `source_layers` remain available for resolved-feature paths,
    /// tests, and tile fallback handling.
    pub factory: Option<VectorTileSourceFactory>,
    /// Maximum tile-cache capacity for the streamed vector source runtime.
    pub cache_capacity: usize,
    /// Tile-selection policy for the streamed vector source runtime.
    pub selection: TileSelectionConfig,
}

impl fmt::Debug for VectorTileSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VectorTileSource")
            .field("feature_count", &self.data.len())
            .field("source_layer_count", &self.source_layers.len())
            .field("streamed", &self.factory.is_some())
            .field("cache_capacity", &self.cache_capacity)
            .field("selection", &self.selection)
            .finish()
    }
}

impl VectorTileSource {
    /// Create a new vector-tile-like source from resolved features.
    pub fn new(data: FeatureCollection) -> Self {
        Self {
            data,
            source_layers: HashMap::new(),
            factory: None,
            cache_capacity: 256,
            selection: TileSelectionConfig::default(),
        }
    }

    /// Create a new streamed vector tile source from a tile-source factory.
    pub fn streamed(factory: impl Fn() -> Box<dyn TileSource> + Send + Sync + 'static) -> Self {
        Self {
            data: FeatureCollection::default(),
            source_layers: HashMap::new(),
            factory: Some(Arc::new(factory)),
            cache_capacity: 256,
            selection: TileSelectionConfig::default(),
        }
    }

    /// Create a new vector-tile-like source from named source-layer feature sets.
    pub fn from_source_layers(source_layers: HashMap<String, FeatureCollection>) -> Self {
        let mut data = FeatureCollection::default();
        for features in source_layers.values() {
            data.features.extend(features.features.iter().cloned());
        }
        Self {
            data,
            source_layers,
            factory: None,
            cache_capacity: 256,
            selection: TileSelectionConfig::default(),
        }
    }

    /// Attach a named source layer to this source.
    pub fn with_source_layer(mut self, name: impl Into<String>, data: FeatureCollection) -> Self {
        self.source_layers.insert(name.into(), data);
        self.rebuild_flattened_data();
        self
    }

    /// Borrow a named source layer if present.
    pub fn source_layer(&self, name: &str) -> Option<&FeatureCollection> {
        self.source_layers.get(name)
    }

    /// Return `true` if this source has explicit source-layer partitioning.
    pub fn has_source_layers(&self) -> bool {
        !self.source_layers.is_empty()
    }

    /// Return `true` if this source should fetch vector tiles at runtime.
    pub fn is_streamed(&self) -> bool {
        self.factory.is_some()
    }

    /// Set streamed tile cache capacity.
    pub fn with_cache_capacity(mut self, cache_capacity: usize) -> Self {
        self.cache_capacity = cache_capacity;
        self
    }

    /// Set streamed tile-selection policy.
    pub fn with_selection(mut self, selection: TileSelectionConfig) -> Self {
        self.selection = selection;
        self
    }

    /// Build a fresh runtime tile source if this vector source is streamed.
    pub fn make_tile_source(&self) -> Option<Box<dyn TileSource>> {
        self.factory.as_ref().map(|factory| (factory)())
    }

    fn rebuild_flattened_data(&mut self) {
        let mut data = FeatureCollection::default();
        for features in self.source_layers.values() {
            data.features.extend(features.features.iter().cloned());
        }
        self.data = data;
    }
}

/// Image source lowered onto raster rendering.
#[derive(Clone)]
pub struct ImageSource {
    /// Maximum tile-cache capacity used by the created raster layer.
    pub cache_capacity: usize,
    /// Tile-selection policy for the created raster layer.
    pub selection: TileSelectionConfig,
    /// Factory used to build a fresh tile source each time the style is applied.
    pub factory: RasterSourceFactory,
}

impl ImageSource {
    /// Create an image source from a tile-source factory.
    pub fn new(factory: impl Fn() -> Box<dyn TileSource> + Send + Sync + 'static) -> Self {
        Self {
            cache_capacity: 16,
            selection: TileSelectionConfig::default(),
            factory: Arc::new(factory),
        }
    }

    /// Set tile cache capacity.
    pub fn with_cache_capacity(mut self, cache_capacity: usize) -> Self {
        self.cache_capacity = cache_capacity;
        self
    }

    /// Set tile-selection policy.
    pub fn with_selection(mut self, selection: TileSelectionConfig) -> Self {
        self.selection = selection;
        self
    }
}

impl fmt::Debug for ImageSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImageSource")
            .field("cache_capacity", &self.cache_capacity)
            .field("selection", &self.selection)
            .finish_non_exhaustive()
    }
}

/// Video source — georeferenced dynamic overlay driven by a
/// [`FrameProvider`](crate::layers::FrameProvider).
///
/// This is the Rustial equivalent of MapLibre / Mapbox `video` source.
/// In the browser, a `<video>` element supplies frames; in Rustial the
/// user supplies a [`FrameProviderFactory`] that creates a
/// [`FrameProvider`](crate::layers::FrameProvider) for each style
/// application.
///
/// When a raster style layer references a video source, the style
/// evaluator produces a [`DynamicImageOverlayLayer`] instead of a
/// raster tile layer.
#[derive(Clone)]
pub struct VideoSource {
    /// Geographic corner coordinates (TL, TR, BR, BL).
    pub coordinates: [GeoCoord; 4],
    /// Factory used to build a fresh frame provider when the style is applied.
    pub factory: FrameProviderFactory,
}

impl VideoSource {
    /// Create a video source.
    ///
    /// `coordinates` must be in TL → TR → BR → BL order.
    pub fn new(
        coordinates: [GeoCoord; 4],
        factory: impl Fn() -> Box<dyn crate::layers::FrameProvider> + Send + Sync + 'static,
    ) -> Self {
        Self {
            coordinates,
            factory: Arc::new(factory),
        }
    }
}

impl fmt::Debug for VideoSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VideoSource")
            .field("coordinates", &self.coordinates)
            .finish_non_exhaustive()
    }
}

/// Canvas source — georeferenced dynamic overlay driven by a
/// [`FrameProvider`](crate::layers::FrameProvider).
///
/// This is the Rustial equivalent of MapLibre / Mapbox `canvas` source.
/// In the browser, a `<canvas>` element supplies frames; in Rustial the
/// user supplies a [`FrameProviderFactory`] that creates a
/// [`FrameProvider`](crate::layers::FrameProvider) for each style
/// application.
///
/// The `animate` flag controls whether the source re-reads its provider
/// each frame.  Set it to `false` for static canvas content to avoid
/// unnecessary GPU re-uploads.
#[derive(Clone)]
pub struct CanvasSource {
    /// Geographic corner coordinates (TL, TR, BR, BL).
    pub coordinates: [GeoCoord; 4],
    /// Factory used to build a fresh frame provider when the style is applied.
    pub factory: FrameProviderFactory,
    /// Whether this canvas source animates (polls each frame).
    /// Defaults to `true`.
    pub animate: bool,
}

impl CanvasSource {
    /// Create a canvas source.
    ///
    /// `coordinates` must be in TL → TR → BR → BL order.
    pub fn new(
        coordinates: [GeoCoord; 4],
        factory: impl Fn() -> Box<dyn crate::layers::FrameProvider> + Send + Sync + 'static,
    ) -> Self {
        Self {
            coordinates,
            factory: Arc::new(factory),
            animate: true,
        }
    }

    /// Set the `animate` flag.
    pub fn with_animate(mut self, animate: bool) -> Self {
        self.animate = animate;
        self
    }
}

impl fmt::Debug for CanvasSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CanvasSource")
            .field("coordinates", &self.coordinates)
            .field("animate", &self.animate)
            .finish_non_exhaustive()
    }
}

/// In-memory model source.
#[derive(Debug, Clone, Default)]
pub struct ModelSource {
    /// Model instances exposed by the source.
    pub instances: Vec<ModelInstance>,
}

impl ModelSource {
    /// Create a new in-memory model source.
    pub fn new(instances: Vec<ModelInstance>) -> Self {
        Self { instances }
    }
}

/// A style document containing source registry, ordered layers, and optional terrain source.
#[derive(Debug, Default)]
pub struct StyleDocument {
    sources: HashMap<StyleSourceId, StyleSource>,
    layers: Vec<StyleLayer>,
    terrain_source: Option<StyleSourceId>,
    projection: StyleProjection,
    fog: Option<FogConfig>,
    lights: Option<LightConfig>,
    sky: Option<SkyConfig>,
    rain: Option<PrecipitationConfig>,
    snow: Option<PrecipitationConfig>,
    /// Global default transition timing.
    ///
    /// Per-layer `StyleLayerMeta::transition` overrides this.
    /// Matches Mapbox GL JS root `"transition"` object.
    transition: TransitionSpec,
}

/// Public style-property value alias.
///
/// [`StyleValue<T>`] is the renderer-facing name for [`Expression<T>`],
/// the typed expression engine. It supports `StyleValue::Constant(...)`,
/// `StyleValue::ZoomStops(...)`, `StyleValue::FeatureState { .. }`, and
/// the richer expression variants (`GetProperty`, `Interpolate`, `Step`,
/// `Match`, `Case`, etc.) for data-driven styling.
///
pub type StyleValue<T> = crate::expression::Expression<T>;

/// Conversion from a [`PropertyValue`] stored in feature-state to a concrete
/// style value type.
///
/// Types that have a natural representation in `PropertyValue` (f32 from
/// Number, bool from Bool, String from String) implement this directly.
/// Types without a mapping (e.g. `[f32; 4]` colour tuples, enum variants)
/// return `None` so the fallback value is used instead.
///
/// This trait is intentionally sealed to [`StyleInterpolatable`] implementors
/// and does not need to be implemented by downstream code.
pub trait FromFeatureStateProperty: Sized {
    /// Attempt to convert a property value. Returns `None` when the
    /// `PropertyValue` variant does not map to `Self`.
    fn from_feature_state_property(prop: &PropertyValue) -> Option<Self>;
}

impl FromFeatureStateProperty for f32 {
    fn from_feature_state_property(prop: &PropertyValue) -> Option<Self> {
        prop.as_f64().map(|v| v as f32)
    }
}

impl FromFeatureStateProperty for [f32; 4] {
    /// Colour tuples cannot be expressed in a single `PropertyValue` today.
    fn from_feature_state_property(_prop: &PropertyValue) -> Option<Self> {
        None
    }
}

impl FromFeatureStateProperty for bool {
    fn from_feature_state_property(prop: &PropertyValue) -> Option<Self> {
        prop.as_bool()
    }
}

impl FromFeatureStateProperty for String {
    fn from_feature_state_property(prop: &PropertyValue) -> Option<Self> {
        prop.as_str().map(|s| s.to_owned())
    }
}

impl FromFeatureStateProperty for SymbolTextJustify {
    fn from_feature_state_property(_prop: &PropertyValue) -> Option<Self> {
        None
    }
}

impl FromFeatureStateProperty for SymbolTextTransform {
    fn from_feature_state_property(_prop: &PropertyValue) -> Option<Self> {
        None
    }
}

impl FromFeatureStateProperty for SymbolIconTextFit {
    fn from_feature_state_property(_prop: &PropertyValue) -> Option<Self> {
        None
    }
}

/// Named insertion slot for composable style layers.
///
/// Matches Mapbox Standard-style *slot* semantics: layers declare
/// which slot they belong to (`bottom`, `middle`, `top`) and the
/// style document keeps them sorted in slot order regardless of
/// insertion order. Layers without a slot are treated as belonging
/// above the `Top` slot and preserve their relative insertion order.
///
/// # Ordering
///
/// Render order (back-to-front):
/// `Bottom` → `Middle` → `Top` → *no slot*.
///
/// Within a slot, insertion order is preserved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerSlot {
    /// Bottom slot — drawn first (under middle/top content).
    Bottom,
    /// Middle slot — drawn after bottom, before top.
    Middle,
    /// Top slot — drawn after middle, before any un-slotted layers.
    Top,
}

impl LayerSlot {
    /// Numeric rank used to order slots. Lower = rendered first.
    ///
    /// Layers without a slot are ranked as `3` (rendered last, on top
    /// of every slotted layer).
    #[inline]
    pub fn rank(self) -> u8 {
        match self {
            LayerSlot::Bottom => 0,
            LayerSlot::Middle => 1,
            LayerSlot::Top => 2,
        }
    }

    /// Lowercase string form (`"bottom"`, `"middle"`, `"top"`).
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            LayerSlot::Bottom => "bottom",
            LayerSlot::Middle => "middle",
            LayerSlot::Top => "top",
        }
    }

    /// Parse from a case-insensitive string.
    pub fn from_str_ci(s: &str) -> Option<LayerSlot> {
        match s.to_ascii_lowercase().as_str() {
            "bottom" => Some(LayerSlot::Bottom),
            "middle" => Some(LayerSlot::Middle),
            "top" => Some(LayerSlot::Top),
            _ => None,
        }
    }
}

/// Slot rank including `None` (un-slotted = 3, on top).
#[inline]
fn slot_rank(slot: Option<LayerSlot>) -> u8 {
    match slot {
        Some(s) => s.rank(),
        None => 3,
    }
}

/// Shared style-layer metadata.
#[derive(Debug, Clone)]
pub struct StyleLayerMeta {
    /// Stable style-layer id.
    pub id: StyleLayerId,
    /// Human-readable layer name.
    pub name: String,
    /// Whether the layer is visible.
    pub visible: StyleValue<bool>,
    /// Layer opacity in `[0, 1]`.
    pub opacity: StyleValue<f32>,
    /// Optional minimum zoom for visibility.
    pub min_zoom: Option<f32>,
    /// Optional maximum zoom for visibility.
    pub max_zoom: Option<f32>,
    /// Optional MapLibre/Mapbox feature filter evaluated before runtime
    /// tessellation, symbol placement, and query-payload construction.
    pub filter: Option<BoolExpression>,
    /// Default transition timing for all paint properties in this layer.
    pub transition: TransitionSpec,
    /// Optional named insertion slot for composable ordering.
    ///
    /// When set, [`StyleDocument::add_layer`] places the layer in slot
    /// order (`Bottom` < `Middle` < `Top` < no-slot). Layers without
    /// a slot are always placed on top in insertion order.
    pub slot: Option<LayerSlot>,
}

impl StyleLayerMeta {
    /// Create metadata with defaults.
    pub fn new(id: impl Into<String>) -> Self {
        let id = id.into();
        Self {
            name: id.clone(),
            id,
            visible: StyleValue::Constant(true),
            opacity: StyleValue::Constant(1.0),
            min_zoom: None,
            max_zoom: None,
            filter: None,
            transition: TransitionSpec::default(),
            slot: None,
        }
    }

    fn visible_in_context(&self, ctx: StyleEvalContext) -> bool {
        if let Some(min_zoom) = self.min_zoom {
            if ctx.zoom < min_zoom {
                return false;
            }
        }
        if let Some(max_zoom) = self.max_zoom {
            if ctx.zoom > max_zoom {
                return false;
            }
        }
        self.visible.evaluate_with_context(ctx)
    }
}

/// Background layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct BackgroundStyleLayer {
    pub meta: StyleLayerMeta,
    pub color: StyleValue<[f32; 4]>,
}

impl BackgroundStyleLayer {
    /// Create a background style layer with the given id and fill colour.
    pub fn new(id: impl Into<String>, color: impl Into<StyleValue<[f32; 4]>>) -> Self {
        Self {
            meta: StyleLayerMeta::new(id),
            color: color.into(),
        }
    }
}

/// Hillshade layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct HillshadeStyleLayer {
    pub meta: StyleLayerMeta,
    pub highlight_color: StyleValue<[f32; 4]>,
    pub shadow_color: StyleValue<[f32; 4]>,
    pub accent_color: StyleValue<[f32; 4]>,
    pub illumination_direction_deg: StyleValue<f32>,
    pub illumination_altitude_deg: StyleValue<f32>,
    pub exaggeration: StyleValue<f32>,
}

impl HillshadeStyleLayer {
    /// Create a hillshade style layer with default hillshade parameters.
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            meta: StyleLayerMeta::new(id),
            highlight_color: [1.0, 1.0, 1.0, 1.0].into(),
            shadow_color: [0.0, 0.0, 0.0, 1.0].into(),
            accent_color: [0.42, 0.48, 0.42, 1.0].into(),
            illumination_direction_deg: 335.0.into(),
            illumination_altitude_deg: 45.0.into(),
            exaggeration: 1.0.into(),
        }
    }
}

/// Raster/tile layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct RasterStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
}

impl RasterStyleLayer {
    /// Create a raster style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
        }
    }
}

/// Generic vector style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct VectorStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
    /// Optional source-layer name for vector-tile-like sources.
    pub source_layer: Option<String>,
    pub fill_color: StyleValue<[f32; 4]>,
    pub stroke_color: StyleValue<[f32; 4]>,
    pub stroke_width: StyleValue<f32>,
}

impl VectorStyleLayer {
    /// Create a generic vector style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
            source_layer: None,
            fill_color: VectorStyle::default().fill_color.into(),
            stroke_color: VectorStyle::default().stroke_color.into(),
            stroke_width: VectorStyle::default().stroke_width.into(),
        }
    }
}

/// Fill layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct FillStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
    /// Optional source-layer name for vector-tile-like sources.
    pub source_layer: Option<String>,
    pub fill_color: StyleValue<[f32; 4]>,
    pub outline_color: StyleValue<[f32; 4]>,
    pub outline_width: StyleValue<f32>,
    /// Optional repeating pattern image for fill-pattern rendering.
    ///
    /// When set, the fill is textured with the given pattern instead
    /// of a solid colour.  Matches MapLibre / Mapbox `fill-pattern`.
    pub fill_pattern: Option<std::sync::Arc<crate::PatternImage>>,
}

impl FillStyleLayer {
    /// Create a fill style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        let style = VectorStyle::default();
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
            source_layer: None,
            fill_color: style.fill_color.into(),
            outline_color: style.stroke_color.into(),
            outline_width: style.stroke_width.into(),
            fill_pattern: None,
        }
    }
}

/// Line layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct LineStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
    /// Optional source-layer name for vector-tile-like sources.
    pub source_layer: Option<String>,
    pub color: StyleValue<[f32; 4]>,
    pub width: StyleValue<f32>,
    /// Line cap style (default: butt).
    pub line_cap: LineCap,
    /// Line join style (default: miter).
    pub line_join: LineJoin,
    /// Miter limit ratio (default: 2.0).
    pub miter_limit: f32,
    /// Optional dash pattern `[dash, gap, …]` in pixels.
    pub dash_array: Option<Vec<f32>>,
    /// Optional colour ramp evaluated along the line's length.
    ///
    /// When set, per-vertex colours are overridden by the gradient
    /// evaluated at each vertex's normalized distance `[0, 1]` along the
    /// polyline.  Replaces `line-color` (matching MapLibre / Mapbox
    /// `line-gradient` semantics).
    pub line_gradient: Option<crate::visualization::ColorRamp>,
    /// Optional repeating pattern image for textured line rendering.
    ///
    /// When set, the line is rendered with a repeating pattern texture
    /// instead of a solid colour, matching MapLibre / Mapbox
    /// `line-pattern` semantics.
    pub line_pattern: Option<std::sync::Arc<crate::PatternImage>>,
}

impl LineStyleLayer {
    /// Create a line style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        let style = VectorStyle::default();
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
            source_layer: None,
            color: style.stroke_color.into(),
            width: style.stroke_width.into(),
            line_cap: LineCap::default(),
            line_join: LineJoin::default(),
            miter_limit: 2.0,
            dash_array: None,
            line_gradient: None,
            line_pattern: None,
        }
    }
}

/// Circle layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct CircleStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
    /// Optional source-layer name for vector-tile-like sources.
    pub source_layer: Option<String>,
    pub color: StyleValue<[f32; 4]>,
    pub radius: StyleValue<f32>,
    pub stroke_color: StyleValue<[f32; 4]>,
    pub stroke_width: StyleValue<f32>,
}

impl CircleStyleLayer {
    /// Create a circle style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        let style = VectorStyle::default();
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
            source_layer: None,
            color: style.fill_color.into(),
            radius: style.point_radius.into(),
            stroke_color: style.stroke_color.into(),
            stroke_width: style.stroke_width.into(),
        }
    }
}

/// Heatmap layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct HeatmapStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
    /// Optional source-layer name for vector-tile-like sources.
    pub source_layer: Option<String>,
    pub color: StyleValue<[f32; 4]>,
    pub radius: StyleValue<f32>,
    pub intensity: StyleValue<f32>,
}

impl HeatmapStyleLayer {
    /// Create a heatmap style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        let style = VectorStyle::default();
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
            source_layer: None,
            color: style.fill_color.into(),
            radius: style.heatmap_radius.into(),
            intensity: style.heatmap_intensity.into(),
        }
    }
}

/// Fill extrusion layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct FillExtrusionStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
    /// Optional source-layer name for vector-tile-like sources.
    pub source_layer: Option<String>,
    pub color: StyleValue<[f32; 4]>,
    pub base: StyleValue<f32>,
    pub height: StyleValue<f32>,
}

impl FillExtrusionStyleLayer {
    /// Create a fill-extrusion style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        let style = VectorStyle::default();
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
            source_layer: None,
            color: style.fill_color.into(),
            base: style.extrusion_base.into(),
            height: style.extrusion_height.into(),
        }
    }
}

/// Symbol layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct SymbolStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
    /// Optional source-layer name for vector-tile-like sources.
    pub source_layer: Option<String>,
    pub color: StyleValue<[f32; 4]>,
    pub halo_color: StyleValue<[f32; 4]>,
    pub size: StyleValue<f32>,
    pub text_field: Option<StyleValue<String>>,
    pub icon_image: Option<StyleValue<String>>,
    pub font_stack: StyleValue<String>,
    pub padding: StyleValue<f32>,
    /// Shared overlap fallback for simplified callers.
    pub allow_overlap: StyleValue<bool>,
    /// Explicit text overlap control from the style specification.
    pub text_allow_overlap: Option<StyleValue<bool>>,
    /// Explicit icon overlap control from the style specification.
    pub icon_allow_overlap: Option<StyleValue<bool>>,
    /// Whether text may be dropped while keeping the icon.
    pub text_optional: Option<StyleValue<bool>>,
    /// Whether the icon may be dropped while keeping the text.
    pub icon_optional: Option<StyleValue<bool>>,
    /// Whether text may be placed without blocking later symbols.
    pub text_ignore_placement: Option<StyleValue<bool>>,
    /// Whether the icon may be placed without blocking later symbols.
    pub icon_ignore_placement: Option<StyleValue<bool>>,
    /// Radial text offset measured in text-size units.
    pub radial_offset: Option<StyleValue<f32>>,
    /// Explicit per-anchor offsets for variable anchor placement.
    pub variable_anchor_offsets: Option<Vec<(SymbolAnchor, [f32; 2])>>,
    /// Default anchor when variable anchors are not in use.
    pub anchor: SymbolAnchor,
    /// Requested text justification.
    pub justify: StyleValue<SymbolTextJustify>,
    /// Text transformation applied before shaping and measurement.
    pub transform: StyleValue<SymbolTextTransform>,
    /// Maximum point-label width before wrapping.
    pub max_width: Option<StyleValue<f32>>,
    /// Preferred wrapped text line height.
    pub line_height: Option<StyleValue<f32>>,
    /// Extra spacing between adjacent glyphs.
    pub letter_spacing: Option<StyleValue<f32>>,
    /// Icon sizing mode relative to text.
    pub icon_text_fit: StyleValue<SymbolIconTextFit>,
    /// Padding applied when fitting an icon around text.
    pub icon_text_fit_padding: [f32; 4],
    /// Placement priority for symbol ordering.
    pub sort_key: Option<StyleValue<f32>>,
    /// Whether symbols are placed at points or anchored along lines.
    pub placement: SymbolPlacement,
    /// Preferred spacing for repeated line-placed symbols.
    pub spacing: StyleValue<f32>,
    /// Maximum cumulative turn angle tolerated for a line-placed label.
    pub max_angle: StyleValue<f32>,
    /// Whether line-placed text should be flipped to remain upright.
    pub keep_upright: StyleValue<bool>,
    pub variable_anchors: Vec<SymbolAnchor>,
    pub writing_mode: SymbolWritingMode,
    pub offset: [f32; 2],
}

impl SymbolStyleLayer {
    /// Create a symbol style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        let style = VectorStyle::default();
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
            source_layer: None,
            color: style.fill_color.into(),
            halo_color: style.symbol_halo_color.into(),
            size: style.symbol_size.into(),
            text_field: None,
            icon_image: None,
            font_stack: style.symbol_font_stack.into(),
            padding: style.symbol_padding.into(),
            allow_overlap: style.symbol_allow_overlap.into(),
            text_allow_overlap: None,
            icon_allow_overlap: None,
            text_optional: None,
            icon_optional: None,
            text_ignore_placement: None,
            icon_ignore_placement: None,
            radial_offset: None,
            variable_anchor_offsets: None,
            anchor: style.symbol_text_anchor,
            justify: style.symbol_text_justify.into(),
            transform: style.symbol_text_transform.into(),
            max_width: None,
            line_height: None,
            letter_spacing: None,
            icon_text_fit: style.symbol_icon_text_fit.into(),
            icon_text_fit_padding: style.symbol_icon_text_fit_padding,
            sort_key: None,
            placement: style.symbol_placement,
            spacing: style.symbol_spacing.into(),
            max_angle: style.symbol_max_angle.into(),
            keep_upright: style.symbol_keep_upright.into(),
            variable_anchors: style.symbol_anchors.clone(),
            writing_mode: style.symbol_writing_mode,
            offset: style.symbol_offset,
        }
    }
}

/// Model layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct ModelStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
}

impl ModelStyleLayer {
    /// Create a model style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
        }
    }
}

/// Raster-particle flow visualization layer.
///
/// Visualises a [`FlowField`] (from a `RasterArray` source) as animated
/// particles that follow the velocity vectors.
#[derive(Debug, Clone)]
pub struct RasterParticleStyleLayer {
    /// Layer metadata (id, visibility, opacity, min/max zoom).
    pub meta: StyleLayerMeta,
    /// The source id of the `RasterArray` source.
    pub source: StyleSourceId,
    /// Particle configuration.
    pub config: RasterParticleConfig,
}

impl RasterParticleStyleLayer {
    /// Create a raster-particle layer bound to the given source.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
            config: RasterParticleConfig::default(),
        }
    }

    /// Builder: set the particle configuration.
    pub fn with_config(mut self, config: RasterParticleConfig) -> Self {
        self.config = config;
        self
    }
}

/// Supported style-layer variants.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum StyleLayer {
    /// Solid background style layer.
    Background(BackgroundStyleLayer),
    /// Terrain hillshade style layer.
    Hillshade(HillshadeStyleLayer),
    /// Raster imagery style layer.
    Raster(RasterStyleLayer),
    /// Generic vector style layer.
    Vector(VectorStyleLayer),
    /// Polygon fill style layer.
    Fill(FillStyleLayer),
    /// Polyline stroke style layer.
    Line(LineStyleLayer),
    /// Point circle style layer.
    Circle(CircleStyleLayer),
    /// Heatmap style layer.
    Heatmap(HeatmapStyleLayer),
    /// Extruded polygon fill style layer.
    FillExtrusion(FillExtrusionStyleLayer),
    /// Text and icon symbol style layer.
    Symbol(SymbolStyleLayer),
    /// 3D model placement style layer.
    Model(ModelStyleLayer),
    /// Raster-particle flow visualization layer.
    RasterParticle(RasterParticleStyleLayer),
}

impl StyleLayer {
    /// Layer id.
    pub fn id(&self) -> &str {
        self.meta().id.as_str()
    }

    /// Shared metadata.
    pub fn meta(&self) -> &StyleLayerMeta {
        match self {
            StyleLayer::Background(layer) => &layer.meta,
            StyleLayer::Hillshade(layer) => &layer.meta,
            StyleLayer::Raster(layer) => &layer.meta,
            StyleLayer::Vector(layer) => &layer.meta,
            StyleLayer::Fill(layer) => &layer.meta,
            StyleLayer::Line(layer) => &layer.meta,
            StyleLayer::Circle(layer) => &layer.meta,
            StyleLayer::Heatmap(layer) => &layer.meta,
            StyleLayer::FillExtrusion(layer) => &layer.meta,
            StyleLayer::Symbol(layer) => &layer.meta,
            StyleLayer::Model(layer) => &layer.meta,
            StyleLayer::RasterParticle(layer) => &layer.meta,
        }
    }

    /// Mutable access to shared metadata.
    pub fn meta_mut(&mut self) -> &mut StyleLayerMeta {
        match self {
            StyleLayer::Background(layer) => &mut layer.meta,
            StyleLayer::Hillshade(layer) => &mut layer.meta,
            StyleLayer::Raster(layer) => &mut layer.meta,
            StyleLayer::Vector(layer) => &mut layer.meta,
            StyleLayer::Fill(layer) => &mut layer.meta,
            StyleLayer::Line(layer) => &mut layer.meta,
            StyleLayer::Circle(layer) => &mut layer.meta,
            StyleLayer::Heatmap(layer) => &mut layer.meta,
            StyleLayer::FillExtrusion(layer) => &mut layer.meta,
            StyleLayer::Symbol(layer) => &mut layer.meta,
            StyleLayer::Model(layer) => &mut layer.meta,
            StyleLayer::RasterParticle(layer) => &mut layer.meta,
        }
    }

    /// Convert this style layer into a concrete runtime [`Layer`] with a context.
    pub fn to_runtime_layer_with_context(
        &self,
        sources: &HashMap<StyleSourceId, StyleSource>,
        ctx: StyleEvalContext,
    ) -> Result<Box<dyn Layer>, StyleError> {
        match self {
            StyleLayer::Background(layer) => Ok(Box::new(evaluate_background_layer(layer, ctx))),
            StyleLayer::Hillshade(layer) => Ok(Box::new(evaluate_hillshade_layer(layer, ctx))),
            StyleLayer::Raster(layer) => evaluate_raster_layer(layer, sources, ctx),
            StyleLayer::Vector(layer) => evaluate_vector_layer(layer, sources, ctx),
            StyleLayer::Fill(layer) => evaluate_fill_layer(layer, sources, ctx),
            StyleLayer::Line(layer) => evaluate_line_layer(layer, sources, ctx),
            StyleLayer::Circle(layer) => evaluate_circle_layer(layer, sources, ctx),
            StyleLayer::Heatmap(layer) => evaluate_heatmap_layer(layer, sources, ctx),
            StyleLayer::FillExtrusion(layer) => evaluate_fill_extrusion_layer(layer, sources, ctx),
            StyleLayer::Symbol(layer) => evaluate_symbol_layer(layer, sources, ctx),
            StyleLayer::Model(layer) => evaluate_model_layer(layer, sources, ctx),
            StyleLayer::RasterParticle(_) => {
                // Raster-particle layers are rendered directly by the
                // flow-field pipeline — no runtime layer conversion needed.
                Err(StyleError::UnsupportedLayerType("raster-particle".into()))
            }
        }
    }

    /// Apply style updates onto an existing runtime layer.
    pub fn apply_to_runtime_layer_with_context(
        &self,
        runtime: &mut dyn Layer,
        sources: &HashMap<StyleSourceId, StyleSource>,
        ctx: StyleEvalContext,
    ) -> Result<(), StyleError> {
        match self {
            StyleLayer::Background(layer) => apply_background_to_runtime(layer, runtime, ctx),
            StyleLayer::Hillshade(layer) => apply_hillshade_to_runtime(layer, runtime, ctx),
            StyleLayer::Raster(layer) => apply_raster_to_runtime(layer, runtime, sources, ctx),
            StyleLayer::Vector(layer) => apply_vector_to_runtime(layer, runtime, sources, ctx),
            StyleLayer::Fill(layer) => apply_fill_to_runtime(layer, runtime, sources, ctx),
            StyleLayer::Line(layer) => apply_line_to_runtime(layer, runtime, sources, ctx),
            StyleLayer::Circle(layer) => apply_circle_to_runtime(layer, runtime, sources, ctx),
            StyleLayer::Heatmap(layer) => apply_heatmap_to_runtime(layer, runtime, sources, ctx),
            StyleLayer::FillExtrusion(layer) => {
                apply_fill_extrusion_to_runtime(layer, runtime, sources, ctx)
            }
            StyleLayer::Symbol(layer) => apply_symbol_to_runtime(layer, runtime, sources, ctx),
            StyleLayer::Model(layer) => apply_model_to_runtime(layer, runtime, sources, ctx),
            StyleLayer::RasterParticle(_) => Ok(()),
        }
    }

    /// Return the source id, if this layer is source-backed.
    pub fn source_id(&self) -> Option<&str> {
        match self {
            StyleLayer::Background(_) | StyleLayer::Hillshade(_) => None,
            StyleLayer::Raster(layer) => Some(layer.source.as_str()),
            StyleLayer::Vector(layer) => Some(layer.source.as_str()),
            StyleLayer::Fill(layer) => Some(layer.source.as_str()),
            StyleLayer::Line(layer) => Some(layer.source.as_str()),
            StyleLayer::Circle(layer) => Some(layer.source.as_str()),
            StyleLayer::Heatmap(layer) => Some(layer.source.as_str()),
            StyleLayer::FillExtrusion(layer) => Some(layer.source.as_str()),
            StyleLayer::Symbol(layer) => Some(layer.source.as_str()),
            StyleLayer::Model(layer) => Some(layer.source.as_str()),
            StyleLayer::RasterParticle(layer) => Some(layer.source.as_str()),
        }
    }

    /// Return the source-layer name, if this layer targets a
    /// named source layer within a vector-tile-like source.
    pub fn source_layer(&self) -> Option<&str> {
        match self {
            StyleLayer::Vector(layer) => layer.source_layer.as_deref(),
            StyleLayer::Fill(layer) => layer.source_layer.as_deref(),
            StyleLayer::Line(layer) => layer.source_layer.as_deref(),
            StyleLayer::Circle(layer) => layer.source_layer.as_deref(),
            StyleLayer::Heatmap(layer) => layer.source_layer.as_deref(),
            StyleLayer::FillExtrusion(layer) => layer.source_layer.as_deref(),
            StyleLayer::Symbol(layer) => layer.source_layer.as_deref(),
            _ => None,
        }
    }

    /// Return `true` if this layer references the given source id.
    pub fn uses_source(&self, source_id: &str) -> bool {
        self.source_id() == Some(source_id)
    }

    /// Whether any paint property on this layer uses a `FeatureState` value.
    ///
    /// This lets callers skip per-feature re-evaluation for layers that only
    /// use constant or zoom-keyed paint properties.
    pub fn has_feature_state_driven_paint(&self) -> bool {
        match self {
            StyleLayer::Fill(l) => {
                l.fill_color.is_feature_state_driven()
                    || l.outline_color.is_feature_state_driven()
                    || l.outline_width.is_feature_state_driven()
            }
            StyleLayer::Line(l) => {
                l.color.is_feature_state_driven() || l.width.is_feature_state_driven()
            }
            StyleLayer::Circle(l) => {
                l.color.is_feature_state_driven()
                    || l.radius.is_feature_state_driven()
                    || l.stroke_color.is_feature_state_driven()
                    || l.stroke_width.is_feature_state_driven()
            }
            StyleLayer::Heatmap(l) => {
                l.color.is_feature_state_driven()
                    || l.radius.is_feature_state_driven()
                    || l.intensity.is_feature_state_driven()
            }
            StyleLayer::FillExtrusion(l) => {
                l.color.is_feature_state_driven()
                    || l.base.is_feature_state_driven()
                    || l.height.is_feature_state_driven()
            }
            StyleLayer::Symbol(l) => {
                l.color.is_feature_state_driven()
                    || l.halo_color.is_feature_state_driven()
                    || l.size.is_feature_state_driven()
            }
            StyleLayer::Vector(l) => {
                l.fill_color.is_feature_state_driven()
                    || l.stroke_color.is_feature_state_driven()
                    || l.stroke_width.is_feature_state_driven()
            }
            // Non-vector layers do not support feature-state-driven paint.
            StyleLayer::Background(_)
            | StyleLayer::Hillshade(_)
            | StyleLayer::Raster(_)
            | StyleLayer::Model(_)
            | StyleLayer::RasterParticle(_) => false,
        }
    }

    /// Resolve paint properties against a full evaluation context
    /// that includes per-feature mutable state.
    ///
    /// Returns `Some(VectorStyle)` for vector-backed layer families, or `None`
    /// for layer types that do not produce a `VectorStyle` (background,
    /// hillshade, raster, model).
    ///
    /// This is the primary entry point for hover/selection-driven restyling:
    /// the caller builds a [`StyleEvalContextFull`] with the target feature's
    /// current state, then receives a resolved `VectorStyle` that can be
    /// compared or applied to the feature's visual representation.
    pub fn resolve_style_with_feature_state(
        &self,
        ctx: &StyleEvalContextFull<'_>,
    ) -> Option<VectorStyle> {
        match self {
            StyleLayer::Fill(l) => Some(fill_style_with_state(l, ctx)),
            StyleLayer::Line(l) => Some(line_style_with_state(l, ctx)),
            StyleLayer::Circle(l) => Some(circle_style_with_state(l, ctx)),
            StyleLayer::Heatmap(l) => Some(heatmap_style_with_state(l, ctx)),
            StyleLayer::FillExtrusion(l) => Some(fill_extrusion_style_with_state(l, ctx)),
            StyleLayer::Symbol(l) => Some(symbol_style_with_state(l, ctx)),
            StyleLayer::Vector(l) => Some(vector_style_with_state(l, ctx)),
            // Non-vector layers do not produce a VectorStyle.
            StyleLayer::Background(_)
            | StyleLayer::Hillshade(_)
            | StyleLayer::Raster(_)
            | StyleLayer::Model(_)
            | StyleLayer::RasterParticle(_) => None,
        }
    }

    /// Whether this layer should be projected onto terrain via
    /// render-to-texture when terrain is active.
    ///
    /// Draped layers are rendered into per-tile off-screen textures and
    /// then sampled by the terrain mesh shader.  Layers that produce 3-D
    /// geometry (fill-extrusion, model) or that require screen-space
    /// evaluation (symbol, circle, heatmap) are **not** draped — they
    /// render directly into the 3-D scene.
    ///
    /// This matches the Mapbox GL JS `isDraped()` semantics:
    /// fill, line, background, hillshade, and raster are draped.
    pub fn is_draped(&self) -> bool {
        matches!(
            self,
            StyleLayer::Fill(_)
                | StyleLayer::Line(_)
                | StyleLayer::Background(_)
                | StyleLayer::Hillshade(_)
                | StyleLayer::Raster(_)
        )
    }
}

impl StyleDocument {
    /// Create an empty style document.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a named source.
    pub fn add_source(
        &mut self,
        id: impl Into<String>,
        source: StyleSource,
    ) -> Result<(), StyleError> {
        let id = id.into();
        if self.sources.contains_key(&id) {
            return Err(StyleError::DuplicateSourceId(id));
        }
        self.sources.insert(id, source);
        Ok(())
    }

    /// Upsert a named source.
    pub fn set_source(&mut self, id: impl Into<String>, source: StyleSource) {
        self.sources.insert(id.into(), source);
    }

    /// Remove a source, returning it if present.
    pub fn remove_source(&mut self, id: &str) -> Option<StyleSource> {
        if self.terrain_source.as_deref() == Some(id) {
            self.terrain_source = None;
        }
        self.sources.remove(id)
    }

    /// Look up a source by id.
    pub fn source(&self, id: &str) -> Option<&StyleSource> {
        self.sources.get(id)
    }

    /// Iterate registered sources.
    pub fn sources(&self) -> impl Iterator<Item = (&str, &StyleSource)> {
        self.sources
            .iter()
            .map(|(id, source)| (id.as_str(), source))
    }

    /// Set the terrain source id used to configure `MapState` terrain.
    pub fn set_terrain_source(&mut self, source_id: Option<impl Into<String>>) {
        self.terrain_source = source_id.map(Into::into);
    }

    /// Return the configured terrain source id, if any.
    pub fn terrain_source(&self) -> Option<&str> {
        self.terrain_source.as_deref()
    }

    /// Set the top-level style projection.
    pub fn set_projection(&mut self, projection: StyleProjection) {
        self.projection = projection;
    }

    /// Return the top-level style projection.
    pub fn projection(&self) -> StyleProjection {
        self.projection
    }

    /// Set the fog/atmosphere configuration.
    pub fn set_fog(&mut self, fog: Option<FogConfig>) {
        self.fog = fog;
    }

    /// Return the fog/atmosphere configuration, if any.
    pub fn fog(&self) -> Option<&FogConfig> {
        self.fog.as_ref()
    }

    /// Set the lighting configuration.
    pub fn set_lights(&mut self, lights: Option<LightConfig>) {
        self.lights = lights;
    }

    /// Return the lighting configuration, if any.
    pub fn lights(&self) -> Option<&LightConfig> {
        self.lights.as_ref()
    }

    /// Set the sky / atmosphere configuration.
    pub fn set_sky(&mut self, sky: Option<SkyConfig>) {
        self.sky = sky;
    }

    /// Return the sky / atmosphere configuration, if any.
    pub fn sky(&self) -> Option<&SkyConfig> {
        self.sky.as_ref()
    }

    /// Set the rain precipitation configuration.
    pub fn set_rain(&mut self, rain: Option<PrecipitationConfig>) {
        self.rain = rain;
    }

    /// Return the rain precipitation configuration, if any.
    pub fn rain(&self) -> Option<&PrecipitationConfig> {
        self.rain.as_ref()
    }

    /// Set the snow precipitation configuration.
    pub fn set_snow(&mut self, snow: Option<PrecipitationConfig>) {
        self.snow = snow;
    }

    /// Return the snow precipitation configuration, if any.
    pub fn snow(&self) -> Option<&PrecipitationConfig> {
        self.snow.as_ref()
    }

    /// Set the global default transition timing.
    pub fn set_transition(&mut self, spec: TransitionSpec) {
        self.transition = spec;
    }

    /// Return the global default transition timing.
    pub fn transition(&self) -> TransitionSpec {
        self.transition
    }

    /// Append a style layer to the ordered layer stack.
    ///
    /// If the layer's `meta.slot` is set, the layer is inserted in
    /// slot order: `Bottom` → `Middle` → `Top` → un-slotted. Within a
    /// slot, insertion order is preserved. If `meta.slot` is `None`,
    /// the layer is appended to the end of the stack (preserving the
    /// pre-slot behaviour).
    pub fn add_layer(&mut self, layer: StyleLayer) -> Result<(), StyleError> {
        if self
            .layers
            .iter()
            .any(|existing| existing.id() == layer.id())
        {
            return Err(StyleError::DuplicateLayerId(layer.id().to_owned()));
        }
        let slot = layer.meta().slot;
        match slot {
            None => self.layers.push(layer),
            Some(_) => {
                let rank = slot_rank(slot);
                // Insert before the first existing layer whose rank is
                // strictly greater (i.e. at the end of equal-rank run).
                let idx = self
                    .layers
                    .iter()
                    .position(|l| slot_rank(l.meta().slot) > rank)
                    .unwrap_or(self.layers.len());
                self.layers.insert(idx, layer);
            }
        }
        Ok(())
    }

    /// Append a style layer into the given slot.
    ///
    /// Convenience over [`StyleDocument::add_layer`] that sets
    /// `layer.meta.slot = Some(slot)` before insertion.
    pub fn add_layer_in_slot(
        &mut self,
        mut layer: StyleLayer,
        slot: LayerSlot,
    ) -> Result<(), StyleError> {
        layer.meta_mut().slot = Some(slot);
        self.add_layer(layer)
    }

    /// Return the slot (if any) a layer is assigned to.
    pub fn layer_slot(&self, layer_id: &str) -> Option<LayerSlot> {
        self.layer(layer_id).and_then(|l| l.meta().slot)
    }

    /// Iterate over layer ids in the given slot, in insertion order.
    pub fn layer_ids_in_slot(&self, slot: LayerSlot) -> Vec<&str> {
        self.layers
            .iter()
            .filter(|l| l.meta().slot == Some(slot))
            .map(|l| l.id())
            .collect()
    }

    /// Insert a style layer before another style layer id.
    pub fn insert_layer_before(
        &mut self,
        before_id: &str,
        layer: StyleLayer,
    ) -> Result<(), StyleError> {
        if self
            .layers
            .iter()
            .any(|existing| existing.id() == layer.id())
        {
            return Err(StyleError::DuplicateLayerId(layer.id().to_owned()));
        }
        if let Some(index) = self.layer_index(before_id) {
            self.layers.insert(index, layer);
        } else {
            self.layers.push(layer);
        }
        Ok(())
    }

    /// Move an existing style layer before another style layer.
    pub fn move_layer_before(&mut self, layer_id: &str, before_id: &str) -> bool {
        let Some(from) = self.layer_index(layer_id) else {
            return false;
        };
        let layer = self.layers.remove(from);
        let to = self.layer_index(before_id).unwrap_or(self.layers.len());
        self.layers.insert(to, layer);
        true
    }

    /// Remove a style layer by id.
    pub fn remove_layer(&mut self, layer_id: &str) -> Option<StyleLayer> {
        self.layer_index(layer_id)
            .map(|index| self.layers.remove(index))
    }

    /// Get a style layer by id.
    pub fn layer(&self, layer_id: &str) -> Option<&StyleLayer> {
        self.layers.iter().find(|layer| layer.id() == layer_id)
    }

    /// Get a mutable style layer by id.
    pub fn layer_mut(&mut self, layer_id: &str) -> Option<&mut StyleLayer> {
        self.layers.iter_mut().find(|layer| layer.id() == layer_id)
    }

    /// Iterate style layers in render order.
    pub fn layers(&self) -> &[StyleLayer] {
        &self.layers
    }

    /// Evaluate the style document to a concrete runtime layer stack.
    pub fn to_runtime_layers(&self) -> Result<Vec<Box<dyn Layer>>, StyleError> {
        self.to_runtime_layers_with_context(StyleEvalContext::default())
    }

    /// Evaluate the style document to a concrete runtime layer stack using a context.
    pub fn to_runtime_layers_with_context(
        &self,
        ctx: StyleEvalContext,
    ) -> Result<Vec<Box<dyn Layer>>, StyleError> {
        self.layers
            .iter()
            .map(|layer| layer.to_runtime_layer_with_context(&self.sources, ctx))
            .collect()
    }

    /// Evaluate the configured terrain source to a concrete terrain config.
    pub fn to_terrain_config(&self) -> Result<Option<(TerrainConfig, usize)>, StyleError> {
        let Some(source_id) = self.terrain_source.as_deref() else {
            return Ok(None);
        };
        let Some(source) = self.sources.get(source_id) else {
            return Err(StyleError::MissingSource(source_id.to_owned()));
        };
        match source {
            StyleSource::Terrain(terrain) => {
                Ok(Some((terrain.to_terrain_config(), terrain.cache_capacity)))
            }
            other => Err(StyleError::SourceKindMismatch {
                layer_id: "<terrain>".to_owned(),
                source_id: source_id.to_owned(),
                expected: "terrain",
                actual: other.kind_name(),
            }),
        }
    }

    fn layer_index(&self, layer_id: &str) -> Option<usize> {
        self.layers.iter().position(|layer| layer.id() == layer_id)
    }

    /// Return `true` if any style layer or terrain configuration uses the
    /// given source id.
    pub fn source_is_used(&self, source_id: &str) -> bool {
        self.terrain_source.as_deref() == Some(source_id)
            || self.layers.iter().any(|layer| layer.uses_source(source_id))
    }

    /// Return the ordered list of style layer ids that reference the given
    /// source id.
    pub fn layer_ids_using_source(&self, source_id: &str) -> Vec<&str> {
        self.layers
            .iter()
            .filter(|layer| layer.uses_source(source_id))
            .map(|layer| layer.id())
            .collect()
    }
}

fn evaluate_background_layer(
    layer: &BackgroundStyleLayer,
    ctx: StyleEvalContext,
) -> BackgroundLayer {
    let mut runtime = BackgroundLayer::new(
        layer.meta.name.clone(),
        layer.color.evaluate_with_context(ctx),
    );
    apply_shared_meta(&mut runtime, &layer.meta, ctx);
    runtime
}

fn evaluate_hillshade_layer(layer: &HillshadeStyleLayer, ctx: StyleEvalContext) -> HillshadeLayer {
    let mut runtime = HillshadeLayer::new(layer.meta.name.clone());
    apply_shared_meta(&mut runtime, &layer.meta, ctx);
    runtime.set_highlight_color(layer.highlight_color.evaluate_with_context(ctx));
    runtime.set_shadow_color(layer.shadow_color.evaluate_with_context(ctx));
    runtime.set_accent_color(layer.accent_color.evaluate_with_context(ctx));
    runtime.set_illumination_direction_deg(
        layer.illumination_direction_deg.evaluate_with_context(ctx),
    );
    runtime
        .set_illumination_altitude_deg(layer.illumination_altitude_deg.evaluate_with_context(ctx));
    runtime.set_exaggeration(layer.exaggeration.evaluate_with_context(ctx));
    runtime
}

fn evaluate_raster_layer(
    layer: &RasterStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    // Video/canvas sources produce a DynamicImageOverlayLayer instead of
    // a raster tile layer.
    if let Some(result) =
        try_dynamic_overlay_from_source(&layer.meta.name, &layer.source, sources, ctx)
    {
        return result.map(|mut runtime| {
            apply_shared_meta(runtime.as_mut(), &layer.meta, ctx);
            runtime
        });
    }

    let (factory, cache_capacity, selection) =
        require_raster_source(&layer.meta.id, &layer.source, sources)?;
    let mut runtime = TileLayer::new_with_selection_config(
        layer.meta.name.clone(),
        (factory)(),
        cache_capacity,
        selection.clone(),
    );
    apply_shared_meta(&mut runtime, &layer.meta, ctx);
    Ok(Box::new(runtime))
}

fn evaluate_vector_runtime_layer(
    meta: &StyleLayerMeta,
    source_id: &str,
    source_layer: Option<&str>,
    layer_id: &str,
    style: VectorStyle,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    let features = match sources.get(source_id) {
        Some(StyleSource::VectorTile(source)) if source.is_streamed() => {
            FeatureCollection::default()
        }
        _ => filtered_vector_source(meta, layer_id, source_id, source_layer, sources, ctx)?
            .into_owned(),
    };
    let mut runtime = VectorLayer::new(meta.name.clone(), features, style)
        .with_query_metadata(Some(layer_id.to_owned()), Some(source_id.to_owned()))
        .with_source_layer(source_layer.map(str::to_owned));
    apply_shared_meta(&mut runtime, meta, ctx);
    Ok(Box::new(runtime))
}

fn evaluate_vector_layer(
    layer: &VectorStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    evaluate_vector_runtime_layer(
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_vector_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn evaluate_fill_layer(
    layer: &FillStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    evaluate_vector_runtime_layer(
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_fill_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn evaluate_line_layer(
    layer: &LineStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    evaluate_vector_runtime_layer(
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_line_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn evaluate_circle_layer(
    layer: &CircleStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    evaluate_vector_runtime_layer(
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_circle_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn evaluate_heatmap_layer(
    layer: &HeatmapStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    evaluate_vector_runtime_layer(
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_heatmap_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn evaluate_fill_extrusion_layer(
    layer: &FillExtrusionStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    evaluate_vector_runtime_layer(
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_fill_extrusion_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn evaluate_symbol_layer(
    layer: &SymbolStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    evaluate_vector_runtime_layer(
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_symbol_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn evaluate_model_layer(
    layer: &ModelStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    let model = require_model_source(&layer.meta.id, &layer.source, sources)?;
    let mut runtime = ModelLayer::new(layer.meta.name.clone())
        .with_query_metadata(Some(layer.meta.id.clone()), Some(layer.source.clone()));
    apply_shared_meta(&mut runtime, &layer.meta, ctx);
    runtime.instances.extend(model.instances.iter().cloned());
    Ok(Box::new(runtime))
}

fn apply_background_to_runtime(
    layer: &BackgroundStyleLayer,
    runtime: &mut dyn Layer,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    let background = runtime
        .as_any_mut()
        .downcast_mut::<BackgroundLayer>()
        .expect("style/runtime layer mismatch: expected BackgroundLayer");
    apply_shared_meta(background, &layer.meta, ctx);
    background.set_color(layer.color.evaluate_with_context(ctx));
    Ok(())
}

fn apply_hillshade_to_runtime(
    layer: &HillshadeStyleLayer,
    runtime: &mut dyn Layer,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    let hillshade = runtime
        .as_any_mut()
        .downcast_mut::<HillshadeLayer>()
        .expect("style/runtime layer mismatch: expected HillshadeLayer");
    apply_shared_meta(hillshade, &layer.meta, ctx);
    hillshade.set_highlight_color(layer.highlight_color.evaluate_with_context(ctx));
    hillshade.set_shadow_color(layer.shadow_color.evaluate_with_context(ctx));
    hillshade.set_accent_color(layer.accent_color.evaluate_with_context(ctx));
    hillshade.set_illumination_direction_deg(
        layer.illumination_direction_deg.evaluate_with_context(ctx),
    );
    hillshade
        .set_illumination_altitude_deg(layer.illumination_altitude_deg.evaluate_with_context(ctx));
    hillshade.set_exaggeration(layer.exaggeration.evaluate_with_context(ctx));
    Ok(())
}

fn apply_raster_to_runtime(
    layer: &RasterStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    let _ = require_raster_source(&layer.meta.id, &layer.source, sources)?;
    let tile = runtime
        .as_any_mut()
        .downcast_mut::<TileLayer>()
        .expect("style/runtime layer mismatch: expected TileLayer");
    apply_shared_meta(tile, &layer.meta, ctx);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_vector_style_to_runtime(
    runtime: &mut dyn Layer,
    meta: &StyleLayerMeta,
    source_id: &str,
    source_layer: Option<&str>,
    layer_id: &str,
    style: VectorStyle,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    let vector = filtered_vector_source(meta, layer_id, source_id, source_layer, sources, ctx)?;
    let layer = runtime
        .as_any_mut()
        .downcast_mut::<VectorLayer>()
        .expect("style/runtime layer mismatch: expected VectorLayer");
    apply_shared_meta(layer, meta, ctx);
    layer.style = style;
    layer.set_query_metadata(Some(layer_id.to_owned()), Some(source_id.to_owned()));
    if layer.features.len() != vector.len() {
        layer.features = Arc::new(vector.into_owned());
    }
    Ok(())
}

fn filtered_vector_source<'a>(
    meta: &StyleLayerMeta,
    layer_id: &str,
    source_id: &str,
    source_layer: Option<&str>,
    sources: &'a HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<std::borrow::Cow<'a, FeatureCollection>, StyleError> {
    let features =
        require_vector_source(layer_id, source_id, source_layer, sources, ctx.zoom as u8)?;
    let Some(filter) = meta.filter.as_ref() else {
        return Ok(features);
    };

    let filtered = features
        .features
        .iter()
        .filter(|feature| feature_matches_filter(feature, filter, ctx))
        .cloned()
        .collect();
    Ok(std::borrow::Cow::Owned(FeatureCollection {
        features: filtered,
    }))
}

pub(crate) fn feature_matches_filter(
    feature: &crate::geometry::Feature,
    filter: &BoolExpression,
    ctx: StyleEvalContext,
) -> bool {
    let expr_ctx = ExprEvalContext::with_feature(ctx.zoom, &feature.properties)
        .and_geometry(&feature.geometry);
    filter.eval(&expr_ctx)
}

fn apply_vector_to_runtime(
    layer: &VectorStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    apply_vector_style_to_runtime(
        runtime,
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_vector_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn apply_fill_to_runtime(
    layer: &FillStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    apply_vector_style_to_runtime(
        runtime,
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_fill_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn apply_line_to_runtime(
    layer: &LineStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    apply_vector_style_to_runtime(
        runtime,
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_line_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn apply_circle_to_runtime(
    layer: &CircleStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    apply_vector_style_to_runtime(
        runtime,
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_circle_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn apply_heatmap_to_runtime(
    layer: &HeatmapStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    apply_vector_style_to_runtime(
        runtime,
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_heatmap_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn apply_fill_extrusion_to_runtime(
    layer: &FillExtrusionStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    apply_vector_style_to_runtime(
        runtime,
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_fill_extrusion_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn apply_symbol_to_runtime(
    layer: &SymbolStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    apply_vector_style_to_runtime(
        runtime,
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_symbol_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn apply_model_to_runtime(
    layer: &ModelStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    let model = require_model_source(&layer.meta.id, &layer.source, sources)?;
    let runtime = runtime
        .as_any_mut()
        .downcast_mut::<ModelLayer>()
        .expect("style/runtime layer mismatch: expected ModelLayer");
    apply_shared_meta(runtime, &layer.meta, ctx);
    runtime.set_query_metadata(Some(layer.meta.id.clone()), Some(layer.source.clone()));
    runtime.instances.clear();
    runtime.instances.extend(model.instances.iter().cloned());
    Ok(())
}

fn vector_style_from_vector_layer(layer: &VectorStyleLayer, ctx: StyleEvalContext) -> VectorStyle {
    let mut style = VectorStyle {
        render_mode: VectorRenderMode::Generic,
        fill_color: layer.fill_color.evaluate_with_context(ctx),
        stroke_color: layer.stroke_color.evaluate_with_context(ctx),
        stroke_width: layer.stroke_width.evaluate_with_context(ctx),
        ..VectorStyle::default()
    };
    if layer.fill_color.is_data_driven() || layer.fill_color.is_feature_state_driven() {
        style.fill_color_expr = Some(layer.fill_color.clone());
    }
    if layer.stroke_color.is_data_driven() || layer.stroke_color.is_feature_state_driven() {
        style.stroke_color_expr = Some(layer.stroke_color.clone());
    }
    if layer.stroke_width.is_data_driven() || layer.stroke_width.is_feature_state_driven() {
        style.width_expr = Some(layer.stroke_width.clone());
    }
    style.eval_zoom = ctx.zoom;
    style
}

fn vector_style_from_fill_layer(layer: &FillStyleLayer, ctx: StyleEvalContext) -> VectorStyle {
    let mut style = VectorStyle::fill(
        layer.fill_color.evaluate_with_context(ctx),
        layer.outline_color.evaluate_with_context(ctx),
        layer.outline_width.evaluate_with_context(ctx),
    );
    if layer.fill_color.is_data_driven() || layer.fill_color.is_feature_state_driven() {
        style.fill_color_expr = Some(layer.fill_color.clone());
    }
    if layer.outline_color.is_data_driven() || layer.outline_color.is_feature_state_driven() {
        style.stroke_color_expr = Some(layer.outline_color.clone());
    }
    if layer.outline_width.is_data_driven() || layer.outline_width.is_feature_state_driven() {
        style.width_expr = Some(layer.outline_width.clone());
    }
    style.eval_zoom = ctx.zoom;
    style.fill_pattern = layer.fill_pattern.clone();
    style
}

fn vector_style_from_line_layer(layer: &LineStyleLayer, ctx: StyleEvalContext) -> VectorStyle {
    let mut style = VectorStyle::line_styled(
        layer.color.evaluate_with_context(ctx),
        layer.width.evaluate_with_context(ctx),
        layer.line_cap,
        layer.line_join,
        layer.miter_limit,
        layer.dash_array.clone(),
    );
    // Carry the original expressions so tessellation can evaluate per feature.
    if layer.width.is_data_driven() || layer.width.is_feature_state_driven() {
        style.width_expr = Some(layer.width.clone());
    }
    if layer.color.is_data_driven() || layer.color.is_feature_state_driven() {
        style.stroke_color_expr = Some(layer.color.clone());
    }
    style.eval_zoom = ctx.zoom;
    style.line_gradient = layer.line_gradient.clone();
    style.line_pattern = layer.line_pattern.clone();
    style
}

fn vector_style_from_circle_layer(layer: &CircleStyleLayer, ctx: StyleEvalContext) -> VectorStyle {
    let mut style = VectorStyle::circle(
        layer.color.evaluate_with_context(ctx),
        layer.radius.evaluate_with_context(ctx),
        layer.stroke_color.evaluate_with_context(ctx),
        layer.stroke_width.evaluate_with_context(ctx),
    );
    if layer.color.is_data_driven() || layer.color.is_feature_state_driven() {
        style.fill_color_expr = Some(layer.color.clone());
    }
    if layer.radius.is_data_driven() || layer.radius.is_feature_state_driven() {
        style.point_radius_expr = Some(layer.radius.clone());
    }
    if layer.stroke_color.is_data_driven() || layer.stroke_color.is_feature_state_driven() {
        style.stroke_color_expr = Some(layer.stroke_color.clone());
    }
    if layer.stroke_width.is_data_driven() || layer.stroke_width.is_feature_state_driven() {
        style.width_expr = Some(layer.stroke_width.clone());
    }
    style.eval_zoom = ctx.zoom;
    style
}

fn vector_style_from_heatmap_layer(
    layer: &HeatmapStyleLayer,
    ctx: StyleEvalContext,
) -> VectorStyle {
    VectorStyle::heatmap(
        layer.color.evaluate_with_context(ctx),
        layer.radius.evaluate_with_context(ctx),
        layer.intensity.evaluate_with_context(ctx),
    )
}

fn vector_style_from_fill_extrusion_layer(
    layer: &FillExtrusionStyleLayer,
    ctx: StyleEvalContext,
) -> VectorStyle {
    VectorStyle::fill_extrusion(
        layer.color.evaluate_with_context(ctx),
        layer.base.evaluate_with_context(ctx),
        layer.height.evaluate_with_context(ctx),
    )
}

fn vector_style_from_symbol_layer(layer: &SymbolStyleLayer, ctx: StyleEvalContext) -> VectorStyle {
    let mut style = VectorStyle::symbol(
        layer.color.evaluate_with_context(ctx),
        layer.halo_color.evaluate_with_context(ctx),
        layer.size.evaluate_with_context(ctx),
    );
    style.symbol_text_field = layer
        .text_field
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx));
    style.symbol_icon_image = layer
        .icon_image
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx));
    style.symbol_font_stack = layer.font_stack.evaluate_with_context(ctx);
    style.symbol_padding = layer.padding.evaluate_with_context(ctx);
    let shared_overlap = layer.allow_overlap.evaluate_with_context(ctx);
    style.symbol_allow_overlap = shared_overlap;
    style.symbol_text_allow_overlap = layer
        .text_allow_overlap
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx))
        .unwrap_or(shared_overlap);
    style.symbol_icon_allow_overlap = layer
        .icon_allow_overlap
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx))
        .unwrap_or(shared_overlap);
    style.symbol_text_optional = layer
        .text_optional
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx))
        .unwrap_or(false);
    style.symbol_icon_optional = layer
        .icon_optional
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx))
        .unwrap_or(false);
    style.symbol_text_ignore_placement = layer
        .text_ignore_placement
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx))
        .unwrap_or(false);
    style.symbol_icon_ignore_placement = layer
        .icon_ignore_placement
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx))
        .unwrap_or(false);
    style.symbol_text_radial_offset = layer
        .radial_offset
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx));
    style.symbol_variable_anchor_offsets = layer.variable_anchor_offsets.clone();
    style.symbol_text_anchor = layer.anchor;
    style.symbol_text_justify =
        effective_symbol_text_justify(layer.justify.evaluate_with_context(ctx), layer.anchor);
    style.symbol_text_transform = layer.transform.evaluate_with_context(ctx);
    style.symbol_text_max_width = layer
        .max_width
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx));
    style.symbol_text_line_height = layer
        .line_height
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx));
    style.symbol_text_letter_spacing = layer
        .letter_spacing
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx));
    style.symbol_icon_text_fit = layer.icon_text_fit.evaluate_with_context(ctx);
    style.symbol_icon_text_fit_padding = layer.icon_text_fit_padding;
    style.symbol_sort_key = layer
        .sort_key
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx));
    style.symbol_placement = layer.placement;
    style.symbol_spacing = layer.spacing.evaluate_with_context(ctx);
    style.symbol_max_angle = layer.max_angle.evaluate_with_context(ctx);
    style.symbol_keep_upright = layer.keep_upright.evaluate_with_context(ctx);
    style.symbol_anchors = effective_symbol_anchor_order(
        layer.anchor,
        &layer.variable_anchors,
        layer.variable_anchor_offsets.as_deref(),
    );
    style.symbol_writing_mode = layer.writing_mode;
    style.symbol_offset = layer.offset;
    style
}

fn effective_symbol_anchor_order(
    anchor: SymbolAnchor,
    variable_anchors: &[SymbolAnchor],
    variable_anchor_offsets: Option<&[(SymbolAnchor, [f32; 2])]>,
) -> Vec<SymbolAnchor> {
    if let Some(anchor_offsets) = variable_anchor_offsets {
        return anchor_offsets.iter().map(|(anchor, _)| *anchor).collect();
    }
    if variable_anchors.is_empty() {
        vec![anchor]
    } else {
        variable_anchors.to_vec()
    }
}

// -------------------------------------------------------------------------
// Full-context variants for feature-state-driven paint resolution.
//
// Each function mirrors its `vector_style_from_*` counterpart but accepts a
// `StyleEvalContextFull` and calls `evaluate_with_full_context` so that
// `StyleValue::FeatureState` variants resolve against the per-feature state
// map instead of always returning the fallback.
//
// These are used by the public `resolve_style_with_feature_state` entry
// point when the engine needs to re-evaluate a layer's paint properties for
// a single feature whose state changed (e.g. hover on / hover off).
// -------------------------------------------------------------------------

/// Resolve a [`FillStyleLayer`]'s paint properties with per-feature state.
pub fn fill_style_with_state(
    layer: &FillStyleLayer,
    ctx: &StyleEvalContextFull<'_>,
) -> VectorStyle {
    let mut style = VectorStyle::fill(
        layer.fill_color.evaluate_with_full_context(ctx),
        layer.outline_color.evaluate_with_full_context(ctx),
        layer.outline_width.evaluate_with_full_context(ctx),
    );
    style.fill_pattern = layer.fill_pattern.clone();
    style
}

/// Resolve a [`LineStyleLayer`]'s paint properties with per-feature state.
pub fn line_style_with_state(
    layer: &LineStyleLayer,
    ctx: &StyleEvalContextFull<'_>,
) -> VectorStyle {
    let mut style = VectorStyle::line_styled(
        layer.color.evaluate_with_full_context(ctx),
        layer.width.evaluate_with_full_context(ctx),
        layer.line_cap,
        layer.line_join,
        layer.miter_limit,
        layer.dash_array.clone(),
    );
    style.line_gradient = layer.line_gradient.clone();
    style.line_pattern = layer.line_pattern.clone();
    style
}

/// Resolve a [`CircleStyleLayer`]'s paint properties with per-feature state.
pub fn circle_style_with_state(
    layer: &CircleStyleLayer,
    ctx: &StyleEvalContextFull<'_>,
) -> VectorStyle {
    VectorStyle::circle(
        layer.color.evaluate_with_full_context(ctx),
        layer.radius.evaluate_with_full_context(ctx),
        layer.stroke_color.evaluate_with_full_context(ctx),
        layer.stroke_width.evaluate_with_full_context(ctx),
    )
}

/// Resolve a [`HeatmapStyleLayer`]'s paint properties with per-feature state.
pub fn heatmap_style_with_state(
    layer: &HeatmapStyleLayer,
    ctx: &StyleEvalContextFull<'_>,
) -> VectorStyle {
    VectorStyle::heatmap(
        layer.color.evaluate_with_full_context(ctx),
        layer.radius.evaluate_with_full_context(ctx),
        layer.intensity.evaluate_with_full_context(ctx),
    )
}

/// Resolve a [`FillExtrusionStyleLayer`]'s paint properties with per-feature state.
pub fn fill_extrusion_style_with_state(
    layer: &FillExtrusionStyleLayer,
    ctx: &StyleEvalContextFull<'_>,
) -> VectorStyle {
    VectorStyle::fill_extrusion(
        layer.color.evaluate_with_full_context(ctx),
        layer.base.evaluate_with_full_context(ctx),
        layer.height.evaluate_with_full_context(ctx),
    )
}

/// Resolve a [`VectorStyleLayer`]'s paint properties with per-feature state.
pub fn vector_style_with_state(
    layer: &VectorStyleLayer,
    ctx: &StyleEvalContextFull<'_>,
) -> VectorStyle {
    VectorStyle {
        render_mode: VectorRenderMode::Generic,
        fill_color: layer.fill_color.evaluate_with_full_context(ctx),
        stroke_color: layer.stroke_color.evaluate_with_full_context(ctx),
        stroke_width: layer.stroke_width.evaluate_with_full_context(ctx),
        ..VectorStyle::default()
    }
}

/// Resolve a [`SymbolStyleLayer`]'s paint properties with per-feature state.
///
/// Layout properties that do not have `FeatureState` variants (anchors,
/// placement mode, writing mode, etc.) resolve identically to the zoom-only
/// path and are included for completeness.
pub fn symbol_style_with_state(
    layer: &SymbolStyleLayer,
    ctx: &StyleEvalContextFull<'_>,
) -> VectorStyle {
    let base = ctx.to_base();
    let mut style = VectorStyle::symbol(
        layer.color.evaluate_with_full_context(ctx),
        layer.halo_color.evaluate_with_full_context(ctx),
        layer.size.evaluate_with_full_context(ctx),
    );
    // Text / icon fields -- use full context so feature-state can toggle
    // text-field or icon-image dynamically if desired.
    style.symbol_text_field = layer
        .text_field
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx));
    style.symbol_icon_image = layer
        .icon_image
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx));
    style.symbol_font_stack = layer.font_stack.evaluate_with_full_context(ctx);
    style.symbol_padding = layer.padding.evaluate_with_full_context(ctx);
    let shared_overlap = layer.allow_overlap.evaluate_with_full_context(ctx);
    style.symbol_allow_overlap = shared_overlap;
    style.symbol_text_allow_overlap = layer
        .text_allow_overlap
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx))
        .unwrap_or(shared_overlap);
    style.symbol_icon_allow_overlap = layer
        .icon_allow_overlap
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx))
        .unwrap_or(shared_overlap);
    style.symbol_text_optional = layer
        .text_optional
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx))
        .unwrap_or(false);
    style.symbol_icon_optional = layer
        .icon_optional
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx))
        .unwrap_or(false);
    style.symbol_text_ignore_placement = layer
        .text_ignore_placement
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx))
        .unwrap_or(false);
    style.symbol_icon_ignore_placement = layer
        .icon_ignore_placement
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx))
        .unwrap_or(false);
    style.symbol_text_radial_offset = layer
        .radial_offset
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx));
    style.symbol_variable_anchor_offsets = layer.variable_anchor_offsets.clone();
    style.symbol_text_anchor = layer.anchor;
    style.symbol_text_justify =
        effective_symbol_text_justify(layer.justify.evaluate_with_context(base), layer.anchor);
    style.symbol_text_transform = layer.transform.evaluate_with_full_context(ctx);
    style.symbol_text_max_width = layer
        .max_width
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx));
    style.symbol_text_line_height = layer
        .line_height
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx));
    style.symbol_text_letter_spacing = layer
        .letter_spacing
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx));
    style.symbol_icon_text_fit = layer.icon_text_fit.evaluate_with_full_context(ctx);
    style.symbol_icon_text_fit_padding = layer.icon_text_fit_padding;
    style.symbol_sort_key = layer
        .sort_key
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx));
    style.symbol_placement = layer.placement;
    style.symbol_spacing = layer.spacing.evaluate_with_full_context(ctx);
    style.symbol_max_angle = layer.max_angle.evaluate_with_full_context(ctx);
    style.symbol_keep_upright = layer.keep_upright.evaluate_with_full_context(ctx);
    style.symbol_anchors = effective_symbol_anchor_order(
        layer.anchor,
        &layer.variable_anchors,
        layer.variable_anchor_offsets.as_deref(),
    );
    style.symbol_writing_mode = layer.writing_mode;
    style.symbol_offset = layer.offset;
    style
}

// MapLibre treats `text-justify: auto` as "match the effective anchor" for
// point labels. The engine does not yet run full text shaping, but deriving the
// effective justification here preserves the requested style state for future
// shaping work and keeps it consistent with the chosen anchor defaults.
fn effective_symbol_text_justify(
    justify: SymbolTextJustify,
    anchor: SymbolAnchor,
) -> SymbolTextJustify {
    match justify {
        SymbolTextJustify::Auto => anchor_justification(anchor),
        explicit => explicit,
    }
}

fn anchor_justification(anchor: SymbolAnchor) -> SymbolTextJustify {
    match anchor {
        SymbolAnchor::Left | SymbolAnchor::TopLeft | SymbolAnchor::BottomLeft => {
            SymbolTextJustify::Left
        }
        SymbolAnchor::Right | SymbolAnchor::TopRight | SymbolAnchor::BottomRight => {
            SymbolTextJustify::Right
        }
        _ => SymbolTextJustify::Center,
    }
}

/// Mutable runtime wrapper around a [`StyleDocument`].
#[derive(Debug, Default)]
pub struct MapStyle {
    document: StyleDocument,
}

impl MapStyle {
    /// Create an empty map style.
    pub fn new() -> Self {
        Self::default()
    }

    /// Wrap an existing style document.
    pub fn from_document(document: StyleDocument) -> Self {
        Self { document }
    }

    /// Access the underlying document.
    pub fn document(&self) -> &StyleDocument {
        &self.document
    }

    /// Mutable access to the underlying document.
    pub fn document_mut(&mut self) -> &mut StyleDocument {
        &mut self.document
    }

    /// Consume and return the underlying document.
    pub fn into_document(self) -> StyleDocument {
        self.document
    }
}

fn apply_shared_meta(layer: &mut dyn Layer, meta: &StyleLayerMeta, ctx: StyleEvalContext) {
    layer.set_visible(meta.visible_in_context(ctx));
    layer.set_opacity(meta.opacity.evaluate_with_context(ctx));
}

fn require_raster_source<'a>(
    layer_id: &str,
    source_id: &str,
    sources: &'a HashMap<StyleSourceId, StyleSource>,
) -> Result<(&'a RasterSourceFactory, usize, &'a TileSelectionConfig), StyleError> {
    let Some(source) = sources.get(source_id) else {
        return Err(StyleError::MissingSource(source_id.to_owned()));
    };
    match source {
        StyleSource::Raster(raster) => {
            Ok((&raster.factory, raster.cache_capacity, &raster.selection))
        }
        StyleSource::Image(image) => Ok((&image.factory, image.cache_capacity, &image.selection)),
        other => Err(StyleError::SourceKindMismatch {
            layer_id: layer_id.to_owned(),
            source_id: source_id.to_owned(),
            expected: "raster|image",
            actual: other.kind_name(),
        }),
    }
}

/// Try to resolve a video or canvas source for a raster-type style layer.
///
/// Returns `Some(DynamicImageOverlayLayer)` if the referenced source is a
/// `Video` or `Canvas` variant.  Returns `None` if the source is a normal
/// raster/image source (caller should fall through to `require_raster_source`).
fn try_dynamic_overlay_from_source(
    layer_name: &str,
    source_id: &str,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Option<Result<Box<dyn Layer>, StyleError>> {
    let source = sources.get(source_id)?;
    match source {
        StyleSource::Video(video) => {
            let provider = (video.factory)();
            let mut layer =
                DynamicImageOverlayLayer::new(layer_name.to_owned(), video.coordinates, provider);
            layer.set_opacity(ctx.zoom.fract()); // placeholder; real opacity comes from apply_shared_meta
            Some(Ok(Box::new(layer)))
        }
        StyleSource::Canvas(canvas) => {
            let provider = (canvas.factory)();
            let mut layer =
                DynamicImageOverlayLayer::new(layer_name.to_owned(), canvas.coordinates, provider);
            layer.set_opacity(ctx.zoom.fract());
            Some(Ok(Box::new(layer)))
        }
        _ => None,
    }
}

fn require_vector_source<'a>(
    layer_id: &str,
    source_id: &str,
    source_layer: Option<&str>,
    sources: &'a HashMap<StyleSourceId, StyleSource>,
    zoom: u8,
) -> Result<Cow<'a, FeatureCollection>, StyleError> {
    let Some(source) = sources.get(source_id) else {
        return Err(StyleError::MissingSource(source_id.to_owned()));
    };
    match source {
        StyleSource::GeoJson(source) => Ok(source.features_at_zoom(zoom)),
        StyleSource::VectorTile(source) => {
            if let Some(source_layer) = source_layer {
                source
                    .source_layer(source_layer)
                    .map(Cow::Borrowed)
                    .ok_or_else(|| StyleError::MissingSourceLayer {
                        layer_id: layer_id.to_owned(),
                        source_id: source_id.to_owned(),
                        source_layer: source_layer.to_owned(),
                    })
            } else {
                Ok(Cow::Borrowed(&source.data))
            }
        }
        other => Err(StyleError::SourceKindMismatch {
            layer_id: layer_id.to_owned(),
            source_id: source_id.to_owned(),
            expected: "geojson|vector",
            actual: other.kind_name(),
        }),
    }
}

fn require_model_source<'a>(
    layer_id: &str,
    source_id: &str,
    sources: &'a HashMap<StyleSourceId, StyleSource>,
) -> Result<&'a ModelSource, StyleError> {
    let Some(source) = sources.get(source_id) else {
        return Err(StyleError::MissingSource(source_id.to_owned()));
    };
    match source {
        StyleSource::Model(model) => Ok(model),
        other => Err(StyleError::SourceKindMismatch {
            layer_id: layer_id.to_owned(),
            source_id: source_id.to_owned(),
            expected: "model",
            actual: other.kind_name(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Feature, FeatureCollection, Geometry, Point};
    use crate::tile_source::{TileError, TileResponse, TileSource};
    use std::collections::HashMap;

    struct EmptyTileSource;

    impl TileSource for EmptyTileSource {
        fn request(&self, _id: rustial_math::TileId) {}

        fn poll(&self) -> Vec<(rustial_math::TileId, Result<TileResponse, TileError>)> {
            Vec::new()
        }
    }

    fn feature_at(lat: f64, lon: f64) -> Feature {
        Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::from_lat_lon(lat, lon),
            }),
            properties: HashMap::new(),
        }
    }

    fn collection_with_point(lat: f64, lon: f64) -> FeatureCollection {
        FeatureCollection {
            features: vec![feature_at(lat, lon)],
        }
    }

    #[test]
    fn vector_tile_source_can_be_partitioned_by_source_layer() {
        let mut source_layers = HashMap::new();
        source_layers.insert("roads".to_string(), collection_with_point(1.0, 2.0));
        source_layers.insert("water".to_string(), collection_with_point(3.0, 4.0));

        let source = VectorTileSource::from_source_layers(source_layers);
        assert!(source.has_source_layers());
        assert_eq!(source.source_layer("roads").map(|fc| fc.len()), Some(1));
        assert_eq!(source.source_layer("water").map(|fc| fc.len()), Some(1));
        assert_eq!(source.data.len(), 2);
    }

    #[test]
    fn vector_style_layer_resolves_requested_source_layer() {
        let mut document = StyleDocument::new();
        let mut source_layers = HashMap::new();
        source_layers.insert("roads".to_string(), collection_with_point(10.0, 20.0));
        source_layers.insert("water".to_string(), collection_with_point(30.0, 40.0));
        document
            .add_source(
                "vector",
                StyleSource::VectorTile(VectorTileSource::from_source_layers(source_layers)),
            )
            .expect("source added");

        let mut layer = LineStyleLayer::new("roads-line", "vector");
        layer.source_layer = Some("roads".to_string());
        document
            .add_layer(StyleLayer::Line(layer))
            .expect("layer added");

        let runtime = document.to_runtime_layers().expect("runtime layers");
        let vector = runtime[0]
            .as_any()
            .downcast_ref::<VectorLayer>()
            .expect("vector runtime layer");
        assert_eq!(vector.features.len(), 1);
        match &vector.features.features[0].geometry {
            Geometry::Point(point) => {
                assert!((point.coord.lat - 10.0).abs() < 1e-9);
                assert!((point.coord.lon - 20.0).abs() < 1e-9);
            }
            other => panic!("expected point geometry, got {other:?}"),
        }
    }

    #[test]
    fn missing_source_layer_returns_style_error() {
        let mut document = StyleDocument::new();
        document
            .add_source(
                "vector",
                StyleSource::VectorTile(VectorTileSource::new(collection_with_point(0.0, 0.0))),
            )
            .expect("source added");

        let mut layer = FillStyleLayer::new("water-fill", "vector");
        layer.source_layer = Some("water".to_string());
        document
            .add_layer(StyleLayer::Fill(layer))
            .expect("layer added");

        let err = document
            .to_runtime_layers()
            .expect_err("missing source-layer should fail");
        assert!(matches!(err, StyleError::MissingSourceLayer { .. }));
    }

    #[test]
    fn streamed_vector_source_allows_runtime_layer_creation_without_resolved_features() {
        let mut document = StyleDocument::new();
        document
            .add_source(
                "vector",
                StyleSource::VectorTile(
                    VectorTileSource::streamed(|| Box::new(EmptyTileSource)).with_cache_capacity(8),
                ),
            )
            .expect("source added");

        let mut layer = CircleStyleLayer::new("labels", "vector");
        layer.source_layer = Some("poi".to_string());
        document
            .add_layer(StyleLayer::Circle(layer))
            .expect("layer added");

        let runtime = document.to_runtime_layers().expect("runtime layers");
        let vector = runtime[0]
            .as_any()
            .downcast_ref::<VectorLayer>()
            .expect("vector runtime layer");
        assert!(vector.features.is_empty());
        assert_eq!(vector.query_source_layer.as_deref(), Some("poi"));
    }

    #[test]
    fn style_document_reports_source_usage() {
        let mut document = StyleDocument::new();
        document
            .add_source(
                "places",
                StyleSource::GeoJson(GeoJsonSource::new(collection_with_point(0.0, 0.0))),
            )
            .expect("source added");
        document
            .add_source(
                "labels",
                StyleSource::VectorTile(VectorTileSource::new(collection_with_point(1.0, 1.0))),
            )
            .expect("source added");
        document.set_terrain_source(Some("labels"));

        document
            .add_layer(StyleLayer::Fill(FillStyleLayer::new("fill", "places")))
            .expect("fill layer added");
        document
            .add_layer(StyleLayer::Line(LineStyleLayer::new("line", "labels")))
            .expect("line layer added");

        assert!(document.source_is_used("places"));
        assert!(document.source_is_used("labels"));
        assert!(!document.source_is_used("missing"));

        let layer_ids = document.layer_ids_using_source("labels");
        assert_eq!(layer_ids, vec!["line"]);
    }

    // -----------------------------------------------------------------------
    // Feature-state-driven style evaluation tests
    // -----------------------------------------------------------------------

    #[test]
    fn feature_state_value_returns_fallback_with_zoom_only_context() {
        // When evaluating a FeatureState value without a full context, the
        // fallback is returned because there is no feature-state map to query.
        let value = StyleValue::<f32>::feature_state_key("opacity", 0.5);
        let result = value.evaluate_with_context(StyleEvalContext::new(10.0));
        assert!((result - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn feature_state_value_resolves_with_full_context() {
        // When the feature-state map contains the requested key, the stored
        // PropertyValue is converted to the target type (f32 in this case).
        let mut state = HashMap::new();
        state.insert("opacity".to_string(), PropertyValue::Number(0.8));

        let value = StyleValue::<f32>::feature_state_key("opacity", 0.5);
        let ctx = StyleEvalContext::new(10.0).with_feature_state(&state);
        let result = value.evaluate_with_full_context(&ctx);
        assert!((result - 0.8).abs() < f32::EPSILON);
    }

    #[test]
    fn feature_state_value_falls_back_when_key_absent() {
        // When the feature-state map does not contain the requested key,
        // the fallback value is used.
        let state: FeatureState = HashMap::new();

        let value = StyleValue::<f32>::feature_state_key("opacity", 0.5);
        let ctx = StyleEvalContext::new(10.0).with_feature_state(&state);
        let result = value.evaluate_with_full_context(&ctx);
        assert!((result - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn feature_state_bool_resolves_hover_flag() {
        // The most common Mapbox pattern: a boolean "hover" flag toggled
        // by the interaction manager.
        let mut state = HashMap::new();
        state.insert("hover".to_string(), PropertyValue::Bool(true));

        let value = StyleValue::<bool>::feature_state_key("hover", false);
        let ctx = StyleEvalContext::new(14.0).with_feature_state(&state);
        assert!(value.evaluate_with_full_context(&ctx));
    }

    #[test]
    fn feature_state_color_array_always_returns_fallback() {
        // Colour tuples ([f32; 4]) cannot be expressed in a single
        // PropertyValue today, so the fallback is always used.
        let mut state = HashMap::new();
        state.insert("color".to_string(), PropertyValue::Number(1.0));

        let fallback = [0.1, 0.2, 0.3, 1.0];
        let value = StyleValue::<[f32; 4]>::feature_state_key("color", fallback);
        let ctx = StyleEvalContext::new(14.0).with_feature_state(&state);
        assert_eq!(value.evaluate_with_full_context(&ctx), fallback);
    }

    #[test]
    fn is_feature_state_driven_flag() {
        let constant: StyleValue<f32> = StyleValue::Constant(1.0);
        assert!(!constant.is_feature_state_driven());

        let driven: StyleValue<f32> = StyleValue::feature_state_key("opacity", 1.0);
        assert!(driven.is_feature_state_driven());
    }

    #[test]
    fn constant_and_zoom_stops_unchanged_with_full_context() {
        // Existing Constant and ZoomStops variants must continue to work
        // identically when evaluated through the full-context path.
        let state: FeatureState = HashMap::new();
        let ctx = StyleEvalContext::new(5.0).with_feature_state(&state);

        let constant = StyleValue::Constant(42.0_f32);
        assert!((constant.evaluate_with_full_context(&ctx) - 42.0).abs() < f32::EPSILON);

        let stops = StyleValue::ZoomStops(vec![(0.0, 0.0_f32), (10.0, 100.0)]);
        let result = stops.evaluate_with_full_context(&ctx);
        assert!((result - 50.0).abs() < f32::EPSILON);
    }

    #[test]
    fn full_context_helpers_return_expected_values() {
        let mut state = HashMap::new();
        state.insert("hover".to_string(), PropertyValue::Bool(true));
        state.insert("width".to_string(), PropertyValue::Number(3.5));

        let ctx = StyleEvalContextFull::new(14.0, &state);
        assert!(ctx.feature_state_bool("hover"));
        assert!(!ctx.feature_state_bool("missing"));
        assert!((ctx.feature_state_f64("width", 1.0) - 3.5).abs() < f64::EPSILON);
        assert!((ctx.feature_state_f64("missing", 1.0) - 1.0).abs() < f64::EPSILON);
    }

    // -----------------------------------------------------------------------
    // Full-context style resolution and has_feature_state_driven_paint tests
    // -----------------------------------------------------------------------

    #[test]
    fn fill_layer_resolves_with_feature_state() {
        // A fill layer whose fill_color depends on feature-state("hover")
        // should resolve to the fallback when hover is false, and to the
        // state-provided value when hover triggers a numeric override.
        let mut layer = FillStyleLayer::new("buildings", "source");
        // Use a feature-state-driven outline width so we can verify resolution.
        layer.outline_width = StyleValue::feature_state_key("width", 1.0);

        // Without hover state: fallback (1.0).
        let empty_state: FeatureState = HashMap::new();
        let ctx = StyleEvalContext::new(14.0).with_feature_state(&empty_state);
        let style = fill_style_with_state(&layer, &ctx);
        assert!((style.stroke_width - 1.0).abs() < f32::EPSILON);

        // With hover state: overridden value (4.0).
        let mut hover_state = HashMap::new();
        hover_state.insert("width".to_string(), PropertyValue::Number(4.0));
        let ctx = StyleEvalContext::new(14.0).with_feature_state(&hover_state);
        let style = fill_style_with_state(&layer, &ctx);
        assert!((style.stroke_width - 4.0).abs() < f32::EPSILON);
    }

    #[test]
    fn line_layer_resolves_with_feature_state() {
        let mut layer = LineStyleLayer::new("roads", "source");
        layer.width = StyleValue::feature_state_key("highlight_width", 2.0);

        let mut state = HashMap::new();
        state.insert("highlight_width".to_string(), PropertyValue::Number(6.0));
        let ctx = StyleEvalContext::new(10.0).with_feature_state(&state);
        let style = line_style_with_state(&layer, &ctx);
        assert!((style.stroke_width - 6.0).abs() < f32::EPSILON);
    }

    #[test]
    fn circle_layer_resolves_with_feature_state() {
        let mut layer = CircleStyleLayer::new("points", "source");
        layer.radius = StyleValue::feature_state_key("size", 5.0);

        let mut state = HashMap::new();
        state.insert("size".to_string(), PropertyValue::Number(12.0));
        let ctx = StyleEvalContext::new(10.0).with_feature_state(&state);
        let style = circle_style_with_state(&layer, &ctx);
        assert!((style.point_radius - 12.0).abs() < f32::EPSILON);
    }

    #[test]
    fn has_feature_state_driven_paint_detects_driven_fields() {
        let mut fill = FillStyleLayer::new("buildings", "source");
        let fill_layer = StyleLayer::Fill(fill.clone());
        assert!(!fill_layer.has_feature_state_driven_paint());

        // Make outline_width feature-state-driven.
        fill.outline_width = StyleValue::feature_state_key("width", 1.0);
        let fill_layer = StyleLayer::Fill(fill);
        assert!(fill_layer.has_feature_state_driven_paint());
    }

    #[test]
    fn has_feature_state_driven_paint_false_for_non_vector_layers() {
        let bg = BackgroundStyleLayer::new("bg", [0.0, 0.0, 0.0, 1.0]);
        assert!(!StyleLayer::Background(bg).has_feature_state_driven_paint());
    }

    #[test]
    fn resolve_style_with_feature_state_returns_none_for_background() {
        let bg = BackgroundStyleLayer::new("bg", [0.0, 0.0, 0.0, 1.0]);
        let state: FeatureState = HashMap::new();
        let ctx = StyleEvalContext::new(10.0).with_feature_state(&state);
        assert!(StyleLayer::Background(bg)
            .resolve_style_with_feature_state(&ctx)
            .is_none());
    }

    #[test]
    fn resolve_style_with_feature_state_dispatches_fill() {
        let mut fill = FillStyleLayer::new("buildings", "source");
        fill.outline_width = StyleValue::feature_state_key("width", 1.0);

        let mut state = HashMap::new();
        state.insert("width".to_string(), PropertyValue::Number(5.0));
        let ctx = StyleEvalContext::new(14.0).with_feature_state(&state);

        let style = StyleLayer::Fill(fill)
            .resolve_style_with_feature_state(&ctx)
            .expect("fill layer should produce VectorStyle");
        assert!((style.stroke_width - 5.0).abs() < f32::EPSILON);
    }

    #[test]
    fn non_driven_fields_unchanged_through_full_context() {
        // When a fill layer has only constant paint values, the full-context
        // evaluation should produce the same results as the zoom-only path.
        let layer = FillStyleLayer::new("buildings", "source");
        let state: FeatureState = HashMap::new();
        let full_ctx = StyleEvalContext::new(14.0).with_feature_state(&state);
        let zoom_ctx = StyleEvalContext::new(14.0);

        let via_full = fill_style_with_state(&layer, &full_ctx);
        let via_zoom = vector_style_from_fill_layer(&layer, zoom_ctx);
        assert_eq!(via_full.fill_color, via_zoom.fill_color);
        assert_eq!(via_full.stroke_color, via_zoom.stroke_color);
        assert!((via_full.stroke_width - via_zoom.stroke_width).abs() < f32::EPSILON);
    }

    // -----------------------------------------------------------------------
    // GeoJSON source clustering integration tests
    // -----------------------------------------------------------------------

    #[test]
    fn geojson_source_with_clustering_returns_clustered_features_at_low_zoom() {
        // Place 10 tightly-packed points — they should cluster at low zoom.
        let features = FeatureCollection {
            features: (0..10)
                .map(|i| feature_at(48.858 + i as f64 * 0.0001, 2.294))
                .collect(),
        };
        let source = GeoJsonSource::new(features).with_clustering(ClusterOptions {
            radius: 80.0,
            max_zoom: 16,
            min_points: 2,
            ..Default::default()
        });
        assert!(source.is_clustered());

        // At zoom 2, all 10 points should merge into a single cluster.
        let clustered = source.features_at_zoom(2);
        assert!(
            clustered.len() < 10,
            "Expected fewer features at zoom 2 (got {})",
            clustered.len(),
        );

        // At zoom 20 (above max_zoom), all originals should be returned.
        let unclustered = source.features_at_zoom(20);
        assert_eq!(unclustered.len(), 10);
    }

    #[test]
    fn geojson_source_without_clustering_returns_raw_data() {
        let source = GeoJsonSource::new(FeatureCollection {
            features: vec![feature_at(51.5, -0.12), feature_at(51.51, -0.13)],
        });
        assert!(!source.is_clustered());
        let result = source.features_at_zoom(5);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn clustered_geojson_circle_layer_resolves_to_runtime_layer() {
        let features = FeatureCollection {
            features: (0..20)
                .map(|i| feature_at(48.858 + i as f64 * 0.0001, 2.294))
                .collect(),
        };
        let source = GeoJsonSource::new(features).with_clustering(Default::default());

        let mut doc = StyleDocument::new();
        doc.add_source("points", StyleSource::GeoJson(source))
            .expect("source added");
        doc.add_layer(StyleLayer::Circle(CircleStyleLayer::new("dots", "points")))
            .expect("layer added");

        // Evaluate at zoom 3 — should produce a runtime layer with clustered features.
        let ctx = StyleEvalContext::new(3.0);
        let layers = doc.to_runtime_layers_with_context(ctx).expect("layers ok");
        assert_eq!(layers.len(), 1, "expected 1 circle layer");
    }

    #[test]
    fn video_source_produces_dynamic_image_overlay_layer() {
        use crate::layers::{FrameData, FrameProvider};

        struct TestProvider;
        impl FrameProvider for TestProvider {
            fn next_frame(&mut self) -> Option<FrameData> {
                Some(FrameData {
                    width: 4,
                    height: 4,
                    data: vec![255; 64],
                })
            }
        }

        let corners = [
            GeoCoord::from_lat_lon(40.0, -74.0),
            GeoCoord::from_lat_lon(40.0, -73.0),
            GeoCoord::from_lat_lon(39.0, -73.0),
            GeoCoord::from_lat_lon(39.0, -74.0),
        ];
        let source = VideoSource::new(corners, || Box::new(TestProvider));

        let mut doc = StyleDocument::new();
        doc.add_source("video", StyleSource::Video(source))
            .expect("source added");
        doc.add_layer(StyleLayer::Raster(RasterStyleLayer::new(
            "video-layer",
            "video",
        )))
        .expect("layer added");

        let layers = doc.to_runtime_layers().expect("runtime layers");
        assert_eq!(layers.len(), 1);
        assert!(
            layers[0]
                .as_any()
                .downcast_ref::<DynamicImageOverlayLayer>()
                .is_some(),
            "video source should produce a DynamicImageOverlayLayer"
        );
    }

    #[test]
    fn canvas_source_produces_dynamic_image_overlay_layer() {
        use crate::layers::{FrameData, FrameProvider};

        struct StaticCanvas;
        impl FrameProvider for StaticCanvas {
            fn next_frame(&mut self) -> Option<FrameData> {
                Some(FrameData {
                    width: 8,
                    height: 8,
                    data: vec![128; 256],
                })
            }
            fn is_animating(&self) -> bool {
                false
            }
        }

        let corners = [
            GeoCoord::from_lat_lon(51.0, -1.0),
            GeoCoord::from_lat_lon(51.0, 0.0),
            GeoCoord::from_lat_lon(50.0, 0.0),
            GeoCoord::from_lat_lon(50.0, -1.0),
        ];
        let source = CanvasSource::new(corners, || Box::new(StaticCanvas)).with_animate(false);

        let mut doc = StyleDocument::new();
        doc.add_source("canvas", StyleSource::Canvas(source))
            .expect("source added");
        doc.add_layer(StyleLayer::Raster(RasterStyleLayer::new(
            "canvas-layer",
            "canvas",
        )))
        .expect("layer added");

        let layers = doc.to_runtime_layers().expect("runtime layers");
        assert_eq!(layers.len(), 1);
        let dyn_layer = layers[0]
            .as_any()
            .downcast_ref::<DynamicImageOverlayLayer>()
            .expect("canvas source should produce a DynamicImageOverlayLayer");
        // Canvas was set to non-animating.
        assert!(!dyn_layer.provider().is_animating());
    }

    // ---------------------------------------------------------------
    // Lighting
    // ---------------------------------------------------------------

    #[test]
    fn compute_lighting_defaults() {
        let config = LightConfig::default();
        let lit = compute_lighting(&config);
        // Default mode is enabled
        assert!((lit.lighting_enabled - 1.0).abs() < f32::EPSILON);
        // Ambient colour should be white × 0.5
        assert!((lit.ambient_color[0] - 0.5).abs() < 0.01);
        assert!((lit.ambient_color[1] - 0.5).abs() < 0.01);
        assert!((lit.ambient_color[2] - 0.5).abs() < 0.01);
        // Directional colour should be white × 0.5
        assert!((lit.directional_color[0] - 0.5).abs() < 0.01);
        assert!((lit.directional_color[1] - 0.5).abs() < 0.01);
        assert!((lit.directional_color[2] - 0.5).abs() < 0.01);
        // Directional dir should be a unit vector
        let len = (lit.directional_dir[0].powi(2)
            + lit.directional_dir[1].powi(2)
            + lit.directional_dir[2].powi(2))
        .sqrt();
        assert!((len - 1.0).abs() < 0.01);
    }

    #[test]
    fn compute_lighting_flat_mode() {
        let config = LightConfig {
            mode: LightingMode::Flat,
            ..Default::default()
        };
        let lit = compute_lighting(&config);
        assert!((lit.lighting_enabled - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn compute_lighting_custom_ambient() {
        let config = LightConfig {
            ambient: AmbientLight {
                color: [1.0, 0.0, 0.0],
                intensity: 0.8,
            },
            ..Default::default()
        };
        let lit = compute_lighting(&config);
        assert!((lit.ambient_color[0] - 0.8).abs() < 0.01);
        assert!((lit.ambient_color[1] - 0.0).abs() < 0.01);
        assert!((lit.ambient_color[2] - 0.0).abs() < 0.01);
    }

    #[test]
    fn compute_lighting_direction_north_overhead() {
        let config = LightConfig {
            directional: DirectionalLight {
                direction: [0.0, 90.0], // azimuth=north, altitude=straight up
                ..Default::default()
            },
            ..Default::default()
        };
        let lit = compute_lighting(&config);
        // Straight up → direction should be approximately (0, 0, 1)
        assert!((lit.directional_dir[2] - 1.0).abs() < 0.01);
        assert!(lit.directional_dir[0].abs() < 0.01);
        assert!(lit.directional_dir[1].abs() < 0.01);
    }

    // ---------------------------------------------------------------
    // Sky / atmosphere
    // ---------------------------------------------------------------

    #[test]
    fn compute_sky_defaults_disabled() {
        let sky = ComputedSky::default();
        assert!((sky.sky_enabled - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn compute_sky_enabled_with_config() {
        let config = SkyConfig::default();
        let fallback = [210.0, 45.0];
        let sky = compute_sky(&config, fallback);
        assert!((sky.sky_enabled - 1.0).abs() < f32::EPSILON);
        assert!((sky.sun_intensity - 10.0).abs() < 0.01);
    }

    #[test]
    fn compute_sky_inherits_sun_from_fallback() {
        let config = SkyConfig {
            sun_position: None,
            ..Default::default()
        };
        let fallback = [0.0, 90.0]; // north, overhead
        let sky = compute_sky(&config, fallback);
        // Sun should point straight up.
        assert!((sky.sun_direction[2] - 1.0).abs() < 0.01);
        assert!(sky.sun_direction[0].abs() < 0.01);
        assert!(sky.sun_direction[1].abs() < 0.01);
    }

    #[test]
    fn compute_sky_explicit_sun_position() {
        let config = SkyConfig {
            sun_position: Some([90.0, 45.0]), // east, 45° up
            ..Default::default()
        };
        let sky = compute_sky(&config, [0.0, 0.0]);
        // Azimuth 90° (east) → x should be positive.
        assert!(sky.sun_direction[0] > 0.5);
        // Altitude 45° → z should be ~0.707.
        assert!((sky.sun_direction[2] - 0.707).abs() < 0.02);
    }

    #[test]
    fn compute_sky_zero_opacity_disables() {
        let config = SkyConfig {
            opacity: 0.0,
            ..Default::default()
        };
        let sky = compute_sky(&config, [210.0, 45.0]);
        assert!((sky.sky_enabled - 0.0).abs() < f32::EPSILON);
    }

    // ---------------------------------------------------------------
    // Style transition tests
    // ---------------------------------------------------------------

    #[test]
    fn transition_spec_default_is_300ms() {
        let spec = TransitionSpec::default();
        assert!((spec.duration - 0.3).abs() < 1e-6);
        assert!((spec.delay - 0.0).abs() < 1e-6);
        assert!(spec.is_active());
    }

    #[test]
    fn transition_spec_instant_is_zero() {
        let spec = TransitionSpec::INSTANT;
        assert!((spec.duration - 0.0).abs() < 1e-6);
        assert!(!spec.is_active());
    }

    #[test]
    fn transitioning_settled_resolves_immediately() {
        let t = Transitioning::settled(0.5_f32);
        assert!((t.resolve(0.0) - 0.5).abs() < 1e-6);
        assert!((t.resolve(100.0) - 0.5).abs() < 1e-6);
        assert!(!t.is_active(0.0));
    }

    #[test]
    fn transitioning_interpolates_over_duration() {
        let spec = TransitionSpec {
            duration: 1.0,
            delay: 0.0,
        };
        let t = Transitioning::new(0.0_f32, 1.0, 0.0, &spec);

        // Before start
        assert!((t.resolve(0.0) - 0.0).abs() < 1e-6);

        // Midway (ease_cubic_in_out(0.5) = 0.5)
        let mid = t.resolve(0.5);
        assert!((mid - 0.5).abs() < 0.05);

        // After end
        assert!((t.resolve(1.0) - 1.0).abs() < 1e-6);
        assert!((t.resolve(2.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn transitioning_respects_delay() {
        let spec = TransitionSpec {
            duration: 1.0,
            delay: 0.5,
        };
        let t = Transitioning::new(0.0_f32, 1.0, 0.0, &spec);

        // During delay period — should stay at prior value
        assert!((t.resolve(0.0) - 0.0).abs() < 1e-6);
        assert!((t.resolve(0.25) - 0.0).abs() < 1e-6);
        assert!((t.resolve(0.5) - 0.0).abs() < 1e-6);

        // After delay, transition begins
        assert!(t.resolve(1.0) > 0.1);
        // After delay+duration, complete
        assert!((t.resolve(1.5) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn transitioning_retarget_starts_from_current() {
        let spec = TransitionSpec {
            duration: 1.0,
            delay: 0.0,
        };
        let mut t = Transitioning::new(0.0_f32, 1.0, 0.0, &spec);

        // At t=0.5, value is ~0.5
        let mid = t.resolve(0.5);
        assert!(mid > 0.3 && mid < 0.7);

        // Retarget to 2.0 at t=0.5
        t.retarget(2.0, 0.5, &spec);

        // The prior is now ~mid, transitioning to 2.0
        let after_retarget = t.resolve(0.5);
        assert!((after_retarget - mid).abs() < 0.05);

        // At t=1.5, should reach 2.0
        assert!((t.resolve(1.5) - 2.0).abs() < 1e-6);
    }

    #[test]
    fn transitioning_color_interpolation() {
        let spec = TransitionSpec {
            duration: 1.0,
            delay: 0.0,
        };
        let red: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
        let blue: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
        let t = Transitioning::new(red, blue, 0.0, &spec);

        let mid = t.resolve(0.5);
        // At midpoint, red channel should be ~0.5, blue ~0.5
        assert!(mid[0] > 0.3 && mid[0] < 0.7);
        assert!(mid[2] > 0.3 && mid[2] < 0.7);

        // At end, should be blue
        let end = t.resolve(1.0);
        assert!((end[0] - 0.0).abs() < 1e-6);
        assert!((end[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn layer_transition_state_detects_changes() {
        let spec = TransitionSpec {
            duration: 0.5,
            delay: 0.0,
        };
        let mut state = LayerTransitionState::from_initial(
            spec,
            1.0,
            [1.0, 0.0, 0.0, 1.0],
            [0.0; 4],
            2.0,
            0.0,
            0.0,
        );

        // No active transitions at start
        assert!(!state.has_active_transitions(0.0));

        // Change opacity at t=1.0
        state.update(1.0, 0.5, [1.0, 0.0, 0.0, 1.0], [0.0; 4], 2.0, 0.0, 0.0);
        assert!(state.has_active_transitions(1.0));

        // Resolve at midpoint
        let resolved = state.resolve(1.25);
        assert!(resolved.opacity > 0.5 && resolved.opacity < 1.0);

        // Resolve after transition ends
        let resolved = state.resolve(1.5);
        assert!((resolved.opacity - 0.5).abs() < 1e-6);
    }

    #[test]
    fn ease_cubic_in_out_boundary_values() {
        assert!((super::ease_cubic_in_out(0.0) - 0.0).abs() < 1e-6);
        assert!((super::ease_cubic_in_out(0.5) - 0.5).abs() < 1e-6);
        assert!((super::ease_cubic_in_out(1.0) - 1.0).abs() < 1e-6);
        // Monotonically increasing
        let v1 = super::ease_cubic_in_out(0.25);
        let v2 = super::ease_cubic_in_out(0.5);
        let v3 = super::ease_cubic_in_out(0.75);
        assert!(v1 < v2);
        assert!(v2 < v3);
    }

    #[test]
    fn style_document_global_transition() {
        let mut doc = StyleDocument::new();
        // Default TransitionSpec has duration=0.3, which is active.
        assert!(doc.transition().is_active());
        assert!((doc.transition().duration - 0.3).abs() < 1e-6);
        doc.set_transition(TransitionSpec {
            duration: 0.5,
            delay: 0.1,
        });
        assert!((doc.transition().duration - 0.5).abs() < 1e-6);
        assert!((doc.transition().delay - 0.1).abs() < 1e-6);
    }

    #[test]
    fn style_layer_meta_has_transition() {
        let meta = StyleLayerMeta::new("test");
        assert!((meta.transition.duration - 0.3).abs() < 1e-6);
    }

    // ---------------------------------------------------------------
    // Shadow / CSM tests
    // ---------------------------------------------------------------

    #[test]
    fn shadow_config_defaults() {
        let cfg = ShadowConfig::default();
        assert_eq!(cfg.cascade_count, 2);
        assert_eq!(cfg.map_resolution, 2048);
        assert!((cfg.intensity - 0.8).abs() < 1e-6);
        assert!((cfg.normal_offset - 3.0).abs() < 1e-6);
    }

    #[test]
    fn computed_shadow_default_is_disabled() {
        let s = ComputedShadow::default();
        assert!(!s.enabled);
        // Default keeps cascade_count=2 and resolution=2048 for
        // resource pre-allocation; only `enabled` gates actual use.
        assert_eq!(s.cascade_count, 2);
    }

    #[test]
    fn shadow_cascade_identity_vp_produces_valid_output() {
        let vp = glam::DMat4::IDENTITY;
        let light_dir = [0.0_f32, -0.707, 0.707];
        let config = ShadowConfig::default();
        let shadow = compute_shadow_cascades(&vp, light_dir, 500.0, &config);
        assert!(shadow.enabled);
        assert_eq!(shadow.cascade_count, 2);
        assert_eq!(shadow.map_resolution, 2048);
        // Matrices should be non-zero (at least some element > 0).
        let has_nonzero = shadow.light_matrices[0]
            .iter()
            .flat_map(|r| r.iter())
            .any(|v| v.abs() > 1e-10);
        assert!(has_nonzero, "cascade 0 matrix should not be all-zero");
    }

    #[test]
    fn shadow_cascade_count_clamped_to_four() {
        let vp = glam::DMat4::IDENTITY;
        let light_dir = [0.0_f32, -0.707, 0.707];
        let config = ShadowConfig {
            cascade_count: 10,
            ..Default::default()
        };
        let shadow = compute_shadow_cascades(&vp, light_dir, 500.0, &config);
        // Should be clamped to MAX_CASCADES (4).
        assert!(shadow.cascade_count <= 4);
    }

    #[test]
    fn shadow_disabled_when_light_dir_zero() {
        let vp = glam::DMat4::IDENTITY;
        let light_dir = [0.0_f32, 0.0, 0.0];
        let config = ShadowConfig::default();
        let shadow = compute_shadow_cascades(&vp, light_dir, 500.0, &config);
        assert!(!shadow.enabled);
    }

    #[test]
    fn shadows_enabled_flag_from_lighting() {
        // Default directional light has cast_shadows = false, so shadows
        // should be disabled by default.
        let config = LightConfig::default();
        let lit = compute_lighting(&config);
        assert!(!lit.shadows_enabled);

        // Explicitly enable cast_shadows → shadows on.
        let with_shadows = LightConfig {
            directional: DirectionalLight {
                cast_shadows: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let lit_on = compute_lighting(&with_shadows);
        assert!(lit_on.shadows_enabled);

        // Flat mode → lighting disabled → shadows should be off even with
        // cast_shadows = true.
        let flat = LightConfig {
            mode: LightingMode::Flat,
            directional: DirectionalLight {
                cast_shadows: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let lit_flat = compute_lighting(&flat);
        assert!(!lit_flat.shadows_enabled);
    }

    #[test]
    fn shadow_texel_size_matches_resolution() {
        let vp = glam::DMat4::IDENTITY;
        let light_dir = [0.0_f32, -0.707, 0.707];
        let config = ShadowConfig {
            map_resolution: 1024,
            ..Default::default()
        };
        let shadow = compute_shadow_cascades(&vp, light_dir, 500.0, &config);
        assert!((shadow.texel_size - 1.0 / 1024.0).abs() < 1e-6);
    }

    // -- Layer draping tests ----------------------------------------------

    #[test]
    fn fill_layer_is_draped() {
        let layer = StyleLayer::Fill(FillStyleLayer::new("test-fill", "s"));
        assert!(layer.is_draped());
    }

    #[test]
    fn line_layer_is_draped() {
        let layer = StyleLayer::Line(LineStyleLayer::new("test-line", "s"));
        assert!(layer.is_draped());
    }

    #[test]
    fn background_layer_is_draped() {
        let layer =
            StyleLayer::Background(BackgroundStyleLayer::new("test-bg", [0.0, 0.0, 0.0, 1.0]));
        assert!(layer.is_draped());
    }

    #[test]
    fn hillshade_layer_is_draped() {
        let layer = StyleLayer::Hillshade(HillshadeStyleLayer::new("test-hs"));
        assert!(layer.is_draped());
    }

    #[test]
    fn raster_layer_is_draped() {
        let layer = StyleLayer::Raster(RasterStyleLayer::new("test-raster", "s"));
        assert!(layer.is_draped());
    }

    #[test]
    fn fill_extrusion_layer_is_not_draped() {
        let layer = StyleLayer::FillExtrusion(FillExtrusionStyleLayer::new("test-ext", "s"));
        assert!(!layer.is_draped());
    }

    #[test]
    fn symbol_layer_is_not_draped() {
        let layer = StyleLayer::Symbol(SymbolStyleLayer::new("test-sym", "s"));
        assert!(!layer.is_draped());
    }

    #[test]
    fn circle_layer_is_not_draped() {
        let layer = StyleLayer::Circle(CircleStyleLayer::new("test-circle", "s"));
        assert!(!layer.is_draped());
    }

    #[test]
    fn heatmap_layer_is_not_draped() {
        let layer = StyleLayer::Heatmap(HeatmapStyleLayer::new("test-heat", "s"));
        assert!(!layer.is_draped());
    }

    #[test]
    fn model_layer_is_not_draped() {
        let layer = StyleLayer::Model(ModelStyleLayer::new("test-model", "s"));
        assert!(!layer.is_draped());
    }

    // -- Precipitation tests ----------------------------------------------

    #[test]
    fn precipitation_rain_defaults() {
        let cfg = PrecipitationConfig::rain();
        assert_eq!(cfg.kind, PrecipitationType::Rain);
        assert!(cfg.density > 0.0);
        assert!(cfg.intensity > 0.0);
    }

    #[test]
    fn precipitation_snow_defaults() {
        let cfg = PrecipitationConfig::snow();
        assert_eq!(cfg.kind, PrecipitationType::Snow);
        assert!(cfg.density > 0.0);
        assert!(cfg.intensity > 0.0);
    }

    #[test]
    fn computed_precipitation_default_disabled() {
        let cp = ComputedPrecipitation::default();
        assert!(!cp.enabled);
        assert_eq!(cp.particle_count, 0);
    }

    #[test]
    fn compute_precipitation_rain() {
        let cfg = PrecipitationConfig::rain();
        let cp = compute_precipitation(&cfg);
        assert!(cp.enabled);
        assert_eq!(cp.mode, 0);
        assert!(cp.particle_count > 0);
        assert!(cp.velocity > 0.0);
        assert!(cp.box_size > 0.0);
        // Direction should be a unit vector.
        let len =
            (cp.direction[0].powi(2) + cp.direction[1].powi(2) + cp.direction[2].powi(2)).sqrt();
        assert!((len - 1.0).abs() < 0.01);
    }

    #[test]
    fn compute_precipitation_snow() {
        let cfg = PrecipitationConfig::snow();
        let cp = compute_precipitation(&cfg);
        assert!(cp.enabled);
        assert_eq!(cp.mode, 1);
        assert!(cp.particle_count > 0);
        assert!(cp.oscillation_radius > 0.0);
    }

    #[test]
    fn precipitation_type_variants() {
        assert_ne!(PrecipitationType::Rain, PrecipitationType::Snow);
    }

    #[test]
    fn style_document_rain_snow_accessors() {
        let mut doc = StyleDocument::new();
        assert!(doc.rain().is_none());
        assert!(doc.snow().is_none());
        doc.set_rain(Some(PrecipitationConfig::rain()));
        doc.set_snow(Some(PrecipitationConfig::snow()));
        assert!(doc.rain().is_some());
        assert!(doc.snow().is_some());
        doc.set_rain(None);
        assert!(doc.rain().is_none());
    }

    // ---------------------------------------------------------------
    // Raster-particle / flow-field
    // ---------------------------------------------------------------

    #[test]
    fn raster_particle_config_default() {
        let cfg = RasterParticleConfig::default();
        assert_eq!(cfg.particle_count, 4096);
        assert!(cfg.speed_factor > 0.0);
        assert!(cfg.fade_opacity > 0.0 && cfg.fade_opacity <= 1.0);
        assert!(cfg.reset_rate > 0.0 && cfg.reset_rate < 1.0);
        assert!(cfg.particle_size > 0.0);
    }

    #[test]
    fn computed_raster_particle_default_disabled() {
        let cp = ComputedRasterParticle::default();
        assert!(!cp.enabled);
        assert_eq!(cp.particle_count, 0);
    }

    #[test]
    fn compute_raster_particle_without_flow_field() {
        let cfg = RasterParticleConfig::default();
        let cp = compute_raster_particle(&cfg, None);
        // No flow field → not enabled.
        assert!(!cp.enabled);
    }

    #[test]
    fn compute_raster_particle_with_flow_field() {
        let flow = FlowField {
            width: 8,
            height: 8,
            u_data: vec![1.0; 64],
            v_data: vec![0.5; 64],
            bounds: rustial_math::GeoBounds::from_coords(-10.0, -10.0, 10.0, 10.0),
            max_speed: 0.0,
        };
        let cfg = RasterParticleConfig::default();
        let cp = compute_raster_particle(&cfg, Some(&flow));
        assert!(cp.enabled);
        assert_eq!(cp.particle_count, 4096);
        let expected_max = flow.derived_max_speed();
        assert!((cp.max_speed - expected_max).abs() < 0.001);
    }

    #[test]
    fn flow_field_derived_max_speed() {
        let flow = FlowField {
            width: 2,
            height: 2,
            u_data: vec![3.0, 0.0, -3.0, 0.0],
            v_data: vec![0.0, 4.0, 0.0, -4.0],
            bounds: rustial_math::GeoBounds::from_coords(0.0, 0.0, 1.0, 1.0),
            max_speed: 0.0,
        };
        let max = flow.derived_max_speed();
        assert!((max - 4.0).abs() < 0.001); // max(3.0, 4.0, 3.0, 4.0) = 4.0
    }

    #[test]
    fn flow_field_explicit_max_speed() {
        let flow = FlowField {
            width: 1,
            height: 1,
            u_data: vec![1.0],
            v_data: vec![1.0],
            bounds: rustial_math::GeoBounds::from_coords(0.0, 0.0, 1.0, 1.0),
            max_speed: 10.0,
        };
        assert_eq!(flow.derived_max_speed(), 10.0);
    }

    #[test]
    fn raster_array_source_kind() {
        let flow = FlowField {
            width: 1,
            height: 1,
            u_data: vec![0.0],
            v_data: vec![0.0],
            bounds: rustial_math::GeoBounds::from_coords(0.0, 0.0, 1.0, 1.0),
            max_speed: 0.0,
        };
        let src = StyleSource::RasterArray(RasterArraySource::new(flow));
        assert_eq!(src.kind(), StyleSourceKind::RasterArray);
        assert_eq!(StyleSourceKind::RasterArray.as_str(), "raster-array");
    }

    #[test]
    fn raster_particle_style_layer_meta() {
        let layer = RasterParticleStyleLayer::new("wind", "wind-source");
        let style_layer = StyleLayer::RasterParticle(layer);
        assert_eq!(style_layer.meta().id, "wind");
        assert_eq!(style_layer.source_id(), Some("wind-source"));
        assert!(!style_layer.has_feature_state_driven_paint());
        let empty_fs = HashMap::new();
        let ctx = StyleEvalContextFull::new(10.0, &empty_fs);
        assert!(style_layer.resolve_style_with_feature_state(&ctx).is_none());
    }

    #[test]
    fn raster_particle_style_layer_with_config() {
        let cfg = RasterParticleConfig {
            particle_count: 8192,
            speed_factor: 0.5,
            ..Default::default()
        };
        let layer = RasterParticleStyleLayer::new("current", "ocean").with_config(cfg);
        assert_eq!(layer.config.particle_count, 8192);
        assert!((layer.config.speed_factor - 0.5).abs() < 0.001);
    }

    // -----------------------------------------------------------------
    // Slot-based layer ordering (Phase 8 Tier 3)
    // -----------------------------------------------------------------

    fn bg(id: &str) -> StyleLayer {
        StyleLayer::Background(BackgroundStyleLayer::new(id, [0.0, 0.0, 0.0, 1.0]))
    }

    fn bg_in_slot(id: &str, slot: LayerSlot) -> StyleLayer {
        let mut layer = bg(id);
        layer.meta_mut().slot = Some(slot);
        layer
    }

    #[test]
    fn layer_slot_rank_order() {
        assert!(LayerSlot::Bottom.rank() < LayerSlot::Middle.rank());
        assert!(LayerSlot::Middle.rank() < LayerSlot::Top.rank());
    }

    #[test]
    fn layer_slot_parses_case_insensitive() {
        assert_eq!(LayerSlot::from_str_ci("bottom"), Some(LayerSlot::Bottom));
        assert_eq!(LayerSlot::from_str_ci("MIDDLE"), Some(LayerSlot::Middle));
        assert_eq!(LayerSlot::from_str_ci("Top"), Some(LayerSlot::Top));
        assert_eq!(LayerSlot::from_str_ci("other"), None);
    }

    #[test]
    fn layer_slot_as_str_roundtrip() {
        for s in [LayerSlot::Bottom, LayerSlot::Middle, LayerSlot::Top] {
            assert_eq!(LayerSlot::from_str_ci(s.as_str()), Some(s));
        }
    }

    #[test]
    fn slotted_layers_sort_by_slot_rank() {
        let mut doc = StyleDocument::new();
        // Insert in scrambled order
        doc.add_layer(bg_in_slot("t1", LayerSlot::Top)).unwrap();
        doc.add_layer(bg_in_slot("b1", LayerSlot::Bottom)).unwrap();
        doc.add_layer(bg_in_slot("m1", LayerSlot::Middle)).unwrap();
        doc.add_layer(bg_in_slot("t2", LayerSlot::Top)).unwrap();
        doc.add_layer(bg_in_slot("b2", LayerSlot::Bottom)).unwrap();

        let order: Vec<&str> = doc.layers().iter().map(|l| l.id()).collect();
        assert_eq!(order, vec!["b1", "b2", "m1", "t1", "t2"]);
    }

    #[test]
    fn unslotted_layers_go_on_top() {
        let mut doc = StyleDocument::new();
        doc.add_layer(bg_in_slot("m1", LayerSlot::Middle)).unwrap();
        doc.add_layer(bg("unslotted")).unwrap();
        doc.add_layer(bg_in_slot("t1", LayerSlot::Top)).unwrap();
        doc.add_layer(bg_in_slot("b1", LayerSlot::Bottom)).unwrap();

        let order: Vec<&str> = doc.layers().iter().map(|l| l.id()).collect();
        assert_eq!(order, vec!["b1", "m1", "t1", "unslotted"]);
    }

    #[test]
    fn unslotted_layers_preserve_insertion_order() {
        let mut doc = StyleDocument::new();
        doc.add_layer(bg("a")).unwrap();
        doc.add_layer(bg("b")).unwrap();
        doc.add_layer(bg("c")).unwrap();
        let order: Vec<&str> = doc.layers().iter().map(|l| l.id()).collect();
        assert_eq!(order, vec!["a", "b", "c"]);
    }

    #[test]
    fn add_layer_in_slot_helper_sets_slot() {
        let mut doc = StyleDocument::new();
        doc.add_layer_in_slot(bg("x"), LayerSlot::Middle).unwrap();
        assert_eq!(doc.layer_slot("x"), Some(LayerSlot::Middle));
    }

    #[test]
    fn layer_ids_in_slot_filters_correctly() {
        let mut doc = StyleDocument::new();
        doc.add_layer(bg_in_slot("b1", LayerSlot::Bottom)).unwrap();
        doc.add_layer(bg_in_slot("m1", LayerSlot::Middle)).unwrap();
        doc.add_layer(bg_in_slot("b2", LayerSlot::Bottom)).unwrap();
        assert_eq!(doc.layer_ids_in_slot(LayerSlot::Bottom), vec!["b1", "b2"]);
        assert_eq!(doc.layer_ids_in_slot(LayerSlot::Middle), vec!["m1"]);
        assert!(doc.layer_ids_in_slot(LayerSlot::Top).is_empty());
    }

    #[test]
    fn duplicate_id_rejected_in_slot_insertion() {
        let mut doc = StyleDocument::new();
        doc.add_layer(bg_in_slot("x", LayerSlot::Bottom)).unwrap();
        assert!(doc.add_layer(bg_in_slot("x", LayerSlot::Top)).is_err());
    }
}
