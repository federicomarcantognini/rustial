//! Lighting configuration and evaluation.

use super::shadow::ShadowConfig;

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
/// this much light regardless of their orientation. Intensity is a
/// renderer-independent multiplier; the Bevy renderer maps 1.0 to
/// 800 cd/m², while Rustial's WGPU shaders use the multiplier directly.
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
/// An infinitely-distant directional light source, equivalent to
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
    /// Directional intensity multiplier. Default: `0.5`. The Bevy renderer
    /// maps 1.0 to 2,400 lux; Rustial's WGPU shaders use the multiplier directly.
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
    /// Additional directional fill lights, consumed by Bevy's lit scene materials.
    ///
    /// Rustial's WGPU style shaders currently use only [`Self::directional`].
    pub fills: Vec<DirectionalLight>,
    /// Shadow map configuration (used when [`DirectionalLight::cast_shadows`]
    /// is `true`).
    pub shadow: ShadowConfig,
}

/// Pre-computed lighting parameters ready for GPU uniform upload.
///
/// Computed once per frame from the [`LightConfig`] stored on
/// [`MapState`](crate::MapState). WGPU uses the primary light; Bevy also
/// synchronizes [`Self::fills`] to separate directional light entities.
#[derive(Debug, Clone, PartialEq)]
pub struct ComputedLighting {
    /// Ambient light colour scaled by intensity (linear RGB).
    pub ambient_color: [f32; 3],
    /// Unit direction vector **toward** the light source in world space.
    pub directional_dir: [f32; 3],
    /// Directional light colour scaled by intensity (linear RGB).
    pub directional_color: [f32; 3],
    /// Directional source colour before its intensity multiplier.
    pub directional_base_color: [f32; 3],
    /// Directional intensity multiplier.
    pub directional_intensity: f32,
    /// Additional directional lights for renderers with multi-light support.
    pub fills: Vec<ComputedDirectionalLight>,
    /// `1.0` when using default (ambient+directional) mode, `0.0` for flat.
    pub lighting_enabled: f32,
    /// Whether shadow mapping is enabled for this frame.
    pub shadows_enabled: bool,
}

/// Renderer-ready fill-light parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComputedDirectionalLight {
    /// Unit direction toward the light source.
    pub direction: [f32; 3],
    /// Linear RGB colour scaled by the configured intensity.
    pub color: [f32; 3],
    /// Source colour before the intensity multiplier.
    pub base_color: [f32; 3],
    /// Intensity multiplier.
    pub intensity: f32,
    /// Whether this light should cast shadows.
    pub cast_shadows: bool,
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
    let fills = config
        .fills
        .iter()
        .map(|fill| {
            let [azimuth_deg, altitude_deg] = fill.direction;
            let azimuth = azimuth_deg.to_radians();
            let altitude = altitude_deg.to_radians();
            let cos_alt = altitude.cos();
            let direction = glam::Vec3::new(
                azimuth.sin() * cos_alt,
                azimuth.cos() * cos_alt,
                altitude.sin(),
            )
            .normalize_or_zero();
            ComputedDirectionalLight {
                direction: direction.to_array(),
                color: [
                    fill.color[0] * fill.intensity,
                    fill.color[1] * fill.intensity,
                    fill.color[2] * fill.intensity,
                ],
                base_color: fill.color,
                intensity: fill.intensity,
                cast_shadows: fill.cast_shadows && enabled > 0.5,
            }
        })
        .collect();

    ComputedLighting {
        ambient_color,
        directional_dir,
        directional_color,
        directional_base_color: config.directional.color,
        directional_intensity: config.directional.intensity,
        fills,
        lighting_enabled: enabled,
        shadows_enabled: enabled > 0.5 && config.directional.cast_shadows,
    }
}
