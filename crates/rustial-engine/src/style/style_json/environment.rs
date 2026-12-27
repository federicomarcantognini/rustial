//! Terrain, projection, light, sky, and precipitation style-spec entries.

use super::*;

/// Top-level terrain entry in a JSON style spec.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StyleSpecTerrain {
    /// Source id referenced by the terrain configuration.
    pub source: StyleSourceId,
}

/// Top-level projection entry in a JSON style spec.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StyleSpecProjection {
    /// Projection type.
    #[serde(rename = "type")]
    pub projection_type: StyleSpecProjectionType,
}

/// Projection kinds accepted by the current JSON style spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StyleSpecProjectionType {
    /// Web Mercator projection.
    #[serde(rename = "mercator")]
    Mercator,
    /// Equirectangular planar projection.
    #[serde(rename = "equirectangular")]
    Equirectangular,
    /// Globe / geocentric projection.
    #[serde(rename = "globe")]
    Globe,
    /// Near-sided vertical perspective projection.
    #[serde(rename = "vertical-perspective")]
    VerticalPerspective,
}

impl StyleSpecProjectionType {
    pub(super) fn runtime_projection(self) -> StyleProjection {
        match self {
            StyleSpecProjectionType::Mercator => StyleProjection::Mercator,
            StyleSpecProjectionType::Equirectangular => StyleProjection::Equirectangular,
            StyleSpecProjectionType::Globe => StyleProjection::Globe,
            StyleSpecProjectionType::VerticalPerspective => StyleProjection::VerticalPerspective,
        }
    }
}

// ---------------------------------------------------------------------------
// Lights spec
// ---------------------------------------------------------------------------

/// A single light entry in the style-spec `"lights"` array.
///
/// Follows the Mapbox GL JS v3 convention:
/// ```json
/// "lights": [
///   { "type": "ambient", "properties": { "color": "white", "intensity": 0.5 } },
///   { "type": "directional", "properties": { "direction": [210, 45], "color": "white", "intensity": 0.5 } }
/// ]
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StyleSpecLight {
    /// Light type: `"ambient"`, `"directional"`, or `"flat"`.
    #[serde(rename = "type")]
    pub light_type: StyleSpecLightType,
    /// Light properties (optional; missing fields use defaults).
    #[serde(default)]
    pub properties: StyleSpecLightProperties,
}

/// Light type discriminant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StyleSpecLightType {
    /// Ambient hemisphere light.
    #[serde(rename = "ambient")]
    Ambient,
    /// Directional / sun light.
    #[serde(rename = "directional")]
    Directional,
    /// Flat / unlit mode.
    #[serde(rename = "flat")]
    Flat,
}

/// Unioned property bag for all light types.
///
/// Fields that do not apply to a given light type are silently ignored.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StyleSpecLightProperties {
    /// Light colour as a CSS colour string (e.g. `"white"`, `"#ff8800"`).
    ///
    /// Currently only `"white"` and `"#rrggbb"` hex are parsed.
    /// Unrecognised values fall back to white.
    #[serde(default)]
    pub color: Option<String>,
    /// Intensity multiplier.
    #[serde(default)]
    pub intensity: Option<f32>,
    /// `[azimuth_deg, altitude_deg]` for directional lights.
    #[serde(default)]
    pub direction: Option<[f32; 2]>,
    /// Whether the directional light casts shadows.
    #[serde(default, rename = "cast-shadows")]
    pub cast_shadows: Option<bool>,
}

/// Resolve a `"lights"` array from the JSON style spec into a
/// [`LightConfig`].
pub(super) fn resolve_lights(lights: &[StyleSpecLight]) -> LightConfig {
    use crate::style::{AmbientLight, DirectionalLight, LightingMode};

    let mut config = LightConfig::default();
    let mut has_primary_directional = false;

    for light in lights {
        let color = light
            .properties
            .color
            .as_deref()
            .map(parse_light_color)
            .unwrap_or([1.0, 1.0, 1.0]);

        match light.light_type {
            StyleSpecLightType::Ambient => {
                config.ambient = AmbientLight {
                    color,
                    intensity: light.properties.intensity.unwrap_or(0.5),
                };
            }
            StyleSpecLightType::Directional => {
                let directional = DirectionalLight {
                    direction: light.properties.direction.unwrap_or([210.0, 45.0]),
                    color,
                    intensity: light.properties.intensity.unwrap_or(0.5),
                    cast_shadows: light.properties.cast_shadows.unwrap_or(false),
                };
                if has_primary_directional {
                    config.fills.push(directional);
                } else {
                    config.directional = directional;
                    has_primary_directional = true;
                }
            }
            StyleSpecLightType::Flat => {
                config.mode = LightingMode::Flat;
            }
        }
    }

    config
}

/// Parse a CSS-style colour string into linear RGB [0, 1].
///
/// Supports `"white"`, `"black"`, and `"#rrggbb"` hex notation.
/// Unknown values fall back to white.
fn parse_light_color(s: &str) -> [f32; 3] {
    match s.trim().to_lowercase().as_str() {
        "white" => [1.0, 1.0, 1.0],
        "black" => [0.0, 0.0, 0.0],
        hex if hex.starts_with('#') && hex.len() == 7 => {
            let r = u8::from_str_radix(&hex[1..3], 16).unwrap_or(255);
            let g = u8::from_str_radix(&hex[3..5], 16).unwrap_or(255);
            let b = u8::from_str_radix(&hex[5..7], 16).unwrap_or(255);
            // sRGB → linear (approximate).
            [
                (r as f32 / 255.0).powf(2.2),
                (g as f32 / 255.0).powf(2.2),
                (b as f32 / 255.0).powf(2.2),
            ]
        }
        _ => [1.0, 1.0, 1.0],
    }
}

// ---------------------------------------------------------------------------
// Sky spec
// ---------------------------------------------------------------------------

/// Top-level `"sky"` configuration in the style-spec.
///
/// Follows the Mapbox GL JS v3 convention:
/// ```json
/// "sky": {
///   "sky-type": "atmosphere",
///   "sky-atmosphere-sun": [210, 45],
///   "sky-atmosphere-sun-intensity": 10,
///   "sky-atmosphere-color": "white",
///   "sky-atmosphere-halo-color": "white",
///   "sky-opacity": 1.0
/// }
/// ```
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StyleSpecSky {
    /// `"atmosphere"` or `"gradient"`.  Default: `"atmosphere"`.
    #[serde(default, rename = "sky-type")]
    pub sky_type: Option<String>,
    /// Sun position as `[azimuth_deg, altitude_deg]`.
    #[serde(default, rename = "sky-atmosphere-sun")]
    pub sun_position: Option<[f32; 2]>,
    /// Sun brightness multiplier (0–100).
    #[serde(default, rename = "sky-atmosphere-sun-intensity")]
    pub sun_intensity: Option<f32>,
    /// Tint for Rayleigh scattering (CSS colour string).
    #[serde(default, rename = "sky-atmosphere-color")]
    pub atmosphere_color: Option<String>,
    /// Tint for Mie scattering / halo (CSS colour string).
    #[serde(default, rename = "sky-atmosphere-halo-color")]
    pub halo_color: Option<String>,
    /// Overall sky opacity (0–1).
    #[serde(default, rename = "sky-opacity")]
    pub opacity: Option<f32>,
}

/// Resolve a `"sky"` JSON object into a [`SkyConfig`].
pub(super) fn resolve_sky(spec: &StyleSpecSky) -> SkyConfig {
    use crate::style::{SkyConfig, SkyType};

    let sky_type = match spec.sky_type.as_deref() {
        Some("gradient") => SkyType::Gradient,
        _ => SkyType::Atmosphere,
    };

    SkyConfig {
        sky_type,
        sun_position: spec.sun_position,
        sun_intensity: spec.sun_intensity.unwrap_or(10.0),
        atmosphere_color: spec
            .atmosphere_color
            .as_deref()
            .map(parse_light_color)
            .unwrap_or([1.0, 1.0, 1.0]),
        halo_color: spec
            .halo_color
            .as_deref()
            .map(parse_light_color)
            .unwrap_or([1.0, 1.0, 1.0]),
        opacity: spec.opacity.unwrap_or(1.0),
    }
}

/// Precipitation configuration as it appears in a JSON style spec.
///
/// Used for both `"rain"` and `"snow"` top-level keys. The `kind` field
/// distinguishes between rain and snow; when omitted the surrounding key
/// determines the mode (resolved at style-load time).
///
/// ```json
/// {
///   "density": 1.0,
///   "intensity": 0.5,
///   "color": "#ffffff",
///   "direction": [0.0, 80.0],
///   "vignette": 0.3,
///   "vignette-color": "#464646"
/// }
/// ```
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StyleSpecPrecipitation {
    /// Overall density (0–1).
    #[serde(default)]
    pub density: Option<f32>,
    /// Intensity / speed multiplier (0–1).
    #[serde(default)]
    pub intensity: Option<f32>,
    /// Particle tint as CSS colour string.
    #[serde(default)]
    pub color: Option<String>,
    /// Fall direction as `[azimuth_deg, polar_deg]`.
    #[serde(default)]
    pub direction: Option<[f32; 2]>,
    /// Vignette overlay opacity (0–1).
    #[serde(default)]
    pub vignette: Option<f32>,
    /// Vignette colour as CSS colour string.
    #[serde(default, rename = "vignette-color")]
    pub vignette_color: Option<String>,
    /// Center-thinning factor (0–1).
    #[serde(default, rename = "center-thinning")]
    pub center_thinning: Option<f32>,
    /// Particle size override `[width, height]`.
    #[serde(default, rename = "particle-size")]
    pub particle_size: Option<[f32; 2]>,
}

/// Resolve a JSON precipitation spec into a [`PrecipitationConfig`].
pub(super) fn resolve_precipitation(
    spec: &StyleSpecPrecipitation,
    kind: crate::style::PrecipitationType,
) -> PrecipitationConfig {
    let mut cfg = match kind {
        crate::style::PrecipitationType::Rain => PrecipitationConfig::rain(),
        crate::style::PrecipitationType::Snow => PrecipitationConfig::snow(),
    };
    if let Some(d) = spec.density {
        cfg.density = d;
    }
    if let Some(i) = spec.intensity {
        cfg.intensity = i;
    }
    if let Some(ref c) = spec.color {
        let rgb = parse_light_color(c);
        cfg.color = [rgb[0], rgb[1], rgb[2], 1.0];
    }
    if let Some(dir) = spec.direction {
        cfg.direction = dir;
    }
    if let Some(v) = spec.vignette {
        cfg.vignette = v;
    }
    if let Some(ref vc) = spec.vignette_color {
        let rgb = parse_light_color(vc);
        cfg.vignette_color = [rgb[0], rgb[1], rgb[2], 1.0];
    }
    if let Some(ct) = spec.center_thinning {
        cfg.center_thinning = ct;
    }
    if let Some(ps) = spec.particle_size {
        cfg.particle_size = ps;
    }
    cfg
}
