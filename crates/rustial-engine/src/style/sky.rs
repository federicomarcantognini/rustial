//! Sky / atmosphere configuration.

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
/// When attached to a [`StyleDocument`](crate::StyleDocument) or set directly on [`MapState`](crate::MapState),
/// this enables a procedural sky background rendered behind all scene
/// geometry.
///
/// Default values produce a physically-plausible Earth-like atmosphere
/// with the sun matching the directional light position from
/// [`LightConfig`](crate::LightConfig).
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
    /// [`LightConfig`](crate::LightConfig).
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
/// [`MapState`](crate::MapState).  Both WGPU and Bevy renderers consume this struct.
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
