//! Fog / atmosphere configuration and evaluation.

// ---------------------------------------------------------------------------
// Fog / atmosphere configuration
// ---------------------------------------------------------------------------

/// User-facing fog/atmosphere configuration.
///
/// Mirrors MapLibre's `sky` / Mapbox's `fog` style properties.
/// When attached to a [`StyleDocument`](crate::StyleDocument) or set directly on [`MapState`](crate::MapState),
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
    /// Pitch-invariant "dark theme" amount in `[0, 1]` derived from the
    /// theme background luminance (`1.0` = dark theme, `0.0` = light).
    ///
    /// Renderers upload this so the basemap shader grading stays stable as
    /// the camera pitches, instead of re-deriving darkness from the
    /// pitch-lifted `fog_color` (which made dark maps darken when tilted).
    pub theme_darkness: f32,
}

impl Default for ComputedFog {
    fn default() -> Self {
        Self {
            fog_color: [1.0; 4],
            fog_start: 10_000.0,
            fog_end: 20_000.0,
            fog_density: 0.0,
            clear_color: [1.0; 4],
            theme_darkness: 0.0,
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

/// Perceived darkness of a theme background colour in `[0, 1]`.
///
/// `1.0` = fully dark theme, `0.0` = light theme. Derived from the
/// pitch-invariant background luminance so basemap grading in the tile
/// shaders stays stable regardless of camera pitch.
pub fn theme_darkness(background_color: [f32; 4]) -> f32 {
    let luma =
        0.2126 * background_color[0] + 0.7152 * background_color[1] + 0.0722 * background_color[2];
    ((0.30 - luma) / 0.18).clamp(0.0, 1.0)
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
        theme_darkness: theme_darkness(background_color),
    }
}
