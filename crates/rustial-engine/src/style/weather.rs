//! Precipitation and raster-particle flow-field style configuration.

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
/// When attached to a [`StyleDocument`](crate::StyleDocument) or set directly on [`MapState`](crate::MapState),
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
