//! Shadow-map configuration and cascade evaluation.

// ---------------------------------------------------------------------------
// Cascaded shadow map configuration
// ---------------------------------------------------------------------------

/// Shadow map configuration parameters.
///
/// Controls cascaded shadow map (CSM) generation when
/// [`DirectionalLight::cast_shadows`](crate::DirectionalLight::cast_shadows) is `true`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowConfig {
    /// Number of shadow cascades (1–4).  Default: `2`.
    pub cascade_count: u32,
    /// Shadow map resolution per cascade (pixels). Default: `2048`.
    ///
    /// Bevy's `DirectionalLightShadowMap` resolution is global, so this setting
    /// also changes the shadow-map resolution used by other directional lights.
    pub map_resolution: u32,
    /// Shadow intensity in `[0, 1]`. `0` = no shadow, `1` = fully dark.
    /// Default: `0.8`. Bevy's standard shadow path has no fractional-opacity
    /// control: zero disables shadows and any nonzero value enables native
    /// fully occluding shadows.
    pub intensity: f32,
    /// Normal-offset scale to reduce shadow acne (metres for WGPU; Bevy maps
    /// it to `DirectionalLight::shadow_normal_bias`). Default: `3.0`.
    pub normal_offset: f32,
    /// Maximum distance from the camera that receives shadows, in metres.
    /// Default: `10_000.0`.
    pub maximum_distance_m: f32,
}

impl Default for ShadowConfig {
    fn default() -> Self {
        Self {
            cascade_count: 2,
            map_resolution: 2048,
            intensity: 0.8,
            normal_offset: 3.0,
            maximum_distance_m: 10_000.0,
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
    /// Shadow intensity `[0, 1]`. Bevy's standard shadow pipeline does not
    /// expose per-light shadow opacity and uses its native fully-occluding shadows.
    pub intensity: f32,
    /// Texel size = `1.0 / map_resolution`.
    pub texel_size: f32,
    /// Normal offset scale in world units.
    pub normal_offset: f32,
    /// Far distance of cascade 0 (used for cascade selection in shaders).
    pub cascade_split: f32,
    /// Maximum distance from the camera that receives shadows, in metres.
    pub maximum_distance_m: f32,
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
            maximum_distance_m: 10_000.0,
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

    // Keep the existing camera-distance expansion, capped by the shared
    // maximum-distance setting used by the Bevy shadow configuration.
    let old_far = camera_distance * 1.5 * 2.0_f64.powi(cascade_count as i32 - 1);
    let max_distance = config.maximum_distance_m.max(1.0) as f64;
    let far = old_far.min(max_distance);
    let split0 = far / 2.0_f64.powi(cascade_count as i32 - 1);
    let splits = [split0, split0 * 2.0, split0 * 4.0, split0 * 8.0];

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
        maximum_distance_m: max_distance as f32,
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
        let light_view = glam::dcamera::rh::view::look_at_mat4(light_pos, snapped_center, light_up);

        // Re-snap after look_at.
        let view_center = light_view * glam::DVec4::new(center.x, center.y, center.z, 1.0);
        let snap_offset_x = (view_center.x / texel_size).fract() * texel_size;
        let snap_offset_y = (view_center.y / texel_size).fract() * texel_size;
        let snap = DMat4::from_translation(DVec3::new(-snap_offset_x, -snap_offset_y, 0.0));
        let snapped_view = snap * light_view;

        // Orthographic projection covering the bounding sphere.
        // WGPU uses [0, 1] depth range, so near=0, far = 4*radius.
        let ortho = glam::dcamera::rh::proj::directx::orthographic(
            -radius,
            radius,
            -radius,
            radius,
            0.0,
            radius * 4.0,
        );

        let light_vp = ortho * snapped_view;

        // Store as f32 column-major.
        let m32 = light_vp.as_mat4();
        result.light_matrices[cascade] = m32.to_cols_array_2d();
    }

    result
}
