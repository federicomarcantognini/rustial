// Tile shader for rustial WGPU renderer.

struct Uniforms {
    view_proj:            mat4x4<f32>,
    fog_color:            vec4<f32>,
    eye_pos:              vec4<f32>,
    fog_params:           vec4<f32>,   // (start, end, density, theme_darkness)
    hillshade_highlight:  vec4<f32>,
    hillshade_shadow:     vec4<f32>,
    hillshade_accent:     vec4<f32>,
    hillshade_light:      vec4<f32>,   // (dir_rad, altitude_rad, exaggeration, opacity)
    ambient_color:        vec4<f32>,   // (r, g, b, lighting_enabled)
    directional_dir:      vec4<f32>,   // (x, y, z, 0)
    directional_color:    vec4<f32>,   // (r, g, b, 0)
    ground_translucency:  vec4<f32>,   // (front_opacity, back_opacity, enabled, 0)
};

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) opacity: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) opacity: f32,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;
// Ground translucency for subsurface inspection: the opacity of the side of
// the surface the eye sees, decided geometrically from the surface normal so
// it does not depend on triangle winding.
fn ground_side_opacity(world_pos: vec3<f32>, normal: vec3<f32>) -> f32 {
    let facing_up = dot(u.eye_pos.xyz - world_pos, normal) >= 0.0;
    return select(u.ground_translucency.y, u.ground_translucency.x, facing_up);
}

fn ground_translucency_enabled() -> bool {
    return u.ground_translucency.z > 0.5;
}

fn grade_raster(rgb: vec3<f32>, amount: f32) -> vec3<f32> {
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let contrast = (rgb - vec3<f32>(0.5)) * (1.0 + 0.12 * amount) + vec3<f32>(0.5);
    let saturated = vec3<f32>(luma) + (contrast - vec3<f32>(luma)) * (1.0 + 0.10 * amount);
    return clamp(saturated, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn themed_grade_amount(amount: f32, near_detail: f32, dark_theme: f32) -> f32 {
    let dark_amount = 0.16 + 0.20 * (1.0 - near_detail);
    return mix(amount, dark_amount, dark_theme);
}

fn lift_dark_basemap(rgb: vec3<f32>, fog_rgb: vec3<f32>, dark_theme: f32) -> vec3<f32> {
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let shadow_lift = clamp((0.26 - luma) / 0.26, 0.0, 1.0);
    let curved = vec3<f32>(
        pow(max(rgb.r, 0.0), 0.86),
        pow(max(rgb.g, 0.0), 0.86),
        pow(max(rgb.b, 0.0), 0.86),
    );
    let floor_rgb = clamp(fog_rgb * 0.38 + vec3<f32>(0.018, 0.020, 0.024), vec3<f32>(0.0), vec3<f32>(1.0));
    let lifted = max(curved, floor_rgb);
    return mix(rgb, lifted, dark_theme * (0.06 + 0.34 * shadow_lift));
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = u.view_proj * vec4<f32>(in.position, 1.0);
    out.tex_coord = in.uv;
    out.world_pos = in.position;
    out.opacity = in.opacity;
    return out;
}

@group(1) @binding(0)
var tile_texture: texture_2d<f32>;
@group(1) @binding(1)
var tile_sampler: sampler;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let base = textureSample(tile_texture, tile_sampler, in.tex_coord);

    // Horizon fade: dissolve far tiles into the background.
    // Use ground-plane (XY) distance only -- altitude would make all
    // flat tiles equidistant from a high camera.
    let dx = in.world_pos.x - u.eye_pos.x;
    let dy = in.world_pos.y - u.eye_pos.y;
    let ground_dist = sqrt(dx * dx + dy * dy);
    let fog_start = u.fog_params.x;
    let fog_end   = u.fog_params.y;
    let density   = u.fog_params.z;
    let fog_t = clamp((ground_dist - fog_start) / max(fog_end - fog_start, 0.001), 0.0, 1.0) * density;

    let dark_theme = clamp(u.fog_params.w, 0.0, 1.0);
    let near_detail = 1.0 - clamp(ground_dist / max(fog_start * 1.1, 1.0), 0.0, 1.0);
    let lifted_rgb = lift_dark_basemap(base.rgb, u.fog_color.rgb, dark_theme);
    let grade_amount = themed_grade_amount(0.35 + 0.65 * near_detail, near_detail, dark_theme);
    let styled_rgb = grade_raster(lifted_rgb, grade_amount);

    let fog_mix = fog_t * (1.0 - 0.48 * dark_theme);
    let blended_rgb = mix(styled_rgb, u.fog_color.rgb, fog_mix);
    var blended_a   = base.a * (1.0 - fog_mix * 0.72) * in.opacity;
    if ground_translucency_enabled() {
        blended_a *= ground_side_opacity(in.world_pos, vec3<f32>(0.0, 0.0, 1.0));
    }
    return vec4<f32>(blended_rgb, blended_a);
}
