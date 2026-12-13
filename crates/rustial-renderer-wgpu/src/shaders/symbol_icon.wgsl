// Color and signed-distance-field sprite icons for placed symbols.

struct Uniforms {
    view_proj: mat4x4<f32>,
    fog_color: vec4<f32>,
    eye_pos: vec4<f32>,
    fog_params: vec4<f32>,
};

struct IconVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) tex_coord: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) params: vec4<f32>,
};

struct IconVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) params: vec4<f32>,
    @location(3) world_pos: vec3<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(1) @binding(0) var icon_texture: texture_2d<f32>;
@group(1) @binding(1) var icon_sampler: sampler;

@vertex
fn vs_main(in: IconVertexInput) -> IconVertexOutput {
    var out: IconVertexOutput;
    out.clip_position = u.view_proj * vec4<f32>(in.position, 1.0);
    out.tex_coord = in.tex_coord;
    out.color = in.color;
    out.params = in.params;
    out.world_pos = in.position;
    return out;
}

@fragment
fn fs_main(in: IconVertexOutput) -> @location(0) vec4<f32> {
    let texel = textureSample(icon_texture, icon_sampler, in.tex_coord);
    var icon_color: vec4<f32>;
    if in.params.x > 0.5 {
        let distance = texel.r;
        let aa = max(fwidth(distance), 0.001);
        let alpha = smoothstep(0.5 - aa, 0.5 + aa, distance) * in.color.a;
        icon_color = vec4<f32>(in.color.rgb, alpha);
    } else {
        icon_color = texel * in.color;
    }

    if icon_color.a < 0.005 {
        discard;
    }

    let dx = in.world_pos.x - u.eye_pos.x;
    let dy = in.world_pos.y - u.eye_pos.y;
    let ground_dist = sqrt(dx * dx + dy * dy);
    let fog_t = clamp(
        (ground_dist - u.fog_params.x) / max(u.fog_params.y - u.fog_params.x, 0.001),
        0.0,
        1.0,
    ) * u.fog_params.z;
    let fog_mix = fog_t * 0.7;
    let final_rgb = mix(icon_color.rgb, u.fog_color.rgb, fog_mix);
    return vec4<f32>(final_rgb, icon_color.a * (1.0 - fog_mix));
}
