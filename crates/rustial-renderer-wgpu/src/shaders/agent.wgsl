// Instanced mobile-agent renderer: one draw call per shape bucket
// (vehicle / pedestrian / cyclist) covering every agent of that shape.
// Per-instance layout (48 bytes, 3 x vec4<f32>), matching
// `AgentInstanceData`:
//
//   @location(2) footprint_heading : vec4<f32>  // xyz = camera-relative position, w = heading (radians)
//   @location(3) size_color_rg     : vec4<f32>  // x = length, y = width, z = color.r, w = color.g
//   @location(4) color_ba          : vec4<f32>  // x = color.b, y = color.a
//
// `heading` is radians, 0 = north, clockwise -- the shared footprint
// mesh's local vertices use x = right axis, y = forward axis (nose at
// +y), both unit-scaled so length/width scale them directly.

struct Uniforms {
    view_proj:            mat4x4<f32>,
    fog_color:            vec4<f32>,
    eye_pos:              vec4<f32>,
    fog_params:           vec4<f32>,
    hillshade_highlight:  vec4<f32>,
    hillshade_shadow:     vec4<f32>,
    hillshade_accent:     vec4<f32>,
    hillshade_light:      vec4<f32>,
};

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) footprint_heading: vec4<f32>,
    @location(3) size_color_rg: vec4<f32>,
    @location(4) color_ba: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) world_pos: vec3<f32>,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    let length_m = in.size_color_rg.x;
    let width_m = in.size_color_rg.y;
    let heading = in.footprint_heading.w;

    let scaled = vec2<f32>(in.position.x * width_m, in.position.y * length_m);
    let c = cos(heading);
    let s = sin(heading);
    let rotated = vec2<f32>(
        scaled.x * c - scaled.y * s,
        scaled.x * s + scaled.y * c,
    );

    let world_pos = in.footprint_heading.xyz + vec3<f32>(rotated.x, rotated.y, 0.0);
    let color = vec4<f32>(in.size_color_rg.z, in.size_color_rg.w, in.color_ba.x, in.color_ba.y);

    var out: VertexOutput;
    out.clip_position = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.color = color;
    out.world_pos = world_pos;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let dx = in.world_pos.x - u.eye_pos.x;
    let dy = in.world_pos.y - u.eye_pos.y;
    let ground_dist = sqrt(dx * dx + dy * dy);
    let fog_start = u.fog_params.x;
    let fog_end = u.fog_params.y;
    let density = u.fog_params.z;
    let fog_t = clamp((ground_dist - fog_start) / max(fog_end - fog_start, 0.001), 0.0, 1.0) * density;
    let blended_rgb = mix(in.color.rgb, u.fog_color.rgb, fog_t * 0.7);
    let blended_a = in.color.a * (1.0 - fog_t * 0.7);
    return vec4<f32>(blended_rgb, blended_a);
}
