// Instanced mobile-agent renderer: a single draw call per shape bucket
// for N camera-relative, heading-oriented ground footprints. Shape
// (vehicle / pedestrian / cyclist) is selected by which shared mesh the
// bucket uses; this shader only handles placement, rotation, and colour.
//
// Per-instance layout (48 bytes, 3 x vec4<f32>):
//
//   @location(3) footprint_heading : vec4<f32>  // xyz = position in host scene frame, w = heading (radians)
//   @location(4) size_color_rg     : vec4<f32>  // x = length, y = width, z = color.r, w = color.g
//   @location(5) color_ba          : vec4<f32>  // x = color.b, y = color.a
//
// `heading` is radians, 0 = north, using the same `Quat::from_rotation_z`
// convention as `ModelInstance::heading`. The shared mesh's local
// vertices use x = right axis, y = forward axis (nose at +y), both in
// the unit range so length/width scale them directly.

import bevy_pbr::render::view_transformations::position_world_to_clip;
struct Vertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,

    @location(3) footprint_heading: vec4<f32>,
    @location(4) size_color_rg:     vec4<f32>,
    @location(5) color_ba:          vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vertex(in: Vertex) -> VertexOutput {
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

    let world_position = in.footprint_heading.xyz + vec3<f32>(rotated.x, rotated.y, 0.0);
    let color = vec4<f32>(in.size_color_rg.z, in.size_color_rg.w, in.color_ba.x, in.color_ba.y);

    var out: VertexOutput;
    out.clip_position = position_world_to_clip(world_position);
    out.color = color;
    return out;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    return in.color;
}
