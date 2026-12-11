// Instanced camera-facing halo renderer.

import bevy_pbr::render::view_transformations::position_world_to_clip;
struct Vertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,

    @location(3) anchor_half_width: vec4<f32>,
    @location(4) right_half_height: vec4<f32>,
    @location(5) up_inner_radius: vec4<f32>,
    @location(6) color: vec4<f32>,
    @location(7) params: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) inner_radius: f32,
    @location(3) feather: f32,
};

@vertex
fn vertex(in: Vertex) -> VertexOutput {
    let anchor = in.anchor_half_width.xyz;
    let half_width = in.anchor_half_width.w;
    let right = in.right_half_height.xyz;
    let half_height = in.right_half_height.w;
    let up = in.up_inner_radius.xyz;
    let local = in.position.xy;
    let world_position = anchor + right * (local.x * half_width) + up * (local.y * half_height);

    var out: VertexOutput;
    out.clip_position = position_world_to_clip(world_position);
    out.local = local;
    out.color = in.color;
    out.inner_radius = in.up_inner_radius.w;
    out.feather = in.params.x;
    return out;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    if in.color.a <= 0.001 {
        discard;
    }
    let dist = length(in.local);
    if dist > 1.0 {
        discard;
    }
    let feather = max(in.feather, 0.0001);
    let inner = smoothstep(in.inner_radius, in.inner_radius + feather, dist);
    let outer = 1.0 - smoothstep(1.0 - feather, 1.0, dist);
    let alpha = in.color.a * inner * outer;
    if alpha <= 0.001 {
        discard;
    }
    return vec4<f32>(in.color.rgb, alpha);
}