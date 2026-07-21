// Instanced camera-facing halo renderer.

struct Uniforms {
    view_proj:  mat4x4<f32>,
    fog_color:  vec4<f32>,
    eye_pos:    vec4<f32>,
    fog_params: vec4<f32>,
};

struct VertexInput {
    @location(0) local: vec2<f32>,
    @location(1) anchor_half_width: vec4<f32>,
    @location(2) right_half_height: vec4<f32>,
    @location(3) up_inner_radius: vec4<f32>,
    @location(4) color: vec4<f32>,
    @location(5) params: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) inner_radius: f32,
    @location(3) feather: f32,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    let anchor = in.anchor_half_width.xyz;
    let half_width = in.anchor_half_width.w;
    let right = in.right_half_height.xyz;
    let half_height = in.right_half_height.w;
    let up = in.up_inner_radius.xyz;
    let world_pos = anchor + right * (in.local.x * half_width) + up * (in.local.y * half_height);

    var out: VertexOutput;
    out.clip_position = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.local = in.local;
    out.color = in.color;
    out.inner_radius = in.up_inner_radius.w;
    out.feather = in.params.x;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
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