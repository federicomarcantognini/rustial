// First-class marker/glyph overlay shader.

struct Uniforms {
    view_proj:  mat4x4<f32>,
    fog_color:  vec4<f32>,
    eye_pos:    vec4<f32>,
    fog_params: vec4<f32>,
};

struct MarkerVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) local:    vec2<f32>,
    @location(2) color:    vec4<f32>,
    @location(3) glyph:    f32,
};

struct MarkerVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) glyph: f32,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

@vertex
fn vs_main(in: MarkerVertexInput) -> MarkerVertexOutput {
    var out: MarkerVertexOutput;
    out.clip_position = u.view_proj * vec4<f32>(in.position, 1.0);
    out.local = in.local;
    out.color = in.color;
    out.glyph = in.glyph;
    return out;
}

@fragment
fn fs_main(in: MarkerVertexOutput) -> @location(0) vec4<f32> {
    let glyph = u32(in.glyph + 0.5);
    if glyph == 0u && length(in.local) > 1.0 {
        discard;
    }
    if glyph == 2u && (abs(in.local.x) + abs(in.local.y)) > 1.0 {
        discard;
    }
    if in.color.a <= 0.001 {
        discard;
    }
    return in.color;
}