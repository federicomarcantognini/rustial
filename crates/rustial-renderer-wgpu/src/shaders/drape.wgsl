// drape.wgsl — Vertex/fragment shader for rendering vector geometry into
// per-tile drape textures (off-screen render-to-texture pass).
//
// The vertex shader receives world-space positions and transforms them
// into the tile's UV space using an orthographic projection derived from
// the tile's geo bounds.

struct DrapeUniforms {
    /// Orthographic projection: maps world X/Y into clip space [-1,+1].
    ortho_proj: mat4x4<f32>,
};

struct DrapeVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct DrapeVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: DrapeUniforms;

@vertex
fn vs_main(in: DrapeVertexInput) -> DrapeVertexOutput {
    var out: DrapeVertexOutput;
    out.clip_position = u.ortho_proj * vec4<f32>(in.position.xy, 0.0, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: DrapeVertexOutput) -> @location(0) vec4<f32> {
    return in.color;
}
