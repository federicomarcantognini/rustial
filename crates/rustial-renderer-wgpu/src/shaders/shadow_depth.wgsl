struct ShadowDepthUniform {
    light_view_proj: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> shadow: ShadowDepthUniform;

struct ModelTransform {
    transform: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
};

@group(1) @binding(0)
var<uniform> model: ModelTransform;

struct ModelVertexInput {
    @location(0) position: vec3<f32>,
};

struct FillExtrusionVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_model(in: ModelVertexInput) -> @builtin(position) vec4<f32> {
    return shadow.light_view_proj * model.transform * vec4<f32>(in.position, 1.0);
}

@vertex
fn vs_fill_extrusion(in: FillExtrusionVertexInput) -> @builtin(position) vec4<f32> {
    return shadow.light_view_proj * vec4<f32>(in.position, 1.0);
}
