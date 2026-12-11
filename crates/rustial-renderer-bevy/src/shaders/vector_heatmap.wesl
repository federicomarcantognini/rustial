// ---------------------------------------------------------------------------
// Vector heatmap shader (Bevy `Material` variant).
//
// Heatmap quads are expanded on the CPU; UV in `[-1, 1]` evaluates a
// Gaussian kernel and additive blending accumulates contributions.
// ---------------------------------------------------------------------------

import bevy_pbr::render::{
    mesh_bindings::mesh,
    mesh_functions,
    forward_io::{Vertex, VertexOutput},
    view_transformations::position_world_to_clip,
};

struct HeatmapUniforms {
    // (intensity_scale, _, _, _)
    params: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0)
var<uniform> heatmap: HeatmapUniforms;

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);
    let world_pos = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(vertex.position, 1.0),
    );
    out.position = position_world_to_clip(world_pos.xyz);
    out.world_position = world_pos;
    out.world_normal = vec3<f32>(0.0, 0.0, 1.0);
    out.uv = vertex.uv;
    @if(VERTEX_COLORS)
    out.color = vertex.color;
    out.instance_index = vertex.instance_index;
    return out;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    @if(VERTEX_COLORS)
    let base = in.color.r;
    @else
    let base = 1.0;
    let dist_sq = dot(in.uv, in.uv);
    if (dist_sq > 1.0) {
        discard;
    }

    let sigma = 1.0 / 3.0;
    let gauss = exp(-dist_sq / (2.0 * sigma * sigma));
    let value = gauss * base * heatmap.params.x;
    return vec4<f32>(value, value, value, value);
}
