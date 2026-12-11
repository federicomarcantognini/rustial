// ---------------------------------------------------------------------------
// Vector line shader (Bevy `Material` variant).
//
// Engine-side `build_line_vertices` already produces a camera-relative
// extruded ribbon, so the vertex stage is a simple world->clip
// projection.  Per-vertex colour is read from `Mesh::ATTRIBUTE_COLOR`.
// ---------------------------------------------------------------------------

import bevy_pbr::render::{
    mesh_bindings::mesh,
    mesh_functions,
    forward_io::{Vertex, VertexOutput},
    view_transformations::position_world_to_clip,
};

struct LineUniforms {
    // (dash_length, gap_length, cap_round, 0)
    params: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0)
var<uniform> line: LineUniforms;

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
    @if(VERTEX_COLORS)
    out.color = vertex.color;
    out.instance_index = vertex.instance_index;
    return out;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    @if(VERTEX_COLORS)
    return in.color;
    @else
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
}
