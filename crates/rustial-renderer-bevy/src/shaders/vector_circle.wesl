// ---------------------------------------------------------------------------
// Vector circle shader (Bevy `Material` variant).
//
// Circle quads are expanded on the CPU from engine circle instances.
// The shader uses UV in `[-1, 1]` to evaluate a soft circle edge.
// ---------------------------------------------------------------------------

import bevy_pbr::render::{
    mesh_bindings::mesh,
    mesh_functions,
    forward_io::{Vertex, VertexOutput},
    view_transformations::position_world_to_clip,
};

struct CircleUniforms {
    // (opacity, _, _, _)
    params: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0)
var<uniform> circle: CircleUniforms;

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
    let v_color = in.color;
    @else
    let v_color = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    let dist = length(in.uv);
    let aa = max(fwidth(dist), 1.0e-3);
    let edge = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, dist);
    let alpha = v_color.a * edge * circle.params.x;
    if (alpha < 1.0e-4) {
        discard;
    }
    return vec4<f32>(v_color.rgb, alpha);
}
