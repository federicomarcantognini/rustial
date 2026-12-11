// ---------------------------------------------------------------------------
// Vector fill-extrusion shader (Bevy `Material` variant).
//
// 3-D prism layers shaded with a simple Lambert directional light
// using the per-vertex normal emitted by the engine builder.
// ---------------------------------------------------------------------------

import bevy_pbr::render::{
    mesh_bindings::mesh,
    mesh_functions,
    forward_io::{Vertex, VertexOutput},
    view_transformations::position_world_to_clip,
};

struct FillExtrusionUniforms {
    // (opacity, _, _, _)
    params: vec4<f32>,
    // World-space directional light (xyz).
    light_dir: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0)
var<uniform> fe: FillExtrusionUniforms;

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
    out.world_normal = mesh_functions::mesh_normal_local_to_world(
        vertex.normal,
        vertex.instance_index,
    );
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
    let n = normalize(in.world_normal);
    let l = normalize(fe.light_dir.xyz);
    let n_dot_l = max(dot(n, l), 0.0);
    // Ambient + Lambert diffuse.
    let shading = 0.35 + 0.65 * n_dot_l;

    let alpha = v_color.a * fe.params.x;
    return vec4<f32>(v_color.rgb * shading, alpha);
}
