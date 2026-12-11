// ---------------------------------------------------------------------------
// Vector fill shader (Bevy `Material` variant).
//
// Mirrors the WGPU renderer's `fill.wgsl` but consumes Bevy's standard
// `bevy_pbr::forward_io::Vertex` so the mesh layout matches whatever
// `Mesh::ATTRIBUTE_POSITION + ATTRIBUTE_COLOR` produce.
// ---------------------------------------------------------------------------

import bevy_pbr::render::{
    mesh_bindings::mesh,
    mesh_functions,
    forward_io::{Vertex, VertexOutput},
    view_transformations::position_world_to_clip,
};

struct FillUniforms {
    // (translate_x, translate_y, fill_opacity, fill_antialias)
    params: vec4<f32>,
    outline_color: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0)
var<uniform> fill: FillUniforms;

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);
    let world_pos = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(vertex.position, 1.0),
    );
    var clip = position_world_to_clip(world_pos.xyz);

    // Pixel-space translate, approximated via clip-w (matches MapLibre fill-translate).
    clip.x = clip.x + fill.params.x * clip.w * 0.001;
    clip.y = clip.y + fill.params.y * clip.w * 0.001;

    out.position = clip;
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
    let v_color = in.color;
    @else
    let v_color = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    let alpha = v_color.a * fill.params.z;
    return vec4<f32>(v_color.rgb, alpha);
}
