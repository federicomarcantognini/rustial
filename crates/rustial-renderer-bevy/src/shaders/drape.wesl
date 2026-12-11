// drape.wesl — Off-screen drape pass shader for vector geometry.
//
// Mirrors the WGPU renderer's `drape.wgsl`: vertex positions in
// world-meter coordinates are transformed by the drape camera's
// orthographic view-projection (supplied by Bevy's `mesh_view_bindings`),
// and the per-vertex colour is emitted directly.
//
// Output is alpha-blended into the drape atlas texture; the terrain
// shader then samples and composites this atlas over raster imagery
// in `tile_fog.wesl`.

import bevy_pbr::render::{
    mesh_functions,
    forward_io::{Vertex, VertexOutput},
    view_transformations::position_world_to_clip,
};

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);
    out.world_position = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(vertex.position, 1.0),
    );
    out.position = position_world_to_clip(out.world_position.xyz);
    out.world_normal = vec3<f32>(0.0, 0.0, 1.0);
    out.uv = vertex.uv;
    @if(VERTEX_COLORS)
    out.color = vertex.color;
    return out;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    @if(VERTEX_COLORS)
    return in.color;
    @else
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
}
