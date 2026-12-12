// ---------------------------------------------------------------------------
// Vector symbol text shader (Bevy `Material` variant).
//
// Mirrors `rustial-renderer-wgpu/src/shaders/symbol.wgsl` (minus horizon fog,
// which no Bevy vector material applies). Glyph quads are pre-offset from
// their anchor on the CPU, so the vertex stage is a plain world->clip
// projection. The SDF atlas encodes 0.5 at the glyph edge; the fragment
// stage thresholds it and composites an optional halo behind the fill.
// ---------------------------------------------------------------------------

import bevy_pbr::render::{
    mesh_functions,
    view_transformations::position_world_to_clip,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0)
var sdf_atlas: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(1)
var sdf_sampler: sampler;

struct SymbolVertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) tex_coord: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) halo_color: vec4<f32>,
    // (halo_width, gamma_scale, 0, 0)
    @location(4) params: vec4<f32>,
};

struct SymbolVaryings {
    @builtin(position) position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) halo_color: vec4<f32>,
    @location(3) params: vec4<f32>,
};

@vertex
fn vertex(vertex: SymbolVertex) -> SymbolVaryings {
    var out: SymbolVaryings;
    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);
    let world_pos = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(vertex.position, 1.0),
    );
    out.position = position_world_to_clip(world_pos.xyz);
    out.tex_coord = vertex.tex_coord;
    out.color = vertex.color;
    out.halo_color = vertex.halo_color;
    out.params = vertex.params;
    return out;
}

@fragment
fn fragment(in: SymbolVaryings) -> @location(0) vec4<f32> {
    let sdf = textureSample(sdf_atlas, sdf_sampler, in.tex_coord).r;
    let halo_width = in.params.x;
    let gamma = in.params.y;

    let edge = 0.5;
    let aa = gamma * 0.707;

    let halo_edge = edge - halo_width;
    let halo_alpha = smoothstep(halo_edge - aa, halo_edge + aa, sdf);
    let fill_alpha = smoothstep(edge - aa, edge + aa, sdf);

    // Composite halo behind fill (premultiplied, then un-premultiplied).
    let halo_rgb = in.halo_color.rgb * in.halo_color.a * halo_alpha * (1.0 - fill_alpha);
    let fill_rgb = in.color.rgb * in.color.a * fill_alpha;
    let combined_a = fill_alpha * in.color.a + halo_alpha * in.halo_color.a * (1.0 - fill_alpha);

    if combined_a < 0.005 {
        discard;
    }

    return vec4<f32>((fill_rgb + halo_rgb) / max(combined_a, 0.001), combined_a);
}