// ---------------------------------------------------------------------------
// Vector line shader (Bevy `Material` variant).
//
// Mirrors `rustial-renderer-wgpu/src/shaders/line.wgsl` (minus horizon fog,
// which no Bevy vector material applies). Engine-side `build_line_vertices`
// already produces a camera-relative extruded ribbon, so the vertex stage is
// a simple world->clip projection. The fragment stage handles:
//   - dash-pattern evaluation using per-vertex centreline distance
//   - SDF circle AA for round cap/join fan geometry (cap_join flag)
//   - linear edge AA for ribbon body geometry
// ---------------------------------------------------------------------------

import bevy_pbr::render::{
    mesh_functions,
    view_transformations::position_world_to_clip,
};

struct LineUniforms {
    // (dash_length, gap_length, cap_round, 0) in world-space meters.
    params: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0)
var<uniform> line: LineUniforms;

struct LineVertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
    // (normal.x, normal.y, line_distance, cap_join)
    @location(2) line_data: vec4<f32>,
};

struct LineVaryings {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) line_normal: vec2<f32>,
    @location(2) line_distance: f32,
    @location(3) cap_join: f32,
};

@vertex
fn vertex(vertex: LineVertex) -> LineVaryings {
    var out: LineVaryings;
    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);
    let world_pos = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(vertex.position, 1.0),
    );
    out.position = position_world_to_clip(world_pos.xyz);
    out.color = vertex.color;
    out.line_normal = vertex.line_data.xy;
    out.line_distance = vertex.line_data.z;
    out.cap_join = vertex.line_data.w;
    return out;
}

@fragment
fn fragment(in: LineVaryings) -> @location(0) vec4<f32> {
    let dash_len = line.params.x;
    let gap_len = line.params.y;
    let cycle = dash_len + gap_len;

    var alpha = in.color.a;

    // Solid lines carry a zero dash cycle.
    // Arrow triangles use cap_join = 2.0 and stay solid even on dashed routes.
    if cycle > 0.0 && in.cap_join < 1.5 {
        let d = in.line_distance % cycle;
        if d > dash_len {
            discard;
        }
        let edge_aa = 0.5;
        alpha *= smoothstep(0.0, edge_aa, d) * smoothstep(0.0, edge_aa, dash_len - d);
    }

    let edge_dist = length(in.line_normal);
    if in.cap_join > 0.5 && in.cap_join < 1.5 {
        // Round cap/join fan perimeter vertices sit on a circumscribed
        // polygon (|normal| slightly > 1); clip to the true circle.
        if edge_dist > 1.0 {
            discard;
        }
        alpha *= smoothstep(1.0, 0.92, edge_dist);
    } else {
        alpha *= smoothstep(1.0, 0.95, edge_dist);
    }

    return vec4<f32>(in.color.rgb, alpha);
}