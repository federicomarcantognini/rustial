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
    // (first_dash, first_gap, cap_round, 0) in projected metres.
    params: vec4<f32>,
    dash_pattern_0: vec4<f32>,
    dash_pattern_1: vec4<f32>,
    // (entry_count, flow_speed_mps, animation_time_seconds, 0).
    animation: vec4<f32>,
    // (enabled, logical_size_px, physical_viewport_width, physical_viewport_height).
    arrow: vec4<f32>,
    // x = physical pixels per logical pixel.
    arrow_viewport: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0)
var<uniform> line: LineUniforms;

fn dash_length(index: u32) -> f32 {
    if index == 0u { return line.dash_pattern_0.x; }
    if index == 1u { return line.dash_pattern_0.y; }
    if index == 2u { return line.dash_pattern_0.z; }
    if index == 3u { return line.dash_pattern_0.w; }
    if index == 4u { return line.dash_pattern_1.x; }
    if index == 5u { return line.dash_pattern_1.y; }
    if index == 6u { return line.dash_pattern_1.z; }
    return line.dash_pattern_1.w;
}

struct LineVertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
    // (normal.x, normal.y, line_distance, cap_join)
    @location(2) line_data: vec4<f32>,
    @location(3) arrow_direction_z: f32,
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
    if vertex.line_data.w > 1.5 && line.arrow.x > 0.5 {
        let tangent = vec3<f32>(vertex.line_data.xy, vertex.arrow_direction_z);
        let next_position = position_world_to_clip(world_pos.xyz + tangent);
        // Homogeneous tangent: avoids dividing by a point across the near plane.
        let ndc_direction = next_position.xy * out.position.w - out.position.xy * next_position.w;
        let pixel_direction_delta = ndc_direction * vec2<f32>(line.arrow.z * 0.5, -line.arrow.w * 0.5);
        var pixel_direction = vec2<f32>(0.0);
        if length(pixel_direction_delta) > 1e-6 {
            pixel_direction = normalize(pixel_direction_delta);
        }
        let perpendicular = vec2<f32>(-pixel_direction.y, pixel_direction.x);
        let size = line.arrow.y * line.arrow_viewport.x;
        var pixel_offset = vec2<f32>(0.0, 0.0);
        if vertex.line_data.z > 0.5 && vertex.line_data.z < 1.5 {
            pixel_offset = -pixel_direction * size + perpendicular * (size * 0.55);
        } else if vertex.line_data.z > 1.5 {
            pixel_offset = -pixel_direction * size - perpendicular * (size * 0.55);
        }
        let ndc_offset = vec2<f32>(
            pixel_offset.x * 2.0 / max(line.arrow.z, 1.0),
            -pixel_offset.y * 2.0 / max(line.arrow.w, 1.0),
        );
        out.position = vec4<f32>(
            out.position.xy + ndc_offset * out.position.w,
            out.position.zw,
        );
    }
    out.color = vertex.color;
    out.line_normal = vertex.line_data.xy;
    out.line_distance = vertex.line_data.z;
    out.cap_join = vertex.line_data.w;
    return out;
}

@fragment
fn fragment(in: LineVaryings) -> @location(0) vec4<f32> {
    var alpha = in.color.a;
    let edge_dist = length(in.line_normal);
    let along = vec2<f32>(dpdx(in.line_distance), dpdy(in.line_distance));
    let across_x = dpdx(in.line_normal);
    let across_y = dpdy(in.line_normal);
    let half_width = length(along) / max(sqrt(dot(across_x, across_x) + dot(across_y, across_y)), 1e-6);

    // Solid lines carry a zero dash cycle.
    // Arrow triangles use cap_join = 2.0 and stay solid even on dashed routes.
    let dash_count = u32(line.animation.x);
    if dash_count > 0u && in.cap_join < 1.5 {
        var cycle = 0.0;
        for (var index = 0u; index < dash_count; index += 1u) {
            cycle += dash_length(index);
        }
        let shift = line.animation.y * line.animation.z;
        let phase = ((in.line_distance - shift) % cycle + cycle) % cycle;
        var remaining = phase;
        var segment = 0u;
        for (var index = 0u; index < dash_count; index += 1u) {
            let length = dash_length(index);
            if remaining < length {
                segment = index;
                break;
            }
            remaining -= length;
            segment = index + 1u;
        }
        if segment >= dash_count || segment % 2u == 1u {
            discard;
        }
        let dash_len = dash_length(segment);
        let distance_to_cap = min(remaining, dash_len - remaining);
        if line.params.z > 0.5 && in.cap_join < 0.5 && half_width > 1e-6 {
            let radius = min(half_width, dash_len * 0.5);
            let cap = vec2<f32>(max(radius - distance_to_cap, 0.0), edge_dist * half_width);
            let aa = min(radius, max(length(along) * 0.5, 1e-6));
            alpha *= 1.0 - smoothstep(radius - aa, radius, length(cap));
        } else {
            let edge_aa = max(length(along) * 0.5, 1e-6);
            alpha *= smoothstep(0.0, edge_aa, distance_to_cap);
        }
    }

    if in.cap_join > 1.5 {
        // Triangle geometry already bounds arrowheads; its normal channel
        // carries route tangent data rather than an SDF edge coordinate.
    } else if in.cap_join > 0.5 {
        // Round cap/join fan perimeter vertices sit on a circumscribed
        // polygon (|normal| slightly > 1); clip to the true circle.
        if edge_dist > 1.0 {
            discard;
        }
        alpha *= 1.0 - smoothstep(0.92, 1.0, edge_dist);
    } else {
        alpha *= 1.0 - smoothstep(0.95, 1.0, edge_dist);
    }

    return vec4<f32>(in.color.rgb, alpha);
}