// Dedicated line shader with dash-pattern, line-cap/join SDF AA, and fog.
//
// Line caps and joins are generated as tessellation geometry by the engine.
// Round cap/join fan vertices are placed at a circumscribed radius with
// normals slightly > 1.0.  The shader clips at SDF distance = 1.0 to
// produce pixel-perfect circular edges regardless of polygon segment count.
//
// The shader handles:
//   - dash-pattern evaluation using per-vertex centreline distance
//   - round-cap antialiasing at dash boundaries when cap_round = 1.0
//   - SDF circle AA for round cap/join fan geometry (cap_join flag)
//   - linear edge AA for ribbon body geometry
//   - horizon fog blending

// Leading fields of the frame-global `ViewProjUniform`; the remaining
// fields of that buffer are not needed here.
struct Uniforms {
    view_proj:   mat4x4<f32>,
    fog_color:   vec4<f32>,
    eye_pos:     vec4<f32>,
    fog_params:  vec4<f32>,   // (start, end, density, 0)
};

// Per-batch line style (group 1). It used to be read as a fifth field of
// the frame-global uniform, which actually aliased `hillshade_highlight`
// and turned every solid line into a 1 m dash / 1 m gap stipple.
//   params.x = dash_length   (world-space meters)
//   params.y = gap_length    (world-space meters)
//   params.z = cap_round (1.0 = round, 0.0 = butt)
//   params.w = 0 (reserved)
struct LineStyle {
    params: vec4<f32>,
    dash_pattern_0: vec4<f32>,
    dash_pattern_1: vec4<f32>,
    // (entry_count, flow_speed_mps, animation_time_seconds, 0)
    animation: vec4<f32>,
    // (billboard_enabled, logical_size_px, physical_viewport_width, physical_viewport_height)
    arrow: vec4<f32>,
    // x = physical pixels per logical pixel
    arrow_viewport: vec4<f32>,
};

struct LineVertexInput {
    @location(0) position:      vec3<f32>,
    @location(1) color:         vec4<f32>,
    @location(2) line_normal:   vec2<f32>,
    @location(3) line_distance: f32,
    @location(4) cap_join:      f32,
    @location(5) arrow_direction_z: f32,
};

struct LineVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color:         vec4<f32>,
    @location(1) world_pos:     vec3<f32>,
    @location(2) line_distance: f32,
    @location(3) line_normal:   vec2<f32>,
    @location(4) cap_join:      f32,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

@group(1) @binding(0)
var<uniform> style: LineStyle;

fn dash_length(index: u32) -> f32 {
    if index == 0u { return style.dash_pattern_0.x; }
    if index == 1u { return style.dash_pattern_0.y; }
    if index == 2u { return style.dash_pattern_0.z; }
    if index == 3u { return style.dash_pattern_0.w; }
    if index == 4u { return style.dash_pattern_1.x; }
    if index == 5u { return style.dash_pattern_1.y; }
    if index == 6u { return style.dash_pattern_1.z; }
    return style.dash_pattern_1.w;
}

@vertex
fn vs_main(in: LineVertexInput) -> LineVertexOutput {
    var out: LineVertexOutput;
    out.clip_position = u.view_proj * vec4<f32>(in.position, 1.0);
    if in.cap_join > 1.5 && style.arrow.x > 0.5 {
        let tangent = vec3<f32>(in.line_normal, in.arrow_direction_z);
        let next_clip = u.view_proj * vec4<f32>(in.position + tangent, 1.0);
        let ndc_direction = next_clip.xy * out.clip_position.w - out.clip_position.xy * next_clip.w;
        let pixel_direction_delta = ndc_direction * vec2<f32>(style.arrow.z * 0.5, -style.arrow.w * 0.5);
        var pixel_direction = vec2<f32>(0.0);
        if length(pixel_direction_delta) > 1e-6 {
            pixel_direction = normalize(pixel_direction_delta);
        }
        let perpendicular = vec2<f32>(-pixel_direction.y, pixel_direction.x);
        let size = style.arrow.y * style.arrow_viewport.x;
        var pixel_offset = vec2<f32>(0.0, 0.0);
        if in.line_distance > 0.5 && in.line_distance < 1.5 {
            pixel_offset = -pixel_direction * size + perpendicular * (size * 0.55);
        } else if in.line_distance > 1.5 {
            pixel_offset = -pixel_direction * size - perpendicular * (size * 0.55);
        }
        let ndc_offset = vec2<f32>(
            pixel_offset.x * 2.0 / max(style.arrow.z, 1.0),
            -pixel_offset.y * 2.0 / max(style.arrow.w, 1.0),
        );
        out.clip_position = vec4<f32>(
            out.clip_position.xy + ndc_offset * out.clip_position.w,
            out.clip_position.zw,
        );
    }
    out.color = in.color;
    out.world_pos = in.position;
    out.line_distance = in.line_distance;
    out.line_normal = in.line_normal;
    out.cap_join = in.cap_join;
    return out;
}

@fragment
fn fs_main(in: LineVertexOutput) -> @location(0) vec4<f32> {
    // --- Dash pattern ---
    var alpha = in.color.a;
    let edge_dist = length(in.line_normal);
    let along = vec2<f32>(dpdx(in.line_distance), dpdy(in.line_distance));
    let across_x = dpdx(in.line_normal);
    let across_y = dpdy(in.line_normal);
    let half_width = length(along) / max(sqrt(dot(across_x, across_x) + dot(across_y, across_y)), 1e-6);

    // Apply the repeating, alternating dash/gap pattern.
    // Arrow triangles use cap_join = 2.0 and stay solid even on dashed routes.
    let dash_count = u32(style.animation.x);
    if dash_count > 0u && in.cap_join < 1.5 {
        var cycle = 0.0;
        for (var index = 0u; index < dash_count; index += 1u) {
            cycle += dash_length(index);
        }
        let shift = style.animation.y * style.animation.z;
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
        if style.params.z > 0.5 && in.cap_join < 0.5 && half_width > 1e-6 {
            let radius = min(half_width, dash_len * 0.5);
            let cap = vec2<f32>(max(radius - distance_to_cap, 0.0), edge_dist * half_width);
            let aa = min(radius, max(length(along) * 0.5, 1e-6));
            alpha *= 1.0 - smoothstep(radius - aa, radius, length(cap));
        } else {
            let edge_aa = max(length(along) * 0.5, 1e-6);
            alpha *= smoothstep(0.0, edge_aa, distance_to_cap);
        }
    }

    // --- Edge antialiasing ---
    if in.cap_join > 1.5 {
        // Arrow geometry is already bounded by its triangle.
    } else if in.cap_join > 0.5 && in.cap_join < 1.5 {
        // SDF circle AA for round cap/join regions.
        // Fan perimeter vertices have normals with magnitude slightly > 1.0
        // (circumscribed polygon).  The SDF distance = length(normal) traces
        // a perfect circle at magnitude 1.0.  Discard fragments outside the
        // circle and apply smooth AA at the boundary.
        if edge_dist > 1.0 {
            discard;
        }
        let sdf_aa = 1.0 - smoothstep(0.92, 1.0, edge_dist);
        alpha *= sdf_aa;
    } else {
        // Linear edge AA for ribbon body.
        // The normal magnitude approaches 0 at the centreline and 1.0 at the
        // ribbon edge.  Use it for a smooth alpha falloff.
        let ribbon_aa = 1.0 - smoothstep(0.95, 1.0, edge_dist);
        alpha *= ribbon_aa;
    }

    // --- Horizon fog (same as vector.wgsl) ---
    let dx = in.world_pos.x - u.eye_pos.x;
    let dy = in.world_pos.y - u.eye_pos.y;
    let ground_dist = sqrt(dx * dx + dy * dy);
    let fog_start = u.fog_params.x;
    let fog_end   = u.fog_params.y;
    let density   = u.fog_params.z;
    let fog_t = clamp(
        (ground_dist - fog_start) / max(fog_end - fog_start, 0.001),
        0.0, 1.0,
    ) * density;
    let fog_mix = fog_t * 0.7;

    let blended_rgb = mix(in.color.rgb, u.fog_color.rgb, fog_mix);
    return vec4<f32>(blended_rgb, alpha * (1.0 - fog_mix));
}
