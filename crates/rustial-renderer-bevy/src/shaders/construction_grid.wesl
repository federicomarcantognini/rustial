// ---------------------------------------------------------------------------
// Shader-drawn construction grid on a georeferenced local plane.
//
// Placement and spacing rules come from rustial-engine's
// `ConstructionGridPlacement::shader_params`; keep this file in step with
// rustial-renderer-wgpu's `construction_grid.wgsl`.
// ---------------------------------------------------------------------------

import bevy_pbr::render::{
    forward_io::Vertex,
    view_transformations::position_world_to_clip,
};

struct Grid {
    frame_x: vec4<f32>,
    frame_y: vec4<f32>,
    frame_z: vec4<f32>,
    translation_extent: vec4<f32>,
    center_unit_subdivisions: vec4<f32>,
    eye_min_spacing: vec4<f32>,
    style: vec4<f32>,
    minor: vec4<f32>,
    major: vec4<f32>,
    axis_x: vec4<f32>,
    axis_y: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0)
var<uniform> grid: Grid;

struct GridVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) local: vec2<f32>,
};

// The mesh is a unit quad; the uniform places it under the eye each frame.
@vertex
fn vertex(vertex: Vertex) -> GridVertexOutput {
    let local = grid.center_unit_subdivisions.xy + vertex.position.xy * grid.translation_extent.w;
    let world = grid.frame_x.xyz * local.x + grid.frame_y.xyz * local.y + grid.translation_extent.xyz;
    var out: GridVertexOutput;
    out.position = position_world_to_clip(world);
    out.local = local;
    return out;
}

fn line_coverage(coord: vec2<f32>, spacing: f32, deriv: vec2<f32>, half_width: f32) -> f32 {
    let dist = abs(fract(coord / spacing + 0.5) - 0.5) * spacing;
    let cov = clamp(vec2<f32>(half_width + 0.5) - dist / deriv, vec2<f32>(0.0), vec2<f32>(1.0));
    return max(cov.x, cov.y);
}

fn over(src_color: vec4<f32>, coverage: f32, dst: vec4<f32>) -> vec4<f32> {
    let a = src_color.a * coverage;
    return vec4<f32>(src_color.rgb * a, a) + dst * (1.0 - a);
}

@fragment
fn fragment(in: GridVertexOutput) -> @location(0) vec4<f32> {
    let deriv = max(fwidth(in.local), vec2<f32>(1e-12));
    let pixel_ratio = grid.style.z;
    let mpp = max(deriv.x, deriv.y) * pixel_ratio;
    let unit = grid.center_unit_subdivisions.z;
    let subdivisions = grid.center_unit_subdivisions.w;
    let min_px = grid.eye_min_spacing.w;
    let half_width = 0.5 * grid.style.x * pixel_ratio;

    let level0 = max(0.0, ceil(log(min_px * mpp / unit) / log(subdivisions)));
    var acc = vec4<f32>(0.0);
    var finer_weight = 0.0;
    for (var i = 0; i < 3; i = i + 1) {
        let spacing = unit * pow(subdivisions, level0 + f32(i));
        let weight = clamp((spacing / mpp - min_px) / min_px, 0.0, 1.0);
        let color = mix(grid.minor, grid.major, finer_weight);
        acc = over(color, weight * line_coverage(in.local, spacing, deriv, half_width), acc);
        finer_weight = weight;
    }
    let axis = clamp(vec2<f32>(half_width + 0.5) - abs(in.local.yx) / deriv.yx, vec2<f32>(0.0), vec2<f32>(1.0));
    acc = over(grid.axis_x, axis.x, acc);
    acc = over(grid.axis_y, axis.y, acc);

    if grid.style.y > 0.5 {
        let to_eye = grid.eye_min_spacing.xyz - vec3<f32>(in.local, 0.0);
        let grazing = abs(grid.eye_min_spacing.z) / max(length(to_eye), 1e-6);
        let extent = grid.translation_extent.w;
        let radial = length(in.local - grid.center_unit_subdivisions.xy);
        acc = acc * smoothstep(0.0, 0.1, grazing) * (1.0 - smoothstep(0.6 * extent, extent, radial));
    }

    let alpha = acc.a * grid.style.w;
    if alpha < 0.002 {
        discard;
    }
    return vec4<f32>(acc.rgb / acc.a, alpha);
}
