// Shader-drawn construction grid on a georeferenced local plane.
//
// Placement and spacing rules come from rustial-engine's
// `ConstructionGridPlacement::shader_params`; keep this file in step with
// rustial-renderer-bevy's `construction_grid.wesl`.

struct Uniforms {
    view_proj:  mat4x4<f32>,
    fog_color:  vec4<f32>,
    eye_pos:    vec4<f32>,
    fog_params: vec4<f32>,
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

@group(0) @binding(0)
var<uniform> u: Uniforms;

@group(1) @binding(0)
var<uniform> grid: Grid;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let local = grid.center_unit_subdivisions.xy + corners[index] * grid.translation_extent.w;
    let world = grid.frame_x.xyz * local.x + grid.frame_y.xyz * local.y + grid.translation_extent.xyz;
    var out: VertexOutput;
    out.clip_position = u.view_proj * vec4<f32>(world, 1.0);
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
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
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
