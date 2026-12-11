// Instanced bar renderer: a single draw call for N camera-relative
// cuboid bars whose model matrix is derived from a per-instance
// vertex-attribute slab uploaded once per dirty frame.
//
// Per-instance layout (64 bytes, 4 × vec4<f32>):
//
//   @location(3)  footprint_r : vec4<f32>  // xyz = footprint in host scene frame, w = color.r
//   @location(4)  up_g        : vec4<f32>  // xyz = unit "up" axis,             w = color.g
//   @location(5)  along_b     : vec4<f32>  // xyz = unit "along" axis,          w = color.b
//   @location(6)  size_a      : vec4<f32>  // xyz = (width, depth, height),     w = color.a
//
// The vertex shader rebuilds an orthonormal basis from `up` and
// `along`, scales the unit-cube vertex by `size`, places the bar so
// that its base sits at `footprint_world` (the cube grows along
// +up), and forwards the colour to the fragment shader.

import bevy_pbr::render::view_transformations::position_world_to_clip;
struct Vertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,

    @location(3) footprint_r: vec4<f32>,
    @location(4) up_g:        vec4<f32>,
    @location(5) along_b:     vec4<f32>,
    @location(6) size_a:      vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if (len_sq < 1.0e-12) {
        return fallback;
    }
    return v * inverseSqrt(len_sq);
}

@vertex
fn vertex(in: Vertex) -> VertexOutput {
    // Reconstruct the orthonormal bar basis.  `up` is treated as
    // authoritative; `along` is re-orthogonalised against `up` so
    // sloppy caller input still yields a valid basis.  `forward` is
    // the right-handed cross product, ensuring correct normals.
    let up = safe_normalize(in.up_g.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let along_raw = in.along_b.xyz - up * dot(in.along_b.xyz, up);
    let along = safe_normalize(along_raw, vec3<f32>(1.0, 0.0, 0.0));
    let forward = normalize(cross(up, along));

    let size = in.size_a.xyz;

    // Cuboid mesh vertices live in the unit cube `[-0.5, 0.5]^3`.
    // We translate by `+0.5` along Z so the bar's base sits at the
    // footprint and the bar grows in the `+up` direction.
    let local = in.position;
    let offset =
        along  * (local.x * size.x) +
        forward * (local.y * size.y) +
        up      * ((local.z + 0.5) * size.z);

    let world_position = in.footprint_r.xyz + offset;

    // Normals are baked along the unit-cube axes; rotate them through
    // the same basis so lighting matches the bar's actual orientation.
    let world_normal = normalize(
        along  * in.normal.x +
        forward * in.normal.y +
        up      * in.normal.z,
    );

    let color = vec4<f32>(in.footprint_r.w, in.up_g.w, in.along_b.w, in.size_a.w);

    var out: VertexOutput;
    out.clip_position = position_world_to_clip(world_position);
    out.world_position = world_position;
    out.world_normal = world_normal;
    out.color = color;
    return out;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    // Single directional headlight + fixed ambient.  The bars overlay
    // is intentionally cheap to shade -- richer per-fragment lighting
    // would require pulling in the full PBR view bind group, which
    // doubles render-graph cost for negligible visual gain on what
    // are typically pure-colour debug / data overlays.
    let light_dir = normalize(vec3<f32>(0.4, 0.3, 0.85));
    let ndotl = max(dot(in.world_normal, light_dir), 0.0);
    let ambient = 0.35;
    let intensity = ambient + (1.0 - ambient) * ndotl;
    return vec4<f32>(in.color.xyz * intensity, in.color.w);
}
