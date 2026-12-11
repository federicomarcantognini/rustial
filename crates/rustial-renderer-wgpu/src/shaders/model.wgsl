struct Uniforms {
    view_proj: mat4x4<f32>,
    fog_color: vec4<f32>,
    eye_pos: vec4<f32>,
    fog_params: vec4<f32>,
    hillshade_highlight: vec4<f32>,
    hillshade_shadow: vec4<f32>,
    hillshade_accent: vec4<f32>,
    hillshade_light: vec4<f32>,
    ambient_color: vec4<f32>,
    directional_dir: vec4<f32>,
    directional_color: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

struct ModelTransform {
    transform: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
};

@group(1) @binding(0)
var<uniform> model: ModelTransform;

struct ShadowParams {
    light_matrix_0: mat4x4<f32>,
    light_matrix_1: mat4x4<f32>,
    shadow_config: vec4<f32>,
    shadow_dir: vec4<f32>,
};

@group(2) @binding(0)
var<uniform> shadow_params: ShadowParams;
@group(2) @binding(1)
var shadow_map_0: texture_depth_2d;
@group(2) @binding(2)
var shadow_map_1: texture_depth_2d;
@group(2) @binding(3)
var shadow_sampler: sampler_comparison;

struct MaterialUniforms {
    base_color_factor: vec4<f32>,
    emissive_factor: vec4<f32>,
    ambient_factor: vec4<f32>,
    specular_factor: vec4<f32>,
    surface: vec4<f32>,
    flags: vec4<u32>,
};

@group(3) @binding(0)
var<uniform> mat_u: MaterialUniforms;
@group(3) @binding(1)
var base_color_tex: texture_2d<f32>;
@group(3) @binding(2)
var normal_tex: texture_2d<f32>;
@group(3) @binding(3)
var metallic_roughness_tex: texture_2d<f32>;
@group(3) @binding(4)
var occlusion_tex: texture_2d<f32>;
@group(3) @binding(5)
var emissive_tex: texture_2d<f32>;
@group(3) @binding(6)
var ambient_tex: texture_2d<f32>;
@group(3) @binding(7)
var specular_tex: texture_2d<f32>;
@group(3) @binding(8)
var shininess_tex: texture_2d<f32>;
@group(3) @binding(9)
var opacity_tex: texture_2d<f32>;
@group(3) @binding(10)
var material_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) base_color_uv: vec2<f32>,
    @location(4) normal_uv: vec2<f32>,
    @location(5) metallic_roughness_uv: vec2<f32>,
    @location(6) occlusion_uv: vec2<f32>,
    @location(7) emissive_uv: vec2<f32>,
    @location(8) ambient_uv: vec2<f32>,
    @location(9) specular_uv: vec2<f32>,
    @location(10) shininess_uv: vec2<f32>,
    @location(11) opacity_uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) base_color_uv: vec2<f32>,
    @location(4) normal_uv: vec2<f32>,
    @location(5) metallic_roughness_uv: vec2<f32>,
    @location(6) occlusion_uv: vec2<f32>,
    @location(7) emissive_uv: vec2<f32>,
    @location(8) ambient_uv: vec2<f32>,
    @location(9) specular_uv: vec2<f32>,
    @location(10) shininess_uv: vec2<f32>,
    @location(11) opacity_uv: vec2<f32>,
};

struct FragmentInput {
    @builtin(front_facing) front_facing: bool,
    @location(0) world_normal: vec3<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) base_color_uv: vec2<f32>,
    @location(4) normal_uv: vec2<f32>,
    @location(5) metallic_roughness_uv: vec2<f32>,
    @location(6) occlusion_uv: vec2<f32>,
    @location(7) emissive_uv: vec2<f32>,
    @location(8) ambient_uv: vec2<f32>,
    @location(9) specular_uv: vec2<f32>,
    @location(10) shininess_uv: vec2<f32>,
    @location(11) opacity_uv: vec2<f32>,
};

const PI: f32 = 3.14159265359;
const F0_DIELECTRIC: f32 = 0.04;
const MIN_ROUGHNESS: f32 = 0.045;

fn srgb_channel_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_channel_to_linear(c.x),
        srgb_channel_to_linear(c.y),
        srgb_channel_to_linear(c.z)
    );
}

fn shadow_coords(light_matrix: mat4x4<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let light_clip = light_matrix * vec4<f32>(world_pos, 1.0);
    let ndc = light_clip.xyz / light_clip.w;
    return vec3<f32>(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5, ndc.z);
}

fn compute_shadow(world_pos: vec3<f32>, normal: vec3<f32>) -> f32 {
    if shadow_params.shadow_dir.w < 0.5 || shadow_params.shadow_config.x < 0.001 {
        return 0.0;
    }
    let normal_offset_scale = shadow_params.shadow_config.z;
    let sun_dir = normalize(shadow_params.shadow_dir.xyz);
    let ndotl = max(dot(normal, sun_dir), 0.0);
    let offset_pos = world_pos + normal * normal_offset_scale * (1.0 - ndotl);
    let coords0 = shadow_coords(shadow_params.light_matrix_0, offset_pos);
    if coords0.x >= 0.0 && coords0.x <= 1.0 && coords0.y >= 0.0 && coords0.y <= 1.0
        && coords0.z >= 0.0 && coords0.z <= 1.0 {
        return (1.0 - textureSampleCompare(
            shadow_map_0, shadow_sampler, coords0.xy, coords0.z
        )) * shadow_params.shadow_config.x;
    }
    let coords1 = shadow_coords(shadow_params.light_matrix_1, offset_pos);
    if coords1.x >= 0.0 && coords1.x <= 1.0 && coords1.y >= 0.0 && coords1.y <= 1.0
        && coords1.z >= 0.0 && coords1.z <= 1.0 {
        let edge = max(max(abs(coords1.x * 2.0 - 1.0), abs(coords1.y * 2.0 - 1.0)), 0.0);
        let fade = smoothstep(0.75, 1.0, edge);
        return (1.0 - textureSampleCompare(
            shadow_map_1, shadow_sampler, coords1.xy, coords1.z
        )) * shadow_params.shadow_config.x * (1.0 - fade);
    }
    return 0.0;
}

fn d_ggx(ndoth: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

fn v_ggx(ndotl: f32, ndotv: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2)
        + ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    if denom > 0.0 {
        return 0.5 / denom;
    }
    return 0.0;
}

fn f_schlick(f0: vec3<f32>, vdoth: f32) -> vec3<f32> {
    return f0 + (1.0 - f0) * pow(1.0 - vdoth, 5.0);
}

fn cotangent_frame(n: vec3<f32>, p: vec3<f32>, uv: vec2<f32>) -> mat3x3<f32> {
    let dp1 = dpdx(p);
    let dp2 = dpdy(p);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let dp2_perp = cross(dp2, n);
    let dp1_perp = cross(n, dp1);
    let t = dp2_perp * duv1.x + dp1_perp * duv2.x;
    let b = dp2_perp * duv1.y + dp1_perp * duv2.y;
    let inv_max = inverseSqrt(max(dot(t, t), dot(b, b)));
    return mat3x3<f32>(t * inv_max, b * inv_max, n);
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world_pos = model.transform * vec4<f32>(in.position, 1.0);
    out.clip_position = u.view_proj * world_pos;
    out.world_normal = normalize((model.normal_matrix * vec4<f32>(in.normal, 0.0)).xyz);
    out.world_pos = world_pos.xyz;
    out.color = in.color;
    out.base_color_uv = in.base_color_uv;
    out.normal_uv = in.normal_uv;
    out.metallic_roughness_uv = in.metallic_roughness_uv;
    out.occlusion_uv = in.occlusion_uv;
    out.emissive_uv = in.emissive_uv;
    out.ambient_uv = in.ambient_uv;
    out.specular_uv = in.specular_uv;
    out.shininess_uv = in.shininess_uv;
    out.opacity_uv = in.opacity_uv;
    return out;
}

@fragment
fn fs_main(in: FragmentInput) -> @location(0) vec4<f32> {
    let flags = mat_u.flags.x;
    var base_color = mat_u.base_color_factor * in.color;
    if (flags & 1u) != 0u {
        let sample = textureSample(base_color_tex, material_sampler, in.base_color_uv);
        base_color *= vec4<f32>(srgb_to_linear(sample.rgb), sample.a);
    }
    if (flags & 256u) != 0u {
        let sample = textureSample(opacity_tex, material_sampler, in.opacity_uv);
        base_color.a *= sample.a;
    }
    if (flags & 512u) != 0u && base_color.a < mat_u.surface.z {
        discard;
    }

    var metallic = mat_u.surface.x;
    var roughness = mat_u.surface.y;
    if (flags & 4u) != 0u {
        let sample = textureSample(
            metallic_roughness_tex, material_sampler, in.metallic_roughness_uv
        );
        roughness *= sample.g;
        metallic *= sample.b;
    }
    if (flags & 128u) != 0u {
        let shininess = textureSample(
            shininess_tex, material_sampler, in.shininess_uv
        ).r * 256.0;
        roughness = sqrt(2.0 / (shininess + 2.0));
    } else if mat_u.surface.w >= 0.0 {
        roughness = sqrt(2.0 / (mat_u.surface.w + 2.0));
    }
    metallic = clamp(metallic, 0.0, 1.0);
    roughness = clamp(roughness, MIN_ROUGHNESS, 1.0);
    let alpha_roughness = roughness * roughness;

    var n = normalize(in.world_normal);
    if (flags & 2048u) != 0u && !in.front_facing {
        n = -n;
    }
    if (flags & 2u) != 0u {
        let map_n = textureSample(
            normal_tex, material_sampler, in.normal_uv
        ).xyz * 2.0 - 1.0;
        n = normalize(cotangent_frame(n, in.world_pos, in.normal_uv) * map_n);
    }

    let v = normalize(u.eye_pos.xyz - in.world_pos);
    let l = normalize(u.directional_dir.xyz);
    let h = normalize(v + l);
    let ndotl = max(dot(n, l), 0.0);
    let ndotv = max(dot(n, v), 0.001);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);
    var f0 = mix(vec3<f32>(F0_DIELECTRIC), base_color.rgb, metallic);
    var specular_color = mat_u.specular_factor.rgb;
    if (flags & 64u) != 0u {
        specular_color *= srgb_to_linear(textureSample(
            specular_tex, material_sampler, in.specular_uv
        ).rgb);
    }
    if length(specular_color) > 0.0 {
        f0 = mix(f0, specular_color, 1.0 - metallic);
    }
    let diffuse_color = base_color.rgb * (1.0 - F0_DIELECTRIC) * (1.0 - metallic);
    let distribution = d_ggx(ndoth, alpha_roughness);
    let visibility = v_ggx(ndotl, ndotv, alpha_roughness);
    let fresnel = f_schlick(f0, vdoth);
    let direct = ((1.0 - fresnel) * diffuse_color / PI + fresnel * distribution * visibility)
        * u.directional_color.rgb * ndotl * (1.0 - compute_shadow(in.world_pos, n));

    var ambient = u.ambient_color.rgb;
    if length(mat_u.ambient_factor.rgb) > 0.0 {
        ambient += mat_u.ambient_factor.rgb;
    }
    if (flags & 32u) != 0u {
        ambient += srgb_to_linear(textureSample(
            ambient_tex, material_sampler, in.ambient_uv
        ).rgb);
    }
    var ao = 1.0;
    if (flags & 8u) != 0u {
        ao = textureSample(occlusion_tex, material_sampler, in.occlusion_uv).r;
    }
    var emissive = mat_u.emissive_factor.rgb * mat_u.emissive_factor.w;
    if (flags & 16u) != 0u {
        emissive *= srgb_to_linear(textureSample(
            emissive_tex, material_sampler, in.emissive_uv
        ).rgb);
    }
    let lit = clamp(direct + diffuse_color * ambient * ao + emissive, vec3<f32>(0.0), vec3<f32>(1.0));
    let final_rgb = mix(base_color.rgb, lit, u.ambient_color.w);

    let dx = in.world_pos.x - u.eye_pos.x;
    let dy = in.world_pos.y - u.eye_pos.y;
    let ground_dist = sqrt(dx * dx + dy * dy);
    let fog_t = clamp(
        (ground_dist - u.fog_params.x) / max(u.fog_params.y - u.fog_params.x, 0.001),
        0.0,
        1.0
    ) * u.fog_params.z;
    let output_alpha = select(select(1.0, base_color.a, (flags & 1024u) != 0u), 1.0, (flags & 512u) != 0u);
    return vec4<f32>(mix(final_rgb, u.fog_color.rgb, fog_t), output_alpha);
}
