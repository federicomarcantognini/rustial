// ---------------------------------------------------------------------------
// PBR metallic-roughness model shader
//
// Cook-Torrance specular BRDF with:
//   - GGX (Trowbridge-Reitz) NDF
//   - Smith-Joint GGX visibility (Filament approach)
//   - Schlick Fresnel approximation
//   - Lambertian diffuse
//   - Screen-space cotangent frame for normal mapping (no tangent attribute)
//   - Cascaded shadow maps (2 cascades, hardware PCF)
//   - Horizon fog
// ---------------------------------------------------------------------------

// -- Bind group 0: frame-global uniforms ------------------------------------

struct Uniforms {
    view_proj:           mat4x4<f32>,
    fog_color:           vec4<f32>,
    eye_pos:             vec4<f32>,
    fog_params:          vec4<f32>,   // (start, end, density, 0)
    hillshade_highlight: vec4<f32>,
    hillshade_shadow:    vec4<f32>,
    hillshade_accent:    vec4<f32>,
    hillshade_light:     vec4<f32>,
    ambient_color:       vec4<f32>,   // (r, g, b, lighting_enabled)
    directional_dir:     vec4<f32>,   // (x, y, z, 0) — toward light
    directional_color:   vec4<f32>,   // (r, g, b, 0)
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

// -- Bind group 1: per-instance model transform -----------------------------

@group(1) @binding(0)
var<uniform> model_transform: mat4x4<f32>;

// -- Bind group 2: shadow maps ----------------------------------------------

struct ShadowParams {
    light_matrix_0: mat4x4<f32>,
    light_matrix_1: mat4x4<f32>,
    shadow_config:  vec4<f32>,   // [intensity, texel_size, normal_offset, cascade_split]
    shadow_dir:     vec4<f32>,   // [dir.x, dir.y, dir.z, shadow_enabled]
};

@group(2) @binding(0)
var<uniform> shadow_params: ShadowParams;

@group(2) @binding(1)
var shadow_map_0: texture_depth_2d;

@group(2) @binding(2)
var shadow_map_1: texture_depth_2d;

@group(2) @binding(3)
var shadow_sampler: sampler_comparison;

// -- Bind group 3: PBR material ---------------------------------------------

struct MaterialUniforms {
    base_color_factor:  vec4<f32>,   // linear RGBA
    emissive_factor:    vec4<f32>,   // (r, g, b, emissive_strength)
    metallic_factor:    f32,
    roughness_factor:   f32,
    alpha_cutoff:       f32,
    flags:              u32,         // bit 0: has_base_color_tex
                                     // bit 1: has_normal_tex
                                     // bit 2: has_metallic_roughness_tex
                                     // bit 3: has_occlusion_tex
                                     // bit 4: has_emissive_tex
                                     // bit 5: alpha_mask mode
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
var material_sampler: sampler;

// -- Vertex I/O -------------------------------------------------------------

struct ModelVertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct ModelVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) tex_coord: vec2<f32>,
    @location(2) world_pos: vec3<f32>,
};

// -- Constants ---------------------------------------------------------------

const PI: f32 = 3.14159265359;
const F0_DIELECTRIC: f32 = 0.04;           // default reflectance for non-metals
const MIN_ROUGHNESS: f32 = 0.045;          // avoid div-by-zero in GGX

// -- sRGB conversion ---------------------------------------------------------

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(c, vec3<f32>(2.2));
}

// -- Shadow sampling (unchanged from previous shader) -----------------------

fn shadow_coords(light_matrix: mat4x4<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let light_clip = light_matrix * vec4<f32>(world_pos, 1.0);
    let ndc = light_clip.xyz / light_clip.w;
    return vec3<f32>(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5, ndc.z);
}

fn compute_shadow(world_pos: vec3<f32>, normal: vec3<f32>) -> f32 {
    let shadow_enabled = shadow_params.shadow_dir.w;
    if shadow_enabled < 0.5 {
        return 0.0;
    }

    let intensity = shadow_params.shadow_config.x;
    if intensity < 0.001 {
        return 0.0;
    }

    let normal_offset_scale = shadow_params.shadow_config.z;
    let sun_dir = normalize(shadow_params.shadow_dir.xyz);
    let ndotl = max(dot(normal, sun_dir), 0.0);
    let offset_scale = normal_offset_scale * (1.0 - ndotl);
    let offset_pos = world_pos + normal * offset_scale;

    let coords0 = shadow_coords(shadow_params.light_matrix_0, offset_pos);
    if coords0.x >= 0.0 && coords0.x <= 1.0 && coords0.y >= 0.0 && coords0.y <= 1.0
        && coords0.z >= 0.0 && coords0.z <= 1.0 {
        let shadow = textureSampleCompare(shadow_map_0, shadow_sampler, coords0.xy, coords0.z);
        return (1.0 - shadow) * intensity;
    }

    let coords1 = shadow_coords(shadow_params.light_matrix_1, offset_pos);
    if coords1.x >= 0.0 && coords1.x <= 1.0 && coords1.y >= 0.0 && coords1.y <= 1.0
        && coords1.z >= 0.0 && coords1.z <= 1.0 {
        let edge = max(
            max(abs(coords1.x * 2.0 - 1.0), abs(coords1.y * 2.0 - 1.0)),
            0.0
        );
        let fade = smoothstep(0.75, 1.0, edge);
        let shadow = textureSampleCompare(shadow_map_1, shadow_sampler, coords1.xy, coords1.z);
        return (1.0 - shadow) * intensity * (1.0 - fade);
    }

    return 0.0;
}

// ---------------------------------------------------------------------------
// PBR BRDF functions
// ---------------------------------------------------------------------------

/// GGX normal distribution function.
fn D_GGX(NdotH: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

/// Smith-Joint GGX visibility function (Filament fast approximation).
fn V_GGX(NdotL: f32, NdotV: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let ggx_v = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2);
    let ggx_l = NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
    let denom = ggx_v + ggx_l;
    if denom > 0.0 {
        return 0.5 / denom;
    }
    return 0.0;
}

/// Schlick Fresnel approximation.
fn F_Schlick(f0: vec3<f32>, VdotH: f32) -> vec3<f32> {
    return f0 + (1.0 - f0) * pow(1.0 - VdotH, 5.0);
}

// ---------------------------------------------------------------------------
// Screen-space cotangent frame for normal mapping
//
// Matches Mapbox GL JS cotangentFrame() — no tangent vertex attribute needed.
// ---------------------------------------------------------------------------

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

fn perturb_normal(n: vec3<f32>, world_pos: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let tbn = cotangent_frame(n, world_pos, uv);
    var map_n = textureSample(normal_tex, material_sampler, uv).xyz * 2.0 - 1.0;
    return normalize(tbn * map_n);
}

// ---------------------------------------------------------------------------
// Vertex shader
// ---------------------------------------------------------------------------

@vertex
fn vs_main(in: ModelVertexInput) -> ModelVertexOutput {
    var out: ModelVertexOutput;
    let world_pos = model_transform * vec4<f32>(in.position, 1.0);
    out.clip_position = u.view_proj * world_pos;
    out.world_normal = (model_transform * vec4<f32>(in.normal, 0.0)).xyz;
    out.tex_coord = in.uv;
    out.world_pos = world_pos.xyz;
    return out;
}

// ---------------------------------------------------------------------------
// Fragment shader
// ---------------------------------------------------------------------------

@fragment
fn fs_main(in: ModelVertexOutput) -> @location(0) vec4<f32> {
    let flags = mat_u.flags;
    let has_base_color_tex      = (flags & 1u) != 0u;
    let has_normal_tex          = (flags & 2u) != 0u;
    let has_metallic_rough_tex  = (flags & 4u) != 0u;
    let has_occlusion_tex       = (flags & 8u) != 0u;
    let has_emissive_tex        = (flags & 16u) != 0u;
    let alpha_mask              = (flags & 32u) != 0u;

    // -- Base colour ---------------------------------------------------------
    var base_color = mat_u.base_color_factor;
    if has_base_color_tex {
        let tex_color = textureSample(base_color_tex, material_sampler, in.tex_coord);
        base_color = vec4<f32>(srgb_to_linear(tex_color.rgb), tex_color.a) * base_color;
    }

    // -- Alpha masking -------------------------------------------------------
    if alpha_mask {
        if base_color.a < mat_u.alpha_cutoff {
            discard;
        }
    }

    // -- Metallic / roughness ------------------------------------------------
    var metallic = mat_u.metallic_factor;
    var perceptual_roughness = mat_u.roughness_factor;
    if has_metallic_rough_tex {
        let mr = textureSample(metallic_roughness_tex, material_sampler, in.tex_coord);
        perceptual_roughness *= mr.g;
        metallic *= mr.b;
    }
    metallic = clamp(metallic, 0.0, 1.0);
    perceptual_roughness = clamp(perceptual_roughness, MIN_ROUGHNESS, 1.0);
    let alpha_roughness = perceptual_roughness * perceptual_roughness;

    // -- Normal --------------------------------------------------------------
    var n = normalize(in.world_normal);
    if has_normal_tex {
        n = perturb_normal(n, in.world_pos, in.tex_coord);
    }

    // -- View / light vectors ------------------------------------------------
    let v = normalize(u.eye_pos.xyz - in.world_pos);
    let l = normalize(u.directional_dir.xyz);
    let h = normalize(v + l);

    let NdotL = max(dot(n, l), 0.0);
    let NdotV = max(dot(n, v), 0.001);
    let NdotH = max(dot(n, h), 0.0);
    let VdotH = max(dot(v, h), 0.0);

    // -- Derived material properties -----------------------------------------
    let f0 = mix(vec3<f32>(F0_DIELECTRIC), base_color.rgb, metallic);
    let diffuse_color = base_color.rgb * (1.0 - F0_DIELECTRIC) * (1.0 - metallic);

    // -- Cook-Torrance BRDF --------------------------------------------------
    let D = D_GGX(NdotH, alpha_roughness);
    let Vis = V_GGX(NdotL, NdotV, alpha_roughness);
    let F = F_Schlick(f0, VdotH);

    let specular = F * D * Vis;
    let diffuse = (1.0 - F) * diffuse_color / PI;

    let lighting_on = u.ambient_color.w;
    let light_color = u.directional_color.rgb;
    let ambient = u.ambient_color.rgb;

    // -- Shadow attenuation --------------------------------------------------
    let shadow = compute_shadow(in.world_pos, n);
    let shadow_factor = 1.0 - shadow;

    // -- Direct illumination -------------------------------------------------
    let direct = (diffuse + specular) * light_color * NdotL * shadow_factor;

    // -- Indirect / ambient --------------------------------------------------
    let indirect = diffuse_color * ambient;

    // -- Occlusion -----------------------------------------------------------
    var ao = 1.0;
    if has_occlusion_tex {
        ao = textureSample(occlusion_tex, material_sampler, in.tex_coord).r;
    }

    // -- Emissive ------------------------------------------------------------
    var emissive = mat_u.emissive_factor.rgb * mat_u.emissive_factor.w;
    if has_emissive_tex {
        emissive *= srgb_to_linear(textureSample(emissive_tex, material_sampler, in.tex_coord).rgb);
    }

    // -- Combine -------------------------------------------------------------
    let lit = (direct + indirect * ao) + emissive;
    let clamped = clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0));

    // Flat mode: use base colour without shading.
    let final_rgb = mix(base_color.rgb, clamped, lighting_on);

    // -- Horizon fog ---------------------------------------------------------
    let dx = in.world_pos.x - u.eye_pos.x;
    let dy = in.world_pos.y - u.eye_pos.y;
    let ground_dist = sqrt(dx * dx + dy * dy);
    let fog_start = u.fog_params.x;
    let fog_end   = u.fog_params.y;
    let density   = u.fog_params.z;
    let fog_t = clamp((ground_dist - fog_start) / max(fog_end - fog_start, 0.001), 0.0, 1.0) * density;

    let blended_rgb = mix(final_rgb, u.fog_color.rgb, fog_t);
    let blended_a   = base_color.a * (1.0 - fog_t);
    return vec4<f32>(blended_rgb, blended_a);
}

