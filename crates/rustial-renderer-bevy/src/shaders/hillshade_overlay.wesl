// Dedicated hillshade overlay shader for terrain meshes.

import bevy_pbr::render::forward_io::Vertex;
import bevy_pbr::render::mesh_functions;
import bevy_pbr::render::view_transformations::position_world_to_clip;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) slot: u32,
};

struct FogUniforms {
    fog_color:            vec4<f32>,
    eye_pos:              vec4<f32>,
    fog_params:           vec4<f32>,
    loading_color:        vec4<f32>,
    hillshade_highlight:  vec4<f32>,
    hillshade_shadow:     vec4<f32>,
    hillshade_accent:     vec4<f32>,
    hillshade_light:      vec4<f32>,
    ground_translucency:  vec4<f32>, // (front_opacity, back_opacity, enabled, 0)
    drape_bounds: vec4<f32>,
    drape_options: vec4<f32>,
    origin: vec4<f32>,
    origin_low: vec4<f32>,
};

struct GroundInstance {
    bounds: vec4<f32>,
    bounds_low: vec4<f32>,
    elev_params: vec4<f32>,
    elev_region: vec4<f32>,
    options: vec4<f32>,
    texture_region: vec4<f32>,
    fade_opacity: f32,
    has_texture: f32,
    _pad: vec2<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0)
var<uniform> fog: FogUniforms;
@group(constants::MATERIAL_BIND_GROUP) @binding(1)
var hillshade_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2)
var hillshade_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(3)
var ground_instances: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(4)
var height_texture: texture_2d<f32>;

const GROUND_INSTANCES_PER_ROW: u32 = 256u;

fn ground_instance(slot: u32) -> GroundInstance {
    let origin = vec2<i32>(
        i32((slot % GROUND_INSTANCES_PER_ROW) * 7u),
        i32(slot / GROUND_INSTANCES_PER_ROW),
    );
    let state = textureLoad(ground_instances, origin + vec2<i32>(6, 0), 0);
    return GroundInstance(
        textureLoad(ground_instances, origin, 0),
        textureLoad(ground_instances, origin + vec2<i32>(1, 0), 0),
        textureLoad(ground_instances, origin + vec2<i32>(2, 0), 0),
        textureLoad(ground_instances, origin + vec2<i32>(3, 0), 0),
        textureLoad(ground_instances, origin + vec2<i32>(4, 0), 0),
        textureLoad(ground_instances, origin + vec2<i32>(5, 0), 0),
        state.x,
        state.y,
        state.zw,
    );
}
fn sample_height_bilinear(uv: vec2<f32>, region: vec4<f32>) -> f32 {
    let dims_u = textureDimensions(height_texture);
    let dims = vec2<f32>(dims_u);
    let max_coord = vec2<i32>(max(vec2<u32>(1u, 1u), dims_u) - vec2<u32>(1u, 1u));
    let dem_uv = mix(region.xy, region.zw, uv);
    let clamped_uv = clamp(dem_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let coord = clamped_uv * max(dims - vec2<f32>(1.0), vec2<f32>(0.0));
    let base = vec2<i32>(floor(coord));
    let next = min(base + vec2<i32>(1, 1), max_coord);
    let frac = coord - floor(coord);

    let v00 = textureLoad(height_texture, base, 0).x;
    let v10 = textureLoad(height_texture, vec2<i32>(next.x, base.y), 0).x;
    let v01 = textureLoad(height_texture, vec2<i32>(base.x, next.y), 0).x;
    let v11 = textureLoad(height_texture, next, 0).x;

    let top = mix(v00, v10, frac.x);
    let bot = mix(v01, v11, frac.x);
    return mix(top, bot, frac.y);
}

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    var out: VertexOutput;
    out.slot = mesh_functions::get_tag(vertex.instance_index);
    let terrain = ground_instance(out.slot);
    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);

    if terrain.options.x > 0.5 {
        let uv = vertex.uv;
        let skirt = vertex.position.z;
        // Decode the per-vertex skirt edge identity (see build_shared_grid_mesh):
        //   1.0 = north, 2.0 = south, 3.0 = west, 4.0 = east, 0.0 = interior.
        let skirt_id = u32(round(skirt));
        let edge_bit = select(
            select(
                select(
                    select(0u, 8u, skirt_id == 4u),
                    4u, skirt_id == 3u,
                ),
                2u, skirt_id == 2u,
            ),
            1u, skirt_id == 1u,
        );
        let skirt_mask = u32(round(terrain.options.y));
        let is_skirt = skirt_id > 0u;
        let draw_skirt = is_skirt && (skirt_mask & edge_bit) != 0u;
        let bounds = (terrain.bounds - fog.origin.xyxy) + (terrain.bounds_low - fog.origin_low.xyxy);
        let lon_x = mix(bounds.x, bounds.z, uv.x);
        let lat_y = mix(bounds.y, bounds.w, uv.y);
        let sampled_height = sample_height_bilinear(uv, terrain.elev_region) * terrain.elev_params.x;
        // Hybrid skirt: drop to min(surface - skirt_depth, scene_floor)
        // so that both same-LOD and cross-LOD adjacent tile seams are
        // hidden. See tile_fog.wesl for the rationale.
        let surface_z = sampled_height;
        let skirt_anchored_z = surface_z - terrain.elev_params.y;
        let scene_floor = terrain.elev_params.z;
        let skirt_z = min(skirt_anchored_z, scene_floor);
        let world_z = select(surface_z, skirt_z, draw_skirt);
        let displaced_z = (world_z - fog.origin.z) - fog.origin_low.z;
        let local_position = vec3<f32>(
            lon_x,
            lat_y,
            displaced_z,
        );
        out.world_position = mesh_functions::mesh_position_local_to_world(
            world_from_local,
            vec4<f32>(local_position, 1.0),
        );
        // Carry the skirt flag via world_position.w so the fragment
        // shader can discard skirt fins (they're not real ground).
        out.world_position.w = select(0.0, 1.0, draw_skirt);
        out.position = position_world_to_clip(out.world_position.xyz);
        out.world_normal = vec3<f32>(0.0, 0.0, 1.0);
        out.uv = uv;
        return out;
    }

    out.world_normal = mesh_functions::mesh_normal_local_to_world(vertex.normal, vertex.instance_index);
    out.world_position = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(vertex.position, 1.0));
    out.position = position_world_to_clip(out.world_position.xyz);
    out.uv = vertex.uv;
    return out;
}

fn decode_normal(rgb: vec3<f32>) -> vec3<f32> {
    let nxy = rgb.xy * 2.0 - vec2<f32>(1.0, 1.0);
    let nz = max(rgb.z, 0.001);
    return normalize(vec3<f32>(nxy.x, nxy.y, nz));
}

fn hillshade_light_dir(params: vec4<f32>) -> vec3<f32> {
    let dir = params.x;
    let altitude = params.y;
    let cos_alt = cos(altitude);
    return normalize(vec3<f32>(
        -sin(dir) * cos_alt,
        cos(dir) * cos_alt,
        sin(altitude),
    ));
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    // Skirts are not real ground; the hillshade overlay must not paint
    // them or they appear as bright vertical fins at the horizon.
    let terrain = ground_instance(in.slot);
    let region_valid = all(terrain.elev_region.zw > terrain.elev_region.xy);
    let source_uv = clamp(
        mix(terrain.elev_region.xy, terrain.elev_region.zw, in.uv),
        vec2<f32>(0.0),
        vec2<f32>(1.0),
    );
    let hillshade_uv = select(in.uv, source_uv, region_valid);
    let encoded = textureSample(hillshade_texture, hillshade_sampler, hillshade_uv);
    if terrain.options.x > 0.5 && in.world_position.w > 0.5 {
        discard;
    }
    let n = decode_normal(encoded.rgb);
    let slope = sqrt(max(1.0 - n.z * n.z, 0.0)) * max(fog.hillshade_light.z, 0.0);
    let opacity = clamp(fog.hillshade_light.w, 0.0, 1.0) * clamp(0.30 + 0.70 * slope, 0.0, 1.0);

    let key_light = hillshade_light_dir(fog.hillshade_light);
    let fill_light = normalize(vec3<f32>(-key_light.y, key_light.x, max(0.35, key_light.z * 0.7)));
    let back_light = normalize(vec3<f32>(key_light.y * 0.35, -key_light.x * 0.35, 0.4));
    let ndotl = max(dot(n, key_light), 0.0);
    let fill = max(dot(n, fill_light), 0.0);
    let rim = pow(max(1.0 - dot(n, back_light), 0.0), 1.8) * slope;

    let hillshade_rgb = mix(
        fog.hillshade_shadow.rgb,
        fog.hillshade_highlight.rgb,
        clamp(ndotl * 0.85 + 0.15, 0.0, 1.0),
    );
    let overlay = clamp(
        hillshade_rgb + fog.hillshade_accent.rgb * rim * 0.35 + vec3<f32>(fill * 0.08),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );

    let dx = in.world_position.x - fog.eye_pos.x;
    let dy = in.world_position.y - fog.eye_pos.y;
    let ground_dist = sqrt(dx * dx + dy * dy);
    let fog_start = fog.fog_params.x;
    let fog_end = fog.fog_params.y;
    let density = fog.fog_params.z;
    let fog_t = clamp((ground_dist - fog_start) / max(fog_end - fog_start, 0.001), 0.0, 1.0) * density;

    let atmospheric_fog = clamp(1.0 - exp2(-1.7 * fog_t * fog_t), 0.0, 1.0);
    let fog_rgb = clamp(fog.fog_color.rgb * 1.02 + vec3<f32>(0.015, 0.02, 0.03), vec3<f32>(0.0), vec3<f32>(1.0));
    let faded_overlay = mix(overlay, fog_rgb, atmospheric_fog * 0.68);
    // Translucent ground: the overlay follows the surface it shades. The
    // terrain normal points up (n.z >= 0), so the eye is on the front side
    // when it lies above the surface plane.
    var ground_opacity = 1.0;
    if fog.ground_translucency.z > 0.5 {
        let front = dot(fog.eye_pos.xyz - in.world_position.xyz, n) >= 0.0;
        ground_opacity = select(fog.ground_translucency.y, fog.ground_translucency.x, front);
    }
    return vec4<f32>(faded_overlay, opacity * (1.0 - atmospheric_fog * 0.92) * ground_opacity);
}
