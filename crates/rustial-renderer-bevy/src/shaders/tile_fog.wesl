import bevy_pbr::render::{
    mesh_bindings::mesh,
    mesh_functions,
    forward_io::{Vertex, VertexOutput},
    view_transformations::position_world_to_clip,
};

const EARTH_RADIUS: f32 = 6378137.0;
const DEG_TO_RAD: f32 = 0.017453292519943295;
const PROJECTION_WEB_MERCATOR: f32 = 0.0;

struct TileFogUniforms {
    fog_color:            vec4<f32>,
    eye_pos:              vec4<f32>,
    fog_params:           vec4<f32>,
    loading_color:        vec4<f32>,
    hillshade_highlight:  vec4<f32>,
    hillshade_shadow:     vec4<f32>,
    hillshade_accent:     vec4<f32>,
    hillshade_light:      vec4<f32>, // (dir_rad, altitude_rad, exaggeration, opacity)
    ground_translucency:  vec4<f32>, // (front_opacity, back_opacity, enabled, 0)
};

struct MaterialFlags {
    has_texture: f32,
    fade_opacity: f32,
    _pad: vec2<f32>,
    texture_region: vec4<f32>,
};

struct TerrainUniforms {
    local_bounds: vec4<f32>,
    scene_origin: vec4<f32>,
    elev_params: vec4<f32>,
    elev_region: vec4<f32>,
    options: vec4<f32>,
};

struct DrapeUniforms {
    world_bounds: vec4<f32>,
    options: vec4<f32>,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(0)
var<uniform> fog: TileFogUniforms;
@group(constants::MATERIAL_BIND_GROUP) @binding(1)
var tile_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2)
var tile_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(3)
var<uniform> flags: MaterialFlags;
@group(constants::MATERIAL_BIND_GROUP) @binding(4)
var<uniform> terrain: TerrainUniforms;
@group(constants::MATERIAL_BIND_GROUP) @binding(5)
var height_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(6)
var drape_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(7)
var drape_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(8)
var<uniform> drape: DrapeUniforms;

fn sample_height_bilinear(uv: vec2<f32>) -> f32 {
    let dims_u = textureDimensions(height_texture);
    let dims = vec2<f32>(dims_u);
    let max_coord = vec2<i32>(max(vec2<u32>(1u, 1u), dims_u) - vec2<u32>(1u, 1u));
    let dem_uv = mix(terrain.elev_region.xy, terrain.elev_region.zw, uv);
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

fn project_planar(lat_deg: f32, lon_deg: f32, projection_kind: f32) -> vec2<f32> {
    let lon_rad = lon_deg * DEG_TO_RAD;
    if projection_kind == PROJECTION_WEB_MERCATOR {
        let lat_clamped = clamp(lat_deg, -85.05112878, 85.05112878) * DEG_TO_RAD;
        let x = EARTH_RADIUS * lon_rad;
        let y = EARTH_RADIUS * log(tan(0.78539816339 + 0.5 * lat_clamped));
        return vec2<f32>(x, y);
    }

    let lat_rad = lat_deg * DEG_TO_RAD;
    return vec2<f32>(EARTH_RADIUS * lon_rad, EARTH_RADIUS * lat_rad);
}

/// Compute terrain normal from height-texture central differences.
/// This avoids the per-2×2-quad quantisation that `dpdx`/`dpdy`
/// screen-space derivatives suffer from at steep pitch angles.
fn compute_terrain_normal(uv: vec2<f32>, exag: f32) -> vec3<f32> {
    let dims = vec2<f32>(textureDimensions(height_texture));
    let region_size = terrain.elev_region.zw - terrain.elev_region.xy;
    let safe_region = max(abs(region_size), vec2<f32>(0.001));
    // One-texel step in mesh UV space.
    let eps = vec2<f32>(1.0) / max(dims * safe_region, vec2<f32>(1.0));

    let hL = sample_height_bilinear(uv - vec2<f32>(eps.x, 0.0));
    let hR = sample_height_bilinear(uv + vec2<f32>(eps.x, 0.0));
    let hD = sample_height_bilinear(uv - vec2<f32>(0.0, eps.y));
    let hU = sample_height_bilinear(uv + vec2<f32>(0.0, eps.y));

    // World-space tile extent (signed) derived directly from the
    // already-scene-relative tile corners.
    let step = vec2<f32>(2.0 * eps.x, 2.0 * eps.y) * (terrain.local_bounds.zw - terrain.local_bounds.xy);
    let safe_step = select(step, vec2<f32>(1.0, -1.0), abs(step) < vec2<f32>(0.001));

    var n = normalize(vec3<f32>(
        -(hR - hL) * exag / safe_step.x,
        -(hU - hD) * exag / safe_step.y,
        1.0,
    ));
    if n.z < 0.0 { n = -n; }
    return n;
}

@vertex
fn vertex(vertex: Vertex) -> VertexOutput {
    var out: VertexOutput;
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
        let lon_x = mix(terrain.local_bounds.x, terrain.local_bounds.z, uv.x);
        let lat_y = mix(terrain.local_bounds.y, terrain.local_bounds.w, uv.y);
        let raw_height = sample_height_bilinear(uv);
        // Clamp extreme ocean/no-data values that would punch geometry
        // far below the ground plane, creating visual holes.
        let clamped_height = clamp(raw_height, -500.0, 10000.0);
        let sampled_height = clamped_height * terrain.elev_params.x;
        // Skirt strategy (hybrid):
        //
        //   skirt_z = min(sampled_height - skirt_depth, scene_floor)
        //
        // - For same-LOD adjacent tiles sharing an edge, both sides
        //   sample identical surface heights, so `sampled_height -
        //   skirt_depth` is identical on each side and the skirts
        //   coincide -> no visible vertical strip.
        //
        // - For cross-LOD adjacent tiles (e.g., a z=18 tile next to a
        //   z=14 horizon-fill tile) the two sides sample different
        //   DEM data and disagree on the edge elevation.  The
        //   absolute-floor cap (scene_floor) guarantees that both
        //   skirts drop AT LEAST as low as the floor, so any seam
        //   at a height >= scene_floor is covered.
        //
        // Per-edge suppression (terrain.options.y bitmask): when a bit is
        // clear, the skirt vertex is collapsed to the surface.  The mask is
        // whole-edge, so terrain sync keeps partial-coverage edges clear
        // until a per-span skirt mask exists; otherwise open spans become
        // visible wall panels in oblique fly-to views.
        //
        // elev_params.y stores the skirt depth in meters.
        // elev_params.z stores the absolute scene floor (typically
        // 0 m = sea level) in world Z.
        let surface_z = sampled_height;
        let skirt_anchored_z = surface_z - terrain.elev_params.y;
        let scene_floor = terrain.elev_params.z;
        let skirt_z = min(skirt_anchored_z, scene_floor);
        let world_z = select(surface_z, skirt_z, draw_skirt);
        let displaced_z = world_z - terrain.scene_origin.z;
        let local_position = vec3<f32>(
            lon_x,
            lat_y,
            displaced_z,
        );
        out.world_position = mesh_functions::mesh_position_local_to_world(
            world_from_local,
            vec4<f32>(local_position, 1.0),
        );
        // Carry the skirt flag to the fragment via the unused
        // world_position.w channel.  Each skirt strip is a separate set
        // of triangles whose three verts all share skirt=1, so no
        // interpolation between skirt and non-skirt verts ever occurs.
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

fn grade_raster(rgb: vec3<f32>, amount: f32) -> vec3<f32> {
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let contrast = (rgb - vec3<f32>(0.5)) * (1.0 + 0.14 * amount) + vec3<f32>(0.5);
    let saturated = vec3<f32>(luma) + (contrast - vec3<f32>(luma)) * (1.0 + 0.12 * amount);
    return clamp(saturated, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn themed_grade_amount(amount: f32, near_detail: f32, dark_theme: f32) -> f32 {
    let dark_amount = 0.16 + 0.20 * (1.0 - near_detail);
    return mix(amount, dark_amount, dark_theme);
}

fn lift_dark_basemap(rgb: vec3<f32>, fog_rgb: vec3<f32>, dark_theme: f32) -> vec3<f32> {
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let shadow_lift = clamp((0.26 - luma) / 0.26, 0.0, 1.0);
    let curved = vec3<f32>(
        pow(max(rgb.r, 0.0), 0.86),
        pow(max(rgb.g, 0.0), 0.86),
        pow(max(rgb.b, 0.0), 0.86),
    );
    let floor_rgb = clamp(fog_rgb * 0.38 + vec3<f32>(0.018, 0.020, 0.024), vec3<f32>(0.0), vec3<f32>(1.0));
    let lifted = max(curved, floor_rgb);
    return mix(rgb, lifted, dark_theme * (0.06 + 0.34 * shadow_lift));
}

fn terrain_light_dir(params: vec4<f32>) -> vec3<f32> {
    let dir = params.x;
    let altitude = params.y;
    let cos_alt = cos(altitude);
    return normalize(vec3<f32>(
        -sin(dir) * cos_alt,
        cos(dir) * cos_alt,
        sin(altitude),
    ));
}

fn aerial_perspective(base: vec3<f32>, fog_rgb: vec3<f32>, fog_t: f32, slope: f32, dark_theme: f32) -> vec3<f32> {
    let haze = clamp(1.0 - exp2(-2.2 * fog_t * fog_t), 0.0, 1.0);
    let lifted_fog = clamp(
        mix(fog_rgb * 1.03 + vec3<f32>(0.015, 0.02, 0.03), fog_rgb * 0.58, dark_theme),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    return mix(base, lifted_fog, haze * (0.82 + 0.18 * (1.0 - slope)) * (1.0 - 0.35 * dark_theme));
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    // Default base color for tiles whose texture has not yet been
    // uploaded.  Using the engine's fog/background colour (instead of
    // a hard-coded olive green) makes "not-yet-loaded" tile quads
    // blend seamlessly into the map background and the loading
    // placeholders -- matching the Mapbox / MapLibre behaviour where
    // empty tile slots are visually indistinguishable from sky /
    // background rather than flashing a bright colour.
    var base = fog.loading_color;
    // Pitch-invariant theme darkness (uploaded in fog_params.w) keeps the
    // dark-basemap grading stable as the camera pitches.
    let dark_theme = clamp(fog.fog_params.w, 0.0, 1.0);
    if flags.has_texture > 0.5 {
        let region_valid = all(flags.texture_region.zw > flags.texture_region.xy);
        let texture_uv = select(
            in.uv,
            clamp(
                mix(flags.texture_region.xy, flags.texture_region.zw, in.uv),
                vec2<f32>(0.0),
                vec2<f32>(1.0),
            ),
            region_valid,
        );
        base = textureSample(tile_texture, tile_sampler, texture_uv);
        base = vec4<f32>(lift_dark_basemap(base.rgb, fog.fog_color.rgb, dark_theme), base.a);
    }

    // Composite drape atlas (scene-relative fill/line bake) over imagery.
    if drape.options.x > 0.5 {
        let bounds_min = drape.world_bounds.xy;
        let bounds_max = drape.world_bounds.zw;
        let extent = max(bounds_max - bounds_min, vec2<f32>(0.001, 0.001));
        let world_xy = in.world_position.xy;
        var drape_uv = (world_xy - bounds_min) / extent;
        // Orthographic atlas is authored with +Y up; flip V for sampling.
        drape_uv.y = 1.0 - drape_uv.y;
        // Sample before the per-fragment bounds test: implicit-derivative
        // sampling must happen in uniform control flow. naga does not enforce
        // this for fragment shaders, but WebGPU browsers (Tint) reject the
        // pipeline.
        let drape_color = textureSample(drape_texture, drape_sampler, drape_uv);
        if all(drape_uv >= vec2<f32>(0.0)) && all(drape_uv <= vec2<f32>(1.0)) {
            base = vec4<f32>(
                mix(base.rgb, drape_color.rgb, drape_color.a),
                max(base.a, drape_color.a),
            );
        }
    }

    let dx = in.world_position.x - fog.eye_pos.x;
    let dy = in.world_position.y - fog.eye_pos.y;
    let ground_dist = sqrt(dx * dx + dy * dy);
    let fog_start = fog.fog_params.x;
    let fog_end   = fog.fog_params.y;
    let density   = fog.fog_params.z;
    let fog_linear = clamp(
        (ground_dist - fog_start) / max(fog_end - fog_start, 0.001),
        0.0,
        1.0,
    ) * density;
    let fog_t = clamp(1.0 - exp2(-1.45 * fog_linear * fog_linear), 0.0, 1.0);

    let near_detail = 1.0 - clamp(ground_dist / max(fog_start * 1.1, 1.0), 0.0, 1.0);
    let grade_amount = themed_grade_amount(0.35 + 0.65 * near_detail, near_detail, dark_theme);
    var lit = grade_raster(base.rgb, grade_amount);
    var slope = 0.0;

    // Skirt flag passed from vertex shader via world_position.w.
    // Skirts are LOD-fill geometry whose purpose is to hide T-junction
    // cracks between adjacent terrain tiles at different elevations.
    //
    // We MUST paint skirts (rather than `discard`-ing them); discarding
    // leaves visible vertical strips where the background shows
    // through the cracks. To avoid bright vertical "fins" we shade the
    // skirt with a near-horizontal normal so it looks like a shaded
    // cliff face rather than a sun-facing slope.
    let is_skirt = in.world_position.w > 0.5;
    // Geometric surface normal used to decide which side of the ground
    // the eye is on when translucency is enabled.
    var face_n = vec3<f32>(0.0, 0.0, 1.0);

    if terrain.options.x > 0.5 {
        var n = compute_terrain_normal(in.uv, terrain.elev_params.x);
        face_n = n;
        // For skirt fragments, force a horizontal (cliff-facing)
        // normal so the wall reads as a shaded vertical face rather
        // than as the (mostly-up) surface normal at the edge.
        if is_skirt {
            // Use the surface gradient direction as the cliff-facing
            // normal: this points down-slope (toward lower terrain).
            // If the gradient is near-zero (flat terrain at the
            // edge), default to a stable up vector so the skirt is
            // still lit consistently with the adjacent surface.
            let horiz = vec2<f32>(n.x, n.y);
            let horiz_len = length(horiz);
            if horiz_len > 0.001 {
                n = vec3<f32>(horiz / horiz_len, 0.0);
            } else {
                n = vec3<f32>(0.0, 0.0, 1.0);
            }
        }
        slope = sqrt(max(1.0 - n.z * n.z, 0.0));
        let light_dir = terrain_light_dir(fog.hillshade_light);
        let fill_dir = normalize(vec3<f32>(-light_dir.y, light_dir.x, max(0.25, light_dir.z * 0.65)));
        let ndotl = max(dot(n, light_dir), 0.0);
        let fill = max(dot(n, fill_dir), 0.0);
        let ridge = pow(1.0 - clamp(n.z, 0.0, 1.0), 1.4);
        let graded = grade_raster(base.rgb, 0.24 + 0.32 * slope);
        // Multiplier peaks at exactly 1.0 (0.55 + 0.40 + 0.05) so light
        // raster textures (snow, glaciers, pale terrain) never clip to
        // white on sun-facing slopes; shadows sit at 0.55.
        lit = clamp(
            graded * (0.55 + 0.40 * ndotl + 0.05 * fill)
                + fog.hillshade_accent.rgb * ridge * 0.08
                + vec3<f32>(0.018, 0.02, 0.015) * slope,
            vec3<f32>(0.0),
            vec3<f32>(1.0),
        );
    } else {
        let raw_n = in.world_normal;
        let len_sq = dot(raw_n, raw_n);
        if len_sq > 0.5 {
            let n = raw_n * inverseSqrt(len_sq);
            face_n = n;
            slope = sqrt(max(1.0 - n.z * n.z, 0.0));
            if slope > 0.01 {
                let light_dir = terrain_light_dir(fog.hillshade_light);
                let fill_dir = normalize(vec3<f32>(-light_dir.y, light_dir.x, max(0.25, light_dir.z * 0.65)));
                let ndotl = max(dot(n, light_dir), 0.0);
                let fill = max(dot(n, fill_dir), 0.0);
                let ridge = pow(1.0 - clamp(n.z, 0.0, 1.0), 1.4);
                let graded = grade_raster(base.rgb, 0.24 + 0.32 * slope);
                // Peak = 1.0 (see terrain branch above).
                lit = clamp(
                    graded * (0.55 + 0.40 * ndotl + 0.05 * fill)
                        + fog.hillshade_accent.rgb * ridge * 0.08
                        + vec3<f32>(0.018, 0.02, 0.015) * slope,
                    vec3<f32>(0.0),
                    vec3<f32>(1.0),
                );
            }
        }
    }

    let effective_fog_t = fog_t * (1.0 - 0.62 * dark_theme);
    let blended_rgb = aerial_perspective(lit, fog.fog_color.rgb, effective_fog_t, slope, dark_theme);
    let alpha_fade = effective_fog_t * 0.72 * (1.0 - dark_theme);
    // Translucent ground (subsurface inspection): skirts are crack fill,
    // not real ground, and would read as walls through the surface.
    var ground_opacity = 1.0;
    if fog.ground_translucency.z > 0.5 {
        if terrain.options.x > 0.5 && is_skirt {
            discard;
        }
        let front = dot(fog.eye_pos.xyz - in.world_position.xyz, face_n) >= 0.0;
        ground_opacity = select(fog.ground_translucency.y, fog.ground_translucency.x, front);
    }
    return vec4<f32>(
        blended_rgb,
        base.a * (1.0 - alpha_fade) * flags.fade_opacity * ground_opacity,
    );
}
