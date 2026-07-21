// Precipitation particle shader (rain + snow).
//
// GPU-only particle system: a fixed set of static random positions is
// stored in a vertex buffer.  The vertex shader animates each particle
// along the fall direction using `fract()` box-wrapping so that
// particles tile infinitely around the camera with zero CPU work per
// frame.
//
// Rain: velocity-aligned billboards (elongated droplets).
// Snow: screen-aligned billboards with horizontal oscillation.

// ---------------------------------------------------------------------------
// Uniforms
// ---------------------------------------------------------------------------

struct PrecipitationUniforms {
    /// View matrix (world → view).
    modelview:   mat4x4<f32>,
    /// Projection matrix (view → clip).
    projection:  mat4x4<f32>,
    /// Camera position in world-space (box-wrapped accumulated offset).
    cam_pos:     vec4<f32>,
    /// Fall direction (xyz, normalized). w = cone aperture (degrees).
    direction:   vec4<f32>,
    /// Particle colour (linear RGBA, premultiplied alpha).
    color:       vec4<f32>,
    /// .x = time (seconds), .y = velocity, .z = box_size, .w = mode (0=rain, 1=snow).
    params_a:    vec4<f32>,
    /// .xy = particle_size (width, height),  .zw = screen_size (px).
    params_b:    vec4<f32>,
    /// .x = thinning_shape_start, .y = thinning_shape_range,
    /// .z = thinning_fade_power,  .w = thinning_affected_ratio.
    thinning:    vec4<f32>,
    /// .x = thinning_particle_offset, .y = oscillation_radius,
    /// .z = oscillation_rate,         .w = billboard_size (snow).
    params_c:    vec4<f32>,
    /// .x = shape_directional_power (rain elongation, default 2.0),
    /// .y = vignette_strength (0–1), .z = unused, .w = unused.
    params_d:    vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: PrecipitationUniforms;

// ---------------------------------------------------------------------------
// Vertex
// ---------------------------------------------------------------------------

struct VertexInput {
    /// Base random position in [-1,1]^3.
    @location(0) pos: vec3<f32>,
    /// Quad corner UV: {-1,-1}, {1,-1}, {1,1}, {-1,1}.
    @location(1) uv: vec2<f32>,
    /// .x = random [0,1), .y = velocity_scale, .z = cone_pitch, .w = cone_heading.
    @location(2) particle_data: vec4<f32>,
    /// .x = oscillation radius scale, .y = oscillation direction toggle.
    @location(3) oscillation_data: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) alpha_multiplier: f32,
};

const PI: f32 = 3.14159265;

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    let time      = u.params_a.x;
    let velocity  = u.params_a.y;
    let box_size  = u.params_a.z;
    let mode      = u.params_a.w; // 0 = rain, 1 = snow
    let half_box  = 0.5 * box_size;

    // 1. Scale base position into world box centred on camera.
    var pos = in.pos * half_box + u.cam_pos.xyz;

    // 2. Build a local coordinate frame from the fall direction.
    let dir_z = normalize(u.direction.xyz);
    // Guard against degenerate cross when direction is near (1,0,0).
    let ref_up = select(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0),
                        abs(dir_z.x) > 0.99);
    let dir_x = normalize(cross(dir_z, ref_up));
    let dir_y = normalize(cross(dir_z, dir_x));

    // 3. Per-particle cone deviation.
    let cone_aperture_rad = radians(u.direction.w * 0.5);
    let pitch  = cone_aperture_rad * in.particle_data.z;
    let heading = in.particle_data.w * radians(360.0);
    let local_dir = normalize(vec3(
        cos(heading) * sin(pitch),
        sin(heading) * sin(pitch),
        cos(pitch),
    ));

    // 4. Velocity animation.
    let vel_scale = (1.0 + 3.0 * in.particle_data.y) * velocity;
    var sim_local = local_dir * vel_scale * time;

    // 5. Snow horizontal oscillation.
    if mode > 0.5 {
        let osc_radius = u.params_c.y * in.oscillation_data.x;
        let osc_sign   = -1.0 + 2.0 * in.oscillation_data.y;
        let osc_angle  = u.params_c.z * time * osc_sign;
        sim_local += vec3(osc_radius * cos(osc_angle),
                          osc_radius * sin(osc_angle),
                          0.0);
    }

    // Transform simulated local offset to world.
    let sim_world = dir_x * sim_local.x + dir_y * sim_local.y + dir_z * sim_local.z;
    pos += sim_world;

    // 6. Box wrapping (fract tiling).
    pos = fract((pos + half_box) / box_size) * box_size - half_box;

    // 7. To view space.
    var pos_view = u.modelview * vec4(pos, 1.0);

    // 8. Billboarding.
    var alpha_mult = 1.0;

    if mode < 0.5 {
        // RAIN: velocity-aligned billboard.
        let dir_world = dir_x * local_dir.x + dir_y * local_dir.y + dir_z * local_dir.z;
        let dir_view = normalize((u.modelview * vec4(dir_world, 0.0)).xyz);
        let side = normalize(cross(dir_view, normalize(pos_view.xyz)));
        let psize = u.params_b.xy; // (width, height)
        pos_view = vec4(pos_view.xyz
            + side     * in.uv.x * psize.x
            + dir_view * in.uv.y * psize.y,
            pos_view.w);
    } else {
        // SNOW: screen-aligned billboard with pixel-size clamping.
        var size = u.params_c.w; // billboard_size

        // Clamp screen-space size to [3, 15] pixels.
        let proj_test = u.projection * vec4(pos_view.x + size, pos_view.yzw);
        let proj_ref  = u.projection * pos_view;
        let screen_size = u.params_b.zw;
        let screen_len = length(
            (proj_test.xy / proj_test.w - proj_ref.xy / proj_ref.w) * screen_size * 0.5
        );
        var scale_factor = 1.0;
        if screen_len < 3.0 && screen_len > 0.0 {
            scale_factor = 3.0 / screen_len;
        } else if screen_len > 15.0 {
            scale_factor = 15.0 / screen_len;
        }

        // Screen-space thinning (snow does it in vertex shader).
        let ndc = proj_ref.xy / proj_ref.w;
        let screen_pos = (ndc * 0.5 + 0.5) * screen_size;
        let center = screen_size * 0.5;
        let screen_dist = length((center - screen_pos) / (0.5 * screen_size))
            + in.particle_data.x * u.params_c.x; // thinning_particle_offset

        let thin_start = u.thinning.x;
        let thin_range = u.thinning.y;
        let thin_power = u.thinning.z;
        let thin_ratio = u.thinning.w;

        var thin_scale = 1.0;
        if screen_dist < (thin_start + thin_range) && in.particle_data.x < thin_ratio {
            let t = clamp((screen_dist - thin_start) / thin_range, 0.0, 1.0);
            let fade = pow(t, thin_power);
            thin_scale = fade;
            alpha_mult = fade;
        }

        scale_factor = mix(1.0, scale_factor, thin_scale);
        size *= scale_factor;

        pos_view = vec4(
            pos_view.xy + vec2(size, 0.0) * in.uv.x + vec2(0.0, size) * in.uv.y,
            pos_view.zw
        );
    }

    var out: VertexOutput;
    out.clip_position = u.projection * pos_view;
    out.uv = in.uv;
    out.alpha_multiplier = alpha_mult;
    return out;
}

// ---------------------------------------------------------------------------
// Fragment
// ---------------------------------------------------------------------------

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let mode = u.params_a.w;

    if mode < 0.5 {
        // RAIN: teardrop-shaped droplet.
        let st = in.uv * 0.5 + 0.5;
        var uvm = in.uv;
        let dir_power = u.params_d.x; // shape_directional_power (default 2.0)
        uvm.y = -1.0 + 2.0 * pow(st.y, dir_power);
        let shape = clamp(1.0 - length(uvm), 0.0, 1.0);

        // Screen-space thinning for rain (in fragment shader).
        let screen_size = u.params_b.zw;
        let center = screen_size * 0.5;
        let frag_pos = in.clip_position.xy;
        let screen_dist = length((center - frag_pos) / (0.5 * screen_size));

        let thin_start = u.thinning.x;
        let thin_range = u.thinning.y;
        let thin_power = u.thinning.z;

        var thin_alpha = 1.0;
        if screen_dist < (thin_start + thin_range) {
            let t = clamp((screen_dist - thin_start) / thin_range, 0.0, 1.0);
            thin_alpha = pow(t, thin_power);
        }

        let alpha = shape * u.color.a * thin_alpha;
        let color = u.color.rgb * alpha;
        return vec4(color, alpha); // premultiplied alpha
    } else {
        // SNOW: soft circular disc.
        let fade_start = 0.27;
        let fade_power = 0.21;
        let dist = length(in.uv);
        let t = clamp((dist - fade_start) / (1.0 - fade_start), 0.0, 1.0);
        let shape = 1.0 - pow(t, pow(10.0, fade_power));
        let alpha = shape * in.alpha_multiplier * u.color.a;
        let color = u.color.rgb * alpha;
        return vec4(color, alpha); // premultiplied alpha
    }
}

// ---------------------------------------------------------------------------
// Vignette (fullscreen triangle overlay)
// ---------------------------------------------------------------------------

@vertex
fn vs_vignette(@builtin(vertex_index) vi: u32) -> VertexOutput {
    let x = f32(i32(vi) / 2) * 4.0 - 1.0;
    let y = f32(i32(vi) % 2) * 4.0 - 1.0;
    var out: VertexOutput;
    out.clip_position = vec4(x, y, 0.0, 1.0);
    out.uv = vec2(x, y);
    out.alpha_multiplier = 1.0;
    return out;
}

@fragment
fn fs_vignette(in: VertexOutput) -> @location(0) vec4<f32> {
    let strength = u.params_d.y; // vignette_strength
    if strength < 0.001 {
        discard;
    }
    // Radial darkening from centre.
    let dist = length(in.uv); // 0 at centre, ~1.41 at corners
    let vignette = smoothstep(0.2, 1.4, dist) * strength;
    return vec4(0.0, 0.0, 0.0, vignette);
}
