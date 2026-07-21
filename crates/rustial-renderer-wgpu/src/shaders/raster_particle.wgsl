// Raster-particle flow-field visualization shader.
//
// GPU-accelerated particle advection on wind/current data.
//
// Architecture (4 passes per frame):
//   1.  FADE  — fullscreen quad blits the previous trail texture with reduced
//               opacity → new trail texture (creates motion trails).
//   2.  DRAW  — draw point-size particles onto the trail texture, coloured
//               by speed magnitude.
//   3.  ADVECT — compute shader reads velocity texture, advances particle
//                positions via Euler step, writes to storage buffer.
//   4.  COMPOSITE — fullscreen quad samples the trail texture and composites
//                    it over the main colour attachment.

// ---------------------------------------------------------------------------
// Uniforms
// ---------------------------------------------------------------------------

struct RasterParticleUniforms {
    /// Velocity texture dimensions (width, height).  z = max_speed, w = time.
    velocity_params: vec4<f32>,
    /// x = speed_factor, y = fade_opacity, z = reset_rate, w = particle_size.
    anim_params: vec4<f32>,
    /// Particle colour (linear RGBA, premultiplied alpha).
    color: vec4<f32>,
    /// x = particle_count, y = tex_width (trail), z = tex_height (trail), w = rand_seed.
    info: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: RasterParticleUniforms;

// ---------------------------------------------------------------------------
// Pass 1: FADE — blit previous trail with reduced opacity
// ---------------------------------------------------------------------------
//
// A fullscreen triangle driven by vertex_index (no vertex buffer needed).

@vertex
fn vs_fade(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    // Generate fullscreen triangle from vertex index 0,1,2.
    let x = f32(i32(vi & 1u)) * 4.0 - 1.0;
    let y = f32(i32(vi >> 1u)) * 4.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@group(1) @binding(0) var trail_sampler: sampler;
@group(1) @binding(1) var trail_texture: texture_2d<f32>;

struct FadeOutput {
    @location(0) color: vec4<f32>,
};

@fragment
fn fs_fade(@builtin(position) pos: vec4<f32>) -> FadeOutput {
    let tex_size = vec2<f32>(u.info.y, u.info.z);
    let uv = pos.xy / tex_size;
    let prev = textureSample(trail_texture, trail_sampler, uv);
    let fade = u.anim_params.y; // fade_opacity (e.g. 0.96)
    // Quantise to 8-bit to guarantee convergence to zero (matches Mapbox).
    let faded = floor(255.0 * prev * fade) / 255.0;
    return FadeOutput(faded);
}

// ---------------------------------------------------------------------------
// Pass 2: DRAW — render particles as coloured points onto the trail texture
// ---------------------------------------------------------------------------

struct ParticleDrawVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) speed: f32,
};

@group(1) @binding(0) var velocity_sampler: sampler;
@group(1) @binding(1) var velocity_texture: texture_2d<f32>;
// Particle positions stored as storage buffer of vec2<f32>.
@group(2) @binding(0) var<storage, read> particle_positions: array<vec2<f32>>;

@vertex
fn vs_draw(@builtin(vertex_index) vi: u32) -> ParticleDrawVsOut {
    var out: ParticleDrawVsOut;
    let pos = particle_positions[vi]; // normalised [0,1]
    let vel_res = u.velocity_params.xy;

    // Bilinear velocity lookup.
    let uv = clamp(pos, vec2<f32>(0.0), vec2<f32>(1.0));
    let vel = textureSampleLevel(velocity_texture, velocity_sampler, uv, 0.0);

    // The velocity texture stores (u, v) in RG channels.
    let v = vel.xy;
    let speed = length(v);
    let max_speed = u.velocity_params.z;
    let normalised_speed = select(speed / max(max_speed, 0.0001), 0.0, max_speed <= 0.0);

    // Map [0,1] normalised position to clip space [-1,1].
    out.clip_pos = vec4<f32>(pos * 2.0 - 1.0, 0.0, 1.0);
    out.speed = normalised_speed;
    return out;
}

@fragment
fn fs_draw(in: ParticleDrawVsOut) -> @location(0) vec4<f32> {
    // Map speed (0..1) to colour via the configured base colour.
    // Use speed as an intensity multiplier on the base colour.
    let base = u.color;
    let intensity = clamp(in.speed, 0.0, 1.0);
    return vec4<f32>(base.rgb * intensity, base.a * max(intensity, 0.1));
}

// ---------------------------------------------------------------------------
// Pass 3: ADVECT — compute shader that advances particle positions
// ---------------------------------------------------------------------------

@group(1) @binding(0) var vel_sampler_c: sampler;
@group(1) @binding(1) var vel_texture_c: texture_2d<f32>;
@group(2) @binding(0) var<storage, read_write> positions_rw: array<vec2<f32>>;

// PCG hash for cheap per-particle randomness.
fn pcg_hash(input: u32) -> u32 {
    var state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand_from_seed(seed: u32) -> f32 {
    return f32(pcg_hash(seed)) / 4294967295.0;
}

@compute @workgroup_size(64)
fn cs_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = u32(u.info.x);
    if idx >= count {
        return;
    }

    var pos = positions_rw[idx];
    let vel_res = u.velocity_params.xy;
    let max_speed = u.velocity_params.z;
    let time_seed = bitcast<u32>(u.velocity_params.w);
    let speed_factor = u.anim_params.x;
    let reset_rate = u.anim_params.z;

    // Sample velocity at current position.
    let uv = clamp(pos, vec2<f32>(0.0), vec2<f32>(1.0));
    let vel = textureSampleLevel(vel_texture_c, vel_sampler_c, uv, 0.0);
    let v = vel.xy;

    // Normalise velocity so maximum displacement is bounded.
    let speed = length(v);
    let normalised_vel = select(v / max(max_speed, 0.0001), vec2<f32>(0.0), max_speed <= 0.0);

    // Euler step.
    let dp = normalised_vel * speed_factor;
    pos = pos + dp;

    // Stochastic reset: particles that exit [0,1] or randomly, re-spawn.
    let seed_base = idx * 1973u + time_seed;
    let r = rand_from_seed(seed_base);

    // Boundary persistence: ramp drop probability near edges.
    let border = 0.05;
    let edge_mask = smoothstep(vec2<f32>(0.0), vec2<f32>(border), pos) * smoothstep(vec2<f32>(1.0), vec2<f32>(1.0 - border), pos);
    let persist = edge_mask.x * edge_mask.y;

    let out_of_bounds = any(pos < vec2<f32>(-border)) || any(pos > vec2<f32>(1.0 + border));
    let should_reset = out_of_bounds || (r > persist * (1.0 - reset_rate));

    if should_reset {
        let rx = rand_from_seed(seed_base + 1u);
        let ry = rand_from_seed(seed_base + 2u);
        pos = vec2<f32>(rx, ry);
    }

    positions_rw[idx] = pos;
}

// ---------------------------------------------------------------------------
// Pass 4: COMPOSITE — fullscreen quad blitting trail texture onto the scene
// ---------------------------------------------------------------------------

struct CompositeVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_composite(@builtin(vertex_index) vi: u32) -> CompositeVsOut {
    var out: CompositeVsOut;
    let x = f32(i32(vi & 1u)) * 4.0 - 1.0;
    let y = f32(i32(vi >> 1u)) * 4.0 - 1.0;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(f32(vi & 1u) * 2.0, f32(vi >> 1u) * 2.0);
    return out;
}

@group(1) @binding(0) var composite_sampler: sampler;
@group(1) @binding(1) var composite_texture: texture_2d<f32>;

@fragment
fn fs_composite(in: CompositeVsOut) -> @location(0) vec4<f32> {
    let color = textureSample(composite_texture, composite_sampler, in.uv);
    return color;
}
