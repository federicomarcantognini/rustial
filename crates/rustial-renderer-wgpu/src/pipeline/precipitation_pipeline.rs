//! Precipitation (rain / snow) GPU particle pipeline.
//!
//! Renders up to 16 000 alpha-blended billboard particles around the
//! camera.  All animation is performed in the vertex shader via
//! `fract()` box-wrapping — zero CPU cost per particle per frame.
//!
//! A secondary fullscreen-triangle "vignette" sub-pass optionally
//! darkens screen edges to enhance the stormy mood.

use bytemuck::{Pod, Zeroable};

// ---------------------------------------------------------------------------
// GPU uniform
// ---------------------------------------------------------------------------

/// GPU-side uniform buffer for the precipitation shader.
///
/// Must match `PrecipitationUniforms` in `precipitation.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PrecipitationUniform {
    /// View matrix (world → view).
    pub modelview: [[f32; 4]; 4],
    /// Projection matrix (view → clip).
    pub projection: [[f32; 4]; 4],
    /// Camera position (xyz).  w unused.
    pub cam_pos: [f32; 4],
    /// Direction (xyz normalized). w = cone aperture (degrees).
    pub direction: [f32; 4],
    /// Particle colour (linear RGBA).
    pub color: [f32; 4],
    /// x = time, y = velocity, z = box_size, w = mode (0=rain, 1=snow).
    pub params_a: [f32; 4],
    /// xy = particle_size, zw = screen_size (pixels).
    pub params_b: [f32; 4],
    /// x = thinning_start, y = thinning_range, z = thinning_power, w = thinning_ratio.
    pub thinning: [f32; 4],
    /// x = thinning_offset, y = osc_radius, z = osc_rate, w = billboard_size.
    pub params_c: [f32; 4],
    /// x = shape_directional_power, y = vignette_strength, z/w unused.
    pub params_d: [f32; 4],
}

impl Default for PrecipitationUniform {
    fn default() -> Self {
        Self {
            modelview: glam::Mat4::IDENTITY.to_cols_array_2d(),
            projection: glam::Mat4::IDENTITY.to_cols_array_2d(),
            cam_pos: [0.0; 4],
            direction: [0.0, -1.0, 0.0, 0.0],
            color: [1.0, 1.0, 1.0, 0.0], // a=0 → invisible
            params_a: [0.0; 4],
            params_b: [0.0; 4],
            thinning: [0.0; 4],
            params_c: [0.0; 4],
            params_d: [2.0, 0.0, 0.0, 0.0],
        }
    }
}

// ---------------------------------------------------------------------------
// Vertex layout
// ---------------------------------------------------------------------------

/// Per-vertex data for a precipitation particle quad.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PrecipitationVertex {
    /// Base random position in [-1,1]^3.
    pub pos: [f32; 3],
    /// Quad corner UV: {-1,-1}, {1,-1}, {1,1}, {-1,1}.
    pub uv: [f32; 2],
    /// x = random, y = velocity_scale, z = cone_pitch, w = cone_heading.
    pub particle_data: [f32; 4],
    /// x = oscillation radius scale, y = direction toggle.
    pub oscillation_data: [f32; 2],
}

impl PrecipitationVertex {
    /// Vertex buffer layout for `PrecipitationVertex`.
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            // @location(0) pos: vec3<f32>
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            // @location(1) uv: vec2<f32>
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 12,
                shader_location: 1,
            },
            // @location(2) particle_data: vec4<f32>
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 20,
                shader_location: 2,
            },
            // @location(3) oscillation_data: vec2<f32>
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 36,
                shader_location: 3,
            },
        ],
    };
}

// ---------------------------------------------------------------------------
// Deterministic PRNG (mulberry32)
// ---------------------------------------------------------------------------

/// Mulberry32 seeded PRNG — deterministic, matches Mapbox implementation.
struct Mulberry32 {
    state: u32,
}

impl Mulberry32 {
    fn new(seed: u32) -> Self {
        Self { state: seed }
    }

    /// Returns a value in [0, 1).
    fn next(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x6d2b79f5);
        let mut t = self.state;
        t = (t ^ (t >> 15)).wrapping_mul(1 | t);
        t = (t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t))) ^ t;
        ((t ^ (t >> 14)) as f64 / 4_294_967_296.0) as f32
    }
}

/// Deterministic seed matching Mapbox `common.ts`.
const PARTICLE_SEED: u32 = 1_323_123_451;

/// Maximum particle count.
pub const MAX_PARTICLES: u32 = 16_000;

/// Generate the static particle vertex buffer (4 vertices per particle).
///
/// The buffer is created once and uploaded to the GPU.  Animation is
/// handled entirely in the shader.
pub fn generate_particle_vertices(count: u32) -> Vec<PrecipitationVertex> {
    let count = count.min(MAX_PARTICLES);
    let mut rng = Mulberry32::new(PARTICLE_SEED);
    let mut vertices = Vec::with_capacity((count * 4) as usize);

    let quad_uvs: [[f32; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];

    for i in 0..count {
        // Random position in [-1,1]^3.
        let px = rng.next() * 2.0 - 1.0;
        let py = rng.next() * 2.0 - 1.0;
        let pz = rng.next() * 2.0 - 1.0;

        // Per-particle randomness.
        let _random_val = rng.next();
        let vel_scale = rng.next();
        let cone_pitch = rng.next(); // [0,1) → scaled by aperture in shader
        let cone_heading = rng.next(); // [0,1) → scaled to [0,2π) in shader

        // Oscillation data (used by snow only).
        let osc_radius = rng.next();
        let osc_dir = if rng.next() > 0.5 { 1.0 } else { 0.0 };

        let index_ratio = i as f32 / count as f32;

        for uv in &quad_uvs {
            vertices.push(PrecipitationVertex {
                pos: [px, py, pz],
                uv: *uv,
                particle_data: [
                    // Snow uses index_ratio for thinning; rain uses random_val.
                    // We pack index_ratio into .x and random_val into .x as well
                    // — the shader picks the right interpretation via mode.
                    // Actually: rain uses .x as random for fragment thinning offset;
                    // snow uses .x as index ratio for vertex thinning.  We store
                    // index_ratio (it works for both).
                    index_ratio,
                    vel_scale,
                    cone_pitch,
                    cone_heading,
                ],
                oscillation_data: [osc_radius, osc_dir],
            });
        }
    }
    vertices
}

/// Generate the index buffer (two triangles per quad).
pub fn generate_particle_indices(count: u32) -> Vec<u32> {
    let count = count.min(MAX_PARTICLES);
    let mut indices = Vec::with_capacity((count * 6) as usize);
    for i in 0..count {
        let base = i * 4;
        indices.push(base);
        indices.push(base + 1);
        indices.push(base + 2);
        indices.push(base);
        indices.push(base + 2);
        indices.push(base + 3);
    }
    indices
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

/// The precipitation render pipeline (particles + vignette).
pub struct PrecipitationPipeline {
    /// Pipeline for instanced particle quads.
    pub particle_pipeline: wgpu::RenderPipeline,
    /// Pipeline for the fullscreen vignette overlay.
    pub vignette_pipeline: wgpu::RenderPipeline,
    /// Bind group layout for the uniform (group 0).
    pub uniform_bind_group_layout: wgpu::BindGroupLayout,
}

impl PrecipitationPipeline {
    /// Create both sub-pipelines.
    pub fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("precipitation_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/precipitation.wgsl").into()),
        });

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("precipitation_uniform_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            PrecipitationUniform,
                        >() as u64),
                    },
                    count: None,
                }],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("precipitation_pipeline_layout"),
            bind_group_layouts: &[Some(&uniform_bind_group_layout)],
            immediate_size: 0,
        });

        // Premultiplied alpha blending: src.ONE + dst.(1 - srcAlpha).
        let blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let color_target = wgpu::ColorTargetState {
            format: surface_format,
            blend: Some(blend),
            write_mask: wgpu::ColorWrites::ALL,
        };

        // --- Particle pipeline -------------------------------------------
        let particle_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("precipitation_particle_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(PrecipitationVertex::LAYOUT)],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(color_target.clone())],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None, // particles are double-sided
                ..Default::default()
            },
            // No depth test/write — particles are overlaid on the scene.
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // --- Vignette pipeline -------------------------------------------
        let vignette_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("precipitation_vignette_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_vignette"),
                buffers: &[], // fullscreen triangle from vertex_index
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_vignette"),
                targets: &[Some(color_target)],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            particle_pipeline,
            vignette_pipeline,
            uniform_bind_group_layout,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mulberry32_deterministic() {
        let mut rng1 = Mulberry32::new(PARTICLE_SEED);
        let mut rng2 = Mulberry32::new(PARTICLE_SEED);
        for _ in 0..100 {
            assert_eq!(rng1.next().to_bits(), rng2.next().to_bits());
        }
    }

    #[test]
    fn mulberry32_range() {
        let mut rng = Mulberry32::new(42);
        for _ in 0..10_000 {
            let v = rng.next();
            assert!((0.0..1.0).contains(&v), "value out of range: {v}");
        }
    }

    #[test]
    fn generate_vertices_correct_count() {
        let verts = generate_particle_vertices(100);
        assert_eq!(verts.len(), 400); // 4 vertices per particle
    }

    #[test]
    fn generate_indices_correct_count() {
        let indices = generate_particle_indices(100);
        assert_eq!(indices.len(), 600); // 6 indices per particle
    }

    #[test]
    fn generate_indices_valid_range() {
        let count = 50u32;
        let indices = generate_particle_indices(count);
        let max_vertex = count * 4;
        for &idx in &indices {
            assert!(idx < max_vertex, "index {idx} >= max {max_vertex}");
        }
    }

    #[test]
    fn particle_vertex_positions_in_range() {
        let verts = generate_particle_vertices(500);
        for v in &verts {
            for &c in &v.pos {
                assert!((-1.0..=1.0).contains(&c), "position out of [-1,1]: {c}");
            }
        }
    }

    #[test]
    fn max_particles_clamped() {
        let verts = generate_particle_vertices(MAX_PARTICLES + 1000);
        assert_eq!(verts.len(), (MAX_PARTICLES * 4) as usize);
    }

    #[test]
    fn precipitation_uniform_size_matches_shader() {
        // 2 mat4x4 (128) + 8 vec4 (128) = 256 bytes.
        assert_eq!(std::mem::size_of::<PrecipitationUniform>(), 256);
    }
}
