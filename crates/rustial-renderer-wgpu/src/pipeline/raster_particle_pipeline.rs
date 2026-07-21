//! Raster-particle flow-field GPU pipeline.
//!
//! Visualises a [`FlowField`](rustial_engine::FlowField) (wind / ocean
//! current data) as animated GPU particles that leave fading trails.
//!
//! ## Architecture
//!
//! Four sub-passes per frame, each with its own render / compute pipeline:
//!
//! | # | Pass | Kind | Purpose |
//! |---|------|------|---------|
//! | 1 | Fade | Render | Blit previous trail texture with reduced opacity. |
//! | 2 | Draw | Render | Draw point-size particles onto the trail texture. |
//! | 3 | Advect | Compute | Euler-step positions via velocity texture. |
//! | 4 | Composite | Render | Sample trail texture, blend onto scene surface. |
//!
//! Particle positions live in a storage buffer (`vec2<f32>` per particle).
//! The velocity field is uploaded as an `Rg32Float` texture.

use bytemuck::{Pod, Zeroable};

// ---------------------------------------------------------------------------
// GPU uniform
// ---------------------------------------------------------------------------

/// GPU-side uniform for `raster_particle.wgsl`.
///
/// Must match the WGSL `RasterParticleUniforms` struct byte-for-byte.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RasterParticleUniform {
    /// xy = velocity texture (w, h), z = max_speed, w = time (seconds).
    pub velocity_params: [f32; 4],
    /// x = speed_factor, y = fade_opacity, z = reset_rate, w = particle_size.
    pub anim_params: [f32; 4],
    /// Particle colour (linear RGBA, premultiplied alpha).
    pub color: [f32; 4],
    /// x = particle_count, y = trail_width, z = trail_height, w = rand_seed.
    pub info: [f32; 4],
}

impl Default for RasterParticleUniform {
    fn default() -> Self {
        Self {
            velocity_params: [0.0; 4],
            anim_params: [0.25, 0.96, 0.004, 2.0],
            color: [1.0, 1.0, 1.0, 1.0],
            info: [4096.0, 512.0, 512.0, 0.0],
        }
    }
}

// ---------------------------------------------------------------------------
// Initial particle positions (deterministic)
// ---------------------------------------------------------------------------

/// Generate initial random particle positions in `[0,1]^2`.
pub fn generate_initial_positions(count: u32) -> Vec<[f32; 2]> {
    let mut positions = Vec::with_capacity(count as usize);
    for i in 0..count {
        let x = esgsta_hash_f32(2 * i);
        let y = esgsta_hash_f32(2 * i + 1);
        positions.push([x, y]);
    }
    positions
}

/// Deterministic hash from Mapbox `esgtsaHash` (produces [0,1]).
fn esgsta_hash_f32(i: u32) -> f32 {
    let mut x = i.wrapping_mul(0x9E3779B9);
    x = (x ^ (x >> 16)).wrapping_mul(0x45D9F3B);
    x = (x ^ (x >> 16)).wrapping_mul(0x45D9F3B);
    x ^= x >> 16;
    (x as f64 / u32::MAX as f64) as f32
}

// ---------------------------------------------------------------------------
// Trail texture dimensions
// ---------------------------------------------------------------------------

/// Default trail texture resolution.
pub const TRAIL_TEXTURE_SIZE: u32 = 512;

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

/// The complete raster-particle pipeline set.
pub struct RasterParticlePipeline {
    // Bind group layouts -----------------------------------------------
    /// Uniform buffer bind group layout (group 0, shared by all passes).
    pub uniform_bgl: wgpu::BindGroupLayout,
    /// Texture + sampler bind group layout (group 1, for fade / composite).
    pub texture_bgl: wgpu::BindGroupLayout,
    /// Velocity texture + sampler + storage buffer (group 1+2 for draw / advect).
    pub velocity_bgl: wgpu::BindGroupLayout,
    /// Storage buffer bind group layout (group 2 for draw, read-only).
    pub storage_ro_bgl: wgpu::BindGroupLayout,
    /// Storage buffer bind group layout (group 2 for advect, read-write).
    pub storage_rw_bgl: wgpu::BindGroupLayout,

    // Render pipelines -------------------------------------------------
    /// Pass 1: fade trail (fullscreen triangle).
    pub fade_pipeline: wgpu::RenderPipeline,
    /// Pass 2: draw particles as points onto trail texture.
    pub draw_pipeline: wgpu::RenderPipeline,
    /// Pass 3: compute advection.
    pub advect_pipeline: wgpu::ComputePipeline,
    /// Pass 4: composite trail onto scene (fullscreen triangle).
    pub composite_pipeline: wgpu::RenderPipeline,
}

impl RasterParticlePipeline {
    /// Create all sub-pipelines for the raster-particle feature.
    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        trail_format: wgpu::TextureFormat,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("raster_particle_shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/raster_particle.wgsl").into(),
            ),
        });

        // -- Bind group layouts -------------------------------------------

        // Group 0: uniform buffer (shared by ALL passes).
        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rp_uniform_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(
                        std::mem::size_of::<RasterParticleUniform>() as u64,
                    ),
                },
                count: None,
            }],
        });

        // Group 1 (texture + sampler): used by fade, draw, advect, composite.
        let texture_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rp_texture_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT
                        | wgpu::ShaderStages::VERTEX
                        | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT
                        | wgpu::ShaderStages::VERTEX
                        | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        // Velocity texture BGL: Rg32Float is non-filterable on most adapters,
        // so the sampler and sample type must be NonFiltering.
        let velocity_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rp_velocity_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT
                        | wgpu::ShaderStages::VERTEX
                        | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT
                        | wgpu::ShaderStages::VERTEX
                        | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        // Group 2: storage buffer (read-only for draw pass).
        let storage_ro_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rp_storage_ro_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        // Group 2: storage buffer (read-write for advect compute pass).
        let storage_rw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rp_storage_rw_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        // -- Pipeline layouts ---------------------------------------------

        // Fade & composite: group0=uniform, group1=texture.
        let fade_composite_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rp_fade_composite_layout"),
                bind_group_layouts: &[Some(&uniform_bgl), Some(&texture_bgl)],
                immediate_size: 0,
            });

        // Draw: group0=uniform, group1=velocity_texture, group2=storage(ro).
        let draw_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rp_draw_layout"),
            bind_group_layouts: &[
                Some(&uniform_bgl),
                Some(&velocity_bgl),
                Some(&storage_ro_bgl),
            ],
            immediate_size: 0,
        });

        // Advect: group0=uniform, group1=velocity_texture, group2=storage(rw).
        let advect_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rp_advect_layout"),
            bind_group_layouts: &[
                Some(&uniform_bgl),
                Some(&velocity_bgl),
                Some(&storage_rw_bgl),
            ],
            immediate_size: 0,
        });

        // -- Blend state for trail compositing (premultiplied alpha) ------
        let alpha_blend = wgpu::BlendState {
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

        // -- Pass 1: Fade pipeline ----------------------------------------
        let fade_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rp_fade_pipeline"),
            layout: Some(&fade_composite_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fade"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_fade"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: trail_format,
                    blend: None, // overwrite — no blending for fade
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // -- Pass 2: Draw pipeline (point primitives) ---------------------
        let draw_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rp_draw_pipeline"),
            layout: Some(&draw_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_draw"),
                buffers: &[], // positions from storage buffer
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_draw"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: trail_format,
                    blend: Some(alpha_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::PointList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // -- Pass 3: Advect compute pipeline ------------------------------
        let advect_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rp_advect_pipeline"),
            layout: Some(&advect_layout),
            module: &shader,
            entry_point: Some("cs_advect"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // -- Pass 4: Composite pipeline -----------------------------------
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rp_composite_pipeline"),
            layout: Some(&fade_composite_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_composite"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_composite"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(alpha_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            uniform_bgl,
            texture_bgl,
            velocity_bgl,
            storage_ro_bgl,
            storage_rw_bgl,
            fade_pipeline,
            draw_pipeline,
            advect_pipeline,
            composite_pipeline,
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_size_is_64_bytes() {
        // 4 × vec4 (4 × 16 bytes) = 64 bytes.
        assert_eq!(std::mem::size_of::<RasterParticleUniform>(), 64);
    }

    #[test]
    fn initial_positions_count() {
        let pos = generate_initial_positions(1024);
        assert_eq!(pos.len(), 1024);
    }

    #[test]
    fn initial_positions_in_range() {
        let pos = generate_initial_positions(4096);
        for p in &pos {
            assert!(
                (0.0..=1.0).contains(&p[0]) && (0.0..=1.0).contains(&p[1]),
                "position out of [0,1]: {:?}",
                p
            );
        }
    }

    #[test]
    fn initial_positions_deterministic() {
        let a = generate_initial_positions(512);
        let b = generate_initial_positions(512);
        assert_eq!(a, b);
    }

    #[test]
    fn default_uniform_fade_in_range() {
        let u = RasterParticleUniform::default();
        assert!(u.anim_params[1] > 0.0 && u.anim_params[1] <= 1.0);
    }
}
