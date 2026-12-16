//! Off-screen drape render pipeline.
//!
//! Renders flat vector geometry (fill, line, generic) into per-tile Rgba8
//! textures using an orthographic projection that maps tile geo-bounds to
//! the texture's UV space.  The resulting texture is then sampled by the
//! `terrain_drape.wgsl` shader when drawing terrain mesh tiles.

use crate::gpu::vector_vertex::VectorVertex;

/// Uniform for the drape off-screen pass: a single ortho projection matrix.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DrapeUniform {
    /// Orthographic projection mapping world X/Y to clip space.
    pub ortho_proj: [[f32; 4]; 4],
}

/// Drape off-screen pipeline (renders vector geometry into per-tile textures).
pub struct DrapePipeline {
    /// Render pipeline for the drape pass.
    pub pipeline: wgpu::RenderPipeline,
    /// Bind group layout for the drape ortho-projection uniform.
    pub uniform_bind_group_layout: wgpu::BindGroupLayout,
}

/// Drape-aware terrain pipeline (samples both imagery + drape textures).
pub struct DrapeTerrainPipeline {
    /// Render pipeline for terrain mesh with drape compositing.
    pub pipeline: wgpu::RenderPipeline,
    /// Same as [`Self::pipeline`] without depth writes, used while ground
    /// translucency is enabled.
    pub translucent_pipeline: wgpu::RenderPipeline,
    /// Bind group layout for frame-global uniforms (group 0).
    pub uniform_bind_group_layout: wgpu::BindGroupLayout,
    /// Bind group layout for terrain imagery texture + sampler (group 1).
    pub texture_bind_group_layout: wgpu::BindGroupLayout,
    /// Bind group layout for per-tile uniforms + elevation texture (group 2).
    pub tile_bind_group_layout: wgpu::BindGroupLayout,
    /// Bind group layout for per-tile drape texture + sampler (group 3).
    pub drape_bind_group_layout: wgpu::BindGroupLayout,
}

/// The off-screen drape texture format.
pub const DRAPE_TEXTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Default per-tile drape texture size (pixels per side).
pub const DRAPE_TEXTURE_SIZE: u32 = 512;

impl DrapePipeline {
    /// Create the off-screen drape pipeline.
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("drape_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/drape.wgsl").into()),
        });

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("drape_uniform_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<DrapeUniform>() as u64,
                        ),
                    },
                    count: None,
                }],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("drape_pipeline_layout"),
            bind_group_layouts: &[Some(&uniform_bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("drape_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(VectorVertex::layout())],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: DRAPE_TEXTURE_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None, // no culling for 2D drape geometry
                ..Default::default()
            },
            depth_stencil: None, // flat 2D rendering, no depth
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            uniform_bind_group_layout,
        }
    }
}

impl DrapeTerrainPipeline {
    /// Pipeline for the current ground mode: depth-writing when opaque,
    /// depth-read-only when ground translucency is enabled.
    pub fn select(&self, ground_translucent: bool) -> &wgpu::RenderPipeline {
        if ground_translucent {
            &self.translucent_pipeline
        } else {
            &self.pipeline
        }
    }

    /// Create the drape-aware terrain pipeline (4 bind groups).
    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        _terrain_uniform_bgl: &wgpu::BindGroupLayout,
        _terrain_texture_bgl: &wgpu::BindGroupLayout,
        _terrain_tile_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain_drape_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/terrain_drape.wgsl").into()),
        });

        // Re-use the terrain pipeline's first 3 bind group layouts.
        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("terrain_drape_uniform_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            crate::pipeline::uniforms::ViewProjUniform,
                        >() as u64),
                    },
                    count: None,
                }],
            });

        let texture_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("terrain_drape_texture_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            multisampled: false,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let tile_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("terrain_drape_tile_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            multisampled: false,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        },
                        count: None,
                    },
                ],
            });

        // Group 3: per-tile drape texture + sampler.
        let drape_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("terrain_drape_drape_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            multisampled: false,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain_drape_pipeline_layout"),
            bind_group_layouts: &[
                Some(&uniform_bind_group_layout),
                Some(&texture_bind_group_layout),
                Some(&tile_bind_group_layout),
                Some(&drape_bind_group_layout),
            ],
            immediate_size: 0,
        });

        use crate::gpu::depth::DEPTH_FORMAT;
        use crate::gpu::terrain_grid_vertex::TerrainGridVertex;

        let build_pipeline = |label: &'static str,
                              depth_write_enabled: bool,
                              depth_compare: wgpu::CompareFunction| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(TerrainGridVertex::layout())],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    // The ground is visible from below during subsurface orbit.
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(depth_write_enabled),
                    depth_compare: Some(depth_compare),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = build_pipeline("terrain_drape_pipeline", true, wgpu::CompareFunction::Less);
        let translucent_pipeline = build_pipeline(
            "terrain_drape_pipeline_translucent",
            false,
            wgpu::CompareFunction::LessEqual,
        );

        Self {
            pipeline,
            translucent_pipeline,
            uniform_bind_group_layout,
            texture_bind_group_layout,
            tile_bind_group_layout,
            drape_bind_group_layout,
        }
    }
}
