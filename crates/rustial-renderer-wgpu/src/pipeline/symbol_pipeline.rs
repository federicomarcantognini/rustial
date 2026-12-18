//! SDF symbol / text render pipeline.
//!
//! Renders placed text glyphs from an SDF atlas texture. Sprite icons use the
//! separate [`super::symbol_icon_pipeline`] pipeline. This pipeline requires
//! two bind groups:
//!
//! - Group 0: view-projection uniforms (shared).
//! - Group 1: SDF atlas texture + sampler.

use crate::gpu::depth::DEPTH_FORMAT;
use crate::gpu::symbol_vertex::SymbolVertex;
use crate::gpu::VertexLayout;
use crate::pipeline::uniforms::ViewProjUniform;

/// The SDF symbol rendering pipeline.
pub struct SymbolPipeline {
    /// Render pipeline configured for SDF symbol drawing.
    pub pipeline: wgpu::RenderPipeline,
    /// Always-on-top pipeline used for the dim fallback beneath occluded labels.
    pub occlusion_pipeline: wgpu::RenderPipeline,
    /// Bind group layout for frame-global view-projection uniforms (group 0).
    pub uniform_bind_group_layout: wgpu::BindGroupLayout,
    /// Bind group layout for the SDF atlas texture + sampler (group 1).
    pub atlas_bind_group_layout: wgpu::BindGroupLayout,
}

impl SymbolPipeline {
    /// Create the symbol pipeline.
    pub fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("symbol_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/symbol.wgsl").into()),
        });

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("symbol_uniform_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<ViewProjUniform>() as u64,
                        ),
                    },
                    count: None,
                }],
            });

        let atlas_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("symbol_atlas_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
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
            label: Some("symbol_pipeline_layout"),
            bind_group_layouts: &[
                Some(&uniform_bind_group_layout),
                Some(&atlas_bind_group_layout),
            ],
            immediate_size: 0,
        });

        let create_pipeline = |label, depth_compare| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(SymbolVertex::layout())],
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
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = create_pipeline("symbol_pipeline", Some(wgpu::CompareFunction::Less));
        let occlusion_pipeline = create_pipeline(
            "symbol_occlusion_pipeline",
            Some(wgpu::CompareFunction::Always),
        );

        Self {
            pipeline,
            occlusion_pipeline,
            uniform_bind_group_layout,
            atlas_bind_group_layout,
        }
    }
}
