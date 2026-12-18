//! Textured sprite-icon pipeline for placed symbols.

use crate::gpu::depth::DEPTH_FORMAT;
use crate::gpu::symbol_icon_vertex::SymbolIconVertex;

/// WGPU pipeline for color and SDF symbol icons.
pub struct SymbolIconPipeline {
    /// Render pipeline for icon quads.
    pub pipeline: wgpu::RenderPipeline,
    /// Always-on-top pipeline used for the dim fallback beneath occluded icons.
    pub occlusion_pipeline: wgpu::RenderPipeline,
    /// Bind group layout for the icon texture and sampler.
    pub texture_bind_group_layout: wgpu::BindGroupLayout,
}

impl SymbolIconPipeline {
    /// Create the icon pipeline using the symbol renderer's frame uniform layout.
    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        uniform_bind_group_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("symbol_icon_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/symbol_icon.wgsl").into()),
        });
        let texture_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("symbol_icon_texture_bgl"),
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
            label: Some("symbol_icon_pipeline_layout"),
            bind_group_layouts: &[
                Some(uniform_bind_group_layout),
                Some(&texture_bind_group_layout),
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
                    buffers: &[Some(SymbolIconVertex::layout())],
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
        let pipeline = create_pipeline(
            "symbol_icon_pipeline",
            Some(wgpu::CompareFunction::LessEqual),
        );
        let occlusion_pipeline = create_pipeline(
            "symbol_icon_occlusion_pipeline",
            Some(wgpu::CompareFunction::Always),
        );
        Self {
            pipeline,
            occlusion_pipeline,
            texture_bind_group_layout,
        }
    }
}
