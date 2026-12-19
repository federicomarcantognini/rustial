//! Dedicated line-pattern render pipeline with repeating texture sampling.

use crate::gpu::depth::DEPTH_FORMAT;
use crate::gpu::line_pattern_vertex::LinePatternVertex;
use crate::gpu::VertexLayout;
use crate::pipeline::line_pipeline::{line_depth_settings, LineStyleUniform};
use crate::pipeline::uniforms::ViewProjUniform;
use rustial_engine::OverlayDepthPolicy;

/// The line-pattern rendering pipeline.
///
/// Uses a two-group bind layout:
/// - Group 0: frame-global view-projection uniform (binding 0)
/// - Group 1: pattern texture (binding 0) + sampler (binding 1) +
///   per-batch [`LineStyleUniform`] (binding 2)
pub struct LinePatternPipeline {
    depth_test: wgpu::RenderPipeline,
    depth_bias: wgpu::RenderPipeline,
    always_on_top: wgpu::RenderPipeline,
    /// Bind group layout (group 0) for the frame-global view-projection uniform.
    pub uniform_bind_group_layout: wgpu::BindGroupLayout,
    /// Bind group layout (group 1) for per-batch pattern texture, sampler
    /// and line style.
    pub texture_bind_group_layout: wgpu::BindGroupLayout,
}

impl LinePatternPipeline {
    /// Create the line-pattern pipeline.
    pub fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("line_pattern_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/line_pattern.wgsl").into()),
        });

        // Group 0: frame-global view-projection uniform (same as solid line).
        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("line_pattern_uniform_bgl"),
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

        // Group 1: per-batch pattern texture + sampler + line style.
        let texture_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("line_pattern_texture_bgl"),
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                                LineStyleUniform,
                            >()
                                as u64),
                        },
                        count: None,
                    },
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("line_pattern_pipeline_layout"),
            bind_group_layouts: &[
                Some(&uniform_bind_group_layout),
                Some(&texture_bind_group_layout),
            ],
            immediate_size: 0,
        });

        let depth_test = create_line_pattern_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "line_pattern_pipeline",
            OverlayDepthPolicy::DepthTest,
        );
        let depth_bias = create_line_pattern_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "line_pattern_depth_bias_pipeline",
            OverlayDepthPolicy::DepthTestWithBias,
        );
        let always_on_top = create_line_pattern_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "line_pattern_always_on_top_pipeline",
            OverlayDepthPolicy::AlwaysOnTop,
        );

        Self {
            depth_test,
            depth_bias,
            always_on_top,
            uniform_bind_group_layout,
            texture_bind_group_layout,
        }
    }

    /// Render pipeline selected for the requested overlay depth policy.
    pub fn pipeline(&self, policy: OverlayDepthPolicy) -> &wgpu::RenderPipeline {
        match policy {
            OverlayDepthPolicy::DepthTest => &self.depth_test,
            OverlayDepthPolicy::DepthTestWithBias => &self.depth_bias,
            OverlayDepthPolicy::AlwaysOnTop => &self.always_on_top,
        }
    }
}

fn create_line_pattern_pipeline(
    device: &wgpu::Device,
    surface_format: wgpu::TextureFormat,
    shader: &wgpu::ShaderModule,
    pipeline_layout: &wgpu::PipelineLayout,
    label: &'static str,
    policy: OverlayDepthPolicy,
) -> wgpu::RenderPipeline {
    let (depth_compare, bias) = line_depth_settings(policy);
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(pipeline_layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(LinePatternVertex::layout())],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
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
            depth_compare: Some(depth_compare),
            stencil: wgpu::StencilState::default(),
            bias,
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}
