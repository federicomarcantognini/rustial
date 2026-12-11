//! Instanced camera-facing halo render pipeline.

use crate::gpu::depth::DEPTH_FORMAT;
use crate::gpu::halo_vertex::{HaloInstanceData, HaloVertex};
use crate::pipeline::uniforms::ViewProjUniform;

/// Depth pass used by halo overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HaloRenderPass {
    /// Draw with regular depth testing.
    DepthTest,
    /// Draw with regular depth testing plus renderer-selected depth bias.
    DepthBias,
    /// Draw above scene geometry.
    AlwaysOnTop,
}

/// Pipeline set for instanced camera-facing selection halos.
pub struct HaloPipeline {
    depth_test: wgpu::RenderPipeline,
    depth_bias: wgpu::RenderPipeline,
    always_on_top: wgpu::RenderPipeline,
    /// Bind group layout for frame-global uniforms.
    pub uniform_bind_group_layout: wgpu::BindGroupLayout,
}

impl HaloPipeline {
    /// Create the halo pipeline set.
    pub fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("halo_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/halo.wgsl").into()),
        });

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("halo_uniform_bgl"),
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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("halo_pipeline_layout"),
            bind_group_layouts: &[Some(&uniform_bind_group_layout)],
            immediate_size: 0,
        });

        let depth_test = create_halo_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "halo_depth_test_pipeline",
            wgpu::CompareFunction::LessEqual,
            wgpu::DepthBiasState::default(),
        );
        let depth_bias = create_halo_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "halo_depth_bias_pipeline",
            wgpu::CompareFunction::LessEqual,
            wgpu::DepthBiasState {
                constant: -1_000,
                slope_scale: 0.0,
                clamp: 0.0,
            },
        );
        let always_on_top = create_halo_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "halo_always_on_top_pipeline",
            wgpu::CompareFunction::Always,
            wgpu::DepthBiasState::default(),
        );

        Self {
            depth_test,
            depth_bias,
            always_on_top,
            uniform_bind_group_layout,
        }
    }

    /// Render pipeline for the requested halo depth pass.
    pub fn pipeline(&self, pass: HaloRenderPass) -> &wgpu::RenderPipeline {
        match pass {
            HaloRenderPass::DepthTest => &self.depth_test,
            HaloRenderPass::DepthBias => &self.depth_bias,
            HaloRenderPass::AlwaysOnTop => &self.always_on_top,
        }
    }
}

fn create_halo_pipeline(
    device: &wgpu::Device,
    surface_format: wgpu::TextureFormat,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    label: &'static str,
    depth_compare: wgpu::CompareFunction,
    depth_bias: wgpu::DepthBiasState,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(HaloVertex::layout()), Some(HaloInstanceData::layout())],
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
            bias: depth_bias,
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}
