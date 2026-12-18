//! Shader-drawn construction grid pipeline.

use crate::gpu::depth::DEPTH_FORMAT;
use crate::pipeline::uniforms::ViewProjUniform;
use rustial_engine::{OverlayDepthPolicy, CONSTRUCTION_GRID_SHADER_PARAM_ROWS};

/// Size in bytes of the per-grid uniform block.
pub const CONSTRUCTION_GRID_UNIFORM_SIZE: u64 = (CONSTRUCTION_GRID_SHADER_PARAM_ROWS * 16) as u64;

/// Pipeline set for construction grids, one per [`OverlayDepthPolicy`].
pub struct ConstructionGridPipeline {
    depth_test: wgpu::RenderPipeline,
    depth_bias: wgpu::RenderPipeline,
    always_on_top: wgpu::RenderPipeline,
    /// Bind group layout for frame-global uniforms (group 0).
    pub view_bind_group_layout: wgpu::BindGroupLayout,
    /// Bind group layout for the per-grid uniform block (group 1).
    pub grid_bind_group_layout: wgpu::BindGroupLayout,
}

impl ConstructionGridPipeline {
    /// Create the construction grid pipeline set.
    pub fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("construction_grid_shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/construction_grid.wgsl").into(),
            ),
        });

        let uniform_layout = |label: &'static str, size: u64| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size),
                    },
                    count: None,
                }],
            })
        };
        let view_bind_group_layout = uniform_layout(
            "construction_grid_view_bgl",
            std::mem::size_of::<ViewProjUniform>() as u64,
        );
        let grid_bind_group_layout =
            uniform_layout("construction_grid_bgl", CONSTRUCTION_GRID_UNIFORM_SIZE);

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("construction_grid_pipeline_layout"),
            bind_group_layouts: &[Some(&view_bind_group_layout), Some(&grid_bind_group_layout)],
            immediate_size: 0,
        });

        let create = |label: &'static str, compare, bias| {
            create_pipeline(
                device,
                surface_format,
                &shader,
                &layout,
                label,
                compare,
                bias,
            )
        };
        Self {
            depth_test: create(
                "construction_grid_depth_test_pipeline",
                wgpu::CompareFunction::LessEqual,
                wgpu::DepthBiasState::default(),
            ),
            depth_bias: create(
                "construction_grid_depth_bias_pipeline",
                wgpu::CompareFunction::LessEqual,
                wgpu::DepthBiasState {
                    constant: -1_000,
                    slope_scale: 0.0,
                    clamp: 0.0,
                },
            ),
            always_on_top: create(
                "construction_grid_always_on_top_pipeline",
                wgpu::CompareFunction::Always,
                wgpu::DepthBiasState::default(),
            ),
            view_bind_group_layout,
            grid_bind_group_layout,
        }
    }

    /// Render pipeline for `depth`.
    pub fn pipeline(&self, depth: OverlayDepthPolicy) -> &wgpu::RenderPipeline {
        match depth {
            OverlayDepthPolicy::DepthTest => &self.depth_test,
            OverlayDepthPolicy::DepthTestWithBias => &self.depth_bias,
            OverlayDepthPolicy::AlwaysOnTop => &self.always_on_top,
        }
    }
}

fn create_pipeline(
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
            buffers: &[],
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
