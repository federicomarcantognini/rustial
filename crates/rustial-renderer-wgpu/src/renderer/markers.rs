//! Marker vertex layout, geometry buckets, and the marker render pipeline.

use super::*;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct MarkerVertex {
    pub(super) position: [f32; 3],
    pub(super) local: [f32; 2],
    pub(super) color: [f32; 4],
    pub(super) glyph: f32,
}

pub(super) const MARKER_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 4] = [
    wgpu::VertexAttribute {
        offset: 0,
        shader_location: 0,
        format: wgpu::VertexFormat::Float32x3,
    },
    wgpu::VertexAttribute {
        offset: 12,
        shader_location: 1,
        format: wgpu::VertexFormat::Float32x2,
    },
    wgpu::VertexAttribute {
        offset: 20,
        shader_location: 2,
        format: wgpu::VertexFormat::Float32x4,
    },
    wgpu::VertexAttribute {
        offset: 36,
        shader_location: 3,
        format: wgpu::VertexFormat::Float32,
    },
];

impl MarkerVertex {
    pub(super) fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<MarkerVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &MARKER_VERTEX_ATTRIBUTES,
        }
    }
}

#[derive(Default)]
pub(super) struct MarkerGeometry {
    pub(super) vertices: Vec<MarkerVertex>,
    pub(super) indices: Vec<u32>,
}

#[derive(Default)]
pub(super) struct MarkerGeometrySet {
    pub(super) depth_test_opaque: MarkerGeometry,
    pub(super) depth_test_blend: MarkerGeometry,
    pub(super) depth_bias_opaque: MarkerGeometry,
    pub(super) depth_bias_blend: MarkerGeometry,
    pub(super) always_on_top: MarkerGeometry,
}

impl MarkerGeometrySet {
    pub(super) fn geometry_mut(&mut self, pass: MarkerRenderPass) -> &mut MarkerGeometry {
        match pass {
            MarkerRenderPass::DepthTestOpaque => &mut self.depth_test_opaque,
            MarkerRenderPass::DepthTestBlend => &mut self.depth_test_blend,
            MarkerRenderPass::DepthBiasOpaque => &mut self.depth_bias_opaque,
            MarkerRenderPass::DepthBiasBlend => &mut self.depth_bias_blend,
            MarkerRenderPass::AlwaysOnTop => &mut self.always_on_top,
        }
    }
}

pub(super) struct MarkerBuildItem {
    pub(super) anchor: DVec3,
    pub(super) right: DVec3,
    pub(super) up: DVec3,
    pub(super) half_width: f64,
    pub(super) half_height: f64,
    pub(super) color: [f32; 4],
    pub(super) glyph: f32,
    pub(super) pass: MarkerRenderPass,
    pub(super) distance_sq: f64,
}

pub(super) struct MarkerPipeline {
    pub(super) depth_test_opaque: wgpu::RenderPipeline,
    pub(super) depth_test_blend: wgpu::RenderPipeline,
    pub(super) depth_bias_opaque: wgpu::RenderPipeline,
    pub(super) depth_bias_blend: wgpu::RenderPipeline,
    pub(super) always_on_top: wgpu::RenderPipeline,
    pub(super) uniform_bind_group_layout: wgpu::BindGroupLayout,
}

impl MarkerPipeline {
    pub(super) fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("marker_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/marker.wgsl").into()),
        });
        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("marker_uniform_bgl"),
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
            label: Some("marker_pipeline_layout"),
            bind_group_layouts: &[Some(&uniform_bind_group_layout)],
            immediate_size: 0,
        });
        let depth_test_opaque = create_marker_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "marker_depth_test_opaque_pipeline",
            wgpu::CompareFunction::LessEqual,
            wgpu::DepthBiasState::default(),
            true,
            None,
        );
        let depth_test_blend = create_marker_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "marker_depth_test_blend_pipeline",
            wgpu::CompareFunction::LessEqual,
            wgpu::DepthBiasState::default(),
            false,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );
        let depth_bias_opaque = create_marker_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "marker_depth_bias_opaque_pipeline",
            wgpu::CompareFunction::LessEqual,
            wgpu::DepthBiasState {
                constant: -1_000,
                slope_scale: 0.0,
                clamp: 0.0,
            },
            true,
            None,
        );
        let depth_bias_blend = create_marker_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "marker_depth_bias_blend_pipeline",
            wgpu::CompareFunction::LessEqual,
            wgpu::DepthBiasState {
                constant: -1_000,
                slope_scale: 0.0,
                clamp: 0.0,
            },
            false,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );
        let always_on_top = create_marker_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "marker_always_on_top_pipeline",
            wgpu::CompareFunction::Always,
            wgpu::DepthBiasState::default(),
            false,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );
        Self {
            depth_test_opaque,
            depth_test_blend,
            depth_bias_opaque,
            depth_bias_blend,
            always_on_top,
            uniform_bind_group_layout,
        }
    }

    pub(super) fn pipeline(&self, pass: MarkerRenderPass) -> &wgpu::RenderPipeline {
        match pass {
            MarkerRenderPass::DepthTestOpaque => &self.depth_test_opaque,
            MarkerRenderPass::DepthTestBlend => &self.depth_test_blend,
            MarkerRenderPass::DepthBiasOpaque => &self.depth_bias_opaque,
            MarkerRenderPass::DepthBiasBlend => &self.depth_bias_blend,
            MarkerRenderPass::AlwaysOnTop => &self.always_on_top,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn create_marker_pipeline(
    device: &wgpu::Device,
    surface_format: wgpu::TextureFormat,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    label: &'static str,
    depth_compare: wgpu::CompareFunction,
    depth_bias: wgpu::DepthBiasState,
    depth_write_enabled: bool,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(MarkerVertex::layout())],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: surface_format,
                blend,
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
            format: crate::gpu::depth::DEPTH_FORMAT,
            depth_write_enabled: Some(depth_write_enabled),
            depth_compare: Some(depth_compare),
            stencil: wgpu::StencilState::default(),
            bias: depth_bias,
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}
