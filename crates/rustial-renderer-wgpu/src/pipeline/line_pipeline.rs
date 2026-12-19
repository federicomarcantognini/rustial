//! Dedicated line render pipeline with dash-pattern support.

use bytemuck::{Pod, Zeroable};

use crate::gpu::depth::DEPTH_FORMAT;
use crate::gpu::line_vertex::LineVertex;
use crate::gpu::VertexLayout;
use crate::pipeline::uniforms::ViewProjUniform;
use rustial_engine::OverlayDepthPolicy;

/// Per-batch line style uniform shared by the solid and patterned line
/// shaders.
///
/// Line style is a property of each line layer, so it lives in its own
/// small per-batch buffer instead of the frame-global `ViewProjUniform`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LineStyleUniform {
    /// `[first_dash, first_gap, cap_round, 0]` in projected metres.
    pub params: [f32; 4],
    /// First four projected-metre dash/gap lengths.
    pub dash_pattern_0: [f32; 4],
    /// Next four projected-metre dash/gap lengths.
    pub dash_pattern_1: [f32; 4],
    /// `[entry_count, flow_speed_mps, animation_time_seconds, 0]`.
    pub animation: [f32; 4],
    /// `[billboard_enabled, logical_size_px, physical_viewport_width, physical_viewport_height]`.
    pub arrow: [f32; 4],
    /// X is physical pixels per logical pixel.
    pub arrow_viewport: [f32; 4],
}

/// The dedicated line rendering pipeline.
///
/// Uses a specialised vertex format with per-vertex distance-along-line
/// data for GPU-evaluated dash patterns. Group 0 is the frame-global
/// view-projection uniform; group 1 is the per-batch [`LineStyleUniform`].
pub struct LinePipeline {
    depth_test: wgpu::RenderPipeline,
    depth_bias: wgpu::RenderPipeline,
    always_on_top: wgpu::RenderPipeline,
    /// Bind group layout (group 0) for the frame-global view-projection uniform.
    pub uniform_bind_group_layout: wgpu::BindGroupLayout,
    /// Bind group layout (group 1) for the per-batch [`LineStyleUniform`].
    pub style_bind_group_layout: wgpu::BindGroupLayout,
}

impl LinePipeline {
    /// Create the line pipeline.
    pub fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("line_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/line.wgsl").into()),
        });

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("line_uniform_bgl"),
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

        let style_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("line_style_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<LineStyleUniform>() as u64,
                        ),
                    },
                    count: None,
                }],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("line_pipeline_layout"),
            bind_group_layouts: &[
                Some(&uniform_bind_group_layout),
                Some(&style_bind_group_layout),
            ],
            immediate_size: 0,
        });

        let depth_test = create_line_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "line_pipeline",
            OverlayDepthPolicy::DepthTest,
        );
        let depth_bias = create_line_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "line_depth_bias_pipeline",
            OverlayDepthPolicy::DepthTestWithBias,
        );
        let always_on_top = create_line_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "line_always_on_top_pipeline",
            OverlayDepthPolicy::AlwaysOnTop,
        );

        Self {
            depth_test,
            depth_bias,
            always_on_top,
            uniform_bind_group_layout,
            style_bind_group_layout,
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

pub(crate) fn line_depth_settings(
    policy: OverlayDepthPolicy,
) -> (wgpu::CompareFunction, wgpu::DepthBiasState) {
    match policy {
        OverlayDepthPolicy::DepthTest => {
            (wgpu::CompareFunction::Less, wgpu::DepthBiasState::default())
        }
        OverlayDepthPolicy::DepthTestWithBias => (
            wgpu::CompareFunction::LessEqual,
            wgpu::DepthBiasState {
                constant: -1_000,
                slope_scale: 0.0,
                clamp: 0.0,
            },
        ),
        OverlayDepthPolicy::AlwaysOnTop => (
            wgpu::CompareFunction::Always,
            wgpu::DepthBiasState::default(),
        ),
    }
}

fn create_line_pipeline(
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
            buffers: &[Some(LineVertex::layout())],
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_depth_settings_cover_overlay_policies() {
        assert_eq!(
            line_depth_settings(OverlayDepthPolicy::DepthTest).0,
            wgpu::CompareFunction::Less
        );
        assert_eq!(
            line_depth_settings(OverlayDepthPolicy::DepthTestWithBias).0,
            wgpu::CompareFunction::LessEqual
        );
        assert_eq!(
            line_depth_settings(OverlayDepthPolicy::AlwaysOnTop).0,
            wgpu::CompareFunction::Always
        );
        assert_eq!(
            line_depth_settings(OverlayDepthPolicy::DepthTestWithBias)
                .1
                .constant,
            -1_000
        );
    }
}
