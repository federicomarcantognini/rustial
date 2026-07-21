//! Model render pipeline for 3D model instances with PBR materials and shadow mapping.

use crate::gpu::depth::DEPTH_FORMAT;
use crate::gpu::model_vertex::ModelVertex;
use crate::pipeline::uniforms::ViewProjUniform;
use bytemuck::{Pod, Zeroable};

/// GPU-side material uniform buffer matching `MaterialUniforms` in model.wgsl.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MaterialUniform {
    /// Linear RGBA base colour factor.
    pub base_color_factor: [f32; 4],
    /// Emissive factor (RGB) + emissive strength (W).
    pub emissive_factor: [f32; 4],
    /// Metallic factor `[0, 1]`.
    pub metallic_factor: f32,
    /// Roughness factor `[0, 1]`.
    pub roughness_factor: f32,
    /// Alpha cutoff for mask mode.
    pub alpha_cutoff: f32,
    /// Bitmask flags (see `MaterialFlags`).
    pub flags: u32,
}

/// Bit flags for `MaterialUniform::flags`.
pub struct MaterialFlags;

impl MaterialFlags {
    /// Base colour texture present.
    pub const HAS_BASE_COLOR_TEX: u32 = 1;
    /// Normal map texture present.
    pub const HAS_NORMAL_TEX: u32 = 2;
    /// Metallic-roughness texture present.
    pub const HAS_METALLIC_ROUGHNESS_TEX: u32 = 4;
    /// Ambient occlusion texture present.
    pub const HAS_OCCLUSION_TEX: u32 = 8;
    /// Emissive texture present.
    pub const HAS_EMISSIVE_TEX: u32 = 16;
    /// Alpha mask mode (discard below cutoff).
    pub const ALPHA_MASK: u32 = 32;
}

/// The model rendering pipeline with per-instance transforms, shadow maps,
/// and PBR material textures.
pub struct ModelPipeline {
    /// Render pipeline configured for model mesh drawing.
    pub pipeline: wgpu::RenderPipeline,
    /// Bind group layout for frame-global view-projection uniforms (group 0).
    pub uniform_bind_group_layout: wgpu::BindGroupLayout,
    /// Bind group layout for per-model transform uniforms (group 1).
    pub model_bind_group_layout: wgpu::BindGroupLayout,
    /// Bind group layout for shadow params + shadow maps (group 2).
    pub shadow_bind_group_layout: wgpu::BindGroupLayout,
    /// Bind group layout for PBR material uniforms + textures (group 3).
    pub material_bind_group_layout: wgpu::BindGroupLayout,
}

impl ModelPipeline {
    /// Create the model pipeline.
    pub fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("model_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/model.wgsl").into()),
        });

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("model_uniform_bgl"),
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

        let model_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("model_transform_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(64), // mat4x4<f32>
                    },
                    count: None,
                }],
            });

        let shadow_bind_group_layout =
            crate::pipeline::fill_extrusion_pipeline::FillExtrusionPipeline::shadow_bind_group_layout(device);

        let material_bind_group_layout = Self::material_bind_group_layout(device);

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("model_pipeline_layout"),
            bind_group_layouts: &[
                Some(&uniform_bind_group_layout),
                Some(&model_bind_group_layout),
                Some(&shadow_bind_group_layout),
                Some(&material_bind_group_layout),
            ],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("model_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[ModelVertex::layout()],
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
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            uniform_bind_group_layout,
            model_bind_group_layout,
            shadow_bind_group_layout,
            material_bind_group_layout,
        }
    }

    /// Create the bind group layout for PBR material (group 3).
    ///
    /// Layout:
    /// - binding 0: MaterialUniform buffer
    /// - binding 1: base_color_tex (texture_2d)
    /// - binding 2: normal_tex (texture_2d)
    /// - binding 3: metallic_roughness_tex (texture_2d)
    /// - binding 4: occlusion_tex (texture_2d)
    /// - binding 5: emissive_tex (texture_2d)
    /// - binding 6: material_sampler
    pub fn material_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model_material_bgl"),
            entries: &[
                // binding 0: MaterialUniform
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<MaterialUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                // binding 1: base_color_tex
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 2: normal_tex
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 3: metallic_roughness_tex
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 4: occlusion_tex
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 5: emissive_tex
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // binding 6: material_sampler
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn material_uniform_size_48_bytes() {
        assert_eq!(std::mem::size_of::<MaterialUniform>(), 48);
    }

    #[test]
    fn material_uniform_pod_zeroable() {
        let zero: MaterialUniform = bytemuck::Zeroable::zeroed();
        assert_eq!(zero.flags, 0);
        assert_eq!(zero.metallic_factor, 0.0);
    }

    #[test]
    fn material_flags_non_overlapping() {
        let all = MaterialFlags::HAS_BASE_COLOR_TEX
            | MaterialFlags::HAS_NORMAL_TEX
            | MaterialFlags::HAS_METALLIC_ROUGHNESS_TEX
            | MaterialFlags::HAS_OCCLUSION_TEX
            | MaterialFlags::HAS_EMISSIVE_TEX
            | MaterialFlags::ALPHA_MASK;
        assert_eq!(all.count_ones(), 6);
    }
}
