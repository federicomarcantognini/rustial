//! Render pipelines for 3D model primitives.

use crate::gpu::depth::DEPTH_FORMAT;
use crate::gpu::model_vertex::ModelVertex;
use crate::pipeline::uniforms::ViewProjUniform;
use bytemuck::{Pod, Zeroable};
use rustial_engine::AlphaMode;

/// Camera-relative primitive transform and its inverse-transpose linear part.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ModelTransformUniform {
    /// Engine-provided camera-relative primitive transform.
    pub transform: [[f32; 4]; 4],
    /// Inverse-transpose linear transform used for correct world normals.
    pub normal_matrix: [[f32; 4]; 4],
}

/// GPU-side material uniform buffer matching `MaterialUniforms` in model.wgsl.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MaterialUniform {
    /// Linear RGBA base colour factor.
    pub base_color_factor: [f32; 4],
    /// Emissive factor (RGB) + emissive strength (W).
    pub emissive_factor: [f32; 4],
    /// Ambient RGB and padding.
    pub ambient_factor: [f32; 4],
    /// Specular RGB and padding.
    pub specular_factor: [f32; 4],
    /// Metallic, roughness, alpha cutoff, and optional source shininess.
    pub surface: [f32; 4],
    /// Material feature flags followed by padding.
    pub flags: [u32; 4],
}

/// Bit flags for [`MaterialUniform`].
pub struct MaterialFlags;

impl MaterialFlags {
    /// Base colour texture present.
    pub const HAS_BASE_COLOR_TEX: u32 = 1 << 0;
    /// Normal texture present.
    pub const HAS_NORMAL_TEX: u32 = 1 << 1;
    /// Metallic-roughness texture present.
    pub const HAS_METALLIC_ROUGHNESS_TEX: u32 = 1 << 2;
    /// Occlusion texture present.
    pub const HAS_OCCLUSION_TEX: u32 = 1 << 3;
    /// Emissive texture present.
    pub const HAS_EMISSIVE_TEX: u32 = 1 << 4;
    /// Ambient texture present.
    pub const HAS_AMBIENT_TEX: u32 = 1 << 5;
    /// Specular texture present.
    pub const HAS_SPECULAR_TEX: u32 = 1 << 6;
    /// Shininess texture present.
    pub const HAS_SHININESS_TEX: u32 = 1 << 7;
    /// Opacity texture present.
    pub const HAS_OPACITY_TEX: u32 = 1 << 8;
    /// Alpha-mask mode.
    pub const ALPHA_MASK: u32 = 1 << 9;
    /// Alpha-blend mode.
    pub const ALPHA_BLEND: u32 = 1 << 10;
    /// Material is visible from both sides.
    pub const DOUBLE_SIDED: u32 = 1 << 11;
}

/// Model render variants required by material alpha and sidedness semantics.
pub struct ModelPipeline {
    opaque: wgpu::RenderPipeline,
    opaque_double_sided: wgpu::RenderPipeline,
    mask: wgpu::RenderPipeline,
    mask_double_sided: wgpu::RenderPipeline,
    blend: wgpu::RenderPipeline,
    blend_double_sided: wgpu::RenderPipeline,
    /// Bind group layout for frame-global uniforms.
    pub uniform_bind_group_layout: wgpu::BindGroupLayout,
    /// Bind group layout for per-draw transforms.
    pub model_bind_group_layout: wgpu::BindGroupLayout,
    /// Bind group layout for shadow parameters.
    pub shadow_bind_group_layout: wgpu::BindGroupLayout,
    /// Bind group layout for material uniforms and textures.
    pub material_bind_group_layout: wgpu::BindGroupLayout,
}

impl ModelPipeline {
    /// Create all model pipeline variants.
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
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            ModelTransformUniform,
                        >() as u64),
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
        let create = |label: &str, double_sided: bool, blending: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(ModelVertex::layout())],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend: blending.then_some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: (!double_sided).then_some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(!blending),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            opaque: create("model_opaque_pipeline", false, false),
            opaque_double_sided: create("model_opaque_double_sided_pipeline", true, false),
            mask: create("model_mask_pipeline", false, false),
            mask_double_sided: create("model_mask_double_sided_pipeline", true, false),
            blend: create("model_blend_pipeline", false, true),
            blend_double_sided: create("model_blend_double_sided_pipeline", true, true),
            uniform_bind_group_layout,
            model_bind_group_layout,
            shadow_bind_group_layout,
            material_bind_group_layout,
        }
    }

    /// Return the render state matching a material.
    pub fn pipeline_for(&self, alpha: AlphaMode, double_sided: bool) -> &wgpu::RenderPipeline {
        match (alpha, double_sided) {
            (AlphaMode::Opaque, false) => &self.opaque,
            (AlphaMode::Opaque, true) => &self.opaque_double_sided,
            (AlphaMode::Mask, false) => &self.mask,
            (AlphaMode::Mask, true) => &self.mask_double_sided,
            (AlphaMode::Blend, false) => &self.blend,
            (AlphaMode::Blend, true) => &self.blend_double_sided,
        }
    }

    fn material_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        let mut entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(
                    std::mem::size_of::<MaterialUniform>() as u64
                ),
            },
            count: None,
        }];
        entries.extend((1..=9).map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }));
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 10,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model_material_bgl"),
            entries: &entries,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn material_uniform_is_96_bytes() {
        assert_eq!(std::mem::size_of::<MaterialUniform>(), 96);
    }

    #[test]
    fn transform_uniform_is_two_matrices() {
        assert_eq!(
            std::mem::size_of::<ModelTransformUniform>(),
            2 * std::mem::size_of::<[[f32; 4]; 4]>()
        );
    }
}
