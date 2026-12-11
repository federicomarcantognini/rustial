//! Vertex type for 3D model rendering.

use bytemuck::{Pod, Zeroable};

/// A primitive vertex expanded with each material texture's selected UV set.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ModelVertex {
    /// Position in model space.
    pub position: [f32; 3],
    /// Vertex normal.
    pub normal: [f32; 3],
    /// Linear RGBA vertex colour, or white when absent.
    pub color: [f32; 4],
    /// Base-colour texture coordinates.
    pub base_color_uv: [f32; 2],
    /// Normal texture coordinates.
    pub normal_uv: [f32; 2],
    /// Metallic-roughness texture coordinates.
    pub metallic_roughness_uv: [f32; 2],
    /// Occlusion texture coordinates.
    pub occlusion_uv: [f32; 2],
    /// Emissive texture coordinates.
    pub emissive_uv: [f32; 2],
    /// Ambient texture coordinates.
    pub ambient_uv: [f32; 2],
    /// Specular texture coordinates.
    pub specular_uv: [f32; 2],
    /// Shininess texture coordinates.
    pub shininess_uv: [f32; 2],
    /// Opacity texture coordinates.
    pub opacity_uv: [f32; 2],
}

impl ModelVertex {
    /// Vertex buffer layout for the model pipeline.
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        const ATTRIBUTES: &[wgpu::VertexAttribute] = &[
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 12,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 24,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32x4,
            },
            wgpu::VertexAttribute {
                offset: 40,
                shader_location: 3,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 48,
                shader_location: 4,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 56,
                shader_location: 5,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 64,
                shader_location: 6,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 72,
                shader_location: 7,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 80,
                shader_location: 8,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 88,
                shader_location: 9,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 96,
                shader_location: 10,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 104,
                shader_location: 11,
                format: wgpu::VertexFormat::Float32x2,
            },
        ];
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: ATTRIBUTES,
        }
    }
}
