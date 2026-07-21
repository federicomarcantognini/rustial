//! Vertex types for instanced camera-facing halo rendering.

use bytemuck::{Pod, Zeroable};

/// Shared unit quad vertex for halo billboards.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct HaloVertex {
    /// Local billboard coordinate in the `[-1, 1]` range.
    pub local: [f32; 2],
}

impl HaloVertex {
    /// Vertex layout for the shared unit quad.
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<HaloVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x2,
            }],
        }
    }
}

/// Per-instance halo placement and annulus data.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct HaloInstanceData {
    /// Camera-relative anchor position (xyz) and half width in meters (w).
    pub anchor_half_width: [f32; 4],
    /// Camera-facing right basis (xyz) and half height in meters (w).
    pub right_half_height: [f32; 4],
    /// Camera-facing up basis (xyz) and normalized inner radius (w).
    pub up_inner_radius: [f32; 4],
    /// RGBA colour in renderer-native colour space.
    pub color: [f32; 4],
    /// Soft-edge width in normalized local radius units, padded.
    pub params: [f32; 4],
}

impl HaloInstanceData {
    /// Vertex layout for per-instance halo data.
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        const VEC4: wgpu::BufferAddress = 16;
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<HaloInstanceData>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: VEC4,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: VEC4 * 2,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: VEC4 * 3,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: VEC4 * 4,
                    shader_location: 5,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halo_instance_data_is_80_bytes() {
        assert_eq!(std::mem::size_of::<HaloInstanceData>(), 80);
    }
}
