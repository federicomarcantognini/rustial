//! Vertex types for instanced mobile-agent rendering.

use bytemuck::{Pod, Zeroable};

/// Shared unit-footprint vertex for instanced agent shapes.
///
/// `position.xy` is the local footprint coordinate (x = right axis,
/// y = forward axis, nose at `+y`), in the unit range so per-instance
/// `length`/`width` scale it directly. `position.z` is always `0`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct AgentVertex {
    /// Unit-footprint local position.
    pub position: [f32; 3],
    /// Unit-footprint local normal (always `+Z`).
    pub normal: [f32; 3],
}

impl AgentVertex {
    /// Vertex layout for the shared unit-footprint mesh.
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<AgentVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        }
    }
}

/// Per-instance agent placement/colour data (48 bytes, 3 x `vec4<f32>`).
///
/// `position` is camera-relative meters (host render frame), matching
/// every other overlay type's coordinate convention. `heading` is
/// radians, 0 = north, using the same rotation convention as
/// a model placement's heading.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct AgentInstanceData {
    /// Camera-relative position (xyz) and heading in radians (w).
    pub footprint_heading: [f32; 4],
    /// Length, width, and the red/green colour channels.
    pub size_color_rg: [f32; 4],
    /// Blue/alpha colour channels, padded.
    pub color_ba: [f32; 4],
}

impl AgentInstanceData {
    /// Vertex layout for per-instance agent data.
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        const VEC4: wgpu::BufferAddress = 16;
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<AgentInstanceData>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: VEC4,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: VEC4 * 2,
                    shader_location: 4,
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
    fn agent_instance_data_is_48_bytes() {
        assert_eq!(std::mem::size_of::<AgentInstanceData>(), 48);
    }
}
