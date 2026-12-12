//! Dedicated line-layer material.
//!
//! Mirrors the WGPU renderer's `line_pipeline` (see
//! `crates/rustial-renderer-wgpu/src/shaders/line.wgsl`).  The engine
//! pre-extrudes the line ribbon into camera-relative triangle vertices
//! via `rustial_engine::gpu_vertex::build_line_vertices`; the fragment
//! stage applies the per-layer dash pattern (`dash_length`/`gap_length`),
//! ribbon edge antialiasing and the round cap/join SDF clip from the
//! per-vertex [`ATTRIBUTE_LINE_DATA`] channel.

use bevy::mesh::{MeshVertexAttribute, VertexFormat};
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderType};
use bevy::shader::ShaderRef;

/// Per-vertex line data `(normal.x, normal.y, line_distance, cap_join)`.
///
/// Packs the engine's `LineVertex::{line_normal, line_distance, cap_join}`
/// into a single attribute bound at shader location 2.
pub const ATTRIBUTE_LINE_DATA: MeshVertexAttribute = MeshVertexAttribute::new(
    "Rustial_LineData",
    0x5275_7374_6961_6c01,
    VertexFormat::Float32x4,
);

/// Line-layer uniform block.
///
/// `params = (dash_length, gap_length, cap_round, 0)` matching the
/// WGPU pipeline's per-batch `LineStyle` uniform.
#[derive(Debug, Clone, Copy, ShaderType, PartialEq)]
pub struct LineUniforms {
    /// `(dash_length, gap_length, cap_round, _)` in world-space meters.
    pub params: Vec4,
}

impl Default for LineUniforms {
    fn default() -> Self {
        Self { params: Vec4::ZERO }
    }
}

impl LineUniforms {
    /// Build a [`LineUniforms`] from the engine-side line-params array.
    pub fn from_engine(line_params: [f32; 4]) -> Self {
        Self {
            params: Vec4::from_array(line_params),
        }
    }
}

/// Dedicated material for `VectorRenderMode::Line` layers.
///
/// Meshes must carry `ATTRIBUTE_POSITION`, `ATTRIBUTE_COLOR` and
/// [`ATTRIBUTE_LINE_DATA`].
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone, Default)]
pub struct VectorLineMaterial {
    /// Per-layer uniform block bound at slot 0.
    #[uniform(0)]
    pub uniforms: LineUniforms,
}

impl Material for VectorLineMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_line.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_line.wesl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }

    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }

    fn specialize(
        _pipeline: &bevy::pbr::MaterialPipeline,
        descriptor: &mut bevy::render::render_resource::RenderPipelineDescriptor,
        layout: &bevy::mesh::MeshVertexBufferLayoutRef,
        _key: bevy::pbr::MaterialPipelineKey<Self>,
    ) -> Result<(), bevy::render::render_resource::SpecializedMeshPipelineError> {
        let vertex_layout = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_COLOR.at_shader_location(1),
            ATTRIBUTE_LINE_DATA.at_shader_location(2),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}
