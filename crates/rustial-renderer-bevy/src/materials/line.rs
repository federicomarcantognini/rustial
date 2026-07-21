//! Dedicated line-layer material.
//!
//! Mirrors the WGPU renderer's `line_pipeline` (see
//! `crates/rustial-renderer-wgpu/src/shaders/line.wgsl`).  The engine
//! pre-extrudes the line ribbon into camera-relative triangle vertices
//! via `rustial_engine::gpu_vertex::build_line_vertices`, so the Bevy
//! material need only apply per-layer line params (dash/gap/round-cap)
//! and per-vertex colour in the fragment stage.

use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderType};
use bevy::shader::ShaderRef;

/// Line-layer uniform block.
///
/// `params = (dash_length, gap_length, cap_round, 0)` matching the
/// WGPU pipeline's `line_params` push.
#[derive(Debug, Clone, Copy, ShaderType, PartialEq)]
pub struct LineUniforms {
    /// `(dash_length, gap_length, cap_round, _)` matching
    /// `rustial-renderer-wgpu`'s `line_params` push constant layout.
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
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone, Default)]
pub struct VectorLineMaterial {
    /// Per-layer uniform block bound at slot 0.
    #[uniform(0)]
    pub uniforms: LineUniforms,
}

impl Material for VectorLineMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_line.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_line.wgsl".into()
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
        _layout: &bevy::mesh::MeshVertexBufferLayoutRef,
        _key: bevy::pbr::MaterialPipelineKey<Self>,
    ) -> Result<(), bevy::render::render_resource::SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}
