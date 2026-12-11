//! Dedicated circle-layer material.
//!
//! Uses the engine `build_circle_vertices` output and renders anti-aliased
//! circles from quad UVs in the fragment stage.

use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderType};
use bevy::shader::ShaderRef;

/// Circle-layer uniforms.
#[derive(Debug, Clone, Copy, ShaderType, PartialEq)]
pub struct CircleUniforms {
    /// `(opacity, _, _, _)`.
    pub params: Vec4,
}

impl Default for CircleUniforms {
    fn default() -> Self {
        Self {
            params: Vec4::new(1.0, 0.0, 0.0, 0.0),
        }
    }
}

/// Dedicated material for `VectorRenderMode::Circle` layers.
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone, Default)]
pub struct VectorCircleMaterial {
    /// Circle uniform block.
    #[uniform(0)]
    pub uniforms: CircleUniforms,
}

impl Material for VectorCircleMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_circle.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_circle.wesl".into()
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
