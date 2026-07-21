//! Dedicated symbol-layer material.
//!
//! This path removes symbols from the generic `StandardMaterial` fallback and
//! keeps symbol shading isolated for later SDF-atlas integration.

use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderType};
use bevy::shader::ShaderRef;

/// Symbol-layer uniforms.
#[derive(Debug, Clone, Copy, ShaderType, PartialEq)]
pub struct SymbolUniforms {
    /// `(opacity, _, _, _)`.
    pub params: Vec4,
}

impl Default for SymbolUniforms {
    fn default() -> Self {
        Self {
            params: Vec4::new(1.0, 0.0, 0.0, 0.0),
        }
    }
}

/// Dedicated material for `VectorRenderMode::Symbol` layers.
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone, Default)]
pub struct VectorSymbolMaterial {
    /// Symbol uniform block.
    #[uniform(0)]
    pub uniforms: SymbolUniforms,
}

impl Material for VectorSymbolMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_symbol.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_symbol.wgsl".into()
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
