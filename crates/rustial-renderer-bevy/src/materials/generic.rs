//! Dedicated generic-vector material.
//!
//! This replaces the old `StandardMaterial` fallback for render modes that do
//! not yet have a dedicated pipeline. The shader reads `ATTRIBUTE_COLOR`
//! directly so engine-provided per-vertex colours survive to the final frame.

use bevy::prelude::*;
use bevy::render::render_resource::AsBindGroup;
use bevy::shader::ShaderRef;

/// Dedicated material for generic vector fallback batches.
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone, Default)]
pub struct VectorGenericMaterial {}

impl Material for VectorGenericMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_generic.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_generic.wesl".into()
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
        // Generic fallback geometry is predominantly 2-D and should stay
        // visible from both sides like the dedicated fill/line materials.
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}
