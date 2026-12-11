//! Dedicated heatmap-layer material.
//!
//! Renders additive Gaussian blobs from quad UVs, matching the dedicated
//! heatmap accumulation intent while staying on Bevy's material pipeline.

use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderType};
use bevy::shader::ShaderRef;

/// Heatmap-layer uniforms.
#[derive(Debug, Clone, Copy, ShaderType, PartialEq)]
pub struct HeatmapUniforms {
    /// `(intensity_scale, _, _, _)`.
    pub params: Vec4,
}

impl Default for HeatmapUniforms {
    fn default() -> Self {
        Self {
            params: Vec4::new(1.0, 0.0, 0.0, 0.0),
        }
    }
}

/// Dedicated material for `VectorRenderMode::Heatmap` layers.
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone, Default)]
pub struct VectorHeatmapMaterial {
    /// Heatmap uniform block.
    #[uniform(0)]
    pub uniforms: HeatmapUniforms,
}

impl Material for VectorHeatmapMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_heatmap.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_heatmap.wesl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Add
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
