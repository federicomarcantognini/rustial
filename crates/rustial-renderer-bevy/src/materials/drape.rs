//! Drape-layer material.
//!
//! Used for vector geometry (fill / line / generic) rendered into the
//! per-frame drape atlas texture via an off-screen orthographic camera
//! (see [`crate::drape`]).  Mirrors the WGPU renderer's
//! `drape_pipeline.rs` / `drape.wgsl` — single per-vertex colour, no
//! lighting, alpha-blended output.
//!
//! The drape camera's view/projection matrices are populated by Bevy's
//! built-in view bindings (group 0), so this material has no custom
//! uniforms — only the bound shader.

use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, CompareFunction};
use bevy::shader::ShaderRef;

/// Material used to render drapeable vector batches into the drape atlas.
///
/// Has no per-material uniforms: positions are transformed by the drape
/// camera's view-projection (group 0) and per-vertex colour comes from
/// the mesh `ATTRIBUTE_COLOR` channel.
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone, Default)]
pub struct DrapeMaterial {}

impl Material for DrapeMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/drape.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/drape.wesl".into()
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
        // Drape geometry is 2-D, double-sided.
        descriptor.primitive.cull_mode = None;
        // The drape camera's 3-D pass still binds a depth attachment, so the
        // pipeline keeps its format but neither tests nor writes depth.
        if let Some(depth) = descriptor.depth_stencil.as_mut() {
            depth.depth_write_enabled = Some(false);
            depth.depth_compare = Some(CompareFunction::Always);
        }
        Ok(())
    }
}
