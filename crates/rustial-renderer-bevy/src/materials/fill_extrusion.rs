//! Dedicated fill-extrusion (3-D prism) material.
//!
//! Mirrors the WGPU renderer's `fill_extrusion_pipeline` (see
//! `crates/rustial-renderer-wgpu/src/shaders/fill_extrusion.wgsl`).
//! Performs simple directional-light shading using the per-vertex
//! normal that the engine builder emits in
//! `rustial_engine::gpu_vertex::build_fill_extrusion_vertices`.

use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, CompareFunction, ShaderType};
use bevy::shader::ShaderRef;

/// Fill-extrusion uniform block.
#[derive(Debug, Clone, Copy, ShaderType, PartialEq)]
pub struct FillExtrusionUniforms {
    /// `(opacity, _, _, _)`.
    pub params: Vec4,
    /// Directional light vector `(x, y, z, _)` in world space.
    pub light_dir: Vec4,
}

impl Default for FillExtrusionUniforms {
    fn default() -> Self {
        Self {
            params: Vec4::new(1.0, 0.0, 0.0, 0.0),
            light_dir: Vec4::new(0.3, 0.3, 1.0, 0.0),
        }
    }
}

/// Dedicated material for `VectorRenderMode::FillExtrusion` layers.
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone, Default)]
pub struct VectorFillExtrusionMaterial {
    /// Fill-extrusion uniforms consumed by the WGSL material shader.
    #[uniform(0)]
    pub uniforms: FillExtrusionUniforms,
}

impl Material for VectorFillExtrusionMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_fill_extrusion.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_fill_extrusion.wesl".into()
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
        if let Some(depth) = descriptor.depth_stencil.as_mut() {
            depth.depth_write_enabled = Some(true);
            depth.depth_compare = Some(CompareFunction::GreaterEqual);
        }
        Ok(())
    }
}
