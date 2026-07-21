//! Dedicated fill-layer material.
//!
//! Mirrors the WGPU renderer's `fill_pipeline` (see
//! `crates/rustial-renderer-wgpu/src/shaders/fill.wgsl`).  Uses
//! `rustial_engine::gpu_vertex::FillParamsUniform` for parameter parity
//! with the WGPU side (translate, opacity, antialias, outline colour).

use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderType};
use bevy::shader::ShaderRef;

/// Fill-layer uniform block.
///
/// Byte-layout matches [`rustial_engine::gpu_vertex::FillParamsUniform`]
/// so a single CPU-side struct can drive both renderers.
#[derive(Debug, Clone, Copy, ShaderType, PartialEq)]
pub struct FillUniforms {
    /// `(translate_x, translate_y, fill_opacity, fill_antialias)`.
    pub params: Vec4,
    /// Outline colour (currently informational; outline strokes are
    /// drawn as a separate `Line` layer).
    pub outline_color: Vec4,
}

impl Default for FillUniforms {
    fn default() -> Self {
        Self {
            params: Vec4::new(0.0, 0.0, 1.0, 0.0),
            outline_color: Vec4::ZERO,
        }
    }
}

impl FillUniforms {
    /// Build from the engine fill builder's [`FillBuild`] outputs.
    pub fn from_engine(
        fill_translate: [f32; 2],
        fill_opacity: f32,
        fill_antialias: bool,
        outline_color: [f32; 4],
    ) -> Self {
        Self {
            params: Vec4::new(
                fill_translate[0],
                fill_translate[1],
                fill_opacity,
                if fill_antialias { 1.0 } else { 0.0 },
            ),
            outline_color: Vec4::from_array(outline_color),
        }
    }
}

/// Dedicated material for `VectorRenderMode::Fill` layers.
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone, Default)]
pub struct VectorFillMaterial {
    /// Per-layer uniform block bound at slot 0.
    #[uniform(0)]
    pub uniforms: FillUniforms,
}

impl Material for VectorFillMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_fill.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_fill.wgsl".into()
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
        // Vector fills are typically double-sided 2-D polygons.
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}
