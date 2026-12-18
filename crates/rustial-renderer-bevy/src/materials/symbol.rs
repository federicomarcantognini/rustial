//! Dedicated symbol-layer materials.
//!
//! - [`VectorSymbolMaterial`] colours the pre-tessellated *basic* symbol
//!   markers (`VectorRenderMode::Symbol` meshes without text or icon).
//! - [`VectorSymbolTextMaterial`] draws the engine's placed, laid-out text
//!   labels from an SDF glyph atlas, mirroring the WGPU renderer's
//!   `symbol_pipeline` / `symbol.wgsl`.

use bevy::mesh::{MeshVertexAttribute, VertexFormat};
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

/// Dedicated material for basic `VectorRenderMode::Symbol` marker meshes.
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone, Default)]
pub struct VectorSymbolMaterial {
    /// Symbol uniform block.
    #[uniform(0)]
    pub uniforms: SymbolUniforms,
}

impl Material for VectorSymbolMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_symbol.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_symbol.wesl".into()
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

/// Per-vertex glyph halo colour (linear RGBA), from `SymbolVertex::halo_color`.
pub const ATTRIBUTE_SYMBOL_HALO_COLOR: MeshVertexAttribute = MeshVertexAttribute::new(
    "Rustial_SymbolHaloColor",
    0x5275_7374_6961_6c02,
    VertexFormat::Float32x4,
);

/// Per-vertex glyph SDF params `(halo_width, gamma_scale, 0, 0)`, from
/// `SymbolVertex::params`.
pub const ATTRIBUTE_SYMBOL_PARAMS: MeshVertexAttribute = MeshVertexAttribute::new(
    "Rustial_SymbolParams",
    0x5275_7374_6961_6c03,
    VertexFormat::Float32x4,
);

/// Material for placed text labels rendered from the engine's SDF
/// [`GlyphAtlas`](rustial_engine::symbols::GlyphAtlas).
///
/// Meshes must carry `ATTRIBUTE_POSITION` (anchor + glyph offset),
/// `ATTRIBUTE_UV_0` (atlas UV), `ATTRIBUTE_COLOR` (fill colour premultiplied
/// by symbol opacity), [`ATTRIBUTE_SYMBOL_HALO_COLOR`] and
/// [`ATTRIBUTE_SYMBOL_PARAMS`].
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
pub struct VectorSymbolTextMaterial {
    /// Single-channel (`R8Unorm`) SDF glyph atlas.
    #[texture(0)]
    #[sampler(1)]
    pub atlas: Handle<Image>,
}

/// Always-on-top material for the dim fallback of occlusion-fading text.
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
pub struct VectorSymbolTextOcclusionMaterial {
    /// Single-channel (`R8Unorm`) SDF glyph atlas.
    #[texture(0)]
    #[sampler(1)]
    pub atlas: Handle<Image>,
}

/// Material for sprite-backed symbol icons.
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
pub struct VectorSymbolIconMaterial {
    /// Full color sprite sheet or standalone icon texture.
    #[texture(0)]
    #[sampler(1)]
    pub texture: Handle<Image>,
    /// `x` is `1.0` for an SDF icon and `0.0` for a color icon.
    #[uniform(2)]
    pub params: Vec4,
}

/// Always-on-top material for the dim fallback of occlusion-fading icons.
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
pub struct VectorSymbolIconOcclusionMaterial {
    /// Full color sprite sheet or standalone icon texture.
    #[texture(0)]
    #[sampler(1)]
    pub texture: Handle<Image>,
    /// `x` is `1.0` for an SDF icon and `0.0` for a color icon.
    #[uniform(2)]
    pub params: Vec4,
}

impl Material for VectorSymbolTextOcclusionMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_symbol_text.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_symbol_text.wesl".into()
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
            Mesh::ATTRIBUTE_UV_0.at_shader_location(1),
            Mesh::ATTRIBUTE_COLOR.at_shader_location(2),
            ATTRIBUTE_SYMBOL_HALO_COLOR.at_shader_location(3),
            ATTRIBUTE_SYMBOL_PARAMS.at_shader_location(4),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = None;
        if let Some(depth) = descriptor.depth_stencil.as_mut() {
            depth.depth_write_enabled = Some(false);
            depth.depth_compare = Some(bevy::render::render_resource::CompareFunction::Always);
        }
        Ok(())
    }
}

impl Material for VectorSymbolIconOcclusionMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_symbol_icon.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_symbol_icon.wesl".into()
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
            Mesh::ATTRIBUTE_UV_0.at_shader_location(1),
            Mesh::ATTRIBUTE_COLOR.at_shader_location(2),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = None;
        if let Some(depth) = descriptor.depth_stencil.as_mut() {
            depth.depth_write_enabled = Some(false);
            depth.depth_compare = Some(bevy::render::render_resource::CompareFunction::Always);
        }
        Ok(())
    }
}

impl Material for VectorSymbolIconMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_symbol_icon.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_symbol_icon.wesl".into()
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
            Mesh::ATTRIBUTE_UV_0.at_shader_location(1),
            Mesh::ATTRIBUTE_COLOR.at_shader_location(2),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

impl Material for VectorSymbolTextMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_symbol_text.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_symbol_text.wesl".into()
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
            Mesh::ATTRIBUTE_UV_0.at_shader_location(1),
            Mesh::ATTRIBUTE_COLOR.at_shader_location(2),
            ATTRIBUTE_SYMBOL_HALO_COLOR.at_shader_location(3),
            ATTRIBUTE_SYMBOL_PARAMS.at_shader_location(4),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}
