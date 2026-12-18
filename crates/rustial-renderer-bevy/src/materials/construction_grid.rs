//! Shader-drawn construction grid material.

use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, CompareFunction, ShaderType};
use bevy::shader::ShaderRef;
use rustial_engine::{OverlayDepthPolicy, CONSTRUCTION_GRID_SHADER_PARAM_ROWS};

/// Per-frame grid placement and style, laid out as
/// `rustial_engine::ConstructionGridPlacement::shader_params`.
#[derive(Debug, Clone, Copy, ShaderType, PartialEq, Default)]
pub struct ConstructionGridUniforms {
    /// Shader parameter rows.
    pub rows: [Vec4; CONSTRUCTION_GRID_SHADER_PARAM_ROWS],
}

impl ConstructionGridUniforms {
    /// Wrap engine shader parameters.
    pub fn from_params(params: [[f32; 4]; CONSTRUCTION_GRID_SHADER_PARAM_ROWS]) -> Self {
        Self {
            rows: params.map(Vec4::from_array),
        }
    }
}

/// Material drawing one construction grid on a camera-sized local plane.
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
#[bind_group_data(ConstructionGridMaterialKey)]
pub struct ConstructionGridMaterial {
    /// Grid uniform block.
    #[uniform(0)]
    pub uniforms: ConstructionGridUniforms,
    /// Depth interaction with the map scene.
    pub depth_policy: OverlayDepthPolicy,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// Pipeline specialization key for the grid depth policy.
pub struct ConstructionGridMaterialKey {
    depth_policy: u8,
}

impl From<&ConstructionGridMaterial> for ConstructionGridMaterialKey {
    fn from(material: &ConstructionGridMaterial) -> Self {
        Self {
            depth_policy: match material.depth_policy {
                OverlayDepthPolicy::DepthTest => 0,
                OverlayDepthPolicy::DepthTestWithBias => 1,
                OverlayDepthPolicy::AlwaysOnTop => 2,
            },
        }
    }
}

impl Material for ConstructionGridMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/construction_grid.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/construction_grid.wesl".into()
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
        key: bevy::pbr::MaterialPipelineKey<Self>,
    ) -> Result<(), bevy::render::render_resource::SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        if let Some(depth) = descriptor.depth_stencil.as_mut() {
            // Bevy uses reverse-Z: nearer fragments have larger depth.
            let policy = key.bind_group_data.depth_policy;
            depth.depth_write_enabled = Some(false);
            depth.depth_compare = Some(if policy == 2 {
                CompareFunction::Always
            } else {
                CompareFunction::GreaterEqual
            });
            depth.bias.constant = if policy == 1 { 1_000 } else { 0 };
        }
        Ok(())
    }
}
