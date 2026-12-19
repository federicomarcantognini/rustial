//! Dedicated line-layer material.
//!
//! Mirrors the WGPU renderer's `line_pipeline` (see
//! `crates/rustial-renderer-wgpu/src/shaders/line.wgsl`).  The engine
//! pre-extrudes the line ribbon into camera-relative triangle vertices
//! via `rustial_engine::gpu_vertex::build_line_vertices`; the fragment
//! stage applies the per-layer dash pattern (`dash_length`/`gap_length`),
//! ribbon edge antialiasing and the round cap/join SDF clip from the
//! per-vertex [`ATTRIBUTE_LINE_DATA`] channel.

use bevy::mesh::{MeshVertexAttribute, VertexFormat};
use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, CompareFunction, ShaderType};
use bevy::shader::ShaderRef;
use rustial_engine::{OverlayDepthPolicy, VectorMeshData};

/// Per-vertex line data `(normal.x, normal.y, line_distance, cap_join)`.
///
/// Packs the engine's `LineVertex::{line_normal, line_distance, cap_join}`
/// into a single attribute bound at shader location 2.
pub const ATTRIBUTE_LINE_DATA: MeshVertexAttribute = MeshVertexAttribute::new(
    "Rustial_LineData",
    0x5275_7374_6961_6c01,
    VertexFormat::Float32x4,
);

/// Per-vertex Z component of the projected route tangent for billboard arrows.
pub const ATTRIBUTE_LINE_ARROW_DIRECTION_Z: MeshVertexAttribute = MeshVertexAttribute::new(
    "Rustial_LineArrowDirectionZ",
    0x5275_7374_6961_6c02,
    VertexFormat::Float32,
);

/// Line-layer uniform block.
///
/// `params = (dash_length, gap_length, cap_round, 0)` matching the
/// WGPU pipeline's per-batch `LineStyle` uniform.
#[derive(Debug, Clone, Copy, ShaderType, PartialEq)]
pub struct LineUniforms {
    /// `(first_dash, first_gap, cap_round, _)` in projected metres.
    pub params: Vec4,
    /// First four repeating projected-metre dash/gap lengths.
    pub dash_pattern_0: Vec4,
    /// Next four repeating projected-metre dash/gap lengths.
    pub dash_pattern_1: Vec4,
    /// `(entry_count, flow_speed_mps, animation_time_seconds, _)`.
    pub animation: Vec4,
    /// `(billboard_enabled, logical_size_px, physical_viewport_width, physical_viewport_height)`.
    pub arrow: Vec4,
    /// X is physical pixels per logical pixel.
    pub arrow_viewport: Vec4,
}

impl Default for LineUniforms {
    fn default() -> Self {
        Self {
            params: Vec4::ZERO,
            dash_pattern_0: Vec4::ZERO,
            dash_pattern_1: Vec4::ZERO,
            animation: Vec4::ZERO,
            arrow: Vec4::ZERO,
            arrow_viewport: Vec4::ZERO,
        }
    }
}

impl LineUniforms {
    /// Build line uniforms from the engine mesh and current viewport.
    pub fn from_engine(
        mesh: &VectorMeshData,
        animation_time_seconds: f64,
        physical_viewport: Vec2,
        pixel_ratio: f32,
    ) -> Self {
        let dash_pattern = mesh.line_dash_pattern;
        Self {
            params: Vec4::from_array(mesh.line_params),
            dash_pattern_0: Vec4::new(
                dash_pattern[0],
                dash_pattern[1],
                dash_pattern[2],
                dash_pattern[3],
            ),
            dash_pattern_1: Vec4::new(
                dash_pattern[4],
                dash_pattern[5],
                dash_pattern[6],
                dash_pattern[7],
            ),
            animation: Vec4::new(
                mesh.line_dash_count as f32,
                mesh.line_flow_speed_mps,
                animation_time_seconds as f32,
                0.0,
            ),
            arrow: Vec4::new(
                if mesh.line_arrow_billboard { 1.0 } else { 0.0 },
                mesh.line_arrow_size,
                physical_viewport.x,
                physical_viewport.y,
            ),
            arrow_viewport: Vec4::new(pixel_ratio, 0.0, 0.0, 0.0),
        }
    }
}

/// Dedicated material for `VectorRenderMode::Line` layers.
///
/// Meshes must carry `ATTRIBUTE_POSITION`, `ATTRIBUTE_COLOR` and
/// [`ATTRIBUTE_LINE_DATA`].
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone, Default)]
#[bind_group_data(LineMaterialKey)]
pub struct VectorLineMaterial {
    /// Per-layer uniform block bound at slot 0.
    #[uniform(0)]
    pub uniforms: LineUniforms,
    /// Scene-depth behavior for this line layer.
    pub depth_policy: OverlayDepthPolicy,
}

/// Bevy pipeline specialization key for line depth behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LineMaterialKey {
    depth_policy: u8,
}

impl From<&VectorLineMaterial> for LineMaterialKey {
    fn from(material: &VectorLineMaterial) -> Self {
        Self {
            depth_policy: match material.depth_policy {
                OverlayDepthPolicy::DepthTest => 0,
                OverlayDepthPolicy::DepthTestWithBias => 1,
                OverlayDepthPolicy::AlwaysOnTop => 2,
            },
        }
    }
}

fn line_depth_settings(policy: OverlayDepthPolicy) -> (CompareFunction, i32) {
    match policy {
        OverlayDepthPolicy::DepthTest => (CompareFunction::GreaterEqual, 0),
        OverlayDepthPolicy::DepthTestWithBias => (CompareFunction::GreaterEqual, 1_000),
        OverlayDepthPolicy::AlwaysOnTop => (CompareFunction::Always, 0),
    }
}

impl Material for VectorLineMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_line.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/vector_line.wesl".into()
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
            Mesh::ATTRIBUTE_COLOR.at_shader_location(1),
            ATTRIBUTE_LINE_DATA.at_shader_location(2),
            ATTRIBUTE_LINE_ARROW_DIRECTION_Z.at_shader_location(3),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = None;
        if let Some(depth) = descriptor.depth_stencil.as_mut() {
            let policy = match _key.bind_group_data.depth_policy {
                0 => OverlayDepthPolicy::DepthTest,
                1 => OverlayDepthPolicy::DepthTestWithBias,
                _ => OverlayDepthPolicy::AlwaysOnTop,
            };
            let (depth_compare, depth_bias) = line_depth_settings(policy);
            depth.depth_write_enabled = Some(false);
            depth.depth_compare = Some(depth_compare);
            depth.bias.constant = depth_bias;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_material_pipeline_key_tracks_depth_policy() {
        let depth_test = VectorLineMaterial {
            uniforms: LineUniforms::default(),
            depth_policy: OverlayDepthPolicy::DepthTest,
        };
        let on_top = VectorLineMaterial {
            depth_policy: OverlayDepthPolicy::AlwaysOnTop,
            ..depth_test.clone()
        };

        assert_ne!(
            LineMaterialKey::from(&depth_test),
            LineMaterialKey::from(&on_top)
        );
        assert_eq!(
            line_depth_settings(OverlayDepthPolicy::AlwaysOnTop).0,
            CompareFunction::Always
        );
        assert_eq!(
            line_depth_settings(OverlayDepthPolicy::DepthTestWithBias).1,
            1_000
        );
    }
}
