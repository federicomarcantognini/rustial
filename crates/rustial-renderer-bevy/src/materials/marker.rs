//! Dedicated marker/glyph overlay material.

use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, CompareFunction, ShaderType};
use bevy::shader::ShaderRef;
use rustial_engine::OverlayDepthPolicy;

/// Marker material uniforms.
#[derive(Debug, Clone, Copy, ShaderType, PartialEq)]
pub struct MarkerUniforms {
    /// Marker RGBA color.
    pub color: Vec4,
}

impl Default for MarkerUniforms {
    fn default() -> Self {
        Self { color: Vec4::ONE }
    }
}

/// Dedicated material for first-class map marker overlays.
#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
#[bind_group_data(MarkerMaterialKey)]
pub struct MapMarkerMaterial {
    /// Per-marker uniform block.
    #[uniform(0)]
    pub uniforms: MarkerUniforms,
    depth_policy: OverlayDepthPolicy,
}

impl MapMarkerMaterial {
    /// Create a marker material from RGBA color and depth policy.
    pub fn new(color: [f32; 4], depth_policy: OverlayDepthPolicy) -> Self {
        Self {
            uniforms: MarkerUniforms {
                color: Vec4::from_array(color),
            },
            depth_policy,
        }
    }

    fn is_depth_writing_opaque(&self) -> bool {
        self.depth_policy != OverlayDepthPolicy::AlwaysOnTop && self.uniforms.color.w >= 1.0
    }
}

impl Default for MapMarkerMaterial {
    fn default() -> Self {
        Self::new([1.0, 1.0, 1.0, 1.0], OverlayDepthPolicy::default())
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// Pipeline specialization key for marker depth policy.
pub struct MarkerMaterialKey {
    /// Encoded [`OverlayDepthPolicy`] value.
    pub depth_policy: u8,
    /// Whether this material routes through an opaque, depth-writing pipeline.
    pub depth_writing_opaque: bool,
}

impl From<&MapMarkerMaterial> for MarkerMaterialKey {
    fn from(material: &MapMarkerMaterial) -> Self {
        Self {
            depth_policy: match material.depth_policy {
                OverlayDepthPolicy::DepthTest => 0,
                OverlayDepthPolicy::DepthTestWithBias => 1,
                OverlayDepthPolicy::AlwaysOnTop => 2,
            },
            depth_writing_opaque: material.is_depth_writing_opaque(),
        }
    }
}

impl Material for MapMarkerMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/map_marker.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://rustial_renderer_bevy/shaders/map_marker.wesl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        if self.is_depth_writing_opaque() {
            AlphaMode::Opaque
        } else {
            AlphaMode::Blend
        }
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
            depth.depth_write_enabled = Some(key.bind_group_data.depth_writing_opaque);
            depth.depth_compare = if key.bind_group_data.depth_policy == 2 {
                Some(CompareFunction::Always)
            } else {
                Some(CompareFunction::GreaterEqual)
            };
            depth.bias.constant = if key.bind_group_data.depth_policy == 1 {
                1_000
            } else {
                0
            };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specialization_key_tracks_depth_policy() {
        let depth_test =
            MapMarkerMaterial::new([1.0, 1.0, 1.0, 1.0], OverlayDepthPolicy::DepthTest);
        let always_on_top =
            MapMarkerMaterial::new([1.0, 1.0, 1.0, 1.0], OverlayDepthPolicy::AlwaysOnTop);

        assert_ne!(
            MarkerMaterialKey::from(&depth_test),
            MarkerMaterialKey::from(&always_on_top)
        );
    }

    #[test]
    fn opaque_depth_test_markers_write_depth() {
        let depth_test =
            MapMarkerMaterial::new([1.0, 1.0, 1.0, 1.0], OverlayDepthPolicy::DepthTest);
        let translucent =
            MapMarkerMaterial::new([1.0, 1.0, 1.0, 0.5], OverlayDepthPolicy::DepthTest);
        let always_on_top =
            MapMarkerMaterial::new([1.0, 1.0, 1.0, 1.0], OverlayDepthPolicy::AlwaysOnTop);

        assert!(MarkerMaterialKey::from(&depth_test).depth_writing_opaque);
        assert_eq!(depth_test.alpha_mode(), AlphaMode::Opaque);
        assert!(!MarkerMaterialKey::from(&translucent).depth_writing_opaque);
        assert_eq!(translucent.alpha_mode(), AlphaMode::Blend);
        assert!(!MarkerMaterialKey::from(&always_on_top).depth_writing_opaque);
        assert_eq!(always_on_top.alpha_mode(), AlphaMode::Blend);
    }
}
