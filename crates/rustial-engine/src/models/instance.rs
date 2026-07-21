//! Model instances and placement on the map.

use rustial_math::GeoCoord;
use std::sync::Arc;

/// How a model's altitude is interpreted relative to the terrain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AltitudeMode {
    /// Absolute meters above the WGS-84 ellipsoid.
    #[default]
    Absolute,
    /// Meters above the terrain surface.
    RelativeToGround,
    /// Placed directly on the terrain surface (altitude ignored).
    ClampToGround,
}

/// Alpha / transparency mode for a material (glTF `alphaMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlphaMode {
    /// Fully opaque — alpha channel ignored.
    #[default]
    Opaque,
    /// Alpha-test: fragments below [`PbrMaterial::alpha_cutoff`] are discarded.
    Mask,
    /// Standard alpha blending.
    Blend,
}

/// An embedded RGBA texture image.
#[derive(Debug, Clone)]
pub struct TextureImage {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// RGBA8 pixel data (4 bytes per pixel, row-major).
    pub data: Arc<Vec<u8>>,
}

/// PBR metallic-roughness material following the glTF 2.0 spec.
///
/// Factor fields multiply the corresponding texture samples.  When a
/// texture is `None` the factor alone determines the value.
#[derive(Debug, Clone)]
pub struct PbrMaterial {
    /// Base colour multiplier (linear RGBA).  Default `[1, 1, 1, 1]`.
    pub base_color_factor: [f32; 4],
    /// Metallic factor in `[0, 1]`.  Default `1.0`.
    pub metallic_factor: f32,
    /// Roughness factor in `[0, 1]`.  Default `1.0`.
    pub roughness_factor: f32,
    /// Emissive colour (linear RGB).  Default `[0, 0, 0]`.
    pub emissive_factor: [f32; 3],
    /// Emissive intensity multiplier.  Default `1.0`.
    pub emissive_strength: f32,
    /// Alpha mode.
    pub alpha_mode: AlphaMode,
    /// Alpha cutoff for [`AlphaMode::Mask`].  Default `0.5`.
    pub alpha_cutoff: f32,
    /// Whether back-faces should be rendered.
    pub double_sided: bool,

    // -- optional textures --
    /// Base colour texture (sRGB, pre-multiplied alpha).
    pub base_color_texture: Option<TextureImage>,
    /// Tangent-space normal map.
    pub normal_texture: Option<TextureImage>,
    /// Metallic (B) + roughness (G) packed texture (linear).
    pub metallic_roughness_texture: Option<TextureImage>,
    /// Ambient occlusion texture (R channel, linear).
    pub occlusion_texture: Option<TextureImage>,
    /// Emissive texture (sRGB).
    pub emissive_texture: Option<TextureImage>,
}

impl Default for PbrMaterial {
    fn default() -> Self {
        Self {
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            metallic_factor: 1.0,
            roughness_factor: 1.0,
            emissive_factor: [0.0, 0.0, 0.0],
            emissive_strength: 1.0,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
            base_color_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            occlusion_texture: None,
            emissive_texture: None,
        }
    }
}

/// A lightweight mesh representation loaded from a 3D model file.
#[derive(Debug, Clone)]
pub struct ModelMesh {
    /// Vertex positions `[x, y, z]`.
    pub positions: Vec<[f32; 3]>,
    /// Vertex normals `[nx, ny, nz]`.
    pub normals: Vec<[f32; 3]>,
    /// Texture coordinates `[u, v]`.
    pub uvs: Vec<[f32; 2]>,
    /// Triangle indices.
    pub indices: Vec<u32>,
    /// PBR material for this mesh.  Defaults to a neutral gray.
    pub material: PbrMaterial,
}

/// A placed instance of a 3D model on the map.
#[derive(Debug, Clone)]
pub struct ModelInstance {
    /// Geographic position of the model origin.
    pub position: GeoCoord,
    /// Altitude mode.
    pub altitude_mode: AltitudeMode,
    /// Rotation around the up axis in radians (0 = north).
    pub heading: f64,
    /// Pitch rotation in radians.
    pub pitch: f64,
    /// Roll rotation in radians.
    pub roll: f64,
    /// Uniform scale factor.
    pub scale: f64,
    /// The mesh data for this model.
    pub mesh: ModelMesh,
}

impl ModelInstance {
    /// Create a new model instance at a geographic position.
    pub fn new(position: GeoCoord, mesh: ModelMesh) -> Self {
        Self {
            position,
            altitude_mode: AltitudeMode::default(),
            heading: 0.0,
            pitch: 0.0,
            roll: 0.0,
            scale: 1.0,
            mesh,
        }
    }

    /// Resolve the final altitude in meters given terrain elevation at the position.
    pub fn resolve_altitude(&self, terrain_elevation: Option<f64>) -> f64 {
        match self.altitude_mode {
            AltitudeMode::Absolute => self.position.alt,
            AltitudeMode::RelativeToGround => {
                let ground = terrain_elevation.unwrap_or(0.0);
                ground + self.position.alt
            }
            AltitudeMode::ClampToGround => terrain_elevation.unwrap_or(0.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_mesh() -> ModelMesh {
        ModelMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            indices: vec![0, 1, 2],
            material: PbrMaterial::default(),
        }
    }

    #[test]
    fn altitude_absolute() {
        let inst = ModelInstance {
            position: GeoCoord::new(0.0, 0.0, 500.0),
            altitude_mode: AltitudeMode::Absolute,
            ..ModelInstance::new(GeoCoord::default(), dummy_mesh())
        };
        assert!((inst.resolve_altitude(Some(100.0)) - 500.0).abs() < 1e-6);
    }

    #[test]
    fn altitude_relative() {
        let inst = ModelInstance {
            position: GeoCoord::new(0.0, 0.0, 50.0),
            altitude_mode: AltitudeMode::RelativeToGround,
            ..ModelInstance::new(GeoCoord::default(), dummy_mesh())
        };
        assert!((inst.resolve_altitude(Some(100.0)) - 150.0).abs() < 1e-6);
    }

    #[test]
    fn altitude_clamp() {
        let inst = ModelInstance {
            position: GeoCoord::new(0.0, 0.0, 999.0),
            altitude_mode: AltitudeMode::ClampToGround,
            ..ModelInstance::new(GeoCoord::default(), dummy_mesh())
        };
        assert!((inst.resolve_altitude(Some(200.0)) - 200.0).abs() < 1e-6);
    }

    // -- PBR material tests -----------------------------------------------

    #[test]
    fn pbr_material_default_values() {
        let mat = PbrMaterial::default();
        assert_eq!(mat.base_color_factor, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(mat.metallic_factor, 1.0);
        assert_eq!(mat.roughness_factor, 1.0);
        assert_eq!(mat.emissive_factor, [0.0, 0.0, 0.0]);
        assert_eq!(mat.emissive_strength, 1.0);
        assert!(matches!(mat.alpha_mode, AlphaMode::Opaque));
        assert_eq!(mat.alpha_cutoff, 0.5);
        assert!(!mat.double_sided);
        assert!(mat.base_color_texture.is_none());
        assert!(mat.normal_texture.is_none());
        assert!(mat.metallic_roughness_texture.is_none());
        assert!(mat.occlusion_texture.is_none());
        assert!(mat.emissive_texture.is_none());
    }

    #[test]
    fn alpha_mode_default_is_opaque() {
        assert!(matches!(AlphaMode::default(), AlphaMode::Opaque));
    }

    #[test]
    fn texture_image_construction() {
        let img = TextureImage {
            width: 2,
            height: 2,
            data: Arc::new(vec![255u8; 16]),
        };
        assert_eq!(img.width, 2);
        assert_eq!(img.height, 2);
        assert_eq!(img.data.len(), 16);
    }
}
