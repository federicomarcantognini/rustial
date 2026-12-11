//! Immutable model asset data shared by placements and prepared draws.

use super::ModelValidationError;
use glam::{DMat4, DVec3};
use std::sync::Arc;

macro_rules! model_id {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(usize);

        impl $name {
            /// Create an identifier from a zero-based collection index.
            pub const fn new(index: usize) -> Self {
                Self(index)
            }

            /// Return the zero-based collection index.
            pub const fn index(self) -> usize {
                self.0
            }
        }
    };
}

model_id!(
    ModelSceneId,
    "Identifier of a scene stored in a model asset."
);
model_id!(ModelNodeId, "Identifier of a node stored in a model asset.");
model_id!(
    ModelGeometryId,
    "Identifier of a mesh geometry stored in a model asset."
);
model_id!(
    ModelMaterialId,
    "Identifier of a material stored in a model asset."
);
model_id!(
    ModelImageId,
    "Identifier of an image stored in a model asset."
);

/// Exact identity of a live immutable model asset allocation.
///
/// Clones of the same [`ModelAsset`] share this identity. A separately
/// constructed asset has a distinct identity, including when its contents
/// happen to compare equal. The value is intended for renderer caches and
/// change detection, not persistence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModelAssetIdentity(usize);

impl ModelAssetIdentity {
    /// Return the identity as an integer suitable for renderer fingerprints.
    pub const fn as_usize(self) -> usize {
        self.0
    }
}

/// Axis-aligned model bounds in meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelBounds {
    /// Inclusive minimum corner.
    pub min: DVec3,
    /// Inclusive maximum corner.
    pub max: DVec3,
}

impl ModelBounds {
    /// Construct empty bounds.
    pub fn empty() -> Self {
        Self {
            min: DVec3::INFINITY,
            max: DVec3::NEG_INFINITY,
        }
    }

    /// Return whether the bounds contain no points.
    pub fn is_empty(self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y || self.min.z > self.max.z
    }

    /// Expand to include a point.
    pub fn include(&mut self, point: DVec3) {
        self.min = self.min.min(point);
        self.max = self.max.max(point);
    }
}

/// Alpha / transparency mode for a material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlphaMode {
    /// Alpha is ignored.
    #[default]
    Opaque,
    /// Fragments below the alpha cutoff are discarded.
    Mask,
    /// Standard alpha blending.
    Blend,
}

/// A decoded RGBA8 image embedded in a model asset.
#[derive(Debug, Clone)]
pub struct ModelImage {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// RGBA8 row-major pixels shared with other material references.
    pub data: Arc<[u8]>,
    /// Optional source name or URI.
    pub name: Option<String>,
}

impl ModelImage {
    /// Construct an image from RGBA8 pixels.
    pub fn new(width: u32, height: u32, data: impl Into<Arc<[u8]>>, name: Option<String>) -> Self {
        Self {
            width,
            height,
            data: data.into(),
            name,
        }
    }
}

/// A material texture binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelTexture {
    /// Referenced asset image.
    pub image: ModelImageId,
    /// Zero-based primitive texture-coordinate set.
    pub texcoord_set: u32,
}

/// PBR metallic-roughness material.
#[derive(Debug, Clone)]
pub struct PbrMaterial {
    /// Optional source material name.
    pub name: Option<String>,
    /// Linear RGBA base colour multiplier.
    pub base_color_factor: [f32; 4],
    /// Metallic factor in `[0, 1]`.
    pub metallic_factor: f32,
    /// Roughness factor in `[0, 1]`.
    pub roughness_factor: f32,
    /// Linear RGB emissive colour.
    pub emissive_factor: [f32; 3],
    /// Emissive intensity multiplier.
    pub emissive_strength: f32,
    /// Alpha mode.
    pub alpha_mode: AlphaMode,
    /// Alpha cutoff for [`AlphaMode::Mask`].
    pub alpha_cutoff: f32,
    /// Whether back faces are renderable.
    pub double_sided: bool,
    /// Base colour texture.
    pub base_color_texture: Option<ModelTexture>,
    /// Tangent-space normal texture.
    pub normal_texture: Option<ModelTexture>,
    /// Packed metallic-roughness texture.
    pub metallic_roughness_texture: Option<ModelTexture>,
    /// Ambient occlusion texture.
    pub occlusion_texture: Option<ModelTexture>,
    /// Emissive texture.
    pub emissive_texture: Option<ModelTexture>,
    /// Ambient factor from a source material that is not natively PBR.
    pub ambient_factor: [f32; 3],
    /// Ambient texture from a source material that is not natively PBR.
    pub ambient_texture: Option<ModelTexture>,
    /// Specular factor from a source material that is not natively PBR.
    pub specular_factor: [f32; 3],
    /// Specular texture from a source material that is not natively PBR.
    pub specular_texture: Option<ModelTexture>,
    /// Source shininess exponent used for non-PBR conversion.
    pub shininess: Option<f32>,
    /// Source shininess texture.
    pub shininess_texture: Option<ModelTexture>,
    /// Source opacity texture.
    pub opacity_texture: Option<ModelTexture>,
}

impl Default for PbrMaterial {
    fn default() -> Self {
        Self {
            name: None,
            base_color_factor: [1.0; 4],
            metallic_factor: 1.0,
            roughness_factor: 1.0,
            emissive_factor: [0.0; 3],
            emissive_strength: 1.0,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
            base_color_texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            occlusion_texture: None,
            emissive_texture: None,
            ambient_factor: [0.0; 3],
            specular_factor: [0.0; 3],
            ambient_texture: None,
            specular_texture: None,
            shininess: None,
            shininess_texture: None,
            opacity_texture: None,
        }
    }
}

/// A single triangle primitive in a model geometry.
#[derive(Debug, Clone)]
pub struct ModelPrimitive {
    /// Vertex positions in model coordinates, expressed in meters.
    pub positions: Vec<[f32; 3]>,
    /// Vertex normals.
    pub normals: Vec<[f32; 3]>,
    /// Optional tangent vectors, each `[xyz, handedness]`.
    pub tangents: Option<Vec<[f32; 4]>>,
    /// Texture-coordinate sets, indexed by set number.
    pub texcoords: Vec<Vec<[f32; 2]>>,
    /// Optional vertex colour sets, normalised to linear RGBA.
    pub colors: Vec<Vec<[f32; 4]>>,
    /// Triangle indices.
    pub indices: Vec<u32>,
    /// Asset material used by this primitive.
    pub material: ModelMaterialId,
}

/// A named geometry containing one or more renderable primitives.
#[derive(Debug, Clone)]
pub struct ModelGeometry {
    /// Optional source mesh name.
    pub name: Option<String>,
    /// Renderable primitives belonging to the geometry.
    pub primitives: Vec<ModelPrimitive>,
}

/// One node in a model scene hierarchy.
#[derive(Debug, Clone)]
pub struct ModelNode {
    /// Optional source node name.
    pub name: Option<String>,
    /// Node-local transform in meters, retained at f64 precision.
    pub local_transform: DMat4,
    /// Geometry instanced by this node.
    pub geometry: Option<ModelGeometryId>,
    /// Child nodes.
    pub children: Vec<ModelNodeId>,
}

/// The roots comprising one named scene.
#[derive(Debug, Clone)]
pub struct ModelScene {
    /// Optional source scene name.
    pub name: Option<String>,
    /// Root nodes visited by the scene.
    pub roots: Vec<ModelNodeId>,
}

#[derive(Debug)]
pub(crate) struct ModelAssetData {
    pub(crate) scenes: Vec<ModelScene>,
    pub(crate) default_scene: Option<ModelSceneId>,
    pub(crate) nodes: Vec<ModelNode>,
    pub(crate) geometries: Vec<ModelGeometry>,
    pub(crate) materials: Vec<PbrMaterial>,
    pub(crate) images: Vec<ModelImage>,
    pub(crate) root_transform: DMat4,
}

/// A validated, immutable model asset.
///
/// Cloning this value only increments a reference count. Asset geometry,
/// hierarchy, materials, and images are therefore shared by all placements.
#[derive(Debug, Clone)]
pub struct ModelAsset {
    data: Arc<ModelAssetData>,
}

impl ModelAsset {
    /// Build and validate a shared model asset.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        scenes: Vec<ModelScene>,
        default_scene: Option<ModelSceneId>,
        nodes: Vec<ModelNode>,
        geometries: Vec<ModelGeometry>,
        materials: Vec<PbrMaterial>,
        images: Vec<ModelImage>,
        root_transform: DMat4,
    ) -> Result<Self, ModelValidationError> {
        let data = ModelAssetData {
            scenes,
            default_scene,
            nodes,
            geometries,
            materials,
            images,
            root_transform,
        };
        super::validation::validate_asset_data(&data)?;
        Ok(Self {
            data: Arc::new(data),
        })
    }

    /// Return all scenes.
    pub fn scenes(&self) -> &[ModelScene] {
        &self.data.scenes
    }

    /// Return the source default scene.
    pub fn default_scene(&self) -> Option<ModelSceneId> {
        self.data.default_scene
    }

    /// Return all hierarchy nodes.
    pub fn nodes(&self) -> &[ModelNode] {
        &self.data.nodes
    }

    /// Return all geometries.
    pub fn geometries(&self) -> &[ModelGeometry] {
        &self.data.geometries
    }

    /// Return all materials.
    pub fn materials(&self) -> &[PbrMaterial] {
        &self.data.materials
    }

    /// Return all decoded images.
    pub fn images(&self) -> &[ModelImage] {
        &self.data.images
    }

    /// Return the source-to-engine root transform.
    pub fn root_transform(&self) -> DMat4 {
        self.data.root_transform
    }

    /// Return whether two values share the same immutable asset allocation.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.data, &other.data)
    }

    /// Return the exact identity of this immutable asset allocation.
    ///
    /// The identity remains stable for the lifetime of the asset allocation.
    /// Renderers that retain this key in a cache must retain at least one
    /// [`ModelAsset`] handle as well, which prevents address reuse.
    pub fn identity(&self) -> ModelAssetIdentity {
        ModelAssetIdentity(Arc::as_ptr(&self.data) as usize)
    }
}

pub(crate) use ModelAssetData as RawModelAssetData;
