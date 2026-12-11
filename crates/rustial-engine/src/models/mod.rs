//! Immutable 3D model assets, import, processing, validation, and placement.

mod asset;
mod import;
mod loader;
mod placement;
mod process;
mod resources;
mod validation;

pub use asset::{
    AlphaMode, ModelAsset, ModelAssetIdentity, ModelBounds, ModelGeometry, ModelGeometryId,
    ModelImage, ModelImageId, ModelMaterialId, ModelNode, ModelNodeId, ModelPrimitive, ModelScene,
    ModelSceneId, ModelTexture, PbrMaterial,
};
pub use import::{import_model, ModelFormat, ModelImportError};
pub use loader::{load_gltf_asset, load_obj_asset, ModelLoadError};
pub use placement::{AltitudeMode, ModelPlacement};
pub use process::{
    model_placement_horizontal_radius, prepare_model_draws, process_model_scene, PreparedModelDraw,
    ProcessedModelPrimitive,
};
pub use resources::ModelResources;
pub use validation::validate_model_placement;

use thiserror::Error;

/// Validation failure for model data or placement.
#[derive(Debug, Clone, Error)]
pub enum ModelValidationError {
    /// The asset contains no usable geometry.
    #[error("model asset contains no geometry")]
    NoGeometry,
    /// The asset contains no materials.
    #[error("model asset contains no materials")]
    NoMaterials,
    /// An index references an absent asset element.
    #[error("{kind} index {index} is out of range for {len} entries")]
    Reference {
        /// Referenced element family.
        kind: &'static str,
        /// Invalid index.
        index: usize,
        /// Number of available elements.
        len: usize,
    },
    /// Invalid geometry or topology.
    #[error("geometry {geometry} primitive {primitive}: {reason}")]
    Geometry {
        /// Geometry index.
        geometry: usize,
        /// Primitive index.
        primitive: usize,
        /// Validation failure.
        reason: String,
    },
    /// Invalid image payload.
    #[error("image {image}: {reason}")]
    Image {
        /// Image index.
        image: usize,
        /// Validation failure.
        reason: String,
    },
    /// Invalid material value or reference.
    #[error("material {material}: {reason}")]
    Material {
        /// Material index.
        material: usize,
        /// Validation failure.
        reason: String,
    },
    /// Scene hierarchy contains a cycle.
    #[error("scene {scene} contains a hierarchy cycle at node {node}")]
    HierarchyCycle {
        /// Scene index.
        scene: usize,
        /// Repeated node index.
        node: usize,
    },
    /// A numeric field is not finite.
    #[error("non-finite model data in {0}")]
    NonFinite(String),
    /// A placement is invalid.
    #[error("invalid model placement: {0}")]
    Placement(String),
}

/// Failure while processing an already-validated model.
#[derive(Debug, Clone, Error)]
pub enum ModelProcessError {
    /// Placement validation failed.
    #[error(transparent)]
    Validation(#[from] ModelValidationError),
    /// The selected placement has no explicit or default scene.
    #[error("placement {0} has no scene")]
    MissingScene(usize),
    /// Scene identifier is outside the asset.
    #[error("scene index {0} is out of range")]
    SceneOutOfRange(usize),
    /// Node identifier is outside the asset.
    #[error("node index {0} is out of range")]
    NodeOutOfRange(usize),
    /// Geometry identifier is outside the asset.
    #[error("geometry index {0} is out of range")]
    GeometryOutOfRange(usize),
    /// Selected scene has no drawable primitives.
    #[error("scene {0} has no geometry")]
    EmptyScene(usize),
    /// Camera origin is not finite.
    #[error("camera origin contains non-finite values")]
    NonFiniteCameraOrigin,
    /// Resolved terrain or absolute altitude is not finite.
    #[error("placement {0} has non-finite altitude")]
    NonFiniteAltitude(usize),
    /// Projection returned a non-finite model position.
    #[error("placement {0} has non-finite projected position")]
    NonFiniteWorldPosition(usize),
    /// Intermediate transform is not finite.
    #[error("placement {0} produced a non-finite transform")]
    NonFiniteTransform(usize),
    /// Camera-relative transform cannot be represented by f32.
    #[error("placement {0} transform is outside f32 range")]
    UnrepresentableTransform(usize),
}
