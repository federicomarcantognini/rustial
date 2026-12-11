//! Format-dispatching in-memory model import.

use super::{ModelAsset, ModelLoadError, ModelResources};
use thiserror::Error;

/// Source format accepted at the model import boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    /// JSON glTF 2.0.
    Gltf,
    /// Binary glTF 2.0.
    Glb,
    /// Wavefront OBJ.
    Obj,
    /// Industry Foundation Classes.
    Ifc,
}

impl ModelFormat {
    /// Resolve a format from a file extension.
    pub fn from_extension(extension: &str) -> Option<Self> {
        match extension
            .trim_start_matches('.')
            .to_ascii_lowercase()
            .as_str()
        {
            "gltf" => Some(Self::Gltf),
            "glb" => Some(Self::Glb),
            "obj" => Some(Self::Obj),
            "ifc" => Some(Self::Ifc),
            _ => None,
        }
    }
}

/// Failure at the format-dispatching model import boundary.
#[derive(Debug, Clone, Error)]
pub enum ModelImportError {
    /// The format is recognized but intentionally unsupported.
    #[error("unsupported model format: {0:?}")]
    UnsupportedFormat(ModelFormat),
    /// The format loader feature was not enabled.
    #[error("model loader feature is disabled for format {0:?}")]
    FeatureDisabled(ModelFormat),
    /// A format loader rejected the model.
    #[error(transparent)]
    Load(#[from] ModelLoadError),
}

/// Import and validate a model from in-memory bytes and referenced resources.
pub fn import_model(
    format: ModelFormat,
    bytes: &[u8],
    resources: &ModelResources,
) -> Result<ModelAsset, ModelImportError> {
    match format {
        ModelFormat::Ifc => Err(ModelImportError::UnsupportedFormat(format)),
        ModelFormat::Gltf | ModelFormat::Glb => {
            #[cfg(feature = "gltf")]
            {
                super::load_gltf_asset(bytes, resources).map_err(Into::into)
            }
            #[cfg(not(feature = "gltf"))]
            {
                let _ = (bytes, resources);
                Err(ModelImportError::FeatureDisabled(format))
            }
        }
        ModelFormat::Obj => {
            #[cfg(feature = "obj")]
            {
                super::load_obj_asset(bytes, resources).map_err(Into::into)
            }
            #[cfg(not(feature = "obj"))]
            {
                let _ = (bytes, resources);
                Err(ModelImportError::FeatureDisabled(format))
            }
        }
    }
}
