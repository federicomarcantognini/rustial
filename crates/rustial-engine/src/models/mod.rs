//! 3D model loading and placement.

mod instance;
mod loader;

pub use instance::{AlphaMode, AltitudeMode, ModelInstance, ModelMesh, PbrMaterial, TextureImage};
pub use loader::ModelLoadError;
