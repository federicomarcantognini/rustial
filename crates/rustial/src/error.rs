//! Top-level error type for rustial.

use thiserror::Error;

/// Top-level error type for the rustial library.
#[derive(Debug, Clone, Error)]
pub enum RustialError {
    /// An error from the thread-safe map handle facade.
    #[error("map handle error: {0}")]
    MapHandle(#[from] crate::handle::MapHandleError),
    /// An error from the tile engine.
    #[error("tile error: {0}")]
    Tile(#[from] rustial_engine::TileError),
    /// An error from the terrain system.
    #[error("terrain error: {0}")]
    Terrain(#[from] rustial_engine::TerrainError),
    /// A public robustness contract validation error.
    #[error("invalid map input: {0}")]
    Robustness(#[from] rustial_engine::RobustnessError),
    /// A configuration or usage error.
    #[error("{0}")]
    Config(String),
}
