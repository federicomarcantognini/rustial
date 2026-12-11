#![warn(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
//! # rustial-renderer-wgpu
//!
//! Pure WGPU renderer for the rustial 2.5D map engine.
//!
//! This crate owns all GPU resources (pipelines, buffers, textures, shaders).
//! The host application provides a `wgpu::Device` and `wgpu::Queue`.
pub mod gpu;
pub mod painter;
pub mod pipeline;

mod renderer;

pub use gpu::terrain_buffers::TerrainInteractionBuffers;
pub use gpu::tile_atlas::AtlasDiagnostics;
pub use renderer::{ModelCacheDiagnostics, RenderParams, VisualizationPerfStats, WgpuMapRenderer};
