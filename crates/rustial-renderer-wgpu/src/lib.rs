#![warn(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
//! # rustial-renderer-wgpu
//!
//! Pure WGPU renderer for the rustial 2.5D map engine.
//!
//! This crate owns all GPU resources (pipelines, buffers, textures, shaders).
//! The host application provides a `wgpu::Device` and `wgpu::Queue`.
//!
//! ## Symbol icons
//!
//! Sprite fetching and decoding remain host-owned. Register decoded RGBA
//! images by the resolved style `icon-image` id before rendering:
//!
//! ```no_run
//! use rustial_engine::{DecodedImage, SpriteImage};
//! use rustial_renderer_wgpu::{SymbolIconProvider, SymbolIconTexture};
//! use std::sync::Arc;
//!
//! # fn register(renderer: &mut rustial_renderer_wgpu::WgpuMapRenderer) -> Result<(), Box<dyn std::error::Error>> {
//! let image = Arc::new(DecodedImage::new(32, 32, Arc::new(vec![255; 32 * 32 * 4])));
//! let sprite = SpriteImage::new("marker", [16, 16]).with_origin([8, 8]);
//! let icon = SymbolIconTexture::from_sprite(image, sprite, false)?;
//! let mut icons = SymbolIconProvider::default();
//! icons.register("marker", icon);
//! renderer.set_symbol_icon_provider(icons);
//! # Ok(())
//! # }
//! ```
//!
//! For SDF sprites, pass `true` and retain the distance values in the red
//! channel as linear data; color sprites use sRGB texture sampling.
pub mod gpu;
pub mod painter;
pub mod pipeline;

mod renderer;
mod symbol_icons;

pub use gpu::terrain_buffers::TerrainInteractionBuffers;
pub use gpu::tile_atlas::AtlasDiagnostics;
pub use renderer::{ModelCacheDiagnostics, RenderParams, VisualizationPerfStats, WgpuMapRenderer};
pub use symbol_icons::{SymbolIconProvider, SymbolIconTexture, SymbolIconTextureError};
