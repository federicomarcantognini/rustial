//! Uploaded tile / hillshade texture handle caches.

use bevy::prelude::*;
use rustial_engine::TileId;
use std::collections::HashMap;

/// Cache key for Bevy `Image` assets derived from decoded tile imagery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum UploadedTextureKey {
    /// Exact tile texture, reusable by both flat tile quads and terrain.
    Exact(TileId),
    /// Cropped parent fallback texture for a terrain child tile.
    Fallback { target: TileId, actual: TileId },
}

/// Strong-handle cache for uploaded tile textures.
///
/// This avoids recreating GPU textures every time tile/terrain entities
/// are rebuilt while the underlying decoded imagery is unchanged.
///
/// `fallback_unused_frames` tracks cropped parent-tile entries.
/// Flat raster fallback now binds the loaded ancestor texture directly and
/// samples a sub-region in the shader, so one uploaded ancestor can cover
/// many child quads without allocating per-child cropped images.
#[derive(Resource, Default)]
pub struct UploadedTileTextures {
    pub(crate) handles: HashMap<UploadedTextureKey, Handle<Image>>,
    pub(crate) fallback_unused_frames: HashMap<UploadedTextureKey, u32>,
}

impl UploadedTileTextures {
    /// Drop all retained uploaded tile textures.
    pub fn clear_all(&mut self) {
        self.handles.clear();
        self.fallback_unused_frames.clear();
    }
}

/// Strong-handle cache for uploaded prepared hillshade textures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct HillshadeTextureKey {
    /// DEM source tile that produced the prepared hillshade raster.
    pub(crate) source_tile: TileId,
    /// Elevation-data generation used to prepare the hillshade raster.
    pub(crate) generation: u64,
}

/// Strong-handle cache for uploaded prepared hillshade textures.
#[derive(Resource, Default)]
pub struct UploadedHillshadeTextures {
    pub(crate) handles: HashMap<HillshadeTextureKey, Handle<Image>>,
}

impl UploadedHillshadeTextures {
    /// Drop all retained uploaded hillshade textures.
    pub fn clear_all(&mut self) {
        self.handles.clear();
    }
}
