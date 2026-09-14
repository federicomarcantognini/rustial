// ---------------------------------------------------------------------------
//! # Tile texture upload system
//!
//! Transfers decoded tile imagery from the engine's per-frame
//! [`VisibleTile`](rustial_engine::VisibleTile) cache into Bevy
//! [`Image`] assets and assigns them to tile entity materials.
//!
//! See submodule docs for upload, hillshade, cache, image, and assign helpers.
//!
//! [`sync_tiles`]: super::tile_sync::sync_tiles
// ---------------------------------------------------------------------------

mod assign;
mod cache;
mod hillshade;
mod image;
mod upload;

#[cfg(test)]
mod tests;

pub use cache::{UploadedHillshadeTextures, UploadedTileTextures};
pub use hillshade::upload_hillshade_textures;
pub use upload::upload_textures;

use bevy::prelude::*;
use rustial_engine::{TileId, TileTextureRegion};

/// Number of colour channels in an RGBA8 pixel.
pub(crate) const RGBA_CHANNELS: u32 = 4;

/// Maximum number of exact tile textures to retain in the Bevy-side GPU
/// cache across frames.
pub(crate) const MAX_RETAINED_EXACT_TEXTURES: usize = 192;

/// Maximum number of **new** exact mip-chain texture uploads per frame.
pub(crate) const MAX_MIP_UPLOADS_PER_FRAME: usize = 8;

/// Number of frames a previously-needed fallback texture is kept alive
/// before being evicted.
pub(crate) const FALLBACK_TEXTURE_GRACE_FRAMES: u32 = 60;

/// Cap on retained fallback textures.
pub(crate) const MAX_RETAINED_FALLBACK_TEXTURES: usize = 64;

pub(crate) fn texture_region_uniform(target_tile: TileId, actual_tile: TileId) -> Vec4 {
    if target_tile == actual_tile {
        return Vec4::new(0.0, 0.0, 1.0, 1.0);
    }

    let region = TileTextureRegion::from_tiles(&target_tile, &actual_tile);
    Vec4::new(region.u_min, region.v_min, region.u_max, region.v_max)
}
