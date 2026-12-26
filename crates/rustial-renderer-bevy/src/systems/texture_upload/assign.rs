//! Texture lookup and material assignment helpers.

use super::cache::{UploadedTextureKey, UploadedTileTextures};
use super::texture_region_uniform;
use crate::components::TileEntity;
use crate::systems::tile_sync::FlatTileRenderKey;
use crate::tile_fog_material::{GroundInstance, TileFogMaterial};
use bevy::prelude::*;
use rustial_engine::TileId;
use std::collections::HashMap;

/// Maximum ancestor depth for renderer-side flat-raster fallback texture search.
///
/// This is intentionally shallow for baked-label raster basemaps: deep
/// ancestors contain country-scale labels that look misplaced when reused
/// inside higher-zoom targets.
const MAX_FALLBACK_DEPTH: u8 = 1;

/// Maximum ancestor depth for terrain imagery, matching the WGPU renderer.
///
/// Terrain LOD is driven by the DEM source and routinely selects tiles
/// several zooms finer than the raster source's maximum zoom, so terrain must
/// reach the raster pyramid's finest selected ancestor.
const MAX_TERRAIN_FALLBACK_DEPTH: u8 = 8;

/// Find the best available texture for a terrain tile, preferring exact
/// matches but falling back to the nearest visible ancestor.
pub(crate) fn find_best_texture_for_terrain<'a>(
    tile_id: TileId,
    by_target: &'a HashMap<TileId, (TileId, &'a rustial_engine::DecodedImage)>,
    loaded_by_actual: &'a HashMap<TileId, &'a rustial_engine::DecodedImage>,
) -> Option<(TileId, &'a rustial_engine::DecodedImage)> {
    if let Some(&(actual, img)) = by_target.get(&tile_id) {
        return Some((actual, img));
    }

    if let Some(&img) = loaded_by_actual.get(&tile_id) {
        return Some((tile_id, img));
    }

    let mut current = tile_id;
    let mut depth = 0u8;
    while depth < MAX_TERRAIN_FALLBACK_DEPTH {
        let Some(parent) = current.parent() else {
            break;
        };
        if let Some(&(actual, img)) = by_target.get(&parent) {
            return Some((actual, img));
        }
        if let Some(&img) = loaded_by_actual.get(&parent) {
            return Some((parent, img));
        }
        current = parent;
        depth += 1;
    }

    None
}

pub(crate) fn find_best_texture_for_render_key<'a>(
    render_key: FlatTileRenderKey,
    by_render_key: &'a HashMap<FlatTileRenderKey, (TileId, &'a rustial_engine::DecodedImage)>,
    loaded_by_actual: &'a HashMap<TileId, &'a rustial_engine::DecodedImage>,
) -> Option<(TileId, &'a rustial_engine::DecodedImage)> {
    if let Some(&(actual, img)) = by_render_key.get(&render_key) {
        return Some((actual, img));
    }

    if let Some(&img) = loaded_by_actual.get(&render_key.texture_tile_id) {
        return Some((render_key.texture_tile_id, img));
    }

    if render_key.texture_tile_id != render_key.tile_id {
        return None;
    }

    let mut current = render_key.tile_id;
    let mut depth = 0u8;
    while depth < MAX_FALLBACK_DEPTH {
        let Some(parent) = current.parent() else {
            break;
        };
        if let Some(&img) = loaded_by_actual.get(&parent) {
            return Some((parent, img));
        }
        current = parent;
        depth += 1;
    }

    None
}

pub(crate) fn find_cached_tile_fallback(
    tile_id: TileId,
    texture_cache: &UploadedTileTextures,
) -> Option<(Handle<Image>, Vec4, bool)> {
    let mut current = tile_id;
    let mut depth = 0u8;
    while depth < MAX_FALLBACK_DEPTH {
        let Some(parent) = current.parent() else {
            break;
        };

        if let Some(texture) = texture_cache.handles.get(&UploadedTextureKey::Fallback {
            target: tile_id,
            actual: parent,
        }) {
            return Some((
                texture.handle.clone(),
                Vec4::new(0.0, 0.0, 1.0, 1.0),
                texture.opaque,
            ));
        }

        if let Some(texture) = texture_cache
            .handles
            .get(&UploadedTextureKey::Exact(parent))
        {
            return Some((
                texture.handle.clone(),
                texture_region_uniform(tile_id, parent),
                texture.opaque,
            ));
        }

        current = parent;
        depth += 1;
    }

    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn assign_cached_tile_fallback(
    tile_id: TileId,
    render_key: FlatTileRenderKey,
    tile: &mut TileEntity,
    instance: &mut Mut<'_, GroundInstance>,
    material_handle: &MeshMaterial3d<TileFogMaterial>,
    visibility: &mut Visibility,
    materials: &mut Assets<TileFogMaterial>,
    texture_cache: &UploadedTileTextures,
    fade_by_render_key: &HashMap<FlatTileRenderKey, f32>,
) -> bool {
    let Some((fallback_handle, fallback_region, opaque)) =
        find_cached_tile_fallback(tile_id, texture_cache)
    else {
        return false;
    };

    let Some(mut material) = materials.get_mut(&material_handle.0) else {
        return false;
    };

    assign_tile_material(
        &mut material,
        instance,
        fallback_handle,
        fade_by_render_key.get(&render_key).copied().unwrap_or(1.0),
        fallback_region,
        opaque,
    );
    *visibility = Visibility::Inherited;
    tile.has_exact_texture = false;
    true
}

pub(crate) fn assign_tile_material(
    material: &mut bevy::asset::AssetMut<'_, TileFogMaterial>,
    instance: &mut Mut<'_, GroundInstance>,
    image_handle: Handle<Image>,
    fade_opacity: f32,
    texture_region: Vec4,
    opaque: bool,
) {
    if material.tile_texture.as_ref() != Some(&image_handle) {
        material.tile_texture = Some(image_handle);
    }
    let next = GroundInstance {
        has_texture: 1.0,
        fade_opacity,
        texture_region,
        opaque: if opaque { 1.0 } else { 0.0 },
        ..**instance
    };
    instance.set_if_neq(next);
}
