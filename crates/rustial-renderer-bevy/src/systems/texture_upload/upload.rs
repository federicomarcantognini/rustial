//! Flat / terrain tile texture upload system.

use super::assign::{
    assign_cached_tile_fallback, assign_tile_material, find_best_texture_for_render_key,
    find_best_texture_for_tile,
};
use super::cache::{UploadedTextureKey, UploadedTileTextures};
use super::image::get_or_create_uploaded_image;
use super::{
    texture_region_uniform, FALLBACK_TEXTURE_GRACE_FRAMES, MAX_MIP_UPLOADS_PER_FRAME,
    MAX_RETAINED_EXACT_TEXTURES, MAX_RETAINED_FALLBACK_TEXTURES,
};
use crate::components::{TerrainEntity, TileEntity};
use crate::plugin::MapStateResource;
use crate::systems::tile_sync::{
    entity_render_key, flat_tile_render_key, FlatTileRenderKey, TileEntityPool,
};
use crate::tile_fog_material::TileFogMaterial;
use bevy::prelude::*;
use rustial_engine::{TileData, TileId};
use std::collections::{HashMap, HashSet};

/// Upload decoded tile imagery to Bevy materials.
///
/// See the [module-level documentation](self) for the full data flow,
/// scheduling rationale, and idempotency guarantees.
#[allow(clippy::type_complexity)]
pub fn upload_textures(
    state: Res<MapStateResource>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<TileFogMaterial>>,
    mut texture_cache: ResMut<UploadedTileTextures>,
    pool: Res<TileEntityPool>,
    mut queries: ParamSet<(
        Query<(
            Entity,
            &mut TileEntity,
            &MeshMaterial3d<TileFogMaterial>,
            &mut Visibility,
        )>,
        Query<(
            &mut TerrainEntity,
            &MeshMaterial3d<TileFogMaterial>,
            &mut Visibility,
        )>,
    )>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("upload_textures");
    let visible = state.0.visible_tiles();

    if visible.is_empty() {
        texture_cache
            .handles
            .retain(|key, _| matches!(key, UploadedTextureKey::Exact(_)));
        texture_cache.fallback_unused_frames.clear();
        return;
    }

    let mut loaded_by_actual: HashMap<TileId, &rustial_engine::DecodedImage> =
        HashMap::with_capacity(visible.len());
    let mut by_target: HashMap<TileId, (TileId, &rustial_engine::DecodedImage)> =
        HashMap::with_capacity(visible.len());
    let mut by_render_key: HashMap<FlatTileRenderKey, (TileId, &rustial_engine::DecodedImage)> =
        HashMap::with_capacity(visible.len());
    let mut fallback_by_geometry_tile: HashMap<TileId, (TileId, &rustial_engine::DecodedImage)> =
        HashMap::with_capacity(visible.len());
    let mut visible_render_keys: HashSet<FlatTileRenderKey> = HashSet::with_capacity(visible.len());
    let mut needed_keys: HashSet<UploadedTextureKey> = HashSet::with_capacity(visible.len() * 2);
    let mut fade_by_render_key: HashMap<FlatTileRenderKey, f32> =
        HashMap::with_capacity(visible.len());
    let mut exact_render_tiles = HashSet::with_capacity(visible.len());
    let mut fallback_render_tiles = HashSet::with_capacity(visible.len());

    for vt in visible.iter() {
        let render_key = flat_tile_render_key(vt);
        if render_key.texture_tile_id == render_key.tile_id {
            exact_render_tiles.insert(render_key.tile_id);
        } else {
            fallback_render_tiles.insert(render_key.tile_id);
        }
    }
    let crossfade_render_tiles: HashSet<TileId> = fallback_render_tiles
        .intersection(&exact_render_tiles)
        .copied()
        .collect();

    for vt in visible.iter() {
        let render_key = flat_tile_render_key(vt);
        visible_render_keys.insert(render_key);

        if let Some(TileData::Raster(ref img)) = vt.data {
            loaded_by_actual.entry(vt.actual).or_insert(img);
            by_target.entry(vt.target).or_insert((vt.actual, img));
            if render_key.tile_id == vt.actual {
                by_target.insert(vt.target, (vt.actual, img));
                needed_keys.insert(UploadedTextureKey::Exact(render_key.tile_id));
            } else {
                fallback_by_geometry_tile
                    .entry(render_key.tile_id)
                    .or_insert((vt.actual, img));
                needed_keys.insert(UploadedTextureKey::Exact(vt.actual));
            }
        }

        let fade_opacity = if crossfade_render_tiles.contains(&render_key.tile_id) {
            1.0
        } else {
            vt.fade_opacity
        };
        fade_by_render_key
            .entry(render_key)
            .and_modify(|o| *o = o.max(fade_opacity))
            .or_insert(fade_opacity);

        if let Some(TileData::Raster(ref img)) = vt.data {
            by_render_key.entry(render_key).or_insert((vt.actual, img));
            if render_key.tile_id == vt.actual {
                by_render_key.insert(render_key, (vt.actual, img));
            }
        }
    }

    if by_target.is_empty() {
        texture_cache
            .handles
            .retain(|key, _| matches!(key, UploadedTextureKey::Exact(_)));
        texture_cache.fallback_unused_frames.clear();
        return;
    }

    // Track how many new mip-chain textures we generate this frame.
    // Cached hits don't count against the budget.
    let mut mip_uploads_this_frame: usize = 0;
    // -----------------------------------------------------------------
    // Iterate tile entities and upload textures where needed.
    // -----------------------------------------------------------------
    for (entity, mut tile, material_handle, mut visibility) in queries.p0().iter_mut() {
        if pool.contains(entity) {
            continue;
        }
        let render_key = entity_render_key(&tile);
        if !visible_render_keys.contains(&render_key) {
            continue;
        }

        let Some((actual_id, img)) =
            find_best_texture_for_render_key(render_key, &by_render_key, &loaded_by_actual)
        else {
            continue;
        };

        let texture_key = UploadedTextureKey::Exact(actual_id);
        needed_keys.insert(texture_key);
        let cached = texture_cache
            .handles
            .get(&texture_key)
            .filter(|texture| texture.matches(img));
        let (texture_is_current, current_fade) = {
            let Some(material) = materials.get(&material_handle.0) else {
                continue;
            };
            (
                cached
                    .is_some_and(|texture| material.tile_texture.as_ref() == Some(&texture.handle)),
                material.flags.fade_opacity,
            )
        };
        let needs_crop = actual_id != tile.tile_id;
        let is_exact = !needs_crop;

        // Refresh fade_opacity every frame for visible tiles.  Without
        // this, a tile that received its exact texture on a cross-fade
        // frame would keep `fade_opacity < 1.0` forever once the engine
        // stops emitting the fade pair, producing the lighter "stuck"
        // tiles observed mid-flight.
        let desired_fade = fade_by_render_key.get(&render_key).copied().unwrap_or(1.0);
        if (current_fade - desired_fade).abs() > f32::EPSILON {
            if let Some(mut material) = materials.get_mut(&material_handle.0) {
                material.flags.fade_opacity = desired_fade;
            }
        }

        if texture_is_current {
            continue;
        }

        // Budget gate: if this exact texture requires a new mip chain
        // (not cached) and we've hit the per-frame budget, defer to next
        // frame.  The tile keeps its fallback texture in the meantime.
        if cached.is_none() {
            if is_exact {
                if mip_uploads_this_frame >= MAX_MIP_UPLOADS_PER_FRAME {
                    if crossfade_render_tiles.contains(&render_key.tile_id) {
                        *visibility = Visibility::Hidden;
                        continue;
                    }
                    if assign_cached_tile_fallback(
                        tile.tile_id,
                        render_key,
                        &mut tile,
                        material_handle,
                        &mut visibility,
                        &mut materials,
                        &texture_cache,
                        &fade_by_render_key,
                    ) {
                        continue;
                    }
                    if let Some((fallback_actual, fallback_img)) =
                        fallback_by_geometry_tile.get(&tile.tile_id).copied()
                    {
                        let fallback_key = UploadedTextureKey::Exact(fallback_actual);
                        needed_keys.insert(fallback_key);
                        if !texture_cache
                            .handles
                            .get(&fallback_key)
                            .is_some_and(|texture| texture.matches(fallback_img))
                        {
                            continue;
                        }
                        let Some(fallback_handle) = get_or_create_uploaded_image(
                            &mut images,
                            &mut texture_cache,
                            fallback_key,
                            fallback_img,
                            fallback_actual,
                            fallback_actual,
                        ) else {
                            continue;
                        };
                        if let Some(mut material) = materials.get_mut(&material_handle.0) {
                            assign_tile_material(
                                &mut material,
                                fallback_handle,
                                fade_by_render_key.get(&render_key).copied().unwrap_or(1.0),
                                texture_region_uniform(tile.tile_id, fallback_actual),
                                fallback_img.is_opaque(),
                            );
                            *visibility = Visibility::Inherited;
                            tile.has_exact_texture = false;
                        }
                    }
                    continue;
                }
                mip_uploads_this_frame += 1;
            } else {
                if mip_uploads_this_frame >= MAX_MIP_UPLOADS_PER_FRAME {
                    continue;
                }
                mip_uploads_this_frame += 1;
            }
        }

        let image_handle = match get_or_create_uploaded_image(
            &mut images,
            &mut texture_cache,
            texture_key,
            img,
            actual_id,
            actual_id,
        ) {
            Some(handle) => handle,
            None => continue,
        };

        // Assign the texture to the material and make it visible.
        if let Some(mut material) = materials.get_mut(&material_handle.0) {
            assign_tile_material(
                &mut material,
                image_handle,
                fade_by_render_key.get(&render_key).copied().unwrap_or(1.0),
                texture_region_uniform(tile.tile_id, actual_id),
                img.is_opaque(),
            );
            *visibility = Visibility::Inherited;
            tile.has_exact_texture = is_exact;
        }
    }

    let mut exact_textured_render_tiles = HashSet::with_capacity(crossfade_render_tiles.len());
    for (entity, tile, material_handle, visibility) in queries.p0().iter() {
        if pool.contains(entity) || *visibility == Visibility::Hidden {
            continue;
        }
        let render_key = entity_render_key(tile);
        if render_key.texture_tile_id != render_key.tile_id
            || !crossfade_render_tiles.contains(&render_key.tile_id)
            || !visible_render_keys.contains(&render_key)
            || !tile.has_exact_texture
        {
            continue;
        }
        let Some(material) = materials.get(&material_handle.0) else {
            continue;
        };
        if material.flags.has_texture > 0.5 {
            exact_textured_render_tiles.insert(render_key.tile_id);
        }
    }

    for (entity, tile, material_handle, mut visibility) in queries.p0().iter_mut() {
        if pool.contains(entity) {
            continue;
        }
        let render_key = entity_render_key(&tile);
        if !crossfade_render_tiles.contains(&render_key.tile_id)
            || !visible_render_keys.contains(&render_key)
        {
            continue;
        }

        let exact_is_textured = exact_textured_render_tiles.contains(&render_key.tile_id);
        if render_key.texture_tile_id == render_key.tile_id {
            *visibility = if exact_is_textured {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            };
        } else {
            *visibility = if exact_is_textured {
                Visibility::Hidden
            } else {
                Visibility::Inherited
            };
        }

        if let Some(mut material) = materials.get_mut(&material_handle.0) {
            material.flags.fade_opacity = 1.0;
        }
    }

    for (mut terrain, material_handle, mut visibility) in queries.p1().iter_mut() {
        let tile_id = terrain.tile_id;
        let Some((actual_id, img)) =
            find_best_texture_for_tile(tile_id, &by_target, &loaded_by_actual)
        else {
            continue;
        };

        let Some(material) = materials.get(&material_handle.0) else {
            continue;
        };
        let texture_key = UploadedTextureKey::Exact(actual_id);
        needed_keys.insert(texture_key);
        let cached = texture_cache
            .handles
            .get(&texture_key)
            .filter(|texture| texture.matches(img));
        if cached.is_some_and(|texture| material.tile_texture.as_ref() == Some(&texture.handle)) {
            continue;
        }

        // Terrain fallback binds the loaded ancestor texture directly and
        // samples the child subregion in the shader. That avoids allocating
        // cropped fallback images and removes the hidden-tile window while
        // exact child imagery streams in.
        if cached.is_none() {
            if mip_uploads_this_frame >= MAX_MIP_UPLOADS_PER_FRAME {
                continue;
            }
            mip_uploads_this_frame += 1;
        }

        let image_handle = match get_or_create_uploaded_image(
            &mut images,
            &mut texture_cache,
            texture_key,
            img,
            actual_id,
            actual_id,
        ) {
            Some(handle) => handle,
            None => continue,
        };

        // Assign the texture to this terrain tile as soon as it is available.
        if let Some(mut material) = materials.get_mut(&material_handle.0) {
            assign_tile_material(
                &mut material,
                image_handle,
                1.0,
                texture_region_uniform(tile_id, actual_id),
                img.is_opaque(),
            );
            *visibility = Visibility::Inherited;
            terrain.has_exact_texture = actual_id == tile_id;
        }
    }

    // Update the unused-frames counter for fallback entries: anything
    // requested this frame resets to 0; everything else increments.
    for key in texture_cache.handles.keys().copied().collect::<Vec<_>>() {
        if !matches!(key, UploadedTextureKey::Fallback { .. }) {
            continue;
        }
        if needed_keys.contains(&key) {
            texture_cache.fallback_unused_frames.insert(key, 0);
        } else {
            let entry = texture_cache.fallback_unused_frames.entry(key).or_insert(0);
            *entry = entry.saturating_add(1);
        }
    }

    // Evict fallback (cropped) textures that have not been needed for at
    // least `FALLBACK_TEXTURE_GRACE_FRAMES` frames.  Holding them alive
    // across short windows is critical: during `fly_to` the same
    // (target, actual) pair is regenerated from frame to frame and
    // dropping each one on the spot would force Bevy/wgpu to
    // re-allocate the GPU image every time, which collapses FPS to ~3.
    //
    // Exact textures are always retained (subject to the capacity cap
    // below) so revisiting a destination during a cyclic fly-to hits
    // the GPU cache instead of rebuilding mip chains from decoded data.
    let UploadedTileTextures {
        handles,
        fallback_unused_frames,
    } = &mut *texture_cache;
    let expired: Vec<UploadedTextureKey> = handles
        .keys()
        .filter(|key| match key {
            UploadedTextureKey::Exact(_) => false,
            UploadedTextureKey::Fallback { .. } => {
                fallback_unused_frames.get(*key).copied().unwrap_or(0)
                    >= FALLBACK_TEXTURE_GRACE_FRAMES
            }
        })
        .copied()
        .collect();
    for key in expired {
        handles.remove(&key);
        fallback_unused_frames.remove(&key);
    }

    // Cap the fallback pool by evicting the least-recently-needed
    // entries first (highest `unused_frames` value).  Bevy's render
    // world walks every `Handle<Image>` in several extract systems
    // with O(asset_count) cost, so an unbounded cache silently turns
    // into a 200-300 ms/frame Render-thread tax.
    let fallback_count = handles
        .keys()
        .filter(|k| matches!(k, UploadedTextureKey::Fallback { .. }))
        .count();
    if fallback_count > MAX_RETAINED_FALLBACK_TEXTURES {
        let excess = fallback_count - MAX_RETAINED_FALLBACK_TEXTURES;
        let mut candidates: Vec<(UploadedTextureKey, u32)> = fallback_unused_frames
            .iter()
            .filter(|(k, _)| !needed_keys.contains(*k))
            .map(|(k, v)| (*k, *v))
            .collect();
        candidates.sort_unstable_by_key(|&(_, unused_frames)| std::cmp::Reverse(unused_frames));
        for (key, _) in candidates.into_iter().take(excess) {
            handles.remove(&key);
            fallback_unused_frames.remove(&key);
        }
    }

    // Cap the exact-texture pool with the same rationale.
    let exact_count = handles
        .keys()
        .filter(|k| matches!(k, UploadedTextureKey::Exact(_)))
        .count();
    if exact_count > MAX_RETAINED_EXACT_TEXTURES {
        let excess = exact_count - MAX_RETAINED_EXACT_TEXTURES;
        let mut to_remove: Vec<UploadedTextureKey> = handles
            .keys()
            .filter(|k| matches!(k, UploadedTextureKey::Exact(_)) && !needed_keys.contains(*k))
            .copied()
            .collect();
        to_remove.truncate(excess);
        for key in to_remove {
            handles.remove(&key);
        }
    }
}
