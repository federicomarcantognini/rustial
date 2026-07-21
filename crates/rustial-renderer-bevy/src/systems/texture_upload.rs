// ---------------------------------------------------------------------------
//! # Tile texture upload system
//!
//! Transfers decoded tile imagery from the engine's per-frame
//! [`VisibleTile`](rustial_engine::VisibleTile) cache into Bevy
//! [`Image`] assets and assigns them to tile entity materials.
//!
//! ## Data flow
//!
//! ```text
//! tile_fetch (PreUpdate)
//!     |  fetches + decodes PNG/JPEG -> DecodedImage (RGBA8)
//!     |  pushes VisibleTile list into MapState
//!     v
//! sync_tiles (Update)
//!     |  spawns TileEntity + Mesh3d + MeshMaterial3d(StandardMaterial)
//!     |  material starts with a flat base_color, no texture
//!     v
//! upload_textures (PostUpdate)          <-- this system
//!     |  reads MapState::visible_tiles()
//!     |  for each TileEntity whose material lacks a texture:
//!     |    look up the matching VisibleTile by tile ID
//!     |    create a Bevy Image from DecodedImage
//!     |    assign it as base_color_texture on the StandardMaterial
//!     v
//! Bevy render graph picks up the new Image handle
//! ```
//!
//! ## Why PostUpdate?
//!
//! Tile entities are spawned in `Update` by [`sync_tiles`].  Bevy
//! deferred commands are flushed between schedule stages, so by
//! `PostUpdate` the new entities and their `MeshMaterial3d` handles
//! are queryable.  Running here guarantees that a texture is applied
//! on the **same frame** the entity appears, avoiding a single-frame
//! grey flash.
//!
//! ## Texture format
//!
//! The engine decodes all tile imagery to **RGBA8** (`Vec<u8>`,
//! row-major, 4 bytes per pixel).  This system creates a Bevy
//! [`Image`] with [`TextureFormat::Rgba8UnormSrgb`] -- the sRGB
//! variant -- which matches the colour space of typical web map tile
//! providers (OSM, Mapbox, etc.).
//!
//! ## Idempotency
//!
//! Once a material has a `base_color_texture`, the system skips it on
//! subsequent frames.  This makes the system safe to run every frame
//! with negligible cost for already-textured tiles.
//!
//! ## Terrain textures
//!
//! Terrain mesh entities use a per-pixel fog material.  When the
//! exact tile texture is not yet available, a parent fallback texture
//! is cropped to the child tile's sub-region so terrain meshes always
//! show geographically correct imagery.
//!
//! [`sync_tiles`]: super::tile_sync::sync_tiles
// ---------------------------------------------------------------------------

use crate::components::{HillshadeEntity, TerrainEntity, TileEntity};
use crate::hillshade_material::HillshadeMaterial;
use crate::painter::{PainterPass, PainterPlanResource};
use crate::plugin::MapStateResource;
use crate::systems::tile_sync::{
    entity_render_key, flat_tile_render_key, FlatTileRenderKey, TileEntityPool,
};
use crate::tile_fog_material::TileFogMaterial;
use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use rustial_engine::{
    DecodedImage, RasterMipChain, TileData, TileId, TilePixelRect, TileTextureRegion,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Uploaded texture cache
// ---------------------------------------------------------------------------

/// Cache key for Bevy `Image` assets derived from decoded tile imagery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum UploadedTextureKey {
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
    handles: HashMap<UploadedTextureKey, Handle<Image>>,
    fallback_unused_frames: HashMap<UploadedTextureKey, u32>,
}

/// Strong-handle cache for uploaded prepared hillshade textures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct HillshadeTextureKey {
    /// DEM source tile that produced the prepared hillshade raster.
    source_tile: TileId,
    /// Elevation-data generation used to prepare the hillshade raster.
    generation: u64,
}

/// Strong-handle cache for uploaded prepared hillshade textures.
#[derive(Resource, Default)]
pub struct UploadedHillshadeTextures {
    handles: HashMap<HillshadeTextureKey, Handle<Image>>,
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Number of colour channels in an RGBA8 pixel.
const RGBA_CHANNELS: u32 = 4;

/// Maximum number of exact tile textures to retain in the Bevy-side GPU
/// cache across frames.  Keeping textures alive avoids re-creating mip
/// chains when the camera revisits a previously seen area (e.g. during
/// cyclic `fly_to` animations).
///
/// **Performance gate**: Bevy's render world tracks every `Handle<Image>`
/// in several per-asset extract systems whose cost scales O(asset_count),
/// not O(visible). Allowing the cache to grow to 400-500 entries during a
/// `fly_to` cycle pushes the Render schedule from ~5 ms to ~300 ms per
/// frame on Vulkan/Windows, collapsing observed FPS to ~3 even though the
/// per-frame CPU cost of the rustial systems is only ~15 ms.
///
/// A cap of 192 keeps the cache larger than the default visible-tile
/// budget while staying far below the 400-500 texture range that has
/// caused render-world extraction spikes. At 256x256 RGBA8 with a full
/// mip chain (~350 KB per tile), 192 textures use approximately 66 MB of
/// GPU memory.
const MAX_RETAINED_EXACT_TEXTURES: usize = 192;

/// Maximum number of **new** exact mip-chain texture uploads per frame.
///
/// Building a mip chain from a 256x256 RGBA8 tile costs ~1-2 ms of
/// CPU time (sRGB downsample).  During fly-to animations, 40-60 new
/// tiles may become visible in a single frame.  Uploading all of them
/// synchronously produces 80-120 ms `post_update` spikes.
///
/// Limiting to a budget spreads the work across multiple frames:
/// - 8 tiles x ~2 ms = ~16 ms worst-case per frame
/// - Remaining tiles are served from fallback (parent crop) textures
///   until they are uploaded in a subsequent frame.
const MAX_MIP_UPLOADS_PER_FRAME: usize = 8;

/// Number of frames a previously-needed fallback texture is kept alive
/// before being evicted.  Holding fallbacks across short windows avoids
/// re-allocating GPU images for the same (target, actual) pair on
/// consecutive frames during a fly-to animation, which would otherwise
/// thrash the GPU memory allocator and pin FPS to ~3.
const FALLBACK_TEXTURE_GRACE_FRAMES: u32 = 60;

/// Cap on retained fallback textures.  With each fallback ≈ 256 KB
/// (single-level RGBA8 256×256) this is ≈ 16 MB of GPU memory at the
/// cap.  Same render-world O(asset_count) constraint as
/// [`MAX_RETAINED_EXACT_TEXTURES`] applies.
const MAX_RETAINED_FALLBACK_TEXTURES: usize = 64;

fn texture_region_uniform(target_tile: TileId, actual_tile: TileId) -> Vec4 {
    if target_tile == actual_tile {
        return Vec4::new(0.0, 0.0, 1.0, 1.0);
    }

    let region = TileTextureRegion::from_tiles(&target_tile, &actual_tile);
    Vec4::new(region.u_min, region.v_min, region.u_max, region.v_max)
}

// ---------------------------------------------------------------------------
// System
// ---------------------------------------------------------------------------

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

        let (already_textured, current_fade) = {
            let Some(material) = materials.get(&material_handle.0) else {
                continue;
            };
            (
                material.flags.has_texture > 0.5,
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

        if tile.has_exact_texture && already_textured {
            continue;
        }
        if already_textured && !is_exact {
            continue;
        }

        let texture_key = UploadedTextureKey::Exact(actual_id);
        needed_keys.insert(texture_key);

        // Budget gate: if this exact texture requires a new mip chain
        // (not cached) and we've hit the per-frame budget, defer to next
        // frame.  The tile keeps its fallback texture in the meantime.
        if !texture_cache.handles.contains_key(&texture_key) {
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
                        &material_handle,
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
                        if !texture_cache.handles.contains_key(&fallback_key) {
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
        let already_textured = material.flags.has_texture > 0.5;
        let needs_crop = actual_id != tile_id;
        let is_exact = !needs_crop;

        if terrain.has_exact_texture {
            continue;
        }
        if already_textured && !is_exact {
            continue;
        }

        let texture_key = UploadedTextureKey::Exact(actual_id);
        needed_keys.insert(texture_key);

        // Terrain fallback binds the loaded ancestor texture directly and
        // samples the child subregion in the shader. That avoids allocating
        // cropped fallback images and removes the hidden-tile window while
        // exact child imagery streams in.
        if !texture_cache.handles.contains_key(&texture_key) {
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
            material.tile_texture = Some(image_handle);
            material.flags.has_texture = 1.0;
            material.flags.texture_region = texture_region_uniform(tile_id, actual_id);
            *visibility = Visibility::Inherited;
            terrain.has_exact_texture = is_exact;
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
        candidates.sort_unstable_by(|a, b| b.1.cmp(&a.1));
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

fn get_or_create_uploaded_image(
    images: &mut Assets<Image>,
    texture_cache: &mut UploadedTileTextures,
    texture_key: UploadedTextureKey,
    img: &DecodedImage,
    target_tile: TileId,
    actual_tile: TileId,
) -> Option<Handle<Image>> {
    if let Some(handle) = texture_cache.handles.get(&texture_key) {
        return Some(handle.clone());
    }

    let expected_len = (img.width as usize)
        .saturating_mul(img.height as usize)
        .saturating_mul(RGBA_CHANNELS as usize);

    if img.width == 0 || img.height == 0 || img.data.len() != expected_len {
        log::warn!(
            "texture_upload: skipping tile {:?} -- invalid image \
             ({}x{}, {} bytes, expected {})",
            target_tile,
            img.width,
            img.height,
            img.data.len(),
            expected_len,
        );
        return None;
    }

    let (final_data, final_width, final_height) = if actual_tile != target_tile {
        match crop_parent_texture(img, target_tile, actual_tile) {
            Some(cropped) => cropped,
            None => {
                log::trace!(
                    "texture_upload: skipping tile {:?} -- ancestor {:?} too distant to crop",
                    target_tile,
                    actual_tile,
                );
                return None;
            }
        }
    } else {
        // Exact tile path.  Prefer the mip chain that was precomputed on the
        // background decode worker: building the Bevy image is then a cheap
        // byte copy instead of a per-pixel sRGB->linear downsample on the
        // critical frame path.  Only fall back to an on-demand build when no
        // chain was attached (e.g. non-HTTP tile sources).
        let image = match img.mip_chain.as_ref() {
            Some(chain) => build_bevy_image_from_mip_chain(img.width, img.height, chain),
            None => match build_mipped_bevy_image(img.width, img.height, img.data.to_vec()) {
                Ok(image) => image,
                Err(err) => {
                    log::warn!(
                        "texture_upload: failed to build mip chain for tile {:?}: {}",
                        target_tile,
                        err,
                    );
                    return None;
                }
            },
        };
        let handle = images.add(image);
        texture_cache.handles.insert(texture_key, handle.clone());
        return Some(handle);
    };

    // Fallback (cropped parent) tiles are temporary stand-ins that will be
    // replaced once the exact tile loads, so a single-level texture is
    // sufficient and much cheaper than a mip chain.
    let image = build_single_level_bevy_image(final_width, final_height, final_data);

    let handle = images.add(image);
    texture_cache.handles.insert(texture_key, handle.clone());
    Some(handle)
}

/// Build a Bevy [`Image`] with a full mip chain from a **precomputed**
/// [`RasterMipChain`].
///
/// This is the hot path during fly-to tile bursts: the expensive per-pixel
/// sRGB->linear downsample already ran on the background decode worker, so
/// here we only flatten the chain into the image's byte buffer.
fn build_bevy_image_from_mip_chain(width: u32, height: u32, chain: &RasterMipChain) -> Image {
    let mut image = Image::new_uninit(
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.texture_descriptor.mip_level_count = chain.level_count();
    image.data = Some(chain.to_bytes());
    image.sampler = mipped_tile_sampler();
    image
}

/// Shared sampler descriptor for mip-chained tile textures.
fn mipped_tile_sampler() -> bevy::image::ImageSampler {
    bevy::image::ImageSampler::Descriptor(bevy::image::ImageSamplerDescriptor {
        address_mode_u: bevy::image::ImageAddressMode::ClampToEdge,
        address_mode_v: bevy::image::ImageAddressMode::ClampToEdge,
        mag_filter: bevy::image::ImageFilterMode::Linear,
        min_filter: bevy::image::ImageFilterMode::Linear,
        mipmap_filter: bevy::image::ImageFilterMode::Linear,
        anisotropy_clamp: 16,
        ..Default::default()
    })
}

fn build_mipped_bevy_image(
    width: u32,
    height: u32,
    data: Vec<u8>,
) -> Result<Image, rustial_engine::TileError> {
    let decoded = DecodedImage::new(width, height, Arc::new(data));
    let mip_chain = decoded.build_mip_chain_rgba8()?;

    let mut image = Image::new_uninit(
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.texture_descriptor.mip_level_count = mip_chain.level_count();
    image.data = Some(mip_chain.into_bytes());
    image.sampler = mipped_tile_sampler();
    Ok(image)
}

/// Build a single-level (no mip chain) Bevy Image from raw RGBA8 data.
///
/// Used for fallback (parent-cropped) textures that are temporary
/// stand-ins.  Skipping the mip chain avoids the per-pixel sRGB
/// downsample cost, making fallback texture creation near-instant.
fn build_single_level_bevy_image(width: u32, height: u32, data: Vec<u8>) -> Image {
    let mut image = Image::new_uninit(
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.data = Some(data);
    image.sampler = bevy::image::ImageSampler::Descriptor(bevy::image::ImageSamplerDescriptor {
        address_mode_u: bevy::image::ImageAddressMode::ClampToEdge,
        address_mode_v: bevy::image::ImageAddressMode::ClampToEdge,
        mag_filter: bevy::image::ImageFilterMode::Linear,
        min_filter: bevy::image::ImageFilterMode::Linear,
        ..Default::default()
    });
    image
}

/// Upload prepared DEM-derived hillshade textures to hillshade overlay materials.
pub fn upload_hillshade_textures(
    state: Res<MapStateResource>,
    plan: Res<PainterPlanResource>,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<HillshadeMaterial>>,
    mut texture_cache: ResMut<UploadedHillshadeTextures>,
    mut query: Query<
        (
            &HillshadeEntity,
            &MeshMaterial3d<HillshadeMaterial>,
            &mut Visibility,
        ),
        Without<TerrainEntity>,
    >,
    terrain_query: Query<(&TerrainEntity, &Visibility), Without<HillshadeEntity>>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("upload_hillshade_textures");
    let rasters = state.0.hillshade_rasters();
    if rasters.is_empty() || !plan.contains(PainterPass::HillshadeOverlay) {
        texture_cache.handles.clear();
        for (_, _, mut visibility) in &mut query {
            *visibility = Visibility::Hidden;
        }
        return;
    }

    let by_source: HashMap<HillshadeTextureKey, &rustial_engine::PreparedHillshadeRaster> = rasters
        .iter()
        .map(|r| {
            (
                HillshadeTextureKey {
                    source_tile: r.tile,
                    generation: r.generation,
                },
                r,
            )
        })
        .collect();
    let visible_terrain_tiles: HashSet<TileId> = terrain_query
        .iter()
        .filter(|(_, visibility)| **visibility != Visibility::Hidden)
        .map(|(terrain, _)| terrain.tile_id)
        .collect();

    for (hillshade, material_handle, mut visibility) in &mut query {
        if !visible_terrain_tiles.contains(&hillshade.tile_id) {
            *visibility = Visibility::Hidden;
            continue;
        }

        let key = HillshadeTextureKey {
            source_tile: hillshade.elevation_source_tile,
            generation: hillshade.mesh_generation,
        };
        let Some(raster) = by_source.get(&key) else {
            continue;
        };

        let image_handle = if let Some(handle) = texture_cache.handles.get(&key) {
            handle.clone()
        } else {
            let image = match build_mipped_bevy_image(
                raster.image.width,
                raster.image.height,
                raster.image.data.to_vec(),
            ) {
                Ok(image) => image,
                Err(err) => {
                    log::warn!(
                        "upload_hillshade_textures: failed to build mip chain for tile {:?}: {}",
                        hillshade.tile_id,
                        err,
                    );
                    continue;
                }
            };
            let handle = images.add(image);
            texture_cache.handles.insert(key, handle.clone());
            handle
        };

        if let Some(mut material) = materials.get_mut(&material_handle.0) {
            material.hillshade_texture = image_handle;
            *visibility = Visibility::Inherited;
        }
    }

    texture_cache
        .handles
        .retain(|key, _| by_source.contains_key(key));
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Maximum ancestor depth for renderer-side flat-raster fallback texture search.
///
/// This is intentionally shallow for baked-label raster basemaps: deep
/// ancestors contain country-scale labels that look misplaced when reused
/// inside higher-zoom targets.
const MAX_FALLBACK_DEPTH: u8 = 1;

/// Find the best available texture for a tile, preferring exact matches
/// but falling back to nearest loaded ancestors as necessary.
fn find_best_texture_for_tile<'a>(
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

fn find_best_texture_for_render_key<'a>(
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

fn find_cached_tile_fallback(
    tile_id: TileId,
    texture_cache: &UploadedTileTextures,
) -> Option<(Handle<Image>, Vec4)> {
    let mut current = tile_id;
    let mut depth = 0u8;
    while depth < MAX_FALLBACK_DEPTH {
        let Some(parent) = current.parent() else {
            break;
        };

        if let Some(handle) = texture_cache.handles.get(&UploadedTextureKey::Fallback {
            target: tile_id,
            actual: parent,
        }) {
            return Some((handle.clone(), Vec4::new(0.0, 0.0, 1.0, 1.0)));
        }

        if let Some(handle) = texture_cache
            .handles
            .get(&UploadedTextureKey::Exact(parent))
        {
            return Some((handle.clone(), texture_region_uniform(tile_id, parent)));
        }

        current = parent;
        depth += 1;
    }

    None
}

fn assign_cached_tile_fallback(
    tile_id: TileId,
    render_key: FlatTileRenderKey,
    tile: &mut TileEntity,
    material_handle: &MeshMaterial3d<TileFogMaterial>,
    visibility: &mut Visibility,
    materials: &mut Assets<TileFogMaterial>,
    texture_cache: &UploadedTileTextures,
    fade_by_render_key: &HashMap<FlatTileRenderKey, f32>,
) -> bool {
    let Some((fallback_handle, fallback_region)) =
        find_cached_tile_fallback(tile_id, texture_cache)
    else {
        return false;
    };

    let Some(mut material) = materials.get_mut(&material_handle.0) else {
        return false;
    };

    assign_tile_material(
        &mut material,
        fallback_handle,
        fade_by_render_key.get(&render_key).copied().unwrap_or(1.0),
        fallback_region,
    );
    *visibility = Visibility::Inherited;
    tile.has_exact_texture = false;
    true
}

fn assign_tile_material(
    material: &mut TileFogMaterial,
    image_handle: Handle<Image>,
    fade_opacity: f32,
    texture_region: Vec4,
) {
    material.tile_texture = Some(image_handle);
    material.flags.has_texture = 1.0;
    material.flags.fade_opacity = fade_opacity;
    material.flags.texture_region = texture_region;
}

/// Crop a parent tile's RGBA8 texture to the sub-region that corresponds
/// to the child tile.
///
/// When a terrain entity at zoom `z` uses a parent fallback at zoom
/// `pz`, the parent texture covers a `2^(z-pz)` times larger area.
/// This function extracts the pixel rectangle within the parent texture
/// that maps to the child tile's geographic extent.
///
/// Returns `(pixel_data, width, height)` or `None` if the parameters
/// are invalid (e.g., child zoom <= parent zoom, image too small).
fn crop_parent_texture(
    parent_img: &rustial_engine::DecodedImage,
    child: TileId,
    parent: TileId,
) -> Option<(Vec<u8>, u32, u32)> {
    let crop = TilePixelRect::from_tiles(&child, &parent, parent_img.width, parent_img.height)?;
    if crop.width == parent_img.width
        && crop.height == parent_img.height
        && crop.x == 0
        && crop.y == 0
    {
        return Some((
            parent_img.data.to_vec(),
            parent_img.width,
            parent_img.height,
        ));
    }

    let channels = RGBA_CHANNELS as usize;
    let src_stride = parent_img.width as usize * channels;
    let dst_stride = crop.width as usize * channels;

    let mut out = vec![0u8; crop.height as usize * dst_stride];
    for row in 0..crop.height as usize {
        let src_row = (crop.y as usize + row) * src_stride + crop.x as usize * channels;
        let dst_row = row * dst_stride;
        out[dst_row..dst_row + dst_stride]
            .copy_from_slice(&parent_img.data[src_row..src_row + dst_stride]);
    }

    Some((out, crop.width, crop.height))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::{HillshadeEntity, TerrainEntity, TileEntity};
    use crate::hillshade_material::HillshadeMaterial;
    use crate::plugin::MapStateResource;
    use crate::tile_fog_material::TileFogMaterial;
    use glam::DVec3;
    use rustial_engine::{MapState, TileTextureRegion, VisibleTile};

    fn test_app() -> App {
        let mut app = App::new();
        app.init_resource::<Assets<Image>>();
        app.init_resource::<Assets<TileFogMaterial>>();
        app.init_resource::<Assets<HillshadeMaterial>>();
        app.init_resource::<UploadedTileTextures>();
        app.init_resource::<UploadedHillshadeTextures>();
        app.init_resource::<crate::painter::PainterPlanResource>();
        app.init_resource::<TileEntityPool>();
        app.insert_resource(MapStateResource(MapState::new()));
        app.add_systems(PreUpdate, crate::painter::update_painter_plan);
        app.add_systems(Update, upload_textures);
        app.add_systems(Update, upload_hillshade_textures);
        app
    }

    fn spawn_base_terrain_visibility(app: &mut App, tile_id: TileId, visibility: Visibility) {
        app.world_mut().spawn((
            TerrainEntity {
                tile_id,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                gpu_displaced: true,
                elevation_source_tile: tile_id,
                elevation_region: TileTextureRegion::FULL,
                grid_resolution: 4,
                vertical_exaggeration: 1.0,
                mesh_generation: 1,
                has_exact_texture: true,
            },
            visibility,
        ));
    }

    fn spawn_flat_tile_entity(
        app: &mut App,
        tile_id: TileId,
        texture_tile_id: TileId,
    ) -> Handle<TileFogMaterial> {
        let material = {
            let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
            materials.add(TileFogMaterial::default())
        };
        app.world_mut().spawn((
            TileEntity {
                tile_id,
                texture_tile_id,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                has_exact_texture: false,
            },
            MeshMaterial3d(material.clone()),
            Visibility::Hidden,
        ));
        material
    }

    #[test]
    fn reuses_uploaded_exact_tile_texture_across_entity_rebuilds() {
        let mut app = test_app();
        let tile_id = TileId {
            zoom: 3,
            x: 4,
            y: 2,
        };

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(vec![VisibleTile {
                target: tile_id,
                actual: tile_id,
                data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                    1,
                    1,
                    vec![255, 0, 0, 255].into(),
                ))),
                fade_opacity: 1.0,
            }]);
        }

        let first_material = {
            let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
            materials.add(TileFogMaterial::default())
        };

        app.world_mut().spawn((
            TileEntity {
                tile_id,
                texture_tile_id: tile_id,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                has_exact_texture: false,
            },
            MeshMaterial3d(first_material.clone()),
            Visibility::Hidden,
        ));

        app.update();

        let first_texture = {
            let world = app.world_mut();
            let materials = world.resource::<Assets<TileFogMaterial>>();
            materials
                .get(&first_material)
                .and_then(|material| material.tile_texture.clone())
                .expect("first upload should assign a texture")
        };

        let first_entity = {
            let world = app.world_mut();
            let mut query = world.query::<(Entity, &TileEntity)>();
            query
                .iter(world)
                .find(|(_, tile)| tile.tile_id == tile_id)
                .map(|(entity, _)| entity)
                .expect("tile entity should exist")
        };
        app.world_mut().entity_mut(first_entity).despawn();

        let second_material = {
            let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
            materials.add(TileFogMaterial::default())
        };

        app.world_mut().spawn((
            TileEntity {
                tile_id,
                texture_tile_id: tile_id,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                has_exact_texture: false,
            },
            MeshMaterial3d(second_material.clone()),
            Visibility::Hidden,
        ));

        app.update();

        let second_texture = {
            let world = app.world_mut();
            let materials = world.resource::<Assets<TileFogMaterial>>();
            materials
                .get(&second_material)
                .and_then(|material| material.tile_texture.clone())
                .expect("rebuilt entity should reuse a texture")
        };

        assert_eq!(first_texture, second_texture);
    }

    #[test]
    fn terrain_uses_loaded_ancestor_texture_when_exact_tile_is_missing() {
        let mut app = test_app();
        let parent = TileId {
            zoom: 3,
            x: 4,
            y: 2,
        };
        let child = TileId {
            zoom: 4,
            x: 8,
            y: 4,
        };

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(vec![VisibleTile {
                target: parent,
                actual: parent,
                data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                    2,
                    2,
                    vec![
                        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255,
                    ]
                    .into(),
                ))),
                fade_opacity: 1.0,
            }]);
        }

        let material = {
            let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
            materials.add(TileFogMaterial::default())
        };

        app.world_mut().spawn((
            TerrainEntity {
                tile_id: child,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                gpu_displaced: false,
                elevation_source_tile: child,
                elevation_region: TileTextureRegion::FULL,
                grid_resolution: 0,
                vertical_exaggeration: 1.0,
                mesh_generation: 0,
                has_exact_texture: false,
            },
            MeshMaterial3d(material.clone()),
            Visibility::Hidden,
        ));

        app.update();

        let world = app.world_mut();
        let materials = world.resource::<Assets<TileFogMaterial>>();
        let material = materials
            .get(&material)
            .expect("terrain material should exist");

        assert!(
            material.tile_texture.is_some(),
            "terrain should receive ancestor imagery"
        );
        assert!(
            material.flags.has_texture > 0.5,
            "terrain should be marked textured"
        );
        let expected_region = TileTextureRegion::from_tiles(&child, &parent);
        assert_eq!(
            material.flags.texture_region,
            Vec4::new(
                expected_region.u_min,
                expected_region.v_min,
                expected_region.u_max,
                expected_region.v_max,
            )
        );
    }

    #[test]
    fn terrain_visibility_does_not_wait_for_all_current_terrain_imagery() {
        let mut app = test_app();
        let tiles = (0..5)
            .map(|x| TileId { zoom: 3, x, y: 2 })
            .collect::<Vec<_>>();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(
                tiles
                    .iter()
                    .map(|&tile| VisibleTile {
                        target: tile,
                        actual: tile,
                        data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                            1,
                            1,
                            vec![255, 255, 255, 255].into(),
                        ))),
                        fade_opacity: 1.0,
                    })
                    .collect(),
            );
        }

        for &tile in &tiles {
            let material = {
                let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
                materials.add(TileFogMaterial::default())
            };
            app.world_mut().spawn((
                TerrainEntity {
                    tile_id: tile,
                    spawn_origin: DVec3::ZERO,
                    projection: rustial_engine::CameraProjection::default(),
                    gpu_displaced: false,
                    elevation_source_tile: tile,
                    elevation_region: TileTextureRegion::FULL,
                    grid_resolution: 0,
                    vertical_exaggeration: 1.0,
                    mesh_generation: 1,
                    has_exact_texture: false,
                },
                MeshMaterial3d(material),
                Visibility::Hidden,
            ));
        }

        app.update();
        {
            let world = app.world_mut();
            let mut query = world.query::<&Visibility>();
            let visibilities = query.iter(world).copied().collect::<Vec<_>>();
            let visible = visibilities
                .iter()
                .filter(|vis| **vis == Visibility::Inherited)
                .count();
            let hidden = visibilities
                .iter()
                .filter(|vis| **vis == Visibility::Hidden)
                .count();
            assert_eq!(visible, MAX_MIP_UPLOADS_PER_FRAME);
            assert_eq!(hidden, tiles.len() - MAX_MIP_UPLOADS_PER_FRAME);
        }
    }

    #[test]
    fn hidden_stale_tile_entity_is_not_revealed_by_fallback_upload() {
        let mut app = test_app();
        let parent = TileId::new(3, 4, 2);
        let child = TileId::new(4, 8, 4);

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(vec![VisibleTile {
                target: child,
                actual: parent,
                data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                    2,
                    2,
                    vec![255; 16].into(),
                ))),
                fade_opacity: 1.0,
            }]);
        }

        let stale_material = {
            let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
            materials.add(TileFogMaterial::default())
        };
        app.world_mut().spawn((
            TileEntity {
                tile_id: parent,
                texture_tile_id: parent,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                has_exact_texture: false,
            },
            MeshMaterial3d(stale_material.clone()),
            Visibility::Hidden,
        ));

        let child_material = {
            let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
            materials.add(TileFogMaterial::default())
        };
        app.world_mut().spawn((
            TileEntity {
                tile_id: child,
                texture_tile_id: parent,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                has_exact_texture: false,
            },
            MeshMaterial3d(child_material.clone()),
            Visibility::Hidden,
        ));

        app.update();

        let world = app.world_mut();
        let materials = world.resource::<Assets<TileFogMaterial>>();
        let stale = materials
            .get(&stale_material)
            .expect("stale material should exist");
        let child = materials
            .get(&child_material)
            .expect("child material should exist");

        assert!(stale.tile_texture.is_none());
        assert!(child.tile_texture.is_some());

        let mut query = world.query::<(&TileEntity, &Visibility)>();
        let stale_visibility = query
            .iter(world)
            .find(|(tile, _)| tile.tile_id == parent)
            .map(|(_, visibility)| *visibility)
            .expect("stale tile entity should exist");
        assert_eq!(stale_visibility, Visibility::Hidden);
    }

    #[test]
    fn stale_fallback_entity_is_not_revealed_when_visible_actual_changes() {
        let mut app = test_app();
        let parent = TileId::new(3, 4, 2);
        let stale_grandparent = parent.parent().expect("parent should have parent");
        let child = TileId::new(4, 8, 4);

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(vec![VisibleTile {
                target: child,
                actual: parent,
                data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                    2,
                    2,
                    vec![255; 16].into(),
                ))),
                fade_opacity: 1.0,
            }]);
        }

        let stale_material = {
            let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
            materials.add(TileFogMaterial::default())
        };
        app.world_mut().spawn((
            TileEntity {
                tile_id: child,
                texture_tile_id: stale_grandparent,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                has_exact_texture: false,
            },
            MeshMaterial3d(stale_material.clone()),
            Visibility::Hidden,
        ));

        let current_material = {
            let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
            materials.add(TileFogMaterial::default())
        };
        app.world_mut().spawn((
            TileEntity {
                tile_id: child,
                texture_tile_id: parent,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                has_exact_texture: false,
            },
            MeshMaterial3d(current_material.clone()),
            Visibility::Hidden,
        ));

        app.update();

        let world = app.world_mut();
        let materials = world.resource::<Assets<TileFogMaterial>>();
        let stale = materials
            .get(&stale_material)
            .expect("stale material should exist");
        let current = materials
            .get(&current_material)
            .expect("current material should exist");
        assert!(stale.tile_texture.is_none());
        assert!(current.tile_texture.is_some());

        let mut query = world.query::<(&TileEntity, &Visibility)>();
        let visibilities = query
            .iter(world)
            .map(|(tile, visibility)| (tile.texture_tile_id, *visibility))
            .collect::<HashMap<_, _>>();
        assert_eq!(
            visibilities.get(&stale_grandparent),
            Some(&Visibility::Hidden)
        );
        assert_eq!(visibilities.get(&parent), Some(&Visibility::Inherited));
    }

    #[test]
    fn flat_parent_fallback_quads_share_ancestor_texture_with_regions() {
        let mut app = test_app();
        let parent = TileId::new(3, 4, 2);
        let children = parent.children();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(
                children
                    .iter()
                    .copied()
                    .map(|child| VisibleTile {
                        target: child,
                        actual: parent,
                        data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                            4,
                            4,
                            vec![255; 64].into(),
                        ))),
                        fade_opacity: 1.0,
                    })
                    .collect(),
            );
        }

        let material_handles = children
            .iter()
            .copied()
            .map(|child| (child, spawn_flat_tile_entity(&mut app, child, parent)))
            .collect::<Vec<_>>();

        app.update();

        let world = app.world_mut();
        let materials = world.resource::<Assets<TileFogMaterial>>();
        let mut shared_texture = None;
        for (child, material_handle) in &material_handles {
            let material = materials
                .get(material_handle)
                .expect("child fallback material should exist");
            assert_eq!(material.flags.has_texture, 1.0);
            assert_eq!(material.flags.fade_opacity, 1.0);
            let texture = material
                .tile_texture
                .as_ref()
                .expect("child fallback should bind ancestor texture");
            if let Some(first_texture) = shared_texture.as_ref() {
                assert_eq!(texture, first_texture);
            } else {
                shared_texture = Some(texture.clone());
            }

            let expected_region = TileTextureRegion::from_tiles(child, &parent);
            assert_eq!(
                material.flags.texture_region,
                Vec4::new(
                    expected_region.u_min,
                    expected_region.v_min,
                    expected_region.u_max,
                    expected_region.v_max,
                )
            );
        }

        let texture_cache = world.resource::<UploadedTileTextures>();
        assert_eq!(texture_cache.handles.len(), 1);
        assert!(texture_cache
            .handles
            .contains_key(&UploadedTextureKey::Exact(parent)));
        assert!(texture_cache
            .handles
            .keys()
            .all(|key| !matches!(key, UploadedTextureKey::Fallback { .. })));
    }

    #[test]
    fn exact_crossfade_replacement_suppresses_parent_and_is_opaque() {
        let mut app = test_app();
        let child = TileId::new(4, 8, 4);
        let parent = child.parent().expect("child should have parent");

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(vec![
                VisibleTile {
                    target: child,
                    actual: parent,
                    data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                        2,
                        2,
                        vec![64; 16].into(),
                    ))),
                    fade_opacity: 0.6,
                },
                VisibleTile {
                    target: child,
                    actual: child,
                    data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                        2,
                        2,
                        vec![192; 16].into(),
                    ))),
                    fade_opacity: 0.4,
                },
            ]);
        }

        let parent_material = {
            let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
            materials.add(TileFogMaterial::default())
        };
        app.world_mut().spawn((
            TileEntity {
                tile_id: child,
                texture_tile_id: parent,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                has_exact_texture: false,
            },
            MeshMaterial3d(parent_material.clone()),
            Visibility::Hidden,
        ));

        let exact_material = {
            let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
            materials.add(TileFogMaterial::default())
        };
        app.world_mut().spawn((
            TileEntity {
                tile_id: child,
                texture_tile_id: child,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                has_exact_texture: false,
            },
            MeshMaterial3d(exact_material.clone()),
            Visibility::Hidden,
        ));

        app.update();

        let world = app.world_mut();
        let materials = world.resource::<Assets<TileFogMaterial>>();
        let parent_mat = materials
            .get(&parent_material)
            .expect("parent material should exist");
        let exact_mat = materials
            .get(&exact_material)
            .expect("exact material should exist");
        assert!(parent_mat.tile_texture.is_some());
        assert_eq!(parent_mat.flags.fade_opacity, 1.0);
        assert!(exact_mat.tile_texture.is_some());
        assert_eq!(exact_mat.flags.fade_opacity, 1.0);

        let mut query = world.query::<(&TileEntity, &Visibility)>();
        let visibilities = query
            .iter(world)
            .map(|(tile, visibility)| (tile.texture_tile_id, *visibility))
            .collect::<HashMap<_, _>>();
        assert_eq!(visibilities.get(&parent), Some(&Visibility::Hidden));
        assert_eq!(visibilities.get(&child), Some(&Visibility::Inherited));
    }

    #[test]
    fn crossfade_parent_stays_visible_when_exact_upload_is_budget_delayed() {
        let mut app = test_app();
        let child = TileId::new(4, 8, 4);
        let parent = child.parent().expect("child should have parent");

        let mut visible_tiles = (0..MAX_MIP_UPLOADS_PER_FRAME as u32)
            .map(|x| {
                let tile = TileId::new(6, x, 0);
                VisibleTile {
                    target: tile,
                    actual: tile,
                    data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                        2,
                        2,
                        vec![32; 16].into(),
                    ))),
                    fade_opacity: 1.0,
                }
            })
            .collect::<Vec<_>>();
        visible_tiles.push(VisibleTile {
            target: child,
            actual: parent,
            data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                2,
                2,
                vec![64; 16].into(),
            ))),
            fade_opacity: 0.6,
        });
        visible_tiles.push(VisibleTile {
            target: child,
            actual: child,
            data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                2,
                2,
                vec![192; 16].into(),
            ))),
            fade_opacity: 0.4,
        });

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(visible_tiles);
        }

        for x in 0..MAX_MIP_UPLOADS_PER_FRAME as u32 {
            let tile = TileId::new(6, x, 0);
            spawn_flat_tile_entity(&mut app, tile, tile);
        }
        let parent_material = spawn_flat_tile_entity(&mut app, child, parent);
        let exact_material = spawn_flat_tile_entity(&mut app, child, child);

        app.update();

        let world = app.world_mut();
        let materials = world.resource::<Assets<TileFogMaterial>>();
        let parent_mat = materials
            .get(&parent_material)
            .expect("parent material should exist");
        let exact_mat = materials
            .get(&exact_material)
            .expect("exact material should exist");
        assert!(parent_mat.tile_texture.is_some());
        assert_eq!(parent_mat.flags.fade_opacity, 1.0);
        assert!(exact_mat.tile_texture.is_none());

        let mut query = world.query::<(&TileEntity, &Visibility)>();
        let visibilities = query
            .iter(world)
            .filter(|(tile, _)| tile.tile_id == child)
            .map(|(tile, visibility)| (tile.texture_tile_id, *visibility))
            .collect::<HashMap<_, _>>();
        assert_eq!(visibilities.get(&parent), Some(&Visibility::Inherited));
        assert_eq!(visibilities.get(&child), Some(&Visibility::Hidden));
    }

    #[test]
    fn pooled_tile_entity_is_not_revealed_by_texture_upload() {
        let mut app = test_app();
        let tile_id = TileId::new(4, 8, 4);

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(vec![VisibleTile {
                target: tile_id,
                actual: tile_id,
                data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                    2,
                    2,
                    vec![255; 16].into(),
                ))),
                fade_opacity: 1.0,
            }]);
        }

        let material_handle = {
            let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
            materials.add(TileFogMaterial::default())
        };
        let entity = app
            .world_mut()
            .spawn((
                TileEntity {
                    tile_id,
                    texture_tile_id: tile_id,
                    spawn_origin: DVec3::ZERO,
                    projection: rustial_engine::CameraProjection::default(),
                    has_exact_texture: false,
                },
                MeshMaterial3d(material_handle.clone()),
                Visibility::Hidden,
            ))
            .id();
        app.world_mut()
            .resource_mut::<TileEntityPool>()
            .push(entity);

        app.update();

        let world = app.world_mut();
        let material = world
            .resource::<Assets<TileFogMaterial>>()
            .get(&material_handle)
            .expect("pooled material should exist");
        assert!(material.tile_texture.is_none());

        let visibility = world
            .get::<Visibility>(entity)
            .expect("pooled tile entity should exist");
        assert_eq!(*visibility, Visibility::Hidden);
    }

    #[test]
    fn exact_tiles_use_cached_parent_when_mip_upload_budget_is_exhausted() {
        let mut app = test_app();
        let parent = TileId::new(3, 4, 2);

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(vec![VisibleTile {
                target: parent,
                actual: parent,
                data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                    2,
                    2,
                    vec![255; 16].into(),
                ))),
                fade_opacity: 1.0,
            }]);
        }

        let parent_material = {
            let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
            materials.add(TileFogMaterial::default())
        };
        app.world_mut().spawn((
            TileEntity {
                tile_id: parent,
                texture_tile_id: parent,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                has_exact_texture: false,
            },
            MeshMaterial3d(parent_material.clone()),
            Visibility::Hidden,
        ));

        app.update();

        let parent_texture = {
            let world = app.world_mut();
            world
                .resource::<Assets<TileFogMaterial>>()
                .get(&parent_material)
                .and_then(|material| material.tile_texture.clone())
                .expect("parent texture should be uploaded first")
        };

        let grandchildren = parent.children()[0].children();
        let exact_tiles = grandchildren
            .iter()
            .take(MAX_MIP_UPLOADS_PER_FRAME + 2)
            .copied()
            .collect::<Vec<_>>();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(
                exact_tiles
                    .iter()
                    .copied()
                    .map(|tile| VisibleTile {
                        target: tile,
                        actual: tile,
                        data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                            2,
                            2,
                            vec![128; 16].into(),
                        ))),
                        fade_opacity: 1.0,
                    })
                    .collect(),
            );
        }

        for tile_id in &exact_tiles {
            let material = {
                let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
                materials.add(TileFogMaterial::default())
            };
            app.world_mut().spawn((
                TileEntity {
                    tile_id: *tile_id,
                    texture_tile_id: *tile_id,
                    spawn_origin: DVec3::ZERO,
                    projection: rustial_engine::CameraProjection::default(),
                    has_exact_texture: false,
                },
                MeshMaterial3d(material),
                Visibility::Hidden,
            ));
        }

        app.update();

        let world = app.world_mut();
        let tile_materials = {
            let mut query = world.query::<(&TileEntity, &MeshMaterial3d<TileFogMaterial>)>();
            query
                .iter(world)
                .map(|(tile, material_handle)| (tile.tile_id, material_handle.0.clone()))
                .collect::<Vec<_>>()
        };
        let materials = world.resource::<Assets<TileFogMaterial>>();
        let mut textured_count = 0;
        let mut parent_fallback_count = 0;
        for (tile_id, material_handle) in tile_materials {
            if !exact_tiles.contains(&tile_id) {
                continue;
            }
            let material = materials
                .get(&material_handle)
                .expect("tile material should exist");
            if material.tile_texture.is_some() {
                textured_count += 1;
            }
            if material.tile_texture.as_ref() == Some(&parent_texture) {
                parent_fallback_count += 1;
                let expected_region = TileTextureRegion::from_tiles(&tile_id, &parent);
                assert_eq!(
                    material.flags.texture_region,
                    Vec4::new(
                        expected_region.u_min,
                        expected_region.v_min,
                        expected_region.u_max,
                        expected_region.v_max,
                    )
                );
            }
        }

        assert_eq!(textured_count, exact_tiles.len());
        assert!(parent_fallback_count >= exact_tiles.len() - MAX_MIP_UPLOADS_PER_FRAME);
    }

    #[test]
    fn fade_opacity_returns_to_one_after_crossfade_ends() {
        // Reproduces the "stuck lighter tile" bug: a tile that was
        // textured on a cross-fade frame must have its `fade_opacity`
        // refreshed back to 1.0 once the engine stops emitting the
        // fade pair, even though the texture itself does not change.
        let mut app = test_app();
        let tile_id = TileId::new(3, 4, 2);

        // Frame 1: engine emits the tile mid cross-fade (alpha 0.4).
        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(vec![VisibleTile {
                target: tile_id,
                actual: tile_id,
                data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                    2,
                    2,
                    vec![255; 16].into(),
                ))),
                fade_opacity: 0.4,
            }]);
        }

        let material_handle = {
            let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
            materials.add(TileFogMaterial::default())
        };
        app.world_mut().spawn((
            TileEntity {
                tile_id,
                texture_tile_id: tile_id,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                has_exact_texture: false,
            },
            MeshMaterial3d(material_handle.clone()),
            Visibility::Hidden,
        ));

        app.update();

        let mid_fade = app
            .world_mut()
            .resource::<Assets<TileFogMaterial>>()
            .get(&material_handle)
            .expect("material should exist")
            .flags
            .fade_opacity;
        assert!(
            (mid_fade - 0.4).abs() < 1.0e-5,
            "mid cross-fade alpha should be honoured, got {}",
            mid_fade
        );

        // Frame 2+: cross-fade is over; engine emits the tile fully
        // opaque.  The renderer must refresh `fade_opacity` even though
        // the texture is already in place.
        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(vec![VisibleTile {
                target: tile_id,
                actual: tile_id,
                data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                    2,
                    2,
                    vec![255; 16].into(),
                ))),
                fade_opacity: 1.0,
            }]);
        }

        app.update();

        let restored = app
            .world_mut()
            .resource::<Assets<TileFogMaterial>>()
            .get(&material_handle)
            .expect("material should exist")
            .flags
            .fade_opacity;
        assert!(
            (restored - 1.0).abs() < 1.0e-5,
            "fade_opacity should snap back to 1.0 after cross-fade ends, got {}",
            restored
        );
    }

    #[test]
    fn child_fallback_entity_uses_child_texture_as_exact_render_tile() {
        let mut app = test_app();
        let parent = TileId::new(3, 4, 2);
        let child = parent.children()[0];

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(vec![VisibleTile {
                target: parent,
                actual: child,
                data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                    2,
                    2,
                    vec![255; 16].into(),
                ))),
                fade_opacity: 1.0,
            }]);
        }

        let material_handle = {
            let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
            materials.add(TileFogMaterial::default())
        };
        app.world_mut().spawn((
            TileEntity {
                tile_id: child,
                texture_tile_id: child,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                has_exact_texture: false,
            },
            MeshMaterial3d(material_handle.clone()),
            Visibility::Hidden,
        ));

        app.update();

        let world = app.world_mut();
        let material = world
            .resource::<Assets<TileFogMaterial>>()
            .get(&material_handle)
            .expect("child fallback material should exist");
        assert!(material.tile_texture.is_some());
        assert_eq!(material.flags.has_texture, 1.0);
        assert_eq!(material.flags.texture_region, Vec4::new(0.0, 0.0, 1.0, 1.0));

        let mut query = world.query::<(&TileEntity, &Visibility)>();
        let (_, visibility) = query
            .iter(world)
            .find(|(tile, _)| tile.tile_id == child)
            .expect("child render entity should exist");
        assert_eq!(*visibility, Visibility::Inherited);
    }

    #[test]
    fn hillshade_overlay_receives_prepared_texture() {
        let mut app = test_app();
        let tile_id = {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_terrain(rustial_engine::TerrainManager::new(
                rustial_engine::TerrainConfig {
                    enabled: true,
                    source: Box::new(rustial_engine::FlatElevationSource::new(2, 2)),
                    ..rustial_engine::TerrainConfig::default()
                },
                16,
            ));
            state
                .0
                .push_layer(Box::new(rustial_engine::HillshadeLayer::new("hillshade")));
            state.0.update();
            let tile_id = state.0.hillshade_rasters()[0].tile;
            let elevation = rustial_engine::ElevationGrid::flat(tile_id, 2, 2);
            state
                .0
                .set_terrain_meshes(vec![rustial_engine::build_terrain_descriptor(
                    &tile_id, &elevation, 2, 1.0, 1,
                )]);
            tile_id
        };

        let material = {
            let mut materials = app.world_mut().resource_mut::<Assets<HillshadeMaterial>>();
            materials.add(HillshadeMaterial::default())
        };
        spawn_base_terrain_visibility(&mut app, tile_id, Visibility::Inherited);

        app.world_mut().spawn((
            HillshadeEntity {
                tile_id,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                gpu_displaced: false,
                elevation_source_tile: tile_id,
                elevation_region: TileTextureRegion::FULL,
                grid_resolution: 0,
                vertical_exaggeration: 1.0,
                mesh_generation: 0,
            },
            MeshMaterial3d(material.clone()),
            Visibility::Hidden,
        ));

        app.update();

        let world = app.world_mut();
        let materials = world.resource::<Assets<HillshadeMaterial>>();
        let material = materials
            .get(&material)
            .expect("hillshade material should exist");
        assert!(material.hillshade_texture != Handle::default());
    }

    #[test]
    fn hillshade_overlay_stays_hidden_without_visible_base_terrain() {
        let mut app = test_app();
        let tile_id = {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_terrain(rustial_engine::TerrainManager::new(
                rustial_engine::TerrainConfig {
                    enabled: true,
                    source: Box::new(rustial_engine::FlatElevationSource::new(2, 2)),
                    ..rustial_engine::TerrainConfig::default()
                },
                16,
            ));
            state
                .0
                .push_layer(Box::new(rustial_engine::HillshadeLayer::new("hillshade")));
            state.0.update();
            state.0.hillshade_rasters()[0].tile
        };

        let material = {
            let mut materials = app.world_mut().resource_mut::<Assets<HillshadeMaterial>>();
            materials.add(HillshadeMaterial::default())
        };
        spawn_base_terrain_visibility(&mut app, tile_id, Visibility::Hidden);

        app.world_mut().spawn((
            HillshadeEntity {
                tile_id,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                gpu_displaced: false,
                elevation_source_tile: tile_id,
                elevation_region: TileTextureRegion::FULL,
                grid_resolution: 0,
                vertical_exaggeration: 1.0,
                mesh_generation: 0,
            },
            MeshMaterial3d(material),
            Visibility::Hidden,
        ));

        app.update();

        let world = app.world_mut();
        let mut query = world.query::<(&HillshadeEntity, &Visibility)>();
        let (_, visibility) = query
            .iter(world)
            .find(|(hillshade, _)| hillshade.tile_id == tile_id)
            .expect("hillshade entity should exist");
        assert_eq!(*visibility, Visibility::Hidden);
    }

    #[test]
    fn hillshade_overlay_uses_parent_source_texture_for_child_tile() {
        let mut app = test_app();
        let parent = TileId::new(3, 4, 2);
        let child = TileId::new(4, 8, 4);
        let generation = 7;
        let elevation = rustial_engine::ElevationGrid::flat(parent, 4, 4);

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_terrain(rustial_engine::TerrainManager::new(
                rustial_engine::TerrainConfig {
                    enabled: true,
                    ..rustial_engine::TerrainConfig::default()
                },
                16,
            ));
            state
                .0
                .push_layer(Box::new(rustial_engine::HillshadeLayer::new("hillshade")));
            state
                .0
                .set_terrain_meshes(vec![rustial_engine::build_terrain_descriptor_with_source(
                    &child,
                    parent,
                    TileTextureRegion::from_tiles(&child, &parent),
                    &elevation,
                    4,
                    1.0,
                    generation,
                )]);
            state
                .0
                .set_hillshade_rasters(vec![rustial_engine::prepare_hillshade_raster(
                    &elevation, 1.0, generation,
                )]);
        }

        let material = {
            let mut materials = app.world_mut().resource_mut::<Assets<HillshadeMaterial>>();
            materials.add(HillshadeMaterial::default())
        };
        app.world_mut().spawn((
            TerrainEntity {
                tile_id: child,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                gpu_displaced: true,
                elevation_source_tile: parent,
                elevation_region: TileTextureRegion::from_tiles(&child, &parent),
                grid_resolution: 4,
                vertical_exaggeration: 1.0,
                mesh_generation: generation,
                has_exact_texture: true,
            },
            Visibility::Inherited,
        ));

        app.world_mut().spawn((
            HillshadeEntity {
                tile_id: child,
                spawn_origin: DVec3::ZERO,
                projection: rustial_engine::CameraProjection::default(),
                gpu_displaced: true,
                elevation_source_tile: parent,
                elevation_region: TileTextureRegion::from_tiles(&child, &parent),
                grid_resolution: 4,
                vertical_exaggeration: 1.0,
                mesh_generation: generation,
            },
            MeshMaterial3d(material.clone()),
            Visibility::Hidden,
        ));

        app.update();

        let world = app.world_mut();
        let materials = world.resource::<Assets<HillshadeMaterial>>();
        let material = materials
            .get(&material)
            .expect("hillshade material should exist");
        assert!(material.hillshade_texture != Handle::default());
    }
}
