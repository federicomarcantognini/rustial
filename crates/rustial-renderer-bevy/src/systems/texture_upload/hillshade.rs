//! Prepared hillshade texture upload system.

use super::cache::{HillshadeTextureKey, UploadedHillshadeTextures};
use super::image::build_mipped_bevy_image;
use crate::components::{HillshadeEntity, TerrainEntity};
use crate::hillshade_material::HillshadeMaterial;
use crate::painter::{PainterPass, PainterPlanResource};
use crate::plugin::MapStateResource;
use bevy::prelude::*;
use rustial_engine::TileId;
use std::collections::{HashMap, HashSet};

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
            if material.hillshade_texture != image_handle {
                material.hillshade_texture = image_handle;
            }
            *visibility = Visibility::Inherited;
        }
    }

    texture_cache
        .handles
        .retain(|key, _| by_source.contains_key(key));
}
