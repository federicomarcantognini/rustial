//! Dedicated hillshade overlay entity sync.

use crate::components::{DeferredAssetDrop, HillshadeEntity, TerrainEntity};
use crate::hillshade_material::HillshadeMaterial;
use crate::painter::{
    non_overlapping_terrain_tiles, terrain_mesh_is_renderable, tiles_overlap, PainterPass,
    PainterPlanResource,
};
use crate::plugin::MapStateResource;
use crate::systems::terrain_sync::{
    get_or_create_height_texture_handle, get_or_create_shared_grid_mesh_handle,
    scene_origin_uniform, skirt_mask_for_tile, supports_gpu_terrain_path,
    terrain_uniforms_for_mesh, HillshadePlaceholderTexture, SharedTerrainGridMeshes,
    TerrainHeightPlaceholderTexture, UploadedTerrainHeightTextures,
};
use bevy::camera::visibility::NoFrustumCulling;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use rustial_engine::{materialize_terrain_mesh, TerrainMeshData, TileId};
use std::collections::HashSet;

fn hillshade_descriptor_changed(entity: &HillshadeEntity, mesh: &TerrainMeshData) -> bool {
    entity.mesh_generation != mesh.generation
        || entity.elevation_source_tile != mesh.elevation_source_tile
        || entity.elevation_region != mesh.elevation_region
        || entity.grid_resolution != mesh.grid_resolution
        || entity.vertical_exaggeration.to_bits() != mesh.vertical_exaggeration.to_bits()
}

fn update_hillshade_entity_descriptor(entity: &mut HillshadeEntity, mesh: &TerrainMeshData) {
    entity.mesh_generation = mesh.generation;
    entity.elevation_source_tile = mesh.elevation_source_tile;
    entity.elevation_region = mesh.elevation_region;
    entity.grid_resolution = mesh.grid_resolution;
    entity.vertical_exaggeration = mesh.vertical_exaggeration;
}

/// Synchronise prepared hillshade overlays to Bevy mesh entities.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn sync_hillshade(
    mut commands: Commands,
    state: Res<MapStateResource>,
    plan: Res<PainterPlanResource>,
    mut existing: Query<
        (
            Entity,
            &mut HillshadeEntity,
            &mut Transform,
            &mut Visibility,
            &Mesh3d,
            &MeshMaterial3d<HillshadeMaterial>,
        ),
        Without<TerrainEntity>,
    >,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<HillshadeMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut deferred: ResMut<DeferredAssetDrop>,
    mut shared_grids: ResMut<SharedTerrainGridMeshes>,
    mut height_cache: ResMut<UploadedTerrainHeightTextures>,
    placeholder: Option<Res<HillshadePlaceholderTexture>>,
    height_placeholder: Option<Res<TerrainHeightPlaceholderTexture>>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_hillshade");
    let terrain_meshes = state.0.terrain_meshes();
    let camera_origin = state.0.scene_world_origin();
    let projection = state.0.camera().projection();
    let hillshade_enabled = plan.contains(PainterPass::HillshadeOverlay);

    if !hillshade_enabled {
        for (entity, _, _, mut visibility, mesh_handle, mat_handle) in existing.iter_mut() {
            *visibility = Visibility::Hidden;
            deferred.keep_mesh(mesh_handle.0.clone());
            deferred.keep_hillshade_material(mat_handle.0.clone());
            commands.entity(entity).despawn();
        }
        return;
    }

    if terrain_meshes.is_empty() {
        for (entity, _, _, mut visibility, mesh_handle, mat_handle) in existing.iter_mut() {
            *visibility = Visibility::Hidden;
            deferred.keep_mesh(mesh_handle.0.clone());
            deferred.keep_hillshade_material(mat_handle.0.clone());
            commands.entity(entity).despawn();
        }
        return;
    }

    let Some(height_placeholder) = height_placeholder else {
        for (entity, _, _, mut visibility, mesh_handle, mat_handle) in existing.iter_mut() {
            *visibility = Visibility::Hidden;
            deferred.keep_mesh(mesh_handle.0.clone());
            deferred.keep_hillshade_material(mat_handle.0.clone());
            commands.entity(entity).despawn();
        }
        return;
    };

    let current_tiles: HashSet<TileId> = terrain_meshes.iter().map(|m| m.tile).collect();
    let all_renderable_meshes: Vec<_> = terrain_meshes
        .iter()
        .filter(|mesh| terrain_mesh_is_renderable(mesh))
        .collect();
    let all_renderable_tiles: HashSet<TileId> =
        all_renderable_meshes.iter().map(|mesh| mesh.tile).collect();
    let desired = non_overlapping_terrain_tiles(&all_renderable_tiles);
    let renderable_meshes: Vec<_> = all_renderable_meshes
        .into_iter()
        .filter(|mesh| desired.contains(&mesh.tile))
        .collect();
    let engine_generations: std::collections::HashMap<TileId, u64> = renderable_meshes
        .iter()
        .map(|&m| (m.tile, m.generation))
        .collect();
    let engine_gpu_path: std::collections::HashMap<TileId, bool> = renderable_meshes
        .iter()
        .map(|&m| (m.tile, supports_gpu_terrain_path(m, projection)))
        .collect();
    let engine_meshes: std::collections::HashMap<TileId, &TerrainMeshData> =
        renderable_meshes.iter().map(|&m| (m.tile, m)).collect();
    let keep_pending_refresh = |tile_id: TileId| {
        current_tiles.contains(&tile_id)
            && !engine_generations.contains_key(&tile_id)
            && !desired
                .iter()
                .any(|&desired_tile| tiles_overlap(desired_tile, tile_id))
    };

    for (entity, mut hillshade, _, mut visibility, mesh_handle, mat_handle) in existing.iter_mut() {
        let pending_refresh = keep_pending_refresh(hillshade.tile_id);
        let dominated = !desired.contains(&hillshade.tile_id) && !pending_refresh;
        let descriptor_changed = engine_meshes
            .get(&hillshade.tile_id)
            .is_some_and(|mesh| hillshade_descriptor_changed(&hillshade, mesh));
        let gpu_path_changed = engine_gpu_path
            .get(&hillshade.tile_id)
            .is_some_and(|&gpu| gpu != hillshade.gpu_displaced);
        let grid_resolution_changed = engine_meshes
            .get(&hillshade.tile_id)
            .is_some_and(|mesh| mesh.grid_resolution != hillshade.grid_resolution);
        if dominated
            || hillshade.projection != projection
            || gpu_path_changed
            || grid_resolution_changed
        {
            *visibility = Visibility::Hidden;
            deferred.keep_mesh(mesh_handle.0.clone());
            deferred.keep_hillshade_material(mat_handle.0.clone());
            commands.entity(entity).despawn();
            continue;
        }

        if descriptor_changed {
            let refreshed = if hillshade.gpu_displaced {
                match (
                    engine_meshes.get(&hillshade.tile_id),
                    materials.get_mut(&mat_handle.0),
                ) {
                    (Some(terrain_mesh), Some(mut material)) => {
                        material.height_texture = get_or_create_height_texture_handle(
                            &mut images,
                            &mut height_cache,
                            terrain_mesh,
                            &height_placeholder.0,
                        );
                        material.terrain = terrain_uniforms_for_mesh(
                            terrain_mesh,
                            camera_origin,
                            projection,
                            skirt_mask_for_tile(terrain_mesh.tile, &desired),
                        );
                        update_hillshade_entity_descriptor(&mut hillshade, terrain_mesh);
                        true
                    }
                    _ => false,
                }
            } else {
                false
            };

            if !refreshed {
                *visibility = Visibility::Hidden;
                deferred.keep_mesh(mesh_handle.0.clone());
                deferred.keep_hillshade_material(mat_handle.0.clone());
                commands.entity(entity).despawn();
            }
        }
    }

    let mut existing_ids = HashSet::with_capacity(desired.len());
    for (_, hillshade, mut transform, _, _, material_handle) in existing.iter_mut() {
        if !desired.contains(&hillshade.tile_id) && !keep_pending_refresh(hillshade.tile_id) {
            continue;
        }
        if engine_meshes
            .get(&hillshade.tile_id)
            .is_some_and(|mesh| hillshade_descriptor_changed(&hillshade, mesh))
        {
            continue;
        }
        existing_ids.insert(hillshade.tile_id);
        if hillshade.gpu_displaced {
            // Mirror terrain_sync: refresh the whole-edge skirt mask each
            // frame without a respawn.
            let mask = skirt_mask_for_tile(hillshade.tile_id, &desired);
            if let Some(mut material) = materials.get_mut(&material_handle.0) {
                material.terrain.options.y = (mask & 0xF) as f32;
            }
            transform.translation = Vec3::ZERO;
            if let Some(mut material) = materials.get_mut(&material_handle.0) {
                material.terrain.scene_origin = scene_origin_uniform(camera_origin, projection);
            }
        } else {
            let offset = hillshade.spawn_origin - camera_origin;
            transform.translation = Vec3::new(offset.x as f32, offset.y as f32, offset.z as f32);
        }
    }

    let Some(placeholder) = placeholder else {
        return;
    };

    for terrain_mesh in renderable_meshes {
        if !existing_ids.insert(terrain_mesh.tile) {
            continue;
        }

        let gpu_displaced = supports_gpu_terrain_path(terrain_mesh, projection);
        let (mesh_handle, material, transform) = if gpu_displaced {
            let mesh_handle = get_or_create_shared_grid_mesh_handle(
                &mut meshes,
                &mut shared_grids,
                terrain_mesh.grid_resolution,
            );
            let height_handle = get_or_create_height_texture_handle(
                &mut images,
                &mut height_cache,
                terrain_mesh,
                &height_placeholder.0,
            );
            let material = HillshadeMaterial {
                hillshade_texture: placeholder.0.clone(),
                terrain: terrain_uniforms_for_mesh(
                    terrain_mesh,
                    camera_origin,
                    projection,
                    skirt_mask_for_tile(terrain_mesh.tile, &desired),
                ),
                height_texture: height_handle,
                ..HillshadeMaterial::default()
            };
            (mesh_handle, material, Transform::IDENTITY)
        } else {
            let materialized = materialize_terrain_mesh(
                terrain_mesh,
                projection,
                rustial_engine::effective_skirt_height(terrain_mesh),
            );
            if materialized.positions.is_empty() || materialized.indices.is_empty() {
                continue;
            }

            let positions: Vec<[f32; 3]> = materialized
                .positions
                .iter()
                .map(|p| {
                    [
                        (p[0] - camera_origin.x) as f32,
                        (p[1] - camera_origin.y) as f32,
                        (p[2] - camera_origin.z) as f32,
                    ]
                })
                .collect();

            let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
            mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, materialized.normals.clone());
            mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, materialized.uvs.clone());
            mesh.insert_indices(Indices::U32(materialized.indices.clone()));

            let mesh_handle = meshes.add(mesh);
            let mut terrain = terrain_uniforms_for_mesh(
                terrain_mesh,
                camera_origin,
                projection,
                skirt_mask_for_tile(terrain_mesh.tile, &desired),
            );
            terrain.options.x = 0.0;
            let material = HillshadeMaterial {
                hillshade_texture: placeholder.0.clone(),
                height_texture: height_placeholder.0.clone(),
                terrain,
                ..HillshadeMaterial::default()
            };
            (mesh_handle, material, Transform::IDENTITY)
        };

        let material_handle = materials.add(material);

        commands.spawn((
            Mesh3d(mesh_handle),
            MeshMaterial3d(material_handle),
            transform,
            Visibility::Hidden,
            NoFrustumCulling,
            HillshadeEntity {
                tile_id: terrain_mesh.tile,
                spawn_origin: camera_origin,
                projection,
                gpu_displaced,
                elevation_source_tile: terrain_mesh.elevation_source_tile,
                elevation_region: terrain_mesh.elevation_region,
                grid_resolution: terrain_mesh.grid_resolution,
                vertical_exaggeration: terrain_mesh.vertical_exaggeration,
                mesh_generation: terrain_mesh.generation,
            },
        ));
    }
}
