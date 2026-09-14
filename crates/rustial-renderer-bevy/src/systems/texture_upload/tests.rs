//! Unit tests for texture upload.

use super::cache::UploadedTextureKey;
use super::*;
use crate::components::{HillshadeEntity, TerrainEntity, TileEntity};
use crate::hillshade_material::HillshadeMaterial;
use crate::plugin::MapStateResource;
use crate::systems::tile_sync::TileEntityPool;
use crate::tile_fog_material::TileFogMaterial;
use bevy::prelude::*;
use glam::DVec3;
use rustial_engine::{MapState, TileData, TileTextureRegion, VisibleTile};
use std::collections::HashMap;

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
        // More terrain tiles than the per-frame mip upload budget so some stay
        // hidden until a later frame instead of waiting for the full set.
        let tiles = (0..(MAX_MIP_UPLOADS_PER_FRAME + 3))
            .map(|x| TileId {
                zoom: 3,
                x: x as u32,
                y: 2,
            })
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

        // Prime the parent texture into the upload cache so the crossfade
        // parent quad can bind it without consuming a mip-upload slot.
        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(vec![VisibleTile {
                target: parent,
                actual: parent,
                data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                    2,
                    2,
                    vec![64; 16].into(),
                ))),
                fade_opacity: 1.0,
            }]);
        }
        let _ = spawn_flat_tile_entity(&mut app, parent, parent);
        app.update();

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
        // Immediate parents only: fallback search depth is 1.
        let parents = (0..3u32)
            .map(|x| TileId::new(4, x, 0))
            .collect::<Vec<_>>();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_visible_tiles(
                parents
                    .iter()
                    .copied()
                    .map(|parent| VisibleTile {
                        target: parent,
                        actual: parent,
                        data: Some(TileData::Raster(rustial_engine::DecodedImage::new(
                            2,
                            2,
                            vec![255; 16].into(),
                        ))),
                        fade_opacity: 1.0,
                    })
                    .collect(),
            );
        }

        let mut parent_materials = Vec::new();
        for &parent in &parents {
            let material = {
                let mut materials = app.world_mut().resource_mut::<Assets<TileFogMaterial>>();
                materials.add(TileFogMaterial::default())
            };
            parent_materials.push((parent, material.clone()));
            app.world_mut().spawn((
                TileEntity {
                    tile_id: parent,
                    texture_tile_id: parent,
                    spawn_origin: DVec3::ZERO,
                    projection: rustial_engine::CameraProjection::default(),
                    has_exact_texture: false,
                },
                MeshMaterial3d(material),
                Visibility::Hidden,
            ));
        }

        app.update();

        let parent_textures = {
            let world = app.world_mut();
            let materials = world.resource::<Assets<TileFogMaterial>>();
            parent_materials
                .iter()
                .map(|(parent, handle)| {
                    (
                        *parent,
                        materials
                            .get(handle)
                            .and_then(|material| material.tile_texture.clone())
                            .expect("parent texture should be uploaded first"),
                    )
                })
                .collect::<HashMap<_, _>>()
        };

        let exact_tiles = parents
            .iter()
            .flat_map(|parent| parent.children())
            .take(MAX_MIP_UPLOADS_PER_FRAME + 2)
            .collect::<Vec<_>>();
        assert!(
            exact_tiles.len() > MAX_MIP_UPLOADS_PER_FRAME,
            "fixture must exceed mip upload budget"
        );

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
            let parent = tile_id.parent().expect("exact tile should have parent");
            if material.tile_texture.as_ref() == parent_textures.get(&parent) {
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

