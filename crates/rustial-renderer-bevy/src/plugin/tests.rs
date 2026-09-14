//! Unit tests for the Bevy plugin.

use super::setup::terrain_cache_size;
#[cfg(not(feature = "http-tiles"))]
use super::setup::DEFAULT_TERRAIN_CACHE_SIZE;
use super::*;
use crate::components::HillshadeEntity;
use crate::components::{MapCamera, ModelEntity, TerrainEntity, TileEntity, VectorEntity};
use crate::tile_fog_material::TileFogMaterial;
use bevy::camera::Projection;
use bevy::mesh::VertexAttributeValues;
use bevy::prelude::*;
use glam::DVec3;
use rustial_engine::rustial_math::{GeoCoord, TileId};
use rustial_engine::{
    build_terrain_descriptor, CameraMode, CameraProjection, ElevationGrid, Feature,
    FeatureCollection, Geometry, ModelLayer, Point, TerrainMeshData, VectorLayer, VectorStyle,
};

    /// Build a minimal Bevy `App` with the plugin for headless testing.
    ///
    /// Inserts bare-minimum asset stores (`Mesh`, `StandardMaterial`,
    /// `Image`) and the `TaskPoolPlugin` so that
    /// systems requiring async task pools or frame tracking do not panic.
    /// Does **not** add the full `DefaultPlugins` -- there is no GPU,
    /// no window, and no render graph.  Systems that touch Bevy
    /// rendering internals beyond asset stores will fail; these tests
    /// only exercise the ECS + engine logic.
    fn test_app() -> App {
        let mut app = App::new();
        app.add_plugins(bevy::app::TaskPoolPlugin::default());
        app.add_plugins(bevy::time::TimePlugin);
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<StandardMaterial>>();
        app.init_resource::<Assets<Image>>();
        app.add_plugins(RustialBevyPlugin);
        app
    }

    #[cfg(feature = "http-tiles")]
    fn strip_builtin_http_tile_layer_system(mut state: ResMut<MapStateResource>) {
        if let Some(idx) = state.layers().index_of("__rustial_builtin_http_tiles") {
            let _ = state.layers_mut().remove(idx);
        }
    }

    /// Terrain-only headless tests must not inherit the built-in HTTP raster
    /// layer installed by `http-tiles` Startup.
    #[cfg(feature = "http-tiles")]
    fn strip_builtin_http_tile_layer(app: &mut App) {
        use crate::systems::tile_fetch;
        app.add_systems(
            Startup,
            strip_builtin_http_tile_layer_system.after(tile_fetch::setup_engine_http_tile_layer),
        );
    }

    fn flat_test_terrain_mesh(tile: TileId, resolution: u16) -> TerrainMeshData {
        let elevation = ElevationGrid::flat(tile, u32::from(resolution), u32::from(resolution));
        build_terrain_descriptor(&tile, &elevation, resolution, 1.0, 1)
    }

    fn pending_test_terrain_mesh(tile: TileId, resolution: u16) -> TerrainMeshData {
        let elevation = ElevationGrid::flat(tile, u32::from(resolution), u32::from(resolution));
        build_terrain_descriptor(&tile, &elevation, resolution, 1.0, 0)
    }

    struct PendingElevationSource;

    impl rustial_engine::ElevationSource for PendingElevationSource {
        fn request(&self, _id: TileId) {}

        fn poll(&self) -> Vec<(TileId, Result<ElevationGrid, rustial_engine::TerrainError>)> {
            Vec::new()
        }
    }

    struct ConstantElevationSource {
        elevation: f32,
        width: u32,
        height: u32,
        pending: std::sync::Mutex<Vec<TileId>>,
    }

    impl ConstantElevationSource {
        fn new(elevation: f32, width: u32, height: u32) -> Self {
            Self {
                elevation,
                width,
                height,
                pending: std::sync::Mutex::new(Vec::new()),
            }
        }
    }

    impl rustial_engine::ElevationSource for ConstantElevationSource {
        fn request(&self, id: TileId) {
            self.pending.lock().expect("pending mutex").push(id);
        }

        fn poll(&self) -> Vec<(TileId, Result<ElevationGrid, rustial_engine::TerrainError>)> {
            let tiles = std::mem::take(&mut *self.pending.lock().expect("pending mutex"));
            tiles
                .into_iter()
                .map(|id| {
                    let len = (self.width * self.height) as usize;
                    let grid = ElevationGrid::from_data(
                        id,
                        self.width,
                        self.height,
                        vec![self.elevation; len],
                    )
                    .expect("valid constant elevation grid");
                    (id, Ok(grid))
                })
                .collect()
        }
    }

    #[test]
    fn plugin_inserts_map_state_and_spawns_camera() {
        let mut app = test_app();
        app.update();

        assert!(app.world().contains_resource::<MapStateResource>());
        let camera_count = {
            let world = app.world_mut();
            world.query::<&MapCamera>().iter(world).count()
        };
        assert_eq!(camera_count, 1);
    }

    /// Regression: the plugin must force a non-blocking `WinitSettings`
    /// update mode for both focused and unfocused windows. Bevy 0.16+'s
    /// default `game()` profile throttles unfocused windows to ~1 Hz,
    /// which freezes the camera animator the moment the user clicks
    /// away to a terminal or devtools.
    ///
    /// We use `UpdateMode::Continuous` (which translates to winit's
    /// `ControlFlow::Poll`) so frame pacing is provided exclusively by
    /// the AutoNoVsync swap chain rather than any OS-driven event/timer
    /// wake-up, giving the highest achievable FPS for the map workload.
    #[test]
    fn plugin_forces_continuous_update_mode_for_unfocused_windows() {
        use bevy::winit::{UpdateMode, WinitSettings};
        let app = test_app();
        let settings = app
            .world()
            .get_resource::<WinitSettings>()
            .expect("RustialBevyPlugin must insert WinitSettings");
        assert!(
            matches!(settings.focused_mode, UpdateMode::Continuous),
            "focused_mode must be Continuous so the renderer is not \
             gated by the OS compositor, got {:?}",
            settings.focused_mode,
        );
        assert!(
            matches!(settings.unfocused_mode, UpdateMode::Continuous),
            "unfocused_mode must be Continuous so the camera animator \
             keeps ticking when focus is in another window, got {:?}",
            settings.unfocused_mode,
        );
    }

    #[test]
    fn plugin_sync_tiles_spawns_tile_entities() {
        let mut app = test_app();
        app.update();
        app.update();

        let tile_count = {
            let world = app.world_mut();
            world.query::<&TileEntity>().iter(world).count()
        };
        assert!(
            tile_count > 0,
            "expected at least one tile entity to be spawned"
        );
    }

    #[test]
    fn plugin_sync_terrain_with_enabled_terrain() {
        let mut app = test_app();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            use rustial_engine::{TerrainConfig, TerrainManager};
            let config = TerrainConfig {
                enabled: true,
                mesh_resolution: 4,
                source: Box::new(PendingElevationSource),
                ..TerrainConfig::default()
            };
            state.0.set_terrain(TerrainManager::new(config, 100));
            state
                .0
                .set_terrain_meshes(vec![flat_test_terrain_mesh(TileId::new(0, 0, 0), 4)]);
        }

        // The test seeds explicit terrain output for this frame.
        app.update();

        let terrain_count = {
            let world = app.world_mut();
            world.query::<&TerrainEntity>().iter(world).count()
        };
        assert!(terrain_count > 0, "expected at least one terrain entity");

        let hillshade_count = {
            let world = app.world_mut();
            world.query::<&HillshadeEntity>().iter(world).count()
        };
        assert_eq!(
            hillshade_count, 0,
            "no hillshade layer means no overlay entities"
        );
    }

    #[test]
    fn plugin_does_not_spawn_flat_tiles_when_terrain_is_enabled_without_meshes() {
        let mut app = test_app();
        #[cfg(feature = "http-tiles")]
        strip_builtin_http_tile_layer(&mut app);

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            use rustial_engine::{FlatElevationSource, TerrainConfig, TerrainManager};
            let config = TerrainConfig {
                enabled: true,
                mesh_resolution: 4,
                source: Box::new(FlatElevationSource::new(4, 4)),
                ..TerrainConfig::default()
            };
            state.0.set_terrain(TerrainManager::new(config, 100));
            state.0.set_terrain_meshes(Vec::new());
        }

        app.update();
        app.update();

        let tile_count = {
            let world = app.world_mut();
            world.query::<&TileEntity>().iter(world).count()
        };
        assert_eq!(tile_count, 0, "terrain mode should not spawn flat tiles");
    }

    #[test]
    fn plugin_does_not_spawn_flat_tiles_while_terrain_dem_is_pending() {
        let mut app = test_app();
        #[cfg(feature = "http-tiles")]
        strip_builtin_http_tile_layer(&mut app);

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            use rustial_engine::{TerrainConfig, TerrainManager};
            let config = TerrainConfig {
                enabled: true,
                mesh_resolution: 4,
                source: Box::new(PendingElevationSource),
                ..TerrainConfig::default()
            };
            state.0.set_terrain(TerrainManager::new(config, 100));
            state
                .0
                .set_terrain_meshes(vec![pending_test_terrain_mesh(TileId::new(0, 0, 0), 4)]);
        }

        app.update();
        app.update();

        let (tile_count, terrain_count) = {
            let world = app.world_mut();
            let tile_count = world.query::<&TileEntity>().iter(world).count();
            let terrain_count = world.query::<&TerrainEntity>().iter(world).count();
            (tile_count, terrain_count)
        };

        assert_eq!(tile_count, 0, "terrain mode should not spawn flat tiles");
        assert_eq!(
            terrain_count, 0,
            "pending zero-DEM terrain placeholders should not render"
        );
    }

    #[test]
    fn plugin_spawns_loaded_terrain_while_some_dem_is_pending() {
        let mut app = test_app();
        let loaded_tile = TileId::new(1, 0, 0);
        let pending_tile = TileId::new(1, 1, 1);

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            use rustial_engine::{TerrainConfig, TerrainManager};
            let config = TerrainConfig {
                enabled: true,
                mesh_resolution: 4,
                source: Box::new(PendingElevationSource),
                ..TerrainConfig::default()
            };
            state.0.set_terrain(TerrainManager::new(config, 100));
            state.0.set_terrain_meshes(vec![
                flat_test_terrain_mesh(loaded_tile, 4),
                pending_test_terrain_mesh(pending_tile, 4),
            ]);
        }

        app.update();

        let (tile_count, terrain_tiles) = {
            let world = app.world_mut();
            let tile_count = world.query::<&TileEntity>().iter(world).count();
            let terrain_tiles = world
                .query::<&TerrainEntity>()
                .iter(world)
                .map(|terrain| terrain.tile_id)
                .collect::<Vec<_>>();
            (tile_count, terrain_tiles)
        };

        assert_eq!(tile_count, 0, "terrain mode should not spawn flat tiles");
        assert_eq!(terrain_tiles, vec![loaded_tile]);
    }

    #[test]
    fn plugin_sync_vectors_with_data() {
        let mut app = test_app();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.push_layer(Box::new(VectorLayer::new(
                "test_vector",
                FeatureCollection {
                    features: vec![Feature {
                        geometry: Geometry::Point(Point {
                            coord: GeoCoord::from_lat_lon(48.8566, 2.3522),
                        }),
                        properties: Default::default(),
                    }],
                },
                VectorStyle::default(),
            )));
        }

        app.update();

        let vec_count = {
            let world = app.world_mut();
            world.query::<&VectorEntity>().iter(world).count()
        };
        assert!(vec_count > 0, "expected at least one vector entity");
    }

    #[test]
    fn plugin_sync_models_with_data() {
        let mut app = test_app();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            use rustial_engine::rustial_math::GeoCoord;
            use rustial_engine::{ModelInstance, ModelMesh};
            let mesh = ModelMesh {
                positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                normals: vec![[0.0, 0.0, 1.0]; 3],
                uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                indices: vec![0, 1, 2],
                material: rustial_engine::PbrMaterial::default(),
            };
            let instance = ModelInstance::new(GeoCoord::from_lat_lon(48.8566, 2.3522), mesh);
            let mut layer = ModelLayer::new("test_models");
            layer.add(instance);
            state.0.push_layer(Box::new(layer));
        }

        app.update();
        app.update();

        let model_count = {
            let world = app.world_mut();
            world.query::<&ModelEntity>().iter(world).count()
        };
        assert!(model_count > 0, "expected at least one model entity");
    }

    #[test]
    fn disabled_terrain_produces_no_terrain_entities() {
        let mut app = test_app();
        app.update();
        app.update();

        let terrain_count = {
            let world = app.world_mut();
            world.query::<&TerrainEntity>().iter(world).count()
        };
        assert_eq!(terrain_count, 0);
    }

    #[test]
    fn config_sets_center_and_zoom() {
        let mut app = App::new();
        app.add_plugins(bevy::app::TaskPoolPlugin::default());
        app.add_plugins(bevy::time::TimePlugin);
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<StandardMaterial>>();
        app.init_resource::<Assets<Image>>();
        app.insert_resource(RustialBevyConfig {
            center: (51.1, 17.0),
            zoom: 10,
            viewport: (1280, 720),
            ..default()
        });
        app.add_plugins(RustialBevyPlugin);
        app.update();

        let state = app.world().resource::<MapStateResource>();
        assert!((state.0.camera().target().lat - 51.1).abs() < 0.01);
        assert!((state.0.camera().target().lon - 17.0).abs() < 0.01);
    }

    #[test]
    fn plugin_sync_tiles_rebuilds_for_equirectangular_projection() {
        let mut app = test_app();
        app.update();
        app.update();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state
                .0
                .set_camera_projection(CameraProjection::Equirectangular);
        }

        app.update();
        app.update();

        let visible_count = app
            .world()
            .resource::<MapStateResource>()
            .0
            .visible_tiles()
            .len();
        assert!(
            visible_count > 0,
            "expected visible tiles after projection switch"
        );

        let world = app.world_mut();
        let mut query = world.query::<&TileEntity>();
        let tiles: Vec<_> = query.iter(world).collect();
        assert!(
            !tiles.is_empty(),
            "expected tile entities after projection switch"
        );
        assert!(tiles
            .iter()
            .all(|tile| tile.projection == CameraProjection::Equirectangular));
    }

    #[test]
    fn plugin_sync_camera_uses_orthographic_projection_component() {
        let mut app = test_app();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_camera_mode(CameraMode::Orthographic);
            state.0.set_camera_projection(CameraProjection::WebMercator);
        }

        app.update();
        app.update();

        let world = app.world_mut();
        let mut query = world.query::<(&MapCamera, &Projection)>();
        let (_, projection) = query.single(world).expect("map camera should exist");
        assert!(matches!(projection, Projection::Orthographic(_)));
    }

    #[test]
    fn plugin_sync_camera_orbits_loaded_terrain_surface() {
        // New contract: the orbital eye moves freely; sync_camera only
        // clamps the eye Z above the terrain when the camera is within
        // TERRAIN_CLEARANCE_METERS (50 m) of the loaded surface beneath
        // the orbit target.  This test covers both regimes.
        let mut app = test_app();
        let target = GeoCoord::from_lat_lon(45.8326, 6.8652);
        let source_elevation: f32 = 1_200.0;
        let exaggeration: f64 = 2.0;
        let terrain_z = source_elevation * exaggeration as f32; // 2400 m

        app.update();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            use rustial_engine::{TerrainConfig, TerrainManager};
            state.0.set_viewport(1280, 720);
            state.0.set_camera_target(target);
            // High-altitude regime: eye well above terrain, no clamp.
            state.0.set_camera_distance(10_000.0);
            state.0.set_camera_pitch(60.0_f64.to_radians());
            state.0.set_terrain(TerrainManager::new(
                TerrainConfig {
                    enabled: true,
                    mesh_resolution: 4,
                    vertical_exaggeration: exaggeration,
                    source: Box::new(ConstantElevationSource::new(source_elevation, 4, 4)),
                    ..TerrainConfig::default()
                },
                100,
            ));

            state.0.update_terrain();
            state.0.update_terrain();
            state
                .0
                .set_terrain_meshes(vec![flat_test_terrain_mesh(TileId::new(0, 0, 0), 4)]);
            assert!(state.0.elevation_at(&target).is_some());
        }

        use bevy::ecs::system::RunSystemOnce;
        app.world_mut()
            .run_system_once(crate::systems::camera_sync::sync_camera)
            .expect("sync_camera should run");

        // High-altitude: eye.z == cam.eye_offset().z (no terrain lift).
        let raw_eye_z_high = {
            let state = app.world().resource::<MapStateResource>();
            state.0.camera().eye_offset().z as f32
        };
        {
            let world = app.world_mut();
            let mut query = world.query::<(&MapCamera, &Transform)>();
            let (_, transform) = query.single(world).expect("map camera should exist");
            assert!(
                (transform.translation.z - raw_eye_z_high).abs() < 1e-3,
                "high-altitude eye should NOT be lifted by terrain elevation: \
                 actual_z={} raw_eye_z={} (terrain_z={terrain_z})",
                transform.translation.z,
                raw_eye_z_high,
            );
            assert!(
                transform.translation.z > terrain_z as f32 + 50.0,
                "high-altitude eye should sit well above the terrain surface \
                 (expected > {}, got {})",
                terrain_z + 50.0,
                transform.translation.z,
            );
        }

        // Low-altitude regime: shrink distance so the orbital eye Z
        // would sit below terrain_z + clearance; the clamp must lift
        // it to exactly `terrain_z + TERRAIN_CLEARANCE_METERS`.
        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            // distance * cos(60°) = distance * 0.5.  Pick a distance
            // small enough that raw eye Z < terrain_z + 50.
            state.0.set_camera_distance(100.0); // eye.z ≈ 50 m
        }
        app.world_mut()
            .run_system_once(crate::systems::camera_sync::sync_camera)
            .expect("sync_camera should run (low altitude)");

        let raw_eye_z_low = {
            let state = app.world().resource::<MapStateResource>();
            state.0.camera().eye_offset().z as f32
        };
        let expected_clamped_z = terrain_z as f32 + 50.0;
        assert!(
            raw_eye_z_low < expected_clamped_z,
            "test setup invalid: raw eye Z ({raw_eye_z_low}) should be below \
             clamp threshold ({expected_clamped_z})"
        );
        {
            let world = app.world_mut();
            let mut query = world.query::<(&MapCamera, &Transform)>();
            let (_, transform) = query.single(world).expect("map camera should exist");
            assert!(
                (transform.translation.z - expected_clamped_z).abs() < 1e-3,
                "low-altitude eye should be clamped to terrain_z + 50 m: \
                 actual_z={} expected={} raw_eye_z={raw_eye_z_low}",
                transform.translation.z,
                expected_clamped_z,
            );
        }
    }

    #[test]
    fn plugin_sync_camera_uses_perspective_projection_for_equirectangular() {
        let mut app = test_app();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_camera_mode(CameraMode::Perspective);
            state
                .0
                .set_camera_projection(CameraProjection::Equirectangular);
        }

        app.update();
        app.update();

        {
            let world = app.world_mut();
            let mut query = world.query::<(&MapCamera, &Projection)>();
            let (_, projection) = query.single(world).expect("map camera should exist");
            assert!(matches!(projection, Projection::Perspective(_)));
        }

        let state = app.world().resource::<MapStateResource>();
        assert_eq!(
            state.0.camera().projection(),
            CameraProjection::Equirectangular
        );
    }

    #[test]
    fn plugin_sync_camera_uses_orthographic_projection_for_equirectangular() {
        let mut app = test_app();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_camera_mode(CameraMode::Orthographic);
            state
                .0
                .set_camera_projection(CameraProjection::Equirectangular);
        }

        app.update();
        app.update();

        {
            let world = app.world_mut();
            let mut query = world.query::<(&MapCamera, &Projection)>();
            let (_, projection) = query.single(world).expect("map camera should exist");
            assert!(matches!(projection, Projection::Orthographic(_)));
        }

        let state = app.world().resource::<MapStateResource>();
        assert_eq!(
            state.0.camera().projection(),
            CameraProjection::Equirectangular
        );
    }

    #[test]
    fn plugin_sync_tiles_places_projected_equirectangular_geometry() {
        let mut app = test_app();
        app.update();
        app.update();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state
                .0
                .set_camera_projection(CameraProjection::Equirectangular);
        }

        app.update();
        app.update();

        let visible_count = app
            .world()
            .resource::<MapStateResource>()
            .0
            .visible_tiles()
            .len();
        assert!(
            visible_count > 0,
            "expected visible tiles after switching to equirectangular projection"
        );

        let tile_id = {
            let state = app.world().resource::<MapStateResource>();
            state
                .0
                .visible_tiles()
                .first()
                .map(|tile| tile.target)
                .expect("expected at least one visible tile")
        };

        let expected_sw = {
            let state = app.world().resource::<MapStateResource>();
            let camera_origin = state.0.scene_world_origin();
            DVec3::from_array(
                CameraProjection::Equirectangular.project_tile_corner(&tile_id, 0.0, 1.0),
            ) - camera_origin
        };

        let world = app.world_mut();
        let mut query = world.query::<(&TileEntity, &Mesh3d, &Transform)>();
        let (tile, mesh3d, transform) = query
            .iter(world)
            .find(|(tile, _, _)| tile.tile_id == tile_id)
            .expect("expected projected tile entity");

        assert_eq!(tile.projection, CameraProjection::Equirectangular);

        let meshes = world.resource::<Assets<Mesh>>();
        let mesh = meshes.get(&mesh3d.0).expect("tile mesh should exist");
        let positions = match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(VertexAttributeValues::Float32x3(values)) => values,
            other => panic!("unexpected tile position attribute: {other:?}"),
        };

        let actual_sw = [
            positions[0][0] + transform.translation.x,
            positions[0][1] + transform.translation.y,
            positions[0][2] + transform.translation.z,
        ];
        assert!((actual_sw[0] - expected_sw.x as f32).abs() < 1e-3);
        assert!((actual_sw[1] - expected_sw.y as f32).abs() < 1e-3);
        assert!((actual_sw[2] - expected_sw.z as f32).abs() < 1e-3);
    }

    #[test]
    fn plugin_sync_terrain_repositions_entities_when_scene_origin_changes() {
        let mut app = test_app();

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            use rustial_engine::{FlatElevationSource, TerrainConfig, TerrainManager};
            state.0.set_terrain(TerrainManager::new(
                TerrainConfig {
                    enabled: true,
                    mesh_resolution: 2,
                    source: Box::new(FlatElevationSource::new(2, 2)),
                    ..TerrainConfig::default()
                },
                16,
            ));
            state
                .0
                .set_camera_projection(CameraProjection::Equirectangular);
            state
                .0
                .set_camera_target(GeoCoord::from_lat_lon(10.0, 20.0));
            state.0.update_camera(1.0 / 60.0);
            state
                .0
                .set_terrain_meshes(vec![flat_test_terrain_mesh(TileId::new(0, 0, 0), 2)]);
        }

        app.update();

        let terrain_mesh_count = app
            .world()
            .resource::<MapStateResource>()
            .0
            .terrain_meshes()
            .len();
        assert!(
            terrain_mesh_count > 0,
            "expected terrain meshes after initial sync"
        );

        let (tile_id, spawn_origin) = {
            let world = app.world_mut();
            let mut query = world.query::<&TerrainEntity>();
            query
                .iter(world)
                .map(|terrain| (terrain.tile_id, terrain.spawn_origin))
                .next()
                .expect("expected terrain entity after initial sync")
        };

        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state
                .0
                .set_camera_target(GeoCoord::from_lat_lon(10.5, 20.5));
            state.0.update_camera(1.0 / 60.0);
            state
                .0
                .set_terrain_meshes(vec![flat_test_terrain_mesh(TileId::new(0, 0, 0), 2)]);
        }

        app.update();

        let current_origin = app
            .world()
            .resource::<MapStateResource>()
            .0
            .scene_world_origin();
        let expected = spawn_origin - current_origin;
        let world = app.world_mut();
        let mut query =
            world.query::<(&TerrainEntity, &Transform, &MeshMaterial3d<TileFogMaterial>)>();
        let (terrain, transform, material_handle) = query
            .iter(world)
            .find(|(terrain, _, _)| terrain.tile_id == tile_id)
            .expect("expected terrain entity");

        assert_eq!(terrain.spawn_origin, spawn_origin);

        if terrain.gpu_displaced {
            assert!(transform.translation.length() < 1e-6);

            let materials = world.resource::<Assets<TileFogMaterial>>();
            let material = materials
                .get(&material_handle.0)
                .expect("terrain material should exist");
            assert!((material.terrain.scene_origin.x - current_origin.x as f32).abs() < 1e-3);
            assert!((material.terrain.scene_origin.y - current_origin.y as f32).abs() < 1e-3);
            assert!((material.terrain.scene_origin.z - current_origin.z as f32).abs() < 1e-3);
        } else {
            assert!((transform.translation.x - expected.x as f32).abs() < 1e-3);
            assert!((transform.translation.y - expected.y as f32).abs() < 1e-3);
            assert!((transform.translation.z - expected.z as f32).abs() < 1e-3);
        }
    }

    #[cfg(feature = "http-tiles")]
    #[test]
    fn terrain_cache_size_matches_tile_fetch_budget() {
        let config = crate::systems::tile_fetch::TileFetchConfig {
            max_cached: 1024,
            ..Default::default()
        };

        assert_eq!(terrain_cache_size(Some(&config)), 1024);
    }

    #[cfg(not(feature = "http-tiles"))]
    #[test]
    fn terrain_cache_size_uses_default_without_http_tiles() {
        assert_eq!(terrain_cache_size(), DEFAULT_TERRAIN_CACHE_SIZE);
    }
