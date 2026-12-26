//! Unit tests for the Bevy plugin.

use super::setup::terrain_cache_size;
#[cfg(not(feature = "http-tiles"))]
use super::setup::DEFAULT_TERRAIN_CACHE_SIZE;
use super::*;
use crate::components::HillshadeEntity;
use crate::components::{MapCamera, ModelEntity, TerrainEntity, TileEntity, VectorEntity};
use crate::materials::VectorGenericMaterial;
use crate::tile_fog_material::TileFogMaterial;
use bevy::camera::Projection;
use bevy::mesh::{UvChannel, VertexAttributeValues};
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
fn settled_tiles_emit_no_modifications_when_idle_or_rotating() {
    use crate::tile_fog_material::FogUniforms;
    type TileEvent = AssetEvent<TileFogMaterial>;
    let mut app = test_app();
    app.add_plugins(AssetPlugin::default())
        .init_asset::<TileFogMaterial>();
    app.update();
    app.configure_sets(PreUpdate, crate::RustialSet::Engine.run_if(|| false));
    app.update();
    let world = app.world();
    let materials = world.resource::<Assets<TileFogMaterial>>();
    assert!(!materials.is_empty());
    let atlas = world.resource::<crate::drape::DrapeAtlas>();
    assert_ne!(atlas.texture, Handle::default());
    assert_eq!(
        world.resource::<FogUniforms>().drape_bounds,
        atlas.world_bounds
    );
    let mut events = world.resource::<Messages<TileEvent>>().get_cursor_current();
    let initial_eye = world.resource::<FogUniforms>().eye_pos;
    for pitch in [None, None, Some(0.4), Some(0.5)] {
        if let Some(angle) = pitch {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state.0.set_camera_pitch(angle);
            state.0.update_camera(1.0 / 60.0);
        }
        app.update();
        let changes = events
            .read(app.world().resource::<Messages<TileEvent>>())
            .count();
        assert_eq!(
            changes, 0,
            "unexpected tile asset events at pitch {pitch:?}"
        );
    }
    assert_ne!(app.world().resource::<FogUniforms>().eye_pos, initial_eye);
    app.world_mut()
        .resource_mut::<MapStateResource>()
        .0
        .set_ground_translucency(Some(
            rustial_engine::GroundTranslucency::try_new(0.3, 0.5).unwrap(),
        ));
    app.update();
    assert!(events
        .read(app.world().resource::<Messages<TileEvent>>())
        .any(|event| matches!(event, AssetEvent::Modified { .. })));
}

#[test]
fn camera_pan_keeps_terrain_instances_and_materials_clean() {
    use crate::tile_fog_material::{FogUniforms, GroundInstance, GroundInstances};
    use bevy::mesh::MeshTag;
    use rustial_engine::{TerrainConfig, TerrainManager};
    let mut app = test_app();
    app.add_plugins(AssetPlugin::default())
        .init_asset::<TileFogMaterial>();
    crate::systems::distance_fog::register(&mut app);
    app.configure_sets(PreUpdate, crate::RustialSet::Engine.run_if(|| false));
    app.update();
    let tiles = TileId::new(17, 123456, 45678).children();
    {
        let mut state = app.world_mut().resource_mut::<MapStateResource>();
        state.0.set_terrain(TerrainManager::new(
            TerrainConfig {
                enabled: true,
                source: Box::new(PendingElevationSource),
                ..default()
            },
            16,
        ));
        state.0.set_terrain_meshes(
            tiles
                .iter()
                .map(|&tile| flat_test_terrain_mesh(tile, 4))
                .collect(),
        );
    }
    app.update();
    app.update();
    let world = app.world_mut();
    let mut query = world.query::<(&TerrainEntity, &GroundInstance, &MeshTag)>();
    let rows = world.resource::<GroundInstances>().rows.clone();
    let mut slots = std::collections::HashSet::new();
    for (terrain, instance, tag) in query.iter(world) {
        assert!(terrain.gpu_displaced);
        assert!(slots.insert(tag.value));
        assert_eq!(rows[tag.value as usize], *instance);
    }
    assert_eq!(slots.len(), tiles.len());
    let mut materials = world
        .resource::<Messages<AssetEvent<TileFogMaterial>>>()
        .get_cursor_current();
    let texture_rows = world.resource::<GroundInstances>().texture_rows;
    let initial = world.resource::<FogUniforms>().origin;
    for lon in [159.082, 159.083, 159.083] {
        {
            let mut state = app.world_mut().resource_mut::<MapStateResource>();
            state
                .0
                .set_camera_target(GeoCoord::from_lat_lon(47.25, lon));
            state.0.update_camera(1.0 / 60.0);
        }
        app.update();
        let world = app.world();
        assert_eq!(materials.read(world.resource()).count(), 0);
        assert_eq!(
            world.resource::<GroundInstances>().texture_rows,
            texture_rows
        );
    }
    assert_ne!(app.world().resource::<FogUniforms>().origin, initial);
}

#[test]
fn ground_instance_texture_growth_reprepares_ground_materials() {
    use crate::tile_fog_material::{GroundInstance, GroundInstances, GROUND_INSTANCES_PER_ROW};
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, AssetPlugin::default()))
        .init_asset::<TileFogMaterial>();
    crate::systems::distance_fog::register(&mut app);
    let _material = app
        .world_mut()
        .resource_mut::<Assets<TileFogMaterial>>()
        .add(TileFogMaterial::default());
    app.world_mut()
        .spawn_batch((0..GROUND_INSTANCES_PER_ROW).map(|_| GroundInstance::default()));
    app.update();
    let mut events = app
        .world()
        .resource::<Messages<AssetEvent<TileFogMaterial>>>()
        .get_cursor_current();
    assert_eq!(app.world().resource::<GroundInstances>().texture_rows, 1);

    app.world_mut().spawn(GroundInstance::default());
    app.update();

    let instances = app.world().resource::<GroundInstances>();
    assert_eq!(instances.rows.len(), GROUND_INSTANCES_PER_ROW as usize + 1);
    assert_eq!(instances.texture_rows, 2);
    assert!(events
        .read(app.world().resource())
        .any(|event| matches!(event, AssetEvent::Modified { .. })));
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
fn circle_batches_share_one_material_across_layers() {
    use crate::materials::VectorCircleMaterial;
    let mut app = test_app();
    for name in ["nodes", "stops"] {
        let features = (0..100)
            .map(|i| Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::from_lat_lon(0.0, i as f64 * 0.001),
                }),
                properties: Default::default(),
            })
            .collect();
        app.world_mut()
            .resource_mut::<MapStateResource>()
            .0
            .push_layer(Box::new(VectorLayer::new(
                name,
                FeatureCollection { features },
                VectorStyle::circle([1.0; 4], 3.0, [0.0; 4], 0.0),
            )));
    }
    app.update();
    let world = app.world_mut();
    let mut query = world.query::<&MeshMaterial3d<VectorCircleMaterial>>();
    let handles: Vec<_> = query.iter(world).map(|m| m.0.id()).collect();
    assert_eq!(handles.len(), 2);
    assert_eq!(handles[0], handles[1]);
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

    let (vec_count, generic_material_count) = {
        let world = app.world_mut();
        let vec_count = world.query::<&VectorEntity>().iter(world).count();
        let generic_material_count = world
            .query::<&MeshMaterial3d<VectorGenericMaterial>>()
            .iter(world)
            .count();
        (vec_count, generic_material_count)
    };
    assert!(vec_count > 0, "expected at least one vector entity");
    // Generic vector batches must bind the dedicated material so per-vertex
    // colors from engine mesh data are rendered instead of uniform tinting.
    assert!(
        generic_material_count > 0,
        "expected at least one generic vector material binding",
    );
}

#[test]
fn dashed_line_layer_carries_line_data_and_dash_uniforms() {
    use crate::materials::line::ATTRIBUTE_LINE_DATA;
    use crate::materials::VectorLineMaterial;
    use rustial_engine::LineString;

    let mut app = test_app();
    {
        let mut state = app.world_mut().resource_mut::<MapStateResource>();
        let style = VectorStyle::line([1.0, 0.0, 0.0, 1.0], 4.0)
            .with_line_casing([0.0, 0.0, 0.0, 1.0], 2.0)
            .with_direction_arrows(60.0, 10.0)
            .with_depth_policy(rustial_engine::OverlayDepthPolicy::AlwaysOnTop)
            .with_dash(&[10.0, 5.0, 3.0, 8.0])
            .unwrap()
            .with_flow_speed(2.0);
        state.0.push_layer(Box::new(VectorLayer::new(
            "dashed",
            FeatureCollection {
                features: vec![Feature {
                    geometry: Geometry::LineString(LineString {
                        coords: vec![
                            GeoCoord::from_lat_lon(0.0, 0.0),
                            GeoCoord::from_lat_lon(0.0, 0.01),
                        ],
                    }),
                    properties: Default::default(),
                }],
            },
            style,
        )));
    }

    app.update();

    let world = app.world_mut();
    let lines: Vec<_> = world
        .query::<(&Mesh3d, &MeshMaterial3d<VectorLineMaterial>)>()
        .iter(world)
        .map(|(mesh, material)| (mesh.0.clone(), material.0.clone()))
        .collect();
    assert_eq!(lines.len(), 1, "expected one line batch");
    let (mesh_handle, material_handle) = &lines[0];

    let mesh = world
        .resource::<Assets<Mesh>>()
        .get(mesh_handle)
        .expect("mesh");
    let Some(VertexAttributeValues::Float32x4(line_data)) = mesh.attribute(ATTRIBUTE_LINE_DATA)
    else {
        panic!("line mesh must carry ATTRIBUTE_LINE_DATA");
    };
    assert!(
        line_data.iter().any(|data| data[2] > 0.0),
        "line distance must accumulate along the line",
    );

    let meters_per_pixel = world
        .resource::<MapStateResource>()
        .camera()
        .meters_per_pixel() as f32;
    let material = world
        .resource::<Assets<VectorLineMaterial>>()
        .get(material_handle)
        .expect("line material");
    let dash = material.uniforms.dash_pattern_0 / meters_per_pixel;
    assert!(dash.abs_diff_eq(Vec4::new(10.0, 5.0, 3.0, 8.0), 0.001));
    assert_eq!(
        material.depth_policy,
        rustial_engine::OverlayDepthPolicy::AlwaysOnTop
    );
    assert!(
        line_data.len() > 4,
        "casing and arrows join the shared mesh"
    );
    for time in [4.0, 1.5] {
        app.world_mut()
            .resource_mut::<MapStateResource>()
            .try_set_line_animation_time(time)
            .unwrap();
        app.update();
        let world = app.world_mut();
        let (mesh, material) = world
            .query::<(&Mesh3d, &MeshMaterial3d<VectorLineMaterial>)>()
            .single(world)
            .unwrap();
        assert_eq!(&mesh.0, mesh_handle);
        assert_eq!(&material.0, material_handle);
        assert_eq!(
            world
                .resource::<Assets<VectorLineMaterial>>()
                .get(material_handle)
                .unwrap()
                .uniforms
                .animation
                .z,
            time as f32
        );
    }
}

const ROUTE_ORIGIN: (f64, f64) = (21.0285, 105.8542);
const ROUTE_LEG_DEGREES: f64 = 0.0005;

/// Mobilitx's route style: casing, arrows, always on top and source heights.
fn route_layer(name: &str, legs: usize) -> VectorLayer {
    use rustial_engine::{LineString, OverlayDepthPolicy, VectorElevationMode};

    // East, east, north, north: the first leg alone has no north extent.
    let mut vertices = vec![(ROUTE_ORIGIN.0, ROUTE_ORIGIN.1)];
    for leg in 0..4 {
        let (lat, lon) = *vertices.last().expect("route start");
        vertices.push(if leg < 2 {
            (lat, lon + ROUTE_LEG_DEGREES)
        } else {
            (lat + ROUTE_LEG_DEGREES, lon)
        });
    }
    let features = vertices
        .windows(2)
        .take(legs)
        .enumerate()
        .map(|(leg, pair)| Feature {
            geometry: Geometry::LineString(LineString {
                coords: pair
                    .iter()
                    .map(|&(lat, lon)| GeoCoord::new(lat, lon, 4.0 + leg as f64))
                    .collect(),
            }),
            properties: Default::default(),
        })
        .collect();

    let mut style = VectorStyle::line([0.1, 0.3, 0.9, 1.0], 2.5)
        .with_line_casing([1.0, 1.0, 1.0, 1.0], 1.75)
        .with_direction_arrows(90.0, 14.0)
        .with_depth_policy(OverlayDepthPolicy::AlwaysOnTop);
    style.elevation_mode = VectorElevationMode::Source;
    VectorLayer::new(name, FeatureCollection { features }, style)
}

fn route_app() -> App {
    let mut app = test_app();
    // Startup applies `RustialBevyConfig` to the camera; place it afterwards.
    app.update();
    {
        let mut state = app.world_mut().resource_mut::<MapStateResource>();
        // Real Bevy apps run the async data pipeline.
        state.0.set_task_pool(std::sync::Arc::new(
            rustial_engine::BoundedThreadDataTaskPool::new(2),
        ));
        assert!(state.0.has_async_pipeline());
        state.0.set_viewport(800, 600);
        state.0.set_camera_target(GeoCoord::from_lat_lon(
            ROUTE_ORIGIN.0 + ROUTE_LEG_DEGREES,
            ROUTE_ORIGIN.1 + ROUTE_LEG_DEGREES,
        ));
        state.0.set_camera_distance(800.0);
    }
    app
}

/// Return the east and north extent in metres of the named Bevy line mesh.
fn route_mesh_span(app: &mut App, name: &str) -> Option<(f32, f32)> {
    use crate::materials::VectorLineMaterial;

    let world = app.world_mut();
    let handle = world
        .query::<(&VectorEntity, &Mesh3d, &MeshMaterial3d<VectorLineMaterial>)>()
        .iter(world)
        .find(|(entity, _, _)| entity.layer_name == name)
        .map(|(_, mesh, _)| mesh.0.clone())?;
    let mesh = world.resource::<Assets<Mesh>>().get(&handle)?;
    let Some(VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return None;
    };
    let (mut min, mut max) = ([f32::MAX; 2], [f32::MIN; 2]);
    for position in positions {
        for axis in 0..2 {
            min[axis] = min[axis].min(position[axis]);
            max[axis] = max[axis].max(position[axis]);
        }
    }
    Some((max[0] - min[0], max[1] - min[1]))
}

/// Pump frames until the async pipeline delivers a route mesh accepted by
/// `done`, returning the final observed span.
fn pump_route_span(
    app: &mut App,
    name: &str,
    done: impl Fn((f32, f32)) -> bool,
) -> Option<(f32, f32)> {
    let mut span = None;
    for _ in 0..400 {
        app.update();
        span = route_mesh_span(app, name);
        if span.is_some_and(&done) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    span
}

/// Two ~56 m legs east and two ~60 m legs north plus casing and arrows.
fn spans_four_legs((east, north): (f32, f32)) -> bool {
    (100.0..160.0).contains(&east) && (100.0..160.0).contains(&north)
}

#[test]
fn multi_feature_route_layer_draws_every_leg() {
    let mut app = route_app();
    app.world_mut()
        .resource_mut::<MapStateResource>()
        .0
        .push_layer(Box::new(route_layer("route", 4)));

    let span = pump_route_span(&mut app, "route", spans_four_legs).expect("route line mesh");
    assert!(
        spans_four_legs(span),
        "every leg must reach the Bevy mesh, got span {span:?} m",
    );
}

#[test]
fn replacing_route_layer_under_same_name_draws_new_legs() {
    let mut app = route_app();
    app.world_mut()
        .resource_mut::<MapStateResource>()
        .0
        .push_layer(Box::new(route_layer("route", 1)));
    let (east, north) = pump_route_span(&mut app, "route", |_| true).expect("one-leg route mesh");
    assert!(
        east < 80.0 && north < 30.0,
        "one eastward leg, got span {east:.1} x {north:.1} m"
    );

    {
        let mut state = app.world_mut().resource_mut::<MapStateResource>();
        let index = state.0.layers().index_of("route").expect("route layer");
        let _ = state.0.layers_mut().remove(index);
        state.0.push_layer(Box::new(route_layer("route", 4)));
    }

    let span = pump_route_span(&mut app, "route", spans_four_legs).expect("four-leg route mesh");
    assert!(
        spans_four_legs(span),
        "a replacement layer must not reuse the old geometry, got span {span:?} m",
    );
}
#[test]
fn placed_text_labels_spawn_sdf_text_entity() {
    use crate::components::SymbolTextEntity;
    use crate::materials::symbol::{ATTRIBUTE_SYMBOL_HALO_COLOR, ATTRIBUTE_SYMBOL_PARAMS};
    use crate::materials::VectorSymbolTextMaterial;
    use crate::SymbolGlyphProvider;
    use rustial_engine::symbols::ProceduralGlyphProvider;
    use rustial_engine::PropertyValue;

    let mut app = test_app();
    let target = GeoCoord::from_lat_lon(10.0, 20.0);
    {
        let mut state = app.world_mut().resource_mut::<MapStateResource>();
        state.0.set_viewport(800, 600);
        state.0.set_camera_target(target);
        state.0.set_camera_distance(10_000.0);
        let mut style = VectorStyle::symbol([0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0], 16.0);
        style.symbol_text_field = Some("name".to_owned());
        let mut properties = std::collections::HashMap::new();
        properties.insert("name".to_owned(), PropertyValue::String("Hello".to_owned()));
        state.0.push_layer(Box::new(VectorLayer::new(
            "labels",
            FeatureCollection {
                features: vec![Feature {
                    geometry: Geometry::Point(Point { coord: target }),
                    properties,
                }],
            },
            style,
        )));
    }

    app.update();
    app.update();

    let label_entities = |app: &mut App| {
        let world = app.world_mut();
        world
            .query_filtered::<(Entity, &Mesh3d, &MeshMaterial3d<VectorSymbolTextMaterial>), With<SymbolTextEntity>>()
            .iter(world)
            .map(|(entity, mesh, material)| (entity, mesh.0.clone(), material.0.clone()))
            .collect::<Vec<_>>()
    };
    let labels = label_entities(&mut app);
    assert_eq!(labels.len(), 1, "expected one text label entity");
    let (first_entity, mesh, material) = labels[0].clone();

    let world = app.world();
    let mesh = world.resource::<Assets<Mesh>>().get(&mesh).expect("mesh");
    assert!(mesh.attribute(ATTRIBUTE_SYMBOL_HALO_COLOR).is_some());
    assert!(mesh.attribute(ATTRIBUTE_SYMBOL_PARAMS).is_some());
    assert!(mesh.attribute(Mesh::ATTRIBUTE_UV_0).is_some());
    let atlas = &world
        .resource::<Assets<VectorSymbolTextMaterial>>()
        .get(&material)
        .expect("text material")
        .atlas;
    let image = world.resource::<Assets<Image>>().get(atlas).expect("atlas");
    assert_eq!(
        image.texture_descriptor.format,
        bevy::render::render_resource::TextureFormat::R8Unorm,
    );

    // Swapping the glyph provider rebuilds the atlas and label mesh.
    app.insert_resource(SymbolGlyphProvider(std::sync::Arc::new(
        ProceduralGlyphProvider::new(),
    )));
    app.update();
    let labels = label_entities(&mut app);
    assert_eq!(labels.len(), 1);
    assert_ne!(labels[0].0, first_entity, "provider change must rebuild");
    assert_ne!(
        labels[0].2, material,
        "provider change must rebuild the atlas"
    );

    // Removing the label layer despawns the label entity.
    {
        let mut state = app.world_mut().resource_mut::<MapStateResource>();
        let idx = state.layers().index_of("labels").expect("labels layer");
        let _ = state.layers_mut().remove(idx);
    }
    app.update();
    app.update();
    assert!(label_entities(&mut app).is_empty());
}

#[test]
fn occluded_host_labels_spawn_dim_text_and_icon_fallbacks() {
    use crate::components::{
        SymbolIconEntity, SymbolIconOcclusionEntity, SymbolTextEntity, SymbolTextOcclusionEntity,
    };
    use crate::materials::symbol::{ATTRIBUTE_SYMBOL_HALO_COLOR, ATTRIBUTE_SYMBOL_PARAMS};
    use crate::materials::{
        VectorSymbolIconMaterial, VectorSymbolIconOcclusionMaterial, VectorSymbolTextMaterial,
        VectorSymbolTextOcclusionMaterial,
    };
    use crate::{SymbolIconProvider, SymbolIconTexture};
    use bevy::asset::RenderAssetUsages;
    use bevy::render::mesh::VertexAttributeValues;
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
    use rustial_engine::layers::{MapLabel, MapLabelLayer};

    let mut app = test_app();
    let image = Image::new(
        Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![255; 4 * 4 * 4],
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    let texture = app.world_mut().resource_mut::<Assets<Image>>().add(image);
    app.world_mut()
        .resource_mut::<SymbolIconProvider>()
        .register(
            "harbor-icon",
            SymbolIconTexture::standalone(texture, UVec2::splat(4), false)
                .expect("valid icon texture"),
        );

    let mut label = MapLabel::new("harbor-7", GeoCoord::from_lat_lon(10.0, 20.0), "Harbor");
    label.icon_image = Some("harbor-icon".into());
    label.color = [0.8, 0.7, 0.6, 0.8];
    label.halo_color = [1.0, 1.0, 1.0, 0.6];
    label.occluded_opacity = 0.25;
    let mut labels = MapLabelLayer::new("host-labels", vec![label]).expect("valid label layer");
    labels.set_z_index(10);
    app.world_mut()
        .resource_mut::<MapStateResource>()
        .0
        .push_layer(Box::new(labels));

    app.update();

    let (text_mesh, text_transform, text_material) = {
        let world = app.world_mut();
        let mut query = world.query_filtered::<(
            &Mesh3d,
            &Transform,
            &MeshMaterial3d<VectorSymbolTextMaterial>,
        ), (With<SymbolTextEntity>, Without<SymbolTextOcclusionEntity>)>(
        );
        let (mesh, transform, material) = query.single(world).expect("normal text label");
        (mesh.0.clone(), transform.translation, material.0.clone())
    };
    let (dim_text_mesh, dim_text_transform, dim_text_material) = {
        let world = app.world_mut();
        let mut query = world.query_filtered::<(
            &Mesh3d,
            &Transform,
            &MeshMaterial3d<VectorSymbolTextOcclusionMaterial>,
        ), With<SymbolTextOcclusionEntity>>();
        let (mesh, transform, material) = query.single(world).expect("dim text fallback");
        (mesh.0.clone(), transform.translation, material.0.clone())
    };
    {
        let world = app.world();
        let normal_text = world
            .resource::<Assets<Mesh>>()
            .get(&text_mesh)
            .expect("normal text mesh");
        let dim_text = world
            .resource::<Assets<Mesh>>()
            .get(&dim_text_mesh)
            .expect("dim text mesh");
        assert!(normal_text.attribute(ATTRIBUTE_SYMBOL_PARAMS).is_some());
        let Some(VertexAttributeValues::Float32x4(normal_fill)) =
            normal_text.attribute(Mesh::ATTRIBUTE_COLOR)
        else {
            panic!("normal text must have RGBA fill vertices");
        };
        let Some(VertexAttributeValues::Float32x4(dim_fill)) =
            dim_text.attribute(Mesh::ATTRIBUTE_COLOR)
        else {
            panic!("dim text must have RGBA fill vertices");
        };
        assert!((dim_fill[0][3] - normal_fill[0][3] * 0.25).abs() < 0.001);
        let Some(VertexAttributeValues::Float32x4(dim_halo)) =
            dim_text.attribute(ATTRIBUTE_SYMBOL_HALO_COLOR)
        else {
            panic!("dim text must have RGBA halo vertices");
        };
        assert!((dim_halo[0][3] - 0.15).abs() < 0.001);
        assert!(world
            .resource::<Assets<VectorSymbolTextMaterial>>()
            .get(&text_material)
            .is_some());
        assert!(world
            .resource::<Assets<VectorSymbolTextOcclusionMaterial>>()
            .get(&dim_text_material)
            .is_some());
    }
    assert!(
        (dim_text_transform - text_transform).length() > 0.001,
        "the dim text copy sorts behind the normal label"
    );

    let (icon_mesh, icon_material, icon_transform) = {
        let world = app.world_mut();
        let mut query = world.query_filtered::<(
            &Mesh3d,
            &Transform,
            &MeshMaterial3d<VectorSymbolIconMaterial>,
        ), (With<SymbolIconEntity>, Without<SymbolIconOcclusionEntity>)>(
        );
        let (mesh, transform, material) = query.single(world).expect("normal icon");
        (mesh.0.clone(), material.0.clone(), transform.translation)
    };
    let (dim_icon_mesh, dim_icon_transform, dim_icon_material) = {
        let world = app.world_mut();
        let mut query = world.query_filtered::<(
            &Mesh3d,
            &Transform,
            &MeshMaterial3d<VectorSymbolIconOcclusionMaterial>,
        ), With<SymbolIconOcclusionEntity>>();
        let (mesh, transform, material) = query.single(world).expect("dim icon fallback");
        (mesh.0.clone(), transform.translation, material.0.clone())
    };
    {
        let world = app.world();
        let normal_icon = world
            .resource::<Assets<Mesh>>()
            .get(&icon_mesh)
            .expect("normal icon mesh");
        let dim_icon = world
            .resource::<Assets<Mesh>>()
            .get(&dim_icon_mesh)
            .expect("dim icon mesh");
        let Some(VertexAttributeValues::Float32x4(normal_colors)) =
            normal_icon.attribute(Mesh::ATTRIBUTE_COLOR)
        else {
            panic!("normal icon must have RGBA vertex colours");
        };
        let Some(VertexAttributeValues::Float32x4(icon_colors)) =
            dim_icon.attribute(Mesh::ATTRIBUTE_COLOR)
        else {
            panic!("dim icon must have RGBA vertex colours");
        };
        assert!((icon_colors[0][3] - normal_colors[0][3] * 0.25).abs() < 0.001);
        assert!(world
            .resource::<Assets<VectorSymbolIconMaterial>>()
            .get(&icon_material)
            .is_some());
        assert!(world
            .resource::<Assets<VectorSymbolIconOcclusionMaterial>>()
            .get(&dim_icon_material)
            .is_some());
    }
    assert!(
        (dim_icon_transform - icon_transform).length() > 0.001,
        "the dim icon copy sorts behind the normal icon"
    );
}

#[test]
fn placed_symbol_icons_spawn_cropped_texture_meshes() {
    use crate::components::SymbolIconEntity;
    use crate::materials::VectorSymbolIconMaterial;
    use crate::{SymbolIconProvider, SymbolIconTexture};
    use bevy::asset::RenderAssetUsages;
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

    let mut app = test_app();
    let image = Image::new(
        Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![255; 8 * 8 * 4],
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    let texture = app.world_mut().resource_mut::<Assets<Image>>().add(image);
    app.world_mut()
        .resource_mut::<SymbolIconProvider>()
        .register(
            "marker",
            SymbolIconTexture::new(
                texture,
                UVec2::new(8, 8),
                UVec2::new(2, 1),
                UVec2::new(3, 4),
                false,
            )
            .expect("valid sprite crop"),
        );

    let target = GeoCoord::from_lat_lon(10.0, 20.0);
    {
        let mut state = app.world_mut().resource_mut::<MapStateResource>();
        state.0.set_viewport(800, 600);
        state.0.set_camera_target(target);
        state.0.set_camera_distance(10_000.0);
        let mut style = VectorStyle::symbol([1.0; 4], [0.0, 0.0, 0.0, 1.0], 16.0);
        style.symbol_icon_image = Some("marker".to_owned());
        state.0.push_layer(Box::new(VectorLayer::new(
            "icons",
            FeatureCollection {
                features: vec![Feature {
                    geometry: Geometry::Point(Point { coord: target }),
                    properties: std::collections::HashMap::new(),
                }],
            },
            style,
        )));
    }

    app.update();
    app.update();

    let world = app.world_mut();
    let icons = world
        .query_filtered::<(&Mesh3d, &MeshMaterial3d<VectorSymbolIconMaterial>), With<SymbolIconEntity>>()
        .iter(world)
        .map(|(mesh, material)| (mesh.0.clone(), material.0.clone()))
        .collect::<Vec<_>>();
    assert_eq!(icons.len(), 1);
    let world = app.world();
    let mesh = world
        .resource::<Assets<Mesh>>()
        .get(&icons[0].0)
        .expect("icon mesh");
    let uvs = mesh
        .attribute(Mesh::ATTRIBUTE_UV_0)
        .and_then(|values| match values {
            VertexAttributeValues::Float32x2(values) => Some(values),
            _ => None,
        })
        .expect("icon UVs");
    assert_eq!(
        uvs,
        &[[0.25, 0.125], [0.625, 0.125], [0.25, 0.625], [0.625, 0.625],]
    );
    let material = world
        .resource::<Assets<VectorSymbolIconMaterial>>()
        .get(&icons[0].1)
        .expect("icon material");
    assert_eq!(material.params.x, 0.0);
    assert!(matches!(
        SymbolIconTexture::new(
            Handle::default(),
            UVec2::new(8, 8),
            UVec2::new(7, 0),
            UVec2::new(2, 2),
            false,
        ),
        Err(crate::SymbolIconTextureError::SpriteOutsideTexture)
    ));

    {
        let mut state = app.world_mut().resource_mut::<MapStateResource>();
        let index = state.layers().index_of("icons").expect("icons layer");
        let _ = state.layers_mut().remove(index);
    }
    app.update();
    app.update();
    assert_eq!(
        app.world_mut()
            .query_filtered::<Entity, With<SymbolIconEntity>>()
            .iter(app.world())
            .count(),
        0
    );
}

#[test]
fn plugin_sync_models_with_data() {
    let mut app = test_app();

    {
        let mut state = app.world_mut().resource_mut::<MapStateResource>();
        use rustial_engine::{
            AlphaMode as EngineAlphaMode, ModelImage, ModelMaterialId, ModelTexture, PbrMaterial,
        };

        let texture = ModelTexture {
            image: rustial_engine::ModelImageId::new(0),
            texcoord_set: 0,
        };
        let textured_material = PbrMaterial {
            base_color_texture: Some(ModelTexture {
                texcoord_set: 1,
                ..texture
            }),
            normal_texture: Some(texture),
            metallic_roughness_texture: Some(ModelTexture {
                texcoord_set: 1,
                ..texture
            }),
            occlusion_texture: Some(texture),
            emissive_texture: Some(ModelTexture {
                texcoord_set: 1,
                ..texture
            }),
            alpha_mode: EngineAlphaMode::Mask,
            alpha_cutoff: 0.25,
            ..Default::default()
        };
        let transparent_material = PbrMaterial {
            base_color_factor: [0.2, 0.4, 0.8, 0.5],
            alpha_mode: EngineAlphaMode::Blend,
            double_sided: true,
            ..Default::default()
        };
        let asset = test_model_asset(
            vec![textured_material, transparent_material],
            vec![
                test_model_primitive(ModelMaterialId::new(0)),
                test_model_primitive(ModelMaterialId::new(1)),
            ],
            vec![ModelImage::new(
                1,
                1,
                vec![255, 128, 64, 192].into_boxed_slice(),
                None,
            )],
        );
        let mut layer = ModelLayer::new("test_models");
        layer.add(rustial_engine::ModelPlacement::new(
            asset.clone(),
            GeoCoord::from_lat_lon(0.0, 0.0),
        ));
        layer.add(rustial_engine::ModelPlacement::new(
            asset,
            GeoCoord::from_lat_lon(0.0, 0.01),
        ));
        state.0.push_layer(Box::new(layer));
    }

    app.update();
    app.update();

    let (markers, model_transforms, global_transforms, mesh_handles, material_handles) = {
        let world = app.world_mut();
        let mut rows = world
            .query::<(
                &ModelEntity,
                &Transform,
                &GlobalTransform,
                &Mesh3d,
                &MeshMaterial3d<StandardMaterial>,
            )>()
            .iter(world)
            .map(|(marker, transform, global, mesh, material)| {
                (
                    marker.draw_index,
                    marker.asset_identity,
                    marker.placement,
                    marker.scene.index(),
                    marker.geometry.index(),
                    marker.primitive,
                    marker.material.index(),
                    marker.transform,
                    *transform,
                    global.to_matrix(),
                    mesh.0.clone(),
                    material.0.clone(),
                )
            })
            .collect::<Vec<_>>();
        rows.sort_by_key(|row| row.0);
        let markers = rows
            .iter()
            .map(|row| (row.0, row.1, row.2, row.3, row.4, row.5, row.6, row.7))
            .collect::<Vec<_>>();
        let model_transforms = rows.iter().map(|row| row.8).collect::<Vec<_>>();
        let global_transforms = rows.iter().map(|row| row.9).collect::<Vec<_>>();
        let mesh_handles = rows.iter().map(|row| row.10.clone()).collect::<Vec<_>>();
        let material_handles = rows.iter().map(|row| row.11.clone()).collect::<Vec<_>>();
        (
            markers,
            model_transforms,
            global_transforms,
            mesh_handles,
            material_handles,
        )
    };
    assert_eq!(markers.len(), 4, "one entity per prepared primitive draw");

    let expected_draws = {
        let state = app.world().resource::<MapStateResource>();
        state
            .0
            .model_draws()
            .iter()
            .map(|draw| {
                (
                    draw.asset.identity(),
                    draw.placement,
                    draw.scene.index(),
                    draw.geometry.index(),
                    draw.primitive,
                    draw.primitive().material.index(),
                    draw.transform,
                    Transform::from_matrix(draw.transform),
                )
            })
            .collect::<Vec<_>>()
    };
    for (draw_index, expected) in expected_draws.iter().enumerate() {
        let marker = markers[draw_index];
        assert_eq!(marker.0, draw_index);
        assert_eq!(marker.1, expected.0);
        assert_eq!(marker.2, expected.1);
        assert_eq!(marker.3, expected.2);
        assert_eq!(marker.4, expected.3);
        assert_eq!(marker.5, expected.4);
        assert_eq!(marker.6, expected.5);
        assert_eq!(marker.7, expected.6);
        assert_eq!(model_transforms[draw_index], expected.7);
        assert_eq!(global_transforms[draw_index], expected.6);
    }

    assert_eq!(mesh_handles[0], mesh_handles[2]);
    assert_eq!(mesh_handles[1], mesh_handles[3]);
    assert_eq!(material_handles[0], material_handles[2]);
    assert_eq!(material_handles[1], material_handles[3]);
    assert_ne!(mesh_handles[0], mesh_handles[1]);
    assert_ne!(material_handles[0], material_handles[1]);

    {
        let world = app.world();
        let meshes = world.resource::<Assets<Mesh>>();
        let materials = world.resource::<Assets<StandardMaterial>>();
        let textured_mesh = meshes
            .get(&mesh_handles[0])
            .expect("textured primitive mesh");
        assert!(textured_mesh.contains_attribute(Mesh::ATTRIBUTE_UV_1));
        assert!(textured_mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT));

        let textured = materials
            .get(&material_handles[0])
            .expect("textured material");
        assert!(matches!(textured.alpha_mode, AlphaMode::Mask(0.25)));
        assert!(!textured.double_sided);
        assert_eq!(
            textured.cull_mode,
            Some(bevy::render::render_resource::Face::Back)
        );
        assert!(textured.base_color_texture.is_some());
        assert_eq!(textured.base_color_channel, UvChannel::Uv1);
        assert!(textured.normal_map_texture.is_some());
        assert_eq!(textured.normal_map_channel, UvChannel::Uv0);
        assert!(textured.metallic_roughness_texture.is_some());
        assert_eq!(textured.metallic_roughness_channel, UvChannel::Uv1);
        assert!(textured.occlusion_texture.is_some());
        assert!(textured.emissive_texture.is_some());
        assert_eq!(
            textured.base_color_texture, textured.emissive_texture,
            "sRGB slots share one image upload"
        );
        assert_eq!(
            textured.normal_map_texture, textured.occlusion_texture,
            "linear slots share one image upload"
        );
        assert_eq!(
            textured.normal_map_texture,
            textured.metallic_roughness_texture
        );
        assert_ne!(
            textured.base_color_texture, textured.normal_map_texture,
            "sRGB and linear image interpretations use distinct uploads"
        );
        let transparent = materials
            .get(&material_handles[1])
            .expect("transparent material");
        assert!(matches!(transparent.alpha_mode, AlphaMode::Blend));
        assert!(transparent.double_sided);
        assert_eq!(transparent.cull_mode, None);
    }
}

#[test]
fn plugin_sync_models_invalidates_exact_origin_and_asset_revision() {
    let mut app = test_app();
    let original_asset = test_model_asset(
        vec![rustial_engine::PbrMaterial::default()],
        vec![test_model_primitive(rustial_engine::ModelMaterialId::new(
            0,
        ))],
        Vec::new(),
    );
    let placement_position = GeoCoord::from_lat_lon(0.0, 0.0);

    {
        let mut state = app.world_mut().resource_mut::<MapStateResource>();
        let mut layer = ModelLayer::new("model_cache");
        layer.add(rustial_engine::ModelPlacement::new(
            original_asset.clone(),
            placement_position,
        ));
        state.0.push_layer(Box::new(layer));
    }
    app.update();
    app.update();

    let (entity, asset_before, transform_before, mesh_before, material_before) = {
        let world = app.world_mut();
        let row = world
            .query::<(
                Entity,
                &ModelEntity,
                &Transform,
                &Mesh3d,
                &MeshMaterial3d<StandardMaterial>,
            )>()
            .iter(world)
            .next()
            .expect("model entity");
        (
            row.0,
            row.1.asset_identity,
            *row.2,
            row.3 .0.clone(),
            row.4 .0.clone(),
        )
    };

    {
        let mut state = app.world_mut().resource_mut::<MapStateResource>();
        let target = state.0.camera().target();
        let (lat, lon) = (target.lat, target.lon);
        state
            .0
            .set_camera_target(GeoCoord::from_lat_lon(lat, lon + 1.0e-8));
    }
    app.update();

    let (origin_entity, transform_after, mesh_after, material_after) = {
        let world = app.world_mut();
        let row = world
            .query::<(
                Entity,
                &ModelEntity,
                &Transform,
                &Mesh3d,
                &MeshMaterial3d<StandardMaterial>,
            )>()
            .iter(world)
            .next()
            .expect("origin-updated model entity");
        (row.0, *row.2, row.3 .0.clone(), row.4 .0.clone())
    };
    assert_eq!(
        origin_entity, entity,
        "origin movement retains the draw entity"
    );
    assert_ne!(
        transform_after.translation, transform_before.translation,
        "sub-centimetre origin movement must invalidate the prepared transform"
    );
    assert_eq!(mesh_after, mesh_before);
    assert_eq!(material_after, material_before);

    let replacement_asset = test_model_asset(
        vec![rustial_engine::PbrMaterial {
            base_color_factor: [1.0, 0.0, 0.0, 1.0],
            ..Default::default()
        }],
        vec![test_model_primitive(rustial_engine::ModelMaterialId::new(
            0,
        ))],
        Vec::new(),
    );
    {
        let mut state = app.world_mut().resource_mut::<MapStateResource>();
        state
            .0
            .set_model_placements(vec![rustial_engine::ModelPlacement::new(
                replacement_asset,
                placement_position,
            )]);
    }
    app.update();

    let (revision_entity, asset_after, mesh_revision, material_revision) = {
        let world = app.world_mut();
        let row = world
            .query::<(
                Entity,
                &ModelEntity,
                &Mesh3d,
                &MeshMaterial3d<StandardMaterial>,
            )>()
            .iter(world)
            .next()
            .expect("revision-updated model entity");
        (
            row.0,
            row.1.asset_identity,
            row.2 .0.clone(),
            row.3 .0.clone(),
        )
    };
    assert_eq!(revision_entity, entity);
    assert_ne!(asset_after, asset_before);
    assert_ne!(
        mesh_revision, mesh_before,
        "new immutable asset revision gets a new mesh upload"
    );
    assert_ne!(
        material_revision, material_before,
        "new immutable asset revision gets a new material upload"
    );
}

fn test_model_primitive(
    material: rustial_engine::ModelMaterialId,
) -> rustial_engine::ModelPrimitive {
    rustial_engine::ModelPrimitive {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        normals: vec![[0.0, 0.0, 1.0]; 3],
        tangents: None,
        texcoords: vec![
            vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            vec![[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]],
        ],
        colors: vec![vec![[1.0, 1.0, 1.0, 1.0]; 3]],
        indices: vec![0, 1, 2],
        material,
    }
}

fn test_model_asset(
    materials: Vec<rustial_engine::PbrMaterial>,
    primitives: Vec<rustial_engine::ModelPrimitive>,
    images: Vec<rustial_engine::ModelImage>,
) -> rustial_engine::ModelAsset {
    use glam::{DMat4, DVec4};
    use rustial_engine::{
        ModelGeometry, ModelGeometryId, ModelNode, ModelNodeId, ModelScene, ModelSceneId,
    };

    rustial_engine::ModelAsset::new(
        vec![ModelScene {
            name: Some("test-scene".into()),
            roots: vec![ModelNodeId::new(0)],
        }],
        Some(ModelSceneId::new(0)),
        vec![ModelNode {
            name: Some("test-node".into()),
            local_transform: DMat4::from_cols(
                DVec4::new(1.0, 0.15, 0.0, 0.0),
                DVec4::new(0.2, 1.0, 0.0, 0.0),
                DVec4::new(0.0, 0.0, 1.0, 0.0),
                DVec4::W,
            ),
            geometry: Some(ModelGeometryId::new(0)),
            children: Vec::new(),
        }],
        vec![ModelGeometry {
            name: Some("test-geometry".into()),
            primitives,
        }],
        materials,
        images,
        DMat4::IDENTITY,
    )
    .expect("valid test model")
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
            transform.translation.z > terrain_z + 50.0,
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
    let expected_clamped_z = terrain_z + 50.0;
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
        DVec3::from_array(CameraProjection::Equirectangular.project_tile_corner(&tile_id, 0.0, 1.0))
            - camera_origin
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
    let mut query = world.query::<(
        &TerrainEntity,
        &Transform,
        &crate::tile_fog_material::GroundInstance,
    )>();
    let (terrain, transform, instance) = query
        .iter(world)
        .find(|(terrain, _, _)| terrain.tile_id == tile_id)
        .expect("expected terrain entity");

    assert_eq!(terrain.spawn_origin, spawn_origin);

    if terrain.gpu_displaced {
        assert!(transform.translation.length() < 1e-6);

        let frame = world.resource::<crate::tile_fog_material::FogUniforms>();
        let origin = frame.origin.truncate().as_dvec3() + frame.origin_low.truncate().as_dvec3();
        assert!((origin - current_origin).length() < 1e-6);
        let nw = terrain.projection.project_tile_corner(&tile_id, 0.0, 0.0);
        let bounds = instance.terrain.bounds.as_dvec4() + instance.terrain.bounds_low.as_dvec4();
        assert!((bounds.x - nw[0]).abs() < 1e-6);
        assert!((bounds.y - nw[1]).abs() < 1e-6);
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
