//! Host-facing API and schedule integration tests.
//!
//! These prove the public Bevy host contract: `MapStateResource` as the map
//! handle, `RustialSet` ordering, and config-driven startup — without GPU.

use bevy::prelude::*;
use rustial_engine::{
    Feature, FeatureCollection, GeoCoord, Geometry, MapState, Point, VectorLayer, VectorStyle,
};
use rustial_renderer_bevy::{AltitudeMode, GeoFrame, GeoFrameAxes, MapCamera};
use rustial_renderer_bevy::{GeoTransform, MapEntity};
use rustial_renderer_bevy::{MapStateResource, RustialBevyConfig, RustialBevyPlugin, RustialSet};

/// Minimal headless app: plugin + asset stores, no render graph.
fn headless_app() -> App {
    let mut app = App::new();
    app.add_plugins(bevy::app::TaskPoolPlugin::default());
    app.add_plugins(bevy::time::TimePlugin);
    app.init_resource::<Assets<Mesh>>();
    app.init_resource::<Assets<StandardMaterial>>();
    app.init_resource::<Assets<Image>>();
    app
}

#[test]
fn geographic_frame_children_match_a_hundred_metre_basemap_square_after_pan() {
    let mut app = headless_app();
    app.add_plugins(bevy::transform::TransformPlugin);
    app.insert_resource(RustialBevyConfig {
        center: (51.0, 17.0),
        viewport: (800, 600),
        ..Default::default()
    });
    app.add_plugins(RustialBevyPlugin);
    let anchor = GeoCoord::new(51.0, 17.0, 25.0);
    let root = app
        .world_mut()
        .spawn(GeoFrame {
            anchor,
            heading_rad: 0.0,
            altitude_mode: AltitudeMode::Absolute,
            axes: GeoFrameAxes::ZUp,
        })
        .id();
    let corners = [
        Vec3::ZERO,
        Vec3::X * 100.0,
        Vec3::new(100.0, 100.0, 0.0),
        Vec3::Y * 100.0,
    ];
    let children: Vec<_> = corners
        .into_iter()
        .map(|point| {
            app.world_mut()
                .spawn((Transform::from_translation(point), ChildOf(root)))
                .id()
        })
        .collect();
    app.update();
    for target in [
        GeoCoord::new(51.0, 17.0, 0.0),
        GeoCoord::new(51.002, 17.004, 35.0),
    ] {
        app.world_mut()
            .resource_mut::<MapStateResource>()
            .set_camera_target(target);
        app.update();
        let map = app.world().resource::<MapStateResource>();
        let frame = map.local_frame(anchor, 0.0, AltitudeMode::Absolute);
        let expected_edge = 100.0 / anchor.lat.to_radians().cos();
        let points: Vec<_> = children
            .iter()
            .map(|&entity| {
                app.world()
                    .get::<GlobalTransform>(entity)
                    .unwrap()
                    .translation()
            })
            .collect();
        for (index, point) in points.iter().enumerate() {
            assert!(
                (*point - frame.transform_point3(corners[index].as_dvec3()).as_vec3()).length()
                    < 0.001
            );
            assert!(
                ((points[(index + 1) % 4] - *point).length() as f64 - expected_edge).abs() < 0.001
            );
        }
        let north = GeoCoord::new(
            anchor.lat + (100.0 / 6_378_137.0_f64).to_degrees(),
            anchor.lon,
            anchor.alt,
        );
        let projected_north =
            map.camera().projection().project(&north).position - map.scene_world_origin();
        assert!((points[3].as_dvec3() - projected_north).length() < 0.004);
    }
}

#[test]
fn y_up_frame_maps_height_to_geographic_up_and_heading_to_north() {
    let mut app = headless_app();
    app.insert_resource(RustialBevyConfig {
        center: (51.0, 17.0),
        ..default()
    });
    app.add_plugins(RustialBevyPlugin);
    let root = app
        .world_mut()
        .spawn(GeoFrame {
            anchor: GeoCoord::from_lat_lon(51.0, 17.0),
            heading_rad: std::f64::consts::FRAC_PI_2,
            altitude_mode: AltitudeMode::ClampToGround,
            axes: GeoFrameAxes::YUp,
        })
        .id();
    app.update();
    let frame = app.world().get::<Transform>(root).unwrap().compute_affine();
    assert!((frame.transform_vector3(Vec3::Y * 10.0) - Vec3::Z * 10.0).length() < 1e-5);
    assert!((frame.transform_vector3(Vec3::X).normalize() - Vec3::Y).length() < 1e-5);
}

#[test]
fn image_target_viewport_uses_target_scale_and_invalidates_missing_camera_rays() {
    use bevy::camera::{ImageRenderTarget, RenderTarget, Viewport};
    use bevy::render::render_resource::TextureFormat;
    let mut app = headless_app();
    app.add_plugins(RustialBevyPlugin);
    app.update();
    let image = app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            1600,
            1000,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    let camera = app
        .world_mut()
        .query_filtered::<Entity, With<MapCamera>>()
        .single(app.world())
        .unwrap();
    app.world_mut()
        .entity_mut(camera)
        .insert(RenderTarget::Image(ImageRenderTarget {
            handle: image,
            scale_factor: 2.0,
        }));
    app.world_mut().get_mut::<Camera>(camera).unwrap().viewport = Some(Viewport {
        physical_position: UVec2::new(100, 100),
        physical_size: UVec2::new(800, 600),
        ..default()
    });
    app.update();
    let map = app.world().resource::<MapStateResource>();
    assert_eq!(map.logical_viewport_rect().min, Vec2::new(50.0, 50.0));
    assert_eq!(map.logical_viewport_rect().size(), Vec2::new(400.0, 300.0));
    assert_eq!(map.camera().viewport_width(), 400);
    assert!(map.screen_ray(Vec2::new(250.0, 200.0)).is_some());
    app.world_mut().get_mut::<Camera>(camera).unwrap().viewport = None;
    app.update();
    let map = app.world().resource::<MapStateResource>();
    assert_eq!(map.logical_viewport_rect().min, Vec2::ZERO);
    assert_eq!(map.logical_viewport_rect().size(), Vec2::new(800.0, 500.0));
    assert_eq!(map.camera().viewport_height(), 500);
    app.world_mut().entity_mut(camera).remove::<MapCamera>();
    app.update();
    assert!(app
        .world()
        .resource::<MapStateResource>()
        .screen_ray(Vec2::ZERO)
        .is_none());
}

#[test]
fn current_frame_globe_screen_picking_hits_ellipsoidal_ground() {
    use bevy::camera::RenderTarget;
    let mut app = headless_app();
    app.add_plugins(RustialBevyPlugin);
    app.update();
    let camera = app
        .world_mut()
        .query_filtered::<Entity, With<MapCamera>>()
        .single(app.world())
        .unwrap();
    app.world_mut()
        .entity_mut(camera)
        .insert(RenderTarget::None {
            size: UVec2::new(800, 600),
        });
    {
        let mut map = app.world_mut().resource_mut::<MapStateResource>();
        map.set_camera_projection(rustial_engine::CameraProjection::Globe);
        map.set_camera_target(GeoCoord::new(51.0, 17.0, 35.0));
        map.set_camera_distance(3_000_000.0);
    }
    app.update();
    let map = app.world().resource::<MapStateResource>();
    let hit = map.screen_to_geo(400.0, 300.0).unwrap();
    assert!((hit.lat - 51.0).abs() < 1e-4);
    assert!((hit.lon - 17.0).abs() < 1e-4);
    assert!(hit.alt.abs() < 1e-6);
    let pixel = map.geo_to_screen(&hit).unwrap();
    assert!((pixel.0 - 400.0).abs() < 0.01);
    assert!((pixel.1 - 300.0).abs() < 0.01);
}

#[derive(Resource, Default)]
struct CurrentFrameRayProbe(Vec<GeoCoord>);

#[test]
fn viewport_offset_and_same_frame_ray_match_an_elevated_target_in_update() {
    let mut app = headless_app();
    let mut window = Window::default();
    window.resolution.set_physical_resolution(1920, 1080);
    window.resolution.set_scale_factor_override(Some(2.0));
    app.world_mut().spawn((window, bevy::window::PrimaryWindow));
    app.insert_resource(RustialBevyConfig {
        center: (51.0, 17.0),
        ..default()
    });
    app.add_plugins(RustialBevyPlugin);
    app.update();
    let camera = app
        .world_mut()
        .query_filtered::<Entity, With<MapCamera>>()
        .single(app.world())
        .unwrap();
    app.world_mut().get_mut::<Camera>(camera).unwrap().viewport = Some(bevy::camera::Viewport {
        physical_position: UVec2::new(400, 200),
        physical_size: UVec2::new(1200, 800),
        ..default()
    });
    app.init_resource::<CurrentFrameRayProbe>();
    app.add_systems(
        Update,
        |map: Res<MapStateResource>, mut probe: ResMut<CurrentFrameRayProbe>| {
            let rect = map.logical_viewport_rect();
            let (origin, direction) = map.screen_ray(rect.center()).unwrap();
            let hit = map
                .ray_to_geo_at_altitude(origin, direction, map.camera().target().alt)
                .unwrap();
            probe.0.push(hit);
        },
    );
    for (index, target) in [
        GeoCoord::new(51.0, 17.0, 35.0),
        GeoCoord::new(51.005, 17.01, 65.0),
    ]
    .into_iter()
    .enumerate()
    {
        {
            let mut map = app.world_mut().resource_mut::<MapStateResource>();
            map.set_camera_target(target);
            map.set_camera_pitch(0.0);
            map.set_camera_distance(500.0);
            map.set_camera_mode(if index == 0 {
                rustial_engine::CameraMode::Perspective
            } else {
                rustial_engine::CameraMode::Orthographic
            });
        }
        app.update();
        let map = app.world().resource::<MapStateResource>();
        assert_eq!(
            (
                map.camera().viewport_width(),
                map.camera().viewport_height()
            ),
            (600, 400)
        );
        assert_eq!(map.logical_viewport_rect().min, Vec2::new(200.0, 100.0));
        assert!(map.screen_ray(Vec2::new(50.0, 50.0)).is_none());
        let hit = *app
            .world()
            .resource::<CurrentFrameRayProbe>()
            .0
            .last()
            .unwrap();
        assert!((hit.lat - target.lat).abs() < 1e-7);
        assert!((hit.lon - target.lon).abs() < 1e-7);
        assert!((hit.alt - target.alt).abs() < 1e-6);
        let pixel = map.geo_to_screen(&target).unwrap();
        assert!((pixel.0 - 500.0).abs() < 0.01 && (pixel.1 - 300.0).abs() < 0.01);
        let viewport_pixel = map.geo_to_viewport(&target).unwrap();
        assert!((viewport_pixel.0 - 300.0).abs() < 0.01 && (viewport_pixel.1 - 200.0).abs() < 0.01);
        let direct = map.screen_to_geo(500.0, 300.0).unwrap();
        let picked = map
            .pick_at_screen(500.0, 300.0, rustial_engine::PickOptions::new())
            .query_coord
            .unwrap();
        assert!((direct.lat - picked.lat).abs() < 1e-9);
        assert!((direct.lon - picked.lon).abs() < 1e-9);
    }
}

#[derive(Resource, Default)]
struct HostProbe {
    host_ran: bool,
    after_upload_ran: bool,
    vectors_after_upload: usize,
    layers_after_upload: usize,
    target_after_host: Option<(f64, f64)>,
}

fn after_upload_read_vectors(map: Res<MapStateResource>, mut probe: ResMut<HostProbe>) {
    probe.after_upload_ran = true;
    probe.vectors_after_upload = map.vector_meshes().len();
    probe.layers_after_upload = map.layers().len();
}

#[test]
fn map_state_resource_deref_is_the_host_handle() {
    let mut map = MapStateResource::new(MapState::new());
    map.set_camera_target(GeoCoord::from_lat_lon(51.1, 17.0));
    map.fly_to(rustial_engine::FlyToOptions {
        center: Some(GeoCoord::from_lat_lon(46.5, 7.65)),
        ..rustial_engine::FlyToOptions::default()
    });
    assert!(map.is_animating());
}

#[test]
fn bevy_ticks_host_camera_animation_before_syncing_the_camera() {
    use bevy::time::TimeUpdateStrategy;
    use std::time::Duration;

    let mut app = headless_app();
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
        250,
    )));
    app.add_plugins(RustialBevyPlugin);
    app.update();

    let start = GeoCoord::new(51.0, 17.0, 40.0);
    let end = GeoCoord { alt: 80.0, ..start };
    let distance = 300.0;
    {
        let mut map = app.world_mut().resource_mut::<MapStateResource>();
        map.jump_to(start, distance, Some(0.3), Some(0.0));
        map.try_ease_to(rustial_engine::EaseToOptions {
            center: Some(end),
            duration: 1.0,
            easing: Some(|t| t),
            ..Default::default()
        })
        .unwrap();
    }
    app.update();
    {
        let mut map = app.world_mut().resource_mut::<MapStateResource>();
        let target = *map.camera().target();
        assert_eq!(target.alt, 50.0);
        map.animate_rotate(0.75, 0.6).unwrap();
    }
    app.update();

    let world = app.world_mut();
    let map = world.resource::<MapStateResource>();
    assert_eq!(map.scene_world_origin().z, 50.0);
    assert_eq!(map.camera().distance(), distance);
    assert!(map.camera().yaw() > 0.0 && map.camera().yaw() < 0.75);
    let eye = map.camera().eye_offset().as_vec3();
    let rendered = world
        .query_filtered::<&GlobalTransform, With<MapCamera>>()
        .single(world)
        .unwrap();
    assert!((rendered.translation() - eye).length() < 1e-4);
}

#[test]
fn headless_engine_tessellates_vector_layer_without_host_set() {
    let mut app = headless_app();
    app.insert_resource(RustialBevyConfig {
        center: (46.5, 7.65),
        zoom: 10,
        viewport: (800, 600),
        ..Default::default()
    });
    app.add_plugins(RustialBevyPlugin);

    {
        let mut map = app.world_mut().resource_mut::<MapStateResource>();
        map.set_camera_distance(500.0);
        map.push_layer(Box::new(VectorLayer::new(
            "pre-update-vec",
            FeatureCollection {
                features: vec![Feature {
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(46.5, 7.65),
                    }),
                    properties: std::collections::HashMap::from([(
                        "id".to_owned(),
                        rustial_engine::PropertyValue::String("initial-feature".to_owned()),
                    )]),
                }],
            },
            VectorStyle::default(),
        )));
    }

    app.update();

    let map = app.world().resource::<MapStateResource>();
    assert!(
        !map.vector_meshes().is_empty(),
        "pre-update push_layer should tessellate on first Engine tick (got {} meshes, {} layers)",
        map.vector_meshes().len(),
        map.layers().len()
    );
}

#[test]
fn rustial_set_variants_cover_host_schedule_hooks() {
    let _ = [
        RustialSet::Host,
        RustialSet::Engine,
        RustialSet::PostEngine,
        RustialSet::AfterUpload,
    ];
}

#[test]
fn config_startup_seeds_map_state_resource() {
    let mut app = headless_app();
    app.insert_resource(RustialBevyConfig {
        center: (51.1, 17.0),
        zoom: 10,
        viewport: (1280, 720),
        ..Default::default()
    });
    app.add_plugins(RustialBevyPlugin);
    app.update();

    let map = app.world().resource::<MapStateResource>();
    let target = *map.camera().target();
    assert!((target.lat - 51.1).abs() < 1e-9);
    assert!((target.lon - 17.0).abs() < 1e-9);
    assert_eq!(map.camera().viewport_width(), 1280);
    assert_eq!(map.camera().viewport_height(), 720);
}

#[test]
fn host_set_runs_before_engine_and_after_upload_sees_vectors() {
    let mut app = headless_app();
    app.insert_resource(RustialBevyConfig {
        center: (46.5, 7.65),
        zoom: 10,
        viewport: (800, 600),
        ..Default::default()
    });
    app.insert_resource(HostProbe::default());
    app.add_plugins(RustialBevyPlugin);

    app.add_systems(
        PreUpdate,
        (|mut map: ResMut<MapStateResource>, mut probe: ResMut<HostProbe>| {
            probe.host_ran = true;
            let t = *map.camera().target();
            probe.target_after_host = Some((t.lat, t.lon));
            // With `http-tiles`, Startup installs `__rustial_builtin_http_tiles`
            // before the first Host tick — key off our layer name, not emptiness.
            if map.layers().index_of("host-test-vec").is_some() {
                return;
            }
            map.push_layer(Box::new(VectorLayer::new(
                "host-test-vec",
                FeatureCollection {
                    features: vec![Feature {
                        geometry: Geometry::Point(Point {
                            coord: GeoCoord::from_lat_lon(46.5, 7.65),
                        }),
                        properties: Default::default(),
                    }],
                },
                VectorStyle::default(),
            )));
        })
        .in_set(RustialSet::Host)
        .before(RustialSet::Engine),
    );
    app.add_systems(
        PostUpdate,
        after_upload_read_vectors.in_set(RustialSet::AfterUpload),
    );

    app.update();

    let probe = app.world().resource::<HostProbe>();
    assert!(probe.host_ran, "Host set must run");
    assert!(probe.after_upload_ran, "AfterUpload set must run");
    let (lat, lon) = probe.target_after_host.expect("host recorded target");
    assert!((lat - 46.5).abs() < 1e-9);
    assert!((lon - 7.65).abs() < 1e-9);
    assert!(
        probe.layers_after_upload > 0,
        "Host push_layer must leave a layer on MapState"
    );

    let map = app.world().resource::<MapStateResource>();
    assert!(
        map.layers().index_of("host-test-vec").is_some(),
        "Host push_layer must install the vector layer"
    );
    assert!(
        !map.vector_meshes().is_empty(),
        "Engine should tessellate Host-pushed vectors same frame (meshes={}, probe_vecs={})",
        map.vector_meshes().len(),
        probe.vectors_after_upload
    );
    assert!(
        probe.vectors_after_upload > 0,
        "AfterUpload should observe tessellated vectors from Host push_layer"
    );
}

#[test]
fn editor_feature_edit_reaches_bevy_render_sync() {
    let mut app = headless_app();
    app.insert_resource(RustialBevyConfig {
        center: (46.5, 7.65),
        zoom: 10,
        viewport: (800, 600),
        ..Default::default()
    });
    app.add_plugins(RustialBevyPlugin);
    app.update();

    {
        let mut map = app.world_mut().resource_mut::<MapStateResource>();
        map.apply_vector_feature_edits("editor-test-vec", &[])
            .expect_err("missing layer must be reported");
        map.push_layer(Box::new(VectorLayer::new(
            "editor-test-vec",
            FeatureCollection {
                features: vec![Feature {
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(46.5, 7.65),
                    }),
                    properties: std::collections::HashMap::from([(
                        "id".to_owned(),
                        rustial_engine::PropertyValue::String("initial-feature".to_owned()),
                    )]),
                }],
            },
            VectorStyle::default(),
        )));
    }
    app.update();

    {
        let mut map = app.world_mut().resource_mut::<MapStateResource>();
        map.apply_vector_feature_edits(
            "editor-test-vec",
            &[rustial_engine::VectorFeatureEdit::Insert {
                id: "new-feature".to_owned(),
                feature: Feature {
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(46.51, 7.66),
                    }),
                    properties: std::collections::HashMap::new(),
                },
            }],
        )
        .expect("editor insert");
    }
    app.update();

    let map = app.world().resource::<MapStateResource>();
    assert!(!map.vector_meshes().is_empty());
}

#[test]
fn editor_geo_entity_sync_preserves_rotation_and_scale_after_camera_move() {
    let mut app = headless_app();
    app.insert_resource(RustialBevyConfig {
        center: (46.5, 7.65),
        zoom: 10,
        viewport: (800, 600),
        ..Default::default()
    });
    app.add_plugins(RustialBevyPlugin);
    let entity = app
        .world_mut()
        .spawn((
            MapEntity,
            GeoTransform::from_lat_lon(46.5, 7.65),
            Transform::from_scale(Vec3::splat(3.0)).with_rotation(Quat::from_rotation_z(0.7)),
        ))
        .id();

    app.update();
    let before = *app
        .world()
        .entity(entity)
        .get::<Transform>()
        .expect("transform");
    app.world_mut()
        .resource_mut::<MapStateResource>()
        .set_camera_target(GeoCoord::from_lat_lon(46.6, 7.7));
    app.update();
    let after = *app
        .world()
        .entity(entity)
        .get::<Transform>()
        .expect("transform");

    assert_eq!(before.rotation, after.rotation);
    assert_eq!(before.scale, after.scale);
    assert_ne!(before.translation, after.translation);
}
