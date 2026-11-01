//! Host-facing API and schedule integration tests.
//!
//! These prove the public Bevy host contract: `MapStateResource` as the map
//! handle, `RustialSet` ordering, and config-driven startup — without GPU.

use bevy::prelude::*;
use rustial_engine::{
    Feature, FeatureCollection, GeoCoord, Geometry, MapState, Point, VectorLayer, VectorStyle,
};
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
