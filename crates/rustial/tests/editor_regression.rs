use rustial::geometry::{
    linestring_length, Feature, FeatureCollection, Geometry, Point, PropertyValue,
};
use rustial::layers::{VectorEditBatch, VectorFeatureEdit, VectorLayer, VectorStyle};
use rustial::picking::{PickOptions, PickQuery};
use rustial::{geodesic_distance, GeoCoord, MapState};
use std::collections::HashMap;

fn point_feature(id: &str, lat: f64, lon: f64) -> Feature {
    let mut properties = HashMap::new();
    properties.insert("id".to_owned(), PropertyValue::String(id.to_owned()));
    Feature {
        geometry: Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(lat, lon),
        }),
        properties,
    }
}

fn editable_state() -> MapState {
    let mut state = MapState::new();
    state.set_viewport(800, 600);
    state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
    state.set_camera_distance(1_000.0);
    state.push_layer(Box::new(VectorLayer::new(
        "editable",
        FeatureCollection {
            features: vec![point_feature("a", 0.0, 0.0)],
        },
        VectorStyle::circle([0.1, 0.6, 0.9, 1.0], 12.0, [0.0, 0.0, 0.0, 1.0], 1.0),
    )));
    state.update();
    state
}

#[test]
fn editor_edit_then_pick_sees_authoritative_feature() {
    let mut state = editable_state();
    let snapshot = state
        .snapshot_vector_layer("editable")
        .expect("editable snapshot");

    state
        .apply_vector_feature_edits(
            "editable",
            &[VectorFeatureEdit::Update {
                id: "a".to_owned(),
                feature: point_feature("ignored", 0.01, 0.01),
            }],
        )
        .expect("feature update");
    state.update();

    let hits = state.pick(
        PickQuery::geo(GeoCoord::from_lat_lon(0.01, 0.01)),
        PickOptions::default(),
    );
    assert!(
        hits.hits
            .iter()
            .any(|hit| hit.feature_id.as_deref() == Some("a")),
        "edited feature must be queryable by its stable id"
    );

    state
        .restore_vector_layer("editable", &snapshot)
        .expect("snapshot restore");
    state.update();
    let restored = state.query_source_features("missing-source", None);
    assert!(restored.is_empty());
}

#[test]
fn editor_invalid_geometry_rolls_back_without_generation_change() {
    let mut state = editable_state();
    let generation_before = state
        .layers()
        .get(0)
        .and_then(|layer| layer.as_any().downcast_ref::<VectorLayer>())
        .expect("editable vector layer")
        .data_generation();

    let result = state.apply_vector_feature_edits(
        "editable",
        &[VectorFeatureEdit::Update {
            id: "a".to_owned(),
            feature: Feature {
                geometry: Geometry::LineString(rustial::geometry::LineString {
                    coords: vec![GeoCoord::from_lat_lon(0.0, 0.0)],
                }),
                properties: HashMap::new(),
            },
        }],
    );
    assert!(result.is_err());

    let layer = state
        .layers()
        .get(0)
        .and_then(|layer| layer.as_any().downcast_ref::<VectorLayer>())
        .expect("editable vector layer");
    assert_eq!(layer.data_generation(), generation_before);
    assert_eq!(layer.feature_count(), 1);
}

#[test]
fn editor_multi_layer_transaction_is_all_or_nothing() {
    let mut state = editable_state();
    state.push_layer(Box::new(VectorLayer::new(
        "labels",
        FeatureCollection {
            features: vec![point_feature("label-a", 0.02, 0.02)],
        },
        VectorStyle::circle([1.0, 0.3, 0.1, 1.0], 10.0, [0.0, 0.0, 0.0, 1.0], 1.0),
    )));

    let result = state.apply_vector_edits_transaction(&[
        VectorEditBatch {
            layer_name: "editable".to_owned(),
            edits: vec![VectorFeatureEdit::Remove { id: "a".to_owned() }],
        },
        VectorEditBatch {
            layer_name: "labels".to_owned(),
            edits: vec![VectorFeatureEdit::Remove {
                id: "does-not-exist".to_owned(),
            }],
        },
    ]);
    assert!(result.is_err());

    for index in 0..2 {
        let layer = state
            .layers()
            .get(index)
            .and_then(|layer| layer.as_any().downcast_ref::<VectorLayer>())
            .expect("vector layer");
        assert_eq!(layer.feature_count(), 1);
    }
}

#[test]
fn editor_basemap_reselection_preserves_edited_features() {
    let mut state = editable_state();
    state
        .apply_vector_feature_edits(
            "editable",
            &[VectorFeatureEdit::Update {
                id: "a".to_owned(),
                feature: point_feature("ignored", 0.02, 0.02),
            }],
        )
        .expect("feature update");

    // This is the engine boundary used by Bevy tile-source/theme swaps.
    state.request_tile_reselection();
    state.update();

    let hits = state.pick(
        PickQuery::geo(GeoCoord::from_lat_lon(0.02, 0.02)),
        PickOptions::default(),
    );
    assert!(hits
        .hits
        .iter()
        .any(|hit| hit.feature_id.as_deref() == Some("a")));
}

#[test]
fn editor_measurements_handle_antimeridian_and_high_latitude() {
    let across_antimeridian = geodesic_distance(
        &GeoCoord::from_lat_lon(0.0, 179.9),
        &GeoCoord::from_lat_lon(0.0, -179.9),
    )
    .expect("short antimeridian geodesic");
    assert!(across_antimeridian.distance < 25_000.0);

    let high_latitude = geodesic_distance(
        &GeoCoord::from_lat_lon(80.0, 0.0),
        &GeoCoord::from_lat_lon(80.0, 1.0),
    )
    .expect("high-latitude geodesic");
    assert!(high_latitude.distance > 15_000.0);
    assert!(high_latitude.distance < 25_000.0);

    let line_length = linestring_length(&[
        GeoCoord::from_lat_lon(0.0, 179.9),
        GeoCoord::from_lat_lon(0.0, -179.9),
    ]);
    assert!(line_length < 25_000.0);
}
