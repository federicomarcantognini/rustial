use super::*;
use crate::camera::camera_projection::CameraProjection;
use crate::geometry::{
    Feature, LineString, MultiLineString, MultiPoint, MultiPolygon, Point, Polygon, PropertyValue,
};
use crate::layer::Layer;
use crate::terrain::{
    ElevationSource, FlatElevationSource, TerrainConfig, TerrainError, TerrainManager,
};
use crate::BoolExpression;
use rustial_math::{ElevationGrid, TileId, WebMercator, WorldBounds, WorldCoord};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

mod drape;
mod lines;
mod patterns;
mod symbol_placement;
mod tessellation;

// =====================================================================
// Helpers
// =====================================================================

fn make_layer(geometry: Geometry) -> VectorLayer {
    let features = FeatureCollection {
        features: vec![Feature {
            geometry,
            properties: HashMap::new(),
        }],
    };
    VectorLayer::new("test", features, VectorStyle::default())
}

fn line_label_metrics_test_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn identified_feature(id: &str, geometry: Geometry) -> Feature {
    let mut properties = HashMap::new();
    properties.insert("id".to_owned(), PropertyValue::String(id.to_owned()));
    Feature {
        geometry,
        properties,
    }
}

#[test]
fn spatial_grid_candidates_cover_wrapped_query_bounds() {
    let layer = VectorLayer::new(
        "grid",
        FeatureCollection {
            features: vec![
                identified_feature(
                    "west",
                    Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(0.0, -179.95),
                    }),
                ),
                identified_feature(
                    "east",
                    Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(0.0, 179.95),
                    }),
                ),
            ],
        },
        VectorStyle::default(),
    );

    let east_wrapped = GeoBounds::from_center_radius(GeoCoord::from_lat_lon(0.0, 179.98), 6_000.0);
    let west_wrapped = GeoBounds::from_center_radius(GeoCoord::from_lat_lon(0.0, -179.98), 6_000.0);

    let east_candidates = layer.feature_candidates(east_wrapped);
    let west_candidates = layer.feature_candidates(west_wrapped);

    assert_eq!(east_candidates, vec![0, 1]);
    assert_eq!(west_candidates, vec![0, 1]);
}

#[test]
fn atomic_feature_edits_commit_once_and_preserve_ids() {
    let mut layer = VectorLayer::new(
        "test",
        FeatureCollection {
            features: vec![identified_feature("a", Geometry::Point(origin_point()))],
        },
        VectorStyle::default(),
    );
    let generation = layer.data_generation();
    let summary = layer
        .apply_feature_edits(&[
            VectorFeatureEdit::Update {
                id: "a".to_owned(),
                feature: identified_feature(
                    "ignored",
                    Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(1.0, 1.0),
                    }),
                ),
            },
            VectorFeatureEdit::Insert {
                id: "b".to_owned(),
                feature: identified_feature("b", Geometry::Point(origin_point())),
            },
        ])
        .expect("edit batch commits");

    assert_eq!(summary.updated, 1);
    assert_eq!(summary.inserted, 1);
    assert_eq!(summary.removed, 0);
    assert_ne!(layer.data_generation(), generation);
    assert_eq!(layer.feature_count(), 2);
    assert_eq!(feature_id_for_feature(&layer.features.features[0], 0), "a");
    assert_eq!(feature_id_for_feature(&layer.features.features[1], 1), "b");
}

#[test]
fn atomic_feature_edits_remove_and_reject_invalid_batch_without_mutation() {
    let mut layer = VectorLayer::new(
        "test",
        FeatureCollection {
            features: vec![identified_feature("a", Geometry::Point(origin_point()))],
        },
        VectorStyle::default(),
    );
    let generation = layer.data_generation();
    let result = layer.apply_feature_edits(&[
        VectorFeatureEdit::Remove { id: "a".to_owned() },
        VectorFeatureEdit::Update {
            id: "missing".to_owned(),
            feature: identified_feature("missing", Geometry::Point(origin_point())),
        },
    ]);

    assert_eq!(
        result,
        Err(VectorFeatureEditError::NotFound {
            id: "missing".to_owned()
        })
    );
    assert_eq!(layer.data_generation(), generation);
    assert_eq!(layer.feature_count(), 1);

    let invalid = layer.apply_feature_edits(&[VectorFeatureEdit::Update {
        id: "a".to_owned(),
        feature: identified_feature(
            "a",
            Geometry::LineString(LineString {
                coords: vec![origin_point().coord],
            }),
        ),
    }]);
    assert!(matches!(
        invalid,
        Err(VectorFeatureEditError::InvalidGeometry { .. })
    ));
    assert_eq!(layer.data_generation(), generation);
    assert_eq!(layer.feature_count(), 1);

    let summary = layer
        .apply_feature_edits(&[VectorFeatureEdit::Remove { id: "a".to_owned() }])
        .expect("remove commits");
    assert_eq!(summary.removed, 1);
    assert_eq!(layer.feature_count(), 0);
}

#[test]
fn snapshot_restore_round_trip_preserves_payload_and_bumps_generation() {
    let mut layer = VectorLayer::new(
        "test",
        FeatureCollection {
            features: vec![identified_feature("a", Geometry::Point(origin_point()))],
        },
        VectorStyle::default(),
    );
    let snapshot = layer.snapshot();
    let initial_generation = layer.data_generation();

    layer
        .apply_feature_edits(&[VectorFeatureEdit::Remove { id: "a".to_owned() }])
        .expect("edit commits");
    let edited_generation = layer.data_generation();
    layer
        .restore_snapshot(&snapshot)
        .expect("snapshot restores");

    assert_eq!(layer.feature_count(), 1);
    assert_eq!(feature_id_for_feature(&layer.features.features[0], 0), "a");
    assert!(layer.data_generation() > edited_generation);
    assert!(layer.data_generation() > initial_generation);
}

#[test]
fn snapshot_restore_rejects_snapshot_from_another_layer() {
    let source = make_layer(Geometry::Point(origin_point()));
    let snapshot = source.snapshot();
    let mut target = make_layer(Geometry::Point(origin_point()));

    assert!(matches!(
        target.restore_snapshot(&snapshot),
        Err(VectorLayerSnapshotError::LayerMismatch { .. })
    ));
}

fn square_polygon() -> Polygon {
    Polygon {
        exterior: vec![
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(0.0, 1.0),
            GeoCoord::from_lat_lon(1.0, 1.0),
            GeoCoord::from_lat_lon(1.0, 0.0),
        ],
        interiors: vec![],
    }
}

fn two_point_line() -> LineString {
    LineString {
        coords: vec![
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(0.0, 1.0),
        ],
    }
}

fn origin_point() -> Point {
    Point {
        coord: GeoCoord::from_lat_lon(0.0, 0.0),
    }
}

fn flat_terrain_manager() -> TerrainManager {
    let config = TerrainConfig {
        enabled: true,
        mesh_resolution: 4,
        source: Box::new(FlatElevationSource::new(4, 4)),
        ..TerrainConfig::default()
    };
    let mut mgr = TerrainManager::new(config, 100);
    let extent = WebMercator::max_extent();
    let bounds = WorldBounds::new(
        WorldCoord::new(-extent, -extent, 0.0),
        WorldCoord::new(extent, extent, 0.0),
    );
    // Two updates: first requests, second loads.
    mgr.update(
        &bounds,
        0,
        (0.0, 0.0),
        CameraProjection::WebMercator,
        10_000_000.0,
        0.0,
    );
    mgr.update(
        &bounds,
        0,
        (0.0, 0.0),
        CameraProjection::WebMercator,
        10_000_000.0,
        0.0,
    );
    mgr
}

struct ConstantElevationSource {
    elevation: f32,
    width: u32,
    height: u32,
    pending: Mutex<Vec<TileId>>,
}

impl ConstantElevationSource {
    fn new(elevation: f32, width: u32, height: u32) -> Self {
        Self {
            elevation,
            width,
            height,
            pending: Mutex::new(Vec::new()),
        }
    }
}

impl ElevationSource for ConstantElevationSource {
    fn request(&self, id: TileId) {
        self.pending.lock().unwrap().push(id);
    }

    fn poll(&self) -> Vec<(TileId, Result<ElevationGrid, TerrainError>)> {
        let tiles = std::mem::take(&mut *self.pending.lock().unwrap());
        tiles
            .into_iter()
            .map(|id| {
                let data = vec![self.elevation; (self.width * self.height) as usize];
                let grid = ElevationGrid::from_data(id, self.width, self.height, data).unwrap();
                (id, Ok(grid))
            })
            .collect()
    }
}

fn constant_terrain_manager(elevation: f32) -> TerrainManager {
    let config = TerrainConfig {
        enabled: true,
        mesh_resolution: 4,
        source: Box::new(ConstantElevationSource::new(elevation, 4, 4)),
        ..TerrainConfig::default()
    };
    let mut mgr = TerrainManager::new(config, 100);
    let extent = WebMercator::max_extent();
    let bounds = WorldBounds::new(
        WorldCoord::new(-extent, -extent, 0.0),
        WorldCoord::new(extent, extent, 0.0),
    );
    mgr.update(
        &bounds,
        0,
        (0.0, 0.0),
        CameraProjection::WebMercator,
        10_000_000.0,
        0.0,
    );
    mgr.update(
        &bounds,
        0,
        (0.0, 0.0),
        CameraProjection::WebMercator,
        10_000_000.0,
        0.0,
    );
    mgr
}
