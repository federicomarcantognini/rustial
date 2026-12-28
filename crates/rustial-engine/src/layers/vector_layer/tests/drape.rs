use super::*;

// =====================================================================
// Terrain draping
// =====================================================================

#[test]
fn drape_sets_altitude() {
    let mgr = flat_terrain_manager();

    let features = FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::new(10.0, 20.0, 999.0),
            }),
            properties: HashMap::new(),
        }],
    };

    let mut layer = VectorLayer::new("test", features, VectorStyle::default());
    layer.drape_on_terrain(&mgr);

    // Flat terrain -> altitude should be 0.
    match &layer.features.features[0].geometry {
        Geometry::Point(p) => assert!((p.coord.alt - 0.0).abs() < 1e-3),
        _ => panic!("expected Point"),
    }
}

#[test]
fn drape_ground_clamps_to_flat_plane_when_terrain_disabled() {
    let config = TerrainConfig::default(); // enabled = false
    let mgr = TerrainManager::new(config, 100);

    let features = FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::new(10.0, 20.0, 999.0),
            }),
            properties: HashMap::new(),
        }],
    };

    let mut layer = VectorLayer::new("test", features, VectorStyle::default());
    layer.drape_on_terrain(&mgr);

    match &layer.features.features[0].geometry {
        Geometry::Point(p) => assert!(p.coord.alt.abs() < 1e-3),
        _ => panic!("expected Point"),
    }
}

#[test]
fn drape_ground_applies_elevation_offset_when_terrain_disabled() {
    let config = TerrainConfig::default(); // enabled = false
    let mgr = TerrainManager::new(config, 100);

    let features = FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::new(10.0, 20.0, 999.0),
            }),
            properties: HashMap::new(),
        }],
    };

    let style = VectorStyle::default().with_elevation_offset(5.0);
    let mut layer = VectorLayer::new("test", features, style);
    layer.drape_on_terrain(&mgr);

    match &layer.features.features[0].geometry {
        Geometry::Point(p) => assert!((p.coord.alt - 5.0).abs() < 1e-3),
        _ => panic!("expected Point"),
    }
}

#[test]
fn drape_ground_applies_elevation_offset_on_terrain() {
    let mgr = constant_terrain_manager(100.0);
    let features = FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::new(10.0, 20.0, 999.0),
            }),
            properties: HashMap::new(),
        }],
    };

    let style = VectorStyle::default().with_elevation_offset(5.0);
    let mut layer = VectorLayer::new("test", features, style);
    layer.drape_on_terrain(&mgr);

    match &layer.features.features[0].geometry {
        Geometry::Point(p) => assert!((p.coord.alt - 105.0).abs() < 1e-3),
        _ => panic!("expected Point"),
    }
}

#[test]
fn drape_source_mode_ignores_elevation_offset() {
    let mgr = constant_terrain_manager(100.0);
    let features = FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::new(10.0, 20.0, 999.0),
            }),
            properties: HashMap::new(),
        }],
    };

    let mut style = VectorStyle::default().with_elevation_offset(5.0);
    style.elevation_mode = VectorElevationMode::Source;
    let mut layer = VectorLayer::new("test", features, style);
    layer.drape_on_terrain(&mgr);

    match &layer.features.features[0].geometry {
        Geometry::Point(p) => assert!((p.coord.alt - 999.0).abs() < 1e-3),
        _ => panic!("expected Point"),
    }
}

#[test]
fn drape_sampled_ground_applies_elevation_offset() {
    let coord = GeoCoord::new(10.0, 20.0, 999.0);
    let features = FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::Point(Point { coord }),
            properties: HashMap::new(),
        }],
    };

    let style = VectorStyle::default().with_elevation_offset(5.0);
    let mut layer = VectorLayer::new("test", features, style);
    layer.apply_elevation_samples(&[(coord, 100.0)], false);

    match &layer.features.features[0].geometry {
        Geometry::Point(p) => assert!((p.coord.alt - 105.0).abs() < 1e-3),
        _ => panic!("expected Point"),
    }

    layer.apply_elevation_samples(&[(coord, 100.0)], false);
}

#[test]
fn drape_source_override_preserves_altitude_when_terrain_disabled() {
    let config = TerrainConfig::default(); // enabled = false
    let mgr = TerrainManager::new(config, 100);

    let mut source_props = HashMap::new();
    source_props.insert(
        "elevation_mode".to_owned(),
        PropertyValue::String("source".to_owned()),
    );

    let features = FeatureCollection {
        features: vec![
            Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::new(10.0, 20.0, 999.0),
                }),
                properties: source_props,
            },
            Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::new(10.0, 20.0, 888.0),
                }),
                properties: HashMap::new(),
            },
        ],
    };

    let mut layer = VectorLayer::new("test", features, VectorStyle::default());
    layer.drape_on_terrain(&mgr);

    match &layer.features.features[0].geometry {
        Geometry::Point(p) => assert!((p.coord.alt - 999.0).abs() < 1e-3),
        _ => panic!("expected Point"),
    }
    match &layer.features.features[1].geometry {
        Geometry::Point(p) => assert!(p.coord.alt.abs() < 1e-3),
        _ => panic!("expected Point"),
    }
}

#[test]
fn drape_linestring_coords() {
    let mgr = flat_terrain_manager();

    let features = FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::LineString(LineString {
                coords: vec![
                    GeoCoord::new(10.0, 20.0, 500.0),
                    GeoCoord::new(11.0, 21.0, 600.0),
                ],
            }),
            properties: HashMap::new(),
        }],
    };

    let mut layer = VectorLayer::new("test", features, VectorStyle::default());
    layer.drape_on_terrain(&mgr);

    match &layer.features.features[0].geometry {
        Geometry::LineString(ls) => {
            for coord in &ls.coords {
                assert!(
                    coord.alt.abs() < 1e-3,
                    "expected flat terrain, got alt={}",
                    coord.alt
                );
            }
        }
        _ => panic!("expected LineString"),
    }
}

#[test]
fn drape_preserves_source_altitude_for_source_mode() {
    let mgr = flat_terrain_manager();
    let features = FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::new(10.0, 20.0, 999.0),
            }),
            properties: HashMap::new(),
        }],
    };

    let style = VectorStyle {
        elevation_mode: VectorElevationMode::Source,
        ..Default::default()
    };
    let mut layer = VectorLayer::new("test", features, style);
    layer.drape_on_terrain(&mgr);

    match &layer.features.features[0].geometry {
        Geometry::Point(p) => assert!((p.coord.alt - 999.0).abs() < 1e-3),
        _ => panic!("expected Point"),
    }
}

#[test]
fn drape_adds_source_altitude_for_relative_to_ground_mode() {
    let mgr = constant_terrain_manager(100.0);
    let features = FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::new(10.0, 20.0, 25.0),
            }),
            properties: HashMap::new(),
        }],
    };

    let style = VectorStyle {
        elevation_mode: VectorElevationMode::RelativeToGround,
        ..Default::default()
    };
    let mut layer = VectorLayer::new("test", features, style);
    layer.drape_on_terrain(&mgr);

    match &layer.features.features[0].geometry {
        Geometry::Point(p) => assert!((p.coord.alt - 125.0).abs() < 1e-3),
        _ => panic!("expected Point"),
    }
}

#[test]
fn drape_uses_feature_elevation_mode_override_when_present() {
    let mgr = constant_terrain_manager(10.0);

    let mut source_props = HashMap::new();
    source_props.insert(
        "elevation_mode".to_owned(),
        PropertyValue::String("source".to_owned()),
    );
    let mut relative_props = HashMap::new();
    relative_props.insert(
        "elevation_mode".to_owned(),
        PropertyValue::String("relative_to_ground".to_owned()),
    );

    let features = FeatureCollection {
        features: vec![
            Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::new(10.0, 20.0, 5.0),
                }),
                properties: source_props,
            },
            Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::new(10.0, 20.0, 7.0),
                }),
                properties: relative_props,
            },
            Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::new(10.0, 20.0, 9.0),
                }),
                properties: HashMap::new(),
            },
        ],
    };

    let mut layer = VectorLayer::new("test", features, VectorStyle::default());
    layer.drape_on_terrain(&mgr);

    match &layer.features.features[0].geometry {
        Geometry::Point(p) => assert!((p.coord.alt - 5.0).abs() < 1e-3),
        _ => panic!("expected Point"),
    }
    match &layer.features.features[1].geometry {
        Geometry::Point(p) => assert!((p.coord.alt - 17.0).abs() < 1e-3),
        _ => panic!("expected Point"),
    }
    match &layer.features.features[2].geometry {
        Geometry::Point(p) => assert!((p.coord.alt - 10.0).abs() < 1e-3),
        _ => panic!("expected Point"),
    }
}

#[cfg(feature = "geojson")]
#[test]
fn geojson_network_line_mesh_clamps_to_terrain() {
    let features = crate::formats::geojson::parse_geojson(
        &crate::formats::geojson::synthetic_line_network(500),
    )
    .unwrap();
    assert!(!features.is_empty());
    assert!(features.total_coords() > 0);

    let terrain_elevation = 123.0_f64;
    let mgr = constant_terrain_manager(terrain_elevation as f32);
    let terrain_diagnostics = mgr.diagnostics();
    assert_eq!(terrain_diagnostics.cache_entries, 1);
    let mut layer = VectorLayer::new(
        "graph",
        features,
        VectorStyle::line([1.0, 0.55, 0.10, 0.95], 26.0),
    );

    let mut missing_elevation = 0usize;
    let mut missing_elevation_by_type: HashMap<&'static str, usize> = HashMap::new();
    for feature in &layer.features.features {
        if geometry_has_missing_elevation(&feature.geometry, &mgr) {
            missing_elevation += 1;
            *missing_elevation_by_type
                .entry(feature.geometry.type_name())
                .or_default() += 1;
        }
    }
    assert_eq!(
        missing_elevation, 0,
        "expected terrain to cover all graph features before drape, got {missing_elevation} misses by type: {missing_elevation_by_type:?}, diagnostics: {terrain_diagnostics:?}"
    );

    layer.drape_on_terrain(&mgr);

    let mut source_unclamped = 0usize;
    let mut source_unclamped_by_type: HashMap<&'static str, usize> = HashMap::new();
    for feature in &layer.features.features {
        if geometry_has_altitude_mismatch(&feature.geometry, terrain_elevation) {
            source_unclamped += 1;
            *source_unclamped_by_type
                .entry(feature.geometry.type_name())
                .or_default() += 1;
        }
    }
    assert_eq!(
        source_unclamped, 0,
        "expected all source graph features clamped before tessellation within {TERRAIN_CLAMP_EPSILON}m, got {source_unclamped} mismatches by type: {source_unclamped_by_type:?}"
    );

    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert!(!mesh.positions.is_empty());
    let mut min_z = f64::INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    let mut unclamped = 0usize;
    for position in &mesh.positions {
        min_z = min_z.min(position[2]);
        max_z = max_z.max(position[2]);
        if (position[2] - terrain_elevation).abs() >= TERRAIN_CLAMP_EPSILON {
            unclamped += 1;
        }
    }
    assert_eq!(
        unclamped, 0,
        "expected all graph mesh vertices clamped to {terrain_elevation}m within {TERRAIN_CLAMP_EPSILON}m, got {unclamped}/{} outside range, z=[{min_z},{max_z}]",
        mesh.positions.len()
    );
}

#[cfg(feature = "geojson")]
const TERRAIN_CLAMP_EPSILON: f64 = 1.0e-3;

#[cfg(feature = "geojson")]
fn geometry_has_altitude_mismatch(geometry: &Geometry, expected: f64) -> bool {
    match geometry {
        Geometry::Point(point) => (point.coord.alt - expected).abs() >= TERRAIN_CLAMP_EPSILON,
        Geometry::LineString(line) => line
            .coords
            .iter()
            .any(|coord| (coord.alt - expected).abs() >= TERRAIN_CLAMP_EPSILON),
        Geometry::Polygon(poly) => {
            poly.exterior
                .iter()
                .any(|coord| (coord.alt - expected).abs() >= TERRAIN_CLAMP_EPSILON)
                || poly.interiors.iter().any(|ring| {
                    ring.iter()
                        .any(|coord| (coord.alt - expected).abs() >= TERRAIN_CLAMP_EPSILON)
                })
        }
        Geometry::MultiPoint(points) => points
            .points
            .iter()
            .any(|point| (point.coord.alt - expected).abs() >= TERRAIN_CLAMP_EPSILON),
        Geometry::MultiLineString(lines) => lines.lines.iter().any(|line| {
            line.coords
                .iter()
                .any(|coord| (coord.alt - expected).abs() >= TERRAIN_CLAMP_EPSILON)
        }),
        Geometry::MultiPolygon(polygons) => polygons
            .polygons
            .iter()
            .any(|poly| geometry_has_altitude_mismatch(&Geometry::Polygon(poly.clone()), expected)),
        Geometry::GeometryCollection(geometries) => geometries
            .iter()
            .any(|geometry| geometry_has_altitude_mismatch(geometry, expected)),
    }
}

#[cfg(feature = "geojson")]
fn geometry_has_missing_elevation(geometry: &Geometry, terrain: &TerrainManager) -> bool {
    match geometry {
        Geometry::Point(point) => terrain.elevation_at(&point.coord).is_none(),
        Geometry::LineString(line) => line
            .coords
            .iter()
            .any(|coord| terrain.elevation_at(coord).is_none()),
        Geometry::Polygon(poly) => {
            poly.exterior
                .iter()
                .any(|coord| terrain.elevation_at(coord).is_none())
                || poly.interiors.iter().any(|ring| {
                    ring.iter()
                        .any(|coord| terrain.elevation_at(coord).is_none())
                })
        }
        Geometry::MultiPoint(points) => points
            .points
            .iter()
            .any(|point| terrain.elevation_at(&point.coord).is_none()),
        Geometry::MultiLineString(lines) => lines.lines.iter().any(|line| {
            line.coords
                .iter()
                .any(|coord| terrain.elevation_at(coord).is_none())
        }),
        Geometry::MultiPolygon(polygons) => polygons
            .polygons
            .iter()
            .any(|poly| geometry_has_missing_elevation(&Geometry::Polygon(poly.clone()), terrain)),
        Geometry::GeometryCollection(geometries) => geometries
            .iter()
            .any(|geometry| geometry_has_missing_elevation(geometry, terrain)),
    }
}
