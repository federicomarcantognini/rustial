use super::*;

// =====================================================================
// Line-mode tessellation: cap/join/dash pipeline
// =====================================================================

#[test]
fn tessellate_line_mode_populates_normals_and_distances() {
    let style = VectorStyle::line([1.0, 0.0, 0.0, 1.0], 4.0);
    let layer = VectorLayer::new(
        "line",
        make_layer(Geometry::LineString(two_point_line())).features,
        style,
    );
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert!(!mesh.is_empty());
    assert_eq!(
        mesh.line_normals.len(),
        mesh.positions.len(),
        "line_normals must have one entry per vertex"
    );
    assert_eq!(
        mesh.line_distances.len(),
        mesh.positions.len(),
        "line_distances must have one entry per vertex"
    );
    // At least one distance should be > 0 (the endpoint).
    assert!(
        mesh.line_distances.iter().any(|&d| d > 0.0),
        "at least one distance should be positive"
    );
}

#[test]
fn line_paint_expressions_resolve_colour_width_and_opacity_per_feature() {
    let feature = |latitude: f64, colour: &str, width: f64, opacity: f64| {
        let mut properties = HashMap::new();
        properties.insert(
            "colour".to_owned(),
            PropertyValue::String(colour.to_owned()),
        );
        properties.insert("width".to_owned(), PropertyValue::Number(width));
        properties.insert("opacity".to_owned(), PropertyValue::Number(opacity));
        Feature {
            geometry: Geometry::LineString(LineString {
                coords: vec![
                    GeoCoord::from_lat_lon(latitude, 0.0),
                    GeoCoord::from_lat_lon(latitude, 0.01),
                ],
            }),
            properties,
        }
    };
    let style = VectorStyle::line([1.0; 4], 1.0)
        .with_stroke_paint(Paint::property("colour", [1.0; 4]))
        .with_width(Width::property("width", 1.0))
        .with_opacity(Opacity::property("opacity", 1.0));
    let layer = VectorLayer::new(
        "painted",
        FeatureCollection {
            features: vec![
                feature(0.0, "#ff0000", 2.0, 0.5),
                feature(0.1, "#0080ff", 6.0, 0.25),
            ],
        },
        style,
    );
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    let red = [1.0, 0.0, 0.0, 0.5];
    let blue = [
        0.0,
        ((128.0_f32 / 255.0 + 0.055) / 1.055).powf(2.4),
        1.0,
        0.25,
    ];
    let positions_for = |colour: [f32; 4]| {
        mesh.colors
            .iter()
            .zip(&mesh.positions)
            .filter_map(|(vertex_colour, position)| (*vertex_colour == colour).then_some(*position))
            .collect::<Vec<_>>()
    };
    let red_positions = positions_for(red);
    let blue_positions = positions_for(blue);
    assert_eq!(red_positions.len(), 4);
    assert_eq!(blue_positions.len(), 4);

    let y_span = |positions: &[[f64; 3]]| {
        let min = positions
            .iter()
            .map(|position| position[1])
            .fold(f64::INFINITY, f64::min);
        let max = positions
            .iter()
            .map(|position| position[1])
            .fold(f64::NEG_INFINITY, f64::max);
        max - min
    };
    assert!(
        y_span(&blue_positions) > y_span(&red_positions) * 2.9,
        "feature width should control its own stroke geometry"
    );
}

#[test]
fn tessellate_line_mode_propagates_dash_params() {
    let style = VectorStyle::line_styled(
        [1.0, 0.0, 0.0, 1.0],
        4.0,
        LineCap::Round,
        LineJoin::Bevel,
        2.0,
        Some(vec![10.0, 5.0]),
    );
    let layer = VectorLayer::new(
        "dashed",
        make_layer(Geometry::LineString(two_point_line())).features,
        style,
    );
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert_eq!(mesh.line_params[0], 10.0, "dash_length");
    assert_eq!(mesh.line_params[1], 5.0, "gap_length");
    assert_eq!(mesh.line_params[2], 1.0, "cap_round flag");
}

#[test]
fn line_casing_arrows_and_depth_policy_share_engine_tessellation() {
    let features = make_layer(Geometry::LineString(two_point_line())).features;
    let base = VectorLayer::new(
        "base",
        features.clone(),
        VectorStyle::line([0.1, 0.2, 0.3, 1.0], 4.0),
    )
    .tessellate(CameraProjection::WebMercator, 1.0);
    let casing = VectorLayer::new(
        "casing",
        features.clone(),
        VectorStyle::line([0.1, 0.2, 0.3, 1.0], 4.0).with_line_casing([0.0, 0.0, 0.0, 1.0], 3.0),
    )
    .tessellate(CameraProjection::WebMercator, 1.0);
    let mut arrow_style = VectorStyle::line([0.1, 0.2, 0.3, 1.0], 4.0)
        .with_direction_arrows(40.0, 8.0)
        .with_depth_policy(OverlayDepthPolicy::AlwaysOnTop);
    arrow_style.dash_array = Some(vec![10.0, 5.0]);
    let arrows = VectorLayer::new("arrows", features, arrow_style)
        .tessellate(CameraProjection::WebMercator, 1.0);

    assert!(casing.positions.len() > base.positions.len());
    assert!(casing.colors.contains(&[0.0, 0.0, 0.0, 1.0]));
    let arrow_vertices = arrows.positions.len() - base.positions.len();
    assert!(arrow_vertices > 0);
    assert_eq!(arrow_vertices % 3, 0, "arrows are independent triangles");
    assert!(arrows.line_params[0] > 0.0, "the route stroke is dashed");
    assert!(
        arrows.line_cap_joins[arrows.line_cap_joins.len() - arrow_vertices..]
            .iter()
            .all(|flag| *flag == 2.0),
        "arrows carry the solid-marker flag through line upload"
    );
    assert_eq!(arrows.line_depth_policy, OverlayDepthPolicy::AlwaysOnTop);
    assert!(arrows
        .indices
        .iter()
        .all(|index| *index < arrows.positions.len() as u32));
}

#[test]
fn screen_facing_arrows_keep_anchor_and_route_tangent_metadata() {
    let features = make_layer(Geometry::LineString(two_point_line())).features;
    let default_mesh = VectorLayer::new(
        "ground_arrows",
        features.clone(),
        VectorStyle::line([1.0, 0.4, 0.0, 1.0], 4.0).with_direction_arrows(40.0, 8.0),
    )
    .tessellate(CameraProjection::WebMercator, 1.0);
    assert!(!default_mesh.line_arrow_billboard);

    let billboard_mesh = VectorLayer::new(
        "billboard_arrows",
        features,
        VectorStyle::line([1.0, 0.4, 0.0, 1.0], 4.0)
            .with_direction_arrows(40.0, 8.0)
            .with_screen_facing_direction_arrows(),
    )
    .tessellate(CameraProjection::WebMercator, 1.0);
    assert!(billboard_mesh.line_arrow_billboard);
    assert_eq!(billboard_mesh.line_arrow_size, 8.0);

    let first_arrow = billboard_mesh
        .line_cap_joins
        .iter()
        .position(|flag| *flag == 2.0)
        .expect("arrowhead vertices");
    let anchors = &billboard_mesh.positions[first_arrow..first_arrow + 3];
    assert!(anchors.iter().all(|position| *position == anchors[0]));
    assert!(billboard_mesh.line_normals[first_arrow][0].abs() > 0.5);
    assert_eq!(
        &billboard_mesh.line_distances[first_arrow..first_arrow + 3],
        &[0.0, 1.0, 2.0]
    );
    let built = crate::gpu_vertex::build_line_vertices(&billboard_mesh, glam::DVec3::ZERO)
        .expect("shared line vertex build");
    assert_eq!(built.vertices[first_arrow].line_distance, 0.0);
    assert_eq!(built.vertices[first_arrow + 1].line_distance, 1.0);
    assert!(built.vertices[first_arrow].line_normal[0].abs() > 0.5);
}

#[test]
fn tessellate_line_mode_resolves_feature_state_paint() {
    let mut properties = HashMap::new();
    properties.insert("id".to_owned(), PropertyValue::String("edge:1".to_owned()));
    let features = FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::LineString(two_point_line()),
            properties,
        }],
    };
    let selected_color = [0.2, 0.5, 1.0, 0.9];
    let mut style = VectorStyle::line([0.0, 0.0, 0.0, 0.0], 0.0);
    style.stroke_color_expr = Some(Expression::Case {
        branches: vec![(
            BoolExpression::GetState {
                key: "selected".to_owned(),
                fallback: false,
            },
            selected_color,
        )],
        fallback: [0.0, 0.0, 0.0, 0.0],
    });
    style.width_expr = Some(Expression::Case {
        branches: vec![(
            BoolExpression::GetState {
                key: "selected".to_owned(),
                fallback: false,
            },
            4.0,
        )],
        fallback: 0.0,
    });

    let layer = VectorLayer::new("line", features, style)
        .with_query_metadata(Some("line".to_owned()), Some("network".to_owned()));
    let transparent =
        layer.tessellate_with_feature_state(CameraProjection::WebMercator, 1.0, &HashMap::new());
    assert!(transparent.colors.iter().all(|color| color[3] == 0.0));

    let mut selected = HashMap::new();
    selected.insert("selected".to_owned(), PropertyValue::Bool(true));
    let states = HashMap::from([(FeatureStateId::new("network", "edge:1"), selected)]);
    let highlighted =
        layer.tessellate_with_feature_state(CameraProjection::WebMercator, 1.0, &states);
    assert!(highlighted.colors.contains(&selected_color));
}

#[test]
fn tessellate_line_mode_round_join_adds_vertices() {
    let line = crate::geometry::LineString {
        coords: vec![
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(0.0, 1.0),
            GeoCoord::from_lat_lon(1.0, 1.0),
        ],
    };
    let miter_style = VectorStyle::line_styled(
        [1.0, 0.0, 0.0, 1.0],
        4.0,
        LineCap::Butt,
        LineJoin::Miter,
        10.0,
        None,
    );
    let round_style = VectorStyle::line_styled(
        [1.0, 0.0, 0.0, 1.0],
        4.0,
        LineCap::Butt,
        LineJoin::Round,
        2.0,
        None,
    );
    let miter_layer = VectorLayer::new(
        "m",
        make_layer(Geometry::LineString(line.clone())).features,
        miter_style,
    );
    let round_layer = VectorLayer::new(
        "r",
        make_layer(Geometry::LineString(line)).features,
        round_style,
    );
    let miter_mesh = miter_layer.tessellate(CameraProjection::WebMercator, 1.0);
    let round_mesh = round_layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert!(
        round_mesh.vertex_count() > miter_mesh.vertex_count(),
        "round join should produce more vertices than miter: {} vs {}",
        round_mesh.vertex_count(),
        miter_mesh.vertex_count(),
    );
}

// =====================================================================
// Data-driven per-feature line width and colour
// =====================================================================

/// Build a two-feature line layer where each feature has a `"width"`
/// property (narrow = 2.0, wide = 10.0) sharing a single VectorStyle
/// with a data-driven width expression.
fn two_feature_dd_width_layer() -> VectorLayer {
    use crate::geometry::PropertyValue;

    let narrow_feature = Feature {
        geometry: Geometry::LineString(two_point_line()),
        properties: {
            let mut p = HashMap::new();
            p.insert("width".into(), PropertyValue::Number(2.0));
            p
        },
    };
    let wide_feature = Feature {
        geometry: Geometry::LineString(two_point_line()),
        properties: {
            let mut p = HashMap::new();
            p.insert("width".into(), PropertyValue::Number(10.0));
            p
        },
    };
    let features = FeatureCollection {
        features: vec![narrow_feature, wide_feature],
    };

    let mut style = VectorStyle::line([1.0, 0.0, 0.0, 1.0], 2.0);
    style.width_expr = Some(Expression::GetProperty {
        key: "width".into(),
        fallback: 2.0,
    });
    style.eval_zoom = 10.0;

    VectorLayer::new("dd_width", features, style)
}

#[test]
fn metre_line_width_has_ground_scale_at_high_latitudes() {
    let line = |coords| {
        let features = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString { coords }),
                properties: HashMap::new(),
            }],
        };
        VectorLayer::new(
            "metre-width",
            features,
            VectorStyle::line([1.0, 0.0, 0.0, 1.0], 4.0).with_line_width_metres(4.0),
        )
        .tessellate(CameraProjection::WebMercator, 1.0)
    };

    let north_south = line(vec![
        GeoCoord::from_lat_lon(60.0, 0.0),
        GeoCoord::from_lat_lon(60.01, 0.0),
    ]);
    let east_west = line(vec![
        GeoCoord::from_lat_lon(60.0, 0.0),
        GeoCoord::from_lat_lon(60.0, 0.01),
    ]);
    let ground_width = |mesh: &VectorMeshData, axis: usize| {
        let min = mesh
            .positions
            .iter()
            .map(|position| position[axis])
            .fold(f64::INFINITY, f64::min);
        let max = mesh
            .positions
            .iter()
            .map(|position| position[axis])
            .fold(f64::NEG_INFINITY, f64::max);
        (max - min) * 60.0_f64.to_radians().cos()
    };

    assert!((ground_width(&north_south, 0) - 4.0).abs() < 0.05);
    assert!((ground_width(&east_west, 1) - 4.0).abs() < 0.05);
    let east_west_length = east_west
        .line_distances
        .iter()
        .copied()
        .fold(0.0_f32, f32::max);
    assert!((east_west_length - 1_113.2).abs() < 0.1);
}

#[test]
fn data_driven_width_produces_different_ribbon_widths() {
    let layer = two_feature_dd_width_layer();
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

    // Both features should be tessellated (non-empty).
    assert!(!mesh.is_empty());

    // Now tessellate each feature individually to compare widths.
    let narrow_style = VectorStyle::line([1.0, 0.0, 0.0, 1.0], 2.0);
    let wide_style = VectorStyle::line([1.0, 0.0, 0.0, 1.0], 10.0);

    let narrow_layer = VectorLayer::new(
        "narrow",
        FeatureCollection {
            features: vec![layer.features.features[0].clone()],
        },
        narrow_style,
    );
    let wide_layer = VectorLayer::new(
        "wide",
        FeatureCollection {
            features: vec![layer.features.features[1].clone()],
        },
        wide_style,
    );

    let narrow_mesh = narrow_layer.tessellate(CameraProjection::WebMercator, 1.0);
    let wide_mesh = wide_layer.tessellate(CameraProjection::WebMercator, 1.0);

    // Narrow ribbon should have smaller span than wide ribbon.
    let narrow_span = position_y_span(&narrow_mesh);
    let wide_span = position_y_span(&wide_mesh);
    assert!(
        wide_span > narrow_span,
        "wide ribbon span ({wide_span}) must exceed narrow ribbon span ({narrow_span})",
    );

    // The combined data-driven mesh should have vertices spanning at
    // least as wide as the widest individual ribbon.
    let combined_span = position_y_span(&mesh);
    assert!(
        combined_span >= wide_span * 0.99,
        "combined mesh span ({combined_span}) should be >= wide span ({wide_span})",
    );
}

#[test]
fn data_driven_color_assigns_per_feature_colors() {
    use crate::geometry::PropertyValue;

    let red_feature = Feature {
        geometry: Geometry::LineString(two_point_line()),
        properties: {
            let mut p = HashMap::new();
            p.insert("kind".into(), PropertyValue::String("highway".into()));
            p
        },
    };
    let blue_feature = Feature {
        geometry: Geometry::LineString(two_point_line()),
        properties: {
            let mut p = HashMap::new();
            p.insert("kind".into(), PropertyValue::String("local".into()));
            p
        },
    };
    let features = FeatureCollection {
        features: vec![red_feature, blue_feature],
    };

    let mut style = VectorStyle::line([1.0, 0.0, 0.0, 1.0], 4.0);
    style.stroke_color_expr = Some(Expression::Match {
        input: Box::new(crate::expression::StringExpression::GetProperty {
            key: "kind".into(),
            fallback: String::new(),
        }),
        cases: vec![
            ("highway".into(), [1.0, 0.0, 0.0, 1.0]),
            ("local".into(), [0.0, 0.0, 1.0, 1.0]),
        ],
        fallback: [0.5, 0.5, 0.5, 1.0],
    });
    style.eval_zoom = 10.0;

    let layer = VectorLayer::new("dd_color", features, style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

    assert!(!mesh.is_empty());

    // Vertices should contain both red and blue colors.
    let has_red = mesh
        .colors
        .iter()
        .any(|c| c[0] > 0.9 && c[1] < 0.1 && c[2] < 0.1);
    let has_blue = mesh
        .colors
        .iter()
        .any(|c| c[0] < 0.1 && c[1] < 0.1 && c[2] > 0.9);
    assert!(
        has_red,
        "mesh should contain red vertices from highway feature"
    );
    assert!(
        has_blue,
        "mesh should contain blue vertices from local feature"
    );
}

#[test]
fn non_data_driven_width_expr_uses_uniform_value() {
    // A constant expression is NOT data-driven; the fast path should
    // apply the uniform stroke_width to all features.
    let features = FeatureCollection {
        features: vec![
            Feature {
                geometry: Geometry::LineString(two_point_line()),
                properties: HashMap::new(),
            },
            Feature {
                geometry: Geometry::LineString(two_point_line()),
                properties: HashMap::new(),
            },
        ],
    };
    let mut style = VectorStyle::line([1.0, 0.0, 0.0, 1.0], 4.0);
    style.width_expr = Some(Expression::Constant(4.0));
    style.eval_zoom = 10.0;

    let layer = VectorLayer::new("uniform", features, style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert!(!mesh.is_empty());

    // All vertices should have the same color (uniform path).
    let first_color = mesh.colors[0];
    assert!(mesh.colors.iter().all(|c| *c == first_color));
}

/// Compute the Y-axis extent of all positions in a mesh.
fn position_y_span(mesh: &VectorMeshData) -> f64 {
    let ys: Vec<f64> = mesh.positions.iter().map(|p| p[1]).collect();
    let min = ys.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    max - min
}

// =====================================================================
// Line gradient tests
// =====================================================================

fn blue_to_red_ramp() -> crate::visualization::ColorRamp {
    use crate::visualization::{ColorRamp, ColorStop};
    ColorRamp::new(vec![
        ColorStop {
            value: 0.0,
            color: [0.0, 0.0, 1.0, 1.0],
        },
        ColorStop {
            value: 1.0,
            color: [1.0, 0.0, 0.0, 1.0],
        },
    ])
}

#[test]
fn line_gradient_overrides_vertex_colors() {
    let ramp = blue_to_red_ramp();
    let style = VectorStyle::line_gradient(4.0, ramp);
    let layer = VectorLayer::new(
        "grad",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![
                        GeoCoord::from_lat_lon(0.0, 0.0),
                        GeoCoord::from_lat_lon(0.0, 1.0),
                    ],
                }),
                properties: HashMap::new(),
            }],
        },
        style,
    );
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert!(!mesh.colors.is_empty());
    // Start vertices should be blueish (distance ~0 → t ≈ 0).
    // End vertices should be reddish (distance ~max → t ≈ 1).
    let has_blue = mesh.colors.iter().any(|c| c[2] > 0.8 && c[0] < 0.2);
    let has_red = mesh.colors.iter().any(|c| c[0] > 0.8 && c[2] < 0.2);
    assert!(has_blue, "expected some blue-ish vertices near start");
    assert!(has_red, "expected some red-ish vertices near end");
}

#[test]
fn line_gradient_without_ramp_uses_solid_color() {
    let solid = [0.5, 0.5, 0.5, 1.0];
    let style = VectorStyle::line(solid, 4.0);
    let layer = VectorLayer::new(
        "solid",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![
                        GeoCoord::from_lat_lon(0.0, 0.0),
                        GeoCoord::from_lat_lon(0.0, 1.0),
                    ],
                }),
                properties: HashMap::new(),
            }],
        },
        style,
    );
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert!(!mesh.colors.is_empty());
    for c in &mesh.colors {
        assert_eq!(*c, solid, "all vertices should share the solid colour");
    }
}

#[test]
fn line_gradient_midpoint_is_interpolated() {
    use crate::visualization::{ColorRamp, ColorStop};
    let ramp = ColorRamp::new(vec![
        ColorStop {
            value: 0.0,
            color: [0.0, 0.0, 0.0, 1.0],
        },
        ColorStop {
            value: 1.0,
            color: [1.0, 1.0, 1.0, 1.0],
        },
    ]);
    let style = VectorStyle::line_gradient(2.0, ramp);
    let layer = VectorLayer::new(
        "mid",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![
                        GeoCoord::from_lat_lon(0.0, 0.0),
                        GeoCoord::from_lat_lon(0.0, 0.5),
                        GeoCoord::from_lat_lon(0.0, 1.0),
                    ],
                }),
                properties: HashMap::new(),
            }],
        },
        style,
    );
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    // With three input coords, the midpoint vertices should have
    // colours around 0.5.  Find any vertex with R/G/B in (0.3, 0.7).
    let has_mid = mesh.colors.iter().any(|c| c[0] > 0.3 && c[0] < 0.7);
    assert!(
        has_mid,
        "expected midpoint vertices with interpolated colour"
    );
}

#[test]
fn line_gradient_style_roundtrips_through_line_style_layer() {
    use crate::style::{line_style_with_state, LineStyleLayer, StyleEvalContextFull};
    let ramp = blue_to_red_ramp();
    let mut layer = LineStyleLayer::new("grad", "src");
    layer.line_gradient = Some(ramp.clone());
    let state = HashMap::new();
    let ctx = StyleEvalContextFull::new(5.0, &state);
    let vs = line_style_with_state(&layer, &ctx);
    assert!(vs.line_gradient.is_some());
}
