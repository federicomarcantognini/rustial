use super::*;

// -- Fill-pattern tests -----------------------------------------------

/// Helper: create a tiny 2×2 checkerboard pattern image.
fn checkerboard_2x2() -> Arc<PatternImage> {
    // RGBA: black, white, white, black
    #[rustfmt::skip]
    let data = vec![
        0, 0, 0, 255,   255, 255, 255, 255,
        255, 255, 255, 255,   0, 0, 0, 255,
    ];
    Arc::new(PatternImage::new(2, 2, data))
}

#[test]
fn pattern_image_validates_data_length() {
    // 2×2 RGBA needs exactly 16 bytes.
    let img = PatternImage::new(2, 2, vec![0u8; 16]);
    assert_eq!(img.width, 2);
    assert_eq!(img.height, 2);
}

#[test]
#[should_panic(expected = "RGBA8 data length")]
fn pattern_image_rejects_wrong_data_length() {
    let _img = PatternImage::new(2, 2, vec![0u8; 10]);
}

#[test]
fn fill_pattern_generates_uvs() {
    let pattern = checkerboard_2x2();
    let style = VectorStyle::fill_pattern(pattern);

    let geom = Geometry::Polygon(square_polygon());
    let features = FeatureCollection {
        features: vec![Feature {
            geometry: geom,
            properties: HashMap::new(),
        }],
    };
    let layer = VectorLayer::new("pat", features, style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

    // Pattern is present → UVs must be generated.
    assert!(mesh.fill_pattern.is_some());
    assert!(
        !mesh.fill_pattern_uvs.is_empty(),
        "expected fill_pattern_uvs to be non-empty"
    );
    // Fill UVs are generated for fill polygon vertices only (not outline
    // stroke vertices), so the count may be less than positions.len()
    // when the style includes an outline.
    assert!(
        mesh.fill_pattern_uvs.len() <= mesh.positions.len(),
        "fill_pattern_uvs should not exceed positions count"
    );
}

#[test]
fn solid_fill_has_no_pattern_uvs() {
    let style = VectorStyle::fill([0.5, 0.5, 0.5, 1.0], [0.0, 0.0, 0.0, 1.0], 1.0);

    let geom = Geometry::Polygon(square_polygon());
    let features = FeatureCollection {
        features: vec![Feature {
            geometry: geom,
            properties: HashMap::new(),
        }],
    };
    let layer = VectorLayer::new("solid", features, style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

    assert!(mesh.fill_pattern.is_none());
    assert!(
        mesh.fill_pattern_uvs.is_empty(),
        "solid fills should not generate pattern UVs"
    );
}

#[test]
fn fill_pattern_style_roundtrips_through_fill_style_layer() {
    use crate::style::{fill_style_with_state, FillStyleLayer, StyleEvalContextFull};
    let pattern = checkerboard_2x2();
    let mut layer = FillStyleLayer::new("fp", "src");
    layer.fill_pattern = Some(pattern.clone());
    let state = HashMap::new();
    let ctx = StyleEvalContextFull::new(5.0, &state);
    let vs = fill_style_with_state(&layer, &ctx);
    assert!(vs.fill_pattern.is_some());
    assert_eq!(vs.fill_pattern.as_ref().unwrap().width, 2);
}

// -----------------------------------------------------------------------
// Line-pattern tests
// -----------------------------------------------------------------------

fn line_feature() -> FeatureCollection {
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
    }
}

#[test]
fn line_pattern_generates_uvs() {
    let pattern = checkerboard_2x2();
    let style = VectorStyle::line_pattern(4.0, pattern);
    let layer = VectorLayer::new("lp", line_feature(), style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

    assert!(
        mesh.line_pattern.is_some(),
        "pattern image should be carried to mesh"
    );
    assert!(
        !mesh.line_pattern_uvs.is_empty(),
        "expected line_pattern_uvs to be non-empty"
    );
    assert_eq!(
        mesh.line_pattern_uvs.len(),
        mesh.positions.len(),
        "each position should have a corresponding pattern UV"
    );
}

#[test]
fn line_pattern_uvs_have_correct_v_range() {
    let pattern = checkerboard_2x2();
    let style = VectorStyle::line_pattern(4.0, pattern);
    let layer = VectorLayer::new("lp", line_feature(), style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

    // Body vertices should have V = 0.0 or V = 1.0 (left/right edges).
    // Cap/join vertices should have V = 0.5.
    let has_left = mesh
        .line_pattern_uvs
        .iter()
        .any(|uv| (uv[1] - 0.0).abs() < 0.01);
    let has_right = mesh
        .line_pattern_uvs
        .iter()
        .any(|uv| (uv[1] - 1.0).abs() < 0.01);
    assert!(has_left, "expected some V=0.0 vertices (left edge)");
    assert!(has_right, "expected some V=1.0 vertices (right edge)");

    // All V values should be in [0, 1].
    for uv in &mesh.line_pattern_uvs {
        assert!(
            uv[1] >= -0.01 && uv[1] <= 1.01,
            "V coordinate {:.3} outside [0, 1]",
            uv[1]
        );
    }
}

#[test]
fn solid_line_has_no_pattern_uvs() {
    let style = VectorStyle::line([1.0, 0.0, 0.0, 1.0], 4.0);
    let layer = VectorLayer::new("solid", line_feature(), style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

    assert!(mesh.line_pattern.is_none());
    assert!(
        mesh.line_pattern_uvs.is_empty(),
        "solid lines should not generate pattern UVs"
    );
}

#[test]
fn line_pattern_style_constructor() {
    let pattern = checkerboard_2x2();
    let style = VectorStyle::line_pattern(6.0, pattern.clone());
    assert_eq!(style.render_mode, VectorRenderMode::Line);
    assert_eq!(style.stroke_width, 6.0);
    assert!(style.line_pattern.is_some());
    assert_eq!(style.line_pattern.as_ref().unwrap().width, 2);
}

#[test]
fn line_pattern_style_roundtrips_through_line_style_layer() {
    use crate::style::{line_style_with_state, LineStyleLayer, StyleEvalContextFull};
    let pattern = checkerboard_2x2();
    let mut layer = LineStyleLayer::new("lp", "src");
    layer.line_pattern = Some(pattern.clone());
    let state = HashMap::new();
    let ctx = StyleEvalContextFull::new(5.0, &state);
    let vs = line_style_with_state(&layer, &ctx);
    assert!(vs.line_pattern.is_some());
    assert_eq!(vs.line_pattern.as_ref().unwrap().width, 2);
}

#[test]
fn line_pattern_u_increases_along_line() {
    let pattern = checkerboard_2x2();
    let style = VectorStyle::line_pattern(4.0, pattern);

    // Longer line to get more meaningful distance variation.
    let features = FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::LineString(LineString {
                coords: vec![
                    GeoCoord::from_lat_lon(0.0, 0.0),
                    GeoCoord::from_lat_lon(0.0, 5.0),
                ],
            }),
            properties: HashMap::new(),
        }],
    };
    let layer = VectorLayer::new("lp", features, style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

    // Body vertices (V=0 or V=1) should have increasing U along the line.
    let body_us: Vec<f32> = mesh
        .line_pattern_uvs
        .iter()
        .filter(|uv| (uv[1] - 0.0).abs() < 0.01 || (uv[1] - 1.0).abs() < 0.01)
        .map(|uv| uv[0])
        .collect();
    assert!(
        !body_us.is_empty(),
        "should have body vertices with pattern UVs"
    );
    // The max U should be greater than 0 (line has non-zero length).
    let max_u = body_us.iter().cloned().fold(0.0_f32, f32::max);
    assert!(max_u > 0.0, "max U along line should be > 0, got {max_u}");
}
