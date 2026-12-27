use super::*;

// =====================================================================
// Construction and queries
// =====================================================================

#[test]
fn new_layer_defaults() {
    let layer = make_layer(Geometry::Point(origin_point()));
    assert_eq!(layer.name(), "test");
    assert!(layer.visible());
    assert!((layer.opacity() - 1.0).abs() < f32::EPSILON);
    assert_eq!(layer.feature_count(), 1);
    assert_eq!(layer.total_coords(), 1);
}

#[test]
fn layer_trait_visibility() {
    let mut layer = make_layer(Geometry::Point(origin_point()));
    layer.set_visible(false);
    assert!(!layer.visible());
    layer.set_visible(true);
    assert!(layer.visible());
}

#[test]
fn layer_trait_opacity_clamped() {
    let mut layer = make_layer(Geometry::Point(origin_point()));
    layer.set_opacity(1.5);
    assert!((layer.opacity() - 1.0).abs() < f32::EPSILON);
    layer.set_opacity(-0.5);
    assert!((layer.opacity() - 0.0).abs() < f32::EPSILON);
}

#[test]
fn debug_impl() {
    let layer = make_layer(Geometry::Point(origin_point()));
    let dbg = format!("{layer:?}");
    assert!(dbg.contains("VectorLayer"));
    assert!(dbg.contains("test"));
}

// =====================================================================
// Tessellation: Polygon
// =====================================================================

#[test]
fn tessellate_polygon() {
    let layer = make_layer(Geometry::Polygon(square_polygon()));
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert_eq!(mesh.vertex_count(), 12);
    assert_eq!(mesh.index_count(), 24); // fill + stroked outline
    assert_eq!(mesh.triangle_count(), 8);
    assert_eq!(mesh.colors.len(), 12);
    assert!(!mesh.is_empty());
}

// =====================================================================
// Tessellation: LineString
// =====================================================================

#[test]
fn tessellate_linestring() {
    let layer = make_layer(Geometry::LineString(two_point_line()));
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert_eq!(mesh.vertex_count(), 4); // Ribbon quad
    assert_eq!(mesh.index_count(), 6);
}

// =====================================================================
// Tessellation: Point
// =====================================================================

#[test]
fn tessellate_point() {
    let layer = make_layer(Geometry::Point(origin_point()));
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert_eq!(mesh.vertex_count(), 4); // Quad
    assert_eq!(mesh.index_count(), 6); // 2 triangles
                                       // Fill colour should be used for points.
    assert_eq!(mesh.colors[0], VectorStyle::default().fill_color);
}

// =====================================================================
// Tessellation: Multi* types
// =====================================================================

#[test]
fn tessellate_multi_point() {
    let mp = Geometry::MultiPoint(MultiPoint {
        points: vec![origin_point(), origin_point()],
    });
    let layer = make_layer(mp);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    // Two points = 2 quads = 8 vertices, 12 indices.
    assert_eq!(mesh.vertex_count(), 8);
    assert_eq!(mesh.index_count(), 12);
}

#[test]
fn tessellate_multi_linestring() {
    let mls = Geometry::MultiLineString(MultiLineString {
        lines: vec![two_point_line(), two_point_line()],
    });
    let layer = make_layer(mls);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert_eq!(mesh.vertex_count(), 8); // 2 ribbons x 4 verts
    assert_eq!(mesh.index_count(), 12);
}

#[test]
fn tessellate_multi_polygon() {
    let mpoly = Geometry::MultiPolygon(MultiPolygon {
        polygons: vec![square_polygon(), square_polygon()],
    });
    let layer = make_layer(mpoly);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert_eq!(mesh.vertex_count(), 24); // 2 polygons, each fill + outline
    assert_eq!(mesh.index_count(), 48);
}

#[test]
fn tessellate_geometry_collection() {
    let gc = Geometry::GeometryCollection(vec![
        Geometry::Point(origin_point()),
        Geometry::Polygon(square_polygon()),
    ]);
    let layer = make_layer(gc);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    // Point: 4 verts + 6 indices, polygon: fill + stroked outline.
    assert_eq!(mesh.vertex_count(), 16);
    assert_eq!(mesh.index_count(), 30);
}

// =====================================================================
// Tessellation: empty / degenerate
// =====================================================================

#[test]
fn tessellate_empty_collection() {
    let features = FeatureCollection { features: vec![] };
    let layer = VectorLayer::new("empty", features, VectorStyle::default());
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert!(mesh.is_empty());
    assert_eq!(mesh.vertex_count(), 0);
}

// =====================================================================
// VectorMeshData helpers
// =====================================================================

#[test]
fn mesh_data_merge() {
    let mut a = VectorMeshData {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        colors: vec![[1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]],
        indices: vec![0, 1, 0],
        ..Default::default()
    };
    let b = VectorMeshData {
        positions: vec![[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        colors: vec![[0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]],
        indices: vec![0, 1, 0],
        ..Default::default()
    };
    a.merge(&b);
    assert_eq!(a.vertex_count(), 4);
    assert_eq!(a.index_count(), 6);
    // Merged indices should be offset by base=2.
    assert_eq!(a.indices, vec![0, 1, 0, 2, 3, 2]);
}

#[test]
fn mesh_data_clear() {
    let mut mesh = VectorMeshData {
        positions: vec![[0.0, 0.0, 0.0]],
        colors: vec![[1.0, 0.0, 0.0, 1.0]],
        indices: vec![0],
        ..Default::default()
    };
    mesh.clear();
    assert!(mesh.is_empty());
    assert_eq!(mesh.vertex_count(), 0);
}

#[test]
fn tessellate_sets_non_zero_cache_fingerprint() {
    let layer = make_layer(Geometry::Polygon(square_polygon()));
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert_ne!(mesh.cache_fingerprint, 0);
}

#[test]
fn cache_fingerprint_changes_when_same_size_content_changes() {
    let mut mesh = VectorMeshData {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        colors: vec![[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]],
        indices: vec![0, 1, 0],
        ..Default::default()
    };
    mesh.refresh_cache_fingerprint();
    let before = mesh.cache_fingerprint;

    // Keep lengths unchanged to guard stale-cache scenarios that only
    // modify payload values.
    mesh.positions[0][0] = 2.0;
    mesh.refresh_cache_fingerprint();

    assert_ne!(before, mesh.cache_fingerprint);
}

#[test]
fn tessellate_circle_mode() {
    let style = VectorStyle {
        render_mode: VectorRenderMode::Circle,
        ..VectorStyle::default()
    };
    let layer = make_layer(Geometry::Point(origin_point()));
    let layer = VectorLayer::new("circle", layer.features, style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert!(mesh.vertex_count() > 8);
    assert!(mesh.index_count() >= DEFAULT_CIRCLE_SEGMENTS * 3);
}

#[test]
fn tessellate_heatmap_mode_has_faded_edges() {
    let mut style = VectorStyle::heatmap([1.0, 0.0, 0.0, 0.5], 24.0, 1.0);
    style.render_mode = VectorRenderMode::Heatmap;
    let layer = make_layer(Geometry::Point(origin_point()));
    let layer = VectorLayer::new("heatmap", layer.features, style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert_eq!(mesh.colors.first().map(|c| c[3]), Some(0.5));
    assert_eq!(mesh.colors.last().map(|c| c[3]), Some(0.0));
}

#[test]
fn tessellate_fill_extrusion_mode_produces_vertical_geometry() {
    let style = VectorStyle::fill_extrusion([0.5, 0.5, 0.8, 1.0], 0.0, 50.0);
    let layer = make_layer(Geometry::Polygon(square_polygon()));
    let layer = VectorLayer::new("extrusion", layer.features, style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    let min_z = mesh
        .positions
        .iter()
        .map(|p| p[2])
        .fold(f64::INFINITY, f64::min);
    let max_z = mesh
        .positions
        .iter()
        .map(|p| p[2])
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(max_z > min_z);
}

#[test]
fn fill_extrusion_tessellation_produces_normals() {
    let style = VectorStyle::fill_extrusion([0.5, 0.5, 0.8, 1.0], 0.0, 50.0);
    let layer = make_layer(Geometry::Polygon(square_polygon()));
    let layer = VectorLayer::new("extrusion", layer.features, style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

    assert!(mesh.has_normals());
    assert_eq!(mesh.normals.len(), mesh.positions.len());
    assert_eq!(mesh.render_mode, VectorRenderMode::FillExtrusion);
}

#[test]
fn fill_extrusion_top_normals_point_up() {
    let style = VectorStyle::fill_extrusion([1.0, 0.0, 0.0, 1.0], 0.0, 100.0);
    let layer = make_layer(Geometry::Polygon(square_polygon()));
    let layer = VectorLayer::new("extrusion", layer.features, style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

    // The top surface vertices are the first `ring.len()` vertices.
    // Their normals should all point straight up: [0, 0, 1].
    let ring_len = 4; // square has 4 unique vertices
    for i in 0..ring_len {
        let n = mesh.normals[i];
        assert!(
            (n[0]).abs() < 1e-6,
            "top normal x should be 0, got {}",
            n[0]
        );
        assert!(
            (n[1]).abs() < 1e-6,
            "top normal y should be 0, got {}",
            n[1]
        );
        assert!(
            (n[2] - 1.0).abs() < 1e-6,
            "top normal z should be 1, got {}",
            n[2]
        );
    }
}

#[test]
fn fill_extrusion_side_normals_are_horizontal() {
    let style = VectorStyle::fill_extrusion([1.0, 0.0, 0.0, 1.0], 0.0, 100.0);
    let layer = make_layer(Geometry::Polygon(square_polygon()));
    let layer = VectorLayer::new("extrusion", layer.features, style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

    // Side faces start after the top ring vertices.
    let ring_len = 4;
    for i in ring_len..mesh.normals.len() {
        let n = mesh.normals[i];
        // Side normals have Z = 0 (horizontal).
        assert!(
            (n[2]).abs() < 1e-6,
            "side normal z should be 0, got {} at vertex {}",
            n[2],
            i
        );
        // And should be unit length in XY.
        let len = (n[0] * n[0] + n[1] * n[1]).sqrt();
        assert!(
            (len - 1.0).abs() < 0.01,
            "side normal length should be ~1, got {} at vertex {}",
            len,
            i
        );
    }
}

#[test]
fn flat_fill_tessellation_has_no_normals() {
    let style = VectorStyle {
        render_mode: VectorRenderMode::Fill,
        fill_color: [0.0, 1.0, 0.0, 1.0],
        ..VectorStyle::default()
    };
    let layer = make_layer(Geometry::Polygon(square_polygon()));
    let layer = VectorLayer::new("fill", layer.features, style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

    assert!(!mesh.has_normals());
    assert!(mesh.normals.is_empty());
    assert_eq!(mesh.render_mode, VectorRenderMode::Fill);
}

#[test]
fn tessellate_symbol_mode_stacks_halo_and_fill() {
    let style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    let layer = make_layer(Geometry::Point(origin_point()));
    let layer = VectorLayer::new("symbol", layer.features, style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert_eq!(mesh.vertex_count(), 8);
    assert_eq!(mesh.index_count(), 12);
}

#[test]
fn tessellate_equirectangular_changes_xy_positions() {
    let layer = make_layer(Geometry::Polygon(square_polygon()));
    let merc = layer.tessellate(CameraProjection::WebMercator, 1.0);
    let eq = layer.tessellate(CameraProjection::Equirectangular, 1.0);

    assert_eq!(merc.positions.len(), eq.positions.len());
    assert!(merc
        .positions
        .iter()
        .zip(eq.positions.iter())
        .any(|(a, b)| (a[0] - b[0]).abs() > 1.0 || (a[1] - b[1]).abs() > 1.0));
}

#[test]
fn heatmap_tessellation_populates_heatmap_points() {
    let gc = |lat: f64, lon: f64| rustial_math::GeoCoord::from_lat_lon(lat, lon);
    let features = FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::Point(Point {
                coord: gc(0.0, 0.0),
            }),
            properties: HashMap::new(),
        }],
    };
    let style = VectorStyle::heatmap([1.0, 0.0, 0.0, 1.0], 20.0, 1.0);
    let layer = VectorLayer::new("hm", features, style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert!(
        !mesh.heatmap_points.is_empty(),
        "heatmap tessellation should populate heatmap_points"
    );
    let pt = &mesh.heatmap_points[0];
    assert!(pt[3] > 0.0, "heatmap radius should be positive: {}", pt[3]);
}

#[test]
fn circle_tessellation_populates_circle_instances() {
    let gc = |lat: f64, lon: f64| rustial_math::GeoCoord::from_lat_lon(lat, lon);
    let features = FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::Point(Point {
                coord: gc(0.0, 0.0),
            }),
            properties: HashMap::new(),
        }],
    };
    let style = VectorStyle::circle([0.0, 1.0, 0.0, 1.0], 10.0, [0.0, 0.0, 0.0, 1.0], 2.0);
    let layer = VectorLayer::new("cc", features, style);
    let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
    assert!(
        !mesh.circle_instances.is_empty(),
        "circle tessellation should populate circle_instances"
    );
    assert!(
        mesh.circle_instances[0].radius > 0.0,
        "circle radius should be positive"
    );
}

#[test]
fn vector_render_mode_draped_variants() {
    assert!(VectorRenderMode::Fill.is_draped());
    assert!(VectorRenderMode::Line.is_draped());
    assert!(VectorRenderMode::Generic.is_draped());
}

#[test]
fn vector_render_mode_non_draped_variants() {
    assert!(!VectorRenderMode::Circle.is_draped());
    assert!(!VectorRenderMode::Heatmap.is_draped());
    assert!(!VectorRenderMode::FillExtrusion.is_draped());
    assert!(!VectorRenderMode::Symbol.is_draped());
}
