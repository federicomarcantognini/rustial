//! Hot-path benchmarks establishing performance regression baselines for the
//! operations that run every frame (or every tile) in Rustial.
//!
//! These benches cover the workloads identified as critical for the
//! "always 60 FPS" performance mandate:
//!
//! - Spatial predicates (`point_in_polygon`, `polygon_intersects_polygon`)
//! - Label placement (`polylabel`, `convex_hull`)
//! - MVT decode (`decode_mvt` over dense point/line/polygon payloads)
//! - Vector tessellation (`VectorLayer::tessellate` for fill/line/circle/symbol)
//! - Symbol collision placement (`SymbolPlacementEngine::place_candidates`)
//! - Tile selection (`visible_tiles_flat_view_capped_with_config`)
//! - Engine frame preparation (`MapState::update_with_dt` + `frame_output`)
//! - Geodesic measurement (`linestring_length`)
//! - Raster-particle flow pre-compute (`compute_raster_particle`,
//!   `FlowField::derived_max_speed`)
//! - Bounding-box and centroid computation (`geometry_bbox`,
//!   `geometry_centroid`)
//!
//! Run with:
//!
//! ```sh
//! cargo bench -p rustial-engine --bench hot_paths
//! ```

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use rustial_engine::{
    compute_raster_particle, convex_hull, line_label_metrics_cache_diagnostics, linestring_length,
    mvt, point_in_polygon, polygon_intersects_polygon, polylabel,
    reset_line_label_metrics_cache_diagnostics, validate_polygon,
    visible_tiles_flat_view_capped_with_config, CameraProjection, CircleStyleLayer, Feature,
    FeatureCollection, FlatTileSelectionConfig, FlatTileView, FlowField, GeoBounds, GeoCoord,
    Geometry, LineString, MapState, MapStyle, Point, Polygon, PropertyValue, QueryOptions,
    RasterParticleConfig, StyleDocument, StyleLayer, StyleSource, SymbolAnchor, SymbolCandidate,
    SymbolPlacement, SymbolPlacementEngine, TileData, TileId, TileResponse, TileSelectionConfig,
    TileSource, VectorLayer, VectorStyle, VectorTileData, VectorTileSource, WebMercator,
    WorldBounds,
};
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Build a circular polygon with `n` vertices centred at `(lat, lon)` and
/// radius `r_deg` degrees.
fn circle_polygon(lat: f64, lon: f64, r_deg: f64, n: usize) -> Polygon {
    let mut ring = Vec::with_capacity(n + 1);
    for i in 0..n {
        let theta = (i as f64) / (n as f64) * std::f64::consts::TAU;
        ring.push(GeoCoord::new(
            lat + r_deg * theta.sin(),
            lon + r_deg * theta.cos(),
            0.0,
        ));
    }
    // Close the ring explicitly for algorithms that expect it.
    ring.push(ring[0]);
    Polygon {
        exterior: ring,
        interiors: Vec::new(),
    }
}

/// Build a linestring of `n` points tracing a sinusoidal east-west path.
fn sinusoidal_line(n: usize) -> LineString {
    let coords = (0..n)
        .map(|i| {
            let t = i as f64 / (n - 1).max(1) as f64;
            let lon = -10.0 + 20.0 * t;
            let lat = 45.0 + 0.5 * (t * std::f64::consts::TAU * 4.0).sin();
            GeoCoord::new(lat, lon, 0.0)
        })
        .collect();
    LineString { coords }
}

/// Scattered point cloud of `n` points in a unit-degree bounding box.
fn scattered_points(n: usize) -> Vec<GeoCoord> {
    // Deterministic PRNG (xorshift64) so bench results are reproducible
    // without pulling in `rand`.
    let mut state: u64 = 0x1234_5678_9ABC_DEF0;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let x = (state as f64) / (u64::MAX as f64); // 0..1
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let y = (state as f64) / (u64::MAX as f64);
            GeoCoord::new(45.0 + y, -73.0 + x, 0.0)
        })
        .collect()
}

/// Build a synthetic flow field of size `w × h` with a divergent sine/cosine pattern.
fn flow_field(w: u32, h: u32) -> FlowField {
    let mut u_data = Vec::with_capacity((w * h) as usize);
    let mut v_data = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w as f32 * std::f32::consts::TAU;
            let fy = y as f32 / h as f32 * std::f32::consts::TAU;
            u_data.push(fx.sin() * 20.0);
            v_data.push(fy.cos() * 20.0);
        }
    }
    FlowField {
        width: w,
        height: h,
        u_data,
        v_data,
        bounds: GeoBounds::from_coords(-10.0, 40.0, 10.0, 60.0),
        max_speed: 0.0,
    }
}

fn feature(geometry: Geometry) -> Feature {
    Feature {
        geometry,
        properties: HashMap::new(),
    }
}

fn point_feature(lat: f64, lon: f64) -> Feature {
    feature(Geometry::Point(Point {
        coord: GeoCoord::from_lat_lon(lat, lon),
    }))
}

fn dense_points(n: usize) -> FeatureCollection {
    let features = (0..n)
        .map(|i| {
            let row = i / 64;
            let col = i % 64;
            let mut f = point_feature(40.0 + row as f64 * 0.001, -74.0 + col as f64 * 0.001);
            f.properties
                .insert("name".into(), PropertyValue::String(format!("poi-{i}")));
            f
        })
        .collect();
    FeatureCollection { features }
}

fn dense_lines(count: usize, vertices_per_line: usize) -> FeatureCollection {
    let features = (0..count)
        .map(|line| {
            let coords = (0..vertices_per_line)
                .map(|i| {
                    let t = i as f64 / (vertices_per_line - 1).max(1) as f64;
                    GeoCoord::from_lat_lon(
                        40.0 + line as f64 * 0.002 + 0.001 * (t * std::f64::consts::TAU).sin(),
                        -74.0 + 0.1 * t,
                    )
                })
                .collect();
            feature(Geometry::LineString(LineString { coords }))
        })
        .collect();
    FeatureCollection { features }
}

fn dense_named_lines(
    count: usize,
    vertices_per_line: usize,
    unique_labels: usize,
) -> FeatureCollection {
    let label_domain = unique_labels.max(1);
    let features = (0..count)
        .map(|line| {
            let coords = (0..vertices_per_line)
                .map(|i| {
                    let t = i as f64 / (vertices_per_line - 1).max(1) as f64;
                    GeoCoord::from_lat_lon(
                        40.0 + line as f64 * 0.0015 + 0.001 * (t * std::f64::consts::TAU).sin(),
                        -74.0 + 0.15 * t,
                    )
                })
                .collect();
            let mut f = feature(Geometry::LineString(LineString { coords }));
            // Keep labels in a bounded domain so the benchmark can quantify text-metric reuse.
            f.properties.insert(
                "name".to_string(),
                PropertyValue::String(format!("corridor-{}", line % label_domain)),
            );
            f
        })
        .collect();
    FeatureCollection { features }
}

fn dense_polygons(count: usize, vertices_per_polygon: usize) -> FeatureCollection {
    let features = (0..count)
        .map(|i| {
            let row = i / 16;
            let col = i % 16;
            let center_lat = 40.0 + row as f64 * 0.01;
            let center_lon = -74.0 + col as f64 * 0.01;
            feature(Geometry::Polygon(circle_polygon(
                center_lat,
                center_lon,
                0.003,
                vertices_per_polygon,
            )))
        })
        .collect();
    FeatureCollection { features }
}

fn encode_varint(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

fn encode_tag(field: u32, wire_type: u8, out: &mut Vec<u8>) {
    encode_varint(((field as u64) << 3) | wire_type as u64, out);
}

fn encode_varint_field(field: u32, value: u64, out: &mut Vec<u8>) {
    encode_tag(field, 0, out);
    encode_varint(value, out);
}

fn encode_len_field(field: u32, data: &[u8], out: &mut Vec<u8>) {
    encode_tag(field, 2, out);
    encode_varint(data.len() as u64, out);
    out.extend_from_slice(data);
}

fn zigzag(value: i32) -> u64 {
    ((value << 1) ^ (value >> 31)) as u32 as u64
}

fn encode_point_geometry(x: i32, y: i32) -> Vec<u8> {
    let mut geom = Vec::new();
    encode_varint((1 << 3) | 1, &mut geom); // MoveTo, count 1.
    encode_varint(zigzag(x), &mut geom);
    encode_varint(zigzag(y), &mut geom);
    geom
}

fn encode_line_geometry(points: &[(i32, i32)], close: bool) -> Vec<u8> {
    let mut geom = Vec::new();
    encode_varint((1 << 3) | 1, &mut geom); // MoveTo, count 1.
    let (mut last_x, mut last_y) = points[0];
    encode_varint(zigzag(last_x), &mut geom);
    encode_varint(zigzag(last_y), &mut geom);

    if points.len() > 1 {
        encode_varint(((points.len() as u64 - 1) << 3) | 2, &mut geom); // LineTo.
        for &(x, y) in &points[1..] {
            encode_varint(zigzag(x - last_x), &mut geom);
            encode_varint(zigzag(y - last_y), &mut geom);
            last_x = x;
            last_y = y;
        }
    }

    if close {
        encode_varint((1 << 3) | 7, &mut geom); // ClosePath, count 1.
    }
    geom
}

fn encode_mvt_feature(id: u64, geom_type: u64, geometry: &[u8]) -> Vec<u8> {
    let mut feature = Vec::new();
    encode_varint_field(1, id, &mut feature);
    encode_varint_field(3, geom_type, &mut feature);
    encode_len_field(4, geometry, &mut feature);
    feature
}

fn build_dense_mvt(feature_count: usize) -> Vec<u8> {
    let mut layer = Vec::new();
    encode_len_field(1, b"transport", &mut layer);

    for i in 0..feature_count {
        let feature = match i % 3 {
            0 => {
                let x = 128 + ((i * 37) % 3800) as i32;
                let y = 128 + ((i * 53) % 3800) as i32;
                encode_mvt_feature(i as u64, 1, &encode_point_geometry(x, y))
            }
            1 => {
                let x = 128 + ((i * 29) % 3200) as i32;
                let y = 128 + ((i * 31) % 3200) as i32;
                let points = [
                    (x, y),
                    (x + 180, y + 40),
                    (x + 300, y + 160),
                    (x + 420, y + 130),
                ];
                encode_mvt_feature(i as u64, 2, &encode_line_geometry(&points, false))
            }
            _ => {
                let x = 128 + ((i * 23) % 3200) as i32;
                let y = 128 + ((i * 19) % 3200) as i32;
                let points = [(x, y), (x + 96, y), (x + 96, y + 96), (x, y + 96), (x, y)];
                encode_mvt_feature(i as u64, 3, &encode_line_geometry(&points, true))
            }
        };
        encode_len_field(2, &feature, &mut layer);
    }

    encode_varint_field(5, 4096, &mut layer);
    encode_varint_field(15, 2, &mut layer);

    let mut tile = Vec::new();
    encode_len_field(3, &layer, &mut tile);
    tile
}

fn symbol_candidates(count: usize) -> Vec<SymbolCandidate> {
    (0..count)
        .map(|i| {
            let row = i / 100;
            let col = i % 100;
            SymbolCandidate {
                ui_bounds_px: None,
                id: format!("symbol-{i}"),
                layer_id: Some("labels".into()),
                source_id: Some("pois".into()),
                source_layer: Some("poi".into()),
                source_tile: Some(TileId::new(
                    12,
                    1205 + (col as u32 % 4),
                    1538 + (row as u32 % 4),
                )),
                feature_id: format!("feature-{i}"),
                feature_index: i,
                placement_group_id: format!("symbol-{i}"),
                placement: SymbolPlacement::Point,
                anchor: GeoCoord::from_lat_lon(
                    40.0 + row as f64 * 0.0008,
                    -74.0 + col as f64 * 0.0008,
                ),
                text: Some(format!("Place {i}")),
                icon_image: None,
                font_stack: "Noto Sans Regular".into(),
                cross_tile_id: String::new(),
                rotation_rad: 0.0,
                size_px: 12.0,
                padding_px: 2.0,
                allow_overlap: false,
                ignore_placement: false,
                sort_key: Some(i as f32),
                placement_z_index: None,
                placement_priority: None,
                radial_offset: None,
                variable_anchor_offsets: None,
                text_max_width: Some(10.0),
                text_line_height: Some(1.2),
                text_letter_spacing: None,
                icon_text_fit: rustial_engine::SymbolIconTextFit::None,
                icon_text_fit_padding: [0.0; 4],
                anchors: vec![
                    SymbolAnchor::Center,
                    SymbolAnchor::Top,
                    SymbolAnchor::Bottom,
                ],
                writing_mode: rustial_engine::SymbolWritingMode::Horizontal,
                offset_px: [0.0, 0.0],
                fill_color: [0.0, 0.0, 0.0, 1.0],
                halo_color: [1.0, 1.0, 1.0, 1.0],
                occluded_opacity: 0.0,
            }
        })
        .collect()
}

fn nyc_bounds() -> WorldBounds {
    let sw = WebMercator::project(&GeoCoord::from_lat_lon(40.45, -74.3));
    let ne = WebMercator::project(&GeoCoord::from_lat_lon(40.95, -73.65));
    WorldBounds::new(sw, ne)
}

fn slippy_tile_center(id: TileId) -> GeoCoord {
    let n = 2.0_f64.powi(id.zoom as i32);
    let lon = (id.x as f64 + 0.5) / n * 360.0 - 180.0;
    let y = std::f64::consts::PI * (1.0 - 2.0 * ((id.y as f64 + 0.5) / n));
    let lat = y.sinh().atan().to_degrees();
    GeoCoord::from_lat_lon(lat, lon)
}

#[derive(Debug)]
struct BenchStreamedVectorTileSource {
    per_tile_features: usize,
    pending: Mutex<VecDeque<TileId>>,
}

impl BenchStreamedVectorTileSource {
    fn new(per_tile_features: usize) -> Self {
        Self {
            per_tile_features,
            pending: Mutex::new(VecDeque::new()),
        }
    }

    fn tile_features(&self, id: TileId) -> FeatureCollection {
        let center = slippy_tile_center(id);
        let feature_count_side = (self.per_tile_features as f64).sqrt().ceil().max(1.0) as usize;
        let lat_step = 0.02 / feature_count_side as f64;
        let lon_step = 0.02 / feature_count_side as f64;
        let mut features = Vec::with_capacity(self.per_tile_features);
        for i in 0..self.per_tile_features {
            let row = i / feature_count_side;
            let col = i % feature_count_side;
            let lat = center.lat + (row as f64 - feature_count_side as f64 * 0.5) * lat_step;
            let lon = center.lon + (col as f64 - feature_count_side as f64 * 0.5) * lon_step;
            let mut properties = HashMap::new();
            properties.insert(
                "name".to_string(),
                PropertyValue::String(format!("poi-{i}")),
            );
            features.push(Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::from_lat_lon(lat, lon),
                }),
                properties,
            });
        }
        FeatureCollection { features }
    }
}

impl TileSource for BenchStreamedVectorTileSource {
    fn request(&self, id: TileId) {
        self.pending
            .lock()
            .expect("bench stream source mutex poisoned")
            .push_back(id);
    }

    fn poll(&self) -> Vec<(TileId, Result<TileResponse, rustial_engine::TileError>)> {
        let mut pending = self
            .pending
            .lock()
            .expect("bench stream source mutex poisoned");
        let mut completed = Vec::with_capacity(pending.len());
        while let Some(id) = pending.pop_front() {
            let mut layers = HashMap::new();
            layers.insert("poi".to_string(), self.tile_features(id));
            let data = TileData::Vector(VectorTileData::new(layers));
            completed.push((id, Ok(TileResponse::from_data(data))));
        }
        completed
    }
}

// ---------------------------------------------------------------------------
// point_in_polygon
// ---------------------------------------------------------------------------

fn bench_point_in_polygon(c: &mut Criterion) {
    let mut group = c.benchmark_group("point_in_polygon");
    for &n in &[8usize, 64, 512, 4096] {
        let poly = circle_polygon(45.0, -73.0, 1.0, n);
        let inside = GeoCoord::new(45.0, -73.0, 0.0);
        let outside = GeoCoord::new(30.0, -90.0, 0.0);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::new("inside", n), &n, |b, _| {
            b.iter(|| point_in_polygon(black_box(&inside), black_box(&poly)))
        });
        group.bench_with_input(BenchmarkId::new("outside", n), &n, |b, _| {
            b.iter(|| point_in_polygon(black_box(&outside), black_box(&poly)))
        });
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// polygon_intersects_polygon
// ---------------------------------------------------------------------------

fn bench_polygon_intersects(c: &mut Criterion) {
    let mut group = c.benchmark_group("polygon_intersects_polygon");
    for &n in &[16usize, 128, 1024] {
        let a = circle_polygon(45.0, -73.0, 1.0, n);
        let b_overlap = circle_polygon(45.0, -72.5, 1.0, n);
        let b_disjoint = circle_polygon(20.0, 20.0, 1.0, n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::new("overlap", n), &n, |bench, _| {
            bench.iter(|| polygon_intersects_polygon(black_box(&a), black_box(&b_overlap)))
        });
        group.bench_with_input(BenchmarkId::new("disjoint_bbox", n), &n, |bench, _| {
            bench.iter(|| polygon_intersects_polygon(black_box(&a), black_box(&b_disjoint)))
        });
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// convex_hull
// ---------------------------------------------------------------------------

fn bench_convex_hull(c: &mut Criterion) {
    let mut group = c.benchmark_group("convex_hull");
    for &n in &[64usize, 1024, 16_384] {
        let points = scattered_points(n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| convex_hull(black_box(&points)))
        });
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// polylabel (pole of inaccessibility)
// ---------------------------------------------------------------------------

fn bench_polylabel(c: &mut Criterion) {
    let mut group = c.benchmark_group("polylabel");
    for &n in &[32usize, 256, 2048] {
        let poly = circle_polygon(45.0, -73.0, 1.0, n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| polylabel(black_box(&poly), black_box(0.001)))
        });
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// linestring_length
// ---------------------------------------------------------------------------

fn bench_linestring_length(c: &mut Criterion) {
    let mut group = c.benchmark_group("linestring_length");
    for &n in &[64usize, 1024, 16_384] {
        let line = sinusoidal_line(n);
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| linestring_length(black_box(&line.coords)))
        });
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// Raster-particle pre-compute
// ---------------------------------------------------------------------------

fn bench_raster_particle_compute(c: &mut Criterion) {
    let mut group = c.benchmark_group("compute_raster_particle");
    for &(w, h) in &[(32u32, 32u32), (256, 256), (1024, 1024)] {
        let field = flow_field(w, h);
        let cfg = RasterParticleConfig::default();
        let id = format!("{}x{}", w, h);
        group.throughput(Throughput::Elements((w * h) as u64));
        group.bench_with_input(BenchmarkId::from_parameter(id), &w, |b, _| {
            b.iter(|| compute_raster_particle(black_box(&cfg), black_box(Some(&field))))
        });
    }
    group.finish();
}

fn bench_flow_derived_max_speed(c: &mut Criterion) {
    let mut group = c.benchmark_group("FlowField::derived_max_speed");
    for &(w, h) in &[(32u32, 32u32), (256, 256), (1024, 1024)] {
        let field = flow_field(w, h);
        let id = format!("{}x{}", w, h);
        group.throughput(Throughput::Elements((w * h) as u64));
        group.bench_with_input(BenchmarkId::from_parameter(id), &w, |b, _| {
            b.iter(|| black_box(&field).derived_max_speed())
        });
    }
    group.finish();
}

fn bench_mvt_decode(c: &mut Criterion) {
    let mut group = c.benchmark_group("mvt_decode");
    let tile = TileId::new(14, 4823, 6160);
    let options = mvt::MvtDecodeOptions::default();
    for &feature_count in &[128usize, 1024, 4096] {
        let bytes = build_dense_mvt(feature_count);
        group.throughput(Throughput::Elements(feature_count as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(feature_count),
            &bytes,
            |b, bytes| {
                b.iter(|| mvt::decode_mvt(black_box(bytes), black_box(&tile), black_box(&options)))
            },
        );
    }
    group.finish();
}

fn bench_vector_tessellation(c: &mut Criterion) {
    let mut group = c.benchmark_group("vector_tessellation");

    let fills = VectorLayer::new(
        "building-fill",
        dense_polygons(256, 12),
        VectorStyle::fill([0.3, 0.4, 0.5, 1.0], [0.0, 0.0, 0.0, 1.0], 1.0),
    );
    group.throughput(Throughput::Elements(fills.feature_count() as u64));
    group.bench_function("fill_256x12", |b| {
        b.iter(|| fills.tessellate(black_box(CameraProjection::WebMercator), black_box(1.0)))
    });

    let lines = VectorLayer::new(
        "roads",
        dense_lines(512, 24),
        VectorStyle::line([0.8, 0.2, 0.1, 1.0], 4.0),
    );
    group.throughput(Throughput::Elements(lines.feature_count() as u64));
    group.bench_function("line_512x24", |b| {
        b.iter(|| lines.tessellate(black_box(CameraProjection::WebMercator), black_box(1.0)))
    });

    let circles = VectorLayer::new(
        "pois",
        dense_points(4096),
        VectorStyle::circle([0.1, 0.8, 0.2, 1.0], 8.0, [0.0, 0.0, 0.0, 1.0], 1.0),
    );
    group.throughput(Throughput::Elements(circles.feature_count() as u64));
    group.bench_function("circle_4096", |b| {
        b.iter(|| circles.tessellate(black_box(CameraProjection::WebMercator), black_box(1.0)))
    });

    let mut symbol_style = VectorStyle::symbol([0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0], 12.0);
    symbol_style.symbol_text_field = Some("name".into());
    let symbols = VectorLayer::new("labels", dense_points(2048), symbol_style);
    group.throughput(Throughput::Elements(symbols.feature_count() as u64));
    group.bench_function("symbol_candidates_2048", |b| {
        b.iter(|| symbols.tessellate(black_box(CameraProjection::WebMercator), black_box(1.0)))
    });

    group.finish();
}

fn bench_geometry_validation(c: &mut Criterion) {
    let mut group = c.benchmark_group("geometry_validation");
    for &vertices in &[64usize, 512, 4096] {
        let polygon = circle_polygon(45.0, -73.0, 1.0, vertices);
        group.throughput(Throughput::Elements(vertices as u64));
        group.bench_with_input(
            BenchmarkId::new("validate_polygon", vertices),
            &vertices,
            |b, _| b.iter(|| validate_polygon(black_box(&polygon))),
        );
    }
    group.finish();
}

fn bench_line_label_metrics_cache(c: &mut Criterion) {
    let mut group = c.benchmark_group("line_label_metrics_cache");
    let line_count = 4096usize;
    let vertices_per_line = 24usize;
    let mut style = VectorStyle::symbol([0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0], 13.0);
    style.symbol_text_field = Some("name".into());
    style.symbol_placement = SymbolPlacement::Line;
    style.symbol_spacing = 30.0;

    for &unique_labels in &[64usize, line_count] {
        let layer = VectorLayer::new(
            "line-labels",
            dense_named_lines(line_count, vertices_per_line, unique_labels),
            style.clone(),
        );
        // Prime the cache and report observed hit-rate for repeated layout.
        reset_line_label_metrics_cache_diagnostics();
        let _ = layer.tessellate(CameraProjection::WebMercator, 1.0);
        reset_line_label_metrics_cache_diagnostics();
        for _ in 0..8 {
            let _ = layer.tessellate(CameraProjection::WebMercator, 1.0);
        }
        let diag = line_label_metrics_cache_diagnostics();
        let lookups = diag.hits + diag.misses;
        let measured_hit_ratio = if lookups == 0 {
            0.0
        } else {
            diag.hits as f64 / lookups as f64
        };
        eprintln!(
            "[bench line_label_metrics_cache] lines={} unique_labels={} measured_cache_hits={} measured_cache_misses={} measured_cache_hit_ratio={:.3} cache_resident_entries={} cache_insertions={} cache_evictions={}",
            line_count,
            unique_labels,
            diag.hits,
            diag.misses,
            measured_hit_ratio,
            diag.resident_entries,
            diag.inserts,
            diag.evictions
        );
        group.throughput(Throughput::Elements(layer.feature_count() as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("unique_labels_{unique_labels}")),
            &layer,
            |b, layer| {
                b.iter(|| {
                    layer.tessellate(black_box(CameraProjection::WebMercator), black_box(1.0))
                })
            },
        );
    }
    group.finish();
}

fn build_streamed_query_state(per_tile_features: usize) -> MapState {
    let mut circle = CircleStyleLayer::new("poi-circles", "streamed");
    circle.source_layer = Some("poi".to_string());
    let mut style_document = StyleDocument::new();
    style_document
        .add_source(
            "streamed",
            StyleSource::VectorTile(
                VectorTileSource::streamed(move || {
                    Box::new(BenchStreamedVectorTileSource::new(per_tile_features))
                })
                .with_selection(TileSelectionConfig {
                    visible_tile_budget: 32,
                    ..TileSelectionConfig::default()
                }),
            ),
        )
        .expect("bench style source should be valid");
    style_document
        .add_layer(StyleLayer::Circle(circle))
        .expect("bench style layer should be valid");

    let mut state = MapState::new();
    state.set_viewport(1600, 900);
    state.set_camera_target(GeoCoord::from_lat_lon(40.72, -73.98));
    state.set_camera_distance(140_000.0);
    state
        .set_style(MapStyle::from_document(style_document))
        .expect("bench style should be accepted");
    for _ in 0..4 {
        state.update();
    }
    state
}

fn bench_streamed_query_index_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("streamed_query_index_scaling");
    let sparse_box = (760.0, 410.0, 840.0, 490.0);
    let broad_box = (120.0, 120.0, 1480.0, 780.0);
    for &per_tile_features in &[512usize, 2048] {
        let mut state = build_streamed_query_state(per_tile_features);
        let opts = QueryOptions {
            layers: vec!["poi-circles".to_string()],
            ..QueryOptions::new()
        };
        // Update once before the query-only benchmark so timing reflects query
        // execution rather than streamed-payload assembly.
        state.update();
        let sparse_results = state.query_rendered_features_in_box(
            sparse_box.0,
            sparse_box.1,
            sparse_box.2,
            sparse_box.3,
            opts.clone(),
        );
        let broad_results = state.query_rendered_features_in_box(
            broad_box.0,
            broad_box.1,
            broad_box.2,
            broad_box.3,
            opts.clone(),
        );
        let total_visible = state.query_source_features("streamed", Some("poi")).len();
        eprintln!(
            "[bench streamed_query_index_scaling] total_visible_features={} sparse_query_results={} broad_query_results={} sparse_selectivity={:.3} broad_selectivity={:.3}",
            total_visible,
            sparse_results.len(),
            broad_results.len(),
            sparse_results.len() as f64 / total_visible.max(1) as f64,
            broad_results.len() as f64 / total_visible.max(1) as f64
        );
        group.throughput(Throughput::Elements(total_visible as u64));
        group.bench_with_input(
            BenchmarkId::new("update_only", per_tile_features),
            &per_tile_features,
            |b, _| b.iter(|| state.update()),
        );
        group.bench_with_input(
            BenchmarkId::new("query_only_sparse", per_tile_features),
            &per_tile_features,
            |b, _| {
                b.iter(|| {
                    black_box(state.query_rendered_features_in_box(
                        sparse_box.0,
                        sparse_box.1,
                        sparse_box.2,
                        sparse_box.3,
                        opts.clone(),
                    ))
                })
            },
        );
        group.bench_with_input(
            BenchmarkId::new("query_only_broad", per_tile_features),
            &per_tile_features,
            |b, _| {
                b.iter(|| {
                    black_box(state.query_rendered_features_in_box(
                        broad_box.0,
                        broad_box.1,
                        broad_box.2,
                        broad_box.3,
                        opts.clone(),
                    ))
                })
            },
        );
    }
    group.finish();
}

fn bench_symbol_placement(c: &mut Criterion) {
    let mut group = c.benchmark_group("symbol_placement");
    for &count in &[512usize, 2048, 10_000] {
        let candidates = symbol_candidates(count);
        group.throughput(Throughput::Elements(count as u64));
        group.bench_with_input(
            BenchmarkId::from_parameter(count),
            &candidates,
            |b, candidates| {
                b.iter_batched(
                    SymbolPlacementEngine::new,
                    |mut engine| {
                        engine.place_candidates(
                            black_box(candidates),
                            black_box(CameraProjection::WebMercator),
                            black_box(2.0),
                            black_box(1.0 / 60.0),
                            black_box(None),
                        )
                    },
                    criterion::BatchSize::SmallInput,
                )
            },
        );
    }
    group.finish();
}

fn bench_tile_selection(c: &mut Criterion) {
    let mut group = c.benchmark_group("tile_selection");
    let bounds = nyc_bounds();
    let view = FlatTileView::new(
        WebMercator::project(&GeoCoord::from_lat_lon(40.72, -73.98)),
        250_000.0,
        1.05,
        0.55,
        45.0_f64.to_radians(),
        1920,
        1080,
    );
    let config = FlatTileSelectionConfig {
        footprint_min_tiles: 1,
        footprint_edge_steps: 32,
        ..FlatTileSelectionConfig::default()
    };
    for &zoom in &[10u8, 12, 14] {
        group.bench_with_input(
            BenchmarkId::new("pitched_flat_capped", zoom),
            &zoom,
            |b, zoom| {
                b.iter(|| {
                    let (tiles, _) = visible_tiles_flat_view_capped_with_config(
                        black_box(&bounds),
                        black_box(*zoom),
                        black_box(&view),
                        black_box(&config),
                        black_box(512),
                    );
                    tiles
                })
            },
        );
    }
    group.finish();
}

fn bench_engine_frame_preparation(c: &mut Criterion) {
    let mut state = MapState::new();
    state.push_layer(Box::new(VectorLayer::new(
        "frame-lines",
        dense_lines(256, 16),
        VectorStyle::line([0.7, 0.1, 0.1, 1.0], 3.0),
    )));
    state.push_layer(Box::new(VectorLayer::new(
        "frame-points",
        dense_points(1024),
        VectorStyle::circle([0.1, 0.4, 0.9, 1.0], 6.0, [0.0, 0.0, 0.0, 1.0], 1.0),
    )));
    state.set_viewport(1280, 720);
    state.jump_to(
        GeoCoord::from_lat_lon(40.72, -73.98),
        250_000.0,
        Some(0.8),
        Some(0.2),
    );

    c.bench_function("engine_frame_preparation/update_frame_output", |b| {
        b.iter(|| {
            state.update_with_dt(black_box(1.0 / 60.0));
            black_box(state.frame_output())
        })
    });
}

criterion_group!(
    benches,
    bench_point_in_polygon,
    bench_polygon_intersects,
    bench_convex_hull,
    bench_polylabel,
    bench_linestring_length,
    bench_raster_particle_compute,
    bench_flow_derived_max_speed,
    bench_mvt_decode,
    bench_vector_tessellation,
    bench_geometry_validation,
    bench_line_label_metrics_cache,
    bench_streamed_query_index_scaling,
    bench_symbol_placement,
    bench_tile_selection,
    bench_engine_frame_preparation,
);
criterion_main!(benches);
