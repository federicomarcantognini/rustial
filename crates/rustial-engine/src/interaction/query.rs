//! Interaction and query API primitives.
//!
//! This module provides a small engine-owned query surface for source-feature
//! lookup, rendered-feature picking, and feature-state storage keyed by style
//! sources / feature ids.

use crate::geometry::{Feature, Geometry, PropertyValue};
use rustial_math::{GeoCoord, TileId};
use std::collections::HashMap;

/// Mutable per-feature state payload.
pub type FeatureState = HashMap<String, PropertyValue>;

/// Feature-state lookup key. Source-provided feature ids are required for
/// identifiers that must survive data reordering or reloads.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FeatureStateId {
    /// Style source id owning the feature.
    pub source_id: String,
    /// Stable feature id within that source.
    pub feature_id: String,
}

impl FeatureStateId {
    /// Create a new feature-state id.
    pub fn new(source_id: impl Into<String>, feature_id: impl Into<String>) -> Self {
        Self {
            source_id: source_id.into(),
            feature_id: feature_id.into(),
        }
    }
}

/// Query filtering options.
#[derive(Debug, Clone, Default)]
pub struct QueryOptions {
    /// Restrict results to specific style layer ids / runtime layer names.
    pub layers: Vec<String>,
    /// Restrict results to specific source ids.
    pub sources: Vec<String>,
    /// Hit tolerance in meters for point/line picking.
    pub tolerance_meters: f64,
    /// Whether placed-symbol collision boxes participate in rendered queries.
    pub include_symbols: bool,
}

impl QueryOptions {
    /// Create default query options.
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
            sources: Vec::new(),
            tolerance_meters: 16.0,
            include_symbols: true,
        }
    }
}

/// A feature returned by source or rendered query APIs.
#[derive(Debug, Clone)]
pub struct QueriedFeature {
    /// Style layer id or runtime layer name that produced the feature.
    pub layer_id: Option<String>,
    /// Style source id, when known.
    pub source_id: Option<String>,
    /// Style source-layer id, when known.
    pub source_layer: Option<String>,
    /// Tile that supplied the feature, when known.
    pub source_tile: Option<TileId>,
    /// Feature id. Generated ids for features without an intrinsic id are
    /// local to their current collection order.
    pub feature_id: String,
    /// Source-local feature index.
    pub feature_index: usize,
    /// Feature geometry.
    pub geometry: Geometry,
    /// Feature properties.
    pub properties: HashMap<String, PropertyValue>,
    /// Mutable feature-state snapshot.
    pub state: FeatureState,
    /// Distance from the query position in meters.
    pub distance_meters: f64,
    /// Whether the hit came from the rendered symbol representation.
    pub from_symbol: bool,
}

/// Derive a feature id from an intrinsic id or from its collection position
/// and content.
///
/// Intrinsic `id` / `feature_id` properties are stable across reordering. The
/// fallback is unique for repeated identical records in one collection, but
/// changes when records are reordered. Applications that persist feature
/// state should provide intrinsic ids.
pub fn feature_id_for_feature(feature: &Feature, feature_index: usize) -> String {
    intrinsic_feature_id(feature).unwrap_or_else(|| {
        format!(
            "feature:v2:{feature_index:016x}:{:016x}",
            stable_feature_fingerprint(feature)
        )
    })
}

/// Content-only id used by streamed tiles to deduplicate a feature copied into
/// adjacent tile payloads. Local datasets use the collection-index form above
/// so identical but distinct records retain separate identities.
pub(crate) fn streamed_feature_content_id(feature: &Feature) -> String {
    intrinsic_feature_id(feature)
        .unwrap_or_else(|| format!("feature:v1:{:016x}", stable_feature_fingerprint(feature)))
}

/// Return the feature's intrinsic id (`id` or `feature_id` property) when one
/// is present and coercible to a string, otherwise `None`.
///
/// Callers that need a globally unique id for features without an intrinsic id
/// (such as the streamed vector tile cache, where a bare per-tile index would
/// collide across tiles) use this to detect the no-intrinsic-id case and
/// supply their own unambiguous fallback.
pub(crate) fn intrinsic_feature_id(feature: &Feature) -> Option<String> {
    if let Some(value) = feature.property("$id") {
        return property_value_as_feature_id(value);
    }
    if let Some(value) = feature.property("id") {
        return property_value_as_feature_id(value);
    }
    if let Some(value) = feature.property("feature_id") {
        return property_value_as_feature_id(value);
    }
    None
}

/// Versioned FNV-1a fingerprint for fallback feature IDs.
///
/// The format is intentionally written from explicit bytes; it does not use
/// `std::hash::Hash` or `DefaultHasher`, whose implementations are not a stable
/// cross-Rust-version contract. The 64-bit value is non-unique; collisions
/// remain possible and intrinsic IDs continue to take precedence.
fn stable_feature_fingerprint(feature: &Feature) -> u64 {
    let mut hasher = StableFeatureHasher::new();
    hasher.write_u8(1); // Schema version: geometry/property layout v1.
    hash_geometry(&feature.geometry, &mut hasher);
    let mut property_keys: Vec<&str> = feature.properties.keys().map(String::as_str).collect();
    property_keys.sort_unstable();
    hasher.write_u64(property_keys.len() as u64);
    for key in property_keys {
        hasher.write_u64(key.len() as u64);
        hasher.write_bytes(key.as_bytes());
        if let Some(value) = feature.properties.get(key) {
            hash_property_value(value, &mut hasher);
        }
    }
    hasher.finish()
}

struct StableFeatureHasher(u64);

impl StableFeatureHasher {
    fn new() -> Self {
        // Standard FNV-1a 64 offset basis.
        Self(0xcbf29ce484222325)
    }

    fn write_u8(&mut self, value: u8) {
        self.write_bytes(&[value]);
    }

    fn write_u64(&mut self, value: u64) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

fn hash_geometry(geometry: &Geometry, hasher: &mut StableFeatureHasher) {
    match geometry {
        Geometry::Point(point) => {
            hasher.write_u8(0);
            hash_coord(&point.coord, hasher);
        }
        Geometry::LineString(line) => {
            hasher.write_u8(1);
            hash_coords(&line.coords, hasher);
        }
        Geometry::Polygon(polygon) => {
            hasher.write_u8(2);
            hash_coords(&polygon.exterior, hasher);
            hasher.write_u64(polygon.interiors.len() as u64);
            for ring in &polygon.interiors {
                hash_coords(ring, hasher);
            }
        }
        Geometry::MultiPoint(points) => {
            hasher.write_u8(3);
            hasher.write_u64(points.points.len() as u64);
            for point in &points.points {
                hash_coord(&point.coord, hasher);
            }
        }
        Geometry::MultiLineString(lines) => {
            hasher.write_u8(4);
            hasher.write_u64(lines.lines.len() as u64);
            for line in &lines.lines {
                hash_coords(&line.coords, hasher);
            }
        }
        Geometry::MultiPolygon(polygons) => {
            hasher.write_u8(5);
            hasher.write_u64(polygons.polygons.len() as u64);
            for polygon in &polygons.polygons {
                hash_coords(&polygon.exterior, hasher);
                hasher.write_u64(polygon.interiors.len() as u64);
                for ring in &polygon.interiors {
                    hash_coords(ring, hasher);
                }
            }
        }
        Geometry::GeometryCollection(geometries) => {
            hasher.write_u8(6);
            hasher.write_u64(geometries.len() as u64);
            for geometry in geometries {
                hash_geometry(geometry, hasher);
            }
        }
    }
}

fn hash_coords(coords: &[GeoCoord], hasher: &mut StableFeatureHasher) {
    // Length prefixes keep adjacent fields unambiguous without Rust-specific
    // `Hash` implementations.
    hasher.write_u64(coords.len() as u64);
    for coord in coords {
        hash_coord(coord, hasher);
    }
}

fn hash_coord(coord: &GeoCoord, hasher: &mut StableFeatureHasher) {
    hasher.write_u64(coord.lat.to_bits());
    hasher.write_u64(coord.lon.to_bits());
    hasher.write_u64(coord.alt.to_bits());
}

fn hash_property_value(value: &PropertyValue, hasher: &mut StableFeatureHasher) {
    match value {
        PropertyValue::Null => hasher.write_u8(0),
        PropertyValue::Bool(value) => {
            hasher.write_u8(1);
            hasher.write_u8(u8::from(*value));
        }
        PropertyValue::Number(value) => {
            hasher.write_u8(2);
            hasher.write_u64(value.to_bits());
        }
        PropertyValue::String(value) => {
            hasher.write_u8(3);
            hasher.write_u64(value.len() as u64);
            hasher.write_bytes(value.as_bytes());
        }
    }
}

/// Geometric hit-testing against a feature geometry.
pub fn geometry_hit_distance(
    geometry: &Geometry,
    coord: &GeoCoord,
    tolerance_meters: f64,
) -> Option<f64> {
    let frame = LocalGroundFrame::for_query(coord)?;
    match geometry {
        Geometry::Point(point) => {
            let dist = world_distance_in_frame(&frame, &point.coord)?;
            (dist <= tolerance_meters).then_some(dist)
        }
        Geometry::LineString(line) => line_distance_in_frame(&frame, &line.coords)
            .filter(|distance| *distance <= tolerance_meters),
        Geometry::Polygon(polygon) => {
            polygon_hit_distance_in_frame(&frame, polygon, tolerance_meters)
        }
        Geometry::MultiPoint(points) => points
            .points
            .iter()
            // Match each component by reference to avoid cloning a whole
            // point wrapper for every candidate.
            .filter_map(|point| world_distance_in_frame(&frame, &point.coord))
            .filter(|distance| *distance <= tolerance_meters)
            .min_by(f64::total_cmp),
        Geometry::MultiLineString(lines) => lines
            .lines
            .iter()
            // Reuse the existing line matcher; no component clone is needed.
            .filter_map(|line| line_distance_in_frame(&frame, &line.coords))
            .filter(|distance| *distance <= tolerance_meters)
            .min_by(f64::total_cmp),
        Geometry::MultiPolygon(polygons) => polygons
            .polygons
            .iter()
            // Polygon interiors/exteriors are borrowed while computing the hit.
            .filter_map(|polygon| polygon_hit_distance_in_frame(&frame, polygon, tolerance_meters))
            .min_by(f64::total_cmp),
        Geometry::GeometryCollection(geometries) => geometries
            .iter()
            .filter_map(|geometry| geometry_hit_distance(geometry, coord, tolerance_meters))
            .min_by(f64::total_cmp),
    }
}

fn property_value_as_feature_id(value: &PropertyValue) -> Option<String> {
    match value {
        PropertyValue::Null => None,
        PropertyValue::Bool(value) => Some(value.to_string()),
        PropertyValue::Number(value) => Some(value.to_string()),
        PropertyValue::String(value) => Some(value.clone()),
    }
}

fn polygon_hit_distance_in_frame(
    frame: &LocalGroundFrame,
    polygon: &crate::geometry::Polygon,
    tolerance_meters: f64,
) -> Option<f64> {
    if point_in_ring_in_frame(frame, &polygon.exterior)
        && !polygon
            .interiors
            .iter()
            .any(|hole| point_in_ring_in_frame(frame, hole))
    {
        return Some(0.0);
    }

    let mut min_distance = line_distance_in_frame(frame, &polygon.exterior);
    for hole in &polygon.interiors {
        let hole_distance = line_distance_in_frame(frame, hole);
        min_distance = match (min_distance, hole_distance) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
    }
    min_distance.filter(|distance| *distance <= tolerance_meters)
}

fn line_distance_in_frame(frame: &LocalGroundFrame, coords: &[GeoCoord]) -> Option<f64> {
    if coords.len() < 2 {
        return None;
    }
    coords
        .windows(2)
        .filter_map(|segment| {
            if !valid_ground_coord(&segment[0]) || !valid_ground_coord(&segment[1]) {
                return None;
            }
            Some(point_to_segment_ground_distance_in_frame(
                frame,
                &segment[0],
                &segment[1],
            ))
        })
        .min_by(f64::total_cmp)
}

fn point_in_ring_in_frame(frame: &LocalGroundFrame, ring: &[GeoCoord]) -> bool {
    if ring.len() < 3 {
        return false;
    }
    // Stream the odd-even crossing test directly from geographic vertices.
    // This avoids allocating a temporary projected-ring buffer per query while
    // still applying one consistent local frame for the whole polygon test.
    let mut first: Option<[f64; 2]> = None;
    let mut prev: Option<[f64; 2]> = None;
    let mut inside = false;
    let point = [0.0, 0.0];

    for vertex in ring {
        if !valid_ground_coord(vertex) {
            continue;
        }
        let current = local_xy_in_frame(frame, vertex);
        if let Some(previous) = prev {
            inside ^= ray_intersects_segment(point, previous, current);
        } else {
            first = Some(current);
        }
        prev = Some(current);
    }

    let (Some(first), Some(last)) = (first, prev) else {
        return false;
    };
    inside ^= ray_intersects_segment(point, last, first);
    inside
}

fn point_in_ring(ring: &[GeoCoord], coord: &GeoCoord) -> bool {
    let Some(frame) = LocalGroundFrame::for_query(coord) else {
        return false;
    };
    point_in_ring_in_frame(&frame, ring)
}

fn point_to_segment_ground_distance_in_frame(
    frame: &LocalGroundFrame,
    a: &GeoCoord,
    b: &GeoCoord,
) -> f64 {
    // The local frame is centred on the query point, so the point itself is
    // always at the origin.
    let p = [0.0, 0.0];
    let a_xy = local_xy_in_frame(frame, a);
    let b_xy = local_xy_in_frame(frame, b);
    let ab = [b_xy[0] - a_xy[0], b_xy[1] - a_xy[1]];
    let ap = [p[0] - a_xy[0], p[1] - a_xy[1]];
    let len2 = ab[0] * ab[0] + ab[1] * ab[1];
    if len2 <= f64::EPSILON {
        return (ap[0].powi(2) + ap[1].powi(2)).sqrt();
    }
    let t = ((ap[0] * ab[0] + ap[1] * ab[1]) / len2).clamp(0.0, 1.0);
    let closest = [a_xy[0] + ab[0] * t, a_xy[1] + ab[1] * t];
    ((p[0] - closest[0]).powi(2) + (p[1] - closest[1]).powi(2)).sqrt()
}

fn world_distance_in_frame(frame: &LocalGroundFrame, b: &GeoCoord) -> Option<f64> {
    if !valid_ground_coord(b) {
        return None;
    }
    let b_xy = local_xy_in_frame(frame, b);
    Some((b_xy[0].powi(2) + b_xy[1].powi(2)).sqrt())
}

const GROUND_RADIUS_METERS: f64 = 6_378_137.0;

#[derive(Debug, Clone, Copy)]
struct LocalGroundFrame {
    origin: GeoCoord,
    lon_scale: f64,
}

impl LocalGroundFrame {
    fn for_query(origin: &GeoCoord) -> Option<Self> {
        if !valid_ground_coord(origin) {
            return None;
        }
        Some(Self {
            origin: *origin,
            lon_scale: GROUND_RADIUS_METERS * origin.lat.to_radians().cos(),
        })
    }
}

fn valid_ground_coord(coord: &GeoCoord) -> bool {
    coord.lat.is_finite()
        && coord.lon.is_finite()
        && coord.alt.is_finite()
        && coord.lat >= -crate::math::coord::MAX_MERCATOR_LAT
        && coord.lat <= crate::math::coord::MAX_MERCATOR_LAT
        && coord.lon >= -180.0
        && coord.lon <= 180.0
}

fn wrap_longitude(lon: f64) -> f64 {
    ((lon + 180.0).rem_euclid(360.0)) - 180.0
}

fn longitude_delta(lon: f64, reference_lon: f64) -> f64 {
    let delta = wrap_longitude(lon) - wrap_longitude(reference_lon);
    if delta > 180.0 {
        delta - 360.0
    } else if delta < -180.0 {
        delta + 360.0
    } else {
        delta
    }
}

/// Local ground-plane coordinates centred on `origin`, in meters.
/// Longitude is unwrapped around the origin to keep the antimeridian continuous.
fn local_xy(coord: &GeoCoord, origin: &GeoCoord) -> [f64; 2] {
    let frame = LocalGroundFrame {
        origin: *origin,
        lon_scale: GROUND_RADIUS_METERS * origin.lat.to_radians().cos(),
    };
    local_xy_in_frame(&frame, coord)
}

fn local_xy_in_frame(frame: &LocalGroundFrame, coord: &GeoCoord) -> [f64; 2] {
    [
        longitude_delta(coord.lon, frame.origin.lon).to_radians() * frame.lon_scale,
        (coord.lat - frame.origin.lat).to_radians() * GROUND_RADIUS_METERS,
    ]
}

fn ray_intersects_segment(point: [f64; 2], a: [f64; 2], b: [f64; 2]) -> bool {
    ((b[1] > point[1]) != (a[1] > point[1]))
        && (point[0] < (a[0] - b[0]) * (point[1] - b[1]) / (a[1] - b[1]) + b[0])
}

fn empty_bbox() -> GeoBBox {
    GeoBBox {
        min_lat: f64::INFINITY,
        max_lat: f64::NEG_INFINITY,
        min_lon: f64::INFINITY,
        max_lon: f64::NEG_INFINITY,
        crosses_antimeridian: false,
        centre_lat: 0.0,
        centre_lon: 0.0,
    }
}

// ---------------------------------------------------------------------------
// Bounding-box intersection for box queries
// ---------------------------------------------------------------------------

/// Geographic axis-aligned bounding box used by box/rectangle rendered-feature queries.
/// Longitudes are kept in geographic degrees and are wrapped around the antimeridian.
#[derive(Debug, Clone, Copy)]
pub struct GeoBBox {
    /// Minimum latitude included by the box.
    pub min_lat: f64,
    /// Maximum latitude included by the box.
    pub max_lat: f64,
    /// Minimum wrapped longitude for an ordinary interval or the western edge
    /// of an antimeridian-crossing interval.
    pub min_lon: f64,
    /// Maximum wrapped longitude for an ordinary interval or the eastern edge
    /// of an antimeridian-crossing interval.
    pub max_lon: f64,
    /// Whether the longitude interval crosses the ±180° antimeridian.
    pub crosses_antimeridian: bool,
    /// Latitude at the geographic centre used for local segment tests.
    pub centre_lat: f64,
    /// Longitude at the geographic centre used for local segment tests.
    pub centre_lon: f64,
}

impl GeoBBox {
    /// Build a bounding box from two geographic coordinates.
    ///
    /// The coordinates need not be ordered; the constructor normalises them so
    /// latitude is ordered and antimeridian spans are represented explicitly.
    pub fn from_geo_coords(a: &GeoCoord, b: &GeoCoord) -> Self {
        Self::from_geo_coords_with_lon_span_hint(a, b, None)
    }

    /// Build a bounding box from two coordinates with an optional longitude
    /// span hint in degrees.
    ///
    /// The hint should reflect the *intended* viewport/world span, not the
    /// shortest wrapped geo delta between endpoints. This keeps wide query
    /// boxes (for example low-zoom screen rectangles) from flipping into their
    /// complement around the antimeridian.
    pub fn from_geo_coords_with_lon_span_hint(
        a: &GeoCoord,
        b: &GeoCoord,
        lon_span_hint_degrees: Option<f64>,
    ) -> Self {
        if !valid_ground_coord(a) || !valid_ground_coord(b) {
            return empty_bbox();
        }
        let a_lon = wrap_longitude(a.lon);
        let b_lon = wrap_longitude(b.lon);
        let delta = longitude_delta(b_lon, a_lon);
        let end = a_lon + delta;
        let (min_lon, max_lon, mut crosses) =
            if delta.abs() <= 180.0 && (-180.0..=180.0).contains(&end) {
                (a_lon.min(end), a_lon.max(end), false)
            } else {
                let end_wrapped = wrap_longitude(end);
                (end_wrapped.min(a_lon), end_wrapped.max(a_lon), true)
            };
        if lon_span_hint_degrees.is_some_and(|span| span.is_finite() && span.abs() >= 359.999) {
            return Self {
                min_lat: a.lat.min(b.lat),
                max_lat: a.lat.max(b.lat),
                min_lon: -180.0,
                max_lon: 180.0,
                crosses_antimeridian: false,
                centre_lat: (a.lat + b.lat) * 0.5,
                centre_lon: 0.0,
            };
        }
        if lon_span_hint_degrees.is_some_and(|span| span.is_finite() && span.abs() > 180.0) {
            // The baseline representation above encodes the *short* wrapped
            // interval. Flipping the crossing flag turns it into the major arc
            // (complement), which matches wide viewport query spans.
            crosses = !crosses;
        }
        let centre_lon = if crosses {
            // A crossing box is centred on the dateline; split calculations
            // around ±180° rather than treating it as a wide interval.
            180.0
        } else {
            wrap_longitude((min_lon + max_lon) * 0.5)
        };
        Self {
            min_lat: a.lat.min(b.lat),
            max_lat: a.lat.max(b.lat),
            min_lon,
            max_lon,
            crosses_antimeridian: crosses,
            centre_lat: (a.lat + b.lat) * 0.5,
            centre_lon,
        }
    }

    fn contains_point(&self, point: &GeoCoord) -> bool {
        if !valid_ground_coord(point) || point.lat < self.min_lat || point.lat > self.max_lat {
            return false;
        }
        let lon = wrap_longitude(point.lon);
        if self.crosses_antimeridian {
            lon >= self.max_lon || lon <= self.min_lon
        } else {
            lon >= self.min_lon && lon <= self.max_lon
        }
    }

    fn overlaps(&self, other: &GeoBBox) -> bool {
        if self.max_lat < other.min_lat || self.min_lat > other.max_lat {
            return false;
        }
        if self.crosses_antimeridian || other.crosses_antimeridian {
            // A crossing interval covers both sides of ±180°. Testing the
            // representative longitude ranges is sufficient for AABB overlap.
            return true;
        }
        self.min_lon <= other.max_lon && self.max_lon >= other.min_lon
    }
}

/// Conservative overlap test between two geographic bounding boxes.
///
/// This is exposed for higher-level broad phases (for example streamed-feature
/// picking indexes) that need antimeridian-aware interval overlap checks
/// before running exact geometry predicates.
pub fn bbox_overlaps(a: &GeoBBox, b: &GeoBBox) -> bool {
    a.overlaps(b)
}

/// Conservative union of two geographic bounding boxes.
///
/// The result is guaranteed to include both inputs. For wide longitude spans
/// or antimeridian-crossing inputs, the merged interval may be broader than
/// the minimal hull, but it never excludes input coverage.
pub fn merge_bboxes_conservative(a: GeoBBox, b: GeoBBox) -> GeoBBox {
    let min_lat = a.min_lat.min(b.min_lat);
    let max_lat = a.max_lat.max(b.max_lat);
    let (min_lon, max_lon, crosses_antimeridian, centre_lon) =
        if a.crosses_antimeridian || b.crosses_antimeridian {
            // Crossing intervals are represented as "covering both dateline
            // sides". Keep a conservative wrapped representation.
            (-180.0, 180.0, true, 180.0)
        } else {
            let min_lon = a.min_lon.min(b.min_lon);
            let max_lon = a.max_lon.max(b.max_lon);
            if (max_lon - min_lon) > 180.0 {
                (-180.0, 180.0, true, 180.0)
            } else {
                (
                    min_lon,
                    max_lon,
                    false,
                    wrap_longitude((min_lon + max_lon) * 0.5),
                )
            }
        };
    GeoBBox {
        min_lat,
        max_lat,
        min_lon,
        max_lon,
        crosses_antimeridian,
        centre_lat: (min_lat + max_lat) * 0.5,
        centre_lon,
    }
}

/// Conservative geographic bounding box for a geometry.
///
/// This utility is intended for broad-phase indexing: callers should still run
/// exact predicates after shortlist filtering.
pub fn geometry_bbox(geometry: &Geometry) -> Option<GeoBBox> {
    fn point_bbox(coord: &GeoCoord) -> Option<GeoBBox> {
        if !valid_ground_coord(coord) {
            return None;
        }
        let lon = wrap_longitude(coord.lon);
        Some(GeoBBox {
            min_lat: coord.lat,
            max_lat: coord.lat,
            min_lon: lon,
            max_lon: lon,
            crosses_antimeridian: false,
            centre_lat: coord.lat,
            centre_lon: lon,
        })
    }

    match geometry {
        Geometry::Point(point) => point_bbox(&point.coord),
        Geometry::LineString(line) => ring_bbox(&line.coords),
        Geometry::Polygon(polygon) => ring_bbox(&polygon.exterior),
        Geometry::MultiPoint(points) => points
            .points
            .iter()
            .filter_map(|point| point_bbox(&point.coord))
            .reduce(merge_bboxes_conservative),
        Geometry::MultiLineString(lines) => lines
            .lines
            .iter()
            .filter_map(|line| ring_bbox(&line.coords))
            .reduce(merge_bboxes_conservative),
        Geometry::MultiPolygon(polygons) => polygons
            .polygons
            .iter()
            .filter_map(|polygon| ring_bbox(&polygon.exterior))
            .reduce(merge_bboxes_conservative),
        Geometry::GeometryCollection(geometries) => geometries
            .iter()
            .filter_map(geometry_bbox)
            .reduce(merge_bboxes_conservative),
    }
}

/// Test whether a feature geometry intersects a geographic bounding box.
///
/// Returns `true` when any part of the geometry touches or overlaps the box.
/// The test is performed in Web Mercator projected world space.
///
/// This is the geometric predicate underlying
/// [`MapState::query_rendered_features_in_box`](crate::MapState::query_rendered_features_in_box).
pub fn geometry_intersects_bbox(geometry: &Geometry, bbox: &GeoBBox) -> bool {
    match geometry {
        Geometry::Point(point) => bbox.contains_point(&point.coord),
        Geometry::LineString(line) => linestring_intersects_bbox(&line.coords, bbox),
        Geometry::Polygon(polygon) => polygon_intersects_bbox(polygon, bbox),
        Geometry::MultiPoint(points) => points
            .points
            .iter()
            .any(|point| bbox.contains_point(&point.coord)),
        Geometry::MultiLineString(lines) => lines
            .lines
            .iter()
            .any(|line| linestring_intersects_bbox(&line.coords, bbox)),
        Geometry::MultiPolygon(polygons) => polygons
            .polygons
            .iter()
            .any(|poly| polygon_intersects_bbox(poly, bbox)),
        Geometry::GeometryCollection(geometries) => {
            geometries.iter().any(|g| geometry_intersects_bbox(g, bbox))
        }
    }
}

/// Test whether a line string intersects a bounding box.
///
/// A line intersects the box if any vertex lies inside or any segment crosses
/// one of the four box edges.
fn linestring_intersects_bbox(coords: &[GeoCoord], bbox: &GeoBBox) -> bool {
    // Fast check: any vertex inside the box?
    for coord in coords {
        if bbox.contains_point(coord) {
            return true;
        }
    }
    // Segment-edge crossing check.
    for pair in coords.windows(2) {
        if !valid_ground_coord(&pair[0]) || !valid_ground_coord(&pair[1]) {
            continue;
        }
        if segment_intersects_bbox(&pair[0], &pair[1], bbox) {
            return true;
        }
    }
    false
}

/// Test whether a polygon intersects a bounding box.
///
/// A polygon intersects the box if:
/// 1. any vertex of the exterior ring lies inside the box, or
/// 2. any exterior-ring segment crosses a box edge, or
/// 3. the centre of the box lies inside the polygon (polygon fully contains box).
fn polygon_intersects_bbox(polygon: &crate::geometry::Polygon, bbox: &GeoBBox) -> bool {
    // Quick AABB overlap check for the polygon exterior.
    let Some(poly_bbox) = ring_bbox(&polygon.exterior) else {
        return false;
    };
    if !bbox.overlaps(&poly_bbox) {
        return false;
    }
    // Any exterior vertex inside the box?
    for coord in &polygon.exterior {
        if bbox.contains_point(coord) {
            return true;
        }
    }
    // Any exterior segment crossing a box edge?
    for pair in polygon.exterior.windows(2) {
        if !valid_ground_coord(&pair[0]) || !valid_ground_coord(&pair[1]) {
            continue;
        }
        if segment_intersects_bbox(&pair[0], &pair[1], bbox) {
            return true;
        }
    }
    // Polygon fully encloses the box? Test the geographic box centre.
    let centre_geo = GeoCoord::from_lat_lon(bbox.centre_lat, bbox.centre_lon);
    if point_in_ring(&polygon.exterior, &centre_geo)
        && !polygon
            .interiors
            .iter()
            .any(|hole| point_in_ring(hole, &centre_geo))
    {
        return true;
    }
    false
}

/// Compute an axis-aligned bounding box for a coordinate ring.
fn ring_bbox(ring: &[GeoCoord]) -> Option<GeoBBox> {
    if ring.is_empty() {
        return None;
    }
    let first = ring.iter().find(|coord| valid_ground_coord(coord))?;
    let mut min_lat = f64::MAX;
    let mut max_lat = f64::MIN;
    let mut min_unwrapped = f64::MAX;
    let mut max_unwrapped = f64::MIN;
    let mut found = false;
    for coord in ring {
        if !valid_ground_coord(coord) {
            continue;
        }
        found = true;
        min_lat = min_lat.min(coord.lat);
        max_lat = max_lat.max(coord.lat);
        let unwrapped = first.lon + longitude_delta(coord.lon, first.lon);
        min_unwrapped = min_unwrapped.min(unwrapped);
        max_unwrapped = max_unwrapped.max(unwrapped);
    }
    if !found {
        return None;
    }
    let mut min_lon = wrap_longitude(min_unwrapped);
    let mut max_lon = wrap_longitude(max_unwrapped);
    let unwrapped_width = max_unwrapped - min_unwrapped;
    // A ring using [179, -179] has wrapped endpoints with min_lon > max_lon.
    // Preserve crossing semantics instead of letting an inverted longitude
    // interval become a false negative in the polygon broad-phase.
    let crosses = unwrapped_width > 180.0 || min_lon > max_lon;
    if crosses && min_lon > max_lon {
        std::mem::swap(&mut min_lon, &mut max_lon);
    }
    Some(GeoBBox {
        min_lat,
        max_lat,
        min_lon,
        max_lon,
        crosses_antimeridian: crosses,
        centre_lat: (min_lat + max_lat) * 0.5,
        centre_lon: wrap_longitude((min_unwrapped + max_unwrapped) * 0.5),
    })
}

/// Test whether a geographic segment intersects a box using a local ground
/// plane centred on the box, with longitude unwrapped around the centre.
fn segment_intersects_bbox(a: &GeoCoord, b: &GeoCoord, bbox: &GeoBBox) -> bool {
    if bbox.contains_point(a) || bbox.contains_point(b) {
        return true;
    }
    let centre = GeoCoord::from_lat_lon(bbox.centre_lat, bbox.centre_lon);
    let a = local_xy(a, &centre);
    let b = local_xy(b, &centre);
    let min_x = local_xy(&GeoCoord::from_lat_lon(centre.lat, bbox.min_lon), &centre)[0];
    let max_x = local_xy(&GeoCoord::from_lat_lon(centre.lat, bbox.max_lon), &centre)[0];
    let min = [
        min_x.min(max_x),
        (bbox.min_lat - centre.lat).to_radians() * GROUND_RADIUS_METERS,
    ];
    let max = [
        min_x.max(max_x),
        (bbox.max_lat - centre.lat).to_radians() * GROUND_RADIUS_METERS,
    ];
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let mut t_min = 0.0_f64;
    let mut t_max = 1.0_f64;

    let clips = [
        (-dx, a[0] - min[0]),
        (dx, max[0] - a[0]),
        (-dy, a[1] - min[1]),
        (dy, max[1] - a[1]),
    ];

    for &(p, q) in &clips {
        if p.abs() < f64::EPSILON {
            // Segment is parallel to this slab.
            if q < 0.0 {
                return false;
            }
        } else {
            let t = q / p;
            if p < 0.0 {
                t_min = t_min.max(t);
            } else {
                t_max = t_max.min(t);
            }
            if t_min > t_max {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Feature, LineString, Point, Polygon};
    use std::collections::HashMap;

    #[test]
    fn feature_id_prefers_id_property() {
        let mut properties = HashMap::new();
        properties.insert("id".into(), PropertyValue::String("abc".into()));
        let feature = Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::from_lat_lon(0.0, 0.0),
            }),
            properties,
        };
        assert_eq!(feature_id_for_feature(&feature, 3), "abc");
    }

    #[test]
    fn feature_id_prefers_exact_vector_tile_id() {
        let feature = Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::from_lat_lon(0.0, 0.0),
            }),
            properties: HashMap::from([
                (
                    "$id".into(),
                    PropertyValue::String("9007199254740993".into()),
                ),
                ("id".into(), PropertyValue::String("other".into())),
            ]),
        };
        assert_eq!(feature_id_for_feature(&feature, 3), "9007199254740993");
    }

    #[test]
    fn feature_id_fallback_distinguishes_collection_positions() {
        let feature = Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::from_lat_lon(1.0, 2.0),
            }),
            properties: HashMap::from([(
                "name".to_owned(),
                PropertyValue::String("node".to_owned()),
            )]),
        };

        let first = feature_id_for_feature(&feature, 0);
        let other_position = feature_id_for_feature(&feature, 99);
        assert!(first.starts_with("feature:v2:"));
        assert_ne!(first, other_position);
    }

    #[test]
    fn feature_id_fallback_matches_versioned_encoding() {
        let feature = Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::from_lat_lon(1.0, 2.0),
            }),
            properties: HashMap::new(),
        };

        // Pin the public fallback version so identity changes are deliberate.
        let id = feature_id_for_feature(&feature, 0);
        assert!(id.starts_with("feature:v2:"));
    }

    #[test]
    fn point_query_uses_tolerance() {
        let geometry = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(0.0, 0.0),
        });
        assert!(geometry_hit_distance(&geometry, &GeoCoord::from_lat_lon(0.0, 0.0), 1.0).is_some());
    }

    #[test]
    fn line_query_measures_distance() {
        let geometry = Geometry::LineString(LineString {
            coords: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 0.001),
            ],
        });
        assert!(
            geometry_hit_distance(&geometry, &GeoCoord::from_lat_lon(0.00001, 0.0005), 32.0)
                .is_some()
        );
    }

    #[test]
    fn multi_geometry_components_are_matched_by_reference() {
        use crate::geometry::{MultiLineString, MultiPoint, MultiPolygon};

        let point = Geometry::MultiPoint(MultiPoint {
            points: vec![Point {
                coord: GeoCoord::from_lat_lon(1.0, 1.0),
            }],
        });
        assert!(
            geometry_hit_distance(&point, &GeoCoord::from_lat_lon(1.0001, 1.0), 20.0).is_some()
        );

        let line = Geometry::MultiLineString(MultiLineString {
            lines: vec![LineString {
                coords: vec![
                    GeoCoord::from_lat_lon(0.0, 0.0),
                    GeoCoord::from_lat_lon(0.0, 0.001),
                ],
            }],
        });
        assert!(
            geometry_hit_distance(&line, &GeoCoord::from_lat_lon(0.00001, 0.0005), 32.0).is_some()
        );

        let polygon = Geometry::MultiPolygon(MultiPolygon {
            polygons: vec![Polygon {
                exterior: vec![
                    GeoCoord::from_lat_lon(0.0, 0.0),
                    GeoCoord::from_lat_lon(0.0, 0.01),
                    GeoCoord::from_lat_lon(0.01, 0.01),
                    GeoCoord::from_lat_lon(0.01, 0.0),
                    GeoCoord::from_lat_lon(0.0, 0.0),
                ],
                interiors: vec![],
            }],
        });
        assert_eq!(
            geometry_hit_distance(&polygon, &GeoCoord::from_lat_lon(0.005, 0.005), 1.0),
            Some(0.0)
        );
    }

    #[test]
    fn point_query_unwraps_antimeridian_longitude() {
        let geometry = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(0.0, 179.999),
        });
        let query = GeoCoord::from_lat_lon(0.0, -179.999);
        let distance = geometry_hit_distance(&geometry, &query, 250.0).unwrap();
        assert!(distance < 250.0);
    }

    #[test]
    fn point_query_uses_ground_meters_at_high_latitude() {
        let geometry = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(60.0, 0.0),
        });
        let query = GeoCoord::from_lat_lon(60.0001, 0.0);
        let distance = geometry_hit_distance(&geometry, &query, 12.0).unwrap();
        // 0.0001 degrees latitude is about 11.1 ground metres at every latitude.
        assert!(distance > 10.0 && distance < 12.0);
    }

    #[test]
    fn point_query_rejects_outside_web_mercator_latitude() {
        let geometry = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(86.0, 0.0),
        });
        assert_eq!(
            geometry_hit_distance(&geometry, &GeoCoord::from_lat_lon(86.0, 0.001), 100.0),
            None
        );
    }

    #[test]
    fn polygon_query_hits_inside() {
        let geometry = Geometry::Polygon(Polygon {
            exterior: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 0.01),
                GeoCoord::from_lat_lon(0.01, 0.01),
                GeoCoord::from_lat_lon(0.01, 0.0),
                GeoCoord::from_lat_lon(0.0, 0.0),
            ],
            interiors: vec![],
        });
        assert_eq!(
            geometry_hit_distance(&geometry, &GeoCoord::from_lat_lon(0.005, 0.005), 1.0),
            Some(0.0)
        );
    }

    #[test]
    fn point_query_ignores_non_finite_coordinates() {
        let geometry = Geometry::Point(Point {
            coord: GeoCoord {
                lat: f64::NAN,
                lon: 0.0,
                alt: 0.0,
            },
        });
        assert_eq!(
            geometry_hit_distance(&geometry, &GeoCoord::from_lat_lon(0.0, 0.0), 1.0),
            None
        );
    }

    #[test]
    fn line_query_skips_non_finite_segments() {
        let geometry = Geometry::LineString(LineString {
            coords: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 0.001),
                GeoCoord {
                    lat: f64::INFINITY,
                    lon: 0.0,
                    alt: 0.0,
                },
            ],
        });
        assert!(
            geometry_hit_distance(&geometry, &GeoCoord::from_lat_lon(0.00001, 0.0005), 32.0)
                .is_some()
        );
    }

    #[test]
    fn polygon_query_ignores_non_finite_vertices() {
        let geometry = Geometry::Polygon(Polygon {
            exterior: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 0.01),
                GeoCoord {
                    lat: f64::NAN,
                    lon: f64::NAN,
                    alt: 0.0,
                },
                GeoCoord::from_lat_lon(0.01, 0.01),
                GeoCoord::from_lat_lon(0.01, 0.0),
                GeoCoord::from_lat_lon(0.0, 0.0),
            ],
            interiors: vec![],
        });
        assert_eq!(
            geometry_hit_distance(&geometry, &GeoCoord::from_lat_lon(0.005, 0.005), 1.0),
            Some(0.0)
        );
    }

    // -----------------------------------------------------------------------
    // Bounding-box intersection tests
    // -----------------------------------------------------------------------

    /// Helper: build a bbox from two lat/lon corners.
    fn bbox(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> GeoBBox {
        GeoBBox::from_geo_coords(
            &GeoCoord::from_lat_lon(lat1, lon1),
            &GeoCoord::from_lat_lon(lat2, lon2),
        )
    }

    #[test]
    fn point_inside_bbox() {
        let geom = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(0.005, 0.005),
        });
        let b = bbox(0.0, 0.0, 0.01, 0.01);
        assert!(geometry_intersects_bbox(&geom, &b));
    }

    #[test]
    fn point_outside_bbox() {
        let geom = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(1.0, 1.0),
        });
        let b = bbox(0.0, 0.0, 0.01, 0.01);
        assert!(!geometry_intersects_bbox(&geom, &b));
    }

    #[test]
    fn point_across_antimeridian_intersects_bbox() {
        let geom = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(0.005, -179.995),
        });
        let b = bbox(0.0, 179.99, 0.01, -179.99);
        assert!(geometry_intersects_bbox(&geom, &b));
    }

    #[test]
    fn wide_lon_span_hint_keeps_major_arc_instead_of_complement() {
        let b = GeoBBox::from_geo_coords_with_lon_span_hint(
            &GeoCoord::from_lat_lon(-1.0, -100.0),
            &GeoCoord::from_lat_lon(1.0, 100.0),
            Some(200.0),
        );
        assert!(b.contains_point(&GeoCoord::from_lat_lon(0.0, 0.0)));
        assert!(!b.contains_point(&GeoCoord::from_lat_lon(0.0, 170.0)));
    }

    #[test]
    fn small_lon_span_hint_keeps_dateline_crossing_interval() {
        let b = GeoBBox::from_geo_coords_with_lon_span_hint(
            &GeoCoord::from_lat_lon(-1.0, 179.0),
            &GeoCoord::from_lat_lon(1.0, -179.0),
            Some(2.0),
        );
        assert!(b.contains_point(&GeoCoord::from_lat_lon(0.0, 180.0)));
        assert!(!b.contains_point(&GeoCoord::from_lat_lon(0.0, 0.0)));
    }

    #[test]
    fn polygon_across_antimeridian_intersects_bbox() {
        let geom = Geometry::Polygon(Polygon {
            exterior: vec![
                GeoCoord::from_lat_lon(-0.01, 179.9),
                GeoCoord::from_lat_lon(-0.01, -179.9),
                GeoCoord::from_lat_lon(0.01, -179.9),
                GeoCoord::from_lat_lon(0.01, 179.9),
                GeoCoord::from_lat_lon(-0.01, 179.9),
            ],
            interiors: vec![],
        });
        let b = bbox(0.0, 179.95, 0.005, -179.95);
        assert!(geometry_intersects_bbox(&geom, &b));
    }

    #[test]
    fn invalid_bbox_corner_never_intersects() {
        let geom = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(0.005, 0.005),
        });
        let b = GeoBBox::from_geo_coords(
            &GeoCoord {
                lat: f64::NAN,
                lon: 0.0,
                alt: 0.0,
            },
            &GeoCoord::from_lat_lon(0.01, 0.01),
        );
        assert!(!geometry_intersects_bbox(&geom, &b));
    }

    #[test]
    fn line_crossing_bbox() {
        // A line that starts outside the box on one side and ends outside
        // on the other side, passing through the box.
        let geom = Geometry::LineString(LineString {
            coords: vec![
                GeoCoord::from_lat_lon(-0.01, 0.005),
                GeoCoord::from_lat_lon(0.02, 0.005),
            ],
        });
        let b = bbox(0.0, 0.0, 0.01, 0.01);
        assert!(geometry_intersects_bbox(&geom, &b));
    }

    #[test]
    fn line_fully_outside_bbox() {
        let geom = Geometry::LineString(LineString {
            coords: vec![
                GeoCoord::from_lat_lon(1.0, 1.0),
                GeoCoord::from_lat_lon(1.0, 1.01),
            ],
        });
        let b = bbox(0.0, 0.0, 0.01, 0.01);
        assert!(!geometry_intersects_bbox(&geom, &b));
    }

    #[test]
    fn polygon_overlapping_bbox() {
        let geom = Geometry::Polygon(Polygon {
            exterior: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 0.01),
                GeoCoord::from_lat_lon(0.01, 0.01),
                GeoCoord::from_lat_lon(0.01, 0.0),
                GeoCoord::from_lat_lon(0.0, 0.0),
            ],
            interiors: vec![],
        });
        let b = bbox(0.003, 0.003, 0.007, 0.007);
        assert!(geometry_intersects_bbox(&geom, &b));
    }

    #[test]
    fn polygon_enclosing_bbox() {
        // Large polygon fully enclosing a small box -- should still intersect.
        let geom = Geometry::Polygon(Polygon {
            exterior: vec![
                GeoCoord::from_lat_lon(-1.0, -1.0),
                GeoCoord::from_lat_lon(-1.0, 1.0),
                GeoCoord::from_lat_lon(1.0, 1.0),
                GeoCoord::from_lat_lon(1.0, -1.0),
                GeoCoord::from_lat_lon(-1.0, -1.0),
            ],
            interiors: vec![],
        });
        let b = bbox(0.0, 0.0, 0.01, 0.01);
        assert!(geometry_intersects_bbox(&geom, &b));
    }

    #[test]
    fn polygon_disjoint_from_bbox() {
        let geom = Geometry::Polygon(Polygon {
            exterior: vec![
                GeoCoord::from_lat_lon(10.0, 10.0),
                GeoCoord::from_lat_lon(10.0, 10.01),
                GeoCoord::from_lat_lon(10.01, 10.01),
                GeoCoord::from_lat_lon(10.01, 10.0),
                GeoCoord::from_lat_lon(10.0, 10.0),
            ],
            interiors: vec![],
        });
        let b = bbox(0.0, 0.0, 0.01, 0.01);
        assert!(!geometry_intersects_bbox(&geom, &b));
    }
}
