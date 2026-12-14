// ---------------------------------------------------------------------------
//! # Geometry operations -- spatial computations on geographic geometries
//!
//! Provides core spatial analysis functions that operate on the engine's
//! [`Geometry`] / [`GeoCoord`] types:
//!
//! - **Bounding box** -- [`geometry_bbox`], [`Geometry::bbox`]
//! - **Centroid** -- [`geometry_centroid`], [`Geometry::centroid`]
//! - **Area** -- [`polygon_area`], [`ring_area`], [`Geometry::area`]
//! - **Length** -- [`linestring_length`], [`Geometry::length`]
//! - **Bearing** -- [`bearing`], [`initial_bearing`]
//! - **Interpolation** -- [`interpolate_great_circle`]
//! - **Spatial predicates** -- [`point_in_polygon`], [`point_in_ring`],
//!   [`geometry_contains_point`], [`polygon_intersects_polygon`],
//!   [`segments_intersect`]
//! - **Distance** -- [`point_to_segment_distance`],
//!   [`point_to_line_distance`], [`nearest_point_on_line`],
//!   [`geometry_distance`]
//! - **Computational geometry** -- [`convex_hull`], [`polylabel`],
//!   [`clip_line_to_bbox`], [`clip_polygon_to_bbox`],
//!   [`classify_rings`]
//!
//! All distance/area calculations use the Haversine formula on the
//! WGS-84 sphere (radius 6,378,137 m) for a good balance of speed
//! and accuracy.
// ---------------------------------------------------------------------------

use crate::geometry::{Geometry, LineString, MultiPolygon, Polygon};
use rustial_math::{GeoBounds, GeoCoord};

/// Mean radius of the Earth in meters (WGS-84 semi-major axis).
const EARTH_RADIUS: f64 = 6_378_137.0;

// ---------------------------------------------------------------------------
// Bounding box
// ---------------------------------------------------------------------------

/// Compute the geographic bounding box of a geometry.
///
/// Returns `None` for empty geometries.
pub fn geometry_bbox(geometry: &Geometry) -> Option<GeoBounds> {
    let mut min_lat = f64::INFINITY;
    let mut max_lat = f64::NEG_INFINITY;
    let mut min_lon = f64::INFINITY;
    let mut max_lon = f64::NEG_INFINITY;

    fn visit(
        coord: &GeoCoord,
        min_lat: &mut f64,
        max_lat: &mut f64,
        min_lon: &mut f64,
        max_lon: &mut f64,
    ) {
        if coord.lat < *min_lat {
            *min_lat = coord.lat;
        }
        if coord.lat > *max_lat {
            *max_lat = coord.lat;
        }
        if coord.lon < *min_lon {
            *min_lon = coord.lon;
        }
        if coord.lon > *max_lon {
            *max_lon = coord.lon;
        }
    }

    fn visit_coords(
        coords: &[GeoCoord],
        min_lat: &mut f64,
        max_lat: &mut f64,
        min_lon: &mut f64,
        max_lon: &mut f64,
    ) {
        for c in coords {
            visit(c, min_lat, max_lat, min_lon, max_lon);
        }
    }

    fn visit_geometry(
        g: &Geometry,
        min_lat: &mut f64,
        max_lat: &mut f64,
        min_lon: &mut f64,
        max_lon: &mut f64,
    ) {
        match g {
            Geometry::Point(p) => visit(&p.coord, min_lat, max_lat, min_lon, max_lon),
            Geometry::LineString(ls) => {
                visit_coords(&ls.coords, min_lat, max_lat, min_lon, max_lon)
            }
            Geometry::Polygon(p) => {
                visit_coords(&p.exterior, min_lat, max_lat, min_lon, max_lon);
                for hole in &p.interiors {
                    visit_coords(hole, min_lat, max_lat, min_lon, max_lon);
                }
            }
            Geometry::MultiPoint(mp) => {
                for p in &mp.points {
                    visit(&p.coord, min_lat, max_lat, min_lon, max_lon);
                }
            }
            Geometry::MultiLineString(mls) => {
                for ls in &mls.lines {
                    visit_coords(&ls.coords, min_lat, max_lat, min_lon, max_lon);
                }
            }
            Geometry::MultiPolygon(mp) => {
                for p in &mp.polygons {
                    visit_coords(&p.exterior, min_lat, max_lat, min_lon, max_lon);
                }
            }
            Geometry::GeometryCollection(gc) => {
                for g in gc {
                    visit_geometry(g, min_lat, max_lat, min_lon, max_lon);
                }
            }
        }
    }

    visit_geometry(
        geometry,
        &mut min_lat,
        &mut max_lat,
        &mut min_lon,
        &mut max_lon,
    );

    if min_lat.is_infinite() {
        None
    } else {
        Some(GeoBounds::from_coords(min_lon, min_lat, max_lon, max_lat))
    }
}

// ---------------------------------------------------------------------------
// Area
// ---------------------------------------------------------------------------

/// Signed area of a ring on a sphere using the Haversine-based excess formula.
///
/// Positive for counter-clockwise rings, negative for clockwise.
/// The result is in **square meters** on the WGS-84 sphere.
pub fn ring_area(coords: &[GeoCoord]) -> f64 {
    let n = coords.len();
    if n < 3 {
        return 0.0;
    }

    // Use the spherical excess formula:
    //   A = R² * |Σ (λ[i+1] - λ[i-1]) * sin(φ[i])|
    // This is the planar-approximation formula that works well for small polygons.
    // For a more rigorous approach we use the shoelace formula in radians
    // on the sphere.
    let mut area = 0.0;
    for i in 0..n {
        let j = if i == 0 { n - 1 } else { i - 1 };
        let k = if i == n - 1 { 0 } else { i + 1 };
        let lon_j = coords[j].lon.to_radians();
        let lon_k = coords[k].lon.to_radians();
        let lat_i = coords[i].lat.to_radians();
        area += (lon_k - lon_j) * lat_i.sin();
    }
    area * EARTH_RADIUS * EARTH_RADIUS * 0.5
}

/// Area of a polygon (exterior minus holes) in **square meters**.
///
/// Always returns a non-negative value.
pub fn polygon_area(polygon: &Polygon) -> f64 {
    let mut area = ring_area(&polygon.exterior).abs();
    for hole in &polygon.interiors {
        area -= ring_area(hole).abs();
    }
    area.abs()
}

// ---------------------------------------------------------------------------
// Length
// ---------------------------------------------------------------------------

/// Haversine distance between two geographic coordinates in meters.
pub(crate) fn haversine(a: &GeoCoord, b: &GeoCoord) -> f64 {
    let dlat = (b.lat - a.lat).to_radians();
    let dlon = (b.lon - a.lon).to_radians();
    let lat1 = a.lat.to_radians();
    let lat2 = b.lat.to_radians();
    let h = (dlat * 0.5).sin().powi(2) + lat1.cos() * lat2.cos() * (dlon * 0.5).sin().powi(2);
    2.0 * EARTH_RADIUS * h.sqrt().asin()
}

/// Total length of a linestring in meters (Haversine).
pub fn linestring_length(coords: &[GeoCoord]) -> f64 {
    if coords.len() < 2 {
        return 0.0;
    }
    coords.windows(2).map(|w| haversine(&w[0], &w[1])).sum()
}

// ---------------------------------------------------------------------------
// Centroid
// ---------------------------------------------------------------------------

/// Centroid of a geometry.
///
/// - **Point** -- the point itself.
/// - **LineString** -- midpoint weighted by segment length.
/// - **Polygon** -- area-weighted centroid of the exterior ring.
/// - **Multi*** -- weighted average of component centroids.
/// - **GeometryCollection** -- unweighted mean of non-empty children.
///
/// Returns `None` for empty geometries.
pub fn geometry_centroid(geometry: &Geometry) -> Option<GeoCoord> {
    match geometry {
        Geometry::Point(p) => Some(p.coord),
        Geometry::LineString(ls) => linestring_centroid(&ls.coords),
        Geometry::Polygon(p) => ring_centroid(&p.exterior),
        Geometry::MultiPoint(mp) => {
            if mp.points.is_empty() {
                return None;
            }
            let (sum_lat, sum_lon) = mp.points.iter().fold((0.0, 0.0), |(lat, lon), p| {
                (lat + p.coord.lat, lon + p.coord.lon)
            });
            let n = mp.points.len() as f64;
            Some(GeoCoord::from_lat_lon(sum_lat / n, sum_lon / n))
        }
        Geometry::MultiLineString(mls) => {
            let mut total_len = 0.0;
            let mut wlat = 0.0;
            let mut wlon = 0.0;
            for ls in &mls.lines {
                let len = linestring_length(&ls.coords);
                if let Some(c) = linestring_centroid(&ls.coords) {
                    wlat += c.lat * len;
                    wlon += c.lon * len;
                    total_len += len;
                }
            }
            if total_len == 0.0 {
                return None;
            }
            Some(GeoCoord::from_lat_lon(wlat / total_len, wlon / total_len))
        }
        Geometry::MultiPolygon(mp) => {
            let mut total_area = 0.0;
            let mut wlat = 0.0;
            let mut wlon = 0.0;
            for poly in &mp.polygons {
                let area = polygon_area(poly);
                if let Some(c) = ring_centroid(&poly.exterior) {
                    wlat += c.lat * area;
                    wlon += c.lon * area;
                    total_area += area;
                }
            }
            if total_area == 0.0 {
                return None;
            }
            Some(GeoCoord::from_lat_lon(wlat / total_area, wlon / total_area))
        }
        Geometry::GeometryCollection(gc) => {
            let centroids: Vec<GeoCoord> = gc.iter().filter_map(geometry_centroid).collect();
            if centroids.is_empty() {
                return None;
            }
            let n = centroids.len() as f64;
            let (slat, slon) = centroids
                .iter()
                .fold((0.0, 0.0), |(lat, lon), c| (lat + c.lat, lon + c.lon));
            Some(GeoCoord::from_lat_lon(slat / n, slon / n))
        }
    }
}

/// Centroid of a linestring weighted by segment lengths.
fn linestring_centroid(coords: &[GeoCoord]) -> Option<GeoCoord> {
    if coords.is_empty() {
        return None;
    }
    if coords.len() == 1 {
        return Some(coords[0]);
    }
    let mut total_len = 0.0;
    let mut wlat = 0.0;
    let mut wlon = 0.0;
    for w in coords.windows(2) {
        let len = haversine(&w[0], &w[1]);
        let mid_lat = (w[0].lat + w[1].lat) * 0.5;
        let mid_lon = (w[0].lon + w[1].lon) * 0.5;
        wlat += mid_lat * len;
        wlon += mid_lon * len;
        total_len += len;
    }
    if total_len == 0.0 {
        return Some(coords[0]);
    }
    Some(GeoCoord::from_lat_lon(wlat / total_len, wlon / total_len))
}

/// Centroid of a closed ring (signed-area weighted).
fn ring_centroid(coords: &[GeoCoord]) -> Option<GeoCoord> {
    let n = coords.len();
    if n < 3 {
        return None;
    }
    let mut cx = 0.0;
    let mut cy = 0.0;
    let mut signed_area = 0.0;
    for i in 0..n {
        let j = (i + 1) % n;
        let xi = coords[i].lon;
        let yi = coords[i].lat;
        let xj = coords[j].lon;
        let yj = coords[j].lat;
        let a = xi * yj - xj * yi;
        signed_area += a;
        cx += (xi + xj) * a;
        cy += (yi + yj) * a;
    }
    if signed_area.abs() < 1e-20 {
        return None;
    }
    signed_area *= 0.5;
    cx /= 6.0 * signed_area;
    cy /= 6.0 * signed_area;
    Some(GeoCoord::from_lat_lon(cy, cx))
}

// ---------------------------------------------------------------------------
// Bearing
// ---------------------------------------------------------------------------

/// Initial bearing (forward azimuth) from `a` to `b` in **degrees** (0–360).
///
/// North = 0°, East = 90°, South = 180°, West = 270°.
pub fn bearing(from: &GeoCoord, to: &GeoCoord) -> f64 {
    let lat1 = from.lat.to_radians();
    let lat2 = to.lat.to_radians();
    let dlon = (to.lon - from.lon).to_radians();
    let y = dlon.sin() * lat2.cos();
    let x = lat1.cos() * lat2.sin() - lat1.sin() * lat2.cos() * dlon.cos();
    (y.atan2(x).to_degrees() + 360.0) % 360.0
}

/// Alias for [`bearing`] -- initial (forward) azimuth in degrees.
pub fn initial_bearing(from: &GeoCoord, to: &GeoCoord) -> f64 {
    bearing(from, to)
}

// ---------------------------------------------------------------------------
// Interpolation
// ---------------------------------------------------------------------------

/// Interpolate a point along the great-circle path between `from` and `to`.
///
/// `fraction` ranges from 0.0 (`from`) to 1.0 (`to`).  Values outside
/// `[0, 1]` extrapolate beyond the endpoints.
pub fn interpolate_great_circle(from: &GeoCoord, to: &GeoCoord, fraction: f64) -> GeoCoord {
    if fraction == 0.0 {
        return *from;
    }
    if fraction == 1.0 {
        return *to;
    }
    let lat1 = from.lat.to_radians();
    let lon1 = from.lon.to_radians();
    let lat2 = to.lat.to_radians();
    let lon2 = to.lon.to_radians();

    let d = {
        let dlat = lat2 - lat1;
        let dlon = lon2 - lon1;
        let a = (dlat * 0.5).sin().powi(2) + lat1.cos() * lat2.cos() * (dlon * 0.5).sin().powi(2);
        2.0 * a.sqrt().asin()
    };

    if d.abs() < 1e-15 {
        return *from;
    }

    let a = ((1.0 - fraction) * d).sin() / d.sin();
    let b = (fraction * d).sin() / d.sin();

    let x = a * lat1.cos() * lon1.cos() + b * lat2.cos() * lon2.cos();
    let y = a * lat1.cos() * lon1.sin() + b * lat2.cos() * lon2.sin();
    let z = a * lat1.sin() + b * lat2.sin();

    let lat = z.atan2((x * x + y * y).sqrt()).to_degrees();
    let lon = y.atan2(x).to_degrees();
    GeoCoord::from_lat_lon(lat, lon)
}

// ---------------------------------------------------------------------------
// Geometry trait extensions
// ---------------------------------------------------------------------------

impl Geometry {
    /// Compute the bounding box of this geometry.
    pub fn bbox(&self) -> Option<GeoBounds> {
        geometry_bbox(self)
    }

    /// Compute the centroid of this geometry.
    pub fn centroid(&self) -> Option<GeoCoord> {
        geometry_centroid(self)
    }

    /// Compute the area of this geometry in square meters.
    ///
    /// Returns 0.0 for non-areal geometries (Points, LineStrings).
    pub fn area(&self) -> f64 {
        match self {
            Geometry::Polygon(p) => polygon_area(p),
            Geometry::MultiPolygon(mp) => mp.polygons.iter().map(polygon_area).sum(),
            _ => 0.0,
        }
    }

    /// Compute the length of this geometry in meters.
    ///
    /// Returns 0.0 for non-linear geometries (Points, Polygons).
    pub fn length(&self) -> f64 {
        match self {
            Geometry::LineString(ls) => linestring_length(&ls.coords),
            Geometry::MultiLineString(mls) => mls
                .lines
                .iter()
                .map(|ls| linestring_length(&ls.coords))
                .sum(),
            _ => 0.0,
        }
    }
}

// ===========================================================================
// Spatial predicates
// ===========================================================================

/// Test whether a point lies inside a polygon ring (ray-casting algorithm).
///
/// Uses the latitude as Y and longitude as X.  The ring does **not**
/// need to be explicitly closed (first == last).
pub fn point_in_ring(coord: &GeoCoord, ring: &[GeoCoord]) -> bool {
    let (px, py) = (coord.lon, coord.lat);
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (ring[i].lon, ring[i].lat);
        let (xj, yj) = (ring[j].lon, ring[j].lat);
        if (yi > py) != (yj > py) {
            let denom = yj - yi;
            if denom.abs() > 1e-12 {
                let x_at_py = (xj - xi) * (py - yi) / denom + xi;
                if px < x_at_py {
                    inside = !inside;
                }
            }
        }
        j = i;
    }
    inside
}

/// Test whether a point lies inside a [`Polygon`] (exterior ring minus
/// any interior holes).
pub fn point_in_polygon(coord: &GeoCoord, polygon: &Polygon) -> bool {
    if !point_in_ring(coord, &polygon.exterior) {
        return false;
    }
    // Exclude points inside any hole.
    for hole in &polygon.interiors {
        if point_in_ring(coord, hole) {
            return false;
        }
    }
    true
}

/// Test whether a point is inside any polygon of a [`MultiPolygon`].
pub fn point_in_multi_polygon(coord: &GeoCoord, mp: &MultiPolygon) -> bool {
    mp.polygons.iter().any(|p| point_in_polygon(coord, p))
}

/// Test whether a point is inside an arbitrary [`Geometry`].
///
/// - For areal types (Polygon, MultiPolygon) this is a containment test.
/// - For linear / point types this always returns `false` (zero-area
///   geometries cannot contain a point in the topological sense).
pub fn geometry_contains_point(geometry: &Geometry, coord: &GeoCoord) -> bool {
    match geometry {
        Geometry::Polygon(p) => point_in_polygon(coord, p),
        Geometry::MultiPolygon(mp) => point_in_multi_polygon(coord, mp),
        Geometry::GeometryCollection(gc) => gc.iter().any(|g| geometry_contains_point(g, coord)),
        _ => false,
    }
}

/// Test whether two line segments intersect.
///
/// Segments are defined by endpoints `(a1, a2)` and `(b1, b2)`.
/// Uses the standard cross-product orientation test.  Touch at a
/// single endpoint counts as intersection.
pub fn segments_intersect(a1: &GeoCoord, a2: &GeoCoord, b1: &GeoCoord, b2: &GeoCoord) -> bool {
    fn cross(o: &GeoCoord, a: &GeoCoord, b: &GeoCoord) -> f64 {
        (a.lon - o.lon) * (b.lat - o.lat) - (a.lat - o.lat) * (b.lon - o.lon)
    }
    fn on_segment(p: &GeoCoord, q: &GeoCoord, r: &GeoCoord) -> bool {
        r.lon <= p.lon.max(q.lon)
            && r.lon >= p.lon.min(q.lon)
            && r.lat <= p.lat.max(q.lat)
            && r.lat >= p.lat.min(q.lat)
    }

    let d1 = cross(b1, b2, a1);
    let d2 = cross(b1, b2, a2);
    let d3 = cross(a1, a2, b1);
    let d4 = cross(a1, a2, b2);

    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }
    if d1.abs() < 1e-15 && on_segment(b1, b2, a1) {
        return true;
    }
    if d2.abs() < 1e-15 && on_segment(b1, b2, a2) {
        return true;
    }
    if d3.abs() < 1e-15 && on_segment(a1, a2, b1) {
        return true;
    }
    if d4.abs() < 1e-15 && on_segment(a1, a2, b2) {
        return true;
    }
    false
}

/// Compute the intersection point of two segments, if they intersect.
///
/// Returns `None` if segments are parallel or do not intersect.
pub fn segment_intersection(
    a1: &GeoCoord,
    a2: &GeoCoord,
    b1: &GeoCoord,
    b2: &GeoCoord,
) -> Option<GeoCoord> {
    let dx1 = a2.lon - a1.lon;
    let dy1 = a2.lat - a1.lat;
    let dx2 = b2.lon - b1.lon;
    let dy2 = b2.lat - b1.lat;
    let denom = dx1 * dy2 - dy1 * dx2;
    if denom.abs() < 1e-15 {
        return None;
    }
    let t = ((b1.lon - a1.lon) * dy2 - (b1.lat - a1.lat) * dx2) / denom;
    let u = ((b1.lon - a1.lon) * dy1 - (b1.lat - a1.lat) * dx1) / denom;
    if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
        Some(GeoCoord::from_lat_lon(a1.lat + t * dy1, a1.lon + t * dx1))
    } else {
        None
    }
}

/// Test whether a ring (closed polygon boundary) intersects another ring.
fn ring_intersects_ring(a: &[GeoCoord], b: &[GeoCoord]) -> bool {
    if a.len() < 2 || b.len() < 2 {
        return false;
    }
    // Check edge–edge intersections.
    for i in 0..a.len() {
        let a1 = &a[i];
        let a2 = &a[(i + 1) % a.len()];
        for j in 0..b.len() {
            let b1 = &b[j];
            let b2 = &b[(j + 1) % b.len()];
            if segments_intersect(a1, a2, b1, b2) {
                return true;
            }
        }
    }
    false
}

/// Test whether two polygons intersect (overlap or one contains the other).
///
/// Checks edge intersection and containment of sample vertices.
pub fn polygon_intersects_polygon(a: &Polygon, b: &Polygon) -> bool {
    // Quick bbox rejection.
    fn ring_bbox(ring: &[GeoCoord]) -> Option<(f64, f64, f64, f64)> {
        if ring.is_empty() {
            return None;
        }
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for c in ring {
            min_x = min_x.min(c.lon);
            max_x = max_x.max(c.lon);
            min_y = min_y.min(c.lat);
            max_y = max_y.max(c.lat);
        }
        Some((min_x, min_y, max_x, max_y))
    }

    let bb_a = match ring_bbox(&a.exterior) {
        Some(bb) => bb,
        None => return false,
    };
    let bb_b = match ring_bbox(&b.exterior) {
        Some(bb) => bb,
        None => return false,
    };
    if bb_a.2 < bb_b.0 || bb_b.2 < bb_a.0 || bb_a.3 < bb_b.1 || bb_b.3 < bb_a.1 {
        return false;
    }

    // Edge–edge intersection.
    if ring_intersects_ring(&a.exterior, &b.exterior) {
        return true;
    }

    // Containment: a vertex of A inside B or vice versa.
    if let Some(first_a) = a.exterior.first() {
        if point_in_polygon(first_a, b) {
            return true;
        }
    }
    if let Some(first_b) = b.exterior.first() {
        if point_in_polygon(first_b, a) {
            return true;
        }
    }
    false
}

/// Test whether a line string intersects a polygon.
pub fn line_intersects_polygon(line: &LineString, polygon: &Polygon) -> bool {
    // Any line vertex inside the polygon.
    if line.coords.iter().any(|c| point_in_polygon(c, polygon)) {
        return true;
    }
    // Any line edge crosses a polygon edge.
    for w in line.coords.windows(2) {
        for i in 0..polygon.exterior.len() {
            let j = (i + 1) % polygon.exterior.len();
            if segments_intersect(&w[0], &w[1], &polygon.exterior[i], &polygon.exterior[j]) {
                return true;
            }
        }
    }
    false
}

// ===========================================================================
// Distance operations
// ===========================================================================

/// Squared perpendicular distance from a point to a line segment
/// (in **degree** coordinate space — suitable for small areas and as
/// a comparator, NOT for absolute metric distance).
///
/// For metric distance, use [`point_to_segment_distance`].
pub fn point_to_segment_distance_sq(p: &GeoCoord, a: &GeoCoord, b: &GeoCoord) -> f64 {
    let dx = b.lon - a.lon;
    let dy = b.lat - a.lat;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-30 {
        let ex = p.lon - a.lon;
        let ey = p.lat - a.lat;
        return ex * ex + ey * ey;
    }
    let t = ((p.lon - a.lon) * dx + (p.lat - a.lat) * dy) / len_sq;
    let t = t.clamp(0.0, 1.0);
    let proj_lon = a.lon + t * dx;
    let proj_lat = a.lat + t * dy;
    let ex = p.lon - proj_lon;
    let ey = p.lat - proj_lat;
    ex * ex + ey * ey
}

/// Haversine distance from a point to the nearest position on a segment,
/// in **meters**.
pub fn point_to_segment_distance(p: &GeoCoord, a: &GeoCoord, b: &GeoCoord) -> f64 {
    let nearest = nearest_point_on_segment(p, a, b);
    haversine(p, &nearest)
}

/// Find the nearest point on a line segment to a given point.
pub fn nearest_point_on_segment(p: &GeoCoord, a: &GeoCoord, b: &GeoCoord) -> GeoCoord {
    let dx = b.lon - a.lon;
    let dy = b.lat - a.lat;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-30 {
        return *a;
    }
    let t = ((p.lon - a.lon) * dx + (p.lat - a.lat) * dy) / len_sq;
    let t = t.clamp(0.0, 1.0);
    GeoCoord::from_lat_lon(a.lat + t * dy, a.lon + t * dx)
}

/// Haversine distance from a point to the nearest position on a line
/// string, in **meters**.
///
/// Returns `f64::INFINITY` if the line string has fewer than 2 coordinates.
pub fn point_to_line_distance(p: &GeoCoord, line: &LineString) -> f64 {
    if line.coords.len() < 2 {
        return if line.coords.is_empty() {
            f64::INFINITY
        } else {
            haversine(p, &line.coords[0])
        };
    }
    let mut min_dist = f64::INFINITY;
    for w in line.coords.windows(2) {
        let d = point_to_segment_distance(p, &w[0], &w[1]);
        if d < min_dist {
            min_dist = d;
        }
    }
    min_dist
}

/// Find the nearest point on a line string to a given point, along
/// with the segment index and interpolation fraction.
///
/// Returns `None` if the line string is empty.
pub fn nearest_point_on_line(p: &GeoCoord, line: &LineString) -> Option<NearestPointResult> {
    if line.coords.is_empty() {
        return None;
    }
    if line.coords.len() == 1 {
        return Some(NearestPointResult {
            coord: line.coords[0],
            distance: haversine(p, &line.coords[0]),
            segment_index: 0,
            fraction: 0.0,
        });
    }

    let mut best_dist = f64::INFINITY;
    let mut best_coord = line.coords[0];
    let mut best_seg = 0;
    let mut best_frac = 0.0;

    for (i, w) in line.coords.windows(2).enumerate() {
        let dx = w[1].lon - w[0].lon;
        let dy = w[1].lat - w[0].lat;
        let len_sq = dx * dx + dy * dy;
        let t = if len_sq < 1e-30 {
            0.0
        } else {
            ((p.lon - w[0].lon) * dx + (p.lat - w[0].lat) * dy) / len_sq
        }
        .clamp(0.0, 1.0);

        let proj = GeoCoord::from_lat_lon(w[0].lat + t * dy, w[0].lon + t * dx);
        let d = haversine(p, &proj);
        if d < best_dist {
            best_dist = d;
            best_coord = proj;
            best_seg = i;
            best_frac = t;
        }
    }

    Some(NearestPointResult {
        coord: best_coord,
        distance: best_dist,
        segment_index: best_seg,
        fraction: best_frac,
    })
}

/// Result of a nearest-point-on-line query.
#[derive(Debug, Clone, Copy)]
pub struct NearestPointResult {
    /// The nearest point on the line.
    pub coord: GeoCoord,
    /// Haversine distance from the query point to `coord` (meters).
    pub distance: f64,
    /// Index of the segment (0-based) containing the nearest point.
    pub segment_index: usize,
    /// Interpolation fraction along the segment: 0.0 = start, 1.0 = end.
    pub fraction: f64,
}

/// Minimum Haversine distance between two arbitrary geometries (meters).
///
/// For areal types the distance is zero if one geometry contains the
/// other.  For point/line distances the function computes the true
/// nearest-feature distance.
pub fn geometry_distance(a: &Geometry, b: &Geometry) -> f64 {
    // Helper: collect all coordinates from a geometry.
    fn coords_of(g: &Geometry) -> Vec<GeoCoord> {
        let mut out = Vec::new();
        fn visit(g: &Geometry, out: &mut Vec<GeoCoord>) {
            match g {
                Geometry::Point(p) => out.push(p.coord),
                Geometry::LineString(ls) => out.extend_from_slice(&ls.coords),
                Geometry::Polygon(p) => {
                    out.extend_from_slice(&p.exterior);
                    for h in &p.interiors {
                        out.extend_from_slice(h);
                    }
                }
                Geometry::MultiPoint(mp) => {
                    for p in &mp.points {
                        out.push(p.coord);
                    }
                }
                Geometry::MultiLineString(mls) => {
                    for ls in &mls.lines {
                        out.extend_from_slice(&ls.coords);
                    }
                }
                Geometry::MultiPolygon(mp) => {
                    for p in &mp.polygons {
                        out.extend_from_slice(&p.exterior);
                    }
                }
                Geometry::GeometryCollection(gc) => {
                    for g in gc {
                        visit(g, out);
                    }
                }
            }
        }
        visit(g, &mut out);
        out
    }

    // Containment check for areal types.
    let a_coords = coords_of(a);
    let b_coords = coords_of(b);

    if a_coords.is_empty() || b_coords.is_empty() {
        return f64::INFINITY;
    }

    // If any point of A is inside B or vice versa, distance is 0.
    if a_coords.iter().any(|c| geometry_contains_point(b, c)) {
        return 0.0;
    }
    if b_coords.iter().any(|c| geometry_contains_point(a, c)) {
        return 0.0;
    }

    // Brute force pairwise vertex distance.
    let mut min_dist = f64::INFINITY;
    for ca in &a_coords {
        for cb in &b_coords {
            let d = haversine(ca, cb);
            if d < min_dist {
                min_dist = d;
            }
        }
    }
    min_dist
}

// ===========================================================================
// Computational geometry algorithms
// ===========================================================================

/// Compute the convex hull of a set of geographic coordinates using
/// Andrew's monotone chain algorithm.
///
/// Returns an empty vec for fewer than 3 input points.
pub fn convex_hull(points: &[GeoCoord]) -> Vec<GeoCoord> {
    let mut pts: Vec<(f64, f64)> = points
        .iter()
        .filter_map(|coord| {
            if coord.lon.is_finite() && coord.lat.is_finite() {
                Some((coord.lon, coord.lat))
            } else {
                None
            }
        })
        .collect();

    if pts.len() < 3 {
        return pts
            .iter()
            .map(|&(x, y)| GeoCoord::from_lat_lon(y, x))
            .collect();
    }

    pts.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    pts.dedup();

    if pts.len() < 3 {
        return pts
            .iter()
            .map(|&(x, y)| GeoCoord::from_lat_lon(y, x))
            .collect();
    }

    fn cross(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    }

    let mut hull: Vec<(f64, f64)> = Vec::with_capacity(pts.len() + 1);

    // Lower hull.
    for &p in &pts {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
            hull.pop();
        }
        hull.push(p);
    }

    // Upper hull.
    let lower_len = hull.len() + 1;
    for &p in pts.iter().rev() {
        while hull.len() >= lower_len && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
        {
            hull.pop();
        }
        hull.push(p);
    }

    hull.pop(); // Remove last point (duplicate of first).
    hull.iter()
        .map(|&(x, y)| GeoCoord::from_lat_lon(y, x))
        .collect()
}

/// Compute the pole of inaccessibility (visual centre) of a polygon.
///
/// This is the point inside the polygon that is farthest from any edge,
/// useful for optimal label placement.  Uses the `polylabel` iterative
/// grid-search algorithm (Mapbox).
///
/// `precision` controls the grid cell size in degrees.  A typical value
/// is `0.001` (≈ 100 m).  Smaller = more accurate but slower.
pub fn polylabel(polygon: &Polygon, precision: f64) -> GeoCoord {
    let exterior: Vec<GeoCoord> = polygon
        .exterior
        .iter()
        .copied()
        .filter(|coord| coord.lon.is_finite() && coord.lat.is_finite())
        .collect();
    let precision = if precision.is_finite() && precision > 0.0 {
        precision
    } else {
        0.001
    };

    if exterior.len() < 3 {
        return exterior
            .first()
            .copied()
            .unwrap_or(GeoCoord::from_lat_lon(0.0, 0.0));
    }

    // Bounding box in (lon, lat) = (x, y).
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for c in &exterior {
        min_x = min_x.min(c.lon);
        max_x = max_x.max(c.lon);
        min_y = min_y.min(c.lat);
        max_y = max_y.max(c.lat);
    }

    let width = max_x - min_x;
    let height = max_y - min_y;
    let cell_size = width.min(height);

    if cell_size < 1e-15 {
        return GeoCoord::from_lat_lon(min_y, min_x);
    }

    // Signed distance from point to polygon edge (positive = inside).
    let signed_dist = |px: f64, py: f64| -> f64 {
        let mut min_dist_sq = f64::INFINITY;
        let ring = &exterior;
        let n = ring.len();
        let mut j = n - 1;
        let mut inside = false;
        for i in 0..n {
            let (ax, ay) = (ring[i].lon, ring[i].lat);
            let (bx, by) = (ring[j].lon, ring[j].lat);

            if (ay > py) != (by > py) {
                let denom = by - ay;
                if denom.abs() > 1e-15 {
                    let x_at_py = (bx - ax) * (py - ay) / denom + ax;
                    if px < x_at_py {
                        inside = !inside;
                    }
                }
            }

            let dx = bx - ax;
            let dy = by - ay;
            let len_sq = dx * dx + dy * dy;
            let t = if len_sq < 1e-30 {
                0.0
            } else {
                ((px - ax) * dx + (py - ay) * dy) / len_sq
            }
            .clamp(0.0, 1.0);
            let ex = px - (ax + t * dx);
            let ey = py - (ay + t * dy);
            let d_sq = ex * ex + ey * ey;
            if d_sq < min_dist_sq {
                min_dist_sq = d_sq;
            }

            j = i;
        }

        // Also check holes.
        for hole in &polygon.interiors {
            let hn = hole.len();
            let mut hj = hn.wrapping_sub(1);
            for hi in 0..hn {
                let (ax, ay) = (hole[hi].lon, hole[hi].lat);
                let (bx, by) = (hole[hj].lon, hole[hj].lat);

                if (ay > py) != (by > py) {
                    let denom = by - ay;
                    if denom.abs() > 1e-15 {
                        let x_at_py = (bx - ax) * (py - ay) / denom + ax;
                        if px < x_at_py {
                            inside = !inside;
                        }
                    }
                }

                let dx = bx - ax;
                let dy = by - ay;
                let len_sq = dx * dx + dy * dy;
                let t = if len_sq < 1e-30 {
                    0.0
                } else {
                    ((px - ax) * dx + (py - ay) * dy) / len_sq
                }
                .clamp(0.0, 1.0);
                let ex = px - (ax + t * dx);
                let ey = py - (ay + t * dy);
                let d_sq = ex * ex + ey * ey;
                if d_sq < min_dist_sq {
                    min_dist_sq = d_sq;
                }

                hj = hi;
            }
        }

        let dist = min_dist_sq.sqrt();
        if inside {
            dist
        } else {
            -dist
        }
    };

    // Priority queue cell.
    struct Cell {
        x: f64,
        y: f64,
        half: f64,
        dist: f64,
        max_dist: f64,
    }
    impl Cell {
        fn new(x: f64, y: f64, half: f64, signed_dist: &dyn Fn(f64, f64) -> f64) -> Self {
            let dist = signed_dist(x, y);
            Self {
                x,
                y,
                half,
                dist,
                max_dist: dist + half * std::f64::consts::SQRT_2,
            }
        }
    }

    let half = cell_size / 2.0;

    // Initial grid.
    let mut cells: Vec<Cell> = Vec::new();
    let mut x = min_x;
    while x < max_x {
        let mut y = min_y;
        while y < max_y {
            cells.push(Cell::new(x + half, y + half, half, &signed_dist));
            y += cell_size;
        }
        x += cell_size;
    }

    // Best cell so far = centroid.
    let cx = (min_x + max_x) / 2.0;
    let cy = (min_y + max_y) / 2.0;
    let mut best = Cell::new(cx, cy, 0.0, &signed_dist);

    // Bounding-box centre.
    let bbox_cell = Cell::new(cx, cy, 0.0, &signed_dist);
    if bbox_cell.dist > best.dist {
        best = bbox_cell;
    }

    while let Some(idx) = cells
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.max_dist.total_cmp(&b.max_dist))
        .map(|(i, _)| i)
    {
        let cell = cells.swap_remove(idx);

        if cell.dist > best.dist {
            best = Cell::new(cell.x, cell.y, 0.0, &signed_dist);
            // Re-derive best.dist since Cell::new computes it.
            let bd = signed_dist(cell.x, cell.y);
            best.dist = bd;
        }

        if cell.max_dist - best.dist <= precision {
            break;
        }

        let h = cell.half / 2.0;
        cells.push(Cell::new(cell.x - h, cell.y - h, h, &signed_dist));
        cells.push(Cell::new(cell.x + h, cell.y - h, h, &signed_dist));
        cells.push(Cell::new(cell.x - h, cell.y + h, h, &signed_dist));
        cells.push(Cell::new(cell.x + h, cell.y + h, h, &signed_dist));
    }

    GeoCoord::from_lat_lon(best.y, best.x)
}

/// Clip a line string to an axis-aligned bounding box using
/// Cohen–Sutherland clipping.
///
/// Returns zero or more clipped line segments (each with ≥ 2 points).
pub fn clip_line_to_bbox(line: &LineString, bounds: &GeoBounds) -> Vec<Vec<GeoCoord>> {
    let min_x = bounds.west();
    let max_x = bounds.east();
    let min_y = bounds.south();
    let max_y = bounds.north();

    fn outcode(x: f64, y: f64, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> u8 {
        let mut code = 0u8;
        if x < min_x {
            code |= 1;
        }
        if x > max_x {
            code |= 2;
        }
        if y < min_y {
            code |= 4;
        }
        if y > max_y {
            code |= 8;
        }
        code
    }

    let mut result: Vec<Vec<GeoCoord>> = Vec::new();
    let mut current_segment: Vec<GeoCoord> = Vec::new();

    for w in line.coords.windows(2) {
        let (mut x0, mut y0) = (w[0].lon, w[0].lat);
        let (mut x1, mut y1) = (w[1].lon, w[1].lat);
        let mut code0 = outcode(x0, y0, min_x, min_y, max_x, max_y);
        let mut code1 = outcode(x1, y1, min_x, min_y, max_x, max_y);
        let mut accept = false;

        loop {
            if (code0 | code1) == 0 {
                accept = true;
                break;
            } else if (code0 & code1) != 0 {
                break;
            } else {
                let code_out = if code0 != 0 { code0 } else { code1 };
                let (x, y);
                if code_out & 8 != 0 {
                    x = x0 + (x1 - x0) * (max_y - y0) / (y1 - y0);
                    y = max_y;
                } else if code_out & 4 != 0 {
                    x = x0 + (x1 - x0) * (min_y - y0) / (y1 - y0);
                    y = min_y;
                } else if code_out & 2 != 0 {
                    y = y0 + (y1 - y0) * (max_x - x0) / (x1 - x0);
                    x = max_x;
                } else {
                    y = y0 + (y1 - y0) * (min_x - x0) / (x1 - x0);
                    x = min_x;
                }

                if code_out == code0 {
                    x0 = x;
                    y0 = y;
                    code0 = outcode(x0, y0, min_x, min_y, max_x, max_y);
                } else {
                    x1 = x;
                    y1 = y;
                    code1 = outcode(x1, y1, min_x, min_y, max_x, max_y);
                }
            }
        }

        if accept {
            let p0 = GeoCoord::from_lat_lon(y0, x0);
            let p1 = GeoCoord::from_lat_lon(y1, x1);
            if let Some(last) = current_segment.last() {
                if (last.lon - p0.lon).abs() > 1e-12 || (last.lat - p0.lat).abs() > 1e-12 {
                    // Discontinuity — start a new segment.
                    if current_segment.len() >= 2 {
                        result.push(std::mem::take(&mut current_segment));
                    } else {
                        current_segment.clear();
                    }
                    current_segment.push(p0);
                }
            } else {
                current_segment.push(p0);
            }
            current_segment.push(p1);
        } else if current_segment.len() >= 2 {
            result.push(std::mem::take(&mut current_segment));
        } else {
            current_segment.clear();
        }
    }

    if current_segment.len() >= 2 {
        result.push(current_segment);
    }
    result
}

/// Clip a polygon to an axis-aligned bounding box using
/// Sutherland–Hodgman clipping.
///
/// Returns the clipped polygon as a list of coordinates forming the
/// exterior ring.  Holes are not preserved.
pub fn clip_polygon_to_bbox(polygon: &Polygon, bounds: &GeoBounds) -> Vec<GeoCoord> {
    let clip_edges: [(f64, f64, f64, f64); 4] = [
        // (x1, y1, x2, y2) — CW winding so "inside" is left-of-edge.
        (bounds.west(), bounds.north(), bounds.west(), bounds.south()), // left
        (bounds.west(), bounds.south(), bounds.east(), bounds.south()), // bottom
        (bounds.east(), bounds.south(), bounds.east(), bounds.north()), // right
        (bounds.east(), bounds.north(), bounds.west(), bounds.north()), // top
    ];

    type Point = (f64, f64);
    type Edge = (Point, Point);

    fn inside(point: Point, edge: Edge) -> bool {
        let ((ex1, ey1), (ex2, ey2)) = edge;
        let (x, y) = point;
        (ex2 - ex1) * (y - ey1) - (ey2 - ey1) * (x - ex1) >= 0.0
    }

    fn line_intersect(a: Point, b: Point, edge: Edge) -> Point {
        let (ax, ay) = a;
        let (bx, by) = b;
        let ((cx, cy), (dx, dy)) = edge;
        let denom = (ax - bx) * (cy - dy) - (ay - by) * (cx - dx);
        if denom.abs() < 1e-15 {
            return ((ax + bx) * 0.5, (ay + by) * 0.5);
        }
        let t = ((ax - cx) * (cy - dy) - (ay - cy) * (cx - dx)) / denom;
        (ax + t * (bx - ax), ay + t * (by - ay))
    }

    let mut output: Vec<(f64, f64)> = polygon.exterior.iter().map(|c| (c.lon, c.lat)).collect();

    for &(ex1, ey1, ex2, ey2) in &clip_edges {
        let edge = ((ex1, ey1), (ex2, ey2));
        if output.is_empty() {
            break;
        }
        let input = output;
        output = Vec::new();

        let n = input.len();
        for i in 0..n {
            let (cx, cy) = input[i];
            let (px, py) = input[(i + n - 1) % n];
            let c_inside = inside((cx, cy), edge);
            let p_inside = inside((px, py), edge);

            if c_inside {
                if !p_inside {
                    let (ix, iy) = line_intersect((px, py), (cx, cy), edge);
                    output.push((ix, iy));
                }
                output.push((cx, cy));
            } else if p_inside {
                let (ix, iy) = line_intersect((px, py), (cx, cy), edge);
                output.push((ix, iy));
            }
        }
    }

    output
        .iter()
        .map(|&(x, y)| GeoCoord::from_lat_lon(y, x))
        .collect()
}

/// Classify a flat list of coordinate rings into polygons with holes.
///
/// Follows the MVT / OGC convention: rings with positive (CCW) area
/// start a new polygon; rings with negative (CW) area are holes
/// belonging to the most recent polygon.
///
/// Returns a list of [`Polygon`] values.
pub fn classify_rings(rings: &[Vec<GeoCoord>]) -> Vec<Polygon> {
    let mut polygons: Vec<Polygon> = Vec::new();

    for ring in rings {
        let area = signed_ring_area(ring);
        if area >= 0.0 {
            // Positive area → exterior ring → new polygon.
            polygons.push(Polygon {
                exterior: ring.clone(),
                interiors: vec![],
            });
        } else if let Some(last) = polygons.last_mut() {
            // Negative area → hole → attach to current polygon.
            last.interiors.push(ring.clone());
        } else {
            // Orphan hole with no exterior — treat as degenerate exterior.
            polygons.push(Polygon {
                exterior: ring.clone(),
                interiors: vec![],
            });
        }
    }
    polygons
}

/// Signed area of a coordinate ring using the shoelace formula.
///
/// Positive = counter-clockwise (exterior), negative = clockwise (hole).
fn signed_ring_area(ring: &[GeoCoord]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut area = 0.0;
    for i in 0..n {
        let j = (i + 1) % n;
        area += ring[i].lon * ring[j].lat;
        area -= ring[j].lon * ring[i].lat;
    }
    area * 0.5
}

// ===========================================================================
// Geometry trait extensions (spatial predicates)
// ===========================================================================

impl Geometry {
    /// Test whether this geometry contains a point.
    pub fn contains_point(&self, coord: &GeoCoord) -> bool {
        geometry_contains_point(self, coord)
    }

    /// Minimum Haversine distance from this geometry to another (meters).
    pub fn distance_to(&self, other: &Geometry) -> f64 {
        geometry_distance(self, other)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{LineString, MultiPoint, Point};

    fn square_polygon() -> Polygon {
        Polygon {
            exterior: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 1.0),
                GeoCoord::from_lat_lon(1.0, 1.0),
                GeoCoord::from_lat_lon(1.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 0.0),
            ],
            interiors: vec![],
        }
    }

    // -- bbox --

    #[test]
    fn bbox_point() {
        let g = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(10.0, 20.0),
        });
        let bb = g.bbox().unwrap();
        assert_eq!(bb.south(), 10.0);
        assert_eq!(bb.north(), 10.0);
        assert_eq!(bb.west(), 20.0);
        assert_eq!(bb.east(), 20.0);
    }

    #[test]
    fn bbox_polygon() {
        let g = Geometry::Polygon(square_polygon());
        let bb = g.bbox().unwrap();
        assert_eq!(bb.south(), 0.0);
        assert_eq!(bb.north(), 1.0);
        assert_eq!(bb.west(), 0.0);
        assert_eq!(bb.east(), 1.0);
    }

    #[test]
    fn bbox_empty_collection() {
        let g = Geometry::GeometryCollection(vec![]);
        assert!(g.bbox().is_none());
    }

    // -- centroid --

    #[test]
    fn centroid_point() {
        let g = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(10.0, 20.0),
        });
        let c = g.centroid().unwrap();
        assert_eq!(c.lat, 10.0);
        assert_eq!(c.lon, 20.0);
    }

    #[test]
    fn centroid_square_polygon() {
        let g = Geometry::Polygon(square_polygon());
        let c = g.centroid().unwrap();
        assert!((c.lat - 0.5).abs() < 1e-10);
        assert!((c.lon - 0.5).abs() < 1e-10);
    }

    #[test]
    fn centroid_linestring() {
        let g = Geometry::LineString(LineString {
            coords: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 2.0),
            ],
        });
        let c = g.centroid().unwrap();
        assert!((c.lat - 0.0).abs() < 1e-10);
        assert!((c.lon - 1.0).abs() < 1e-10);
    }

    #[test]
    fn centroid_multi_point() {
        let g = Geometry::MultiPoint(MultiPoint {
            points: vec![
                Point {
                    coord: GeoCoord::from_lat_lon(0.0, 0.0),
                },
                Point {
                    coord: GeoCoord::from_lat_lon(2.0, 2.0),
                },
            ],
        });
        let c = g.centroid().unwrap();
        assert!((c.lat - 1.0).abs() < 1e-10);
        assert!((c.lon - 1.0).abs() < 1e-10);
    }

    // -- area --

    #[test]
    fn area_square_at_equator() {
        let area = polygon_area(&square_polygon());
        // 1° × 1° at equator ≈ 111 km × 111 km ≈ 1.234e10 m²
        assert!(area > 1e10, "area should be > 1e10, got {area}");
        assert!(area < 2e10, "area should be < 2e10, got {area}");
    }

    #[test]
    fn area_point_is_zero() {
        let g = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(0.0, 0.0),
        });
        assert_eq!(g.area(), 0.0);
    }

    #[test]
    fn area_polygon_with_hole() {
        let poly = Polygon {
            exterior: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 2.0),
                GeoCoord::from_lat_lon(2.0, 2.0),
                GeoCoord::from_lat_lon(2.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 0.0),
            ],
            interiors: vec![vec![
                GeoCoord::from_lat_lon(0.5, 0.5),
                GeoCoord::from_lat_lon(0.5, 1.5),
                GeoCoord::from_lat_lon(1.5, 1.5),
                GeoCoord::from_lat_lon(1.5, 0.5),
                GeoCoord::from_lat_lon(0.5, 0.5),
            ]],
        };
        let full = polygon_area(&Polygon {
            exterior: poly.exterior.clone(),
            interiors: vec![],
        });
        let with_hole = polygon_area(&poly);
        assert!(
            with_hole < full,
            "area with hole should be less than full area"
        );
        // Hole is 1° × 1°, exterior is 2° × 2° → ratio ≈ 3/4.
        let ratio = with_hole / full;
        assert!(
            (ratio - 0.75).abs() < 0.05,
            "ratio should be ~0.75, got {ratio}"
        );
    }

    // -- length --

    #[test]
    fn length_equator_one_degree() {
        let g = Geometry::LineString(LineString {
            coords: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 1.0),
            ],
        });
        let len = g.length();
        // ~111 km at equator.
        assert!(len > 110_000.0);
        assert!(len < 112_000.0);
    }

    #[test]
    fn length_point_is_zero() {
        let g = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(0.0, 0.0),
        });
        assert_eq!(g.length(), 0.0);
    }

    // -- bearing --

    #[test]
    fn bearing_due_north() {
        let from = GeoCoord::from_lat_lon(0.0, 0.0);
        let to = GeoCoord::from_lat_lon(1.0, 0.0);
        let b = bearing(&from, &to);
        assert!((b - 0.0).abs() < 0.01 || (b - 360.0).abs() < 0.01);
    }

    #[test]
    fn bearing_due_east() {
        let from = GeoCoord::from_lat_lon(0.0, 0.0);
        let to = GeoCoord::from_lat_lon(0.0, 1.0);
        let b = bearing(&from, &to);
        assert!((b - 90.0).abs() < 0.01, "expected ~90°, got {b}°");
    }

    // -- interpolation --

    #[test]
    fn interpolate_endpoints() {
        let a = GeoCoord::from_lat_lon(0.0, 0.0);
        let b = GeoCoord::from_lat_lon(10.0, 10.0);
        let start = interpolate_great_circle(&a, &b, 0.0);
        let end = interpolate_great_circle(&a, &b, 1.0);
        assert_eq!(start.lat, a.lat);
        assert_eq!(start.lon, a.lon);
        assert_eq!(end.lat, b.lat);
        assert_eq!(end.lon, b.lon);
    }

    #[test]
    fn interpolate_midpoint_on_equator() {
        let a = GeoCoord::from_lat_lon(0.0, 0.0);
        let b = GeoCoord::from_lat_lon(0.0, 10.0);
        let mid = interpolate_great_circle(&a, &b, 0.5);
        assert!((mid.lat - 0.0).abs() < 0.01);
        assert!((mid.lon - 5.0).abs() < 0.01);
    }

    // -- point_in_ring / point_in_polygon --

    #[test]
    fn point_inside_square() {
        let poly = square_polygon();
        let inside = GeoCoord::from_lat_lon(0.5, 0.5);
        assert!(point_in_polygon(&inside, &poly));
    }

    #[test]
    fn point_outside_square() {
        let poly = square_polygon();
        let outside = GeoCoord::from_lat_lon(2.0, 2.0);
        assert!(!point_in_polygon(&outside, &poly));
    }

    #[test]
    fn point_in_polygon_with_hole() {
        let poly = Polygon {
            exterior: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 4.0),
                GeoCoord::from_lat_lon(4.0, 4.0),
                GeoCoord::from_lat_lon(4.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 0.0),
            ],
            interiors: vec![vec![
                GeoCoord::from_lat_lon(1.0, 1.0),
                GeoCoord::from_lat_lon(1.0, 3.0),
                GeoCoord::from_lat_lon(3.0, 3.0),
                GeoCoord::from_lat_lon(3.0, 1.0),
                GeoCoord::from_lat_lon(1.0, 1.0),
            ]],
        };
        // Inside exterior, inside hole → false.
        let in_hole = GeoCoord::from_lat_lon(2.0, 2.0);
        assert!(!point_in_polygon(&in_hole, &poly));
        // Inside exterior, outside hole → true.
        let between = GeoCoord::from_lat_lon(0.5, 0.5);
        assert!(point_in_polygon(&between, &poly));
    }

    #[test]
    fn point_in_ring_degenerate() {
        // Ring with fewer than 3 points → always false.
        let ring = vec![GeoCoord::from_lat_lon(0.0, 0.0)];
        assert!(!point_in_ring(&GeoCoord::from_lat_lon(0.0, 0.0), &ring));
    }

    // -- geometry_contains_point --

    #[test]
    fn geometry_contains_point_polygon() {
        let g = Geometry::Polygon(square_polygon());
        assert!(g.contains_point(&GeoCoord::from_lat_lon(0.5, 0.5)));
        assert!(!g.contains_point(&GeoCoord::from_lat_lon(2.0, 2.0)));
    }

    #[test]
    fn geometry_contains_point_linestring() {
        let g = Geometry::LineString(LineString {
            coords: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(1.0, 1.0),
            ],
        });
        // LineStrings have zero area — cannot contain a point.
        assert!(!g.contains_point(&GeoCoord::from_lat_lon(0.5, 0.5)));
    }

    // -- segments_intersect --

    #[test]
    fn segments_crossing() {
        let a1 = GeoCoord::from_lat_lon(0.0, 0.0);
        let a2 = GeoCoord::from_lat_lon(1.0, 1.0);
        let b1 = GeoCoord::from_lat_lon(0.0, 1.0);
        let b2 = GeoCoord::from_lat_lon(1.0, 0.0);
        assert!(segments_intersect(&a1, &a2, &b1, &b2));
    }

    #[test]
    fn segments_parallel() {
        let a1 = GeoCoord::from_lat_lon(0.0, 0.0);
        let a2 = GeoCoord::from_lat_lon(1.0, 0.0);
        let b1 = GeoCoord::from_lat_lon(0.0, 1.0);
        let b2 = GeoCoord::from_lat_lon(1.0, 1.0);
        assert!(!segments_intersect(&a1, &a2, &b1, &b2));
    }

    #[test]
    fn segments_disjoint() {
        let a1 = GeoCoord::from_lat_lon(0.0, 0.0);
        let a2 = GeoCoord::from_lat_lon(0.0, 1.0);
        let b1 = GeoCoord::from_lat_lon(2.0, 0.0);
        let b2 = GeoCoord::from_lat_lon(2.0, 1.0);
        assert!(!segments_intersect(&a1, &a2, &b1, &b2));
    }

    // -- segment_intersection --

    #[test]
    fn segment_intersection_point() {
        let a1 = GeoCoord::from_lat_lon(0.0, 0.0);
        let a2 = GeoCoord::from_lat_lon(2.0, 2.0);
        let b1 = GeoCoord::from_lat_lon(0.0, 2.0);
        let b2 = GeoCoord::from_lat_lon(2.0, 0.0);
        let p = segment_intersection(&a1, &a2, &b1, &b2).unwrap();
        assert!((p.lat - 1.0).abs() < 1e-10);
        assert!((p.lon - 1.0).abs() < 1e-10);
    }

    #[test]
    fn segment_intersection_none() {
        let a1 = GeoCoord::from_lat_lon(0.0, 0.0);
        let a2 = GeoCoord::from_lat_lon(1.0, 0.0);
        let b1 = GeoCoord::from_lat_lon(0.0, 1.0);
        let b2 = GeoCoord::from_lat_lon(1.0, 1.0);
        assert!(segment_intersection(&a1, &a2, &b1, &b2).is_none());
    }

    // -- polygon_intersects_polygon --

    #[test]
    fn overlapping_polygons_intersect() {
        let a = square_polygon(); // (0,0)–(1,1)
        let b = Polygon {
            exterior: vec![
                GeoCoord::from_lat_lon(0.5, 0.5),
                GeoCoord::from_lat_lon(0.5, 1.5),
                GeoCoord::from_lat_lon(1.5, 1.5),
                GeoCoord::from_lat_lon(1.5, 0.5),
                GeoCoord::from_lat_lon(0.5, 0.5),
            ],
            interiors: vec![],
        };
        assert!(polygon_intersects_polygon(&a, &b));
    }

    #[test]
    fn disjoint_polygons_no_intersect() {
        let a = square_polygon();
        let b = Polygon {
            exterior: vec![
                GeoCoord::from_lat_lon(5.0, 5.0),
                GeoCoord::from_lat_lon(5.0, 6.0),
                GeoCoord::from_lat_lon(6.0, 6.0),
                GeoCoord::from_lat_lon(6.0, 5.0),
                GeoCoord::from_lat_lon(5.0, 5.0),
            ],
            interiors: vec![],
        };
        assert!(!polygon_intersects_polygon(&a, &b));
    }

    #[test]
    fn contained_polygon_intersects() {
        // Small polygon entirely inside the big one.
        let big = Polygon {
            exterior: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 10.0),
                GeoCoord::from_lat_lon(10.0, 10.0),
                GeoCoord::from_lat_lon(10.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 0.0),
            ],
            interiors: vec![],
        };
        let small = square_polygon();
        assert!(polygon_intersects_polygon(&big, &small));
    }

    // -- line_intersects_polygon --

    #[test]
    fn line_through_polygon() {
        let line = LineString {
            coords: vec![
                GeoCoord::from_lat_lon(0.5, -1.0),
                GeoCoord::from_lat_lon(0.5, 2.0),
            ],
        };
        let poly = square_polygon();
        assert!(line_intersects_polygon(&line, &poly));
    }

    #[test]
    fn line_outside_polygon() {
        let line = LineString {
            coords: vec![
                GeoCoord::from_lat_lon(5.0, 5.0),
                GeoCoord::from_lat_lon(5.0, 6.0),
            ],
        };
        let poly = square_polygon();
        assert!(!line_intersects_polygon(&line, &poly));
    }

    // -- distance --

    #[test]
    fn point_to_segment_distance_perpendicular() {
        let p = GeoCoord::from_lat_lon(1.0, 0.5);
        let a = GeoCoord::from_lat_lon(0.0, 0.0);
        let b = GeoCoord::from_lat_lon(0.0, 1.0);
        let d = point_to_segment_distance(&p, &a, &b);
        // ~111 km (1° of latitude at equator).
        assert!(d > 100_000.0);
        assert!(d < 120_000.0);
    }

    #[test]
    fn point_to_segment_distance_endpoint() {
        let p = GeoCoord::from_lat_lon(0.0, 2.0);
        let a = GeoCoord::from_lat_lon(0.0, 0.0);
        let b = GeoCoord::from_lat_lon(0.0, 1.0);
        let d = point_to_segment_distance(&p, &a, &b);
        // Nearest is endpoint b → 1° of longitude at equator ≈ 111 km.
        assert!(d > 100_000.0);
        assert!(d < 120_000.0);
    }

    #[test]
    fn point_to_line_distance_basic() {
        let p = GeoCoord::from_lat_lon(1.0, 0.5);
        let line = LineString {
            coords: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 1.0),
            ],
        };
        let d = point_to_line_distance(&p, &line);
        assert!(d > 100_000.0);
        assert!(d < 120_000.0);
    }

    #[test]
    fn point_to_line_distance_empty() {
        let p = GeoCoord::from_lat_lon(0.0, 0.0);
        let line = LineString { coords: vec![] };
        assert_eq!(point_to_line_distance(&p, &line), f64::INFINITY);
    }

    // -- nearest_point_on_line --

    #[test]
    fn nearest_point_on_line_perpendicular() {
        let p = GeoCoord::from_lat_lon(1.0, 0.5);
        let line = LineString {
            coords: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 1.0),
            ],
        };
        let result = nearest_point_on_line(&p, &line).unwrap();
        assert!((result.coord.lat - 0.0).abs() < 0.01);
        assert!((result.coord.lon - 0.5).abs() < 0.01);
        assert_eq!(result.segment_index, 0);
    }

    #[test]
    fn nearest_point_on_line_empty() {
        let p = GeoCoord::from_lat_lon(0.0, 0.0);
        let line = LineString { coords: vec![] };
        assert!(nearest_point_on_line(&p, &line).is_none());
    }

    // -- geometry_distance --

    #[test]
    fn geometry_distance_point_inside_polygon() {
        let pt = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(0.5, 0.5),
        });
        let poly = Geometry::Polygon(square_polygon());
        assert_eq!(geometry_distance(&pt, &poly), 0.0);
    }

    #[test]
    fn geometry_distance_disjoint_points() {
        let a = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(0.0, 0.0),
        });
        let b = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(0.0, 1.0),
        });
        let d = geometry_distance(&a, &b);
        assert!(d > 100_000.0); // ~111 km
    }

    // -- convex_hull --

    #[test]
    fn convex_hull_square() {
        let pts = vec![
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(0.0, 1.0),
            GeoCoord::from_lat_lon(1.0, 1.0),
            GeoCoord::from_lat_lon(1.0, 0.0),
            GeoCoord::from_lat_lon(0.5, 0.5), // interior point
        ];
        let hull = convex_hull(&pts);
        assert_eq!(
            hull.len(),
            4,
            "convex hull of a square should have 4 vertices"
        );
    }

    #[test]
    fn convex_hull_collinear() {
        let pts = vec![
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(0.0, 1.0),
            GeoCoord::from_lat_lon(0.0, 2.0),
        ];
        let hull = convex_hull(&pts);
        // Collinear points — hull degenerates.
        assert!(hull.len() <= 3);
    }

    #[test]
    fn convex_hull_too_few_points() {
        let pts = vec![GeoCoord::from_lat_lon(0.0, 0.0)];
        let hull = convex_hull(&pts);
        assert_eq!(hull.len(), 1);
    }

    #[test]
    fn convex_hull_ignores_non_finite_input() {
        let pts = vec![
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord {
                lat: f64::NAN,
                lon: 1.0,
                alt: 0.0,
            },
            GeoCoord {
                lat: 0.0,
                lon: f64::INFINITY,
                alt: 0.0,
            },
            GeoCoord::from_lat_lon(0.0, 1.0),
            GeoCoord::from_lat_lon(1.0, 1.0),
            GeoCoord::from_lat_lon(1.0, 0.0),
        ];

        let hull = convex_hull(&pts);

        assert_eq!(hull.len(), 4);
        assert!(hull
            .iter()
            .all(|coord| coord.lat.is_finite() && coord.lon.is_finite()));
    }

    // -- polylabel --

    #[test]
    fn polylabel_square() {
        let poly = square_polygon();
        let label = polylabel(&poly, 0.001);
        // Label should be near the centre.
        assert!(
            (label.lat - 0.5).abs() < 0.1,
            "lat {} not near 0.5",
            label.lat
        );
        assert!(
            (label.lon - 0.5).abs() < 0.1,
            "lon {} not near 0.5",
            label.lon
        );
    }

    #[test]
    fn polylabel_inside_polygon() {
        let poly = square_polygon();
        let label = polylabel(&poly, 0.001);
        assert!(
            point_in_polygon(&label, &poly),
            "polylabel should be inside the polygon"
        );
    }

    #[test]
    fn polylabel_tolerates_non_finite_precision() {
        let poly = square_polygon();
        let label = polylabel(&poly, f64::NAN);

        assert!(label.lat.is_finite());
        assert!(label.lon.is_finite());
    }

    #[test]
    fn polylabel_ignores_non_finite_vertices() {
        let mut poly = square_polygon();
        poly.exterior.insert(
            1,
            GeoCoord {
                lat: f64::NAN,
                lon: 0.5,
                alt: 0.0,
            },
        );
        poly.exterior.insert(
            3,
            GeoCoord {
                lat: 0.5,
                lon: f64::INFINITY,
                alt: 0.0,
            },
        );

        let label = polylabel(&poly, 0.001);

        assert!(label.lat.is_finite());
        assert!(label.lon.is_finite());
        assert!((label.lat - 0.5).abs() < 0.1);
        assert!((label.lon - 0.5).abs() < 0.1);
    }

    // -- clip_line_to_bbox --

    #[test]
    fn clip_line_fully_inside() {
        let line = LineString {
            coords: vec![
                GeoCoord::from_lat_lon(0.25, 0.25),
                GeoCoord::from_lat_lon(0.75, 0.75),
            ],
        };
        let bounds = GeoBounds::new(
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(1.0, 1.0),
        );
        let clipped = clip_line_to_bbox(&line, &bounds);
        assert_eq!(clipped.len(), 1);
        assert_eq!(clipped[0].len(), 2);
    }

    #[test]
    fn clip_line_fully_outside() {
        let line = LineString {
            coords: vec![
                GeoCoord::from_lat_lon(5.0, 5.0),
                GeoCoord::from_lat_lon(6.0, 6.0),
            ],
        };
        let bounds = GeoBounds::new(
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(1.0, 1.0),
        );
        let clipped = clip_line_to_bbox(&line, &bounds);
        assert!(clipped.is_empty());
    }

    #[test]
    fn clip_line_partial() {
        let line = LineString {
            coords: vec![
                GeoCoord::from_lat_lon(0.5, -0.5),
                GeoCoord::from_lat_lon(0.5, 0.5),
            ],
        };
        let bounds = GeoBounds::new(
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(1.0, 1.0),
        );
        let clipped = clip_line_to_bbox(&line, &bounds);
        assert_eq!(clipped.len(), 1);
        // Start should be clipped to bbox west edge.
        assert!((clipped[0][0].lon - 0.0).abs() < 1e-10);
    }

    // -- clip_polygon_to_bbox --

    #[test]
    fn clip_polygon_fully_inside() {
        let poly = Polygon {
            exterior: vec![
                GeoCoord::from_lat_lon(0.25, 0.25),
                GeoCoord::from_lat_lon(0.25, 0.75),
                GeoCoord::from_lat_lon(0.75, 0.75),
                GeoCoord::from_lat_lon(0.75, 0.25),
            ],
            interiors: vec![],
        };
        let bounds = GeoBounds::new(
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(1.0, 1.0),
        );
        let clipped = clip_polygon_to_bbox(&poly, &bounds);
        assert_eq!(clipped.len(), 4);
    }

    #[test]
    fn clip_polygon_fully_outside() {
        let poly = Polygon {
            exterior: vec![
                GeoCoord::from_lat_lon(5.0, 5.0),
                GeoCoord::from_lat_lon(5.0, 6.0),
                GeoCoord::from_lat_lon(6.0, 6.0),
                GeoCoord::from_lat_lon(6.0, 5.0),
            ],
            interiors: vec![],
        };
        let bounds = GeoBounds::new(
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(1.0, 1.0),
        );
        let clipped = clip_polygon_to_bbox(&poly, &bounds);
        assert!(clipped.is_empty());
    }

    // -- classify_rings --

    #[test]
    fn classify_rings_basic() {
        // CCW exterior.
        let exterior = vec![
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(0.0, 1.0),
            GeoCoord::from_lat_lon(1.0, 1.0),
            GeoCoord::from_lat_lon(1.0, 0.0),
        ];
        // CW hole.
        let hole = vec![
            GeoCoord::from_lat_lon(0.25, 0.25),
            GeoCoord::from_lat_lon(0.75, 0.25),
            GeoCoord::from_lat_lon(0.75, 0.75),
            GeoCoord::from_lat_lon(0.25, 0.75),
        ];
        let rings = vec![exterior, hole];
        let polys = classify_rings(&rings);
        assert_eq!(polys.len(), 1);
        assert_eq!(polys[0].interiors.len(), 1);
    }

    #[test]
    fn classify_rings_two_exteriors() {
        let ext1 = vec![
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(0.0, 1.0),
            GeoCoord::from_lat_lon(1.0, 1.0),
            GeoCoord::from_lat_lon(1.0, 0.0),
        ];
        let ext2 = vec![
            GeoCoord::from_lat_lon(5.0, 5.0),
            GeoCoord::from_lat_lon(5.0, 6.0),
            GeoCoord::from_lat_lon(6.0, 6.0),
            GeoCoord::from_lat_lon(6.0, 5.0),
        ];
        let polys = classify_rings(&[ext1, ext2]);
        assert_eq!(polys.len(), 2);
    }

    // -- distance_to trait extension --

    #[test]
    fn distance_to_between_geometries() {
        let a = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(0.0, 0.0),
        });
        let b = Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(1.0, 0.0),
        });
        let d = a.distance_to(&b);
        assert!(d > 100_000.0); // ~111 km
        assert!(d < 120_000.0);
    }
}
