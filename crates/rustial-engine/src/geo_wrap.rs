//! Geographic wrap/normalization helpers.

use rustial_math::GeoCoord;

/// Wrap longitude into the canonical `[-180, 180)` degree range.
#[inline]
pub fn wrap_lon_180(lon: f64) -> f64 {
    ((lon + 180.0).rem_euclid(360.0)) - 180.0
}

/// Compute a `to_lon` value (equivalent modulo 360) that is closest to `from_lon`.
///
/// This matches the "shortest path" longitude behavior used by Mapbox/MapLibre
/// camera animations when crossing the antimeridian.
#[inline]
pub fn shortest_lon_target(from_lon: f64, to_lon: f64) -> f64 {
    let from = wrap_lon_180(from_lon);
    let to = wrap_lon_180(to_lon);

    // delta in [-180, 180]
    let mut d = (to - from).rem_euclid(360.0);
    if d > 180.0 {
        d -= 360.0;
    }
    from + d
}

/// Build a great-circle polyline from `from` to `to` sampled at `samples`
/// equally-spaced points (inclusive of both endpoints).
///
/// Uses spherical linear interpolation so the polyline follows the
/// geodesic on a unit sphere, which is what camera animations (fly_to /
/// ease_to) effectively trace in screen space.  Suitable for feeding to
/// [`MapState::set_prefetch_route`](crate::MapState::set_prefetch_route).
///
/// `samples` is clamped to at least `2`.  Coincident endpoints return a
/// two-point polyline `[from, to]`.
pub fn great_circle_polyline(from: GeoCoord, to: GeoCoord, samples: usize) -> Vec<GeoCoord> {
    let samples = samples.max(2);
    let from_lat = from.lat.to_radians();
    let from_lon = from.lon.to_radians();
    let to_lat = to.lat.to_radians();
    let to_lon = to.lon.to_radians();

    // Angular distance along the great circle.
    let cos_d =
        from_lat.sin() * to_lat.sin() + from_lat.cos() * to_lat.cos() * (to_lon - from_lon).cos();
    let d = cos_d.clamp(-1.0, 1.0).acos();

    // Degenerate (coincident) endpoints -- just return the start and end.
    if d.abs() < 1e-9 {
        return vec![from, to];
    }

    let sin_d = d.sin();
    let mut route = Vec::with_capacity(samples);
    for i in 0..samples {
        let f = i as f64 / (samples - 1) as f64;
        let a = ((1.0 - f) * d).sin() / sin_d;
        let b = (f * d).sin() / sin_d;
        let x = a * from_lat.cos() * from_lon.cos() + b * to_lat.cos() * to_lon.cos();
        let y = a * from_lat.cos() * from_lon.sin() + b * to_lat.cos() * to_lon.sin();
        let z = a * from_lat.sin() + b * to_lat.sin();
        let lat = z.atan2((x * x + y * y).sqrt()).to_degrees();
        let lon = y.atan2(x).to_degrees();
        route.push(GeoCoord::from_lat_lon(lat, lon));
    }
    route
}
