//! Geodesic calculations on an ellipsoid using Vincenty formulae.
//!
//! This module solves the two classical geodesic problems on an oblate
//! ellipsoid:
//!
//! | Problem | Function | Description |
//! |---------|----------|-------------|
//! | **Inverse** | [`geodesic_distance`] | Distance and azimuths between two points. |
//! | **Direct** | [`geodesic_destination`] | Destination given start, azimuth, distance. |
//!
//! The default helpers operate on WGS-84; the `_on` variants accept any
//! [`Ellipsoid`].
//!
//! # Algorithm
//!
//! Both solvers implement the iterative Vincenty formulae as described in:
//!
//! > T. Vincenty, "Direct and Inverse Solutions of Geodesics on the Ellipsoid
//! > with Application of Nested Equations", *Survey Review* **23**(176),
//! > April 1975, pp. 88–93.
//!
//! # Numerical behavior
//!
//! - **Accuracy:** sub-millimeter for all well-conditioned pairs on WGS-84.
//! - **Convergence:** up to [`MAX_ITERATIONS`] (200) iterations with a
//!   tolerance of 1 × 10⁻¹² radians (~0.006 mm on Earth).
//! - **Near-antipodal robustness:** when Vincenty does not converge (typically
//!   near antipodes), the inverse/direct solvers fall back to a robust
//!   spherical geodesic approximation on the ellipsoid's mean radius.
//!   This avoids hard failures for global datasets while preserving the
//!   high-accuracy Vincenty path for the well-conditioned majority.
//! - **Non-finite input:** NaN/infinite latitude, longitude, azimuth, or
//!   distance is rejected up front with [`GeodesicError::NonFiniteInput`].
//! - **Coincident points:** detected early (sin σ < 10⁻¹⁵) and return
//!   distance = 0, azimuths = 0.
//! - **Equatorial paths:** the cos²α ≈ 0 guard prevents division-by-zero
//!   when both points lie on the equator.
//!
//! # Altitude
//!
//! Altitude (`alt`) is **not** used in the geodesic computation.  The direct
//! solver copies the start point's altitude to the destination unchanged.

use crate::math::coord::GeoCoord;
use crate::math::ellipsoid::Ellipsoid;
use std::f64::consts::PI;
use thiserror::Error;

// ---------------------------------------------------------------------------
// Error and result types
// ---------------------------------------------------------------------------

/// Error returned by the geodesic solvers.
///
/// The two failure causes are kept distinct on purpose: invalid input is a
/// caller bug and must never be reported as the (legitimate, data-dependent)
/// near-antipodal convergence failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum GeodesicError {
    /// A latitude, longitude, azimuth, or distance was NaN or infinite.
    ///
    /// Rejected up front so non-finite values never enter the Vincenty loop,
    /// where they would burn all `MAX_ITERATIONS` and masquerade as a
    /// convergence failure.
    #[error("geodesic input must be finite (got NaN or infinity)")]
    NonFiniteInput,
    /// The Vincenty iteration did not settle within the iteration budget.
    ///
    /// Typically occurs for near-antipodal point pairs where the iteration
    /// oscillates.
    #[error(
        "Vincenty iteration did not converge after {iterations} iterations (near-antipodal points)"
    )]
    DidNotConverge {
        /// Number of iterations attempted before giving up.
        iterations: u32,
    },
}

/// Result of the inverse geodesic problem.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GeodesicResult {
    /// Distance between the two points in meters.
    pub distance: f64,
    /// Forward azimuth at the start point, in radians (0 = north, clockwise).
    pub azimuth_start: f64,
    /// Forward azimuth at the end point, in radians.
    pub azimuth_end: f64,
}

// ---------------------------------------------------------------------------
// Iteration parameters
// ---------------------------------------------------------------------------

/// Maximum Vincenty iterations before declaring non-convergence.
const MAX_ITERATIONS: u32 = 200;

/// Convergence threshold in radians (~0.006 mm on Earth's surface).
const CONVERGENCE: f64 = 1e-12;

/// Tiny angular threshold used to detect bearing singularities.
const ANGULAR_EPSILON: f64 = 1e-15;

// ---------------------------------------------------------------------------
// Longitude normalization helpers
// ---------------------------------------------------------------------------

/// Normalize a radian delta-longitude into `[-π, π]`.
///
/// Ensures the inverse solve always follows the shortest (antimeridian-aware)
/// great-elliptic path between the two points.
///
/// Callers guarantee finite input (validated in the public solvers). The
/// previous `while` loops ran O(|lambda| / 2π) iterations, so a huge finite
/// longitude could stall; `rem_euclid` is O(1) for any finite value.
#[inline]
fn normalize_delta_lon_radians(lambda: f64) -> f64 {
    // Shift so the target range starts at 0, wrap into [0, 2π), shift back.
    let wrapped = (lambda + PI).rem_euclid(2.0 * PI) - PI;
    // rem_euclid yields the half-open [-π, π); fold -π onto +π so the
    // antimeridian has a single canonical representation.
    if wrapped == -PI {
        PI
    } else {
        wrapped
    }
}

/// Wrap a degree longitude into `[-180, 180]`.
///
/// Used by the direct solver to keep the output coordinate in the canonical
/// geographic range.
///
/// Callers guarantee finite input (validated in the public solvers), so this
/// is O(1) bounded arithmetic instead of the previous unbounded `while` loops.
#[inline]
fn wrap_lon_degrees(lon: f64) -> f64 {
    // Same shift/wrap/shift scheme as `normalize_delta_lon_radians`.
    let wrapped = (lon + 180.0).rem_euclid(360.0) - 180.0;
    // Fold -180 onto +180 so the antimeridian has one canonical value.
    if wrapped == -180.0 {
        180.0
    } else {
        wrapped
    }
}

#[inline]
fn normalize_azimuth_radians(azimuth: f64) -> f64 {
    azimuth.rem_euclid(2.0 * PI)
}

#[inline]
fn mean_ellipsoid_radius_m(ellipsoid: &Ellipsoid) -> f64 {
    // Mean-radius fallback keeps the robust path ellipsoid-aware without
    // introducing an additional heavy geodesic solver dependency.
    (2.0 * ellipsoid.a + ellipsoid.b) / 3.0
}

fn inverse_spherical_fallback(
    from: &GeoCoord,
    to: &GeoCoord,
    ellipsoid: &Ellipsoid,
) -> GeodesicResult {
    let phi1 = from.lat.to_radians();
    let phi2 = to.lat.to_radians();
    let lambda = normalize_delta_lon_radians((to.lon - from.lon).to_radians());
    let radius = mean_ellipsoid_radius_m(ellipsoid);

    let dphi = phi2 - phi1;
    // Haversine stays well-conditioned for short and near-antipodal arcs.
    let hav = (dphi * 0.5).sin().powi(2) + phi1.cos() * phi2.cos() * (lambda * 0.5).sin().powi(2);
    let central = 2.0 * hav.sqrt().atan2((1.0 - hav).max(0.0).sqrt());
    let distance = radius * central;

    let y1 = lambda.sin() * phi2.cos();
    let x1 = phi1.cos() * phi2.sin() - phi1.sin() * phi2.cos() * lambda.cos();
    let azimuth_start = if y1.abs() < ANGULAR_EPSILON && x1.abs() < ANGULAR_EPSILON {
        0.0
    } else {
        normalize_azimuth_radians(y1.atan2(x1))
    };

    let y2 = (-lambda).sin() * phi1.cos();
    let x2 = phi2.cos() * phi1.sin() - phi2.sin() * phi1.cos() * (-lambda).cos();
    let reverse_at_end = if y2.abs() < ANGULAR_EPSILON && x2.abs() < ANGULAR_EPSILON {
        PI
    } else {
        y2.atan2(x2)
    };
    let azimuth_end = normalize_azimuth_radians(reverse_at_end + PI);

    GeodesicResult {
        distance,
        azimuth_start,
        azimuth_end,
    }
}

fn destination_spherical_fallback(
    from: &GeoCoord,
    azimuth: f64,
    distance: f64,
    ellipsoid: &Ellipsoid,
) -> GeoCoord {
    let radius = mean_ellipsoid_radius_m(ellipsoid).max(f64::EPSILON);
    let phi1 = from.lat.to_radians();
    let lambda1 = from.lon.to_radians();
    let delta = distance / radius;
    let (sin_delta, cos_delta) = delta.sin_cos();
    let (sin_phi1, cos_phi1) = phi1.sin_cos();
    let (sin_az, cos_az) = azimuth.sin_cos();

    // Great-circle direct formulas; stable for very long distances.
    let sin_phi2 = (sin_phi1 * cos_delta + cos_phi1 * sin_delta * cos_az).clamp(-1.0, 1.0);
    let phi2 = sin_phi2.asin();
    let lambda_delta = (sin_az * sin_delta * cos_phi1).atan2(cos_delta - sin_phi1 * sin_phi2);
    let lon2 = wrap_lon_degrees((lambda1 + lambda_delta).to_degrees());

    GeoCoord::new(phi2.to_degrees(), lon2, from.alt)
}

// ---------------------------------------------------------------------------
// Inverse problem (distance + azimuths)
// ---------------------------------------------------------------------------

/// Compute the geodesic distance and azimuths between two geographic
/// coordinates on the WGS-84 ellipsoid using the Vincenty inverse formula.
///
/// # Errors
///
/// - [`GeodesicError::NonFiniteInput`] if any latitude/longitude is NaN or infinite.
///
/// For finite inputs this function now returns a robust fallback result when
/// Vincenty does not converge near antipodes.
pub fn geodesic_distance(from: &GeoCoord, to: &GeoCoord) -> Result<GeodesicResult, GeodesicError> {
    geodesic_distance_on(from, to, &Ellipsoid::WGS84)
}

/// Compute the geodesic distance on an arbitrary ellipsoid.
///
/// See [`geodesic_distance`] for behavioral details.
pub fn geodesic_distance_on(
    from: &GeoCoord,
    to: &GeoCoord,
    ellipsoid: &Ellipsoid,
) -> Result<GeodesicResult, GeodesicError> {
    // Validate at the trust boundary: everything below assumes finite input,
    // so longitude normalization can stay pure arithmetic.
    if !(from.lat.is_finite() && from.lon.is_finite() && to.lat.is_finite() && to.lon.is_finite()) {
        return Err(GeodesicError::NonFiniteInput);
    }

    let a = ellipsoid.a;
    let f = ellipsoid.f;
    let b = ellipsoid.b;

    // --- Reduced latitudes (parametric latitude on the auxiliary sphere) ---
    let u1 = ((1.0 - f) * from.lat.to_radians().tan()).atan();
    let u2 = ((1.0 - f) * to.lat.to_radians().tan()).atan();
    let (sin_u1, cos_u1) = u1.sin_cos();
    let (sin_u2, cos_u2) = u2.sin_cos();

    // Difference in longitude on the auxiliary sphere, normalized to [-π, π].
    let l = normalize_delta_lon_radians((to.lon - from.lon).to_radians());
    let mut lambda = l;

    let mut sin_sigma;
    let mut cos_sigma;
    let mut sigma;
    let mut sin_alpha;
    let mut cos2_alpha;
    let mut cos_2sigma_m;

    // --- Vincenty iteration ---
    for i in 0..MAX_ITERATIONS {
        let (sin_lambda, cos_lambda) = lambda.sin_cos();

        // Eq. (14): sin σ
        sin_sigma = ((cos_u2 * sin_lambda).powi(2)
            + (cos_u1 * sin_u2 - sin_u1 * cos_u2 * cos_lambda).powi(2))
        .sqrt();

        // Vincenty's `sin_sigma` can underflow both for truly coincident
        // points and for degenerate antipodal configurations (e.g. equatorial
        // points separated by 180°). Delegate this singular case to the
        // robust fallback instead of forcing a zero-distance return.
        if sin_sigma < 1e-15 {
            return Ok(inverse_spherical_fallback(from, to, ellipsoid));
        }

        // Eq. (15): cos σ
        cos_sigma = sin_u1 * sin_u2 + cos_u1 * cos_u2 * cos_lambda;
        // Eq. (16): σ
        sigma = sin_sigma.atan2(cos_sigma);

        // Eq. (17): sin α  (α = azimuth of the geodesic at the equator)
        sin_alpha = cos_u1 * cos_u2 * sin_lambda / sin_sigma;
        cos2_alpha = 1.0 - sin_alpha * sin_alpha;

        // Eq. (18): cos 2σ_m — guarded for equatorial paths (cos²α ≈ 0).
        cos_2sigma_m = if cos2_alpha.abs() < 1e-15 {
            0.0
        } else {
            cos_sigma - 2.0 * sin_u1 * sin_u2 / cos2_alpha
        };

        // Eq. (10): C
        let c = f / 16.0 * cos2_alpha * (4.0 + f * (4.0 - 3.0 * cos2_alpha));

        // Eq. (11): updated λ
        let lambda_prev = lambda;
        lambda = l
            + (1.0 - c)
                * f
                * sin_alpha
                * (sigma
                    + c * sin_sigma
                        * (cos_2sigma_m
                            + c * cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)));

        if (lambda - lambda_prev).abs() < CONVERGENCE {
            // --- Converged: compute final distance and azimuths ---

            // Eq. (3): u²
            let u_sq = cos2_alpha * (a * a - b * b) / (b * b);
            // Eq. (3): A
            let cap_a =
                1.0 + u_sq / 16384.0 * (4096.0 + u_sq * (-768.0 + u_sq * (320.0 - 175.0 * u_sq)));
            // Eq. (4): B
            let cap_b = u_sq / 1024.0 * (256.0 + u_sq * (-128.0 + u_sq * (74.0 - 47.0 * u_sq)));

            // Eq. (6): Δσ
            let delta_sigma = cap_b
                * sin_sigma
                * (cos_2sigma_m
                    + cap_b / 4.0
                        * (cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)
                            - cap_b / 6.0
                                * cos_2sigma_m
                                * (-3.0 + 4.0 * sin_sigma * sin_sigma)
                                * (-3.0 + 4.0 * cos_2sigma_m * cos_2sigma_m)));

            // Eq. (19): geodesic distance
            let distance = b * cap_a * (sigma - delta_sigma);

            // Eq. (20) & (21): forward azimuths, normalized to [0, 2π).
            let (sin_lam, cos_lam) = lambda.sin_cos();
            let az_start = (cos_u2 * sin_lam).atan2(cos_u1 * sin_u2 - sin_u1 * cos_u2 * cos_lam);
            let az_end = (cos_u1 * sin_lam).atan2(-sin_u1 * cos_u2 + cos_u1 * sin_u2 * cos_lam);

            return Ok(GeodesicResult {
                distance,
                azimuth_start: (az_start + 2.0 * PI) % (2.0 * PI),
                azimuth_end: (az_end + 2.0 * PI) % (2.0 * PI),
            });
        }

        if i == MAX_ITERATIONS - 1 {
            // Vincenty failed (usually near antipodes). Switch to a robust
            // spherical fallback so queries stay usable for global datasets.
            return Ok(inverse_spherical_fallback(from, to, ellipsoid));
        }
    }

    Ok(inverse_spherical_fallback(from, to, ellipsoid))
}

// ---------------------------------------------------------------------------
// Direct problem (destination from azimuth + distance)
// ---------------------------------------------------------------------------

/// Solve the direct geodesic problem: given a start point, azimuth (radians,
/// 0 = north, clockwise), and distance (meters), compute the destination
/// point on the WGS-84 ellipsoid.
///
/// # Errors
///
/// - [`GeodesicError::NonFiniteInput`] if the start latitude/longitude,
///   `azimuth`, or `distance` is NaN or infinite.
///
/// For finite inputs this function now returns a robust fallback result when
/// Vincenty's direct iteration fails to converge.
pub fn geodesic_destination(
    from: &GeoCoord,
    azimuth: f64,
    distance: f64,
) -> Result<GeoCoord, GeodesicError> {
    geodesic_destination_on(from, azimuth, distance, &Ellipsoid::WGS84)
}

/// Solve the direct geodesic problem on an arbitrary ellipsoid.
///
/// See [`geodesic_destination`] for behavioral details.
pub fn geodesic_destination_on(
    from: &GeoCoord,
    azimuth: f64,
    distance: f64,
    ellipsoid: &Ellipsoid,
) -> Result<GeoCoord, GeodesicError> {
    // Validate before the zero-distance fast path so a NaN start point is
    // never echoed back as a "successful" destination.
    if !(from.lat.is_finite()
        && from.lon.is_finite()
        && azimuth.is_finite()
        && distance.is_finite())
    {
        return Err(GeodesicError::NonFiniteInput);
    }

    // Zero-distance fast path: return the start point unchanged.
    if distance.abs() < 1e-15 {
        return Ok(*from);
    }

    let a = ellipsoid.a;
    let f = ellipsoid.f;
    let b = ellipsoid.b;

    let (sin_az, cos_az) = azimuth.sin_cos();
    let tan_u1 = (1.0 - f) * from.lat.to_radians().tan();
    let cos_u1 = 1.0 / (1.0 + tan_u1 * tan_u1).sqrt();
    let sin_u1 = tan_u1 * cos_u1;

    // σ₁ = angular distance on the sphere from the equator to the start.
    let sigma1 = tan_u1.atan2(cos_az);
    let sin_alpha = cos_u1 * sin_az;
    let cos2_alpha = 1.0 - sin_alpha * sin_alpha;

    // u² and series coefficients A, B (same as inverse).
    let u_sq = cos2_alpha * (a * a - b * b) / (b * b);
    let cap_a = 1.0 + u_sq / 16384.0 * (4096.0 + u_sq * (-768.0 + u_sq * (320.0 - 175.0 * u_sq)));
    let cap_b = u_sq / 1024.0 * (256.0 + u_sq * (-128.0 + u_sq * (74.0 - 47.0 * u_sq)));

    // Initial estimate of σ (angular distance on the auxiliary sphere).
    let mut sigma = distance / (b * cap_a);

    // --- Vincenty iteration for σ ---
    for i in 0..MAX_ITERATIONS {
        let cos_2sigma_m = (2.0 * sigma1 + sigma).cos();
        let sin_sigma = sigma.sin();
        let cos_sigma = sigma.cos();

        let delta_sigma = cap_b
            * sin_sigma
            * (cos_2sigma_m
                + cap_b / 4.0
                    * (cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)
                        - cap_b / 6.0
                            * cos_2sigma_m
                            * (-3.0 + 4.0 * sin_sigma * sin_sigma)
                            * (-3.0 + 4.0 * cos_2sigma_m * cos_2sigma_m)));

        let sigma_prev = sigma;
        sigma = distance / (b * cap_a) + delta_sigma;

        if (sigma - sigma_prev).abs() < CONVERGENCE {
            // --- Converged: compute destination lat/lon ---
            let sin_sigma = sigma.sin();
            let cos_sigma = sigma.cos();
            let cos_2sigma_m = (2.0 * sigma1 + sigma).cos();

            let lat2 = (sin_u1 * cos_sigma + cos_u1 * sin_sigma * cos_az).atan2(
                (1.0 - f)
                    * (sin_alpha * sin_alpha
                        + (sin_u1 * sin_sigma - cos_u1 * cos_sigma * cos_az).powi(2))
                    .sqrt(),
            );

            let lambda =
                (sin_sigma * sin_az).atan2(cos_u1 * cos_sigma - sin_u1 * sin_sigma * cos_az);
            let c = f / 16.0 * cos2_alpha * (4.0 + f * (4.0 - 3.0 * cos2_alpha));
            let l = lambda
                - (1.0 - c)
                    * f
                    * sin_alpha
                    * (sigma
                        + c * sin_sigma
                            * (cos_2sigma_m
                                + c * cos_sigma * (-1.0 + 2.0 * cos_2sigma_m * cos_2sigma_m)));

            let lon2 = wrap_lon_degrees((from.lon.to_radians() + l).to_degrees());

            return Ok(GeoCoord::new(lat2.to_degrees(), lon2, from.alt));
        }

        if i == MAX_ITERATIONS - 1 {
            // Direct Vincenty non-convergence is rare, but we still provide a
            // robust fallback so long-haul routes never fail hard.
            return Ok(destination_spherical_fallback(
                from, azimuth, distance, ellipsoid,
            ));
        }
    }

    Ok(destination_spherical_fallback(
        from, azimuth, distance, ellipsoid,
    ))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -- Inverse: basic cases ---------------------------------------------

    #[test]
    fn same_point_zero_distance() {
        let p = GeoCoord::from_lat_lon(45.0, 10.0);
        let result = geodesic_distance(&p, &p).unwrap();
        assert!(result.distance < 1e-6);
    }

    #[test]
    fn known_distance_london_paris() {
        // London (51.5074 N, 0.1278 W) to Paris (48.8566 N, 2.3522 E)
        // Vincenty gives ~343.5 km.
        let london = GeoCoord::from_lat_lon(51.5074, -0.1278);
        let paris = GeoCoord::from_lat_lon(48.8566, 2.3522);
        let result = geodesic_distance(&london, &paris).unwrap();
        assert!((result.distance - 343_500.0).abs() < 1500.0);
    }

    #[test]
    fn equatorial_points() {
        // 1 degree along the equator ~ 111,319 m.
        let a = GeoCoord::from_lat_lon(0.0, 0.0);
        let b = GeoCoord::from_lat_lon(0.0, 1.0);
        let result = geodesic_distance(&a, &b).unwrap();
        assert!((result.distance - 111_319.0).abs() < 100.0);
    }

    // -- Inverse: symmetry ------------------------------------------------

    #[test]
    fn inverse_is_symmetric() {
        let a = GeoCoord::from_lat_lon(40.0, -74.0);
        let b = GeoCoord::from_lat_lon(51.5, -0.1);
        let ab = geodesic_distance(&a, &b).unwrap();
        let ba = geodesic_distance(&b, &a).unwrap();
        assert!((ab.distance - ba.distance).abs() < 1e-6);
    }

    // -- Inverse: antimeridian --------------------------------------------

    #[test]
    fn inverse_crosses_antimeridian_short_path() {
        let a = GeoCoord::from_lat_lon(10.0, 179.0);
        let b = GeoCoord::from_lat_lon(10.0, -179.0);
        let result = geodesic_distance(&a, &b).unwrap();
        // Should follow the short dateline crossing (~220 km), not almost full globe.
        assert!(result.distance > 100_000.0);
        assert!(result.distance < 500_000.0);
    }

    // -- Inverse: near-antipodal robustness -------------------------------

    #[test]
    fn near_antipodal_returns_robust_result() {
        let a = GeoCoord::from_lat_lon(0.0, 0.0);
        let b = GeoCoord::from_lat_lon(0.5, 179.7);
        let result = geodesic_distance(&a, &b);
        assert!(result.is_ok());
        let r = result.unwrap();
        assert!(r.distance > 1e7);
        assert!(r.azimuth_start.is_finite());
        assert!(r.azimuth_end.is_finite());
    }

    #[test]
    fn exact_antipodal_returns_robust_result() {
        let a = GeoCoord::from_lat_lon(0.0, 0.0);
        let b = GeoCoord::from_lat_lon(0.0, 180.0);
        let result = geodesic_distance(&a, &b).unwrap();
        // Half circumference on mean Earth radius is about 20,015 km.
        assert!(
            result.distance > 19_000_000.0,
            "antipodal fallback distance unexpectedly small: {}",
            result.distance
        );
        assert!(result.distance < 21_000_000.0);
        assert!(result.azimuth_start.is_finite());
        assert!(result.azimuth_end.is_finite());
    }

    // -- Direct: basic cases ----------------------------------------------

    #[test]
    fn direct_roundtrip() {
        let start = GeoCoord::from_lat_lon(40.0, -74.0);
        let azimuth = 0.8; // ~45.8 degrees
        let dist = 500_000.0; // 500 km

        let dest = geodesic_destination(&start, azimuth, dist).unwrap();
        let inv = geodesic_distance(&start, &dest).unwrap();
        assert!((inv.distance - dist).abs() < 0.01);
    }

    #[test]
    fn direct_due_north() {
        let start = GeoCoord::from_lat_lon(0.0, 0.0);
        let dest = geodesic_destination(&start, 0.0, 1_000_000.0).unwrap();
        // Should be roughly 9.04 degrees north.
        assert!(dest.lat > 8.0 && dest.lat < 10.0);
        assert!(dest.lon.abs() < 0.001);
    }

    // -- Direct: zero distance --------------------------------------------

    #[test]
    fn direct_zero_distance_returns_start() {
        let start = GeoCoord::from_lat_lon(35.0, 139.0);
        let dest = geodesic_destination(&start, 1.23, 0.0).unwrap();
        assert!((dest.lat - start.lat).abs() < 1e-12);
        assert!((dest.lon - start.lon).abs() < 1e-12);
    }

    // -- Direct: longitude wrapping ---------------------------------------

    #[test]
    fn direct_wraps_longitude_range() {
        let start = GeoCoord::from_lat_lon(0.0, 179.8);
        let dest = geodesic_destination(&start, PI / 2.0, 100_000.0).unwrap();
        assert!((-180.0..=180.0).contains(&dest.lon));
    }

    // -- Altitude passthrough ---------------------------------------------

    #[test]
    fn altitude_passthrough_inverse() {
        let a = GeoCoord::new(0.0, 0.0, 1234.5);
        let b = GeoCoord::new(1.0, 1.0, 9999.0);
        let result = geodesic_distance(&a, &b).unwrap();
        // Altitude must not affect the distance calculation.
        let a0 = GeoCoord::from_lat_lon(0.0, 0.0);
        let b0 = GeoCoord::from_lat_lon(1.0, 1.0);
        let result0 = geodesic_distance(&a0, &b0).unwrap();
        assert!((result.distance - result0.distance).abs() < 1e-6);
    }

    #[test]
    fn altitude_passthrough_direct() {
        let start = GeoCoord::new(0.0, 0.0, 500.0);
        let dest = geodesic_destination(&start, 0.0, 100_000.0).unwrap();
        assert!((dest.alt - 500.0).abs() < 1e-12);
    }

    // -- Input validation -------------------------------------------------

    /// Bypasses `GeoCoord::new`'s debug range asserts so tests can feed the
    /// solvers the same unvalidated values a release build could receive
    /// through the public fields.
    fn raw(lat: f64, lon: f64) -> GeoCoord {
        GeoCoord { lat, lon, alt: 0.0 }
    }

    #[test]
    fn inverse_rejects_non_finite_input() {
        let ok = GeoCoord::from_lat_lon(0.0, 0.0);
        for bad in [raw(f64::NAN, 0.0), raw(0.0, f64::INFINITY)] {
            assert_eq!(
                geodesic_distance(&ok, &bad),
                Err(GeodesicError::NonFiniteInput)
            );
            assert_eq!(
                geodesic_distance(&bad, &ok),
                Err(GeodesicError::NonFiniteInput)
            );
        }
    }

    #[test]
    fn direct_rejects_non_finite_input() {
        let ok = GeoCoord::from_lat_lon(0.0, 0.0);
        // Zero distance must not bypass validation via the fast path.
        let nan_start = raw(f64::NAN, 0.0);
        assert_eq!(
            geodesic_destination(&nan_start, 0.0, 0.0),
            Err(GeodesicError::NonFiniteInput)
        );
        assert_eq!(
            geodesic_destination(&ok, f64::NAN, 1.0),
            Err(GeodesicError::NonFiniteInput)
        );
        assert_eq!(
            geodesic_destination(&ok, 0.0, f64::INFINITY),
            Err(GeodesicError::NonFiniteInput)
        );
    }

    // -- Bounded longitude wrapping ---------------------------------------

    #[test]
    fn huge_finite_longitude_wraps_in_constant_time() {
        // The old while-loop wrapping would effectively never terminate here.
        let lon = wrap_lon_degrees(1e300);
        assert!((-180.0..=180.0).contains(&lon));
        let d = normalize_delta_lon_radians(1e300);
        assert!(d > -PI - 1e-12 && d <= PI + 1e-12);

        let a = raw(10.0, 1e300);
        let b = GeoCoord::from_lat_lon(10.0, 0.0);
        assert!(geodesic_distance(&a, &b).is_ok());
    }

    #[test]
    fn wrapping_folds_lower_bound_to_upper() {
        assert!((normalize_delta_lon_radians(3.0 * PI) - PI).abs() < 1e-12);
        assert!((normalize_delta_lon_radians(-PI) - PI).abs() < 1e-12);
        assert!((wrap_lon_degrees(-180.0) - 180.0).abs() < 1e-12);
        assert!((wrap_lon_degrees(540.0) - 180.0).abs() < 1e-12);
        assert!((wrap_lon_degrees(-190.0) - 170.0).abs() < 1e-12);
    }

    #[test]
    fn direct_across_antimeridian_lands_on_other_side() {
        let start = GeoCoord::from_lat_lon(0.0, 179.9);
        let dest = geodesic_destination(&start, PI / 2.0, 50_000.0).unwrap();
        assert!(dest.lon < -179.0 && dest.lon >= -180.0);
    }
}
