//! Equal Earth projection (Šavrič, Patterson, Jenny 2018).
//!
//! # Overview
//!
//! Equal Earth is an *equal-area pseudocylindrical* projection designed
//! to display the entire world in a pleasing rectangular frame while
//! strictly preserving areas. Published in 2018 as an alternative to
//! Robinson and Winkel-Tripel (both *compromise* projections that
//! distort area), it has become popular with cartographers producing
//! global thematic maps.
//!
//! Reference: Šavrič, B., Patterson, T., & Jenny, B. (2018). *"The
//! Equal Earth map projection."* International Journal of Geographical
//! Information Science.
//!
//! # Formulae (spherical)
//!
//! ```text
//!     M  = sqrt(3) / 2
//!     θ  = asin(M · sin φ)
//!     y  = θ · (A1 + A2·θ² + θ⁶·(A3 + A4·θ²))
//!     x  = λ · cos θ / (M · (A1 + 3·A2·θ² + θ⁶·(7·A3 + 9·A4·θ²)))
//!     x, y are then scaled by R (equatorial radius).
//! ```
//!
//! with `A1 = 1.340264`, `A2 = −0.081106`, `A3 = 0.000893`,
//! `A4 = 0.003796`. Inverse uses a Newton iteration on `θ`.
//!
//! Altitude passes through unchanged.
//!
//! # When to use
//!
//! - Global equal-area thematic maps (population density, biomass,
//!   election results, epidemiology).
//! - Any world-extent visualisation where Mercator's area distortion
//!   is misleading.
//!
//! # Validity
//!
//! The full globe `±90° lat`, `±180° lon` is in the valid domain.

use crate::math::coord::{GeoCoord, WorldCoord};
use crate::math::ellipsoid::Ellipsoid;
use crate::math::projection::Projection;

/// Equal Earth projection — equal-area pseudocylindrical.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EqualEarth;

// Published polynomial coefficients.
const A1: f64 = 1.340264;
const A2: f64 = -0.081106;
const A3: f64 = 0.000_893;
const A4: f64 = 0.003_796;
// M = sqrt(3) / 2.
const M: f64 = 0.866_025_403_784_438_6;

/// Forward parametric term:
/// `theta · (A1 + A2 θ² + θ⁶ (A3 + A4 θ²))`.
#[inline]
fn y_of_theta(theta: f64) -> f64 {
    let t2 = theta * theta;
    let t6 = t2 * t2 * t2;
    theta * (A1 + A2 * t2 + t6 * (A3 + A4 * t2))
}

/// Derivative of `y_of_theta` with respect to θ, used for both the
/// forward denominator (mapping x) and the Newton iteration on inverse.
#[inline]
fn dy_dtheta(theta: f64) -> f64 {
    let t2 = theta * theta;
    let t6 = t2 * t2 * t2;
    A1 + 3.0 * A2 * t2 + t6 * (7.0 * A3 + 9.0 * A4 * t2)
}

impl Projection for EqualEarth {
    fn project(&self, geo: &GeoCoord) -> WorldCoord {
        let radius = Ellipsoid::WGS84.a;
        let lat = geo
            .lat
            .to_radians()
            .clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
        let lon = geo.lon.to_radians();
        let theta = (M * lat.sin()).clamp(-1.0, 1.0).asin();
        let y = radius * y_of_theta(theta);
        let denom = M * dy_dtheta(theta);
        let x = radius * lon * theta.cos() / denom;
        WorldCoord::new(x, y, geo.alt)
    }

    fn unproject(&self, world: &WorldCoord) -> GeoCoord {
        let radius = Ellipsoid::WGS84.a;
        let y_norm = world.position.y / radius;

        // Newton iteration on θ: solve y_of_theta(θ) = y_norm.
        // y_of_theta is monotonically increasing in θ across the valid
        // range [−θ_max, θ_max] so Newton converges in ~5 steps from any
        // bounded start.
        let mut theta = y_norm;
        for _ in 0..20 {
            let f = y_of_theta(theta) - y_norm;
            let df = dy_dtheta(theta);
            let delta = f / df;
            theta -= delta;
            if delta.abs() < 1e-14 {
                break;
            }
        }

        let lat = (theta.sin() / M).clamp(-1.0, 1.0).asin();
        let denom = M * dy_dtheta(theta);
        let lon = world.position.x * denom / (radius * theta.cos());
        GeoCoord::new(lat.to_degrees(), lon.to_degrees(), world.position.z)
    }

    /// Local linear scale factor. Because the projection is equal-area,
    /// we return the worst-case `max(h, k) = max(k, 1/k)` where `k` is
    /// the parallel scale at `(φ, λ)`.
    fn scale_factor(&self, geo: &GeoCoord) -> f64 {
        let phi = geo.lat.to_radians();
        let theta = (M * phi.sin()).clamp(-1.0, 1.0).asin();
        let denom = M * dy_dtheta(theta);
        let cos_phi = phi.cos();
        if cos_phi.abs() < 1e-20 || denom.abs() < 1e-20 {
            return 1.0;
        }
        // Parallel scale k = cos θ / (M · dy/dθ · cos φ).
        let k = theta.cos() / (denom * cos_phi);
        k.abs().max(1.0 / k.abs())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const EPS_ANGLE: f64 = 1e-8;
    const EPS_METERS: f64 = 1e-3;

    #[test]
    fn origin_projects_to_zero() {
        let w = EqualEarth.project(&GeoCoord::from_lat_lon(0.0, 0.0));
        assert!(w.position.x.abs() < EPS_METERS);
        assert!(w.position.y.abs() < EPS_METERS);
    }

    #[test]
    fn roundtrip_mid_latitudes() {
        for &(lat, lon) in &[
            (0.0, 0.0),
            (30.0, 45.0),
            (-30.0, -45.0),
            (48.85, 2.35),
            (-33.86, 151.21),
            (60.0, -120.0),
            (-85.0, 175.0),
            (85.0, -175.0),
        ] {
            let g = GeoCoord::from_lat_lon(lat, lon);
            let back = EqualEarth.unproject(&EqualEarth.project(&g));
            assert!(
                (back.lat - lat).abs() < EPS_ANGLE,
                "lat {} → {}",
                lat,
                back.lat
            );
            assert!(
                (back.lon - lon).abs() < EPS_ANGLE,
                "lon {} → {}",
                lon,
                back.lon
            );
        }
    }

    #[test]
    fn altitude_passthrough() {
        let g = GeoCoord::new(30.0, 60.0, 1_234.5);
        let back = EqualEarth.unproject(&EqualEarth.project(&g));
        assert!((back.alt - g.alt).abs() < 1e-6);
    }

    #[test]
    fn symmetry_about_equator() {
        for &lon in &[-120.0_f64, -60.0, 0.0, 60.0, 120.0] {
            for &lat in &[5.0_f64, 30.0, 60.0, 85.0] {
                let north = EqualEarth.project(&GeoCoord::from_lat_lon(lat, lon));
                let south = EqualEarth.project(&GeoCoord::from_lat_lon(-lat, lon));
                assert!((north.position.x - south.position.x).abs() < 1e-6);
                assert!((north.position.y + south.position.y).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn symmetry_about_prime_meridian() {
        for &lat in &[-60.0_f64, -30.0, 0.0, 30.0, 60.0] {
            for &lon in &[15.0_f64, 45.0, 90.0, 135.0, 170.0] {
                let east = EqualEarth.project(&GeoCoord::from_lat_lon(lat, lon));
                let west = EqualEarth.project(&GeoCoord::from_lat_lon(lat, -lon));
                assert!((east.position.x + west.position.x).abs() < 1e-6);
                assert!((east.position.y - west.position.y).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn equal_area_between_bands() {
        // Two zones of equal ground area must project to equal planar
        // area. Build a 10° equatorial band and a 10° high-latitude band
        // scaled so their ground areas match (∝ sin φ_high − sin φ_low).
        let band_area = |lat0: f64, lat1: f64| -> f64 {
            // Polygonise the band in lon-lat, project, shoelace planar area.
            let mut ring = Vec::new();
            let lon_steps = 24;
            for i in 0..=lon_steps {
                let lon = -180.0 + 360.0 * i as f64 / lon_steps as f64;
                ring.push(GeoCoord::from_lat_lon(lat0, lon));
            }
            for i in 0..=lon_steps {
                let lon = 180.0 - 360.0 * i as f64 / lon_steps as f64;
                ring.push(GeoCoord::from_lat_lon(lat1, lon));
            }
            let pts: Vec<_> = ring
                .iter()
                .map(|g| EqualEarth.project(g).position)
                .collect();
            let n = pts.len();
            let mut s = 0.0;
            for i in 0..n {
                let a = pts[i];
                let b = pts[(i + 1) % n];
                s += a.x * b.y - b.x * a.y;
            }
            s.abs() * 0.5
        };

        let equator = band_area(-5.0, 5.0);
        let high = band_area(40.0, 45.0);

        // Ground-area ratio = (sin 5° − sin(−5°)) / (sin 45° − sin 40°).
        let expected_ratio = (5f64.to_radians().sin() - (-5f64).to_radians().sin())
            / (45f64.to_radians().sin() - 40f64.to_radians().sin());
        let got_ratio = equator / high;
        let rel = (got_ratio - expected_ratio).abs() / expected_ratio;
        assert!(
            rel < 2e-3,
            "equal-area violation: got ratio {}, expected {}",
            got_ratio,
            expected_ratio,
        );
    }

    #[test]
    fn scale_factor_is_finite_worldwide() {
        for &(lat, lon) in &[
            (0.0, 0.0),
            (45.0, 90.0),
            (-45.0, -90.0),
            (80.0, 0.0),
            (-80.0, 0.0),
            (89.0, 0.0),
            (-89.0, 0.0),
        ] {
            let sf = EqualEarth.scale_factor(&GeoCoord::from_lat_lon(lat, lon));
            assert!(
                sf.is_finite() && sf >= 1.0,
                "sf at ({},{}) = {}",
                lat,
                lon,
                sf
            );
        }
    }

    #[test]
    fn is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<EqualEarth>();
    }
}
