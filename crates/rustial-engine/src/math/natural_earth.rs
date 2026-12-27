//! Natural Earth projection (Patterson 2007; polynomial form by
//! Šavrič, Jenny, Patterson, Petek & Hurni 2011).
//!
//! # Overview
//!
//! Natural Earth is a *pseudocylindrical compromise* projection
//! designed by Tom Patterson in 2007 for general-purpose world maps.
//! It is **not** equal-area or conformal — instead it trades a modest
//! amount of each distortion for an aesthetically pleasing appearance,
//! very similar to Robinson or Winkel-Tripel but a little more
//! rounded at the poles.
//!
//! The original definition was a lookup table. In 2011 Šavrič,
//! Jenny, Patterson, Petek & Hurni published a pair of polynomial
//! approximations — one for the length of each parallel, one for
//! the distance of each parallel from the equator — that reproduce
//! the original table to sub-pixel accuracy:
//!
//! ```text
//!     l(φ) = 0.870700
//!          − 0.131979 · φ²
//!          − 0.013791 · φ⁴
//!          + 0.003971 · φ¹⁰
//!          − 0.001529 · φ¹²
//!
//!     d(φ) = 1.007226 · φ
//!          + 0.015085 · φ³
//!          − 0.044475 · φ⁷
//!          + 0.028874 · φ⁹
//!          − 0.005916 · φ¹¹
//!
//!     x = R · λ · l(φ)
//!     y = R · d(φ)
//! ```
//!
//! where `φ` is latitude and `λ` is longitude, both in **radians**.
//! The poles project to horizontal line segments (`l(±π/2) ≈ 0.479`),
//! which is characteristic of the pseudocylindrical family.
//!
//! The inverse solves `d(φ) = y/R` for φ via Newton iteration, then
//! `λ = x / (R · l(φ))`.
//!
//! Altitude passes through unchanged.
//!
//! Reference: Šavrič, B., Jenny, B., Patterson, T., Petek, P., &
//! Hurni, L. (2011). *"A Polynomial Equation for the Natural Earth
//! Projection."* Cartography and Geographic Information Science.

use crate::math::coord::{GeoCoord, WorldCoord};
use crate::math::ellipsoid::Ellipsoid;
use crate::math::projection::Projection;

/// Natural Earth compromise pseudocylindrical projection.
///
/// Zero-sized; spherical formulation using WGS84 equatorial radius
/// as the characteristic scale.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NaturalEarth;

// Length-of-parallel polynomial l(φ)
const L0: f64 = 0.870_700;
const L2: f64 = -0.131_979;
const L4: f64 = -0.013_791;
const L10: f64 = 0.003_971;
const L12: f64 = -0.001_529;

// Distance-from-equator polynomial d(φ)
const D1: f64 = 1.007_226;
const D3: f64 = 0.015_085;
const D7: f64 = -0.044_475;
const D9: f64 = 0.028_874;
const D11: f64 = -0.005_916;

#[inline]
fn l_of_phi(phi: f64) -> f64 {
    let p2 = phi * phi;
    let p4 = p2 * p2;
    let p10 = p4 * p4 * p2;
    let p12 = p10 * p2;
    L0 + L2 * p2 + L4 * p4 + L10 * p10 + L12 * p12
}

#[inline]
fn d_of_phi(phi: f64) -> f64 {
    let p2 = phi * phi;
    let p3 = p2 * phi;
    let p7 = p3 * p3 * phi;
    let p9 = p7 * p2;
    let p11 = p9 * p2;
    D1 * phi + D3 * p3 + D7 * p7 + D9 * p9 + D11 * p11
}

#[inline]
fn dd_dphi(phi: f64) -> f64 {
    let p2 = phi * phi;
    let p6 = p2 * p2 * p2;
    let p8 = p6 * p2;
    let p10 = p8 * p2;
    D1 + 3.0 * D3 * p2 + 7.0 * D7 * p6 + 9.0 * D9 * p8 + 11.0 * D11 * p10
}

impl Projection for NaturalEarth {
    fn project(&self, geo: &GeoCoord) -> WorldCoord {
        let r = Ellipsoid::WGS84.a;
        let phi = geo.lat.to_radians();
        let lam = geo.lon.to_radians();
        let x = r * lam * l_of_phi(phi);
        let y = r * d_of_phi(phi);
        WorldCoord::new(x, y, geo.alt)
    }

    fn unproject(&self, world: &WorldCoord) -> GeoCoord {
        let r = Ellipsoid::WGS84.a;
        let x = world.position.x;
        let y = world.position.y;

        // Newton iteration on d(φ) = y/R. Start from φ ≈ y/R / D1
        // which is exact in the linear-only limit.
        let target = y / r;
        let mut phi = target / D1;
        for _ in 0..30 {
            let f = d_of_phi(phi) - target;
            let fp = dd_dphi(phi);
            let delta = f / fp;
            phi -= delta;
            if delta.abs() < 1.0e-14 {
                break;
            }
        }
        // Clamp to valid latitude range; Natural Earth maps poles to
        // y = R · d(±π/2) ≈ ±R · 1.841, beyond which no solution exists.
        let phi = phi.clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);

        let l = l_of_phi(phi);
        let lam = if l.abs() > f64::EPSILON {
            x / (r * l)
        } else {
            0.0
        };

        GeoCoord::new(phi.to_degrees(), lam.to_degrees(), world.position.z)
    }

    fn scale_factor(&self, geo: &GeoCoord) -> f64 {
        // For a pseudocylindrical projection x = R·λ·l(φ), y = R·d(φ):
        //   h = dy/ds_meridian       = d'(φ)
        //   k = dx/ds_parallel       = l(φ) / cos φ
        // Return the worst-case of the two so callers can bound error.
        let phi = geo.lat.to_radians();
        let cos_phi = phi.cos().abs().max(1.0e-12);
        let h = dd_dphi(phi).abs();
        let k = (l_of_phi(phi) / cos_phi).abs();
        h.max(k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: f64 = 6_378_137.0;

    #[test]
    fn origin_projects_to_zero() {
        let p = NaturalEarth;
        let w = p.project(&GeoCoord::from_lat_lon(0.0, 0.0));
        assert!(w.position.x.abs() < 1.0e-9);
        assert!(w.position.y.abs() < 1.0e-9);
    }

    #[test]
    fn roundtrip_mid_latitudes() {
        let p = NaturalEarth;
        let cases = [
            (0.0, 0.0),
            (30.0, 45.0),
            (-45.0, -90.0),
            (60.0, 120.0),
            (-60.0, -150.0),
            (85.0, 175.0),
            (-85.0, -175.0),
            (15.5, -73.2),
        ];
        for (lat, lon) in cases {
            let g = GeoCoord::from_lat_lon(lat, lon);
            let w = p.project(&g);
            let r = p.unproject(&w);
            assert!(
                (r.lat - lat).abs() < 1.0e-8,
                "lat mismatch at ({lat}, {lon}): got {}",
                r.lat
            );
            assert!(
                (r.lon - lon).abs() < 1.0e-8,
                "lon mismatch at ({lat}, {lon}): got {}",
                r.lon
            );
        }
    }

    #[test]
    fn altitude_passthrough() {
        let p = NaturalEarth;
        let g = GeoCoord::new(12.0, 34.0, 1234.5);
        let w = p.project(&g);
        assert!((w.position.z - 1234.5).abs() < 1.0e-9);
        let back = p.unproject(&w);
        assert!((back.alt - 1234.5).abs() < 1.0e-9);
    }

    #[test]
    fn symmetry_about_equator() {
        let p = NaturalEarth;
        let a = p.project(&GeoCoord::from_lat_lon(40.0, 60.0));
        let b = p.project(&GeoCoord::from_lat_lon(-40.0, 60.0));
        assert!((a.position.x - b.position.x).abs() < 1.0e-6);
        assert!((a.position.y + b.position.y).abs() < 1.0e-6);
    }

    #[test]
    fn symmetry_about_prime_meridian() {
        let p = NaturalEarth;
        let a = p.project(&GeoCoord::from_lat_lon(20.0, 75.0));
        let b = p.project(&GeoCoord::from_lat_lon(20.0, -75.0));
        assert!((a.position.x + b.position.x).abs() < 1.0e-6);
        assert!((a.position.y - b.position.y).abs() < 1.0e-6);
    }

    #[test]
    fn poles_are_line_segments() {
        // Characteristic property: poles project to horizontal line
        // segments of length 2·π·R·l(±π/2) ≈ 2·π·R·0.479, not points.
        let p = NaturalEarth;
        let np_east = p.project(&GeoCoord::from_lat_lon(90.0, 90.0));
        let np_west = p.project(&GeoCoord::from_lat_lon(90.0, -90.0));
        // Same y (northern pole line)
        assert!((np_east.position.y - np_west.position.y).abs() < 1.0e-6);
        // Different x (so the pole is a line, not a point)
        assert!(np_east.position.x - np_west.position.x > 0.1 * R);
        // North pole y ≈ R · d(π/2)
        let expected_y = R * d_of_phi(std::f64::consts::FRAC_PI_2);
        assert!((np_east.position.y - expected_y).abs() < 1.0e-6);
    }

    #[test]
    fn length_of_equator_parallel() {
        // l(0) = L0 = 0.8707 exactly.
        assert!((l_of_phi(0.0) - L0).abs() < 1.0e-15);
        // Length of equator = 2π · R · l(0).
        let p = NaturalEarth;
        let east = p.project(&GeoCoord::from_lat_lon(0.0, 180.0));
        let expected = std::f64::consts::PI * R * L0;
        assert!((east.position.x - expected).abs() < 1.0e-6);
    }

    #[test]
    fn scale_factor_is_finite_worldwide() {
        let p = NaturalEarth;
        for lat in [-89.0, -60.0, -30.0, 0.0, 30.0, 60.0, 89.0] {
            for lon in [-170.0, -90.0, 0.0, 90.0, 170.0] {
                let k = p.scale_factor(&GeoCoord::from_lat_lon(lat, lon));
                assert!(k.is_finite() && k > 0.0, "bad k at ({lat},{lon})");
            }
        }
    }

    #[test]
    fn is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<NaturalEarth>();
    }
}
