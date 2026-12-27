//! Winkel Tripel projection (Winkel 1921).
//!
//! # Overview
//!
//! Winkel Tripel is a *compromise modified azimuthal* projection
//! proposed by Oswald Winkel in 1921. Its name ("Tripel" = triple in
//! German) refers to Winkel's goal of minimising three distortions
//! simultaneously — area, direction, and distance — rather than
//! eliminating any single one. It has been the standard world map
//! projection of the National Geographic Society since 1998.
//!
//! Winkel Tripel is defined as the arithmetic mean of two other
//! projections:
//!
//! 1. Equirectangular (equidistant cylindrical) at the standard
//!    parallel φ₁ = acos(2/π) ≈ 50.467°,
//! 2. Aitoff (modified azimuthal equidistant).
//!
//! # Formulae (spherical, R = equatorial radius)
//!
//! ```text
//!     α = acos( cos φ · cos(λ/2) )
//!     sinc α = sin α / α     (with limit 1 as α → 0)
//!     φ₁ = acos(2/π)
//!
//!     x = 0.5 · R · [ λ · cos φ₁  +  2 · cos φ · sin(λ/2) / sinc α ]
//!     y = 0.5 · R · [ φ          +  sin φ / sinc α             ]
//! ```
//!
//! Latitude and longitude are **radians** in the formulae above.
//! Altitude passes through unchanged.
//!
//! # Inverse
//!
//! Winkel Tripel has no closed-form inverse. We solve for
//! `(φ, λ)` using 2-D Newton iteration on the residual
//! `F(φ,λ) = (x(φ,λ) − x₀, y(φ,λ) − y₀)` with the analytic 2×2
//! Jacobian. Convergence is quadratic and typically finishes in
//! 5–10 iterations worldwide.
//!
//! References:
//! - Winkel, O. (1921). *Neue Gradnetzkombinationen.* Petermanns
//!   Geographische Mitteilungen.
//! - Ipbüker, C., & Bildirici, I. Ö. (2002). *A general algorithm
//!   for the inverse transformation of map projections using Jacobian
//!   matrices.*

use crate::math::coord::{GeoCoord, WorldCoord};
use crate::math::ellipsoid::Ellipsoid;
use crate::math::projection::Projection;

/// Winkel Tripel compromise projection.
///
/// Zero-sized; spherical formulation using WGS84 equatorial radius
/// as the characteristic scale.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WinkelTripel;

/// Standard parallel `φ₁ = acos(2/π)` used in the equirectangular
/// component of the mean. Computed once at program start.
#[inline]
fn phi1_cos() -> f64 {
    // cos(phi1) = 2/π
    2.0 / std::f64::consts::PI
}

/// Numerically stable `sin(α)/α` with the correct limit at `α = 0`.
#[inline]
fn sinc(alpha: f64) -> f64 {
    if alpha.abs() < 1.0e-10 {
        // Taylor: sin α / α = 1 − α²/6 + O(α⁴)
        1.0 - alpha * alpha / 6.0
    } else {
        alpha.sin() / alpha
    }
}

/// Evaluate the forward projection in **unit-radius** coordinates
/// (i.e. without the R factor). Returned as `(x̂, ŷ)`.
#[inline]
fn forward_unit(phi: f64, lam: f64) -> (f64, f64) {
    let cos_phi = phi.cos();
    let sin_phi = phi.sin();
    let half_lam = 0.5 * lam;
    let cos_half_lam = half_lam.cos();
    let sin_half_lam = half_lam.sin();

    let cos_alpha = (cos_phi * cos_half_lam).clamp(-1.0, 1.0);
    let alpha = cos_alpha.acos();
    let s = sinc(alpha);

    let x = 0.5 * (lam * phi1_cos() + 2.0 * cos_phi * sin_half_lam / s);
    let y = 0.5 * (phi + sin_phi / s);
    (x, y)
}

/// Analytic Jacobian of `forward_unit` at `(phi, lam)` returned as
/// `[[∂x/∂φ, ∂x/∂λ], [∂y/∂φ, ∂y/∂λ]]`. Used by the Newton inverse.
fn jacobian_unit(phi: f64, lam: f64) -> [[f64; 2]; 2] {
    let cos_phi = phi.cos();
    let sin_phi = phi.sin();
    let half_lam = 0.5 * lam;
    let cos_half_lam = half_lam.cos();
    let sin_half_lam = half_lam.sin();

    let cos_alpha = (cos_phi * cos_half_lam).clamp(-1.0, 1.0);
    let alpha = cos_alpha.acos();
    // sin α = sqrt(1 − cos²α)
    let sin_alpha = (1.0 - cos_alpha * cos_alpha).max(0.0).sqrt();

    // Partials of α using α = acos(cos φ · cos(λ/2))
    //   ∂α/∂φ = sin φ · cos(λ/2) / sin α
    //   ∂α/∂λ = 0.5 · cos φ · sin(λ/2) / sin α
    let (d_alpha_d_phi, d_alpha_d_lam) = if sin_alpha > 1.0e-12 {
        (
            sin_phi * cos_half_lam / sin_alpha,
            0.5 * cos_phi * sin_half_lam / sin_alpha,
        )
    } else {
        (0.0, 0.0)
    };

    // sinc and its derivative with respect to α
    //   sinc(α)  = sin α / α
    //   sinc'(α) = (α cos α − sin α) / α²
    let (s, ds_d_alpha) = if alpha.abs() < 1.0e-6 {
        // Taylor: sinc = 1 − α²/6 + α⁴/120,   sinc' = −α/3 + α³/30
        let a2 = alpha * alpha;
        (
            1.0 - a2 / 6.0 + a2 * a2 / 120.0,
            -alpha / 3.0 + alpha * a2 / 30.0,
        )
    } else {
        let s = alpha.sin() / alpha;
        (s, (alpha.cos() - s) / alpha)
    };

    // x = 0.5 · [ λ · cos φ₁ + 2 · cos φ · sin(λ/2) / s ]
    // y = 0.5 · [ φ          +     sin φ             / s ]
    //
    // Let u = cos φ · sin(λ/2). Then x-second-term = u / s.
    // ∂u/∂φ = −sin φ · sin(λ/2)
    // ∂u/∂λ = 0.5 · cos φ · cos(λ/2)
    //
    // d(u/s)/dφ = (∂u/∂φ · s − u · ds/dφ) / s²,  ds/dφ = ds_dα · ∂α/∂φ
    let u = cos_phi * sin_half_lam;
    let du_d_phi = -sin_phi * sin_half_lam;
    let du_d_lam = 0.5 * cos_phi * cos_half_lam;
    let ds_d_phi = ds_d_alpha * d_alpha_d_phi;
    let ds_d_lam = ds_d_alpha * d_alpha_d_lam;

    // v = sin φ.  d(v/s)/dφ = (cos φ · s − sin φ · ds/dφ) / s²
    //              d(v/s)/dλ = −sin φ · ds/dλ / s²
    let v = sin_phi;
    let dv_d_phi = cos_phi;

    let s2 = s * s;
    let d_us_d_phi = (du_d_phi * s - u * ds_d_phi) / s2;
    let d_us_d_lam = (du_d_lam * s - u * ds_d_lam) / s2;
    let d_vs_d_phi = (dv_d_phi * s - v * ds_d_phi) / s2;
    let d_vs_d_lam = (-v * ds_d_lam) / s2;

    let dx_d_phi = 0.5 * (2.0 * d_us_d_phi);
    let dx_d_lam = 0.5 * (phi1_cos() + 2.0 * d_us_d_lam);
    let dy_d_phi = 0.5 * (1.0 + d_vs_d_phi);
    let dy_d_lam = 0.5 * d_vs_d_lam;

    [[dx_d_phi, dx_d_lam], [dy_d_phi, dy_d_lam]]
}

impl Projection for WinkelTripel {
    fn project(&self, geo: &GeoCoord) -> WorldCoord {
        let r = Ellipsoid::WGS84.a;
        let phi = geo.lat.to_radians();
        let lam = geo.lon.to_radians();
        let (xu, yu) = forward_unit(phi, lam);
        WorldCoord::new(r * xu, r * yu, geo.alt)
    }

    fn unproject(&self, world: &WorldCoord) -> GeoCoord {
        let r = Ellipsoid::WGS84.a;
        let x0 = world.position.x / r;
        let y0 = world.position.y / r;

        // Initial guess: Aitoff-less approximation
        //   φ ≈ 2·y / (1 + 1)  = y,   λ ≈ 2·x / (cos φ₁ + 1)
        let mut phi = y0;
        let mut lam = 2.0 * x0 / (phi1_cos() + 1.0);

        for _ in 0..40 {
            let (x, y) = forward_unit(phi, lam);
            let fx = x - x0;
            let fy = y - y0;
            if fx.abs() < 1.0e-13 && fy.abs() < 1.0e-13 {
                break;
            }
            let j = jacobian_unit(phi, lam);
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            if det.abs() < 1.0e-18 {
                break;
            }
            // (Δφ, Δλ) = J⁻¹ · (fx, fy)
            let d_phi = (j[1][1] * fx - j[0][1] * fy) / det;
            let d_lam = (-j[1][0] * fx + j[0][0] * fy) / det;
            phi -= d_phi;
            lam -= d_lam;
            // Clamp to the valid domain each iteration so a stray step
            // does not push us past the poles or the antimeridian.
            phi = phi.clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
            lam = lam.clamp(-std::f64::consts::PI, std::f64::consts::PI);
        }

        GeoCoord::new(phi.to_degrees(), lam.to_degrees(), world.position.z)
    }

    fn scale_factor(&self, geo: &GeoCoord) -> f64 {
        // For a compromise projection there is no single scale factor;
        // return the larger of the two principal scales derived from
        // the Jacobian singular values. We approximate using the
        // infinitesimal area ratio `|det J| / cos φ` and the direction
        // ratio `‖J·ê_λ‖ / cos φ` + `‖J·ê_φ‖`, returning the worst.
        let phi = geo.lat.to_radians();
        let lam = geo.lon.to_radians();
        let j = jacobian_unit(phi, lam);
        let cos_phi = phi.cos().abs().max(1.0e-12);

        let h = (j[0][0] * j[0][0] + j[1][0] * j[1][0]).sqrt(); // ‖∂/∂φ‖
        let k = (j[0][1] * j[0][1] + j[1][1] * j[1][1]).sqrt() / cos_phi; // ‖∂/∂λ‖ / cos φ
        h.max(k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: f64 = 6_378_137.0;

    #[test]
    fn origin_projects_to_zero() {
        let p = WinkelTripel;
        let w = p.project(&GeoCoord::from_lat_lon(0.0, 0.0));
        assert!(w.position.x.abs() < 1.0e-6, "x = {}", w.position.x);
        assert!(w.position.y.abs() < 1.0e-6, "y = {}", w.position.y);
    }

    #[test]
    fn roundtrip_worldwide() {
        let p = WinkelTripel;
        let cases = [
            (0.0, 0.0),
            (30.0, 45.0),
            (-45.0, -90.0),
            (60.0, 120.0),
            (-60.0, -150.0),
            (75.0, 170.0),
            (-75.0, -170.0),
            (15.5, -73.2),
            (80.0, 30.0),
            (-80.0, -30.0),
        ];
        for (lat, lon) in cases {
            let g = GeoCoord::from_lat_lon(lat, lon);
            let w = p.project(&g);
            let r = p.unproject(&w);
            assert!(
                (r.lat - lat).abs() < 1.0e-7,
                "lat mismatch at ({lat}, {lon}): got {}",
                r.lat
            );
            assert!(
                (r.lon - lon).abs() < 1.0e-7,
                "lon mismatch at ({lat}, {lon}): got {}",
                r.lon
            );
        }
    }

    #[test]
    fn altitude_passthrough() {
        let p = WinkelTripel;
        let g = GeoCoord::new(12.0, 34.0, 9876.5);
        let w = p.project(&g);
        assert!((w.position.z - 9876.5).abs() < 1.0e-9);
        let back = p.unproject(&w);
        assert!((back.alt - 9876.5).abs() < 1.0e-9);
    }

    #[test]
    fn symmetry_about_equator() {
        let p = WinkelTripel;
        let a = p.project(&GeoCoord::from_lat_lon(55.0, 77.0));
        let b = p.project(&GeoCoord::from_lat_lon(-55.0, 77.0));
        assert!((a.position.x - b.position.x).abs() < 1.0e-6);
        assert!((a.position.y + b.position.y).abs() < 1.0e-6);
    }

    #[test]
    fn symmetry_about_prime_meridian() {
        let p = WinkelTripel;
        let a = p.project(&GeoCoord::from_lat_lon(25.0, 88.0));
        let b = p.project(&GeoCoord::from_lat_lon(25.0, -88.0));
        assert!((a.position.x + b.position.x).abs() < 1.0e-6);
        assert!((a.position.y - b.position.y).abs() < 1.0e-6);
    }

    #[test]
    fn equator_line_is_straight() {
        // On the equator φ = 0: y = 0.5·(0 + sin0 / sinc α) = 0.
        let p = WinkelTripel;
        for lon in [-170.0, -90.0, -30.0, 0.0, 30.0, 90.0, 170.0] {
            let w = p.project(&GeoCoord::from_lat_lon(0.0, lon));
            assert!(
                w.position.y.abs() < 1.0e-6,
                "y(0, {lon}) = {}",
                w.position.y
            );
        }
    }

    #[test]
    fn prime_meridian_is_straight() {
        // On λ = 0: α = |φ|, sinc α · y = 0.5·(φ + sin φ / sinc α).
        // x simplifies to 0·cos φ₁ + cos φ · 0 / s = 0.
        let p = WinkelTripel;
        for lat in [-85.0, -45.0, -10.0, 0.0, 10.0, 45.0, 85.0] {
            let w = p.project(&GeoCoord::from_lat_lon(lat, 0.0));
            assert!(
                w.position.x.abs() < 1.0e-6,
                "x({lat}, 0) = {}",
                w.position.x
            );
        }
    }

    #[test]
    fn standard_parallel_equator_length() {
        // Winkel Tripel is *not* equidistant along its equator, but at
        // the standard parallel φ₁ = acos(2/π) the equirectangular
        // component contributes exactly λ · cos φ₁ = λ · (2/π). The
        // Aitoff component contributes additional width, so the equator
        // total width should be strictly greater than π · R · (2/π)
        // = 2R (half-hemisphere) at λ = π.
        let p = WinkelTripel;
        let east = p.project(&GeoCoord::from_lat_lon(0.0, 180.0));
        assert!(
            east.position.x > 2.0 * R,
            "equator half-width {} should exceed 2R = {}",
            east.position.x,
            2.0 * R
        );
        // And should be less than π · R (the Aitoff/equirect bound).
        assert!(east.position.x < std::f64::consts::PI * R);
    }

    #[test]
    fn scale_factor_is_finite_worldwide() {
        let p = WinkelTripel;
        for lat in [-85.0, -60.0, -30.0, 0.0, 30.0, 60.0, 85.0] {
            for lon in [-170.0, -90.0, 0.0, 90.0, 170.0] {
                let k = p.scale_factor(&GeoCoord::from_lat_lon(lat, lon));
                assert!(k.is_finite() && k > 0.0, "bad k at ({lat},{lon}) = {k}");
            }
        }
    }

    #[test]
    fn is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<WinkelTripel>();
    }
}
