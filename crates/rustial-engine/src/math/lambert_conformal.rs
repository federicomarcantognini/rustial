//! Lambert Conformal Conic projection.
//!
//! # Overview
//!
//! Lambert Conformal Conic (LCC) is the *conformal* counterpart to
//! [`AlbersEqualAreaConic`](crate::AlbersEqualAreaConic): angles and small
//! shapes are preserved at every point, at the cost of area distortion
//! away from the two standard parallels. Because angles are preserved,
//! LCC is the canonical choice for:
//!
//! - aeronautical and sectional charts (FAA, ICAO)
//! - national topographic series of mid-latitude countries
//! - meteorological grid products (NWS / WRF)
//!
//! # Formulae (Snyder 1987, ["Map Projections — A Working Manual"],
//! USGS Professional Paper 1395, pp. 104–110 — spherical form)
//!
//! Given two standard parallels φ₁, φ₂, a reference latitude φ₀ and a
//! reference longitude λ₀, all in radians:
//!
//! ```text
//!     n  = ln(cos φ₁ / cos φ₂) / ln( tan(π/4 + φ₂/2) / tan(π/4 + φ₁/2) )
//!     F  = cos φ₁ · tan(π/4 + φ₁/2)^n / n
//!     ρ  = R · F / tan(π/4 + φ/2)^n
//!     ρ₀ = R · F / tan(π/4 + φ₀/2)^n
//!     θ  = n (λ − λ₀)
//!     x  = ρ sin θ
//!     y  = ρ₀ − ρ cos θ
//! ```
//!
//! Inverse:
//!
//! ```text
//!     ρ   = √(x² + (ρ₀ − y)²)      · sgn(n)
//!     θ   = atan2(x · sgn(n), (ρ₀ − y) · sgn(n))
//!     φ   = 2 · atan( (R F / ρ)^(1/n) ) − π/2
//!     λ   = λ₀ + θ / n
//! ```
//!
//! Altitude (`alt` / `z`) is passed through unchanged.
//!
//! # Validity
//!
//! Valid for mid-latitude bands; the pole on the same side as the cone
//! apex is a degenerate point (ρ → 0 or → ∞). When the two standard
//! parallels coincide (`φ₁ = φ₂`) the formulae reduce to the tangent-cone
//! case with `n = sin φ₁`; we treat this specially. When the two
//! parallels are symmetric about the equator the cone degenerates into a
//! cylinder (n = 0) and the constructor returns `None`.

use crate::math::bounds::GeoBounds;
use crate::math::coord::{GeoCoord, WorldCoord};
use crate::math::ellipsoid::Ellipsoid;
use crate::math::projection::Projection;
use std::f64::consts::FRAC_PI_4;

/// Lambert Conformal Conic projection (spherical form).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LambertConformalConic {
    lat_origin: f64,
    lon_origin: f64,
    lat_1: f64,
    lat_2: f64,
    // Precomputed spherical parameters.
    n: f64,
    f: f64,
    rho0: f64,
    radius: f64,
}

impl LambertConformalConic {
    /// FAA aeronautical standard for the conterminous United States
    /// (standard parallels `33°N` and `45°N`, origin `(39°N, 96°W)`).
    pub fn usa_aeronautical() -> Self {
        Self::new(39.0, -96.0, 33.0, 45.0).expect("FAA LCC standard parameters are valid")
    }

    /// ETRS89 / EPSG:3034 LCC for Europe (standard parallels `35°N`
    /// and `65°N`, origin `(52°N, 10°E)`).
    pub fn europe() -> Self {
        Self::new(52.0, 10.0, 35.0, 65.0).expect("Europe LCC parameters are valid")
    }

    /// Construct an LCC projection with arbitrary parameters.
    ///
    /// Returns `None` if:
    /// - the two standard parallels are mirror images across the equator
    ///   (`n = 0` — cone degenerates into a cylinder),
    /// - either parallel is at `±90°` (cos φ = 0 — undefined), or
    /// - the origin latitude is `±90°`.
    pub fn new(lat_origin: f64, lon_origin: f64, lat_1: f64, lat_2: f64) -> Option<Self> {
        if lat_1.abs() >= 90.0 - 1e-9
            || lat_2.abs() >= 90.0 - 1e-9
            || lat_origin.abs() >= 90.0 - 1e-9
        {
            return None;
        }
        let phi1 = lat_1.to_radians();
        let phi2 = lat_2.to_radians();

        // Handle symmetric parallels (n = 0).
        if (phi1 + phi2).abs() < 1e-10 {
            return None;
        }

        // `n` — special-cased when φ₁ == φ₂ (tangent cone, ln(1)/ln(1) = 0/0).
        let n = if (phi1 - phi2).abs() < 1e-10 {
            phi1.sin()
        } else {
            (phi1.cos() / phi2.cos()).ln()
                / ((FRAC_PI_4 + phi2 * 0.5).tan() / (FRAC_PI_4 + phi1 * 0.5).tan()).ln()
        };

        if n.abs() < 1e-10 || !n.is_finite() {
            return None;
        }

        let f_param = phi1.cos() * (FRAC_PI_4 + phi1 * 0.5).tan().powf(n) / n;
        if !f_param.is_finite() {
            return None;
        }

        let radius = Ellipsoid::WGS84.a;
        let rho0 = radius * f_param / (FRAC_PI_4 + lat_origin.to_radians() * 0.5).tan().powf(n);
        if !rho0.is_finite() {
            return None;
        }

        Some(Self {
            lat_origin,
            lon_origin,
            lat_1,
            lat_2,
            n,
            f: f_param,
            rho0,
            radius,
        })
    }

    /// First standard parallel (degrees).
    pub fn lat_1(&self) -> f64 {
        self.lat_1
    }

    /// Second standard parallel (degrees).
    pub fn lat_2(&self) -> f64 {
        self.lat_2
    }

    /// Latitude of origin (degrees).
    pub fn lat_origin(&self) -> f64 {
        self.lat_origin
    }

    /// Longitude of origin (degrees).
    pub fn lon_origin(&self) -> f64 {
        self.lon_origin
    }
}

impl Projection for LambertConformalConic {
    fn project(&self, geo: &GeoCoord) -> WorldCoord {
        let phi = geo.lat.to_radians().clamp(
            -std::f64::consts::FRAC_PI_2 + 1e-9,
            std::f64::consts::FRAC_PI_2 - 1e-9,
        );
        let lam = geo.lon.to_radians();
        let lam0 = self.lon_origin.to_radians();
        let t = (FRAC_PI_4 + phi * 0.5).tan().powf(self.n);
        let rho = self.radius * self.f / t;
        let theta = self.n * (lam - lam0);
        let x = rho * theta.sin();
        let y = self.rho0 - rho * theta.cos();
        WorldCoord::new(x, y, geo.alt)
    }

    fn unproject(&self, world: &WorldCoord) -> GeoCoord {
        let x = world.position.x;
        let y = world.position.y;
        let dy = self.rho0 - y;
        let sign = self.n.signum();
        let rho = sign * (x * x + dy * dy).sqrt();
        let theta = if self.n >= 0.0 {
            x.atan2(dy)
        } else {
            (-x).atan2(-dy)
        };
        let phi = if rho.abs() < 1e-20 {
            // Limit: at the cone apex, latitude is the pole on that side.
            if self.n > 0.0 {
                std::f64::consts::FRAC_PI_2
            } else {
                -std::f64::consts::FRAC_PI_2
            }
        } else {
            2.0 * (self.radius * self.f / rho).powf(1.0 / self.n).atan()
                - std::f64::consts::FRAC_PI_2
        };
        let lam = self.lon_origin.to_radians() + theta / self.n;
        GeoCoord::new(phi.to_degrees(), lam.to_degrees(), world.position.z)
    }

    /// Parallel scale factor `k`. Because the projection is conformal
    /// the meridian scale `h` equals `k`, so this single value captures
    /// all local linear distortion.
    fn scale_factor(&self, geo: &GeoCoord) -> f64 {
        let phi = geo.lat.to_radians();
        let cos_phi = phi.cos();
        if cos_phi.abs() < 1e-20 {
            return 1.0;
        }
        let t = (FRAC_PI_4 + phi * 0.5).tan().powf(self.n);
        let rho = self.radius * self.f / t;
        // Snyder eq. 15-4: k = ρ n / (R cos φ).
        (rho * self.n / (self.radius * cos_phi)).abs()
    }

    fn projection_bounds(&self) -> GeoBounds {
        GeoBounds::new(
            GeoCoord::from_lat_lon(-89.0, -180.0),
            GeoCoord::from_lat_lon(89.0, 180.0),
        )
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const EPS_ANGLE: f64 = 1e-6;
    const EPS_METERS: f64 = 1e-3;

    #[test]
    fn symmetric_parallels_return_none() {
        assert!(LambertConformalConic::new(0.0, 0.0, -30.0, 30.0).is_none());
    }

    #[test]
    fn pole_parallel_returns_none() {
        assert!(LambertConformalConic::new(45.0, 0.0, 30.0, 90.0).is_none());
        assert!(LambertConformalConic::new(45.0, 0.0, -90.0, 60.0).is_none());
        assert!(LambertConformalConic::new(90.0, 0.0, 30.0, 60.0).is_none());
    }

    #[test]
    fn origin_projects_to_zero() {
        let p = LambertConformalConic::usa_aeronautical();
        let world = p.project(&GeoCoord::from_lat_lon(p.lat_origin(), p.lon_origin()));
        assert!(world.position.x.abs() < EPS_METERS);
        assert!(world.position.y.abs() < EPS_METERS);
    }

    #[test]
    fn roundtrip_mid_latitudes() {
        let p = LambertConformalConic::usa_aeronautical();
        for &(lat, lon) in &[
            (37.5, -122.0),
            (40.7, -74.0),
            (29.8, -95.4),
            (47.6, -122.3),
            (25.8, -80.2),
        ] {
            let g = GeoCoord::from_lat_lon(lat, lon);
            let back = p.unproject(&p.project(&g));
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
    fn roundtrip_europe() {
        let p = LambertConformalConic::europe();
        for &(lat, lon) in &[(48.85, 2.35), (52.52, 13.40), (59.93, 30.34)] {
            let g = GeoCoord::from_lat_lon(lat, lon);
            let back = p.unproject(&p.project(&g));
            assert!((back.lat - lat).abs() < EPS_ANGLE);
            assert!((back.lon - lon).abs() < EPS_ANGLE);
        }
    }

    #[test]
    fn conformality_preserves_angles() {
        // Conformality ⇒ an infinitesimal square on the sphere maps to a
        // square on the plane (to first order). We check the angle between
        // a small east-step and a small north-step at a probe point; it
        // must remain 90° (within the first-order approximation).
        let p = LambertConformalConic::usa_aeronautical();
        let probe = GeoCoord::from_lat_lon(40.0, -100.0);
        let d = 1e-3;
        let p0 = p.project(&probe).position;
        let px = p
            .project(&GeoCoord::from_lat_lon(probe.lat, probe.lon + d))
            .position;
        let py = p
            .project(&GeoCoord::from_lat_lon(probe.lat + d, probe.lon))
            .position;
        let ex = (px - p0).normalize();
        let ey = (py - p0).normalize();
        let dot = ex.dot(ey);
        // Should be ~0 (orthogonal). 1e-3 tolerance given finite-difference.
        assert!(dot.abs() < 1e-3, "dot = {}", dot);
    }

    #[test]
    fn scale_factor_at_standard_parallel_is_unity() {
        let p = LambertConformalConic::usa_aeronautical();
        let sf1 = p.scale_factor(&GeoCoord::from_lat_lon(p.lat_1(), p.lon_origin()));
        let sf2 = p.scale_factor(&GeoCoord::from_lat_lon(p.lat_2(), p.lon_origin()));
        assert!((sf1 - 1.0).abs() < 1e-6, "scale factor at lat_1 = {}", sf1);
        assert!((sf2 - 1.0).abs() < 1e-6, "scale factor at lat_2 = {}", sf2);
    }

    #[test]
    fn altitude_passthrough() {
        let p = LambertConformalConic::usa_aeronautical();
        let g = GeoCoord::new(40.0, -100.0, 5678.0);
        let back = p.unproject(&p.project(&g));
        assert!((back.alt - g.alt).abs() < 1e-6);
    }

    #[test]
    fn tangent_cone_equal_parallels() {
        // When φ₁ = φ₂, the cone is tangent to the sphere at that parallel
        // and n = sin φ. Round-trip should still work.
        let p = LambertConformalConic::new(40.0, 0.0, 40.0, 40.0).expect("tangent");
        let g = GeoCoord::from_lat_lon(45.0, 10.0);
        let back = p.unproject(&p.project(&g));
        assert!((back.lat - g.lat).abs() < EPS_ANGLE);
        assert!((back.lon - g.lon).abs() < EPS_ANGLE);
    }

    #[test]
    fn is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<LambertConformalConic>();
    }
}
