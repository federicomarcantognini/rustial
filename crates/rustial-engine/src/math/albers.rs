//! Albers Equal-Area Conic projection.
//!
//! # Overview
//!
//! Albers is a *conformal* conic projection — areas are preserved exactly,
//! shapes are preserved reasonably well within the band between the two
//! standard parallels. It is the standard choice for statistical and
//! thematic mapping of mid-latitude continental regions (e.g. the USGS
//! national atlas of the United States uses Albers with standard
//! parallels at 29.5°N and 45.5°N).
//!
//! # Formulae (Snyder 1987, ["Map Projections — A Working Manual"],
//! USGS Professional Paper 1395, pp. 98–103)
//!
//! Given two standard parallels φ₁, φ₂, a reference latitude φ₀ and a
//! reference longitude λ₀, all in radians:
//!
//! ```text
//!     n   = (sin φ₁ + sin φ₂) / 2
//!     C   = cos² φ₁ + 2 n sin φ₁
//!     ρ   = R · √(C − 2 n sin φ) / n
//!     ρ₀  = R · √(C − 2 n sin φ₀) / n
//!     θ   = n (λ − λ₀)
//!     x   = ρ sin θ
//!     y   = ρ₀ − ρ cos θ
//! ```
//!
//! Inverse:
//!
//! ```text
//!     ρ   = √(x² + (ρ₀ − y)²)      · sgn(n)
//!     θ   = atan2(x, ρ₀ − y)       · sgn(n)
//!     sin φ = (C − (ρ n / R)²) / (2 n)
//!     λ   = λ₀ + θ / n
//! ```
//!
//! Altitude (`alt` / `z`) is passed through unchanged.
//!
//! # When to use
//!
//! Use [`AlbersEqualAreaConic`] when rendering area-preserving thematic
//! maps (choropleths, density surfaces) of mid-latitude regions.  For
//! a world-display base map prefer [`WebMercator`](crate::WebMercator);
//! for a globe view prefer [`Globe`](crate::Globe).
//!
//! # Validity domain
//!
//! Mathematically valid for latitudes within ±90° of the equator, but
//! distortion grows sharply outside the band bracketed by the standard
//! parallels. The projection is **undefined** when both parallels are
//! at the same pole (n = 0) — the constructor rejects this degenerate
//! configuration.

use crate::math::bounds::GeoBounds;
use crate::math::coord::{GeoCoord, WorldCoord};
use crate::math::ellipsoid::Ellipsoid;
use crate::math::projection::Projection;

/// Albers Equal-Area Conic projection (spherical form).
///
/// Parameters follow Snyder §14. Angles are degrees on the input side
/// and converted internally.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlbersEqualAreaConic {
    /// Reference latitude of origin (degrees).
    lat_origin: f64,
    /// Reference longitude of origin (degrees).
    lon_origin: f64,
    /// First standard parallel (degrees).
    lat_1: f64,
    /// Second standard parallel (degrees).
    lat_2: f64,
    // Precomputed spherical parameters.
    n: f64,
    c: f64,
    rho0: f64,
    radius: f64,
}

impl AlbersEqualAreaConic {
    /// USGS standard parallels for the conterminous United States
    /// (`29.5°N`, `45.5°N`), origin `(23°N, 96°W)`.
    pub fn usa() -> Self {
        Self::new(23.0, -96.0, 29.5, 45.5).expect("USGS CONUS Albers parameters are valid")
    }

    /// Albers parameters commonly used for European atlases
    /// (`43°N`, `62°N`), origin `(30°N, 10°E)`.
    pub fn europe() -> Self {
        Self::new(30.0, 10.0, 43.0, 62.0).expect("Europe Albers parameters are valid")
    }

    /// Construct an Albers projection with arbitrary parameters.
    ///
    /// Returns `None` if the two standard parallels are mirror images
    /// across the equator (the cone degenerates into a cylinder: `n = 0`).
    pub fn new(lat_origin: f64, lon_origin: f64, lat_1: f64, lat_2: f64) -> Option<Self> {
        let phi1 = lat_1.to_radians();
        let phi2 = lat_2.to_radians();
        let n = (phi1.sin() + phi2.sin()) * 0.5;
        if n.abs() < 1e-10 {
            return None;
        }
        let c = phi1.cos().powi(2) + 2.0 * n * phi1.sin();
        let radius = Ellipsoid::WGS84.a;
        let rho0 = radius * ((c - 2.0 * n * lat_origin.to_radians().sin()).max(0.0)).sqrt() / n;
        Some(Self {
            lat_origin,
            lon_origin,
            lat_1,
            lat_2,
            n,
            c,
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

impl Projection for AlbersEqualAreaConic {
    fn project(&self, geo: &GeoCoord) -> WorldCoord {
        let phi = geo.lat.to_radians();
        let lam = geo.lon.to_radians();
        let lam0 = self.lon_origin.to_radians();
        let inside = self.c - 2.0 * self.n * phi.sin();
        // `inside` can go negative for points outside the cone's valid
        // region (i.e. far from the standard parallels). Clamp to zero
        // so we degrade gracefully instead of returning NaN.
        let rho = self.radius * inside.max(0.0).sqrt() / self.n;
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
        // `rho` carries the sign of n per Snyder (eq. 14-10).
        let rho = sign * (x * x + dy * dy).sqrt();
        let theta = if self.n >= 0.0 {
            x.atan2(dy)
        } else {
            (-x).atan2(-dy)
        };
        let rn = rho * self.n / self.radius;
        // sin φ can exceed [−1, 1] on extrapolation; clamp before asin.
        let sin_phi = ((self.c - rn * rn) / (2.0 * self.n)).clamp(-1.0, 1.0);
        let phi = sin_phi.asin();
        let lam = self.lon_origin.to_radians() + theta / self.n;
        GeoCoord::new(phi.to_degrees(), lam.to_degrees(), world.position.z)
    }

    /// Local linear scale factor at `geo`. On either standard parallel
    /// this returns exactly 1.0; elsewhere the parallel-scale
    /// `k = √(C − 2 n sin φ) / cos φ` dominates the meridian-scale
    /// `h = 1/k`, so we return `max(h, k)` as the worst-case linear
    /// distortion at the point.
    fn scale_factor(&self, geo: &GeoCoord) -> f64 {
        let phi = geo.lat.to_radians();
        let inside = (self.c - 2.0 * self.n * phi.sin()).max(0.0);
        let cos_phi = phi.cos();
        if inside < 1e-20 || cos_phi.abs() < 1e-20 {
            return 1.0;
        }
        // Snyder eq. 14-4 (spherical). h·k = 1 (equal-area).
        let k = inside.sqrt() / cos_phi;
        k.max(1.0 / k)
    }

    fn projection_bounds(&self) -> GeoBounds {
        // Same validity as the default (full globe), but we narrow the
        // polar corners: points at the far pole map to a degenerate
        // point and consumers should expect loss of fidelity there.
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

    const EPS_ANGLE: f64 = 1e-6; // 1 microdegree
    const EPS_METERS: f64 = 1e-3;

    #[test]
    fn invalid_parallels_return_none() {
        // Mirror parallels ⇒ n = 0 ⇒ degenerate.
        assert!(AlbersEqualAreaConic::new(0.0, 0.0, -30.0, 30.0).is_none());
    }

    #[test]
    fn origin_projects_to_zero_x() {
        let p = AlbersEqualAreaConic::usa();
        let world = p.project(&GeoCoord::from_lat_lon(p.lat_origin(), p.lon_origin()));
        assert!(world.position.x.abs() < EPS_METERS);
        // y should equal rho0 − rho(origin) = 0.
        assert!(world.position.y.abs() < EPS_METERS);
    }

    #[test]
    fn roundtrip_at_origin() {
        let p = AlbersEqualAreaConic::usa();
        let geo = GeoCoord::from_lat_lon(p.lat_origin(), p.lon_origin());
        let back = p.unproject(&p.project(&geo));
        assert!((back.lat - geo.lat).abs() < EPS_ANGLE);
        assert!((back.lon - geo.lon).abs() < EPS_ANGLE);
    }

    #[test]
    fn roundtrip_midlatitude_conus() {
        let p = AlbersEqualAreaConic::usa();
        for &(lat, lon) in &[
            (37.5, -122.0), // San Francisco
            (40.7, -74.0),  // New York
            (29.8, -95.4),  // Houston
            (47.6, -122.3), // Seattle
            (25.8, -80.2),  // Miami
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
        let p = AlbersEqualAreaConic::europe();
        for &(lat, lon) in &[
            (48.85, 2.35),  // Paris
            (52.52, 13.40), // Berlin
            (41.90, 12.50), // Rome
        ] {
            let g = GeoCoord::from_lat_lon(lat, lon);
            let back = p.unproject(&p.project(&g));
            assert!((back.lat - lat).abs() < EPS_ANGLE);
            assert!((back.lon - lon).abs() < EPS_ANGLE);
        }
    }

    #[test]
    fn altitude_passthrough() {
        let p = AlbersEqualAreaConic::usa();
        let g = GeoCoord::new(40.0, -100.0, 1234.5);
        let back = p.unproject(&p.project(&g));
        assert!((back.alt - g.alt).abs() < 1e-6);
    }

    #[test]
    fn equal_areas_preserved() {
        // Area-preserving test: build two spherical quads whose **ground
        // areas are equal** (1° latitude × adjusted longitude so
        // `Δλ · cos φ` is constant). An equal-area projection must map
        // them to planar quads of equal area.
        let p = AlbersEqualAreaConic::usa();
        let lat_ref = 40.0_f64;
        let dlon_ref = 1.0_f64;
        let area_at = |lat: f64| -> f64 {
            let dlat = 0.5_f64;
            // Adjust longitude span so Δλ · cos φ is constant ⇒ ground
            // area is constant.
            let dlon = dlon_ref * (lat_ref.to_radians().cos() / lat.to_radians().cos()) * 0.5;
            let corners = [
                (lat - dlat, -96.0 - dlon),
                (lat - dlat, -96.0 + dlon),
                (lat + dlat, -96.0 + dlon),
                (lat + dlat, -96.0 - dlon),
            ]
            .map(|(la, lo)| p.project(&GeoCoord::from_lat_lon(la, lo)));
            let mut s = 0.0;
            for i in 0..4 {
                let a = corners[i].position;
                let b = corners[(i + 1) % 4].position;
                s += a.x * b.y - b.x * a.y;
            }
            s.abs() * 0.5
        };
        // Compare quads at two mid-CONUS latitudes.
        let a1 = area_at(35.0);
        let a2 = area_at(45.0);
        let rel = (a1 - a2).abs() / a1.max(a2);
        // 1° quad is large enough that second-order curvature causes a
        // small residual; 1% is plenty for a scalar equal-area check.
        assert!(rel < 1e-2, "rel diff {} (a1={}, a2={})", rel, a1, a2);
    }

    #[test]
    fn scale_factor_at_standard_parallel_near_unity() {
        let p = AlbersEqualAreaConic::usa();
        let sf = p.scale_factor(&GeoCoord::from_lat_lon(p.lat_1(), p.lon_origin()));
        assert!((sf - 1.0).abs() < 1e-6, "scale factor at lat_1 = {}", sf);
    }

    #[test]
    fn is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<AlbersEqualAreaConic>();
    }

    #[test]
    fn bounds_exclude_poles() {
        let p = AlbersEqualAreaConic::usa();
        let b = p.projection_bounds();
        assert!(b.north() < 90.0);
        assert!(b.south() > -90.0);
    }
}
