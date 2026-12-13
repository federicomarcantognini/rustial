//! Map-independent WGS84 geographic coordinates and local tangent metres.

use crate::{Ellipsoid, GeoCoord, RobustnessError};
use glam::DVec3;
use thiserror::Error;

/// Failure to construct or use a [`LocalMetricFrame`].
#[derive(Debug, Clone, Copy, PartialEq, Error)]
pub enum LocalMetricFrameError {
    /// Geographic latitude/longitude is out of range or a component is nonfinite.
    #[error("invalid geographic coordinate: {0}")]
    InvalidGeographic(#[from] RobustnessError),
    /// An east, north, or up component is NaN or infinite.
    #[error("local coordinates must be finite")]
    NonFiniteLocal,
    /// Arithmetic overflowed or the inverse did not converge.
    #[error("coordinate conversion is not numerically representable")]
    NumericalFailure,
    /// A deep-Earth position has no supported, unambiguous geodetic inverse.
    #[error("position is in the unsupported deep-Earth region")]
    UndefinedGeographic,
}

/// A fixed WGS84 tangent frame anchored at a validated [`GeoCoord`].
///
/// Local [`DVec3`] components are **east, north, up in metres**. Conversion
/// uses ellipsoidal Earth-centred Earth-fixed (ECEF) coordinates followed by
/// a rigid ENU rotation, not a map projection or a latitude scale approximation.
/// No map state, renderer, or camera is required.
///
/// Geographic altitude is height above the **WGS84 ellipsoid**, not orthometric
/// (mean sea level) or terrain-relative height. Local up is measured along the
/// anchor's ellipsoid normal. Consequently, `up = 0` describes the tangent
/// plane, not the curved ellipsoid: moving horizontally in that plane increases
/// ellipsoidal altitude. ENU lengths are Cartesian chord/tangent-frame lengths,
/// **not surface geodesic distances**. This is intended for site CAD and
/// circulation geometry, not as a global distance projection.
///
/// Deep-Earth singularities are excluded: geographic altitude must exceed
/// `-a(1-e²)` and ECEF radius must exceed `a e²`. Finite inputs that overflow
/// or whose inverse fails to converge return an error rather than NaN.
#[derive(Debug, Clone, Copy)]
pub struct LocalMetricFrame {
    anchor: GeoCoord,
    origin: DVec3,
    east: DVec3,
    north: DVec3,
    up: DVec3,
}

impl LocalMetricFrame {
    /// Construct a frame with the anchor at local `(0, 0, 0)`.
    ///
    /// Latitude must be in `[-90, 90]`, longitude in `[-180, 180]`, and all
    /// components finite. See the type documentation for the deep-Earth limits.
    /// At a pole, anchor longitude selects the east/north orientation.
    pub fn new(anchor: GeoCoord) -> Result<Self, LocalMetricFrameError> {
        let origin = geographic_to_ecef(anchor)?;
        let (sin_lat, cos_lat) = anchor.lat.to_radians().sin_cos();
        let (sin_lon, cos_lon) = anchor.lon.to_radians().sin_cos();
        Ok(Self {
            anchor,
            origin,
            east: DVec3::new(-sin_lon, cos_lon, 0.0),
            north: DVec3::new(-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat),
            up: DVec3::new(cos_lat * cos_lon, cos_lat * sin_lon, sin_lat),
        })
    }

    /// The validated geographic anchor, including ellipsoidal altitude.
    pub fn anchor(&self) -> GeoCoord {
        self.anchor
    }

    /// Convert a geographic position to east/north/up metres.
    ///
    /// Inputs are validated on every call, including coordinates constructed
    /// directly through public fields. Longitude is not clamped or wrapped.
    pub fn geographic_to_local(
        &self,
        geographic: GeoCoord,
    ) -> Result<DVec3, LocalMetricFrameError> {
        let delta = geographic_to_ecef(geographic)? - self.origin;
        let local = DVec3::new(
            delta.dot(self.east),
            delta.dot(self.north),
            delta.dot(self.up),
        );
        if !local.is_finite() {
            return Err(LocalMetricFrameError::NumericalFailure);
        }
        Ok(local)
    }

    /// Convert east/north/up metres to a geographic position.
    ///
    /// Returned altitude is ellipsoidal, not merely anchor altitude plus local
    /// up. Longitude is in `[-180, 180]`; at the ECEF polar axis it is the anchor
    /// longitude. Nonfinite input, deep-Earth singularities, overflow, and
    /// nonconvergence are reported explicitly.
    pub fn local_to_geographic(&self, local: DVec3) -> Result<GeoCoord, LocalMetricFrameError> {
        if !local.is_finite() {
            return Err(LocalMetricFrameError::NonFiniteLocal);
        }
        if local == DVec3::ZERO {
            return Ok(self.anchor);
        }
        let ecef = self.origin + self.east * local.x + self.north * local.y + self.up * local.z;
        ecef_to_geographic(ecef, self.anchor.lon)
    }
}

fn checked_ecef(ecef: DVec3) -> Result<(), LocalMetricFrameError> {
    let radius = ecef.x.hypot(ecef.y).hypot(ecef.z);
    if !ecef.is_finite() || !radius.is_finite() {
        return Err(LocalMetricFrameError::NumericalFailure);
    }
    if radius <= Ellipsoid::WGS84.a * Ellipsoid::WGS84.e2 {
        return Err(LocalMetricFrameError::UndefinedGeographic);
    }
    Ok(())
}

fn geographic_to_ecef(geo: GeoCoord) -> Result<DVec3, LocalMetricFrameError> {
    GeoCoord::try_new(geo.lat, geo.lon, geo.alt)?;
    let ellipsoid = Ellipsoid::WGS84;
    if geo.alt <= -ellipsoid.a * (1.0 - ellipsoid.e2) {
        return Err(LocalMetricFrameError::UndefinedGeographic);
    }
    let lat = geo.lat.to_radians();
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_lon, cos_lon) = geo.lon.to_radians().sin_cos();
    let n = ellipsoid.radius_of_curvature_n(lat);
    // Same geodetic-to-ECEF equations and axes as math/globe.rs.
    let ecef = DVec3::new(
        (n + geo.alt) * cos_lat * cos_lon,
        (n + geo.alt) * cos_lat * sin_lon,
        (n * (1.0 - ellipsoid.e2) + geo.alt) * sin_lat,
    );
    checked_ecef(ecef)?;
    Ok(ecef)
}

fn ecef_to_geographic(
    ecef: DVec3,
    polar_longitude: f64,
) -> Result<GeoCoord, LocalMetricFrameError> {
    checked_ecef(ecef)?;
    let ellipsoid = Ellipsoid::WGS84;
    let p = ecef.x.hypot(ecef.y);
    if p <= 1e-12 {
        return Ok(GeoCoord::try_new(
            90.0_f64.copysign(ecef.z),
            polar_longitude,
            ecef.z.abs() - ellipsoid.b,
        )?);
    }

    // Bowring initial latitude, as in math/globe.rs. Scale the atan2
    // arguments rather than multiplying ECEF components by Earth radii.
    let theta = (ecef.z / ellipsoid.b).atan2(p / ellipsoid.a);
    let (sin_theta, cos_theta) = theta.sin_cos();
    let mut lat = (ecef.z
        + ellipsoid.second_eccentricity_squared() * ellipsoid.b * sin_theta.powi(3))
    .atan2(p - ellipsoid.e2 * ellipsoid.a * cos_theta.powi(3));

    // Refine the exact ECEF equation z = (N(1-e²)+h) sin(lat),
    // eliminating h with p = (N+h) cos(lat).
    for _ in 0..32 {
        let n = ellipsoid.radius_of_curvature_n(lat);
        let next = (ecef.z + ellipsoid.e2 * n * lat.sin()).atan2(p);
        if (next - lat).abs() <= 1e-14 {
            let (sin_lat, cos_lat) = next.sin_cos();
            // Projection on the ellipsoid normal avoids p/cos(lat) at poles.
            let alt = p * cos_lat + ecef.z * sin_lat
                - ellipsoid.a * (1.0 - ellipsoid.e2 * sin_lat * sin_lat).sqrt();
            if !alt.is_finite() {
                return Err(LocalMetricFrameError::NumericalFailure);
            }
            if alt <= -ellipsoid.a * (1.0 - ellipsoid.e2) {
                return Err(LocalMetricFrameError::UndefinedGeographic);
            }
            return Ok(GeoCoord::try_new(
                next.to_degrees(),
                ecef.y.atan2(ecef.x).to_degrees(),
                alt,
            )?);
        }
        lat = next;
    }
    Err(LocalMetricFrameError::NumericalFailure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{geodesic_destination, Globe};

    fn assert_geo_close(actual: GeoCoord, expected: GeoCoord) {
        assert!((actual.lat - expected.lat).abs() < 1e-9);
        let delta_lon = (actual.lon - expected.lon + 180.0).rem_euclid(360.0) - 180.0;
        assert!(delta_lon.abs() < 1e-9);
        assert!((actual.alt - expected.alt).abs() < 1e-6);
    }

    #[test]
    fn zero_anchor_and_axes() {
        let anchor = GeoCoord::default();
        let frame = LocalMetricFrame::new(anchor).unwrap();
        assert_eq!(frame.anchor(), anchor);
        assert_eq!(frame.geographic_to_local(anchor).unwrap(), DVec3::ZERO);
        assert_eq!(frame.local_to_geographic(DVec3::ZERO).unwrap(), anchor);
        let point = GeoCoord::new(0.001, 0.001, 10.0);
        let ecef = Globe::project(&point).position;
        let local = frame.geographic_to_local(point).unwrap();
        assert_eq!(
            local,
            DVec3::new(ecef.y, ecef.z, ecef.x - Ellipsoid::WGS84.a)
        );
        assert_geo_close(frame.local_to_geographic(local).unwrap(), point);
    }

    #[test]
    fn round_trips_at_latitude_51() {
        let anchor = GeoCoord::new(51.0, 17.0, 123.0);
        let frame = LocalMetricFrame::new(anchor).unwrap();
        assert_eq!(frame.geographic_to_local(anchor).unwrap(), DVec3::ZERO);
        for point in [
            anchor,
            GeoCoord::new(51.001, 17.002, 150.0),
            GeoCoord::new(50.999, 16.998, -25.0),
        ] {
            let local = frame.geographic_to_local(point).unwrap();
            assert_geo_close(frame.local_to_geographic(local).unwrap(), point);
        }
        for local in [
            DVec3::new(100.0, 0.0, 0.0),
            DVec3::new(0.0, 100.0, 0.0),
            DVec3::new(-123.0, 456.0, 7.0),
        ] {
            let geo = frame.local_to_geographic(local).unwrap();
            assert!((frame.geographic_to_local(geo).unwrap() - local).length() < 1e-6);
        }
    }

    #[test]
    fn hundred_metres_east_and_north() {
        let anchor = GeoCoord::new(51.0, 17.0, 0.0);
        let frame = LocalMetricFrame::new(anchor).unwrap();
        for (azimuth, expected) in [
            (std::f64::consts::FRAC_PI_2, DVec3::new(100.0, 0.0, 0.0)),
            (0.0, DVec3::new(0.0, 100.0, 0.0)),
        ] {
            let surface = geodesic_destination(&anchor, azimuth, 100.0).unwrap();
            let local = frame.geographic_to_local(surface).unwrap();
            assert!((local - expected).length() < 0.001);
            assert!(local.z < 0.0); // Curved surface lies below the tangent plane.
            let tangent = frame.local_to_geographic(expected).unwrap();
            assert!(tangent.alt > anchor.alt);
        }
    }

    #[test]
    fn antimeridian_is_continuous() {
        for lon in [179.9999, -179.9999] {
            let frame = LocalMetricFrame::new(GeoCoord::new(51.0, lon, 25.0)).unwrap();
            let point = GeoCoord::new(51.0, -lon, 26.0);
            let local = frame.geographic_to_local(point).unwrap();
            assert!(local.x.abs() < 15.0);
            assert_eq!(local.x.is_sign_positive(), lon.is_sign_positive());
            assert_geo_close(frame.local_to_geographic(local).unwrap(), point);
        }
    }

    #[test]
    fn poles_and_altitude() {
        for lat in [-90.0, 90.0] {
            let anchor = GeoCoord::new(lat, 42.0, 100.0);
            let frame = LocalMetricFrame::new(anchor).unwrap();
            assert_eq!(frame.local_to_geographic(DVec3::ZERO).unwrap(), anchor);
            let local = DVec3::new(100.0, 100.0, 10.0);
            let geo = frame.local_to_geographic(local).unwrap();
            assert!((frame.geographic_to_local(geo).unwrap() - local).length() < 1e-6);
        }
    }

    #[test]
    fn invalid_input_is_explicit() {
        let frame = LocalMetricFrame::new(GeoCoord::default()).unwrap();
        for geo in [
            GeoCoord {
                lat: 91.0,
                lon: 0.0,
                alt: 0.0,
            },
            GeoCoord {
                lat: 0.0,
                lon: 181.0,
                alt: 0.0,
            },
            GeoCoord {
                lat: f64::NAN,
                lon: 0.0,
                alt: 0.0,
            },
            GeoCoord {
                lat: 0.0,
                lon: f64::INFINITY,
                alt: 0.0,
            },
            GeoCoord {
                lat: 0.0,
                lon: 0.0,
                alt: f64::NEG_INFINITY,
            },
        ] {
            assert!(matches!(
                LocalMetricFrame::new(geo),
                Err(LocalMetricFrameError::InvalidGeographic(_))
            ));
            assert!(matches!(
                frame.geographic_to_local(geo),
                Err(LocalMetricFrameError::InvalidGeographic(_))
            ));
        }
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for local in [
                DVec3::new(value, 0.0, 0.0),
                DVec3::new(0.0, value, 0.0),
                DVec3::new(0.0, 0.0, value),
            ] {
                assert_eq!(
                    frame.local_to_geographic(local),
                    Err(LocalMetricFrameError::NonFiniteLocal)
                );
            }
        }
        assert_eq!(
            frame.local_to_geographic(DVec3::new(0.0, 0.0, -Ellipsoid::WGS84.a)),
            Err(LocalMetricFrameError::UndefinedGeographic)
        );
        assert!(matches!(
            LocalMetricFrame::new(GeoCoord::new(0.0, 0.0, -Ellipsoid::WGS84.a)),
            Err(LocalMetricFrameError::UndefinedGeographic)
        ));
        assert_eq!(
            frame.local_to_geographic(DVec3::splat(f64::MAX)),
            Err(LocalMetricFrameError::NumericalFailure)
        );
    }
}
