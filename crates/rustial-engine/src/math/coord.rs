//! Geographic and projected coordinate types.
//!
//! # Overview
//!
//! This module defines the two fundamental coordinate types used
//! throughout the rustial workspace:
//!
//! - [`GeoCoord`] -- a position on the Earth's surface in WGS-84
//!   degrees + altitude.
//! - [`WorldCoord`] -- a position in projected world space (meters),
//!   typically EPSG:3857 (Web Mercator).
//!
//! The conversion between them is performed by a [`Projection`]
//! implementation (e.g. [`WebMercator`], [`Equirectangular`]).
//!
//! ```text
//! GeoCoord (lat/lon degrees, WGS-84)
//!     |  Projection::project()
//!     v
//! WorldCoord (meters, EPSG:3857, right-handed Z-up)
//! ```
//!
//! # Coordinate conventions
//!
//! | Type | X / lon | Y / lat | Z / alt |
//! |------|---------|---------|---------|
//! | `GeoCoord` | east (+) / west (-) | north (+) / south (-) | meters above ellipsoid |
//! | `WorldCoord` | east | north | up |
//!
//! # Web Mercator latitude limit
//!
//! The constant [`MAX_MERCATOR_LAT`] (~85.051 129 degrees) is the
//! latitude at which the Mercator projection reaches +/-pi * R.
//! It is derived from `atan(sinh(pi))` converted to degrees.
//! Coordinates beyond this limit produce infinite projected values
//! and are rejected by [`GeoCoord::is_web_mercator_valid`].
//!
//! [`Projection`]: crate::Projection
//! [`WebMercator`]: crate::WebMercator
//! [`Equirectangular`]: crate::Equirectangular

use crate::contracts::robustness::RobustnessError;
use glam::DVec3;
use std::fmt;

/// Maximum latitude supported by Web Mercator (~85.051 129 degrees).
///
/// Derived from `atan(sinh(pi))` in degrees.  Beyond this latitude the
/// Mercator projection yields infinite Y values.  Used by
/// [`GeoCoord::is_web_mercator_valid`] and
/// [`GeoCoord::clamped_mercator`].
pub(crate) const MAX_MERCATOR_LAT: f64 = 85.051_129;

// ---------------------------------------------------------------------------
// GeoCoord
// ---------------------------------------------------------------------------

/// A geographic coordinate in WGS-84 (latitude / longitude in degrees,
/// altitude in meters).
///
/// # Construction
///
/// | Method | Validation | Altitude |
/// |--------|-----------|----------|
/// | [`new`](Self::new) | `debug_assert` only | explicit |
/// | [`from_lat_lon`](Self::from_lat_lon) | `debug_assert` only | 0.0 |
/// | [`new_checked`](Self::new_checked) | returns `Option` | explicit |
/// | [`try_new`](Self::try_new) | returns `Result` | explicit |
/// | `From<(f64, f64)>` | `debug_assert` only | 0.0 |
/// | `From<(f64, f64, f64)>` | `debug_assert` only | explicit |
/// | `From<[f64; 2]>` | `debug_assert` only | 0.0 |
/// | `From<[f64; 3]>` | `debug_assert` only | explicit |
///
/// # Default
///
/// `Default` returns Null Island: `(0, 0, 0)`.
///
/// # Display
///
/// Formats as `"51.100000 N 17.000000 E 100.0m"` (absolute lat/lon
/// with hemisphere suffix).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GeoCoord {
    /// Latitude in degrees, positive north (`[-90, 90]`).
    pub lat: f64,
    /// Longitude in degrees, positive east (`[-180, 180]`).
    pub lon: f64,
    /// Altitude above the WGS-84 ellipsoid, in meters.
    pub alt: f64,
}

impl GeoCoord {
    /// Create a new geographic coordinate.
    ///
    /// # Panics (debug only)
    ///
    /// Debug-asserts that latitude is in `[-90, 90]` and longitude is
    /// in `[-180, 180]`, with a small tolerance for floating-point
    /// rounding.  In release builds the values are unchecked -- use
    /// [`new_checked`](Self::new_checked) when the inputs come from
    /// untrusted sources.
    #[inline]
    pub fn new(lat: f64, lon: f64, alt: f64) -> Self {
        const EPS: f64 = 1e-10;
        debug_assert!(
            (-90.0 - EPS..=90.0 + EPS).contains(&lat),
            "latitude {lat} out of range [-90, 90]"
        );
        debug_assert!(
            (-180.0 - EPS..=180.0 + EPS).contains(&lon),
            "longitude {lon} out of range [-180, 180]"
        );
        Self { lat, lon, alt }
    }

    /// Convenience constructor without altitude (defaults to 0.0).
    #[inline]
    pub fn from_lat_lon(lat: f64, lon: f64) -> Self {
        Self::new(lat, lon, 0.0)
    }

    /// Fallible constructor for untrusted host input.
    ///
    /// Valid ranges: latitude `[-90, 90]`, longitude `[-180, 180]`, and all
    /// three coordinates must be finite.
    #[inline]
    pub fn try_new(lat: f64, lon: f64, alt: f64) -> Result<Self, RobustnessError> {
        if !lat.is_finite() {
            return Err(RobustnessError::NonFinite { parameter: "lat" });
        }
        if !lon.is_finite() {
            return Err(RobustnessError::NonFinite { parameter: "lon" });
        }
        if !alt.is_finite() {
            return Err(RobustnessError::NonFinite { parameter: "alt" });
        }
        if !(-90.0..=90.0).contains(&lat) {
            return Err(RobustnessError::InvalidBounds {
                reason: "latitude must be in [-90, 90]",
            });
        }
        if !(-180.0..=180.0).contains(&lon) {
            return Err(RobustnessError::InvalidBounds {
                reason: "longitude must be in [-180, 180]",
            });
        }
        Ok(Self { lat, lon, alt })
    }

    /// Fallible convenience constructor without altitude.
    #[inline]
    pub fn try_from_lat_lon(lat: f64, lon: f64) -> Result<Self, RobustnessError> {
        Self::try_new(lat, lon, 0.0)
    }

    /// Checked constructor that returns `None` for out-of-range values.
    ///
    /// Valid ranges: latitude `[-90, 90]`, longitude `[-180, 180]`.
    /// Altitude is unrestricted.
    #[inline]
    pub fn new_checked(lat: f64, lon: f64, alt: f64) -> Option<Self> {
        if !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
            return None;
        }
        Some(Self { lat, lon, alt })
    }

    /// Whether this coordinate is within the valid range for Web
    /// Mercator projection.
    ///
    /// Returns `true` when `|lat| <= 85.051129` and `|lon| <= 180`.
    #[inline]
    pub fn is_web_mercator_valid(&self) -> bool {
        self.lat.abs() <= MAX_MERCATOR_LAT && self.lon.abs() <= 180.0
    }

    /// Clamp latitude to the Web Mercator valid range and **wrap**
    /// longitude to `[-180, 180]`.
    ///
    /// Note: latitude is *clamped* (saturated), but longitude is
    /// *wrapped* via modular arithmetic so that e.g. 200.0 becomes
    /// -160.0.  Altitude is preserved unchanged.
    #[inline]
    pub fn clamped_mercator(&self) -> Self {
        let lat = self.lat.clamp(-MAX_MERCATOR_LAT, MAX_MERCATOR_LAT);
        let mut lon = self.lon % 360.0;
        if lon > 180.0 {
            lon -= 360.0;
        }
        if lon < -180.0 {
            lon += 360.0;
        }
        Self {
            lat,
            lon,
            alt: self.alt,
        }
    }
}

impl Default for GeoCoord {
    /// Returns Null Island: `(lat=0, lon=0, alt=0)`.
    fn default() -> Self {
        Self {
            lat: 0.0,
            lon: 0.0,
            alt: 0.0,
        }
    }
}

impl fmt::Display for GeoCoord {
    /// Formats as `"51.100000 N 17.000000 E 100.0m"`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ns = if self.lat >= 0.0 { 'N' } else { 'S' };
        let ew = if self.lon >= 0.0 { 'E' } else { 'W' };
        write!(
            f,
            "{:.6} {} {:.6} {} {:.1}m",
            self.lat.abs(),
            ns,
            self.lon.abs(),
            ew,
            self.alt
        )
    }
}

// -- From conversions for GeoCoord ----------------------------------------

impl From<(f64, f64)> for GeoCoord {
    /// Create from `(lat, lon)` with altitude 0.
    #[inline]
    fn from((lat, lon): (f64, f64)) -> Self {
        Self::from_lat_lon(lat, lon)
    }
}

impl From<(f64, f64, f64)> for GeoCoord {
    /// Create from `(lat, lon, alt)`.
    #[inline]
    fn from((lat, lon, alt): (f64, f64, f64)) -> Self {
        Self::new(lat, lon, alt)
    }
}

impl From<[f64; 2]> for GeoCoord {
    /// Create from `[lat, lon]` with altitude 0.
    #[inline]
    fn from(arr: [f64; 2]) -> Self {
        Self::from_lat_lon(arr[0], arr[1])
    }
}

impl From<[f64; 3]> for GeoCoord {
    /// Create from `[lat, lon, alt]`.
    #[inline]
    fn from(arr: [f64; 3]) -> Self {
        Self::new(arr[0], arr[1], arr[2])
    }
}

impl From<GeoCoord> for (f64, f64, f64) {
    /// Convert to `(lat, lon, alt)`.
    #[inline]
    fn from(c: GeoCoord) -> Self {
        (c.lat, c.lon, c.alt)
    }
}

impl From<GeoCoord> for [f64; 3] {
    /// Convert to `[lat, lon, alt]`.
    #[inline]
    fn from(c: GeoCoord) -> Self {
        [c.lat, c.lon, c.alt]
    }
}

// ---------------------------------------------------------------------------
// WorldCoord
// ---------------------------------------------------------------------------

/// A position in projected world space (meters, typically EPSG:3857).
///
/// The coordinate system is **right-handed Z-up**:
///
/// - **X** points east
/// - **Y** points north
/// - **Z** points up (altitude / terrain elevation)
///
/// Backed by a [`glam::DVec3`] for f64 precision.  The engine performs
/// all math in f64 and only casts to f32 at GPU upload time
/// (camera-relative to avoid jitter).
///
/// # Default
///
/// `Default` returns the origin `(0, 0, 0)`.
///
/// # Display
///
/// Formats as `"(1234.56, 5678.90, 0.00)m"`.
///
/// # Serde
///
/// When the `serde` feature is enabled, serializes as
/// `{ "x": ..., "y": ..., "z": ... }` (manual impl because `DVec3`
/// does not derive serde).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldCoord {
    /// The 3D position vector in meters (X=east, Y=north, Z=up).
    pub position: DVec3,
}

impl WorldCoord {
    /// Create a new world coordinate from meters.
    #[inline]
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self {
            position: DVec3::new(x, y, z),
        }
    }
}

impl Default for WorldCoord {
    /// Returns the origin `(0, 0, 0)`.
    fn default() -> Self {
        Self {
            position: DVec3::ZERO,
        }
    }
}

impl fmt::Display for WorldCoord {
    /// Formats as `"(x, y, z)m"` with 2 decimal places.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "({:.2}, {:.2}, {:.2})m",
            self.position.x, self.position.y, self.position.z
        )
    }
}

// -- From conversions for WorldCoord --------------------------------------

impl From<DVec3> for WorldCoord {
    /// Wrap a `DVec3` as a `WorldCoord`.
    #[inline]
    fn from(v: DVec3) -> Self {
        Self { position: v }
    }
}

impl From<WorldCoord> for DVec3 {
    /// Extract the inner `DVec3`.
    #[inline]
    fn from(c: WorldCoord) -> Self {
        c.position
    }
}

impl From<[f64; 3]> for WorldCoord {
    /// Create from `[x, y, z]` in meters.
    #[inline]
    fn from(arr: [f64; 3]) -> Self {
        Self::new(arr[0], arr[1], arr[2])
    }
}

impl From<WorldCoord> for [f64; 3] {
    /// Convert to `[x, y, z]` in meters.
    #[inline]
    fn from(c: WorldCoord) -> Self {
        [c.position.x, c.position.y, c.position.z]
    }
}

// -- Serde for WorldCoord (manual, because DVec3 has no serde derive) -----

#[cfg(feature = "serde")]
impl serde::Serialize for WorldCoord {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut s = serializer.serialize_struct("WorldCoord", 3)?;
        s.serialize_field("x", &self.position.x)?;
        s.serialize_field("y", &self.position.y)?;
        s.serialize_field("z", &self.position.z)?;
        s.end()
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for WorldCoord {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Helper {
            x: f64,
            y: f64,
            z: f64,
        }
        let h = Helper::deserialize(deserializer)?;
        Ok(Self::new(h.x, h.y, h.z))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -- GeoCoord construction --------------------------------------------

    #[test]
    fn default_geo_coord() {
        let c = GeoCoord::default();
        assert_eq!(c.lat, 0.0);
        assert_eq!(c.lon, 0.0);
        assert_eq!(c.alt, 0.0);
    }

    #[test]
    fn geo_coord_checked_valid() {
        assert!(GeoCoord::new_checked(45.0, 90.0, 0.0).is_some());
    }

    #[test]
    fn geo_coord_checked_invalid_lat() {
        assert!(GeoCoord::new_checked(91.0, 0.0, 0.0).is_none());
    }

    #[test]
    fn geo_coord_checked_invalid_lon() {
        assert!(GeoCoord::new_checked(0.0, 181.0, 0.0).is_none());
    }

    #[test]
    fn geo_coord_checked_boundary_values() {
        // Exact boundary values must be accepted.
        assert!(GeoCoord::new_checked(90.0, 180.0, 0.0).is_some());
        assert!(GeoCoord::new_checked(-90.0, -180.0, 0.0).is_some());
    }

    // -- GeoCoord Display -------------------------------------------------

    #[test]
    fn geo_coord_display_north_east() {
        let c = GeoCoord::new(51.1, 17.0, 100.0);
        let s = format!("{c}");
        assert!(s.contains('N'));
        assert!(s.contains('E'));
        assert!(s.contains("100.0m"));
    }

    #[test]
    fn geo_coord_display_south_west() {
        let c = GeoCoord::new(-33.9, -70.6, 0.0);
        let s = format!("{c}");
        assert!(s.contains('S'));
        assert!(s.contains('W'));
    }

    // -- GeoCoord From conversions ----------------------------------------

    #[test]
    fn from_tuple_2() {
        let c: GeoCoord = (51.1, 17.0).into();
        assert_eq!(c.lat, 51.1);
        assert_eq!(c.lon, 17.0);
        assert_eq!(c.alt, 0.0);
    }

    #[test]
    fn from_tuple_3() {
        let c: GeoCoord = (51.1, 17.0, 500.0).into();
        assert_eq!(c.lat, 51.1);
        assert_eq!(c.lon, 17.0);
        assert_eq!(c.alt, 500.0);
    }

    #[test]
    fn from_array_2() {
        let c: GeoCoord = [51.1, 17.0].into();
        assert_eq!(c.lat, 51.1);
        assert_eq!(c.lon, 17.0);
        assert_eq!(c.alt, 0.0);
    }

    #[test]
    fn from_array_3() {
        let c: GeoCoord = [51.1, 17.0, 100.0].into();
        assert_eq!(c.lat, 51.1);
        assert_eq!(c.alt, 100.0);
    }

    #[test]
    fn into_tuple() {
        let c = GeoCoord::new(51.1, 17.0, 100.0);
        let (lat, lon, alt): (f64, f64, f64) = c.into();
        assert_eq!(lat, 51.1);
        assert_eq!(lon, 17.0);
        assert_eq!(alt, 100.0);
    }

    #[test]
    fn into_array() {
        let c = GeoCoord::new(51.1, 17.0, 100.0);
        let arr: [f64; 3] = c.into();
        assert_eq!(arr, [51.1, 17.0, 100.0]);
    }

    // -- GeoCoord Mercator helpers ----------------------------------------

    #[test]
    fn is_web_mercator_valid() {
        assert!(GeoCoord::from_lat_lon(51.0, 17.0).is_web_mercator_valid());
        assert!(!GeoCoord::from_lat_lon(86.0, 17.0).is_web_mercator_valid());
    }

    #[test]
    fn clamped_mercator_positive_overflow() {
        let c = GeoCoord {
            lat: 89.0,
            lon: 200.0,
            alt: 42.0,
        };
        let m = c.clamped_mercator();
        assert!(m.lat <= MAX_MERCATOR_LAT);
        assert!(m.lon >= -180.0 && m.lon <= 180.0);
        // 200 % 360 = 200, then 200 - 360 = -160.
        assert!((m.lon - (-160.0)).abs() < 1e-10);
        // Altitude must be preserved.
        assert_eq!(m.alt, 42.0);
    }

    #[test]
    fn clamped_mercator_negative_overflow() {
        let c = GeoCoord {
            lat: -89.0,
            lon: -200.0,
            alt: 0.0,
        };
        let m = c.clamped_mercator();
        assert!(m.lat >= -MAX_MERCATOR_LAT);
        // -200 % 360 = -200, then -200 + 360 = 160.
        assert!((m.lon - 160.0).abs() < 1e-10);
    }

    #[test]
    fn clamped_mercator_already_valid() {
        let c = GeoCoord::from_lat_lon(51.0, 17.0);
        let m = c.clamped_mercator();
        assert!((m.lat - 51.0).abs() < 1e-10);
        assert!((m.lon - 17.0).abs() < 1e-10);
    }

    // -- WorldCoord construction ------------------------------------------

    #[test]
    fn default_world_coord() {
        let c = WorldCoord::default();
        assert_eq!(c.position, DVec3::ZERO);
    }

    // -- WorldCoord Display -----------------------------------------------

    #[test]
    fn world_coord_display() {
        let c = WorldCoord::new(1.0, 2.0, 3.0);
        let s = format!("{c}");
        assert!(s.contains("1.00"));
        assert!(s.contains("2.00"));
        assert!(s.contains("3.00"));
        assert!(s.ends_with(")m"));
    }

    // -- WorldCoord From conversions --------------------------------------

    #[test]
    fn world_coord_from_dvec3() {
        let v = DVec3::new(1.0, 2.0, 3.0);
        let c: WorldCoord = v.into();
        assert_eq!(c.position, v);
        let back: DVec3 = c.into();
        assert_eq!(back, v);
    }

    #[test]
    fn world_coord_from_array() {
        let c: WorldCoord = [10.0, 20.0, 30.0].into();
        assert_eq!(c.position.x, 10.0);
        assert_eq!(c.position.y, 20.0);
        assert_eq!(c.position.z, 30.0);
    }

    #[test]
    fn world_coord_into_array() {
        let c = WorldCoord::new(10.0, 20.0, 30.0);
        let arr: [f64; 3] = c.into();
        assert_eq!(arr, [10.0, 20.0, 30.0]);
    }
}
