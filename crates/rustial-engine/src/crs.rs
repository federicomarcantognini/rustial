//! Coordinate reference system metadata and transforms.
//!
//! Rustial's renderable vector geometry is stored as WGS-84 latitude,
//! longitude, and altitude. Source importers use this module to convert CRS
//! metadata and source-space coordinates into that canonical representation, or
//! convert WGS-84 query bounds back into source-space coordinates for indexed
//! source reads.

use crate::coord::{GeoCoord, WorldCoord};
use crate::mercator::WebMercator;
use thiserror::Error;

/// Coordinate reference system metadata for a source layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrsInfo {
    /// Source SRS id.
    pub srs_id: i32,
    /// Authority organization, usually `EPSG`.
    pub authority: String,
    /// Authority coordinate system id, usually the EPSG code.
    pub authority_code: i32,
    /// Source CRS definition text.
    pub definition: String,
}

impl CrsInfo {
    /// Create CRS metadata from source fields.
    pub fn new(
        srs_id: i32,
        authority: impl Into<String>,
        authority_code: i32,
        definition: impl Into<String>,
    ) -> Self {
        Self {
            srs_id,
            authority: authority.into(),
            authority_code,
            definition: definition.into(),
        }
    }

    /// Return the EPSG code when the CRS is identified by EPSG metadata.
    pub fn epsg_code(&self) -> Option<i32> {
        if self.authority.eq_ignore_ascii_case("EPSG") && self.authority_code > 0 {
            return Some(self.authority_code);
        }

        match self.srs_id {
            4326 | 3857 | 32601..=32660 | 32701..=32760 => Some(self.srs_id),
            _ => None,
        }
    }

    /// Convert a source-space XY coordinate plus altitude to WGS-84.
    pub fn source_xy_to_wgs84(
        &self,
        source_x: f64,
        source_y: f64,
        altitude: f64,
    ) -> Result<GeoCoord, CrsTransformError> {
        source_xy_to_wgs84(source_x, source_y, altitude, self)
    }

    /// Convert a WGS-84 coordinate to source-space XY plus altitude.
    pub fn wgs84_to_source_xy(&self, coord: GeoCoord) -> Result<WorldCoord, CrsTransformError> {
        wgs84_to_source_xy(coord, self)
    }
}

/// Convert a source-space XY coordinate plus altitude to WGS-84.
///
/// Supported CRSs are EPSG:4326, EPSG:3857, and WGS-84 UTM zones
/// EPSG:32601-32660 / EPSG:32701-32760.
pub fn source_xy_to_wgs84(
    source_x: f64,
    source_y: f64,
    altitude: f64,
    crs: &CrsInfo,
) -> Result<GeoCoord, CrsTransformError> {
    let epsg_code = crs.epsg_code().ok_or_else(|| unsupported_crs(crs))?;
    match epsg_code {
        4326 => checked_geo_coord(source_y, source_x, altitude),
        3857 => {
            let geo = WebMercator::unproject(&WorldCoord::new(source_x, source_y, altitude));
            checked_geo_coord(geo.lat, geo.lon, geo.alt)
        }
        32601..=32660 => utm_to_wgs84(source_x, source_y, epsg_code - 32600, true, altitude),
        32701..=32760 => utm_to_wgs84(source_x, source_y, epsg_code - 32700, false, altitude),
        _ => Err(unsupported_crs(crs)),
    }
}

/// Convert a WGS-84 coordinate to source-space XY plus altitude.
///
/// Supported CRSs are EPSG:4326, EPSG:3857, and WGS-84 UTM zones
/// EPSG:32601-32660 / EPSG:32701-32760.
pub fn wgs84_to_source_xy(coord: GeoCoord, crs: &CrsInfo) -> Result<WorldCoord, CrsTransformError> {
    let coord = checked_wgs84_coord(coord)?;
    let epsg_code = crs.epsg_code().ok_or_else(|| unsupported_crs(crs))?;
    match epsg_code {
        4326 => checked_source_coord(coord.lon, coord.lat, coord.alt),
        3857 => {
            let world = WebMercator::project_checked(&coord).ok_or_else(|| {
                CrsTransformError::InvalidCoordinate(
                    "WGS-84 coordinate is outside Web Mercator latitude range".into(),
                )
            })?;
            checked_source_coord(world.position.x, world.position.y, world.position.z)
        }
        32601..=32660 => wgs84_to_utm(coord, epsg_code - 32600, true),
        32701..=32760 => wgs84_to_utm(coord, epsg_code - 32700, false),
        _ => Err(unsupported_crs(crs)),
    }
}

/// Errors from CRS transformation.
#[derive(Debug, Clone, Error, PartialEq)]
pub enum CrsTransformError {
    /// The source CRS is not supported by Rustial's built-in transform set.
    #[error(
        "unsupported CRS: srs_id={srs_id}, authority={authority}, authority_code={authority_code}"
    )]
    UnsupportedCrs {
        /// Source SRS id.
        srs_id: i32,
        /// Authority organization.
        authority: String,
        /// Authority coordinate system id.
        authority_code: i32,
    },
    /// A decoded coordinate was not finite or did not fit the WGS-84 range.
    #[error("invalid CRS coordinate: {0}")]
    InvalidCoordinate(String),
}

fn checked_geo_coord(lat: f64, lon: f64, altitude: f64) -> Result<GeoCoord, CrsTransformError> {
    GeoCoord::try_new(lat, lon, altitude)
        .map_err(|error| CrsTransformError::InvalidCoordinate(error.to_string()))
}

fn checked_wgs84_coord(coord: GeoCoord) -> Result<GeoCoord, CrsTransformError> {
    GeoCoord::try_new(coord.lat, coord.lon, coord.alt)
        .map_err(|error| CrsTransformError::InvalidCoordinate(error.to_string()))
}

fn checked_source_coord(
    source_x: f64,
    source_y: f64,
    altitude: f64,
) -> Result<WorldCoord, CrsTransformError> {
    if source_x.is_finite() && source_y.is_finite() && altitude.is_finite() {
        Ok(WorldCoord::new(source_x, source_y, altitude))
    } else {
        Err(CrsTransformError::InvalidCoordinate(
            "source coordinate contains a non-finite component".into(),
        ))
    }
}

fn unsupported_crs(crs: &CrsInfo) -> CrsTransformError {
    CrsTransformError::UnsupportedCrs {
        srs_id: crs.srs_id,
        authority: crs.authority.clone(),
        authority_code: crs.authority_code,
    }
}

fn utm_to_wgs84(
    easting: f64,
    northing: f64,
    zone: i32,
    northern_hemisphere: bool,
    altitude: f64,
) -> Result<GeoCoord, CrsTransformError> {
    if !easting.is_finite() || !northing.is_finite() || !altitude.is_finite() {
        return Err(CrsTransformError::InvalidCoordinate(
            "UTM coordinate contains a non-finite component".into(),
        ));
    }

    let semi_major_axis = 6_378_137.0_f64;
    let flattening = 1.0 / 298.257_223_563_f64;
    let eccentricity_sq = flattening * (2.0 - flattening);
    let second_eccentricity_sq = eccentricity_sq / (1.0 - eccentricity_sq);
    let scale_factor = 0.9996_f64;

    let easting_offset = easting - 500_000.0;
    let northing_offset = if northern_hemisphere {
        northing
    } else {
        northing - 10_000_000.0
    };

    let meridional_arc = northing_offset / scale_factor;
    let meridional_coeff = semi_major_axis
        * (1.0
            - eccentricity_sq / 4.0
            - 3.0 * eccentricity_sq.powi(2) / 64.0
            - 5.0 * eccentricity_sq.powi(3) / 256.0);
    let mu = meridional_arc / meridional_coeff;
    let eccentricity_prime =
        (1.0 - (1.0 - eccentricity_sq).sqrt()) / (1.0 + (1.0 - eccentricity_sq).sqrt());

    let footprint_lat = mu
        + (3.0 * eccentricity_prime / 2.0 - 27.0 * eccentricity_prime.powi(3) / 32.0)
            * (2.0 * mu).sin()
        + (21.0 * eccentricity_prime.powi(2) / 16.0 - 55.0 * eccentricity_prime.powi(4) / 32.0)
            * (4.0 * mu).sin()
        + (151.0 * eccentricity_prime.powi(3) / 96.0) * (6.0 * mu).sin()
        + (1097.0 * eccentricity_prime.powi(4) / 512.0) * (8.0 * mu).sin();

    let sin_footprint = footprint_lat.sin();
    let cos_footprint = footprint_lat.cos();
    let tan_footprint = footprint_lat.tan();
    let radius_prime_vertical =
        semi_major_axis / (1.0 - eccentricity_sq * sin_footprint.powi(2)).sqrt();
    let radius_meridian = semi_major_axis * (1.0 - eccentricity_sq)
        / (1.0 - eccentricity_sq * sin_footprint.powi(2)).powf(1.5);
    let tangent_sq = tan_footprint.powi(2);
    let second_eccentricity_cos_sq = second_eccentricity_sq * cos_footprint.powi(2);
    let normalized_easting = easting_offset / (radius_prime_vertical * scale_factor);

    let latitude_rad = footprint_lat
        - (radius_prime_vertical * tan_footprint / radius_meridian)
            * (normalized_easting.powi(2) / 2.0
                - (5.0 + 3.0 * tangent_sq + 10.0 * second_eccentricity_cos_sq
                    - 4.0 * second_eccentricity_cos_sq.powi(2)
                    - 9.0 * second_eccentricity_sq)
                    * normalized_easting.powi(4)
                    / 24.0
                + (61.0
                    + 90.0 * tangent_sq
                    + 298.0 * second_eccentricity_cos_sq
                    + 45.0 * tangent_sq.powi(2)
                    - 252.0 * second_eccentricity_sq
                    - 3.0 * second_eccentricity_cos_sq.powi(2))
                    * normalized_easting.powi(6)
                    / 720.0);

    let central_meridian_rad = ((zone as f64 - 1.0) * 6.0 - 180.0 + 3.0).to_radians();
    let longitude_rad = central_meridian_rad
        + (normalized_easting
            - (1.0 + 2.0 * tangent_sq + second_eccentricity_cos_sq) * normalized_easting.powi(3)
                / 6.0
            + (5.0 - 2.0 * second_eccentricity_cos_sq + 28.0 * tangent_sq
                - 3.0 * second_eccentricity_cos_sq.powi(2)
                + 8.0 * second_eccentricity_sq
                + 24.0 * tangent_sq.powi(2))
                * normalized_easting.powi(5)
                / 120.0)
            / cos_footprint;

    checked_geo_coord(
        latitude_rad.to_degrees(),
        longitude_rad.to_degrees(),
        altitude,
    )
}

fn wgs84_to_utm(
    coord: GeoCoord,
    zone: i32,
    northern_hemisphere: bool,
) -> Result<WorldCoord, CrsTransformError> {
    if northern_hemisphere && !(0.0..=84.0).contains(&coord.lat) {
        return Err(CrsTransformError::InvalidCoordinate(
            "WGS-84 coordinate is outside EPSG northern UTM latitude range".into(),
        ));
    }
    if !northern_hemisphere && !(-80.0..=0.0).contains(&coord.lat) {
        return Err(CrsTransformError::InvalidCoordinate(
            "WGS-84 coordinate is outside EPSG southern UTM latitude range".into(),
        ));
    }

    let semi_major_axis = 6_378_137.0_f64;
    let flattening = 1.0 / 298.257_223_563_f64;
    let eccentricity_sq = flattening * (2.0 - flattening);
    let second_eccentricity_sq = eccentricity_sq / (1.0 - eccentricity_sq);
    let scale_factor = 0.9996_f64;

    let latitude_rad = coord.lat.to_radians();
    let longitude_rad = coord.lon.to_radians();
    let central_meridian_rad = ((zone as f64 - 1.0) * 6.0 - 180.0 + 3.0).to_radians();

    let sin_lat = latitude_rad.sin();
    let cos_lat = latitude_rad.cos();
    let tan_lat = latitude_rad.tan();
    let radius_prime_vertical = semi_major_axis / (1.0 - eccentricity_sq * sin_lat.powi(2)).sqrt();
    let tangent_sq = tan_lat.powi(2);
    let second_eccentricity_cos_sq = second_eccentricity_sq * cos_lat.powi(2);
    let normalized_longitude = cos_lat * (longitude_rad - central_meridian_rad);

    let meridional_arc = semi_major_axis
        * ((1.0
            - eccentricity_sq / 4.0
            - 3.0 * eccentricity_sq.powi(2) / 64.0
            - 5.0 * eccentricity_sq.powi(3) / 256.0)
            * latitude_rad
            - (3.0 * eccentricity_sq / 8.0
                + 3.0 * eccentricity_sq.powi(2) / 32.0
                + 45.0 * eccentricity_sq.powi(3) / 1024.0)
                * (2.0 * latitude_rad).sin()
            + (15.0 * eccentricity_sq.powi(2) / 256.0 + 45.0 * eccentricity_sq.powi(3) / 1024.0)
                * (4.0 * latitude_rad).sin()
            - (35.0 * eccentricity_sq.powi(3) / 3072.0) * (6.0 * latitude_rad).sin());

    let easting = 500_000.0
        + scale_factor
            * radius_prime_vertical
            * (normalized_longitude
                + (1.0 - tangent_sq + second_eccentricity_cos_sq) * normalized_longitude.powi(3)
                    / 6.0
                + (5.0 - 18.0 * tangent_sq
                    + tangent_sq.powi(2)
                    + 72.0 * second_eccentricity_cos_sq
                    - 58.0 * second_eccentricity_sq)
                    * normalized_longitude.powi(5)
                    / 120.0);

    let mut northing = scale_factor
        * (meridional_arc
            + radius_prime_vertical
                * tan_lat
                * (normalized_longitude.powi(2) / 2.0
                    + (5.0 - tangent_sq
                        + 9.0 * second_eccentricity_cos_sq
                        + 4.0 * second_eccentricity_cos_sq.powi(2))
                        * normalized_longitude.powi(4)
                        / 24.0
                    + (61.0 - 58.0 * tangent_sq
                        + tangent_sq.powi(2)
                        + 600.0 * second_eccentricity_cos_sq
                        - 330.0 * second_eccentricity_sq)
                        * normalized_longitude.powi(6)
                        / 720.0));

    if !northern_hemisphere {
        northing += 10_000_000.0;
    }

    checked_source_coord(easting, northing, coord.alt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epsg_code_uses_authority_first() {
        let crs = CrsInfo::new(9999, "EPSG", 32637, "");
        assert_eq!(crs.epsg_code(), Some(32637));
    }

    #[test]
    fn epsg_code_falls_back_to_supported_srs_id() {
        let crs = CrsInfo::new(3857, "", 0, "");
        assert_eq!(crs.epsg_code(), Some(3857));
    }

    #[test]
    fn wgs84_lon_lat_to_geo_coord() {
        let crs = CrsInfo::new(4326, "EPSG", 4326, "");
        let coord = crs.source_xy_to_wgs84(17.0, 51.1, 12.0).unwrap();
        assert!((coord.lon - 17.0).abs() < 1e-12);
        assert!((coord.lat - 51.1).abs() < 1e-12);
        assert!((coord.alt - 12.0).abs() < 1e-12);
    }

    #[test]
    fn web_mercator_to_wgs84_roundtrip() {
        let crs = CrsInfo::new(3857, "EPSG", 3857, "");
        let world = WebMercator::project(&GeoCoord::new(51.1, 17.0, 12.0));
        let coord = crs
            .source_xy_to_wgs84(world.position.x, world.position.y, world.position.z)
            .unwrap();
        assert!((coord.lon - 17.0).abs() < 1e-8);
        assert!((coord.lat - 51.1).abs() < 1e-8);
        assert!((coord.alt - 12.0).abs() < 1e-12);
    }

    #[test]
    fn wgs84_to_web_mercator_roundtrip() {
        let crs = CrsInfo::new(3857, "EPSG", 3857, "");
        let coord = GeoCoord::new(51.1, 17.0, 12.0);
        let source = crs.wgs84_to_source_xy(coord).unwrap();
        let roundtrip = crs
            .source_xy_to_wgs84(source.position.x, source.position.y, source.position.z)
            .unwrap();
        assert!((roundtrip.lon - coord.lon).abs() < 1e-8);
        assert!((roundtrip.lat - coord.lat).abs() < 1e-8);
        assert!((roundtrip.alt - coord.alt).abs() < 1e-12);
    }

    #[test]
    fn utm_zone_37_to_wgs84() {
        let crs = CrsInfo::new(32637, "EPSG", 32637, "");
        let coord = crs
            .source_xy_to_wgs84(600_000.0, 2_300_000.0, 12.5)
            .unwrap();
        assert!(coord.lat > 0.0 && coord.lat < 84.0, "lat={}", coord.lat);
        assert!(coord.lon > 36.0 && coord.lon < 42.0, "lon={}", coord.lon);
        assert!((coord.alt - 12.5).abs() < f64::EPSILON);
    }

    #[test]
    fn wgs84_to_utm_zone_37_roundtrip() {
        let crs = CrsInfo::new(32637, "EPSG", 32637, "");
        let source = WorldCoord::new(600_000.0, 2_300_000.0, 12.5);
        let coord = crs
            .source_xy_to_wgs84(source.position.x, source.position.y, source.position.z)
            .unwrap();
        let roundtrip = crs.wgs84_to_source_xy(coord).unwrap();
        assert!((roundtrip.position.x - source.position.x).abs() < 0.05);
        assert!((roundtrip.position.y - source.position.y).abs() < 0.05);
        assert!((roundtrip.position.z - source.position.z).abs() < f64::EPSILON);
    }

    #[test]
    fn unsupported_crs_is_error() {
        let crs = CrsInfo::new(31370, "EPSG", 31370, "");
        let error = crs.source_xy_to_wgs84(0.0, 0.0, 0.0).unwrap_err();
        assert!(matches!(error, CrsTransformError::UnsupportedCrs { .. }));
    }
}
