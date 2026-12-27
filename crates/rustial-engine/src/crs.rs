//! CRS metadata and pure-Rust reprojection for native and WebAssembly imports.
//!
//! Source XY always means easting/northing or longitude/latitude, independent
//! of EPSG authority axis order. Geographic APIs use degrees. Altitudes remain
//! physical metres; these 2D transforms do not perform vertical datum changes.
//! EPSG definitions use the bundled `crs-definitions` catalogue. WKT1/WKT2 and
//! PROJ strings are accepted for custom CRSs. Datum accuracy is limited to the
//! parameters in that definition; national correction grids are not bundled.

use crate::math::coord::{GeoCoord, WorldCoord};
use thiserror::Error;

mod proj;
mod wkt;

use proj::Proj;

/// Coordinate reference system metadata for a source layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrsInfo {
    /// Source SRS id (not necessarily an EPSG code).
    pub srs_id: i32,
    /// Authority organization, usually `EPSG`.
    pub authority: String,
    /// Authority coordinate system id.
    pub authority_code: i32,
    /// Source WKT or PROJ definition.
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

    /// Create and validate CRS metadata from an EPSG code.
    pub fn from_epsg(code: i32) -> Result<Self, CrsTransformError> {
        let crs = Self::new(code, "EPSG", code, "");
        crs.transform()?;
        Ok(crs)
    }

    /// Create and validate CRS metadata from `EPSG:<code>`, WKT1/WKT2, or PROJ.
    pub fn from_definition(definition: impl Into<String>) -> Result<Self, CrsTransformError> {
        let definition = definition.into();
        let text = definition.trim().trim_start_matches('\u{feff}');
        if text.to_ascii_uppercase().starts_with("EPSG:") {
            let code = text[5..]
                .trim()
                .parse::<i32>()
                .map_err(|error| CrsTransformError::InvalidDefinition(error.to_string()))?;
            return Self::from_epsg(code);
        }
        let mut crs = Self::new(0, "", 0, text);
        if !text.starts_with('+') {
            use wkt::{Builder, Node};
            let node = Builder::new()
                .parse(text)
                .map_err(|error| CrsTransformError::InvalidDefinition(error.to_string()))?;
            let authority = match &node {
                Node::GEOGCRS(geo) => geo.authority.as_ref(),
                Node::PROJCRS(projected) => projected.projection.authority.as_ref(),
                _ => None,
            };
            if let Some(authority) = authority.filter(|auth| auth.name.eq_ignore_ascii_case("EPSG"))
            {
                if let Ok(code) = authority.code.parse::<i32>() {
                    crs.srs_id = code;
                    crs.authority = "EPSG".into();
                    crs.authority_code = code;
                }
            }
        }
        crs.transform()?;
        Ok(crs)
    }

    /// Return a declared EPSG authority code, without guessing from source ids.
    pub fn epsg_code(&self) -> Option<i32> {
        if self.authority.eq_ignore_ascii_case("EPSG") && self.authority_code > 0 {
            Some(self.authority_code)
        } else {
            None
        }
    }

    /// Compile a reusable transform, avoiding CRS parsing for every vertex.
    pub fn transform(&self) -> Result<CrsTransform, CrsTransformError> {
        CrsTransform::new(self)
    }

    /// Convert source XY and altitude to WGS84.
    pub fn source_xy_to_wgs84(
        &self,
        x: f64,
        y: f64,
        alt: f64,
    ) -> Result<GeoCoord, CrsTransformError> {
        source_xy_to_wgs84(x, y, alt, self)
    }

    /// Convert WGS84 to source XY and altitude.
    pub fn wgs84_to_source_xy(&self, coord: GeoCoord) -> Result<WorldCoord, CrsTransformError> {
        wgs84_to_source_xy(coord, self)
    }
}

/// A compiled source CRS to/from WGS84 transform.
#[derive(Debug, Clone)]
pub struct CrsTransform {
    source: Proj,
    wgs84: Proj,
    epsg: Option<i32>,
}

impl CrsTransform {
    /// Resolve an EPSG catalogue entry or parse a custom WKT/PROJ definition.
    ///
    /// EPSG codes missing from the bundled catalogue use the source's own
    /// definition when one is present.
    pub fn new(crs: &CrsInfo) -> Result<Self, CrsTransformError> {
        let epsg = crs.epsg_code();
        let catalogue = epsg
            .and_then(|code| u16::try_from(code).ok())
            .and_then(crs_definitions::from_code);
        let custom = crs.definition.trim();
        let definition = if let Some(entry) = catalogue {
            entry.proj4.to_owned()
        } else if custom.is_empty() {
            return Err(unsupported_crs(crs));
        } else if custom.starts_with('+') {
            custom.to_owned()
        } else {
            wkt::wkt_to_projstring(custom)
                .map_err(|error| CrsTransformError::InvalidDefinition(error.to_string()))?
        };
        let source = Proj::from_proj_string(&definition)
            .map_err(|error| CrsTransformError::InvalidDefinition(error.to_string()))?;
        if source.is_geocent() {
            return Err(CrsTransformError::InvalidDefinition(
                "geocentric XYZ CRS is not an XY vector source".into(),
            ));
        }
        let wgs84 = Proj::from_proj_string(crs_definitions::EPSG_4326.proj4)
            .map_err(|error| CrsTransformError::InvalidDefinition(error.to_string()))?;
        Ok(Self {
            source,
            wgs84,
            epsg,
        })
    }

    /// Reproject source XY to WGS84 degrees, preserving altitude metres.
    pub fn source_xy_to_wgs84(
        &self,
        x: f64,
        y: f64,
        alt: f64,
    ) -> Result<GeoCoord, CrsTransformError> {
        checked_source_coord(x, y, alt)?;
        if self.epsg == Some(4326) {
            return checked_geo_coord(y, x, alt);
        }
        let mut point = (x, y, 0.0);
        if self.source.is_latlong() {
            checked_geo_coord(y, x, alt)?;
            point.0 = x.to_radians();
            point.1 = y.to_radians();
        }
        proj::transform::transform(&self.source, &self.wgs84, &mut point)
            .map_err(|error| CrsTransformError::Transformation(error.to_string()))?;
        checked_geo_coord(point.1.to_degrees(), point.0.to_degrees(), alt)
    }

    /// Reproject WGS84 degrees to source XY, preserving altitude metres.
    pub fn wgs84_to_source_xy(&self, coord: GeoCoord) -> Result<WorldCoord, CrsTransformError> {
        let coord = checked_geo_coord(coord.lat, coord.lon, coord.alt)?;
        if self.epsg == Some(4326) {
            return checked_source_coord(coord.lon, coord.lat, coord.alt);
        }
        if self.epsg == Some(3857) && coord.lat.abs() > crate::math::coord::MAX_MERCATOR_LAT {
            return Err(CrsTransformError::InvalidCoordinate(
                "outside Web Mercator latitude range".into(),
            ));
        }
        if self
            .epsg
            .is_some_and(|epsg| (32601..=32660).contains(&epsg))
            && !(0.0..=84.0).contains(&coord.lat)
            || self
                .epsg
                .is_some_and(|epsg| (32701..=32760).contains(&epsg))
                && !(-80.0..=0.0).contains(&coord.lat)
        {
            return Err(CrsTransformError::InvalidCoordinate(
                "outside UTM hemisphere latitude range".into(),
            ));
        }
        let mut point = (coord.lon.to_radians(), coord.lat.to_radians(), 0.0);
        proj::transform::transform(&self.wgs84, &self.source, &mut point)
            .map_err(|error| CrsTransformError::Transformation(error.to_string()))?;
        if self.source.is_latlong() {
            point.0 = point.0.to_degrees();
            point.1 = point.1.to_degrees();
        }
        checked_source_coord(point.0, point.1, coord.alt)
    }
}

/// Convert a source XY coordinate and altitude to WGS84.
pub fn source_xy_to_wgs84(
    x: f64,
    y: f64,
    alt: f64,
    crs: &CrsInfo,
) -> Result<GeoCoord, CrsTransformError> {
    crs.transform()?.source_xy_to_wgs84(x, y, alt)
}

/// Convert WGS84 to source XY and altitude.
pub fn wgs84_to_source_xy(coord: GeoCoord, crs: &CrsInfo) -> Result<WorldCoord, CrsTransformError> {
    crs.transform()?.wgs84_to_source_xy(coord)
}

/// Errors from CRS resolution and reprojection.
#[derive(Debug, Clone, Error, PartialEq)]
pub enum CrsTransformError {
    /// No EPSG catalogue entry exists for this authority code.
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
    /// WKT or PROJ cannot describe a supported XY projection.
    #[error("invalid CRS definition: {0}")]
    InvalidDefinition(String),
    /// Projection or datum transformation failed.
    #[error("CRS transformation failed: {0}")]
    Transformation(String),
    /// Coordinates are nonfinite or outside the geographic range.
    #[error("invalid CRS coordinate: {0}")]
    InvalidCoordinate(String),
}

fn checked_geo_coord(lat: f64, lon: f64, alt: f64) -> Result<GeoCoord, CrsTransformError> {
    GeoCoord::try_new(lat, lon, alt)
        .map_err(|error| CrsTransformError::InvalidCoordinate(error.to_string()))
}

fn checked_source_coord(x: f64, y: f64, alt: f64) -> Result<WorldCoord, CrsTransformError> {
    if x.is_finite() && y.is_finite() && alt.is_finite() {
        Ok(WorldCoord::new(x, y, alt))
    } else {
        Err(CrsTransformError::InvalidCoordinate(
            "nonfinite source coordinate".into(),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn european_crs_roundtrips_and_preserves_height() {
        for (code, lat, lon) in [
            (2180, 51.1, 17.0),
            (25832, 52.0, 9.0),
            (25833, 52.0, 15.0),
            (25834, 52.0, 21.0),
            (25835, 52.0, 27.0),
            (3035, 52.0, 10.0),
            (27700, 51.5, -0.12),
            (2056, 46.95, 7.44),
            (28992, 52.16, 5.39),
            (2154, 46.5, 3.0),
            (32637, 21.0, 39.0),
            (32732, -30.0, 9.0),
        ] {
            let transform = CrsInfo::from_epsg(code).unwrap().transform().unwrap();
            let geo = GeoCoord::new(lat, lon, 123.5);
            let xy = transform.wgs84_to_source_xy(geo).unwrap();
            let roundtrip = transform
                .source_xy_to_wgs84(xy.position.x, xy.position.y, xy.position.z)
                .unwrap();
            assert!(
                (roundtrip.lat - lat).abs() < 1e-7,
                "EPSG:{code}: {roundtrip:?}"
            );
            assert!(
                (roundtrip.lon - lon).abs() < 1e-7,
                "EPSG:{code}: {roundtrip:?}"
            );
            assert_eq!(roundtrip.alt, geo.alt);
        }
    }

    #[test]
    fn epsg_projection_origins_match_published_parameters() {
        for (code, x, y, lat, lon) in [
            (3035, 4_321_000.0, 3_210_000.0, 52.0, 10.0),
            (2154, 700_000.0, 6_600_000.0, 46.5, 3.0),
            (25832, 500_000.0, 0.0, 0.0, 9.0),
            (2180, 500_000.0, -5_300_000.0, 0.0, 19.0),
        ] {
            let geo = CrsInfo::from_epsg(code)
                .unwrap()
                .source_xy_to_wgs84(x, y, 0.0)
                .unwrap();
            assert!((geo.lat - lat).abs() < 1e-8, "EPSG:{code}: {geo:?}");
            assert!((geo.lon - lon).abs() < 1e-8, "EPSG:{code}: {geo:?}");
        }
    }

    #[test]
    fn custom_wkt_uses_projection_not_nested_geographic_authority() {
        let wkt = crs_definitions::EPSG_2154
            .wkt
            .replace(",AUTHORITY[\"EPSG\",\"2154\"]", "");
        let crs = CrsInfo::from_definition(wkt).unwrap();
        assert_eq!(crs.epsg_code(), None);
        let geo = crs.source_xy_to_wgs84(700_000.0, 6_600_000.0, 0.0).unwrap();
        assert!((geo.lat - 46.5).abs() < 1e-8);
        assert!((geo.lon - 3.0).abs() < 1e-8);
    }

    #[test]
    fn custom_wgs84_wkt_preserves_its_prime_meridian_without_inferred_epsg() {
        let wkt = r#"GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Paris",2.33722917],UNIT["degree",0.0174532925199433]]"#;
        let crs = CrsInfo::from_definition(wkt).unwrap();
        assert_eq!(crs.epsg_code(), None);
        let geo = crs.source_xy_to_wgs84(0.0, 51.0, 0.0).unwrap();
        assert!((geo.lon - 2.33722917).abs() < 1e-8);
        assert!((geo.lat - 51.0).abs() < 1e-8);
    }

    #[test]
    fn uncatalogued_epsg_uses_supplied_definition() {
        let crs = CrsInfo::new(900_001, "EPSG", 900_001, crs_definitions::EPSG_2154.proj4);
        let geo = crs.source_xy_to_wgs84(700_000.0, 6_600_000.0, 0.0).unwrap();
        assert!((geo.lat - 46.5).abs() < 1e-8);
        assert!((geo.lon - 3.0).abs() < 1e-8);
    }

    #[test]
    fn invalid_coordinates_and_unknown_epsg_are_errors() {
        let crs = CrsInfo::from_epsg(4326).unwrap();
        assert!(crs.source_xy_to_wgs84(500_000.0, 5_000_000.0, 0.0).is_err());
        assert!(crs.source_xy_to_wgs84(17.0, 51.0, f64::NAN).is_err());
        assert!(matches!(
            CrsInfo::from_epsg(999_999),
            Err(CrsTransformError::UnsupportedCrs { .. })
        ));
        assert!(CrsInfo::from_definition("not a CRS").is_err());
        let custom = CrsInfo::new(4326, "NONE", 0, "");
        assert_eq!(custom.epsg_code(), None);
        assert!(custom.transform().is_err());
    }

    #[test]
    fn original_coordinate_conventions_are_preserved() {
        let coord = GeoCoord::new(51.1, 17.0, 12.0);
        for code in [4326, 3857, 32633] {
            let crs = CrsInfo::from_epsg(code).unwrap();
            let source = crs.wgs84_to_source_xy(coord).unwrap();
            let roundtrip = crs
                .source_xy_to_wgs84(source.position.x, source.position.y, source.position.z)
                .unwrap();
            assert!((roundtrip.lat - coord.lat).abs() < 1e-8);
            assert!((roundtrip.lon - coord.lon).abs() < 1e-8);
            assert_eq!(roundtrip.alt, coord.alt);
        }
    }
}
