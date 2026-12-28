//! GeoJSON parsing with validated WGS84 coordinates and explicit CRS conversion.

use crate::crs::{CrsInfo, CrsTransform, CrsTransformError};
use crate::geometry::*;
use crate::GeoCoord;
use serde::de::{DeserializeSeed, Error as DeError, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::Deserializer;
use serde_json::Value;
use std::fmt;
use thiserror::Error;

/// Error type for GeoJSON parsing.
#[derive(Debug, Error)]
pub enum GeoJsonError {
    /// Failed to parse JSON input.
    #[error("JSON parse error: {0}")]
    Json(String),
    /// Invalid or unsupported GeoJSON structure.
    #[error("invalid GeoJSON structure: {0}")]
    Structure(String),
    /// Invalid coordinate or unsupported declared CRS.
    #[error("GeoJSON CRS error: {0}")]
    Crs(#[from] CrsTransformError),
}

impl From<serde_json::Error> for GeoJsonError {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error.to_string())
    }
}

/// Parse GeoJSON to WGS84 geometry.
///
/// Coordinates default to RFC 7946 longitude/latitude degrees and are checked
/// in every build. A document-level legacy named/ EPSG `crs` is reprojected;
/// linked CRS definitions are rejected rather than fetched implicitly.
pub fn parse_geojson(input: &str) -> Result<FeatureCollection, GeoJsonError> {
    Ok(parse_geojson_document(input, None)?.features)
}

/// Parse GeoJSON using an explicit source CRS instead of its declared/default CRS.
pub fn parse_geojson_in_crs(input: &str, crs: &CrsInfo) -> Result<FeatureCollection, GeoJsonError> {
    Ok(parse_geojson_document(input, Some(crs))?.features)
}

pub(crate) struct ParsedGeoJson {
    pub(crate) features: FeatureCollection,
    pub(crate) crs: CrsInfo,
    pub(crate) feature_source_bounds: Vec<Option<[f64; 4]>>,
}

pub(crate) fn parse_geojson_document(
    input: &str,
    override_crs: Option<&CrsInfo>,
) -> Result<ParsedGeoJson, GeoJsonError> {
    let metadata = document_metadata(input)?;
    if metadata.kind == "FeatureCollection" {
        let crs = match override_crs {
            Some(crs) => crs.clone(),
            None => declared_crs_from_value(metadata.crs.as_ref())?,
        };
        let mut parser = CoordinateParser {
            transform: crs.transform()?,
            bounds: None,
            declared_source: override_crs.is_none().then(|| crs.clone()),
        };
        let capacity = metadata.feature_count.unwrap_or(0);
        let mut feature_source_bounds = Vec::with_capacity(capacity);
        let features = FeatureCollectionSeed {
            parser: &mut parser,
            feature_source_bounds: &mut feature_source_bounds,
            capacity,
        }
        .deserialize(&mut serde_json::Deserializer::from_str(input))??;
        return Ok(ParsedGeoJson {
            features: FeatureCollection { features },
            crs,
            feature_source_bounds,
        });
    }

    let value: Value = serde_json::from_str(input)?;
    let crs = match override_crs {
        Some(crs) => crs.clone(),
        None => declared_crs(&value)?,
    };
    let mut parser = CoordinateParser {
        transform: crs.transform()?,
        bounds: None,
        declared_source: override_crs.is_none().then(|| crs.clone()),
    };
    let kind = type_name(&value)?;
    let mut feature_source_bounds = Vec::new();
    let features = match kind {
        "FeatureCollection" => array_member(&value, "features")?
            .iter()
            .map(|value| {
                let feature = parse_feature(value, &mut parser)?;
                feature_source_bounds.push(parser.bounds.take());
                Ok::<_, GeoJsonError>(feature)
            })
            .collect::<Result<Vec<_>, _>>()?,
        "Feature" => vec![parse_feature(&value, &mut parser)?],
        _ => vec![Feature {
            geometry: parse_geometry(&value, &mut parser)?,
            properties: Default::default(),
        }],
    };
    if kind != "FeatureCollection" {
        feature_source_bounds.push(parser.bounds);
    }
    Ok(ParsedGeoJson {
        features: FeatureCollection { features },
        crs,
        feature_source_bounds,
    })
}

struct DocumentMetadata {
    kind: String,
    crs: Option<Value>,
    feature_count: Option<usize>,
}

fn document_metadata(input: &str) -> Result<DocumentMetadata, GeoJsonError> {
    struct MetadataVisitor;

    impl<'de> Visitor<'de> for MetadataVisitor {
        type Value = DocumentMetadata;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a GeoJSON object")
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: MapAccess<'de>,
        {
            let mut kind = None;
            let mut crs = None;
            let mut feature_count = None;
            while let Some(key) = map.next_key::<String>()? {
                match key.as_str() {
                    "type" => kind = Some(map.next_value()?),
                    "crs" => crs = Some(map.next_value()?),
                    "features" => {
                        feature_count = Some(map.next_value_seed(FeatureCountSeed)?);
                    }
                    _ => {
                        map.next_value::<IgnoredAny>()?;
                    }
                }
            }
            let kind = kind.ok_or_else(|| A::Error::custom("object needs a string 'type'"))?;
            Ok(DocumentMetadata {
                kind,
                crs,
                feature_count,
            })
        }
    }

    let mut deserializer = serde_json::Deserializer::from_str(input);
    deserializer
        .deserialize_map(MetadataVisitor)
        .map_err(GeoJsonError::from)
}

struct FeatureCountSeed;

impl<'de> DeserializeSeed<'de> for FeatureCountSeed {
    type Value = usize;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_seq(FeatureCountVisitor)
    }
}

struct FeatureCountVisitor;

impl<'de> Visitor<'de> for FeatureCountVisitor {
    type Value = usize;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a GeoJSON feature array")
    }

    fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut count = 0usize;
        while sequence.next_element::<IgnoredAny>()?.is_some() {
            count = count
                .checked_add(1)
                .ok_or_else(|| A::Error::custom("feature count exceeds addressable memory"))?;
        }
        Ok(count)
    }
}

struct FeatureCollectionSeed<'a> {
    parser: &'a mut CoordinateParser,
    feature_source_bounds: &'a mut Vec<Option<[f64; 4]>>,
    capacity: usize,
}

impl<'de> DeserializeSeed<'de> for FeatureCollectionSeed<'_> {
    type Value = Result<Vec<Feature>, GeoJsonError>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_map(FeatureCollectionVisitor {
            parser: self.parser,
            feature_source_bounds: self.feature_source_bounds,
            capacity: self.capacity,
        })
    }
}

struct FeatureCollectionVisitor<'a> {
    parser: &'a mut CoordinateParser,
    feature_source_bounds: &'a mut Vec<Option<[f64; 4]>>,
    capacity: usize,
}

impl<'de> Visitor<'de> for FeatureCollectionVisitor<'_> {
    type Value = Result<Vec<Feature>, GeoJsonError>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a GeoJSON FeatureCollection")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut kind = None;
        let mut features = None;
        while let Some(key) = map.next_key::<String>()? {
            match key.as_str() {
                "type" => kind = Some(map.next_value::<String>()?),
                "features" => {
                    self.feature_source_bounds.clear();
                    features = Some(map.next_value_seed(FeatureListSeed {
                        parser: &mut *self.parser,
                        feature_source_bounds: &mut *self.feature_source_bounds,
                        capacity: self.capacity,
                    })?);
                }
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        if kind.as_deref() != Some("FeatureCollection") {
            return Ok(Err(GeoJsonError::Structure(
                "expected a GeoJSON FeatureCollection".into(),
            )));
        }
        Ok(features
            .unwrap_or_else(|| Err(GeoJsonError::Structure("missing 'features' array".into()))))
    }
}

struct FeatureListSeed<'a> {
    parser: &'a mut CoordinateParser,
    feature_source_bounds: &'a mut Vec<Option<[f64; 4]>>,
    capacity: usize,
}

impl<'de> DeserializeSeed<'de> for FeatureListSeed<'_> {
    type Value = Result<Vec<Feature>, GeoJsonError>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_seq(FeatureListVisitor {
            parser: self.parser,
            feature_source_bounds: self.feature_source_bounds,
            capacity: self.capacity,
        })
    }
}

struct FeatureListVisitor<'a> {
    parser: &'a mut CoordinateParser,
    feature_source_bounds: &'a mut Vec<Option<[f64; 4]>>,
    capacity: usize,
}

impl<'de> Visitor<'de> for FeatureListVisitor<'_> {
    type Value = Result<Vec<Feature>, GeoJsonError>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an array of GeoJSON Feature objects")
    }

    fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut features = Vec::with_capacity(self.capacity);
        while let Some(value) = sequence.next_element::<Value>()? {
            let feature = match parse_feature(&value, self.parser) {
                Ok(feature) => feature,
                Err(error) => {
                    while sequence.next_element::<IgnoredAny>()?.is_some() {}
                    return Ok(Err(error));
                }
            };
            self.feature_source_bounds.push(self.parser.bounds.take());
            features.push(feature);
        }
        Ok(Ok(features))
    }
}

fn declared_crs(value: &Value) -> Result<CrsInfo, GeoJsonError> {
    declared_crs_from_value(value.get("crs"))
}

fn declared_crs_from_value(crs: Option<&Value>) -> Result<CrsInfo, GeoJsonError> {
    let Some(crs) = crs.filter(|value| !value.is_null()) else {
        return Ok(CrsInfo::from_epsg(4326)?);
    };
    let kind = type_name(crs)?;
    if kind.eq_ignore_ascii_case("epsg") {
        let code = crs
            .pointer("/properties/code")
            .and_then(Value::as_i64)
            .and_then(|code| i32::try_from(code).ok())
            .ok_or_else(|| GeoJsonError::Structure("CRS needs an integer EPSG code".into()))?;
        return Ok(CrsInfo::from_epsg(code)?);
    }
    if kind != "name" {
        return Err(GeoJsonError::Structure(
            "only named/EPSG GeoJSON CRS definitions are supported".into(),
        ));
    }
    let name = crs
        .pointer("/properties/name")
        .and_then(Value::as_str)
        .ok_or_else(|| GeoJsonError::Structure("named CRS needs properties.name".into()))?;
    let upper = name.to_ascii_uppercase();
    if matches!(upper.as_str(), "CRS84" | "OGC:CRS84")
        || upper.starts_with("URN:OGC:DEF:CRS:OGC:") && upper.ends_with(":CRS84")
    {
        return Ok(CrsInfo::from_epsg(4326)?);
    }
    let code = if upper.starts_with("EPSG:") || upper.starts_with("URN:OGC:DEF:CRS:EPSG:") {
        name.rsplit(':').next()
    } else if upper.starts_with("HTTP://WWW.OPENGIS.NET/DEF/CRS/EPSG/")
        || upper.starts_with("HTTPS://WWW.OPENGIS.NET/DEF/CRS/EPSG/")
    {
        name.rsplit('/').next()
    } else {
        None
    }
    .and_then(|code| code.parse::<i32>().ok())
    .ok_or_else(|| GeoJsonError::Structure(format!("unsupported named CRS: {name}")))?;
    Ok(CrsInfo::from_epsg(code)?)
}

fn type_name(value: &Value) -> Result<&str, GeoJsonError> {
    value
        .as_object()
        .and_then(|object| object.get("type"))
        .and_then(Value::as_str)
        .ok_or_else(|| GeoJsonError::Structure("object needs a string 'type'".into()))
}

fn array_member<'a>(value: &'a Value, name: &str) -> Result<&'a [Value], GeoJsonError> {
    value
        .get(name)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or_else(|| GeoJsonError::Structure(format!("missing '{name}' array")))
}

fn parse_feature(value: &Value, parser: &mut CoordinateParser) -> Result<Feature, GeoJsonError> {
    parser.validate_declared_crs(value)?;
    if type_name(value)? != "Feature" {
        return Err(GeoJsonError::Structure(
            "features must contain Feature objects".into(),
        ));
    }
    let geometry = parse_geometry(
        value
            .get("geometry")
            .ok_or_else(|| GeoJsonError::Structure("missing 'geometry'".into()))?,
        parser,
    )?;
    let mut properties = std::collections::HashMap::new();
    if let Some(props) = value.get("properties").and_then(Value::as_object) {
        for (key, value) in props {
            let property = match value {
                Value::Null => PropertyValue::Null,
                Value::Bool(value) => PropertyValue::Bool(*value),
                Value::Number(value) => PropertyValue::Number(value.as_f64().ok_or_else(|| {
                    GeoJsonError::Structure("property number is out of range".into())
                })?),
                Value::String(value) => PropertyValue::String(value.clone()),
                _ => PropertyValue::String(value.to_string()),
            };
            properties.insert(key.clone(), property);
        }
    }
    Ok(Feature {
        geometry,
        properties,
    })
}

fn parse_geometry(value: &Value, parser: &mut CoordinateParser) -> Result<Geometry, GeoJsonError> {
    parser.validate_declared_crs(value)?;
    let kind = type_name(value)?;
    if kind == "GeometryCollection" {
        return Ok(Geometry::GeometryCollection(
            array_member(value, "geometries")?
                .iter()
                .map(|value| parse_geometry(value, parser))
                .collect::<Result<Vec<_>, _>>()?,
        ));
    }
    let coordinates = value
        .get("coordinates")
        .ok_or_else(|| GeoJsonError::Structure("missing 'coordinates'".into()))?;
    match kind {
        "Point" => Ok(Geometry::Point(Point {
            coord: parser.position(coordinates)?,
        })),
        "LineString" => Ok(Geometry::LineString(LineString {
            coords: parser.positions(coordinates)?,
        })),
        "Polygon" => Ok(Geometry::Polygon(parser.polygon(coordinates)?)),
        "MultiPoint" => Ok(Geometry::MultiPoint(MultiPoint {
            points: parser
                .positions(coordinates)?
                .into_iter()
                .map(|coord| Point { coord })
                .collect(),
        })),
        "MultiLineString" => Ok(Geometry::MultiLineString(MultiLineString {
            lines: coordinate_array(coordinates)?
                .iter()
                .map(|value| {
                    Ok(LineString {
                        coords: parser.positions(value)?,
                    })
                })
                .collect::<Result<Vec<_>, GeoJsonError>>()?,
        })),
        "MultiPolygon" => Ok(Geometry::MultiPolygon(MultiPolygon {
            polygons: coordinate_array(coordinates)?
                .iter()
                .map(|value| parser.polygon(value))
                .collect::<Result<Vec<_>, _>>()?,
        })),
        _ => Err(GeoJsonError::Structure(format!(
            "unknown geometry type: {kind}"
        ))),
    }
}

fn coordinate_array(value: &Value) -> Result<&[Value], GeoJsonError> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| GeoJsonError::Structure("coordinates must be arrays".into()))
}

struct CoordinateParser {
    transform: CrsTransform,
    bounds: Option<[f64; 4]>,
    declared_source: Option<CrsInfo>,
}

impl CoordinateParser {
    fn validate_declared_crs(&self, value: &Value) -> Result<(), GeoJsonError> {
        if let Some(source) = &self.declared_source {
            if value.get("crs").is_some_and(|crs| !crs.is_null()) && declared_crs(value)? != *source
            {
                return Err(GeoJsonError::Structure(
                    "nested CRS differs from the document CRS; declare a common document CRS or supply an explicit override".into(),
                ));
            }
        }
        Ok(())
    }

    fn position(&mut self, value: &Value) -> Result<GeoCoord, GeoJsonError> {
        let values = coordinate_array(value)?;
        if values.len() < 2 {
            return Err(GeoJsonError::Structure(
                "position needs at least two components".into(),
            ));
        }
        let numbers = values
            .iter()
            .map(|value| {
                value.as_f64().ok_or_else(|| {
                    GeoJsonError::Structure("coordinate component must be numeric".into())
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (x, y) = (numbers[0], numbers[1]);
        let coord =
            self.transform
                .source_xy_to_wgs84(x, y, numbers.get(2).copied().unwrap_or(0.0))?;
        let bounds = self.bounds.get_or_insert([x, y, x, y]);
        bounds[0] = bounds[0].min(x);
        bounds[1] = bounds[1].min(y);
        bounds[2] = bounds[2].max(x);
        bounds[3] = bounds[3].max(y);
        Ok(coord)
    }

    fn positions(&mut self, value: &Value) -> Result<Vec<GeoCoord>, GeoJsonError> {
        coordinate_array(value)?
            .iter()
            .map(|value| self.position(value))
            .collect()
    }

    fn polygon(&mut self, value: &Value) -> Result<Polygon, GeoJsonError> {
        let mut rings = coordinate_array(value)?.iter();
        let exterior =
            self.positions(rings.next().ok_or_else(|| {
                GeoJsonError::Structure("polygon needs at least one ring".into())
            })?)?;
        let interiors = rings
            .map(|ring| self.positions(ring))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Polygon {
            exterior,
            interiors,
        })
    }
}

/// Synthetic GeoJSON network of `count` two-point lines with zero altitude.
#[cfg(test)]
pub(crate) fn synthetic_line_network(count: usize) -> String {
    let features: Vec<String> = (0..count)
        .map(|index| {
            let lon = 17.0 + (index % 100) as f64 * 0.001;
            let lat = 51.1 + (index / 100) as f64 * 0.001;
            format!(
                r#"{{"type":"Feature","properties":{{"uid":"L{index}"}},"geometry":{{"type":"LineString","coordinates":[[{lon},{lat},0.0],[{},{lat},0.0]]}}}}"#,
                lon + 0.0008
            )
        })
        .collect();
    format!(
        r#"{{"type":"FeatureCollection","features":[{}]}}"#,
        features.join(",")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn parse_large_line_network_under_two_seconds() {
        let input = synthetic_line_network(25_000);
        let started = Instant::now();
        let collection = parse_geojson(&input).unwrap();
        assert_eq!(collection.len(), 25_000);
        assert_eq!(collection.total_coords(), 50_000);
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn parse_point() {
        let collection = parse_geojson(r#"{"type":"Feature","geometry":{"type":"Point","coordinates":[17,51.1]},"properties":{"name":"Wroclaw"}}"#).unwrap();
        assert_eq!(collection.len(), 1);
        assert_eq!(
            collection.features[0]
                .property("name")
                .and_then(PropertyValue::as_str),
            Some("Wroclaw")
        );
        let Geometry::Point(point) = &collection.features[0].geometry else {
            panic!("Point expected")
        };
        assert_eq!(point.coord, GeoCoord::new(51.1, 17.0, 0.0));
    }

    #[test]
    fn parse_feature_collection() {
        let collection = parse_geojson(r#"{"type":"FeatureCollection","features":[{"type":"Feature","geometry":{"type":"Point","coordinates":[0,0]}},{"type":"Feature","geometry":{"type":"Point","coordinates":[1,1]}}]}"#).unwrap();
        assert_eq!(collection.len(), 2);
    }

    #[test]
    fn streams_feature_collections_and_accepts_crs_after_features() {
        let input = r#"{
            "type":"FeatureCollection",
            "features":[
                {"type":"Feature","geometry":{"type":"Point","coordinates":[500000,6600000]}},
                {"type":"Feature","geometry":{"type":"Point","coordinates":[500001,6600001]}}
            ],
            "crs":{"type":"name","properties":{"name":"EPSG:32631"}}
        }"#;
        let parsed = parse_geojson_document(input, None).unwrap();
        assert_eq!(parsed.features.len(), 2);
        assert_eq!(parsed.crs.epsg_code(), Some(32631));
        assert_eq!(
            parsed.feature_source_bounds[0],
            Some([500000.0, 6600000.0, 500000.0, 6600000.0])
        );
    }

    #[test]
    fn parse_polygon_and_linestring() {
        let collection = parse_geojson(
            r#"{"type":"Polygon","coordinates":[[[0,0],[10,0],[10,10],[0,10],[0,0]]]}"#,
        )
        .unwrap();
        let Geometry::Polygon(polygon) = &collection.features[0].geometry else {
            panic!("Polygon expected")
        };
        assert_eq!(polygon.exterior.len(), 5);
        assert!(polygon.interiors.is_empty());
        let collection =
            parse_geojson(r#"{"type":"LineString","coordinates":[[0,0],[1,1],[2,2]]}"#).unwrap();
        assert_eq!(collection.total_coords(), 3);
    }

    #[test]
    fn invalid_positions_are_errors_in_all_geometry_nesting() {
        for input in [
            r#"{"type":"Point","coordinates":[500000,5000000]}"#,
            r#"{"type":"LineString","coordinates":[[0,0],[1]]}"#,
            r#"{"type":"MultiPolygon","coordinates":[[[[0,0],["invalid",1]]]]}"#,
            r#"{"type":"MultiPolygon","coordinates":[[]]}"#,
            r#"{"type":"GeometryCollection","geometries":[{"type":"Point","coordinates":[0,91]}]}"#,
        ] {
            assert!(parse_geojson(input).is_err(), "{input}");
        }
    }

    #[test]
    fn legacy_epsg_crs_and_explicit_override_reproject() {
        let input = r#"{"type":"Point","crs":{"type":"name","properties":{"name":"urn:ogc:def:crs:EPSG::3035"}},"coordinates":[4321000,3210000,7]}"#;
        let parsed = parse_geojson_document(input, None).unwrap();
        assert_eq!(parsed.crs.epsg_code(), Some(3035));
        assert_eq!(
            parsed.feature_source_bounds[0],
            Some([4321000.0, 3210000.0, 4321000.0, 3210000.0])
        );
        let Geometry::Point(point) = &parsed.features.features[0].geometry else {
            panic!("Point expected")
        };
        assert!((point.coord.lat - 52.0).abs() < 1e-8);
        assert!((point.coord.lon - 10.0).abs() < 1e-8);
        assert_eq!(point.coord.alt, 7.0);
        let input = r#"{"type":"Point","coordinates":[700000,6600000]}"#;
        assert!(parse_geojson(input).is_err());
        assert!(parse_geojson_in_crs(input, &CrsInfo::from_epsg(2154).unwrap()).is_ok());
    }

    #[test]
    fn differing_nested_crs_is_not_silently_ignored() {
        let input = r#"{"type":"FeatureCollection","features":[{"type":"Feature","crs":{"type":"name","properties":{"name":"EPSG:3857"}},"geometry":{"type":"Point","coordinates":[1,1]}}]}"#;
        let error = parse_geojson(input).unwrap_err();
        assert!(matches!(error, GeoJsonError::Structure(_)), "{error:?}");
        let collection = parse_geojson_in_crs(input, &CrsInfo::from_epsg(3857).unwrap()).unwrap();
        let Geometry::Point(point) = &collection.features[0].geometry else {
            panic!("Point expected")
        };
        assert!(point.coord.lon.abs() < 1e-4);
        assert!(point.coord.lat.abs() < 1e-4);
    }
}
