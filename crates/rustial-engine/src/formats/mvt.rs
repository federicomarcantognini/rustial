//! Mapbox Vector Tile (MVT / PBF) binary decoder.
//!
//! This module decodes [Mapbox Vector Tile v2][spec] protocol-buffer
//! payloads into the engine's [`FeatureCollection`] geometry model.
//!
//! [spec]: https://github.com/mapbox/vector-tile-spec/tree/master/2.1
//!
//! # Wire format summary
//!
//! An MVT tile is a protobuf message containing one or more **layers**,
//! each of which contains:
//!
//! - a `name` (source layer id)
//! - shared `keys` and `values` string tables
//! - one or more **features** with:
//!   - an optional `id`
//!   - a geometry type (`POINT`, `LINESTRING`, `POLYGON`)
//!   - a command-encoded geometry stream
//!   - interleaved `tags` indexing into the key/value tables
//!
//! Coordinates in MVT are integer tile-local pixel positions in a grid
//! of `extent` units (typically 4096).  This decoder converts them to
//! WGS-84 [`GeoCoord`](crate::GeoCoord) by inverse-projecting fractional XYZ coordinates.
//!
//! # Usage
//!
//! ```rust,ignore
//! use rustial_engine::mvt::{decode_mvt, MvtDecodeOptions};
//! use rustial_math::TileId;
//!
//! let tile_id = TileId::new(14, 8192, 5461);
//! let layers = decode_mvt(&pbf_bytes, &tile_id, &MvtDecodeOptions::default())?;
//! for (layer_name, features) in &layers {
//!     println!("{}: {} features", layer_name, features.len());
//! }
//! ```
//!
//! # Error handling
//!
//! Decoding never panics.  Malformed protobuf fields are skipped, and
//! individual feature decode failures are logged and skipped rather
//! than aborting the entire tile.
//!
//! # No external protobuf dependency
//!
//! This decoder hand-rolls the protobuf wire format reading rather
//! than depending on `prost` or `protobuf`.  The MVT spec uses a tiny
//! subset of protobuf (varint, length-delimited, fixed32) and the
//! hand-rolled approach avoids a heavy code-generation dependency for
//! ~200 lines of wire decoding.

use crate::geometry::{
    Feature, FeatureCollection, Geometry, LineString, MultiLineString, MultiPoint, MultiPolygon,
    Point, Polygon, PropertyValue,
};
use rustial_math::TileId;
use std::collections::HashMap;
use std::fmt;

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Options controlling MVT decoding behaviour.
#[derive(Debug, Clone, Default)]
pub struct MvtDecodeOptions {
    /// Filter layers to decode.  When empty, all layers are decoded.
    pub layer_filter: Vec<String>,
}

/// Errors that can occur during MVT decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MvtError {
    /// The payload was too short or truncated.
    TruncatedPayload,
    /// An unsupported protobuf wire type was encountered.
    UnsupportedWireType(u8),
    /// A feature contained an invalid geometry command.
    InvalidGeometryCommand(u32),
    /// A generic decode error.
    DecodeError(String),
}

impl fmt::Display for MvtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MvtError::TruncatedPayload => write!(f, "truncated MVT payload"),
            MvtError::UnsupportedWireType(wt) => {
                write!(f, "unsupported protobuf wire type: {wt}")
            }
            MvtError::InvalidGeometryCommand(cmd) => {
                write!(f, "invalid MVT geometry command: {cmd}")
            }
            MvtError::DecodeError(msg) => write!(f, "MVT decode error: {msg}"),
        }
    }
}

impl std::error::Error for MvtError {}

/// Decoded vector tile: a map from source-layer name to feature collection.
pub type DecodedVectorTile = HashMap<String, FeatureCollection>;

/// Decode an MVT (PBF) binary payload into per-layer feature collections.
///
/// Coordinates are transformed from tile-local integer positions to
/// WGS-84 geographic coordinates using `tile_id` to derive the
/// tile's XYZ coordinates.
pub fn decode_mvt(
    bytes: &[u8],
    tile_id: &TileId,
    options: &MvtDecodeOptions,
) -> Result<DecodedVectorTile, MvtError> {
    let mut result = DecodedVectorTile::new();
    let mut reader = PbReader::new(bytes);

    while reader.remaining() > 0 {
        let (field_number, wire_type) = reader.read_tag()?;
        match (field_number, wire_type) {
            // Tile.layers (field 3, length-delimited)
            (3, WIRE_LEN) => {
                let layer_bytes = reader.read_bytes()?;
                match decode_layer(layer_bytes, tile_id, options) {
                    Ok(Some((name, features))) => {
                        result
                            .entry(name)
                            .or_insert_with(|| FeatureCollection {
                                features: Vec::new(),
                            })
                            .features
                            .extend(features.features);
                    }
                    Ok(None) => {} // filtered out
                    Err(e) => {
                        log::warn!("skipping malformed MVT layer: {e}");
                    }
                }
            }
            _ => {
                reader.skip_field(wire_type)?;
            }
        }
    }

    Ok(result)
}

// ---------------------------------------------------------------------------
// Tile coordinates
// ---------------------------------------------------------------------------

/// Convert tile-local integer coordinates to WGS-84.
#[inline]
fn tile_coord_to_geo(x: i32, y: i32, extent: u32, tile: &TileId) -> rustial_math::GeoCoord {
    let extent = f64::from(extent);
    rustial_math::tile_xy_to_geo(
        tile.zoom,
        f64::from(tile.x) + f64::from(x) / extent,
        f64::from(tile.y) + f64::from(y) / extent,
    )
}

// ---------------------------------------------------------------------------
// Layer decoding
// ---------------------------------------------------------------------------

fn decode_layer(
    bytes: &[u8],
    tile: &TileId,
    options: &MvtDecodeOptions,
) -> Result<Option<(String, FeatureCollection)>, MvtError> {
    let mut reader = PbReader::new(bytes);
    let mut name = String::new();
    let mut keys: Vec<String> = Vec::new();
    let mut values: Vec<PropertyValue> = Vec::new();
    let mut features_bytes: Vec<&[u8]> = Vec::new();
    let mut extent: u32 = 4096;

    while reader.remaining() > 0 {
        let (field_number, wire_type) = reader.read_tag()?;
        match (field_number, wire_type) {
            // Layer.name (field 1)
            (1, WIRE_LEN) => {
                name = reader.read_string()?;
            }
            // Layer.features (field 2)
            (2, WIRE_LEN) => {
                features_bytes.push(reader.read_bytes()?);
            }
            // Layer.keys (field 3)
            (3, WIRE_LEN) => {
                keys.push(reader.read_string()?);
            }
            // Layer.values (field 4)
            (4, WIRE_LEN) => {
                let val_bytes = reader.read_bytes()?;
                values.push(decode_value(val_bytes)?);
            }
            // Layer.extent (field 5)
            (5, WIRE_VARINT) => {
                extent = reader.read_varint()? as u32;
                if extent == 0 {
                    extent = 4096;
                }
            }
            // Layer.version (field 15) -- ignored
            (15, WIRE_VARINT) => {
                let _ = reader.read_varint()?;
            }
            _ => {
                reader.skip_field(wire_type)?;
            }
        }
    }

    // Apply layer filter.
    if !options.layer_filter.is_empty() && !options.layer_filter.iter().any(|f| f == &name) {
        return Ok(None);
    }

    let mut features = Vec::with_capacity(features_bytes.len());
    for feat_bytes in features_bytes {
        match decode_feature(feat_bytes, &keys, &values, extent, tile) {
            Ok(feature) => features.push(feature),
            Err(e) => {
                log::debug!("skipping malformed MVT feature in layer '{name}': {e}");
            }
        }
    }

    Ok(Some((name, FeatureCollection { features })))
}

// ---------------------------------------------------------------------------
// Value decoding
// ---------------------------------------------------------------------------

fn decode_value(bytes: &[u8]) -> Result<PropertyValue, MvtError> {
    let mut reader = PbReader::new(bytes);
    let mut result = PropertyValue::Null;

    while reader.remaining() > 0 {
        let (field_number, wire_type) = reader.read_tag()?;
        match (field_number, wire_type) {
            // string_value (field 1)
            (1, WIRE_LEN) => {
                result = PropertyValue::String(reader.read_string()?);
            }
            // float_value (field 2)
            (2, WIRE_32) => {
                result = PropertyValue::Number(reader.read_fixed32_f32()? as f64);
            }
            // double_value (field 3)
            (3, WIRE_64) => {
                result = PropertyValue::Number(reader.read_fixed64_f64()?);
            }
            // int_value (field 4)
            (4, WIRE_VARINT) => {
                result = PropertyValue::Number(reader.read_varint()? as f64);
            }
            // uint_value (field 5)
            (5, WIRE_VARINT) => {
                result = PropertyValue::Number(reader.read_varint()? as f64);
            }
            // sint_value (field 6)
            (6, WIRE_VARINT) => {
                let raw = reader.read_varint()?;
                let decoded = zigzag_decode(raw);
                result = PropertyValue::Number(decoded as f64);
            }
            // bool_value (field 7)
            (7, WIRE_VARINT) => {
                result = PropertyValue::Bool(reader.read_varint()? != 0);
            }
            _ => {
                reader.skip_field(wire_type)?;
            }
        }
    }

    Ok(result)
}

// ---------------------------------------------------------------------------
// Feature decoding
// ---------------------------------------------------------------------------

/// MVT geometry types.
const GEOM_UNKNOWN: u32 = 0;
const GEOM_POINT: u32 = 1;
const GEOM_LINESTRING: u32 = 2;
const GEOM_POLYGON: u32 = 3;

fn decode_feature(
    bytes: &[u8],
    keys: &[String],
    values: &[PropertyValue],
    extent: u32,
    tile: &TileId,
) -> Result<Feature, MvtError> {
    let mut reader = PbReader::new(bytes);
    let mut geom_type: u32 = GEOM_UNKNOWN;
    let mut geometry_bytes: &[u8] = &[];
    let mut tags_bytes: &[u8] = &[];
    let mut feature_id: Option<u64> = None;

    while reader.remaining() > 0 {
        let (field_number, wire_type) = reader.read_tag()?;
        match (field_number, wire_type) {
            // Feature.id (field 1)
            (1, WIRE_VARINT) => {
                feature_id = Some(reader.read_varint()?);
            }
            // Feature.tags (field 2, packed varint)
            (2, WIRE_LEN) => {
                tags_bytes = reader.read_bytes()?;
            }
            // Feature.type (field 3)
            (3, WIRE_VARINT) => {
                geom_type = reader.read_varint()? as u32;
            }
            // Feature.geometry (field 4, packed uint32)
            (4, WIRE_LEN) => {
                geometry_bytes = reader.read_bytes()?;
            }
            _ => {
                reader.skip_field(wire_type)?;
            }
        }
    }

    let geometry = decode_geometry(geom_type, geometry_bytes, extent, tile)?;
    let properties = decode_tags(tags_bytes, keys, values)?;

    let mut props = properties;
    if let Some(id) = feature_id {
        props.insert("$id".to_owned(), PropertyValue::String(id.to_string()));
    }

    Ok(Feature {
        geometry,
        properties: props,
    })
}

fn decode_tags(
    bytes: &[u8],
    keys: &[String],
    values: &[PropertyValue],
) -> Result<HashMap<String, PropertyValue>, MvtError> {
    let mut props = HashMap::new();
    if bytes.is_empty() {
        return Ok(props);
    }

    let mut reader = PbReader::new(bytes);
    while reader.remaining() > 0 {
        let key_idx = reader.read_varint()? as usize;
        if reader.remaining() == 0 {
            break;
        }
        let val_idx = reader.read_varint()? as usize;

        if let (Some(key), Some(val)) = (keys.get(key_idx), values.get(val_idx)) {
            props.insert(key.clone(), val.clone());
        }
    }

    Ok(props)
}

// ---------------------------------------------------------------------------
// Geometry command decoding
// ---------------------------------------------------------------------------

/// MVT geometry command IDs.
const CMD_MOVE_TO: u32 = 1;
const CMD_LINE_TO: u32 = 2;
const CMD_CLOSE_PATH: u32 = 7;

fn decode_geometry(
    geom_type: u32,
    bytes: &[u8],
    extent: u32,
    tile: &TileId,
) -> Result<Geometry, MvtError> {
    let commands = decode_commands(bytes)?;
    let rings = commands_to_rings(&commands, extent, tile);

    match geom_type {
        GEOM_POINT => geometry_from_points(rings),
        GEOM_LINESTRING => geometry_from_linestrings(rings),
        GEOM_POLYGON => geometry_from_polygons(rings),
        _ => Err(MvtError::DecodeError(format!(
            "unknown geometry type: {geom_type}"
        ))),
    }
}

struct GeomCommand {
    id: u32,
    params: Vec<(i32, i32)>,
}

fn decode_commands(bytes: &[u8]) -> Result<Vec<GeomCommand>, MvtError> {
    let mut reader = PbReader::new(bytes);
    let mut commands = Vec::new();
    let mut cursor_x: i32 = 0;
    let mut cursor_y: i32 = 0;

    while reader.remaining() > 0 {
        let cmd_int = reader.read_varint()? as u32;
        let cmd_id = cmd_int & 0x7;
        let cmd_count = cmd_int >> 3;

        if cmd_id == CMD_CLOSE_PATH {
            commands.push(GeomCommand {
                id: CMD_CLOSE_PATH,
                params: Vec::new(),
            });
            continue;
        }

        if cmd_id != CMD_MOVE_TO && cmd_id != CMD_LINE_TO {
            return Err(MvtError::InvalidGeometryCommand(cmd_int));
        }

        let mut params = Vec::with_capacity(cmd_count as usize);
        for _ in 0..cmd_count {
            if reader.remaining() < 2 {
                break;
            }
            let dx = zigzag_decode(reader.read_varint()?) as i32;
            let dy = zigzag_decode(reader.read_varint()?) as i32;
            cursor_x += dx;
            cursor_y += dy;
            params.push((cursor_x, cursor_y));
        }

        commands.push(GeomCommand { id: cmd_id, params });
    }

    Ok(commands)
}

fn commands_to_rings(
    commands: &[GeomCommand],
    extent: u32,
    tile: &TileId,
) -> Vec<Vec<rustial_math::GeoCoord>> {
    let mut rings: Vec<Vec<rustial_math::GeoCoord>> = Vec::new();
    let mut current_ring: Vec<rustial_math::GeoCoord> = Vec::new();

    for cmd in commands {
        match cmd.id {
            CMD_MOVE_TO => {
                if !current_ring.is_empty() {
                    rings.push(std::mem::take(&mut current_ring));
                }
                for &(x, y) in &cmd.params {
                    current_ring.push(tile_coord_to_geo(x, y, extent, tile));
                }
            }
            CMD_LINE_TO => {
                for &(x, y) in &cmd.params {
                    current_ring.push(tile_coord_to_geo(x, y, extent, tile));
                }
            }
            CMD_CLOSE_PATH => {
                if let Some(&first) = current_ring.first() {
                    current_ring.push(first);
                }
                rings.push(std::mem::take(&mut current_ring));
            }
            _ => {}
        }
    }

    if !current_ring.is_empty() {
        rings.push(current_ring);
    }

    rings
}

fn geometry_from_points(rings: Vec<Vec<rustial_math::GeoCoord>>) -> Result<Geometry, MvtError> {
    let points: Vec<Point> = rings
        .into_iter()
        .flat_map(|ring| ring.into_iter().map(|coord| Point { coord }))
        .collect();

    match points.len() {
        0 => Err(MvtError::DecodeError("empty point geometry".into())),
        1 => Ok(Geometry::Point(points.into_iter().next().expect("len==1"))),
        _ => Ok(Geometry::MultiPoint(MultiPoint { points })),
    }
}

fn geometry_from_linestrings(
    rings: Vec<Vec<rustial_math::GeoCoord>>,
) -> Result<Geometry, MvtError> {
    let lines: Vec<LineString> = rings
        .into_iter()
        .filter(|r| r.len() >= 2)
        .map(|coords| LineString { coords })
        .collect();

    match lines.len() {
        0 => Err(MvtError::DecodeError("empty linestring geometry".into())),
        1 => Ok(Geometry::LineString(
            lines.into_iter().next().expect("len==1"),
        )),
        _ => Ok(Geometry::MultiLineString(MultiLineString { lines })),
    }
}

fn geometry_from_polygons(rings: Vec<Vec<rustial_math::GeoCoord>>) -> Result<Geometry, MvtError> {
    if rings.is_empty() {
        return Err(MvtError::DecodeError("empty polygon geometry".into()));
    }

    let mut polygons: Vec<Polygon> = Vec::new();

    for ring in rings {
        if ring.len() < 4 {
            continue;
        }

        let area = signed_ring_area(&ring);

        if area > 0.0 {
            // Positive area = exterior ring (counter-clockwise in screen space
            // = clockwise in geographic = outer ring in MVT spec).
            // Start a new polygon.
            polygons.push(Polygon {
                exterior: ring,
                interiors: Vec::new(),
            });
        } else if area < 0.0 {
            // Negative area = interior ring (hole).
            if let Some(last) = polygons.last_mut() {
                last.interiors.push(ring);
            } else {
                // Orphan hole -- promote to exterior.
                let mut reversed = ring;
                reversed.reverse();
                polygons.push(Polygon {
                    exterior: reversed,
                    interiors: Vec::new(),
                });
            }
        }
        // area == 0 -> degenerate, skip
    }

    match polygons.len() {
        0 => Err(MvtError::DecodeError("no valid polygon rings found".into())),
        1 => Ok(Geometry::Polygon(
            polygons.into_iter().next().expect("len==1"),
        )),
        _ => Ok(Geometry::MultiPolygon(MultiPolygon { polygons })),
    }
}

/// Compute the signed area of a ring using the shoelace formula.
///
/// Positive = counter-clockwise in screen space (MVT exterior ring).
fn signed_ring_area(ring: &[rustial_math::GeoCoord]) -> f64 {
    let mut area = 0.0f64;
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    for i in 0..n {
        let j = (i + 1) % n;
        // Using lon as x, lat as y for area computation.
        area += ring[i].lon * ring[j].lat;
        area -= ring[j].lon * ring[i].lat;
    }
    area / 2.0
}

// ---------------------------------------------------------------------------
// Protobuf wire format reader
// ---------------------------------------------------------------------------

/// Protobuf wire types used by MVT.
const WIRE_VARINT: u8 = 0;
const WIRE_64: u8 = 1;
const WIRE_LEN: u8 = 2;
const WIRE_32: u8 = 5;

/// Minimal protobuf reader for MVT decoding.
struct PbReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> PbReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_byte(&mut self) -> Result<u8, MvtError> {
        if self.pos >= self.data.len() {
            return Err(MvtError::TruncatedPayload);
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_varint(&mut self) -> Result<u64, MvtError> {
        let mut result: u64 = 0;
        let mut shift: u32 = 0;
        loop {
            let b = self.read_byte()?;
            result |= ((b & 0x7F) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
            if shift >= 64 {
                return Err(MvtError::DecodeError("varint too long".into()));
            }
        }
    }

    fn read_tag(&mut self) -> Result<(u32, u8), MvtError> {
        let varint = self.read_varint()? as u32;
        let field_number = varint >> 3;
        let wire_type = (varint & 0x7) as u8;
        Ok((field_number, wire_type))
    }

    fn read_bytes(&mut self) -> Result<&'a [u8], MvtError> {
        let len = self.read_varint()? as usize;
        if self.pos + len > self.data.len() {
            return Err(MvtError::TruncatedPayload);
        }
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    fn read_string(&mut self) -> Result<String, MvtError> {
        let bytes = self.read_bytes()?;
        String::from_utf8(bytes.to_vec())
            .map_err(|e| MvtError::DecodeError(format!("invalid UTF-8: {e}")))
    }

    fn read_fixed32_f32(&mut self) -> Result<f32, MvtError> {
        if self.remaining() < 4 {
            return Err(MvtError::TruncatedPayload);
        }
        let bytes = [
            self.data[self.pos],
            self.data[self.pos + 1],
            self.data[self.pos + 2],
            self.data[self.pos + 3],
        ];
        self.pos += 4;
        Ok(f32::from_le_bytes(bytes))
    }

    fn read_fixed64_f64(&mut self) -> Result<f64, MvtError> {
        if self.remaining() < 8 {
            return Err(MvtError::TruncatedPayload);
        }
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&self.data[self.pos..self.pos + 8]);
        self.pos += 8;
        Ok(f64::from_le_bytes(bytes))
    }

    fn skip_field(&mut self, wire_type: u8) -> Result<(), MvtError> {
        match wire_type {
            WIRE_VARINT => {
                let _ = self.read_varint()?;
            }
            WIRE_64 => {
                if self.remaining() < 8 {
                    return Err(MvtError::TruncatedPayload);
                }
                self.pos += 8;
            }
            WIRE_LEN => {
                let _ = self.read_bytes()?;
            }
            WIRE_32 => {
                if self.remaining() < 4 {
                    return Err(MvtError::TruncatedPayload);
                }
                self.pos += 4;
            }
            other => return Err(MvtError::UnsupportedWireType(other)),
        }
        Ok(())
    }
}

/// Protobuf zigzag decoding: maps unsigned varint back to signed.
#[inline]
fn zigzag_decode(n: u64) -> i64 {
    ((n >> 1) as i64) ^ -((n & 1) as i64)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -- Zigzag decoding --------------------------------------------------

    #[test]
    fn zigzag_decode_positive() {
        assert_eq!(zigzag_decode(0), 0);
        assert_eq!(zigzag_decode(2), 1);
        assert_eq!(zigzag_decode(4), 2);
        assert_eq!(zigzag_decode(100), 50);
    }

    #[test]
    fn zigzag_decode_negative() {
        assert_eq!(zigzag_decode(1), -1);
        assert_eq!(zigzag_decode(3), -2);
        assert_eq!(zigzag_decode(5), -3);
        assert_eq!(zigzag_decode(99), -50);
    }

    // -- PbReader basic operations ----------------------------------------

    #[test]
    fn pb_reader_read_varint_single_byte() {
        let data = [0x08]; // varint 8
        let mut reader = PbReader::new(&data);
        assert_eq!(reader.read_varint().unwrap(), 8);
    }

    #[test]
    fn pb_reader_read_varint_multi_byte() {
        let data = [0xAC, 0x02]; // 300
        let mut reader = PbReader::new(&data);
        assert_eq!(reader.read_varint().unwrap(), 300);
    }

    #[test]
    fn pb_reader_read_tag() {
        // field_number=3, wire_type=2 (length-delimited): (3 << 3) | 2 = 26
        let data = [26];
        let mut reader = PbReader::new(&data);
        let (field, wire) = reader.read_tag().unwrap();
        assert_eq!(field, 3);
        assert_eq!(wire, WIRE_LEN);
    }

    #[test]
    fn pb_reader_read_string() {
        // length=5, then "hello"
        let data = [5, b'h', b'e', b'l', b'l', b'o'];
        let mut reader = PbReader::new(&data);
        assert_eq!(reader.read_string().unwrap(), "hello");
    }

    #[test]
    fn pb_reader_truncated_payload() {
        let data = [0xFF]; // varint continuation but no next byte
        let mut reader = PbReader::new(&data);
        assert!(reader.read_varint().is_err());
    }

    // -- Tile geo bounds --------------------------------------------------

    #[test]
    fn tile_geo_bounds_zoom_0() {
        let bounds = TileId::new(0, 0, 0);
        let north_west = tile_coord_to_geo(0, 0, 4096, &bounds);
        let south_east = tile_coord_to_geo(4096, 4096, 4096, &bounds);
        assert!((north_west.lon - (-180.0)).abs() < 1e-6);
        assert!((south_east.lon - 180.0).abs() < 1e-6);
        assert!(north_west.lat > 85.0);
        assert!(south_east.lat < -85.0);
    }

    #[test]
    fn tile_geo_bounds_higher_zoom() {
        let bounds = TileId::new(1, 0, 0);
        let north_west = tile_coord_to_geo(0, 0, 4096, &bounds);
        let south_east = tile_coord_to_geo(4096, 4096, 4096, &bounds);
        assert!((north_west.lon - (-180.0)).abs() < 1e-6);
        assert!((south_east.lon - 0.0).abs() < 1e-6);
        assert!(north_west.lat > 85.0);
        assert!(south_east.lat > -1.0); // north half
    }

    // -- Signed ring area -------------------------------------------------

    #[test]
    fn signed_ring_area_ccw_positive() {
        use rustial_math::GeoCoord;
        // CCW square in lon/lat space
        let ring = vec![
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(0.0, 1.0),
            GeoCoord::from_lat_lon(1.0, 1.0),
            GeoCoord::from_lat_lon(1.0, 0.0),
            GeoCoord::from_lat_lon(0.0, 0.0),
        ];
        let area = signed_ring_area(&ring);
        assert!(area > 0.0, "CCW ring should have positive area, got {area}");
    }

    #[test]
    fn signed_ring_area_cw_negative() {
        use rustial_math::GeoCoord;
        // CW square
        let ring = vec![
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(1.0, 0.0),
            GeoCoord::from_lat_lon(1.0, 1.0),
            GeoCoord::from_lat_lon(0.0, 1.0),
            GeoCoord::from_lat_lon(0.0, 0.0),
        ];
        let area = signed_ring_area(&ring);
        assert!(area < 0.0, "CW ring should have negative area, got {area}");
    }

    // -- Coordinate conversion --------------------------------------------

    #[test]
    fn tile_coord_to_geo_corners() {
        let bounds = TileId::new(0, 0, 0);
        let nw = tile_coord_to_geo(0, 0, 4096, &bounds);
        assert!((nw.lon - (-180.0)).abs() < 0.01);
        assert!(nw.lat > 85.0);

        let se = tile_coord_to_geo(4096, 4096, 4096, &bounds);
        assert!((se.lon - 180.0).abs() < 0.01);
        assert!(se.lat < -85.0);
    }

    // -- MVT encoding helper for tests ------------------------------------

    fn encode_varint(mut val: u64) -> Vec<u8> {
        let mut buf = Vec::new();
        loop {
            let mut byte = (val & 0x7F) as u8;
            val >>= 7;
            if val != 0 {
                byte |= 0x80;
            }
            buf.push(byte);
            if val == 0 {
                break;
            }
        }
        buf
    }

    fn encode_tag(field_number: u32, wire_type: u8) -> Vec<u8> {
        encode_varint(((field_number as u64) << 3) | wire_type as u64)
    }

    fn encode_len_delimited(field_number: u32, data: &[u8]) -> Vec<u8> {
        let mut buf = encode_tag(field_number, WIRE_LEN);
        buf.extend(encode_varint(data.len() as u64));
        buf.extend_from_slice(data);
        buf
    }

    fn encode_string_field(field_number: u32, s: &str) -> Vec<u8> {
        encode_len_delimited(field_number, s.as_bytes())
    }

    fn encode_varint_field(field_number: u32, val: u64) -> Vec<u8> {
        let mut buf = encode_tag(field_number, WIRE_VARINT);
        buf.extend(encode_varint(val));
        buf
    }

    fn zigzag_encode(n: i32) -> u32 {
        ((n << 1) ^ (n >> 31)) as u32
    }

    fn encode_geometry_commands(commands: &[(u32, &[(i32, i32)])]) -> Vec<u8> {
        let mut buf = Vec::new();
        for &(cmd_id, params) in commands {
            let count = if cmd_id == CMD_CLOSE_PATH {
                1u32
            } else {
                params.len() as u32
            };
            buf.extend(encode_varint(((count as u64) << 3) | cmd_id as u64));
            for &(dx, dy) in params {
                buf.extend(encode_varint(zigzag_encode(dx) as u64));
                buf.extend(encode_varint(zigzag_encode(dy) as u64));
            }
        }
        buf
    }

    fn build_mvt_value_string(s: &str) -> Vec<u8> {
        encode_string_field(1, s)
    }

    fn build_mvt_value_double(v: f64) -> Vec<u8> {
        let mut buf = encode_tag(3, WIRE_64);
        buf.extend(v.to_le_bytes());
        buf
    }

    fn build_mvt_feature(
        id: Option<u64>,
        geom_type: u32,
        tags: &[u32],
        geometry: &[u8],
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        if let Some(id) = id {
            buf.extend(encode_varint_field(1, id));
        }
        if !tags.is_empty() {
            let mut tags_buf = Vec::new();
            for &t in tags {
                tags_buf.extend(encode_varint(t as u64));
            }
            buf.extend(encode_len_delimited(2, &tags_buf));
        }
        buf.extend(encode_varint_field(3, geom_type as u64));
        buf.extend(encode_len_delimited(4, geometry));
        buf
    }

    fn build_mvt_layer(
        name: &str,
        features: &[Vec<u8>],
        keys: &[&str],
        values: &[Vec<u8>],
        extent: u32,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend(encode_string_field(1, name));
        for feat in features {
            buf.extend(encode_len_delimited(2, feat));
        }
        for key in keys {
            buf.extend(encode_string_field(3, key));
        }
        for val in values {
            buf.extend(encode_len_delimited(4, val));
        }
        buf.extend(encode_varint_field(5, extent as u64));
        buf.extend(encode_varint_field(15, 2)); // version = 2
        buf
    }

    fn build_mvt_tile(layers: &[Vec<u8>]) -> Vec<u8> {
        let mut buf = Vec::new();
        for layer in layers {
            buf.extend(encode_len_delimited(3, layer));
        }
        buf
    }

    // -- Full MVT decode --------------------------------------------------

    #[test]
    fn decode_empty_tile() {
        let bytes = build_mvt_tile(&[]);
        let result = decode_mvt(&bytes, &TileId::new(0, 0, 0), &MvtDecodeOptions::default());
        assert!(result.is_ok());
        assert!(result.unwrap().is_empty());
    }

    #[test]
    fn decode_point_feature() {
        // A point at tile-local coords (2048, 2048) = center of tile
        let geom = encode_geometry_commands(&[(CMD_MOVE_TO, &[(2048, 2048)])]);
        let feature = build_mvt_feature(Some(42), GEOM_POINT, &[], &geom);
        let layer = build_mvt_layer("points", &[feature], &[], &[], 4096);
        let tile = build_mvt_tile(&[layer]);

        let tile_id = TileId::new(0, 0, 0);
        let result = decode_mvt(&tile, &tile_id, &MvtDecodeOptions::default()).unwrap();

        assert_eq!(result.len(), 1);
        let features = &result["points"];
        assert_eq!(features.len(), 1);

        match &features.features[0].geometry {
            Geometry::Point(pt) => {
                // Center of zoom-0 tile should be roughly (0, 0)
                assert!(pt.coord.lon.abs() < 1.0);
                assert!(pt.coord.lat.abs() < 1.0);
            }
            other => panic!("expected Point, got {}", other.type_name()),
        }

        // Check feature id
        let id_prop = features.features[0].property("$id");
        assert_eq!(id_prop.and_then(|value| value.as_str()), Some("42"));
    }

    #[test]
    fn decode_preserves_large_feature_ids_exactly_for_queries() {
        let id = (1_u64 << 53) + 1;
        let geom = encode_geometry_commands(&[(CMD_MOVE_TO, &[(2048, 2048)])]);
        let feature = build_mvt_feature(Some(id), GEOM_POINT, &[], &geom);
        let layer = build_mvt_layer("points", &[feature], &[], &[], 4096);
        let bytes = build_mvt_tile(&[layer]);
        let decoded =
            decode_mvt(&bytes, &TileId::new(0, 0, 0), &MvtDecodeOptions::default()).unwrap();
        let feature = &decoded["points"].features[0];

        assert_eq!(
            feature.property("$id").and_then(|value| value.as_str()),
            Some("9007199254740993")
        );
        assert_eq!(
            crate::interaction::query::feature_id_for_feature(feature, 0),
            id.to_string()
        );

        let layer = crate::layers::VectorLayer::new(
            "points",
            FeatureCollection {
                features: vec![feature.clone()],
            },
            crate::layers::VectorStyle::default(),
        )
        .with_query_metadata(Some("points".to_owned()), Some("source".to_owned()))
        .with_source_layer(Some("points".to_owned()));
        let mut map = crate::MapState::new();
        map.push_layer(Box::new(layer));
        map.set_feature_state_property(
            "source",
            id.to_string(),
            "selected",
            PropertyValue::Bool(true),
        );
        let queried = map.query_source_features("source", Some("points"));
        assert_eq!(queried[0].feature_id, id.to_string());
        assert_eq!(
            queried[0].state.get("selected"),
            Some(&PropertyValue::Bool(true))
        );
    }

    #[test]
    fn decode_point_uses_inverse_mercator_for_tile_y() {
        let geom = encode_geometry_commands(&[(CMD_MOVE_TO, &[(2048, 2048)])]);
        let feature = build_mvt_feature(None, GEOM_POINT, &[], &geom);
        let layer = build_mvt_layer("points", &[feature], &[], &[], 4096);
        let tile = build_mvt_tile(&[layer]);

        for (tile_id, expected_lat) in [
            (TileId::new(1, 0, 0), 66.513260443),
            (TileId::new(6, 0, 20), 54.162433968),
        ] {
            let result = decode_mvt(&tile, &tile_id, &MvtDecodeOptions::default()).unwrap();
            let Geometry::Point(point) = &result["points"].features[0].geometry else {
                panic!("expected Point");
            };
            assert!(
                (point.coord.lat - expected_lat).abs() < 1e-8,
                "tile {tile_id:?}: decoded latitude {} instead of {expected_lat}",
                point.coord.lat
            );
        }
    }

    #[test]
    fn decode_linestring_feature() {
        let geom = encode_geometry_commands(&[
            (CMD_MOVE_TO, &[(0, 0)]),
            (CMD_LINE_TO, &[(4096, 0), (0, 4096)]),
        ]);
        let feature = build_mvt_feature(None, GEOM_LINESTRING, &[], &geom);
        let layer = build_mvt_layer("roads", &[feature], &[], &[], 4096);
        let tile = build_mvt_tile(&[layer]);

        let tile_id = TileId::new(0, 0, 0);
        let result = decode_mvt(&tile, &tile_id, &MvtDecodeOptions::default()).unwrap();

        let features = &result["roads"];
        assert_eq!(features.len(), 1);
        match &features.features[0].geometry {
            Geometry::LineString(ls) => {
                assert_eq!(ls.coords.len(), 3);
            }
            other => panic!("expected LineString, got {}", other.type_name()),
        }
    }

    #[test]
    fn decode_polygon_feature() {
        // Exterior ring (CW in screen space = positive area in MVT convention)
        let geom = encode_geometry_commands(&[
            (CMD_MOVE_TO, &[(0, 0)]),
            (CMD_LINE_TO, &[(4096, 0), (0, 4096), (-4096, 0)]),
            (CMD_CLOSE_PATH, &[]),
        ]);
        let feature = build_mvt_feature(None, GEOM_POLYGON, &[], &geom);
        let layer = build_mvt_layer("water", &[feature], &[], &[], 4096);
        let tile = build_mvt_tile(&[layer]);

        let tile_id = TileId::new(0, 0, 0);
        let result = decode_mvt(&tile, &tile_id, &MvtDecodeOptions::default()).unwrap();

        let features = &result["water"];
        assert_eq!(features.len(), 1);
        match &features.features[0].geometry {
            Geometry::Polygon(poly) => {
                assert!(poly.exterior.len() >= 4, "polygon should have 4+ vertices");
                assert!(poly.interiors.is_empty());
            }
            other => panic!("expected Polygon, got {}", other.type_name()),
        }
    }

    #[test]
    fn decode_feature_with_properties() {
        let geom = encode_geometry_commands(&[(CMD_MOVE_TO, &[(100, 100)])]);
        let keys = &["name", "population"];
        let values = &[
            build_mvt_value_string("Springfield"),
            build_mvt_value_double(12345.0),
        ];
        // tags: key_idx=0, val_idx=0, key_idx=1, val_idx=1
        let feature = build_mvt_feature(None, GEOM_POINT, &[0, 0, 1, 1], &geom);
        let layer = build_mvt_layer("places", &[feature], keys, values, 4096);
        let tile = build_mvt_tile(&[layer]);

        let tile_id = TileId::new(1, 0, 0);
        let result = decode_mvt(&tile, &tile_id, &MvtDecodeOptions::default()).unwrap();

        let features = &result["places"];
        assert_eq!(features.len(), 1);
        let props = &features.features[0].properties;
        assert_eq!(
            props.get("name").and_then(|v| v.as_str()),
            Some("Springfield")
        );
        assert_eq!(
            props.get("population").and_then(|v| v.as_f64()),
            Some(12345.0)
        );
    }

    #[test]
    fn decode_with_layer_filter() {
        let geom = encode_geometry_commands(&[(CMD_MOVE_TO, &[(100, 100)])]);
        let feat = build_mvt_feature(None, GEOM_POINT, &[], &geom);
        let layer_a = build_mvt_layer("water", std::slice::from_ref(&feat), &[], &[], 4096);
        let layer_b = build_mvt_layer("roads", &[feat], &[], &[], 4096);
        let tile = build_mvt_tile(&[layer_a, layer_b]);

        let options = MvtDecodeOptions {
            layer_filter: vec!["water".into()],
        };
        let tile_id = TileId::new(0, 0, 0);
        let result = decode_mvt(&tile, &tile_id, &options).unwrap();

        assert_eq!(result.len(), 1);
        assert!(result.contains_key("water"));
        assert!(!result.contains_key("roads"));
    }

    #[test]
    fn decode_multi_point_feature() {
        let geom = encode_geometry_commands(&[(CMD_MOVE_TO, &[(100, 100), (200, 200)])]);
        let feature = build_mvt_feature(None, GEOM_POINT, &[], &geom);
        let layer = build_mvt_layer("multi", &[feature], &[], &[], 4096);
        let tile = build_mvt_tile(&[layer]);

        let tile_id = TileId::new(0, 0, 0);
        let result = decode_mvt(&tile, &tile_id, &MvtDecodeOptions::default()).unwrap();
        match &result["multi"].features[0].geometry {
            Geometry::MultiPoint(mp) => {
                assert_eq!(mp.points.len(), 2);
            }
            other => panic!("expected MultiPoint, got {}", other.type_name()),
        }
    }

    #[test]
    fn mvt_error_display() {
        assert!(MvtError::TruncatedPayload.to_string().contains("truncated"));
        assert!(MvtError::UnsupportedWireType(6).to_string().contains("6"));
        assert!(MvtError::InvalidGeometryCommand(99)
            .to_string()
            .contains("99"));
    }
}
