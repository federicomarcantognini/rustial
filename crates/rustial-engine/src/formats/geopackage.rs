//! GeoPackage vector importer.
//!
//! Reads OGC GeoPackage feature layers into Rustial's canonical
//! [`FeatureCollection`] model. Imported coordinates are converted to WGS-84
//! latitude/longitude [`GeoCoord`] values before they reach map layers.

use crate::crs::{CrsInfo, CrsTransform, CrsTransformError};
use crate::data::{PropertyField, PropertyType, ReadOptions, SourceBounds};
use crate::geometry::{
    Feature, FeatureCollection, Geometry, LineString, MultiLineString, MultiPoint, MultiPolygon,
    Point, Polygon, PropertyValue,
};
use crate::math::coord::GeoCoord;
use rusqlite::types::{Value, ValueRef};
use rusqlite::{params_from_iter, Connection, OpenFlags, OptionalExtension};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use thiserror::Error;

/// A read-only GeoPackage dataset.
///
/// The dataset stores layer metadata and its source. Feature reads open a
/// short-lived read-only SQLite connection so the handle remains cheap to clone
/// and safe to move between host systems.
#[derive(Debug, Clone)]
pub(crate) struct GeoPackageDataset {
    path: PathBuf,
    storage: GeoPackageStorage,
    layers: Vec<GeoPackageLayerInfo>,
}

#[derive(Debug, Clone)]
enum GeoPackageStorage {
    Path(PathBuf),
    Bytes(Arc<[u8]>),
}

impl GeoPackageDataset {
    /// Open a GeoPackage dataset and discover its feature layers.
    pub(crate) fn open(path: impl AsRef<Path>) -> Result<Self, GeoPackageError> {
        let path = path.as_ref().to_path_buf();
        let storage = GeoPackageStorage::Path(path.clone());
        let connection = storage.open_connection()?;
        let layers = load_layers(&connection)?;
        Ok(Self {
            path,
            storage,
            layers,
        })
    }

    /// Open an uploaded GeoPackage and discover its feature layers.
    pub(crate) fn open_bytes(
        path: impl AsRef<Path>,
        bytes: Arc<[u8]>,
    ) -> Result<Self, GeoPackageError> {
        let path = path.as_ref().to_path_buf();
        let storage = GeoPackageStorage::Bytes(bytes);
        let connection = storage.open_connection()?;
        let layers = load_layers(&connection)?;
        Ok(Self {
            path,
            storage,
            layers,
        })
    }

    /// Return the source file path.
    #[inline]
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Return discovered feature layers in source order.
    #[inline]
    pub(crate) fn layers(&self) -> &[GeoPackageLayerInfo] {
        &self.layers
    }

    pub(crate) fn override_crs(&mut self, crs: &CrsInfo) -> Result<(), CrsTransformError> {
        crs.transform()?;
        for layer in &mut self.layers {
            let srs_id = layer.crs.srs_id;
            layer.crs = crs.clone();
            layer.crs.srs_id = srs_id;
        }
        Ok(())
    }

    fn layer(&self, name: &str) -> Option<&GeoPackageLayerInfo> {
        self.layers
            .iter()
            .find(|layer| layer.table_name == name || layer.identifier == name)
    }

    /// Read features from a layer using explicit options.
    ///
    /// Imported coordinates are reprojected to WGS-84 when the source layer CRS
    /// resolves from the EPSG catalogue or its WKT/PROJ definition.
    /// Unsupported CRS definitions return a hard error.
    pub(crate) fn read_layer_with_options(
        &self,
        name: &str,
        options: ReadOptions,
    ) -> Result<FeatureCollection, GeoPackageError> {
        let layer = self
            .layer(name)
            .ok_or_else(|| GeoPackageError::LayerNotFound(name.to_owned()))?;
        let connection = self.storage.open_connection()?;
        read_layer_features(&connection, layer, options)
    }
}

impl GeoPackageStorage {
    fn open_connection(&self) -> Result<Connection, GeoPackageError> {
        match self {
            Self::Path(path) => open_read_only_connection(path),
            Self::Bytes(bytes) => {
                let mut connection = Connection::open_in_memory()?;
                i64::try_from(bytes.len())
                    .map_err(|_| GeoPackageError::DatabaseSizeTooLarge(bytes.len()))?;
                connection.deserialize_read_exact(
                    rusqlite::MAIN_DB,
                    bytes.as_ref(),
                    bytes.len(),
                    true,
                )?;
                Ok(connection)
            }
        }
    }
}

/// Metadata for one GeoPackage feature layer.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GeoPackageLayerInfo {
    /// GeoPackage table name.
    pub(crate) table_name: String,
    /// Human-readable layer identifier from `gpkg_contents`.
    pub(crate) identifier: String,
    /// Geometry column name.
    pub(crate) geometry_column: String,
    /// Declared geometry type for the layer.
    pub(crate) geometry_type: GeoPackageGeometryType,
    /// Source coordinate reference system.
    pub(crate) crs: CrsInfo,
    /// GeoPackage RTree table for the geometry column.
    pub(crate) rtree_table: Option<String>,
    /// Whether the layer stores Z coordinates.
    pub(crate) has_z: bool,
    /// Whether the layer stores M coordinates.
    pub(crate) has_m: bool,
    /// Feature count from the source table.
    pub(crate) feature_count: usize,
    /// Optional source-space bounds from `gpkg_contents`: `[min_x, min_y, max_x, max_y]`.
    pub(crate) source_bounds: Option<SourceBounds>,
    /// Attribute fields exposed as feature properties.
    pub(crate) fields: Vec<PropertyField>,
}

/// GeoPackage geometry type declared in `gpkg_geometry_columns`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GeoPackageGeometryType {
    /// Point geometry.
    Point,
    /// LineString geometry.
    LineString,
    /// Polygon geometry.
    Polygon,
    /// MultiPoint geometry.
    MultiPoint,
    /// MultiLineString geometry.
    MultiLineString,
    /// MultiPolygon geometry.
    MultiPolygon,
    /// GeometryCollection geometry.
    GeometryCollection,
    /// A geometry type that Rustial can discover but does not model specially.
    Other(String),
}

impl GeoPackageGeometryType {
    fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_uppercase().as_str() {
            "POINT" => Self::Point,
            "LINESTRING" => Self::LineString,
            "POLYGON" => Self::Polygon,
            "MULTIPOINT" => Self::MultiPoint,
            "MULTILINESTRING" => Self::MultiLineString,
            "MULTIPOLYGON" => Self::MultiPolygon,
            "GEOMETRYCOLLECTION" => Self::GeometryCollection,
            other => Self::Other(other.to_owned()),
        }
    }
}

/// Errors from GeoPackage discovery, decoding, or CRS transformation.
#[derive(Debug, Error)]
pub(crate) enum GeoPackageError {
    /// SQLite or GeoPackage metadata query failed.
    #[error("GeoPackage database error: {0}")]
    Database(#[from] rusqlite::Error),
    /// The requested layer was not present.
    #[error("GeoPackage layer not found: {0}")]
    LayerNotFound(String),
    /// A source table or column name could not be safely quoted.
    #[error("invalid GeoPackage identifier: {0}")]
    InvalidIdentifier(String),
    /// The layer geometry column was not present in the row query result.
    #[error("GeoPackage layer `{table_name}` has no geometry column `{geometry_column}`")]
    MissingGeometryColumn {
        /// Source table name.
        table_name: String,
        /// Expected geometry column name.
        geometry_column: String,
    },
    /// The GeoPackage binary geometry or WKB payload was malformed.
    #[error("invalid GeoPackage geometry: {0}")]
    InvalidGeometry(String),
    /// The WKB geometry type is not supported by Rustial's geometry model.
    #[error("unsupported WKB geometry type: {0}")]
    UnsupportedGeometry(u32),
    /// The layer has no RTree table for a bounded read.
    #[error("GeoPackage layer `{table_name}` has no RTree spatial index for `{geometry_column}`")]
    SpatialIndexMissing {
        /// Source table name.
        table_name: String,
        /// Geometry column name.
        geometry_column: String,
    },
    /// The source coordinate cannot be transformed to WGS-84.
    #[error("GeoPackage CRS transform error: {0}")]
    CrsTransform(#[from] CrsTransformError),
    /// The requested row limit cannot be represented by SQLite.
    #[error("GeoPackage read limit {0} exceeds SQLite integer range")]
    LimitTooLarge(usize),
    /// The requested row offset cannot be represented by SQLite.
    #[error("GeoPackage read offset {0} exceeds SQLite integer range")]
    OffsetTooLarge(usize),
    /// The uploaded database cannot be represented by SQLite's size type.
    #[error("GeoPackage database size {0} exceeds SQLite integer range")]
    DatabaseSizeTooLarge(usize),
}

fn open_read_only_connection(path: &Path) -> Result<Connection, GeoPackageError> {
    Ok(Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY,
    )?)
}

fn load_layers(connection: &Connection) -> Result<Vec<GeoPackageLayerInfo>, GeoPackageError> {
    let has_wkt2: bool = connection.query_row(
        "select exists(select 1 from pragma_table_info('gpkg_spatial_ref_sys') where name = 'definition_12_063')",
        [],
        |row| row.get(0),
    )?;
    let definition = if has_wkt2 {
        "coalesce(nullif(nullif(trim(s.definition_12_063), ''), 'undefined'), s.definition, '')"
    } else {
        "coalesce(s.definition, '')"
    };
    let mut statement = connection.prepare(&format!(
        "select c.table_name,
                coalesce(c.identifier, c.table_name),
                c.min_x,
                c.min_y,
                c.max_x,
                c.max_y,
                g.column_name,
                g.geometry_type_name,
                g.srs_id,
                g.z,
                g.m,
                coalesce(s.organization, ''),
                coalesce(s.organization_coordsys_id, g.srs_id),
                {definition}
         from gpkg_contents c
         join gpkg_geometry_columns g on g.table_name = c.table_name
         left join gpkg_spatial_ref_sys s on s.srs_id = g.srs_id
         where c.data_type = 'features'
         order by c.table_name"
    ))?;

    let mut rows = statement.query([])?;
    let mut layers = Vec::new();
    while let Some(row) = rows.next()? {
        let table_name: String = row.get(0)?;
        let geometry_column: String = row.get(6)?;
        let min_x: Option<f64> = row.get(2)?;
        let min_y: Option<f64> = row.get(3)?;
        let max_x: Option<f64> = row.get(4)?;
        let max_y: Option<f64> = row.get(5)?;
        let source_bounds = match (min_x, min_y, max_x, max_y) {
            (Some(min_x), Some(min_y), Some(max_x), Some(max_y)) => {
                Some(SourceBounds::new(min_x, min_y, max_x, max_y))
            }
            _ => None,
        };
        let rtree_table = find_rtree_table(connection, &table_name, &geometry_column)?;
        let fields = load_property_fields(connection, &table_name, &geometry_column)?;

        layers.push(GeoPackageLayerInfo {
            feature_count: count_features(connection, &table_name)?,
            table_name,
            identifier: row.get(1)?,
            geometry_column,
            geometry_type: GeoPackageGeometryType::from_name(&row.get::<_, String>(7)?),
            crs: CrsInfo::new(
                row.get::<_, i32>(8)?,
                row.get::<_, String>(11)?,
                row.get::<_, i32>(12)?,
                row.get::<_, String>(13)?,
            ),
            rtree_table,
            has_z: row.get::<_, i32>(9)? != 0,
            has_m: row.get::<_, i32>(10)? != 0,
            source_bounds,
            fields,
        });
    }

    Ok(layers)
}

fn load_property_fields(
    connection: &Connection,
    table_name: &str,
    geometry_column: &str,
) -> Result<Vec<PropertyField>, GeoPackageError> {
    let sql = format!("pragma table_info({})", quote_identifier(table_name)?);
    let mut statement = connection.prepare(&sql)?;
    let mut rows = statement.query([])?;
    let mut fields = Vec::new();

    while let Some(row) = rows.next()? {
        let name: String = row.get(1)?;
        if name.eq_ignore_ascii_case(geometry_column) {
            continue;
        }

        let source_type: String = row.get(2)?;
        let not_null: i32 = row.get(3)?;
        let primary_key_ordinal: i32 = row.get(5)?;
        fields.push(PropertyField::new(
            name,
            property_type_from_declared_type(&source_type),
            source_type,
            not_null == 0 && primary_key_ordinal == 0,
            primary_key_ordinal > 0,
        ));
    }

    Ok(fields)
}

fn property_type_from_declared_type(declared_type: &str) -> PropertyType {
    let normalized = declared_type
        .split(['(', ' ', '\t'])
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_uppercase();

    match normalized.as_str() {
        "BOOL" | "BOOLEAN" => PropertyType::Boolean,
        "INT" | "INTEGER" | "TINYINT" | "SMALLINT" | "MEDIUMINT" | "BIGINT" | "UNSIGNED" => {
            PropertyType::Integer
        }
        "REAL" | "DOUBLE" | "DOUBLEPRECISION" | "FLOAT" | "NUMERIC" | "DECIMAL" => {
            PropertyType::Real
        }
        "CHAR" | "VARCHAR" | "TEXT" | "TINYTEXT" | "MEDIUMTEXT" | "LONGTEXT" | "CLOB" => {
            PropertyType::Text
        }
        "BLOB" | "BINARY" | "VARBINARY" => PropertyType::Blob,
        "DATE" => PropertyType::Date,
        "DATETIME" | "TIMESTAMP" => PropertyType::DateTime,
        _ => PropertyType::Other,
    }
}

fn count_features(connection: &Connection, table_name: &str) -> Result<usize, GeoPackageError> {
    let sql = format!("select count(*) from {}", quote_identifier(table_name)?);
    let count: i64 = connection.query_row(&sql, [], |row| row.get(0))?;
    usize::try_from(count).map_err(|_| {
        GeoPackageError::InvalidGeometry(format!("negative feature count for `{table_name}`"))
    })
}

fn find_rtree_table(
    connection: &Connection,
    table_name: &str,
    geometry_column: &str,
) -> Result<Option<String>, GeoPackageError> {
    let expected_name = format!("rtree_{table_name}_{geometry_column}");
    Ok(connection
        .query_row(
            "select name from sqlite_master where type = 'table' and lower(name) = lower(?1)",
            [&expected_name],
            |row| row.get(0),
        )
        .optional()?)
}

fn read_layer_features(
    connection: &Connection,
    layer: &GeoPackageLayerInfo,
    options: ReadOptions,
) -> Result<FeatureCollection, GeoPackageError> {
    let transform = layer.crs.transform()?;
    let table = quote_identifier(&layer.table_name)?;
    let selected_columns = selected_column_sql(layer, options.property_fields.as_deref())?;
    let mut sql = format!("select {selected_columns} from {table} as t");
    let mut parameter_values = Vec::new();

    if let Some(source_bounds) = options.source_bounds {
        let rtree_table =
            layer
                .rtree_table
                .as_ref()
                .ok_or_else(|| GeoPackageError::SpatialIndexMissing {
                    table_name: layer.table_name.clone(),
                    geometry_column: layer.geometry_column.clone(),
                })?;
        sql.push_str(&format!(
            " join {} as r on r.id = t.rowid where r.minx <= ? and r.maxx >= ? and r.miny <= ? and r.maxy >= ?",
            quote_identifier(rtree_table)?
        ));
        parameter_values.extend([
            Value::Real(source_bounds.max_x),
            Value::Real(source_bounds.min_x),
            Value::Real(source_bounds.max_y),
            Value::Real(source_bounds.min_y),
        ]);
    }

    sql.push_str(" order by t.rowid");

    if let Some(limit) = options.limit {
        let sqlite_limit =
            i64::try_from(limit).map_err(|_| GeoPackageError::LimitTooLarge(limit))?;
        sql.push_str(" limit ?");
        parameter_values.push(Value::Integer(sqlite_limit));
    } else if options.offset > 0 {
        sql.push_str(" limit -1");
    }

    if options.offset > 0 {
        let sqlite_offset = i64::try_from(options.offset)
            .map_err(|_| GeoPackageError::OffsetTooLarge(options.offset))?;
        sql.push_str(" offset ?");
        parameter_values.push(Value::Integer(sqlite_offset));
    }

    let mut statement = connection.prepare(&sql)?;
    let column_names: Vec<String> = statement.column_names().map(str::to_owned).collect();
    let geometry_index = column_names
        .iter()
        .position(|column_name| column_name.eq_ignore_ascii_case(&layer.geometry_column))
        .ok_or_else(|| GeoPackageError::MissingGeometryColumn {
            table_name: layer.table_name.clone(),
            geometry_column: layer.geometry_column.clone(),
        })?;

    let remaining_features = layer.feature_count.saturating_sub(options.offset);
    let capacity = options
        .limit
        .map_or(remaining_features, |limit| remaining_features.min(limit));
    let mut features = Vec::with_capacity(capacity);

    let mut rows = statement.query(params_from_iter(parameter_values.iter()))?;
    while let Some(row) = rows.next()? {
        features.push(row_to_feature(
            row,
            &column_names,
            geometry_index,
            layer,
            &transform,
        )?);
    }

    Ok(FeatureCollection { features })
}

fn selected_column_sql(
    layer: &GeoPackageLayerInfo,
    property_fields: Option<&[String]>,
) -> Result<String, GeoPackageError> {
    let Some(property_fields) = property_fields else {
        return Ok("t.*".to_owned());
    };

    let mut columns = Vec::with_capacity(property_fields.len() + 1);
    columns.push(format!("t.{}", quote_identifier(&layer.geometry_column)?));
    for field in property_fields {
        columns.push(format!("t.{}", quote_identifier(field)?));
    }
    Ok(columns.join(", "))
}

fn row_to_feature(
    row: &rusqlite::Row<'_>,
    column_names: &[String],
    geometry_index: usize,
    layer: &GeoPackageLayerInfo,
    transform: &CrsTransform,
) -> Result<Feature, GeoPackageError> {
    let geometry = match row.get_ref(geometry_index)? {
        ValueRef::Null => Geometry::GeometryCollection(Vec::new()),
        ValueRef::Blob(bytes) => decode_geopackage_geometry(bytes, layer, transform)?,
        ValueRef::Integer(_) | ValueRef::Real(_) | ValueRef::Text(_) => {
            return Err(GeoPackageError::InvalidGeometry(format!(
                "geometry column `{}` is not a blob",
                layer.geometry_column
            )))
        }
    };

    let mut properties = HashMap::with_capacity(column_names.len().saturating_sub(1));
    for (column_index, column_name) in column_names.iter().enumerate() {
        if column_index == geometry_index {
            continue;
        }
        properties.insert(
            column_name.clone(),
            sqlite_value_to_property(row.get_ref(column_index)?),
        );
    }

    Ok(Feature {
        geometry,
        properties,
    })
}

fn sqlite_value_to_property(value: ValueRef<'_>) -> PropertyValue {
    match value {
        ValueRef::Null => PropertyValue::Null,
        ValueRef::Integer(integer) => PropertyValue::Number(integer as f64),
        ValueRef::Real(real) => PropertyValue::Number(real),
        ValueRef::Text(text) => PropertyValue::String(String::from_utf8_lossy(text).into_owned()),
        ValueRef::Blob(bytes) => PropertyValue::String(bytes_to_hex(bytes)),
    }
}

fn quote_identifier(identifier: &str) -> Result<String, GeoPackageError> {
    if identifier.contains('\0') {
        return Err(GeoPackageError::InvalidIdentifier(identifier.to_owned()));
    }

    Ok(format!("\"{}\"", identifier.replace('"', "\"\"")))
}

fn decode_geopackage_geometry(
    bytes: &[u8],
    layer: &GeoPackageLayerInfo,
    transform: &CrsTransform,
) -> Result<Geometry, GeoPackageError> {
    if bytes.len() < 8 {
        return Err(GeoPackageError::InvalidGeometry(
            "GeoPackage geometry header is shorter than 8 bytes".into(),
        ));
    }
    if &bytes[0..2] != b"GP" {
        return Err(GeoPackageError::InvalidGeometry(
            "GeoPackage geometry magic header is not `GP`".into(),
        ));
    }
    if bytes[2] != 0 {
        return Err(GeoPackageError::InvalidGeometry(format!(
            "unsupported GeoPackage geometry version {}",
            bytes[2]
        )));
    }

    let flags = bytes[3];
    let byte_order = ByteOrder::from_geopackage_flags(flags);
    let geometry_srs_id = read_i32_at(bytes, 4, byte_order)?;
    if geometry_srs_id != layer.crs.srs_id {
        return Err(GeoPackageError::InvalidGeometry(format!(
            "geometry srs_id {geometry_srs_id} does not match layer `{}` srs_id {}",
            layer.table_name, layer.crs.srs_id
        )));
    }

    if flags & 0b0001_0000 != 0 {
        return Ok(Geometry::GeometryCollection(Vec::new()));
    }

    let envelope_code = (flags >> 1) & 0b0000_0111;
    let envelope_len = match envelope_code {
        0 => 0,
        1 => 32,
        2 | 3 => 48,
        4 => 64,
        _ => {
            return Err(GeoPackageError::InvalidGeometry(format!(
                "unsupported envelope code {envelope_code}"
            )))
        }
    };

    let wkb_offset = 8 + envelope_len;
    if bytes.len() <= wkb_offset {
        return Err(GeoPackageError::InvalidGeometry(
            "GeoPackage geometry has no WKB payload".into(),
        ));
    }

    let mut cursor = WkbCursor::new(&bytes[wkb_offset..], transform);
    cursor.read_geometry()
}

#[derive(Debug, Clone, Copy)]
enum ByteOrder {
    BigEndian,
    LittleEndian,
}

impl ByteOrder {
    fn from_geopackage_flags(flags: u8) -> Self {
        if flags & 1 == 1 {
            Self::LittleEndian
        } else {
            Self::BigEndian
        }
    }

    fn from_wkb_marker(marker: u8) -> Result<Self, GeoPackageError> {
        match marker {
            0 => Ok(Self::BigEndian),
            1 => Ok(Self::LittleEndian),
            _ => Err(GeoPackageError::InvalidGeometry(format!(
                "invalid WKB byte-order marker {marker}"
            ))),
        }
    }
}

struct WkbCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
    crs: &'a CrsTransform,
}

impl<'a> WkbCursor<'a> {
    fn new(bytes: &'a [u8], crs: &'a CrsTransform) -> Self {
        Self {
            bytes,
            offset: 0,
            crs,
        }
    }

    fn read_geometry(&mut self) -> Result<Geometry, GeoPackageError> {
        let byte_order = ByteOrder::from_wkb_marker(self.read_u8()?)?;
        let raw_type = self.read_u32(byte_order)?;
        let layout = WkbLayout::from_raw_type(raw_type)?;
        if layout.has_srid {
            self.read_u32(byte_order)?;
        }

        match layout.base_type {
            1 => Ok(Geometry::Point(Point {
                coord: self.read_coord(byte_order, layout)?,
            })),
            2 => Ok(Geometry::LineString(LineString {
                coords: self.read_coord_sequence(byte_order, layout)?,
            })),
            3 => self.read_polygon(byte_order, layout),
            4 => self.read_multi_point(byte_order),
            5 => self.read_multi_line_string(byte_order),
            6 => self.read_multi_polygon(byte_order),
            7 => self.read_geometry_collection(byte_order),
            other => Err(GeoPackageError::UnsupportedGeometry(other)),
        }
    }

    fn read_polygon(
        &mut self,
        byte_order: ByteOrder,
        layout: WkbLayout,
    ) -> Result<Geometry, GeoPackageError> {
        let ring_count = self.read_count(byte_order)?;
        let mut rings = Vec::with_capacity(ring_count);
        for _ in 0..ring_count {
            rings.push(self.read_coord_sequence(byte_order, layout)?);
        }

        let mut rings_iter = rings.into_iter();
        let exterior = rings_iter.next().unwrap_or_default();
        let interiors = rings_iter.collect();
        Ok(Geometry::Polygon(Polygon {
            exterior,
            interiors,
        }))
    }

    fn read_multi_point(&mut self, byte_order: ByteOrder) -> Result<Geometry, GeoPackageError> {
        let point_count = self.read_count(byte_order)?;
        let mut points = Vec::with_capacity(point_count);
        for _ in 0..point_count {
            match self.read_geometry()? {
                Geometry::Point(point) => points.push(point),
                geometry => {
                    return Err(GeoPackageError::InvalidGeometry(format!(
                        "MultiPoint child was {}",
                        geometry.type_name()
                    )))
                }
            }
        }
        Ok(Geometry::MultiPoint(MultiPoint { points }))
    }

    fn read_multi_line_string(
        &mut self,
        byte_order: ByteOrder,
    ) -> Result<Geometry, GeoPackageError> {
        let line_count = self.read_count(byte_order)?;
        let mut lines = Vec::with_capacity(line_count);
        for _ in 0..line_count {
            match self.read_geometry()? {
                Geometry::LineString(line) => lines.push(line),
                geometry => {
                    return Err(GeoPackageError::InvalidGeometry(format!(
                        "MultiLineString child was {}",
                        geometry.type_name()
                    )))
                }
            }
        }
        Ok(Geometry::MultiLineString(MultiLineString { lines }))
    }

    fn read_multi_polygon(&mut self, byte_order: ByteOrder) -> Result<Geometry, GeoPackageError> {
        let polygon_count = self.read_count(byte_order)?;
        let mut polygons = Vec::with_capacity(polygon_count);
        for _ in 0..polygon_count {
            match self.read_geometry()? {
                Geometry::Polygon(polygon) => polygons.push(polygon),
                geometry => {
                    return Err(GeoPackageError::InvalidGeometry(format!(
                        "MultiPolygon child was {}",
                        geometry.type_name()
                    )))
                }
            }
        }
        Ok(Geometry::MultiPolygon(MultiPolygon { polygons }))
    }

    fn read_geometry_collection(
        &mut self,
        byte_order: ByteOrder,
    ) -> Result<Geometry, GeoPackageError> {
        let geometry_count = self.read_count(byte_order)?;
        let mut geometries = Vec::with_capacity(geometry_count);
        for _ in 0..geometry_count {
            geometries.push(self.read_geometry()?);
        }
        Ok(Geometry::GeometryCollection(geometries))
    }

    fn read_coord_sequence(
        &mut self,
        byte_order: ByteOrder,
        layout: WkbLayout,
    ) -> Result<Vec<GeoCoord>, GeoPackageError> {
        let coord_count = self.read_count(byte_order)?;
        let mut coords = Vec::with_capacity(coord_count);
        for _ in 0..coord_count {
            coords.push(self.read_coord(byte_order, layout)?);
        }
        Ok(coords)
    }

    fn read_coord(
        &mut self,
        byte_order: ByteOrder,
        layout: WkbLayout,
    ) -> Result<GeoCoord, GeoPackageError> {
        let source_x = self.read_f64(byte_order)?;
        let source_y = self.read_f64(byte_order)?;
        let altitude = if layout.has_z {
            self.read_f64(byte_order)?
        } else {
            0.0
        };
        if layout.has_m {
            self.read_f64(byte_order)?;
        }
        Ok(self.crs.source_xy_to_wgs84(source_x, source_y, altitude)?)
    }

    fn read_count(&mut self, byte_order: ByteOrder) -> Result<usize, GeoPackageError> {
        usize::try_from(self.read_u32(byte_order)?)
            .map_err(|_| GeoPackageError::InvalidGeometry("WKB count does not fit usize".into()))
    }

    fn read_u8(&mut self) -> Result<u8, GeoPackageError> {
        let value = *self.bytes.get(self.offset).ok_or_else(|| {
            GeoPackageError::InvalidGeometry("unexpected end of WKB payload".into())
        })?;
        self.offset += 1;
        Ok(value)
    }

    fn read_u32(&mut self, byte_order: ByteOrder) -> Result<u32, GeoPackageError> {
        let chunk = self.read_array::<4>()?;
        Ok(match byte_order {
            ByteOrder::BigEndian => u32::from_be_bytes(chunk),
            ByteOrder::LittleEndian => u32::from_le_bytes(chunk),
        })
    }

    fn read_f64(&mut self, byte_order: ByteOrder) -> Result<f64, GeoPackageError> {
        let chunk = self.read_array::<8>()?;
        Ok(match byte_order {
            ByteOrder::BigEndian => f64::from_be_bytes(chunk),
            ByteOrder::LittleEndian => f64::from_le_bytes(chunk),
        })
    }

    fn read_array<const LEN: usize>(&mut self) -> Result<[u8; LEN], GeoPackageError> {
        let end = self
            .offset
            .checked_add(LEN)
            .ok_or_else(|| GeoPackageError::InvalidGeometry("WKB cursor offset overflow".into()))?;
        let slice = self.bytes.get(self.offset..end).ok_or_else(|| {
            GeoPackageError::InvalidGeometry("unexpected end of WKB payload".into())
        })?;
        self.offset = end;

        let mut chunk = [0_u8; LEN];
        chunk.copy_from_slice(slice);
        Ok(chunk)
    }
}

#[derive(Debug, Clone, Copy)]
struct WkbLayout {
    base_type: u32,
    has_z: bool,
    has_m: bool,
    has_srid: bool,
}

impl WkbLayout {
    fn from_raw_type(raw_type: u32) -> Result<Self, GeoPackageError> {
        let has_z_flag = raw_type & 0x8000_0000 != 0;
        let has_m_flag = raw_type & 0x4000_0000 != 0;
        let has_srid = raw_type & 0x2000_0000 != 0;
        let iso_type = raw_type & 0x1fff_ffff;

        let (base_type, has_z_iso, has_m_iso) = match iso_type {
            0..=999 => (iso_type, false, false),
            1000..=1999 => (iso_type - 1000, true, false),
            2000..=2999 => (iso_type - 2000, false, true),
            3000..=3999 => (iso_type - 3000, true, true),
            other => return Err(GeoPackageError::UnsupportedGeometry(other)),
        };

        Ok(Self {
            base_type,
            has_z: has_z_flag || has_z_iso,
            has_m: has_m_flag || has_m_iso,
            has_srid,
        })
    }
}

fn read_i32_at(bytes: &[u8], start: usize, byte_order: ByteOrder) -> Result<i32, GeoPackageError> {
    let end = start.checked_add(4).ok_or_else(|| {
        GeoPackageError::InvalidGeometry("GeoPackage header offset overflow".into())
    })?;
    let slice = bytes
        .get(start..end)
        .ok_or_else(|| GeoPackageError::InvalidGeometry("GeoPackage header is truncated".into()))?;
    let mut chunk = [0_u8; 4];
    chunk.copy_from_slice(slice);
    Ok(match byte_order {
        ByteOrder::BigEndian => i32::from_be_bytes(chunk),
        ByteOrder::LittleEndian => i32::from_le_bytes(chunk),
    })
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 0x0f) as usize] as char);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::geopackage_fixture::{self as fixture, TempGeoPackage};

    #[test]
    fn bundled_sqlite_meets_security_floor() {
        // RUSTSEC-2026-0459 affects the bundled SQLite versions before 3.54.
        assert!(
            rusqlite::version_number() >= 3_054_000,
            "bundled SQLite {} predates the required 3.54.0 security fixes",
            rusqlite::version()
        );
    }

    fn open_nodes() -> (TempGeoPackage, GeoPackageDataset) {
        open_fixture(&fixture::nodes_bytes())
    }

    fn open_edges() -> (TempGeoPackage, GeoPackageDataset) {
        open_fixture(&fixture::edges_bytes())
    }

    fn open_fixture(bytes: &[u8]) -> (TempGeoPackage, GeoPackageDataset) {
        let file = TempGeoPackage::new(bytes);
        let dataset = GeoPackageDataset::open(file.path()).unwrap();
        (file, dataset)
    }

    #[test]
    fn discovers_supplied_geopackage_layers() {
        let (_nodes_file, nodes) = open_nodes();
        assert_eq!(nodes.layers().len(), 1);
        let nodes_layer = nodes.layer(fixture::NODES_LAYER).unwrap();
        assert_eq!(nodes_layer.geometry_type, GeoPackageGeometryType::Point);
        assert_eq!(nodes_layer.geometry_column, "geom");
        assert_eq!(nodes_layer.feature_count, fixture::NODE_COUNT);
        assert_eq!(nodes_layer.crs.epsg_code(), Some(32633));
        assert!(nodes_layer.fields.iter().any(|field| field.name == "fid"));
        assert!(nodes_layer.fields.iter().any(|field| field.name == "name"));
        assert!(nodes_layer.fields.iter().all(|field| field.name != "geom"));

        let (_edges_file, edges) = open_edges();
        assert_eq!(edges.layers().len(), 1);
        let edges_layer = edges.layer(fixture::EDGES_LAYER).unwrap();
        assert_eq!(
            edges_layer.geometry_type,
            GeoPackageGeometryType::MultiLineString
        );
        assert_eq!(edges_layer.feature_count, fixture::EDGE_COUNT);
        assert_eq!(edges_layer.crs.epsg_code(), Some(32633));
        assert!(edges_layer
            .fields
            .iter()
            .any(|field| field.name == "width_m"));
    }

    #[test]
    fn reads_nodes_with_attributes_and_wgs84_coords() {
        let (_file, dataset) = open_nodes();
        let collection = dataset
            .read_layer_with_options(fixture::NODES_LAYER, ReadOptions::default())
            .unwrap();
        assert_eq!(collection.len(), fixture::NODE_COUNT);
        assert!(collection.total_coords() >= fixture::NODE_COUNT);

        let first_feature = collection.features.first().unwrap();
        assert!(first_feature.property("fid").is_some());
        assert!(first_feature.property("name").is_some());
        match &first_feature.geometry {
            Geometry::Point(point) => assert_coord_in_utm_33(point.coord),
            geometry => panic!("expected Point, got {}", geometry.type_name()),
        }
    }

    #[test]
    fn reads_projected_attributes() {
        let (_file, dataset) = open_nodes();
        let collection = dataset
            .read_layer_with_options(
                fixture::NODES_LAYER,
                ReadOptions::with_limit(1).with_property_fields(["name"]),
            )
            .unwrap();
        let first_feature = collection.features.first().unwrap();

        assert!(first_feature.property("name").is_some());
        assert!(first_feature.property("fid").is_none());
        match &first_feature.geometry {
            Geometry::Point(point) => assert_coord_in_utm_33(point.coord),
            geometry => panic!("expected Point, got {}", geometry.type_name()),
        }
    }

    #[test]
    fn reads_edges_multilinestrings_with_limit() {
        let (_file, dataset) = open_edges();
        let collection = dataset
            .read_layer_with_options(fixture::EDGES_LAYER, ReadOptions::with_limit(8))
            .unwrap();
        assert_eq!(collection.len(), 8);

        let first_feature = collection.features.first().unwrap();
        assert!(first_feature.property("width_m").is_some());
        match &first_feature.geometry {
            Geometry::MultiLineString(lines) => {
                assert!(!lines.lines.is_empty());
                assert!(!lines.lines[0].coords.is_empty());
                assert_coord_in_utm_33(lines.lines[0].coords[0]);
            }
            geometry => panic!("expected MultiLineString, got {}", geometry.type_name()),
        }
    }

    #[test]
    fn reads_dotted_layer_name_with_source_bounds() {
        let (_file, dataset) = open_edges();
        let layer = dataset.layer(fixture::EDGES_LAYER).unwrap();
        let collection = dataset
            .read_layer_with_options(
                fixture::EDGES_LAYER,
                ReadOptions::default().with_source_bounds(SourceBounds::new(
                    fixture::FILTER_BOUNDS[0],
                    fixture::FILTER_BOUNDS[1],
                    fixture::FILTER_BOUNDS[2],
                    fixture::FILTER_BOUNDS[3],
                )),
            )
            .unwrap();

        assert!(!collection.is_empty());
        assert!(collection.len() < layer.feature_count);
    }

    fn assert_coord_in_utm_33(coord: GeoCoord) {
        assert!(coord.lat.is_finite());
        assert!(coord.lon.is_finite());
        assert!(coord.lat > 0.0 && coord.lat < 84.0, "lat={}", coord.lat);
        assert!(coord.lon > 12.0 && coord.lon < 18.0, "lon={}", coord.lon);
    }
}
