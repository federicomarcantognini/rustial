//! Unified vector dataset ingestion API.
//!
//! This module is the public entry point for local vector data sources. It
//! exposes format-neutral dataset, layer, read, and batch types while keeping
//! individual file format implementations behind feature flags.

use crate::crs::{CrsInfo, CrsTransformError};
use crate::geometry::FeatureCollection;
#[cfg(any(feature = "geojson", feature = "shapefile"))]
use crate::geometry::{Feature, Geometry, PropertyValue};
#[cfg(any(feature = "geojson", feature = "shapefile"))]
use crate::geometry_ops::geometry_bbox;
use crate::GeoBounds;
#[cfg(feature = "geojson")]
use std::collections::BTreeMap;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use thiserror::Error;

#[cfg(feature = "geojson")]
use crate::geojson::parse_geojson;

#[cfg(feature = "geopackage")]
use crate::geopackage::{
    GeoPackageDataset, GeoPackageError, GeoPackageGeometryType, GeoPackageLayerInfo,
};

#[cfg(feature = "shapefile")]
use crate::shapefile_parser::{shape_to_geometry_in_crs, ShapefileError};

/// Default number of features requested by a batched layer reader.
pub const DEFAULT_FEATURE_BATCH_SIZE: usize = 4096;

/// Open a vector dataset from a local file path.
///
/// Supported formats are selected by Cargo features. With the `geopackage`
/// feature enabled, `.gpkg` and `.geopackage` files are opened as GeoPackage
/// datasets.
pub fn open_dataset(path: impl AsRef<Path>) -> Result<Dataset, DataError> {
    let path = path.as_ref();
    match normalized_extension(path).as_deref() {
        Some("geojson" | "json") => open_geojson_dataset(path),
        Some("gpkg" | "geopackage") => open_geopackage_dataset(path),
        Some("shp") => open_shapefile_dataset(path),
        _ => Err(DataError::UnsupportedFormat {
            path: path.to_path_buf(),
        }),
    }
}

/// Open an uploaded GeoPackage from its bytes.
///
/// `path_or_name` is retained as the dataset path (typically the uploaded
/// filename); it does not need to exist on the local filesystem. The bytes are
/// retained for the dataset lifetime, and layer reads use independent
/// in-memory SQLite connections with SQLite-owned copies of the database.
/// Requires the `geopackage` feature.
///
/// The `bytes` argument accepts owned buffers such as `Vec<u8>` or
/// `Arc<[u8]>`; callers that already store uploads in an `Arc<[u8]>` can share
/// that source buffer directly.
pub fn open_geopackage_from_bytes(
    path_or_name: impl AsRef<Path>,
    bytes: impl Into<Arc<[u8]>>,
) -> Result<Dataset, DataError> {
    #[cfg(feature = "geopackage")]
    {
        open_geopackage_bytes(path_or_name.as_ref(), bytes.into())
    }
    #[cfg(not(feature = "geopackage"))]
    {
        let _ = bytes;
        open_geopackage_bytes(path_or_name.as_ref())
    }
}

#[cfg(feature = "geopackage")]
fn open_geopackage_bytes(path: &Path, bytes: Arc<[u8]>) -> Result<Dataset, DataError> {
    let source = GeoPackageDataset::open_bytes(path, bytes).map_err(DataError::from)?;
    let layers = source.layers().iter().map(LayerInfo::from).collect();
    Ok(Dataset {
        path: source.path().to_path_buf(),
        format: DatasetFormat::GeoPackage,
        layers,
        inner: DatasetInner::GeoPackage(source),
    })
}

#[cfg(not(feature = "geopackage"))]
fn open_geopackage_bytes(path: &Path) -> Result<Dataset, DataError> {
    let _ = path;
    Err(DataError::FormatFeatureDisabled {
        format: DatasetFormat::GeoPackage,
        feature: "geopackage",
    })
}

#[cfg(feature = "geojson")]
fn open_geojson_dataset(path: &Path) -> Result<Dataset, DataError> {
    let input = std::fs::read_to_string(path).map_err(|error| DataError::FileRead {
        path: path.to_path_buf(),
        message: error.to_string(),
    })?;
    let features = parse_geojson(&input).map_err(|error| DataError::Backend {
        format: DatasetFormat::GeoJson,
        message: error.to_string(),
    })?;
    let layer_name = file_stem_layer_name(path);
    let layer = memory_layer_info(
        layer_name,
        DatasetFormat::GeoJson,
        wgs84_crs("GeoJSON default CRS"),
        None,
        false,
        false,
        &features,
        infer_property_fields(&features),
    );
    Ok(memory_dataset(
        path,
        DatasetFormat::GeoJson,
        layer,
        features,
    ))
}

#[cfg(not(feature = "geojson"))]
fn open_geojson_dataset(_path: &Path) -> Result<Dataset, DataError> {
    Err(DataError::FormatFeatureDisabled {
        format: DatasetFormat::GeoJson,
        feature: "geojson",
    })
}

#[cfg(feature = "geopackage")]
fn open_geopackage_dataset(path: &Path) -> Result<Dataset, DataError> {
    let source = GeoPackageDataset::open(path).map_err(DataError::from)?;
    let layers = source.layers().iter().map(LayerInfo::from).collect();
    Ok(Dataset {
        path: source.path().to_path_buf(),
        format: DatasetFormat::GeoPackage,
        layers,
        inner: DatasetInner::GeoPackage(source),
    })
}

#[cfg(not(feature = "geopackage"))]
fn open_geopackage_dataset(_path: &Path) -> Result<Dataset, DataError> {
    Err(DataError::FormatFeatureDisabled {
        format: DatasetFormat::GeoPackage,
        feature: "geopackage",
    })
}

#[cfg(feature = "shapefile")]
fn open_shapefile_dataset(path: &Path) -> Result<Dataset, DataError> {
    if !path.is_file() {
        return Err(DataError::FileRead {
            path: path.to_path_buf(),
            message: "file does not exist".into(),
        });
    }

    let crs = read_shapefile_prj(path)?;
    let fields = read_shapefile_fields(path)?;
    let mut reader = shapefile::Reader::from_path(path).map_err(shapefile_backend_error)?;
    let header = *reader.header();
    let feature_count = reader.shape_count().map_err(shapefile_backend_error)?;
    let mut features = Vec::with_capacity(feature_count);

    for item in reader.iter_shapes_and_records() {
        let (shape, record) = item.map_err(shapefile_backend_error)?;
        features.push(Feature {
            geometry: shape_to_geometry_in_crs(shape, &crs).map_err(shapefile_data_error)?,
            properties: dbase_record_to_properties(record),
        });
    }

    let collection = FeatureCollection { features };
    let source_bounds = header_source_bounds(
        header.bbox.min.x,
        header.bbox.min.y,
        header.bbox.max.x,
        header.bbox.max.y,
    );
    let layer = LayerInfo {
        name: file_stem_layer_name(path),
        identifier: file_stem_layer_name(path),
        format: DatasetFormat::Shapefile,
        geometry_type: shapefile_geometry_type(header.shape_type),
        crs,
        geometry_column: None,
        has_z: matches!(
            header.shape_type,
            shapefile::ShapeType::PointZ
                | shapefile::ShapeType::PolylineZ
                | shapefile::ShapeType::PolygonZ
                | shapefile::ShapeType::MultipointZ
        ),
        has_m: matches!(
            header.shape_type,
            shapefile::ShapeType::PointM
                | shapefile::ShapeType::PolylineM
                | shapefile::ShapeType::PolygonM
                | shapefile::ShapeType::MultipointM
                | shapefile::ShapeType::PointZ
                | shapefile::ShapeType::PolylineZ
                | shapefile::ShapeType::PolygonZ
                | shapefile::ShapeType::MultipointZ
        ),
        feature_count: collection.len(),
        source_bounds,
        fields,
    };

    Ok(memory_dataset(
        path,
        DatasetFormat::Shapefile,
        layer,
        collection,
    ))
}

#[cfg(not(feature = "shapefile"))]
fn open_shapefile_dataset(_path: &Path) -> Result<Dataset, DataError> {
    Err(DataError::FormatFeatureDisabled {
        format: DatasetFormat::Shapefile,
        feature: "shapefile",
    })
}

fn normalized_extension(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
fn file_stem_layer_name(path: &Path) -> String {
    path.file_stem()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .unwrap_or("layer")
        .to_owned()
}

/// A vector dataset opened from a local path or uploaded bytes.
#[derive(Debug, Clone)]
pub struct Dataset {
    path: PathBuf,
    format: DatasetFormat,
    layers: Vec<LayerInfo>,
    #[cfg(any(feature = "geopackage", feature = "geojson", feature = "shapefile"))]
    inner: DatasetInner,
}

impl Dataset {
    /// Return the dataset source path or supplied upload name.
    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Return the source format used by this dataset.
    #[inline]
    pub fn format(&self) -> DatasetFormat {
        self.format
    }

    /// Return discovered vector layers.
    #[inline]
    pub fn layers(&self) -> &[LayerInfo] {
        &self.layers
    }

    /// Find a layer by layer name or identifier.
    pub fn layer(&self, name: &str) -> Option<LayerReader<'_>> {
        self.layers
            .iter()
            .find(|layer| layer.name == name || layer.identifier == name)
            .map(|info| LayerReader {
                dataset: self,
                info,
            })
    }

    /// Read a layer into a single [`FeatureCollection`].
    pub fn read_layer(&self, name: &str) -> Result<FeatureCollection, DataError> {
        self.read_layer_with_options(name, ReadOptions::default())
    }

    /// Read a layer into a single [`FeatureCollection`] with explicit options.
    pub fn read_layer_with_options(
        &self,
        name: &str,
        options: ReadOptions,
    ) -> Result<FeatureCollection, DataError> {
        options.validate()?;
        let layer = self.require_layer(name)?;
        self.read_layer_inner(&layer.name, options.resolve_for_layer(layer)?)
    }

    /// Read every discovered layer, keyed by layer name.
    pub fn read_all_layers(&self) -> Result<HashMap<String, FeatureCollection>, DataError> {
        let mut collections = HashMap::with_capacity(self.layers.len());
        for layer in &self.layers {
            collections.insert(layer.name.clone(), self.read_layer(&layer.name)?);
        }
        Ok(collections)
    }

    fn require_layer(&self, name: &str) -> Result<&LayerInfo, DataError> {
        self.layers
            .iter()
            .find(|layer| layer.name == name || layer.identifier == name)
            .ok_or_else(|| DataError::LayerNotFound(name.to_owned()))
    }

    #[cfg(any(feature = "geopackage", feature = "geojson", feature = "shapefile"))]
    fn read_layer_inner(
        &self,
        name: &str,
        options: ReadOptions,
    ) -> Result<FeatureCollection, DataError> {
        match &self.inner {
            #[cfg(feature = "geopackage")]
            DatasetInner::GeoPackage(dataset) => dataset
                .read_layer_with_options(name, options)
                .map_err(DataError::from),
            #[cfg(any(feature = "geojson", feature = "shapefile"))]
            DatasetInner::Memory(dataset) => dataset.read_layer_with_options(name, options),
        }
    }

    #[cfg(not(any(feature = "geopackage", feature = "geojson", feature = "shapefile")))]
    fn read_layer_inner(
        &self,
        _name: &str,
        _options: ReadOptions,
    ) -> Result<FeatureCollection, DataError> {
        Err(DataError::FormatFeatureDisabled {
            format: self.format,
            feature: self.format.required_feature(),
        })
    }
}

#[cfg(any(feature = "geopackage", feature = "geojson", feature = "shapefile"))]
#[derive(Debug, Clone)]
enum DatasetInner {
    #[cfg(feature = "geopackage")]
    GeoPackage(GeoPackageDataset),
    #[cfg(any(feature = "geojson", feature = "shapefile"))]
    Memory(Box<MemoryDataset>),
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
#[derive(Debug, Clone)]
struct MemoryDataset {
    layer: LayerInfo,
    features: FeatureCollection,
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
impl MemoryDataset {
    fn read_layer_with_options(
        &self,
        name: &str,
        options: ReadOptions,
    ) -> Result<FeatureCollection, DataError> {
        if name != self.layer.name && name != self.layer.identifier {
            return Err(DataError::LayerNotFound(name.to_owned()));
        }

        let filter_bounds = options
            .source_bounds
            .map(|bounds| source_bounds_to_wgs84_filter(bounds, &self.layer.crs))
            .transpose()?;
        let mut skipped = 0_usize;
        let mut output = Vec::new();

        for feature in &self.features.features {
            if let Some(bounds) = filter_bounds.as_ref() {
                if !feature_intersects_bounds(feature, bounds) {
                    continue;
                }
            }
            if skipped < options.offset {
                skipped += 1;
                continue;
            }
            if output.len() == options.limit.unwrap_or(usize::MAX) {
                break;
            }
            output.push(project_memory_feature(
                feature,
                options.property_fields.as_deref(),
            ));
        }

        Ok(FeatureCollection { features: output })
    }
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
fn memory_dataset(
    path: &Path,
    format: DatasetFormat,
    layer: LayerInfo,
    features: FeatureCollection,
) -> Dataset {
    Dataset {
        path: path.to_path_buf(),
        format,
        layers: vec![layer.clone()],
        inner: DatasetInner::Memory(Box::new(MemoryDataset { layer, features })),
    }
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
#[allow(clippy::too_many_arguments)]
fn memory_layer_info(
    name: String,
    format: DatasetFormat,
    crs: CrsInfo,
    source_bounds: Option<SourceBounds>,
    has_z: bool,
    has_m: bool,
    features: &FeatureCollection,
    fields: Vec<PropertyField>,
) -> LayerInfo {
    LayerInfo {
        name: name.clone(),
        identifier: name,
        format,
        geometry_type: infer_geometry_type(features),
        crs,
        geometry_column: None,
        has_z,
        has_m,
        feature_count: features.len(),
        source_bounds: source_bounds.or_else(|| collection_source_bounds(features)),
        fields,
    }
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
fn project_memory_feature(feature: &Feature, property_fields: Option<&[String]>) -> Feature {
    let Some(property_fields) = property_fields else {
        return feature.clone();
    };

    let properties = property_fields
        .iter()
        .filter_map(|field| {
            feature
                .properties
                .get(field)
                .cloned()
                .map(|value| (field.clone(), value))
        })
        .collect();

    Feature {
        geometry: feature.geometry.clone(),
        properties,
    }
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
fn feature_intersects_bounds(feature: &Feature, bounds: &GeoBounds) -> bool {
    geometry_bbox(&feature.geometry).is_some_and(|bbox| bbox.intersects(bounds))
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
fn source_bounds_to_wgs84_filter(
    bounds: SourceBounds,
    crs: &CrsInfo,
) -> Result<GeoBounds, DataError> {
    let corners = [
        (bounds.min_x, bounds.min_y),
        (bounds.min_x, bounds.max_y),
        (bounds.max_x, bounds.min_y),
        (bounds.max_x, bounds.max_y),
    ];
    let mut west = f64::INFINITY;
    let mut south = f64::INFINITY;
    let mut east = f64::NEG_INFINITY;
    let mut north = f64::NEG_INFINITY;

    for (source_x, source_y) in corners {
        let coord = crs
            .source_xy_to_wgs84(source_x, source_y, 0.0)
            .map_err(DataError::from)?;
        west = west.min(coord.lon);
        south = south.min(coord.lat);
        east = east.max(coord.lon);
        north = north.max(coord.lat);
    }

    Ok(GeoBounds::from_coords(west, south, east, north))
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
fn collection_source_bounds(features: &FeatureCollection) -> Option<SourceBounds> {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut found = false;

    for feature in &features.features {
        let Some(bounds) = geometry_bbox(&feature.geometry) else {
            continue;
        };
        min_x = min_x.min(bounds.west());
        min_y = min_y.min(bounds.south());
        max_x = max_x.max(bounds.east());
        max_y = max_y.max(bounds.north());
        found = true;
    }

    found.then(|| SourceBounds::new(min_x, min_y, max_x, max_y))
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
fn infer_geometry_type(features: &FeatureCollection) -> GeometryType {
    let mut geometry_type = None;
    for feature in &features.features {
        let next = geometry_type_from_geometry(&feature.geometry);
        match geometry_type.as_ref() {
            None => geometry_type = Some(next),
            Some(current) if current == &next => {}
            Some(_) => return GeometryType::Other("MIXED".into()),
        }
    }
    geometry_type.unwrap_or_else(|| GeometryType::Other("EMPTY".into()))
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
fn geometry_type_from_geometry(geometry: &Geometry) -> GeometryType {
    match geometry {
        Geometry::Point(_) => GeometryType::Point,
        Geometry::LineString(_) => GeometryType::LineString,
        Geometry::Polygon(_) => GeometryType::Polygon,
        Geometry::MultiPoint(_) => GeometryType::MultiPoint,
        Geometry::MultiLineString(_) => GeometryType::MultiLineString,
        Geometry::MultiPolygon(_) => GeometryType::MultiPolygon,
        Geometry::GeometryCollection(_) => GeometryType::GeometryCollection,
    }
}

#[cfg(feature = "geojson")]
fn infer_property_fields(features: &FeatureCollection) -> Vec<PropertyField> {
    #[derive(Clone, Copy)]
    struct FieldStats {
        property_type: PropertyType,
        seen: usize,
        nullable: bool,
    }

    let mut fields = BTreeMap::<String, FieldStats>::new();
    for feature in &features.features {
        for (name, value) in &feature.properties {
            let value_type = property_type_from_value(value);
            fields
                .entry(name.clone())
                .and_modify(|stats| {
                    stats.property_type = merge_property_type(stats.property_type, value_type);
                    stats.seen += 1;
                    stats.nullable |= value.is_null();
                })
                .or_insert(FieldStats {
                    property_type: value_type,
                    seen: 1,
                    nullable: value.is_null(),
                });
        }
    }

    fields
        .into_iter()
        .map(|(name, stats)| {
            let nullable = stats.nullable || stats.seen < features.len();
            PropertyField::new(
                name,
                stats.property_type,
                stats.property_type.as_str(),
                nullable,
                false,
            )
        })
        .collect()
}

#[cfg(feature = "geojson")]
fn property_type_from_value(value: &PropertyValue) -> PropertyType {
    match value {
        PropertyValue::Null => PropertyType::Other,
        PropertyValue::Bool(_) => PropertyType::Boolean,
        PropertyValue::Number(_) => PropertyType::Real,
        PropertyValue::String(_) => PropertyType::Text,
    }
}

#[cfg(feature = "geojson")]
fn merge_property_type(current: PropertyType, next: PropertyType) -> PropertyType {
    match (current, next) {
        (PropertyType::Other, value) | (value, PropertyType::Other) => value,
        (left, right) if left == right => left,
        _ => PropertyType::Other,
    }
}

#[cfg(feature = "geojson")]
fn wgs84_crs(definition: impl Into<String>) -> CrsInfo {
    CrsInfo::new(4326, "EPSG", 4326, definition)
}

/// Reader for one vector layer inside a dataset.
#[derive(Debug, Clone, Copy)]
pub struct LayerReader<'a> {
    dataset: &'a Dataset,
    info: &'a LayerInfo,
}

impl<'a> LayerReader<'a> {
    /// Return metadata for this layer.
    #[inline]
    pub fn info(&self) -> &'a LayerInfo {
        self.info
    }

    /// Read this layer into a single [`FeatureCollection`].
    pub fn read(&self) -> Result<FeatureCollection, DataError> {
        self.read_with_options(ReadOptions::default())
    }

    /// Read this layer into a single [`FeatureCollection`] with explicit options.
    pub fn read_with_options(&self, options: ReadOptions) -> Result<FeatureCollection, DataError> {
        options.validate()?;
        self.dataset
            .read_layer_inner(&self.info.name, options.resolve_for_layer(self.info)?)
    }

    /// Create a lazy batch iterator for this layer.
    pub fn read_batches(&self, options: ReadOptions) -> Result<FeatureBatchReader, DataError> {
        FeatureBatchReader::new(self.dataset.clone(), self.info.name.clone(), options)
    }
}

/// Iterator that reads feature batches on demand.
#[derive(Debug, Clone)]
pub struct FeatureBatchReader {
    dataset: Dataset,
    layer_name: String,
    options: ReadOptions,
    next_offset: usize,
    emitted: usize,
    finished: bool,
    batch_size: usize,
}

impl FeatureBatchReader {
    fn new(dataset: Dataset, layer_name: String, options: ReadOptions) -> Result<Self, DataError> {
        options.validate()?;
        let options = options.resolve_for_layer(dataset.require_layer(&layer_name)?)?;
        let batch_size = options.effective_batch_size()?;
        Ok(Self {
            dataset,
            layer_name,
            next_offset: options.offset,
            emitted: 0,
            finished: false,
            options,
            batch_size,
        })
    }
}

impl Iterator for FeatureBatchReader {
    type Item = Result<FeatureBatch, DataError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }

        let remaining = self
            .options
            .limit
            .map(|limit| limit.saturating_sub(self.emitted));
        if remaining == Some(0) {
            self.finished = true;
            return None;
        }

        let batch_limit =
            remaining.map_or(self.batch_size, |remaining| remaining.min(self.batch_size));
        let batch_offset = self.next_offset;
        let read_options = ReadOptions {
            limit: Some(batch_limit),
            offset: batch_offset,
            batch_size: self.options.batch_size,
            source_bounds: self.options.source_bounds,
            wgs84_bounds: None,
            property_fields: self.options.property_fields.clone(),
        };

        match self
            .dataset
            .read_layer_inner(&self.layer_name, read_options)
        {
            Ok(features) if features.is_empty() => {
                self.finished = true;
                None
            }
            Ok(features) => {
                let feature_count = features.len();
                self.emitted += feature_count;
                self.next_offset += feature_count;
                if feature_count < batch_limit {
                    self.finished = true;
                }

                Some(Ok(FeatureBatch {
                    layer_name: self.layer_name.clone(),
                    offset: batch_offset,
                    features,
                }))
            }
            Err(error) => {
                self.finished = true;
                Some(Err(error))
            }
        }
    }
}

/// One batch of features read from a dataset layer.
#[derive(Debug, Clone)]
pub struct FeatureBatch {
    /// Layer name for this batch.
    pub layer_name: String,
    /// Source row offset for the first feature in this batch.
    pub offset: usize,
    /// Feature data for this batch.
    pub features: FeatureCollection,
}

impl FeatureBatch {
    /// Number of features in the batch.
    #[inline]
    pub fn len(&self) -> usize {
        self.features.len()
    }

    /// Whether the batch contains no features.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.features.is_empty()
    }
}

/// Source coordinate-space bounds used for spatial reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceBounds {
    /// Minimum source X coordinate.
    pub min_x: f64,
    /// Minimum source Y coordinate.
    pub min_y: f64,
    /// Maximum source X coordinate.
    pub max_x: f64,
    /// Maximum source Y coordinate.
    pub max_y: f64,
}

impl SourceBounds {
    /// Create source coordinate-space bounds from min/max edges.
    pub fn new(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Self {
        Self {
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }

    /// Return the bounds as `[min_x, min_y, max_x, max_y]`.
    pub fn to_array(self) -> [f64; 4] {
        [self.min_x, self.min_y, self.max_x, self.max_y]
    }

    fn validate(self) -> Result<(), DataError> {
        if self.min_x.is_finite()
            && self.min_y.is_finite()
            && self.max_x.is_finite()
            && self.max_y.is_finite()
            && self.min_x <= self.max_x
            && self.min_y <= self.max_y
        {
            Ok(())
        } else {
            Err(DataError::InvalidSourceBounds {
                min_x: self.min_x,
                min_y: self.min_y,
                max_x: self.max_x,
                max_y: self.max_y,
            })
        }
    }
}

impl From<[f64; 4]> for SourceBounds {
    fn from(value: [f64; 4]) -> Self {
        Self::new(value[0], value[1], value[2], value[3])
    }
}

impl From<SourceBounds> for [f64; 4] {
    fn from(value: SourceBounds) -> Self {
        value.to_array()
    }
}

/// Options for reading features from a layer.
#[derive(Debug, Clone, PartialEq)]
pub struct ReadOptions {
    /// Maximum number of features to read. `None` reads until the source ends.
    pub limit: Option<usize>,
    /// Number of source rows to skip before reading.
    pub offset: usize,
    /// Number of features requested per batch when using [`LayerReader::read_batches`].
    pub batch_size: Option<usize>,
    /// Optional source coordinate-space bounds for spatial filtering.
    pub source_bounds: Option<SourceBounds>,
    /// Optional WGS-84 geographic bounds for spatial filtering.
    pub wgs84_bounds: Option<GeoBounds>,
    /// Optional property field allowlist. Geometry is always read.
    pub property_fields: Option<Vec<String>>,
}

impl Default for ReadOptions {
    fn default() -> Self {
        Self {
            limit: None,
            offset: 0,
            batch_size: Some(DEFAULT_FEATURE_BATCH_SIZE),
            source_bounds: None,
            wgs84_bounds: None,
            property_fields: None,
        }
    }
}

impl ReadOptions {
    /// Return options that read at most `limit` features.
    pub fn with_limit(limit: usize) -> Self {
        Self {
            limit: Some(limit),
            ..Self::default()
        }
    }

    /// Return options starting at a source row offset.
    pub fn with_offset(mut self, offset: usize) -> Self {
        self.offset = offset;
        self
    }

    /// Return options with an explicit batch size.
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = Some(batch_size);
        self
    }

    /// Return options with source coordinate-space spatial bounds.
    pub fn with_source_bounds(mut self, source_bounds: impl Into<SourceBounds>) -> Self {
        self.source_bounds = Some(source_bounds.into());
        self.wgs84_bounds = None;
        self
    }

    /// Return options with WGS-84 geographic spatial bounds.
    pub fn with_wgs84_bounds(mut self, bounds: GeoBounds) -> Self {
        self.wgs84_bounds = Some(bounds);
        self.source_bounds = None;
        self
    }

    /// Return options that read only the requested property fields.
    ///
    /// The geometry column is always included. Passing an empty iterator reads
    /// geometry without feature properties.
    pub fn with_property_fields<I, S>(mut self, property_fields: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.property_fields = Some(property_fields.into_iter().map(Into::into).collect());
        self
    }

    fn validate(&self) -> Result<(), DataError> {
        if let Some(source_bounds) = self.source_bounds {
            source_bounds.validate()?;
        }
        if let Some(bounds) = self.wgs84_bounds {
            validate_geo_bounds(bounds)?;
        }
        Ok(())
    }

    fn resolve_for_layer(mut self, layer: &LayerInfo) -> Result<Self, DataError> {
        if let Some(bounds) = self.wgs84_bounds {
            self.source_bounds = Some(source_bounds_from_wgs84(bounds, &layer.crs)?);
            self.wgs84_bounds = None;
        }
        validate_property_fields(&self, layer)?;
        Ok(self)
    }

    fn effective_batch_size(&self) -> Result<usize, DataError> {
        match self.batch_size {
            Some(0) => Err(DataError::InvalidBatchSize(0)),
            Some(batch_size) => Ok(batch_size),
            None => Ok(DEFAULT_FEATURE_BATCH_SIZE),
        }
    }
}

fn validate_property_fields(options: &ReadOptions, layer: &LayerInfo) -> Result<(), DataError> {
    let Some(property_fields) = options.property_fields.as_ref() else {
        return Ok(());
    };

    let available_fields: HashSet<&str> = layer
        .fields
        .iter()
        .map(|field| field.name.as_str())
        .collect();
    let mut requested_fields = HashSet::with_capacity(property_fields.len());
    for field in property_fields {
        if !requested_fields.insert(field.as_str()) {
            return Err(DataError::DuplicatePropertyField {
                field: field.clone(),
            });
        }
        if !available_fields.contains(field.as_str()) {
            return Err(DataError::PropertyFieldNotFound {
                layer: layer.name.clone(),
                field: field.clone(),
            });
        }
    }

    Ok(())
}

fn validate_geo_bounds(bounds: GeoBounds) -> Result<(), DataError> {
    let values = bounds.to_array();
    if values.iter().all(|value| value.is_finite())
        && bounds.south() <= bounds.north()
        && bounds.west() <= bounds.east()
        && (-90.0..=90.0).contains(&bounds.south())
        && (-90.0..=90.0).contains(&bounds.north())
        && (-180.0..=180.0).contains(&bounds.west())
        && (-180.0..=180.0).contains(&bounds.east())
    {
        Ok(())
    } else {
        Err(DataError::InvalidWgs84Bounds {
            west: bounds.west(),
            south: bounds.south(),
            east: bounds.east(),
            north: bounds.north(),
        })
    }
}

fn source_bounds_from_wgs84(bounds: GeoBounds, crs: &CrsInfo) -> Result<SourceBounds, DataError> {
    let corners = [bounds.sw(), bounds.nw(), bounds.se(), bounds.ne()];
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for corner in corners {
        let source = crs.wgs84_to_source_xy(corner).map_err(DataError::from)?;
        min_x = min_x.min(source.position.x);
        min_y = min_y.min(source.position.y);
        max_x = max_x.max(source.position.x);
        max_y = max_y.max(source.position.y);
    }

    let source_bounds = SourceBounds::new(min_x, min_y, max_x, max_y);
    source_bounds.validate()?;
    Ok(source_bounds)
}

#[cfg(feature = "shapefile")]
fn read_shapefile_prj(path: &Path) -> Result<CrsInfo, DataError> {
    let prj_path = path.with_extension("prj");
    if !prj_path.is_file() {
        return Err(DataError::MissingProjection { path: prj_path });
    }

    let definition = std::fs::read_to_string(&prj_path).map_err(|error| DataError::FileRead {
        path: prj_path.clone(),
        message: error.to_string(),
    })?;
    let Some(code) = epsg_code_from_prj(&definition) else {
        return Err(DataError::UnsupportedProjection {
            path: prj_path,
            definition,
        });
    };
    if !is_supported_import_epsg(code) {
        return Err(DataError::UnsupportedProjection {
            path: prj_path,
            definition,
        });
    }

    Ok(CrsInfo::new(code, "EPSG", code, definition))
}

#[cfg(feature = "shapefile")]
fn epsg_code_from_prj(definition: &str) -> Option<i32> {
    let upper = definition.to_ascii_uppercase();
    for marker in ["AUTHORITY[\"EPSG\"", "ID[\"EPSG\"", "EPSG:"] {
        if let Some(code) = code_after_marker(&upper, marker) {
            return Some(code);
        }
    }

    if (upper.contains("WGS_1984") || upper.contains("WGS 84"))
        && (upper.contains("GEOGCS") || upper.contains("GEODCRS"))
    {
        Some(4326)
    } else {
        None
    }
}

#[cfg(feature = "shapefile")]
fn code_after_marker(text: &str, marker: &str) -> Option<i32> {
    let start = text.find(marker)? + marker.len();
    let digits: String = text[start..]
        .chars()
        .skip_while(|character| !character.is_ascii_digit())
        .take_while(|character| character.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

#[cfg(feature = "shapefile")]
fn is_supported_import_epsg(code: i32) -> bool {
    matches!(code, 4326 | 3857 | 32601..=32660 | 32701..=32760)
}

#[cfg(feature = "shapefile")]
fn read_shapefile_fields(path: &Path) -> Result<Vec<PropertyField>, DataError> {
    let dbf_path = path.with_extension("dbf");
    let file = std::fs::File::open(&dbf_path).map_err(|error| DataError::FileRead {
        path: dbf_path.clone(),
        message: error.to_string(),
    })?;
    let reader = shapefile::dbase::Reader::new(std::io::BufReader::new(file))
        .map_err(dbase_backend_error)?;
    Ok(reader
        .fields()
        .iter()
        .map(dbase_field_to_property_field)
        .collect())
}

#[cfg(feature = "shapefile")]
fn dbase_field_to_property_field(field: &shapefile::dbase::FieldInfo) -> PropertyField {
    let property_type = dbase_property_type(field.field_type());
    PropertyField::new(
        field.name().to_owned(),
        property_type,
        dbase_field_type_name(field.field_type()),
        true,
        false,
    )
}

#[cfg(feature = "shapefile")]
fn dbase_property_type(field_type: shapefile::dbase::FieldType) -> PropertyType {
    match field_type {
        shapefile::dbase::FieldType::Character | shapefile::dbase::FieldType::Memo => {
            PropertyType::Text
        }
        shapefile::dbase::FieldType::Logical => PropertyType::Boolean,
        shapefile::dbase::FieldType::Integer => PropertyType::Integer,
        shapefile::dbase::FieldType::Numeric
        | shapefile::dbase::FieldType::Float
        | shapefile::dbase::FieldType::Currency
        | shapefile::dbase::FieldType::Double => PropertyType::Real,
        shapefile::dbase::FieldType::Date => PropertyType::Date,
        shapefile::dbase::FieldType::DateTime => PropertyType::DateTime,
    }
}

#[cfg(feature = "shapefile")]
fn dbase_field_type_name(field_type: shapefile::dbase::FieldType) -> &'static str {
    match field_type {
        shapefile::dbase::FieldType::Character => "CHARACTER",
        shapefile::dbase::FieldType::Date => "DATE",
        shapefile::dbase::FieldType::Float => "FLOAT",
        shapefile::dbase::FieldType::Numeric => "NUMERIC",
        shapefile::dbase::FieldType::Logical => "LOGICAL",
        shapefile::dbase::FieldType::Currency => "CURRENCY",
        shapefile::dbase::FieldType::DateTime => "DATETIME",
        shapefile::dbase::FieldType::Integer => "INTEGER",
        shapefile::dbase::FieldType::Double => "DOUBLE",
        shapefile::dbase::FieldType::Memo => "MEMO",
    }
}

#[cfg(feature = "shapefile")]
fn dbase_record_to_properties(record: shapefile::dbase::Record) -> HashMap<String, PropertyValue> {
    record
        .into_iter()
        .map(|(name, value)| (name, dbase_value_to_property(value)))
        .collect()
}

#[cfg(feature = "shapefile")]
fn dbase_value_to_property(value: shapefile::dbase::FieldValue) -> PropertyValue {
    match value {
        shapefile::dbase::FieldValue::Character(value) => value
            .map(PropertyValue::String)
            .unwrap_or(PropertyValue::Null),
        shapefile::dbase::FieldValue::Numeric(value) => value
            .map(PropertyValue::Number)
            .unwrap_or(PropertyValue::Null),
        shapefile::dbase::FieldValue::Logical(value) => value
            .map(PropertyValue::Bool)
            .unwrap_or(PropertyValue::Null),
        shapefile::dbase::FieldValue::Date(value) => value
            .map(|date| {
                PropertyValue::String(format!(
                    "{:04}-{:02}-{:02}",
                    date.year(),
                    date.month(),
                    date.day()
                ))
            })
            .unwrap_or(PropertyValue::Null),
        shapefile::dbase::FieldValue::Float(value) => value
            .map(|number| PropertyValue::Number(number as f64))
            .unwrap_or(PropertyValue::Null),
        shapefile::dbase::FieldValue::Integer(value) => PropertyValue::Number(value as f64),
        shapefile::dbase::FieldValue::Currency(value)
        | shapefile::dbase::FieldValue::Double(value) => PropertyValue::Number(value),
        shapefile::dbase::FieldValue::DateTime(value) => {
            PropertyValue::String(format!("{value:?}"))
        }
        shapefile::dbase::FieldValue::Memo(value) => PropertyValue::String(value),
    }
}

#[cfg(feature = "shapefile")]
fn header_source_bounds(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Option<SourceBounds> {
    let bounds = SourceBounds::new(min_x, min_y, max_x, max_y);
    bounds.validate().ok()?;
    Some(bounds)
}

#[cfg(feature = "shapefile")]
fn shapefile_geometry_type(shape_type: shapefile::ShapeType) -> GeometryType {
    match shape_type {
        shapefile::ShapeType::NullShape => GeometryType::GeometryCollection,
        shapefile::ShapeType::Point
        | shapefile::ShapeType::PointM
        | shapefile::ShapeType::PointZ => GeometryType::Point,
        shapefile::ShapeType::Polyline
        | shapefile::ShapeType::PolylineM
        | shapefile::ShapeType::PolylineZ => GeometryType::LineString,
        shapefile::ShapeType::Polygon
        | shapefile::ShapeType::PolygonM
        | shapefile::ShapeType::PolygonZ => GeometryType::Polygon,
        shapefile::ShapeType::Multipoint
        | shapefile::ShapeType::MultipointM
        | shapefile::ShapeType::MultipointZ => GeometryType::MultiPoint,
        shapefile::ShapeType::Multipatch => GeometryType::Other("MULTIPATCH".into()),
    }
}

#[cfg(feature = "shapefile")]
fn shapefile_backend_error(error: shapefile::Error) -> DataError {
    DataError::Backend {
        format: DatasetFormat::Shapefile,
        message: error.to_string(),
    }
}

#[cfg(feature = "shapefile")]
fn dbase_backend_error(error: shapefile::dbase::Error) -> DataError {
    DataError::Backend {
        format: DatasetFormat::Shapefile,
        message: error.to_string(),
    }
}

#[cfg(feature = "shapefile")]
fn shapefile_data_error(error: ShapefileError) -> DataError {
    DataError::Backend {
        format: DatasetFormat::Shapefile,
        message: error.to_string(),
    }
}

/// Metadata for one vector layer.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerInfo {
    /// Machine-readable layer name.
    pub name: String,
    /// Human-readable or source-provided identifier.
    pub identifier: String,
    /// Dataset format that produced this layer.
    pub format: DatasetFormat,
    /// Declared geometry type for the layer.
    pub geometry_type: GeometryType,
    /// Source coordinate reference system.
    pub crs: CrsInfo,
    /// Source geometry column name when the format has one.
    pub geometry_column: Option<String>,
    /// Whether the layer stores Z coordinates.
    pub has_z: bool,
    /// Whether the layer stores M coordinates.
    pub has_m: bool,
    /// Feature count reported by the source.
    pub feature_count: usize,
    /// Optional source coordinate-space bounds.
    pub source_bounds: Option<SourceBounds>,
    /// Attribute fields exposed by features from this layer.
    pub fields: Vec<PropertyField>,
}

#[cfg(feature = "geopackage")]
impl From<&GeoPackageLayerInfo> for LayerInfo {
    fn from(layer: &GeoPackageLayerInfo) -> Self {
        Self {
            name: layer.table_name.clone(),
            identifier: layer.identifier.clone(),
            format: DatasetFormat::GeoPackage,
            geometry_type: GeometryType::from(&layer.geometry_type),
            crs: layer.crs.clone(),
            geometry_column: Some(layer.geometry_column.clone()),
            has_z: layer.has_z,
            has_m: layer.has_m,
            feature_count: layer.feature_count,
            source_bounds: layer.source_bounds,
            fields: layer.fields.clone(),
        }
    }
}

/// Metadata for one feature property field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PropertyField {
    /// Field name used in [`Feature`](crate::geometry::Feature) property maps.
    pub name: String,
    /// Format-neutral property type inferred from the source declaration.
    pub property_type: PropertyType,
    /// Source-specific declared type text.
    pub source_type: String,
    /// Whether the source column permits null values.
    pub nullable: bool,
    /// Whether the source marks this field as part of the primary key.
    pub primary_key: bool,
}

impl PropertyField {
    /// Create property field metadata.
    pub fn new(
        name: impl Into<String>,
        property_type: PropertyType,
        source_type: impl Into<String>,
        nullable: bool,
        primary_key: bool,
    ) -> Self {
        Self {
            name: name.into(),
            property_type,
            source_type: source_type.into(),
            nullable,
            primary_key,
        }
    }
}

/// Format-neutral property type metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PropertyType {
    /// Boolean property.
    Boolean,
    /// Integer numeric property.
    Integer,
    /// Floating-point numeric property.
    Real,
    /// Text property.
    Text,
    /// Binary property.
    Blob,
    /// Calendar date property.
    Date,
    /// Calendar date and time property.
    DateTime,
    /// Source type has no Rustial-specific classification.
    Other,
}

impl PropertyType {
    /// Return the canonical property type name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Boolean => "BOOLEAN",
            Self::Integer => "INTEGER",
            Self::Real => "REAL",
            Self::Text => "TEXT",
            Self::Blob => "BLOB",
            Self::Date => "DATE",
            Self::DateTime => "DATETIME",
            Self::Other => "OTHER",
        }
    }
}

/// Supported vector dataset formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DatasetFormat {
    /// GeoJSON feature collection or feature file.
    GeoJson,
    /// OGC GeoPackage.
    GeoPackage,
    /// ESRI Shapefile with DBF attributes and PRJ CRS metadata.
    Shapefile,
}

impl DatasetFormat {
    #[cfg(not(any(feature = "geopackage", feature = "geojson", feature = "shapefile")))]
    fn required_feature(self) -> &'static str {
        match self {
            Self::GeoJson => "geojson",
            Self::GeoPackage => "geopackage",
            Self::Shapefile => "shapefile",
        }
    }
}

/// Format-neutral geometry type metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GeometryType {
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
    /// Source geometry type not represented by a dedicated Rustial variant.
    Other(String),
}

impl GeometryType {
    /// Return the canonical geometry type name.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Point => "POINT",
            Self::LineString => "LINESTRING",
            Self::Polygon => "POLYGON",
            Self::MultiPoint => "MULTIPOINT",
            Self::MultiLineString => "MULTILINESTRING",
            Self::MultiPolygon => "MULTIPOLYGON",
            Self::GeometryCollection => "GEOMETRYCOLLECTION",
            Self::Other(name) => name.as_str(),
        }
    }
}

#[cfg(feature = "geopackage")]
impl From<&GeoPackageGeometryType> for GeometryType {
    fn from(geometry_type: &GeoPackageGeometryType) -> Self {
        match geometry_type {
            GeoPackageGeometryType::Point => Self::Point,
            GeoPackageGeometryType::LineString => Self::LineString,
            GeoPackageGeometryType::Polygon => Self::Polygon,
            GeoPackageGeometryType::MultiPoint => Self::MultiPoint,
            GeoPackageGeometryType::MultiLineString => Self::MultiLineString,
            GeoPackageGeometryType::MultiPolygon => Self::MultiPolygon,
            GeoPackageGeometryType::GeometryCollection => Self::GeometryCollection,
            GeoPackageGeometryType::Other(name) => Self::Other(name.clone()),
        }
    }
}

/// Errors from dataset discovery and feature reads.
#[derive(Debug, Error)]
pub enum DataError {
    /// The file extension does not map to a supported vector dataset format.
    #[error("unsupported vector dataset format for path `{}`", path.display())]
    UnsupportedFormat {
        /// Dataset path.
        path: PathBuf,
    },
    /// The format is known but the required Cargo feature is disabled.
    #[error("dataset format {format:?} requires Cargo feature `{feature}`")]
    FormatFeatureDisabled {
        /// Dataset format.
        format: DatasetFormat,
        /// Required Cargo feature.
        feature: &'static str,
    },
    /// A required local file could not be read.
    #[error("could not read dataset file `{}`: {message}", path.display())]
    FileRead {
        /// File path.
        path: PathBuf,
        /// I/O error message.
        message: String,
    },
    /// A Shapefile import requires a companion `.prj` file.
    #[error("shapefile projection file `{}` is missing", path.display())]
    MissingProjection {
        /// Expected `.prj` path.
        path: PathBuf,
    },
    /// A Shapefile projection was present but is outside Rustial's built-in CRS support.
    #[error("unsupported shapefile projection in `{}`: {definition}", path.display())]
    UnsupportedProjection {
        /// `.prj` path.
        path: PathBuf,
        /// Projection definition text.
        definition: String,
    },
    /// The requested layer was not present.
    #[error("dataset layer not found: {0}")]
    LayerNotFound(String),
    /// The requested row limit or offset cannot be represented by the backend.
    #[error("dataset read window exceeds backend integer range: {0}")]
    ReadWindowTooLarge(usize),
    /// Batch size must be greater than zero.
    #[error("dataset batch size must be greater than zero, got {0}")]
    InvalidBatchSize(usize),
    /// Source bounds must be finite and ordered.
    #[error("dataset source bounds must be finite and ordered, got [{min_x}, {min_y}, {max_x}, {max_y}]")]
    InvalidSourceBounds {
        /// Minimum source X coordinate.
        min_x: f64,
        /// Minimum source Y coordinate.
        min_y: f64,
        /// Maximum source X coordinate.
        max_x: f64,
        /// Maximum source Y coordinate.
        max_y: f64,
    },
    /// WGS-84 bounds must be finite and ordered.
    #[error(
        "dataset WGS-84 bounds must be finite and ordered, got [{west}, {south}, {east}, {north}]"
    )]
    InvalidWgs84Bounds {
        /// Western longitude.
        west: f64,
        /// Southern latitude.
        south: f64,
        /// Eastern longitude.
        east: f64,
        /// Northern latitude.
        north: f64,
    },
    /// The requested WGS-84 bounds could not be transformed to the source CRS.
    #[error("dataset CRS transform error: {0}")]
    CrsTransform(String),
    /// A requested property field was not present in the layer schema.
    #[error("dataset layer `{layer}` has no property field `{field}`")]
    PropertyFieldNotFound {
        /// Layer name.
        layer: String,
        /// Requested property field name.
        field: String,
    },
    /// A requested property field was listed more than once.
    #[error("dataset property field `{field}` was requested more than once")]
    DuplicatePropertyField {
        /// Duplicated property field name.
        field: String,
    },
    /// The backend returned a format-specific error.
    #[error("{format:?} dataset error: {message}")]
    Backend {
        /// Dataset format.
        format: DatasetFormat,
        /// Backend error message.
        message: String,
    },
}

impl From<CrsTransformError> for DataError {
    fn from(error: CrsTransformError) -> Self {
        Self::CrsTransform(error.to_string())
    }
}

#[cfg(feature = "geopackage")]
impl From<GeoPackageError> for DataError {
    fn from(error: GeoPackageError) -> Self {
        match error {
            GeoPackageError::LayerNotFound(layer) => Self::LayerNotFound(layer),
            GeoPackageError::LimitTooLarge(limit) => Self::ReadWindowTooLarge(limit),
            GeoPackageError::OffsetTooLarge(offset) => Self::ReadWindowTooLarge(offset),
            other => Self::Backend {
                format: DatasetFormat::GeoPackage,
                message: other.to_string(),
            },
        }
    }
}

#[cfg(test)]
#[cfg(feature = "geojson")]
mod geojson_dataset_tests {
    use super::*;
    use crate::geometry::Geometry;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(extension: &str) -> PathBuf {
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "rustial_geojson_dataset_{}_{}.{}",
            std::process::id(),
            suffix,
            extension
        ))
    }

    #[test]
    fn open_dataset_reads_geojson_file_with_schema_and_options() {
        let path = temp_path("geojson");
        std::fs::write(
            &path,
            r#"{
                "type": "FeatureCollection",
                "features": [
                    {"type":"Feature","geometry":{"type":"Point","coordinates":[17.0,51.0]},"properties":{"name":"alpha","value":1}},
                    {"type":"Feature","geometry":{"type":"Point","coordinates":[18.0,52.0]},"properties":{"name":"beta","flag":true}}
                ]
            }"#,
        )
        .unwrap();

        let dataset = open_dataset(&path).unwrap();
        assert_eq!(dataset.format(), DatasetFormat::GeoJson);
        assert_eq!(dataset.layers().len(), 1);
        let layer = dataset.layers().first().unwrap();
        assert_eq!(layer.geometry_type, GeometryType::Point);
        assert_eq!(layer.crs.epsg_code(), Some(4326));
        assert_eq!(layer.feature_count, 2);
        assert!(layer.fields.iter().any(|field| field.name == "name"));
        assert!(layer
            .fields
            .iter()
            .any(|field| field.name == "value" && field.nullable));

        let projected = dataset
            .read_layer_with_options(
                &layer.name,
                ReadOptions::with_limit(1).with_property_fields(["name"]),
            )
            .unwrap();
        assert_eq!(projected.len(), 1);
        assert!(projected.features[0].property("name").is_some());
        assert!(projected.features[0].property("value").is_none());

        let filtered = dataset
            .layer(&layer.name)
            .unwrap()
            .read_with_options(
                ReadOptions::default()
                    .with_wgs84_bounds(GeoBounds::from_coords(16.5, 50.5, 17.5, 51.5)),
            )
            .unwrap();
        assert_eq!(filtered.len(), 1);
        match &filtered.features[0].geometry {
            Geometry::Point(point) => assert!((point.coord.lon - 17.0).abs() < 1e-6),
            geometry => panic!("expected Point, got {}", geometry.type_name()),
        }

        std::fs::remove_file(path).unwrap();
    }
}

#[cfg(test)]
#[cfg(feature = "shapefile")]
mod shapefile_dataset_tests {
    use super::*;
    use crate::geometry::Geometry;
    use std::convert::TryFrom;
    use std::time::{SystemTime, UNIX_EPOCH};

    const WGS84_PRJ: &str = r#"GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["Degree",0.0174532925199433]]"#;

    fn temp_path(extension: &str) -> PathBuf {
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "rustial_shapefile_dataset_{}_{}.{}",
            std::process::id(),
            suffix,
            extension
        ))
    }

    fn remove_shapefile(path: &Path) {
        for extension in ["shp", "shx", "dbf", "prj"] {
            let file = path.with_extension(extension);
            if file.exists() {
                std::fs::remove_file(file).unwrap();
            }
        }
    }

    fn write_point_shapefile(path: &Path) {
        let table = shapefile::dbase::TableWriterBuilder::new()
            .add_character_field(shapefile::dbase::FieldName::try_from("NAME").unwrap(), 32)
            .add_numeric_field(
                shapefile::dbase::FieldName::try_from("VALUE").unwrap(),
                18,
                2,
            );
        let mut writer = shapefile::Writer::from_path(path, table).unwrap();

        let mut first = shapefile::dbase::Record::default();
        first.insert(
            "NAME".to_owned(),
            shapefile::dbase::FieldValue::Character(Some("alpha".into())),
        );
        first.insert(
            "VALUE".to_owned(),
            shapefile::dbase::FieldValue::Numeric(Some(12.5)),
        );
        writer
            .write_shape_and_record(&shapefile::Point::new(17.0, 51.0), &first)
            .unwrap();

        let mut second = shapefile::dbase::Record::default();
        second.insert(
            "NAME".to_owned(),
            shapefile::dbase::FieldValue::Character(Some("beta".into())),
        );
        second.insert(
            "VALUE".to_owned(),
            shapefile::dbase::FieldValue::Numeric(Some(25.0)),
        );
        writer
            .write_shape_and_record(&shapefile::Point::new(18.0, 52.0), &second)
            .unwrap();
        drop(writer);

        std::fs::write(path.with_extension("prj"), WGS84_PRJ).unwrap();
    }

    #[test]
    fn open_dataset_reads_shapefile_with_dbf_schema_and_prj() {
        let path = temp_path("shp");
        write_point_shapefile(&path);

        let dataset = open_dataset(&path).unwrap();
        assert_eq!(dataset.format(), DatasetFormat::Shapefile);
        let layer = dataset
            .layer(path.file_stem().unwrap().to_str().unwrap())
            .unwrap();
        assert_eq!(layer.info().geometry_type, GeometryType::Point);
        assert_eq!(layer.info().crs.epsg_code(), Some(4326));
        assert_eq!(layer.info().feature_count, 2);
        assert!(layer.info().fields.iter().any(|field| field.name == "NAME"));
        assert!(layer
            .info()
            .fields
            .iter()
            .any(|field| field.name == "VALUE"));
        assert_eq!(
            layer.info().source_bounds,
            Some(SourceBounds::new(17.0, 51.0, 18.0, 52.0))
        );

        let projected = layer
            .read_with_options(ReadOptions::with_limit(1).with_property_fields(["NAME"]))
            .unwrap();
        assert_eq!(projected.len(), 1);
        assert_eq!(
            projected.features[0]
                .property("NAME")
                .and_then(|value| value.as_str()),
            Some("alpha")
        );
        assert!(projected.features[0].property("VALUE").is_none());

        let filtered = layer
            .read_with_options(
                ReadOptions::default()
                    .with_source_bounds(SourceBounds::new(16.5, 50.5, 17.5, 51.5)),
            )
            .unwrap();
        assert_eq!(filtered.len(), 1);
        match &filtered.features[0].geometry {
            Geometry::Point(point) => assert!((point.coord.lat - 51.0).abs() < 1e-6),
            geometry => panic!("expected Point, got {}", geometry.type_name()),
        }

        remove_shapefile(&path);
    }

    #[test]
    fn open_dataset_rejects_shapefile_without_prj() {
        let path = temp_path("shp");
        std::fs::write(&path, []).unwrap();

        let error = open_dataset(&path).unwrap_err();
        assert!(matches!(error, DataError::MissingProjection { .. }));

        remove_shapefile(&path);
    }
}

#[cfg(test)]
#[cfg(feature = "geopackage")]
mod tests {
    use super::*;
    use crate::geometry::Geometry;

    fn asset_path(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("../../assets/{name}"))
    }

    #[test]
    fn open_dataset_discovers_geopackage_layers() {
        let dataset = open_dataset(asset_path("ped_edges_v2_EPSG32637.gpkg")).unwrap();
        assert_eq!(dataset.format(), DatasetFormat::GeoPackage);
        assert_eq!(dataset.layers().len(), 1);

        let layer = dataset.layer("ped_edges.gpkg").unwrap();
        assert_eq!(layer.info().geometry_type, GeometryType::MultiLineString);
        assert_eq!(layer.info().feature_count, 4773);
        assert_eq!(layer.info().crs.epsg_code(), Some(32637));
        assert!(layer
            .info()
            .fields
            .iter()
            .any(|field| field.name == "width_m"));
        assert_eq!(
            layer.info().source_bounds,
            Some(SourceBounds::new(
                0.0,
                0.0,
                1.0,
                1.0
            ))
        );
    }

    #[test]
    fn opens_uploaded_geopackage_bytes_and_reads_layer() {
        let bytes = std::fs::read(asset_path("ped_nodes_v1_EPSG32637.gpkg")).unwrap();
        let dataset =
            open_geopackage_from_bytes("uploads/ped_nodes_v1_EPSG32637.gpkg", bytes).unwrap();

        assert_eq!(
            dataset.path(),
            Path::new("uploads/ped_nodes_v1_EPSG32637.gpkg")
        );
        assert_eq!(dataset.format(), DatasetFormat::GeoPackage);
        assert_eq!(dataset.layers().len(), 1);
        assert_eq!(dataset.layers()[0].name, "ped_nodes");

        let collection = dataset.read_layer("ped_nodes").unwrap();
        assert_eq!(collection.len(), 716);
        assert!(collection.features[0].property("NAME").is_some());
        match &collection.features[0].geometry {
            Geometry::Point(point) => {
                assert!(point.coord.lat > 0.0 && point.coord.lat < 84.0);
                assert!(point.coord.lon > 36.0 && point.coord.lon < 42.0);
            }
            geometry => panic!("expected Point, got {}", geometry.type_name()),
        }
    }

    #[test]
    fn uploaded_geopackage_bytes_return_error_for_invalid_database() {
        let result = open_geopackage_from_bytes("invalid.gpkg", b"not a database".to_vec());
        assert!(result.is_err());
    }

    #[test]
    fn read_layer_through_unified_api() {
        let dataset = open_dataset(asset_path("ped_nodes_v1_EPSG32637.gpkg")).unwrap();
        let collection = dataset.read_layer("ped_nodes").unwrap();
        assert_eq!(collection.len(), 716);

        let feature = collection.features.first().unwrap();
        assert!(feature.property("NAME").is_some());
        let fields = &dataset.layer("ped_nodes").unwrap().info().fields;
        assert!(fields.iter().any(|field| field.name == "fid"));
        assert!(fields.iter().any(|field| field.name == "NAME"));
        assert!(fields.iter().all(|field| field.name != "geom"));
        match &feature.geometry {
            Geometry::Point(point) => {
                assert!(point.coord.lat > 0.0 && point.coord.lat < 84.0);
                assert!(point.coord.lon > 36.0 && point.coord.lon < 42.0);
            }
            geometry => panic!("expected Point, got {}", geometry.type_name()),
        }
    }

    #[test]
    fn read_layer_with_property_fields_projects_attributes() {
        let dataset = open_dataset(asset_path("ped_nodes_v1_EPSG32637.gpkg")).unwrap();
        let collection = dataset
            .read_layer_with_options(
                "ped_nodes",
                ReadOptions::with_limit(1).with_property_fields(["NAME"]),
            )
            .unwrap();

        let feature = collection.features.first().unwrap();
        assert!(feature.property("NAME").is_some());
        assert!(feature.property("fid").is_none());
        match &feature.geometry {
            Geometry::Point(point) => assert!(point.coord.lat.is_finite()),
            geometry => panic!("expected Point, got {}", geometry.type_name()),
        }
    }

    #[test]
    fn read_layer_batches_are_lazy_and_ordered() {
        let dataset = open_dataset(asset_path("ped_edges_v2_EPSG32637.gpkg")).unwrap();
        let layer = dataset.layer("ped_edges.gpkg").unwrap();
        let options = ReadOptions::with_limit(5).with_batch_size(2);
        let batches: Vec<FeatureBatch> = layer
            .read_batches(options)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        assert_eq!(batches.len(), 3);
        assert_eq!(batches[0].offset, 0);
        assert_eq!(batches[0].len(), 2);
        assert_eq!(batches[1].offset, 2);
        assert_eq!(batches[1].len(), 2);
        assert_eq!(batches[2].offset, 4);
        assert_eq!(batches[2].len(), 1);
    }

    #[test]
    fn read_layer_batches_preserve_property_projection() {
        let dataset = open_dataset(asset_path("ped_nodes_v1_EPSG32637.gpkg")).unwrap();
        let layer = dataset.layer("ped_nodes").unwrap();
        let options = ReadOptions::with_limit(2)
            .with_batch_size(1)
            .with_property_fields(["NAME"]);
        let batches: Vec<FeatureBatch> = layer
            .read_batches(options)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        assert_eq!(batches.len(), 2);
        for batch in batches {
            let feature = batch.features.features.first().unwrap();
            assert!(feature.property("NAME").is_some());
            assert!(feature.property("fid").is_none());
        }
    }

    #[test]
    fn read_layer_with_source_bounds_spatially_filters() {
        let dataset = open_dataset(asset_path("ped_nodes_v1_EPSG32637.gpkg")).unwrap();
        let layer = dataset.layer("ped_nodes").unwrap();
        let collection =
            layer
                .read_with_options(ReadOptions::default().with_source_bounds(SourceBounds::new(
                    0.0, 0.0, 1.0, 1.0,
                )))
                .unwrap();

        assert!(!collection.is_empty());
        assert!(collection.len() < layer.info().feature_count);
    }

    #[test]
    fn read_layer_with_wgs84_bounds_spatially_filters() {
        let dataset = open_dataset(asset_path("ped_nodes_v1_EPSG32637.gpkg")).unwrap();
        let layer = dataset.layer("ped_nodes").unwrap();
        let source_bounds = SourceBounds::new(0.0, 0.0, 1.0, 1.0);
        let wgs84_bounds = wgs84_bounds_for_source_bounds(&layer.info().crs, source_bounds);
        let collection = layer
            .read_with_options(ReadOptions::default().with_wgs84_bounds(wgs84_bounds))
            .unwrap();

        assert!(!collection.is_empty());
        assert!(collection.len() < layer.info().feature_count);
    }

    #[test]
    fn read_layer_batches_accept_source_bounds() {
        let dataset = open_dataset(asset_path("ped_edges_v2_EPSG32637.gpkg")).unwrap();
        let layer = dataset.layer("ped_edges.gpkg").unwrap();
        let options = ReadOptions::with_limit(5)
            .with_batch_size(2)
            .with_source_bounds(layer.info().source_bounds.unwrap());
        let batches: Vec<FeatureBatch> = layer
            .read_batches(options)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        assert_eq!(batches.len(), 3);
        assert_eq!(batches[0].len(), 2);
        assert_eq!(batches[1].len(), 2);
        assert_eq!(batches[2].len(), 1);
    }

    #[test]
    fn read_layer_rejects_invalid_source_bounds() {
        let dataset = open_dataset(asset_path("ped_nodes_v1_EPSG32637.gpkg")).unwrap();
        let error = dataset
            .read_layer_with_options(
                "ped_nodes",
                ReadOptions::default().with_source_bounds(SourceBounds::new(1.0, 0.0, 0.0, 1.0)),
            )
            .unwrap_err();

        assert!(matches!(error, DataError::InvalidSourceBounds { .. }));
    }

    #[test]
    fn read_layer_rejects_invalid_wgs84_bounds() {
        let dataset = open_dataset(asset_path("ped_nodes_v1_EPSG32637.gpkg")).unwrap();
        let error = dataset
            .read_layer_with_options(
                "ped_nodes",
                ReadOptions::default()
                    .with_wgs84_bounds(GeoBounds::from_coords(1.0, 0.0, 0.0, 1.0)),
            )
            .unwrap_err();

        assert!(matches!(error, DataError::InvalidWgs84Bounds { .. }));
    }

    #[test]
    fn read_layer_rejects_unknown_property_field() {
        let dataset = open_dataset(asset_path("ped_nodes_v1_EPSG32637.gpkg")).unwrap();
        let error = dataset
            .read_layer_with_options(
                "ped_nodes",
                ReadOptions::default().with_property_fields(["missing_field"]),
            )
            .unwrap_err();

        assert!(matches!(
            error,
            DataError::PropertyFieldNotFound { field, .. } if field == "missing_field"
        ));
    }

    #[test]
    fn read_layer_rejects_duplicate_property_fields() {
        let dataset = open_dataset(asset_path("ped_nodes_v1_EPSG32637.gpkg")).unwrap();
        let error = dataset
            .read_layer_with_options(
                "ped_nodes",
                ReadOptions::default().with_property_fields(["NAME", "NAME"]),
            )
            .unwrap_err();

        assert!(matches!(
            error,
            DataError::DuplicatePropertyField { field } if field == "NAME"
        ));
    }

    fn wgs84_bounds_for_source_bounds(crs: &CrsInfo, bounds: SourceBounds) -> GeoBounds {
        let corners = [
            (bounds.min_x, bounds.min_y),
            (bounds.min_x, bounds.max_y),
            (bounds.max_x, bounds.min_y),
            (bounds.max_x, bounds.max_y),
        ];
        let mut west = f64::INFINITY;
        let mut south = f64::INFINITY;
        let mut east = f64::NEG_INFINITY;
        let mut north = f64::NEG_INFINITY;

        for (source_x, source_y) in corners {
            let coord = crs.source_xy_to_wgs84(source_x, source_y, 0.0).unwrap();
            west = west.min(coord.lon);
            south = south.min(coord.lat);
            east = east.max(coord.lon);
            north = north.max(coord.lat);
        }

        GeoBounds::from_coords(west, south, east, north)
    }

    #[test]
    fn read_all_layers_uses_layer_names() {
        let dataset = open_dataset(asset_path("ped_nodes_v1_EPSG32637.gpkg")).unwrap();
        let collections = dataset.read_all_layers().unwrap();
        assert_eq!(collections["ped_nodes"].len(), 716);
    }

    #[test]
    fn offset_read_starts_after_skipped_rows() {
        let dataset = open_dataset(asset_path("ped_nodes_v1_EPSG32637.gpkg")).unwrap();
        let first = dataset
            .read_layer_with_options("ped_nodes", ReadOptions::with_limit(1))
            .unwrap();
        let second = dataset
            .read_layer_with_options("ped_nodes", ReadOptions::with_limit(1).with_offset(1))
            .unwrap();

        assert_ne!(
            first.features[0].property("fid"),
            second.features[0].property("fid")
        );
    }
}
