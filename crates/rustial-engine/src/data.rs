//! Unified vector dataset ingestion API.
//!
//! This module is the public entry point for local vector data sources. It
//! exposes format-neutral dataset, layer, read, and batch types while keeping
//! individual file format implementations behind feature flags.
//!
//! GeoJSON FeatureCollections are parsed one feature at a time; the complete
//! feature data remains available for attribute-table reads. For map display,
//! [`LayerReader::read_for_view`] returns spatially indexed, zoom-simplified
//! copies with source row identities and zoom-dependent point clusters.

use crate::crs::{CrsInfo, CrsTransformError};
#[cfg(any(feature = "geojson", feature = "shapefile"))]
use crate::geometry::geometry_ops::geometry_bbox;
#[cfg(any(feature = "geojson", feature = "shapefile"))]
use crate::geometry::simplify::simplify_geometry_for_view;
#[cfg(any(feature = "geojson", feature = "shapefile"))]
use crate::geometry::Geometry;
#[cfg(any(feature = "geojson", feature = "shapefile"))]
use crate::geometry::PropertyValue;
use crate::geometry::{Feature, FeatureCollection};
use crate::GeoBounds;
#[cfg(feature = "geojson")]
use std::collections::BTreeMap;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use thiserror::Error;

#[cfg(any(feature = "geojson", feature = "shapefile"))]
mod spatial_index;
#[cfg(any(feature = "geojson", feature = "shapefile"))]
use spatial_index::{PointIndex, PointViewItem, SpatialIndex};

#[cfg(feature = "geojson")]
use crate::formats::geojson::parse_geojson_document;

#[cfg(feature = "geopackage")]
use crate::formats::geopackage::{
    GeoPackageDataset, GeoPackageError, GeoPackageGeometryType, GeoPackageLayerInfo,
};

#[cfg(feature = "shapefile")]
use crate::formats::shapefile_parser::{shape_to_geometry_with_transform, ShapefileError};

#[cfg(feature = "shapefile")]
mod shapefile_dataset;
#[cfg(feature = "shapefile")]
pub use shapefile_dataset::{open_shapefile_from_parts, ShapefileParts};

/// Default number of features requested by a batched layer reader.
pub const DEFAULT_FEATURE_BATCH_SIZE: usize = 4096;

/// Format-neutral import configuration.
#[derive(Debug, Clone)]
pub struct OpenOptions {
    /// Explicit source CRS, overriding file metadata. For GeoPackages it applies
    /// to every layer while preserving the original geometry SRS identifier.
    pub source_crs: Option<CrsInfo>,
    /// DBF encoding label, overriding `.cpg` and the DBF code-page mark.
    /// Examples: `windows-1250`, `1250`, `UTF-8`.
    pub dbf_encoding: Option<String>,
    /// Maximum combined decompressed Shapefile component bytes in a ZIP.
    /// Defaults to 256 MiB; exceeding it returns an import error.
    pub max_archive_uncompressed_bytes: u64,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            source_crs: None,
            dbf_encoding: None,
            max_archive_uncompressed_bytes: 256 * 1024 * 1024,
        }
    }
}

/// Open a vector dataset from a local file path.
///
/// Supported formats are selected by Cargo features. With the `geopackage`
/// feature enabled, `.gpkg` and `.geopackage` files are opened as GeoPackage
/// datasets.
pub fn open_dataset(path: impl AsRef<Path>) -> Result<Dataset, DataError> {
    open_dataset_with_options(path, OpenOptions::default())
}

/// Open a dataset with explicit source CRS and DBF encoding options.
pub fn open_dataset_with_options(
    path: impl AsRef<Path>,
    options: OpenOptions,
) -> Result<Dataset, DataError> {
    let path = path.as_ref();
    match normalized_extension(path).as_deref() {
        Some("geojson" | "json") => open_geojson_dataset(path, &options),
        Some("gpkg" | "geopackage") => open_geopackage_dataset(path, &options),
        Some("shp") => open_shapefile_dataset(path, &options),
        Some("zip") => {
            #[cfg(feature = "shapefile")]
            {
                open_shapefile_zip(path, read_dataset_file(path)?, &options)
            }
            #[cfg(not(feature = "shapefile"))]
            {
                open_shapefile_dataset(path, &options)
            }
        }
        _ => Err(DataError::UnsupportedFormat {
            path: path.to_path_buf(),
        }),
    }
}

/// Open GeoJSON, GeoPackage, a zipped Shapefile, or raw `.shp` upload bytes.
///
/// The name selects the format and need not exist. Raw `.shp` bytes require a
/// source CRS in the options variant; use `open_shapefile_from_parts` (with
/// the `shapefile` feature) for DBF/PRJ/CPG companion buffers.
pub fn open_dataset_from_bytes(
    path_or_name: impl AsRef<Path>,
    bytes: impl Into<Arc<[u8]>>,
) -> Result<Dataset, DataError> {
    open_dataset_from_bytes_with_options(path_or_name, bytes, OpenOptions::default())
}

/// Open upload bytes with explicit import options, without temporary files.
pub fn open_dataset_from_bytes_with_options(
    path_or_name: impl AsRef<Path>,
    bytes: impl Into<Arc<[u8]>>,
    options: OpenOptions,
) -> Result<Dataset, DataError> {
    let path = path_or_name.as_ref();
    let bytes = bytes.into();
    match normalized_extension(path).as_deref() {
        Some("geojson" | "json") => open_geojson_bytes(path, &bytes, &options),
        Some("gpkg" | "geopackage") => {
            #[cfg(feature = "geopackage")]
            {
                open_geopackage_bytes(path, bytes, &options)
            }
            #[cfg(not(feature = "geopackage"))]
            {
                open_geopackage_bytes(path)
            }
        }
        Some("zip") => open_shapefile_zip(path, bytes, &options),
        Some("shp") => {
            #[cfg(feature = "shapefile")]
            {
                open_shapefile_from_parts(path, ShapefileParts::new(bytes), options)
            }
            #[cfg(not(feature = "shapefile"))]
            {
                open_shapefile_dataset(path, &options)
            }
        }
        _ => Err(DataError::UnsupportedFormat {
            path: path.to_path_buf(),
        }),
    }
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
fn read_dataset_file(path: &Path) -> Result<Arc<[u8]>, DataError> {
    std::fs::read(path)
        .map(Arc::from)
        .map_err(|error| DataError::FileRead {
            path: path.to_path_buf(),
            message: error.to_string(),
        })
}

fn open_shapefile_zip(
    path: &Path,
    bytes: Arc<[u8]>,
    options: &OpenOptions,
) -> Result<Dataset, DataError> {
    #[cfg(feature = "shapefile")]
    {
        shapefile_dataset::open_zip(path, bytes, options)
    }
    #[cfg(not(feature = "shapefile"))]
    {
        let _ = bytes;
        open_shapefile_dataset(path, options)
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
        open_geopackage_bytes(path_or_name.as_ref(), bytes.into(), &OpenOptions::default())
    }
    #[cfg(not(feature = "geopackage"))]
    {
        let _ = bytes;
        open_geopackage_bytes(path_or_name.as_ref())
    }
}

#[cfg(feature = "geopackage")]
fn open_geopackage_bytes(
    path: &Path,
    bytes: Arc<[u8]>,
    options: &OpenOptions,
) -> Result<Dataset, DataError> {
    let mut source = GeoPackageDataset::open_bytes(path, bytes).map_err(DataError::from)?;
    if let Some(crs) = &options.source_crs {
        source.override_crs(crs)?;
    }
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
fn open_geojson_dataset(path: &Path, options: &OpenOptions) -> Result<Dataset, DataError> {
    open_geojson_bytes(path, &read_dataset_file(path)?, options)
}

#[cfg(feature = "geojson")]
fn open_geojson_bytes(
    path: &Path,
    bytes: &[u8],
    options: &OpenOptions,
) -> Result<Dataset, DataError> {
    let input = std::str::from_utf8(bytes).map_err(|error| DataError::Backend {
        format: DatasetFormat::GeoJson,
        message: error.to_string(),
    })?;
    let parsed = parse_geojson_document(input, options.source_crs.as_ref()).map_err(|error| {
        DataError::Backend {
            format: DatasetFormat::GeoJson,
            message: error.to_string(),
        }
    })?;
    let layer_name = file_stem_layer_name(path);
    let source_bounds: Vec<_> = parsed
        .feature_source_bounds
        .into_iter()
        .map(|bounds| bounds.map(SourceBounds::from))
        .collect();
    let layer = LayerInfo {
        name: layer_name.clone(),
        identifier: layer_name,
        format: DatasetFormat::GeoJson,
        crs: parsed.crs,
        geometry_type: infer_geometry_type(&parsed.features),
        geometry_column: None,
        has_z: false,
        has_m: false,
        feature_count: parsed.features.len(),
        source_bounds: source_bounds.iter().flatten().copied().reduce(|a, b| {
            SourceBounds::new(
                a.min_x.min(b.min_x),
                a.min_y.min(b.min_y),
                a.max_x.max(b.max_x),
                a.max_y.max(b.max_y),
            )
        }),
        imported_wgs84_bounds: collection_bounds(&parsed.features),
        fields: infer_property_fields(&parsed.features),
    };
    Ok(memory_dataset(
        path,
        DatasetFormat::GeoJson,
        MemoryDataset::new(layer, parsed.features, source_bounds),
    ))
}

#[cfg(not(feature = "geojson"))]
fn open_geojson_dataset(_path: &Path, _options: &OpenOptions) -> Result<Dataset, DataError> {
    Err(DataError::FormatFeatureDisabled {
        format: DatasetFormat::GeoJson,
        feature: "geojson",
    })
}

#[cfg(not(feature = "geojson"))]
fn open_geojson_bytes(
    path: &Path,
    _bytes: &[u8],
    options: &OpenOptions,
) -> Result<Dataset, DataError> {
    open_geojson_dataset(path, options)
}

#[cfg(feature = "geopackage")]
fn open_geopackage_dataset(path: &Path, options: &OpenOptions) -> Result<Dataset, DataError> {
    let mut source = GeoPackageDataset::open(path).map_err(DataError::from)?;
    if let Some(crs) = &options.source_crs {
        source.override_crs(crs)?;
    }
    let layers = source.layers().iter().map(LayerInfo::from).collect();
    Ok(Dataset {
        path: source.path().to_path_buf(),
        format: DatasetFormat::GeoPackage,
        layers,
        inner: DatasetInner::GeoPackage(source),
    })
}

#[cfg(not(feature = "geopackage"))]
fn open_geopackage_dataset(_path: &Path, _options: &OpenOptions) -> Result<Dataset, DataError> {
    Err(DataError::FormatFeatureDisabled {
        format: DatasetFormat::GeoPackage,
        feature: "geopackage",
    })
}

#[cfg(feature = "shapefile")]
fn open_shapefile_dataset(path: &Path, options: &OpenOptions) -> Result<Dataset, DataError> {
    shapefile_dataset::open_path(path, options)
}

#[cfg(not(feature = "shapefile"))]
fn open_shapefile_dataset(_path: &Path, _options: &OpenOptions) -> Result<Dataset, DataError> {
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
            DatasetInner::Memory(datasets) => datasets
                .iter()
                .find(|dataset| dataset.layer.name == name || dataset.layer.identifier == name)
                .ok_or_else(|| DataError::LayerNotFound(name.to_owned()))?
                .read_layer_with_options(name, options),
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
    Memory(Arc<Vec<MemoryDataset>>),
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
#[derive(Debug, Clone)]
struct MemoryDataset {
    layer: LayerInfo,
    features: FeatureCollection,
    source_bounds: Vec<Option<SourceBounds>>,
    wgs84_bounds: Vec<Option<SourceBounds>>,
    spatial_index: SpatialIndex,
    point_index: PointIndex,
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
impl MemoryDataset {
    fn new(
        layer: LayerInfo,
        features: FeatureCollection,
        source_bounds: Vec<Option<SourceBounds>>,
    ) -> Self {
        debug_assert_eq!(features.len(), source_bounds.len());
        let wgs84_bounds: Vec<_> = features
            .iter()
            .map(|feature| {
                geometry_bbox(&feature.geometry).map(|bounds| {
                    let (west, east) = if geometry_crosses_antimeridian(&feature.geometry) {
                        (-180.0, 180.0)
                    } else {
                        (bounds.west(), bounds.east())
                    };
                    SourceBounds::new(west, bounds.south(), east, bounds.north())
                })
            })
            .collect();
        let nonpoint_features: Vec<_> = features
            .iter()
            .map(|feature| !matches!(feature.geometry, Geometry::Point(_)))
            .collect();
        let spatial_index = SpatialIndex::new_filtered(&wgs84_bounds, &nonpoint_features);
        let point_index = PointIndex::new(&features);
        Self {
            layer,
            features,
            source_bounds,
            wgs84_bounds,
            spatial_index,
            point_index,
        }
    }

    fn read_layer_with_options(
        &self,
        name: &str,
        options: ReadOptions,
    ) -> Result<FeatureCollection, DataError> {
        if name != self.layer.name && name != self.layer.identifier {
            return Err(DataError::LayerNotFound(name.to_owned()));
        }

        let mut skipped = 0_usize;
        let mut output = Vec::new();

        let candidate_indices = if let Some(bounds) = options.wgs84_bounds {
            self.wgs84_candidates(bounds)
        } else {
            (0..self.features.len()).collect()
        };
        for index in candidate_indices {
            if output.len() == options.limit.unwrap_or(usize::MAX) {
                break;
            }
            let feature = &self.features.features[index];
            let source_bounds = self.source_bounds[index];
            if let Some(bounds) = options.wgs84_bounds {
                if !self.wgs84_bounds[index]
                    .is_some_and(|other| geographic_bounds_intersect(other, bounds))
                {
                    continue;
                }
            } else if let Some(bounds) = options.source_bounds {
                if !source_bounds.is_some_and(|other| other.intersects(bounds)) {
                    continue;
                }
            }
            if skipped < options.offset {
                skipped += 1;
                continue;
            }
            output.push(project_memory_feature(
                feature,
                options.property_fields.as_deref(),
            ));
        }

        Ok(FeatureCollection { features: output })
    }

    fn wgs84_candidates(&self, bounds: GeoBounds) -> Vec<usize> {
        let mut candidates = Vec::new();
        if bounds.west() <= bounds.east() {
            self.query_wgs84_range(
                bounds.west(),
                bounds.south(),
                bounds.east(),
                bounds.north(),
                &mut candidates,
            );
        } else {
            self.query_wgs84_range(
                bounds.west(),
                bounds.south(),
                180.0,
                bounds.north(),
                &mut candidates,
            );
            self.query_wgs84_range(
                -180.0,
                bounds.south(),
                bounds.east(),
                bounds.north(),
                &mut candidates,
            );
        }
        candidates.sort_unstable();
        candidates.dedup();
        candidates
    }

    fn query_wgs84_range(
        &self,
        west: f64,
        south: f64,
        east: f64,
        north: f64,
        output: &mut Vec<usize>,
    ) {
        self.spatial_index
            .query(SourceBounds::new(west, south, east, north), output);
        self.point_index
            .query_records(GeoBounds::from_coords(west, south, east, north), output);
    }

    fn nonpoint_candidates(&self, bounds: GeoBounds) -> Vec<usize> {
        let mut candidates = Vec::new();
        if bounds.west() <= bounds.east() {
            self.spatial_index.query(
                SourceBounds::new(bounds.west(), bounds.south(), bounds.east(), bounds.north()),
                &mut candidates,
            );
        } else {
            self.spatial_index.query(
                SourceBounds::new(bounds.west(), bounds.south(), 180.0, bounds.north()),
                &mut candidates,
            );
            self.spatial_index.query(
                SourceBounds::new(-180.0, bounds.south(), bounds.east(), bounds.north()),
                &mut candidates,
            );
        }
        candidates.sort_unstable();
        candidates.dedup();
        candidates
    }

    fn read_for_view(&self, options: ViewReadOptions) -> Result<Vec<ViewportFeature>, DataError> {
        let mut output = Vec::new();
        for index in self.nonpoint_candidates(options.bounds) {
            let Some(feature_bounds) = self.wgs84_bounds[index] else {
                continue;
            };
            if !geographic_bounds_intersect(feature_bounds, options.bounds) {
                continue;
            }
            let mut feature = self.features.features[index].clone();
            simplify_geometry_for_view(
                &mut feature.geometry,
                options.zoom,
                options.tile_size,
                options.tolerance_pixels,
            );
            output.push(ViewportFeature {
                source: ViewportFeatureSource::Record {
                    record_index: index,
                },
                feature,
            });
        }
        for item in self.point_index.query_view(
            options.bounds,
            options.zoom,
            options.tile_size,
            options.point_cluster_radius_pixels,
        ) {
            match item {
                PointViewItem::Record(index) => output.push(ViewportFeature {
                    source: ViewportFeatureSource::Record {
                        record_index: index,
                    },
                    feature: self.features.features[index].clone(),
                }),
                PointViewItem::Cluster(cluster) => {
                    let mut properties = HashMap::with_capacity(2);
                    properties.insert("cluster".into(), PropertyValue::Bool(true));
                    properties.insert(
                        "point_count".into(),
                        PropertyValue::Number(cluster.point_count as f64),
                    );
                    output.push(ViewportFeature {
                        source: ViewportFeatureSource::PointCluster {
                            point_count: cluster.point_count,
                            bounds: cluster.bounds,
                        },
                        feature: Feature {
                            geometry: Geometry::Point(crate::geometry::Point {
                                coord: cluster.center,
                            }),
                            properties,
                        },
                    });
                }
            }
        }
        Ok(output)
    }
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
fn geographic_bounds_intersect(feature: SourceBounds, query: GeoBounds) -> bool {
    let vertical = feature.min_y <= query.north() && feature.max_y >= query.south();
    let horizontal = if query.west() <= query.east() {
        feature.min_x <= query.east() && feature.max_x >= query.west()
    } else {
        feature.min_x <= 180.0 && feature.max_x >= query.west()
            || feature.min_x <= query.east() && feature.max_x >= -180.0
    };
    horizontal && vertical
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
fn geometry_crosses_antimeridian(geometry: &Geometry) -> bool {
    fn line_crosses(coords: &[crate::GeoCoord]) -> bool {
        coords
            .windows(2)
            .any(|pair| (pair[1].lon - pair[0].lon).abs() > 180.0)
    }

    match geometry {
        Geometry::Point(_) | Geometry::MultiPoint(_) => false,
        Geometry::LineString(line) => line_crosses(&line.coords),
        Geometry::Polygon(polygon) => {
            line_crosses(&polygon.exterior)
                || polygon.interiors.iter().any(|ring| line_crosses(ring))
        }
        Geometry::MultiLineString(lines) => {
            lines.lines.iter().any(|line| line_crosses(&line.coords))
        }
        Geometry::MultiPolygon(polygons) => polygons.polygons.iter().any(|polygon| {
            line_crosses(&polygon.exterior)
                || polygon.interiors.iter().any(|ring| line_crosses(ring))
        }),
        Geometry::GeometryCollection(geometries) => {
            geometries.iter().any(geometry_crosses_antimeridian)
        }
    }
}

#[cfg(any(feature = "geojson", feature = "shapefile"))]
fn memory_dataset(path: &Path, format: DatasetFormat, dataset: MemoryDataset) -> Dataset {
    Dataset {
        path: path.to_path_buf(),
        format,
        layers: vec![dataset.layer.clone()],
        inner: DatasetInner::Memory(Arc::new(vec![dataset])),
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
fn collection_bounds(features: &FeatureCollection) -> Option<GeoBounds> {
    features
        .iter()
        .filter_map(|feature| geometry_bbox(&feature.geometry))
        .reduce(|a, b| {
            GeoBounds::from_coords(
                a.west().min(b.west()),
                a.south().min(b.south()),
                a.east().max(b.east()),
                a.north().max(b.north()),
            )
        })
}

fn source_bounds_to_wgs84_bounds(
    bounds: SourceBounds,
    crs: &CrsInfo,
) -> Result<GeoBounds, DataError> {
    bounds.validate()?;
    let transform = crs.transform()?;
    let mut west = f64::INFINITY;
    let mut south = f64::INFINITY;
    let mut east = f64::NEG_INFINITY;
    let mut north = f64::NEG_INFINITY;

    for (source_x, source_y) in bounds_edge_coordinates(bounds) {
        let coord = transform
            .source_xy_to_wgs84(source_x, source_y, 0.0)
            .map_err(DataError::from)?;
        west = west.min(coord.lon);
        south = south.min(coord.lat);
        east = east.max(coord.lon);
        north = north.max(coord.lat);
    }

    Ok(GeoBounds::from_coords(west, south, east, north))
}

fn bounds_edge_coordinates(bounds: SourceBounds) -> impl Iterator<Item = (f64, f64)> {
    (0..=32).flat_map(move |step| {
        let t = f64::from(step) / 32.0;
        let x = bounds.min_x + (bounds.max_x - bounds.min_x) * t;
        let y = bounds.min_y + (bounds.max_y - bounds.min_y) * t;
        [
            (x, bounds.min_y),
            (x, bounds.max_y),
            (bounds.min_x, y),
            (bounds.max_x, y),
        ]
    })
}

#[cfg(feature = "geojson")]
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

#[cfg(feature = "geojson")]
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

    /// Read features whose geographic bounds overlap a view, simplify their
    /// display geometries, and cluster dense points at the requested zoom.
    ///
    /// Every feature remains available through [`read`](Self::read) and
    /// [`read_batches`](Self::read_batches). Display copies preserve exact row
    /// indices for individual features; clusters include point counts and
    /// geographic bounds for zooming into represented records.
    ///
    /// Currently available for in-memory GeoJSON and Shapefile datasets.
    /// GeoPackage already supports indexed spatial reads through
    /// [`read_with_options`](Self::read_with_options).
    pub fn read_for_view(
        &self,
        options: ViewReadOptions,
    ) -> Result<Vec<ViewportFeature>, DataError> {
        options.validate()?;
        #[cfg(any(feature = "geopackage", feature = "geojson", feature = "shapefile"))]
        {
            match &self.dataset.inner {
                #[cfg(any(feature = "geojson", feature = "shapefile"))]
                DatasetInner::Memory(datasets) => datasets
                    .iter()
                    .find(|dataset| {
                        dataset.layer.name == self.info.name
                            || dataset.layer.identifier == self.info.identifier
                    })
                    .ok_or_else(|| DataError::LayerNotFound(self.info.name.clone()))?
                    .read_for_view(options),
                #[cfg(feature = "geopackage")]
                DatasetInner::GeoPackage(_) => Err(DataError::ViewReadUnsupported {
                    format: self.info.format,
                }),
            }
        }
        #[cfg(not(any(feature = "geopackage", feature = "geojson", feature = "shapefile")))]
        {
            Err(DataError::ViewReadUnsupported {
                format: self.info.format,
            })
        }
    }
}

/// Geographic view and display-detail settings for [`LayerReader::read_for_view`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewReadOptions {
    /// Visible geographic bounds. `west > east` represents an
    /// antimeridian-crossing view.
    pub bounds: GeoBounds,
    /// Web Mercator zoom, including fractional zoom values.
    pub zoom: f64,
    /// Logical map tile width in pixels (normally 512).
    pub tile_size: f64,
    /// Maximum display deviation, in logical screen pixels.
    pub tolerance_pixels: f64,
    /// Radius for aggregating nearby points into a display cluster, in
    /// logical screen pixels. Set to zero to disable point clustering.
    pub point_cluster_radius_pixels: f64,
}

impl ViewReadOptions {
    /// Create view options with a 512-pixel tile and 0.75-pixel tolerance.
    pub fn new(bounds: GeoBounds, zoom: f64) -> Self {
        Self {
            bounds,
            zoom,
            tile_size: 512.0,
            tolerance_pixels: 0.75,
            point_cluster_radius_pixels: 40.0,
        }
    }

    /// Set the logical tile width and screen-space simplification tolerance.
    pub fn with_detail(mut self, tile_size: f64, tolerance_pixels: f64) -> Self {
        self.tile_size = tile_size;
        self.tolerance_pixels = tolerance_pixels;
        self
    }

    /// Set point-cluster radius in logical screen pixels. Zero disables
    /// clustering while retaining viewport filtering.
    pub fn with_point_cluster_radius_pixels(mut self, radius: f64) -> Self {
        self.point_cluster_radius_pixels = radius;
        self
    }

    fn validate(self) -> Result<(), DataError> {
        let bounds = self.bounds;
        let coordinates = bounds.to_array();
        if !coordinates.iter().all(|coordinate| coordinate.is_finite())
            || bounds.south() > bounds.north()
            || !(-90.0..=90.0).contains(&bounds.south())
            || !(-90.0..=90.0).contains(&bounds.north())
            || !(-180.0..=180.0).contains(&bounds.west())
            || !(-180.0..=180.0).contains(&bounds.east())
        {
            return Err(DataError::InvalidViewOptions(
                "bounds must be finite and within WGS-84 coordinate limits",
            ));
        }
        if !self.zoom.is_finite() || !(0.0..=30.0).contains(&self.zoom) {
            return Err(DataError::InvalidViewOptions(
                "zoom must be finite and between 0 and 30",
            ));
        }
        if !self.tile_size.is_finite() || self.tile_size <= 0.0 {
            return Err(DataError::InvalidViewOptions(
                "tile size must be finite and greater than zero",
            ));
        }
        if !self.tolerance_pixels.is_finite() || self.tolerance_pixels < 0.0 {
            return Err(DataError::InvalidViewOptions(
                "pixel tolerance must be finite and non-negative",
            ));
        }
        if !self.point_cluster_radius_pixels.is_finite() || self.point_cluster_radius_pixels < 0.0 {
            return Err(DataError::InvalidViewOptions(
                "point-cluster radius must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// The source identity for a display-ready feature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ViewportFeatureSource {
    /// An exact source row.
    Record {
        /// Zero-based row index in the original dataset layer.
        record_index: usize,
    },
    /// A synthetic point representing multiple source point records.
    PointCluster {
        /// Number of source points represented.
        point_count: usize,
        /// Geographic bounds of the source points represented.
        bounds: GeoBounds,
    },
}

/// One display-ready feature and its source identity.
#[derive(Debug, Clone)]
pub struct ViewportFeature {
    /// Original row identity or aggregate cluster extent.
    pub source: ViewportFeatureSource,
    /// A display copy; point clusters are synthetic features.
    pub feature: Feature,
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
            wgs84_bounds: self.options.wgs84_bounds,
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
    #[cfg(any(feature = "geojson", feature = "shapefile"))]
    fn intersects(self, other: Self) -> bool {
        self.min_x <= other.max_x
            && self.max_x >= other.min_x
            && self.min_y <= other.max_y
            && self.max_y >= other.min_y
    }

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
        if layer.format == DatasetFormat::GeoPackage {
            if let Some(bounds) = self.wgs84_bounds.take() {
                self.source_bounds = Some(source_bounds_from_wgs84(bounds, &layer.crs)?);
            }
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
    let transform = crs.transform()?;
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    let geographic_bounds =
        SourceBounds::new(bounds.west(), bounds.south(), bounds.east(), bounds.north());
    for (lon, lat) in bounds_edge_coordinates(geographic_bounds) {
        let source = transform
            .wgs84_to_source_xy(
                crate::GeoCoord::try_new(lat, lon, 0.0)
                    .map_err(|error| DataError::CrsTransform(error.to_string()))?,
            )
            .map_err(DataError::from)?;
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
    imported_wgs84_bounds: Option<GeoBounds>,
    /// Attribute fields exposed by features from this layer.
    pub fields: Vec<PropertyField>,
}

impl LayerInfo {
    /// Return the WGS84 extent without rereading features.
    ///
    /// GeoJSON and Shapefile use the imported WGS84 geometries. GeoPackage
    /// estimates the envelope from samples along the source metadata box;
    /// do not use that estimate to exclude a layer.
    pub fn wgs84_bounds(&self) -> Result<Option<GeoBounds>, DataError> {
        if self.format != DatasetFormat::GeoPackage {
            return Ok(self.imported_wgs84_bounds);
        }
        self.source_bounds
            .map(|bounds| source_bounds_to_wgs84_bounds(bounds, &self.crs))
            .transpose()
    }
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
            imported_wgs84_bounds: None,
            fields: layer.fields.clone(),
        }
    }
}

/// Metadata for one feature property field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PropertyField {
    /// Field name used in [`Feature`] property maps.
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
    /// A supplied CPG/DBF encoding label is not supported.
    #[error("unsupported DBF encoding: {0}")]
    UnsupportedEncoding(String),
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
    /// The dataset format does not expose a stable row identity for view reads.
    #[error("view reads are not supported for {format:?} datasets")]
    ViewReadUnsupported {
        /// Dataset format.
        format: DatasetFormat,
    },
    /// View parameters are outside the supported numeric range.
    #[error("invalid dataset view options: {0}")]
    InvalidViewOptions(&'static str),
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

    #[test]
    fn uploaded_geojson_preserves_source_crs_and_wgs84_extent() {
        let bytes = br#"{"type":"Feature","crs":{"type":"name","properties":{"name":"EPSG:3035"}},"geometry":{"type":"Point","coordinates":[4321000,3210000]},"properties":{"name":"site"}}"#.to_vec();
        let dataset = open_dataset_from_bytes("site.geojson", bytes).unwrap();
        let layer = &dataset.layers()[0];
        assert_eq!(layer.crs.epsg_code(), Some(3035));
        assert_eq!(
            layer.source_bounds,
            Some(SourceBounds::new(
                4321000.0, 3210000.0, 4321000.0, 3210000.0
            ))
        );
        let extent = layer.wgs84_bounds().unwrap().unwrap();
        assert!((extent.west() - 10.0).abs() < 1e-8);
        assert!((extent.south() - 52.0).abs() < 1e-8);
        let features = dataset.read_layer("site").unwrap();
        assert_eq!(
            features.features[0]
                .property("name")
                .and_then(PropertyValue::as_str),
            Some("site")
        );
        assert!(open_dataset_from_bytes("invalid.geojson", vec![0xff]).is_err());
        let projected = br#"{"type":"Point","coordinates":[700000,6600000]}"#.to_vec();
        assert!(open_dataset_from_bytes("projected.json", projected.clone()).is_err());
        let options = OpenOptions {
            source_crs: Some(CrsInfo::from_epsg(2154).unwrap()),
            ..Default::default()
        };
        assert!(open_dataset_from_bytes_with_options("projected.json", projected, options).is_ok());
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
        for extension in ["shp", "shx", "dbf", "prj", "cpg"] {
            let file = path.with_extension(extension);
            if file.exists() {
                std::fs::remove_file(file).unwrap();
            }
        }
    }

    fn write_point_shapefile(path: &Path) {
        let table = shapefile::dbase::TableWriterBuilder::new()
            .add_character_field(shapefile::dbase::FieldName::try_from("name").unwrap(), 32)
            .add_numeric_field(
                shapefile::dbase::FieldName::try_from("VALUE").unwrap(),
                18,
                2,
            );
        let mut writer = shapefile::Writer::from_path(path, table).unwrap();

        let mut first = shapefile::dbase::Record::default();
        first.insert(
            "name".to_owned(),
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
            "name".to_owned(),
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
        assert_eq!(layer.info().crs.epsg_code(), None);
        assert_eq!(layer.info().crs.definition, WGS84_PRJ);
        assert_eq!(layer.info().feature_count, 2);
        assert!(layer.info().fields.iter().any(|field| field.name == "name"));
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
            .read_with_options(ReadOptions::with_limit(1).with_property_fields(["name"]))
            .unwrap();
        assert_eq!(projected.len(), 1);
        assert_eq!(
            projected.features[0]
                .property("name")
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

    fn uploaded_parts(path: &Path) -> ShapefileParts {
        ShapefileParts {
            shp: std::fs::read(path).unwrap().into(),
            shx: None,
            dbf: Some(std::fs::read(path.with_extension("dbf")).unwrap().into()),
            prj: None,
            cpg: None,
        }
    }

    #[test]
    fn uploaded_parts_and_raw_shapes_accept_explicit_crs_without_prj_or_shx() {
        let path = temp_path("shp");
        write_point_shapefile(&path);
        let parts = uploaded_parts(&path);
        assert!(matches!(
            open_shapefile_from_parts("site.shp", parts.clone(), OpenOptions::default()),
            Err(DataError::MissingProjection { .. })
        ));
        let options = OpenOptions {
            source_crs: Some(CrsInfo::from_epsg(4326).unwrap()),
            ..Default::default()
        };
        let dataset =
            open_shapefile_from_parts("site.shp", parts.clone(), options.clone()).unwrap();
        assert_eq!(dataset.read_layer("site").unwrap().len(), 2);
        assert_eq!(
            dataset.read_layer("site").unwrap().features[0]
                .property("name")
                .and_then(PropertyValue::as_str),
            Some("alpha")
        );
        let raw = open_dataset_from_bytes_with_options("geometry.shp", parts.shp, options).unwrap();
        assert!(raw.read_layer("geometry").unwrap().features[0]
            .properties
            .is_empty());
        remove_shapefile(&path);
    }

    #[test]
    fn projected_wkt_without_epsg_and_metadata_extent_are_wgs84() {
        let path = temp_path("shp");
        let table = shapefile::dbase::TableWriterBuilder::new();
        let mut writer = shapefile::Writer::from_path(&path, table).unwrap();
        writer
            .write_shape_and_record(
                &shapefile::Point::new(700_000.0, 6_600_000.0),
                &shapefile::dbase::Record::default(),
            )
            .unwrap();
        drop(writer);
        let mut parts = uploaded_parts(&path);
        parts.prj = Some(
            crs_definitions::EPSG_2154
                .wkt
                .replace(",AUTHORITY[\"EPSG\",\"2154\"]", ""),
        );
        let dataset =
            open_shapefile_from_parts("lambert.shp", parts, OpenOptions::default()).unwrap();
        assert_eq!(dataset.layers()[0].crs.epsg_code(), None);
        let bounds = dataset.layers()[0].wgs84_bounds().unwrap().unwrap();
        assert!((bounds.west() - 3.0).abs() < 1e-8);
        assert!((bounds.south() - 46.5).abs() < 1e-8);
        let Geometry::Point(point) = &dataset.read_layer("lambert").unwrap().features[0].geometry
        else {
            panic!("point expected")
        };
        assert!((point.coord.lat - 46.5).abs() < 1e-8);
        let exact_source = SourceBounds::new(700_000.0, 6_600_000.0, 700_000.0, 6_600_000.0);
        assert_eq!(
            dataset
                .read_layer_with_options(
                    "lambert",
                    ReadOptions::default().with_source_bounds(exact_source)
                )
                .unwrap()
                .len(),
            1
        );
        remove_shapefile(&path);
    }

    #[test]
    fn cpg_cp1250_and_encoding_override_decode_polish_attributes() {
        let path = temp_path("shp");
        let table = shapefile::dbase::TableWriterBuilder::with_encoding(yore::code_pages::CP1250)
            .add_character_field(shapefile::dbase::FieldName::try_from("name").unwrap(), 32);
        let mut writer = shapefile::Writer::from_path(&path, table).unwrap();
        let mut record = shapefile::dbase::Record::default();
        record.insert(
            "name".into(),
            shapefile::dbase::FieldValue::Character(Some("Łódź".into())),
        );
        writer
            .write_shape_and_record(&shapefile::Point::new(17.0, 51.0), &record)
            .unwrap();
        drop(writer);
        std::fs::write(path.with_extension("prj"), WGS84_PRJ).unwrap();
        std::fs::write(path.with_extension("cpg"), "1250").unwrap();
        let mut bytes = std::fs::read(path.with_extension("dbf")).unwrap();
        bytes[29] = 0xf0;
        std::fs::write(path.with_extension("dbf"), &bytes).unwrap();
        let dataset = open_dataset(&path).unwrap();
        let name = dataset.layers()[0].name.clone();
        assert_eq!(
            dataset.read_layer(&name).unwrap().features[0]
                .property("name")
                .and_then(PropertyValue::as_str),
            Some("Łódź")
        );
        bytes[29] = 0xff;
        std::fs::write(path.with_extension("dbf"), &bytes).unwrap();
        let dataset = open_dataset(&path).unwrap();
        assert_eq!(
            dataset.read_layer(&name).unwrap().features[0]
                .property("name")
                .and_then(PropertyValue::as_str),
            Some("Łódź")
        );
        let mut parts = uploaded_parts(&path);
        parts.prj = Some(WGS84_PRJ.into());
        parts.cpg = Some("UTF-8".into());
        assert!(
            open_shapefile_from_parts("encoded.shp", parts.clone(), OpenOptions::default())
                .is_err()
        );
        let options = OpenOptions {
            dbf_encoding: Some("windows-1250".into()),
            ..Default::default()
        };
        let dataset = open_shapefile_from_parts("encoded.shp", parts.clone(), options).unwrap();
        assert_eq!(
            dataset.read_layer("encoded").unwrap().features[0]
                .property("name")
                .and_then(PropertyValue::as_str),
            Some("Łódź")
        );
        parts.cpg = Some("not-an-encoding".into());
        assert!(matches!(
            open_shapefile_from_parts("encoded.shp", parts, OpenOptions::default()),
            Err(DataError::UnsupportedEncoding(_))
        ));
        remove_shapefile(&path);
    }

    #[test]
    fn zipped_shapefiles_open_multiple_layers_from_bytes_with_budget() {
        use std::io::{Cursor, Write};
        let path = temp_path("shp");
        write_point_shapefile(&path);
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for layer in ["first", "second"] {
            for extension in ["shp", "dbf", "prj"] {
                zip.start_file(
                    format!("nested/{layer}.{}", extension.to_ascii_uppercase()),
                    zip::write::SimpleFileOptions::default(),
                )
                .unwrap();
                zip.write_all(&std::fs::read(path.with_extension(extension)).unwrap())
                    .unwrap();
            }
        }
        let bytes = zip.finish().unwrap().into_inner();
        let dataset = open_dataset_from_bytes("upload.zip", bytes.clone()).unwrap();
        assert_eq!(dataset.layers().len(), 2);
        assert_eq!(dataset.read_layer("first").unwrap().len(), 2);
        assert_eq!(dataset.read_layer("second").unwrap().len(), 2);
        let options = OpenOptions {
            max_archive_uncompressed_bytes: 1,
            ..Default::default()
        };
        assert!(open_dataset_from_bytes_with_options("upload.zip", bytes, options).is_err());
        assert!(open_dataset_from_bytes("invalid.zip", vec![0; 10]).is_err());
        remove_shapefile(&path);
    }
}

#[cfg(test)]
#[cfg(feature = "geojson")]
mod memory_filter_tests {
    use super::*;
    use crate::geometry::Geometry;

    #[test]
    fn projected_source_filter_keeps_features_inside_the_source_window() {
        let geojson = br#"{
            "type":"FeatureCollection",
            "crs":{"type":"name","properties":{"name":"EPSG:3413"}},
            "features":[
                {"type":"Feature","properties":{},"geometry":{"type":"Point","coordinates":[1000,0]}},
                {"type":"Feature","properties":{},"geometry":{"type":"MultiPoint",
                    "coordinates":[[-150000,-150000],[150000,150000]]}}
            ]
        }"#;
        let dataset = open_dataset_from_bytes("polar.geojson", geojson.as_slice()).unwrap();
        let layer = &dataset.layers()[0].name;
        let source_window = SourceBounds::new(-100_000.0, -100_000.0, 100_000.0, 100_000.0);

        assert_eq!(dataset.read_layer(layer).unwrap().len(), 2);
        assert_eq!(
            dataset
                .read_layer_with_options(
                    layer,
                    ReadOptions::default().with_source_bounds(source_window)
                )
                .unwrap()
                .len(),
            2
        );
        let boundary = SourceBounds::new(1000.0, 0.0, 1000.0, 0.0);
        assert!(matches!(
            &dataset
                .read_layer_with_options(layer, ReadOptions::default().with_source_bounds(boundary))
                .unwrap()
                .features[0]
                .geometry,
            Geometry::Point(_)
        ));
        let extent = dataset.layers()[0].wgs84_bounds().unwrap().unwrap();
        assert!(extent.north() > 89.99);
        let wgs84 = GeoBounds::from_coords(-180.0, 89.98, 180.0, 90.0);
        assert_eq!(
            dataset
                .read_layer_with_options(layer, ReadOptions::default().with_wgs84_bounds(wgs84))
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn view_read_uses_spatial_index_and_simplifies_only_display_copies() {
        let geojson = br#"{
            "type":"FeatureCollection",
            "features":[
                {"type":"Feature","properties":{"name":"line"},"geometry":{"type":"LineString",
                    "coordinates":[[0,0],[1,1],[2,0],[3,1],[4,0]]}},
                {"type":"Feature","properties":{"name":"visible"},"geometry":{"type":"Point",
                    "coordinates":[2,0]}},
                {"type":"Feature","properties":{"name":"outside"},"geometry":{"type":"Point",
                    "coordinates":[20,0]}}
            ]
        }"#;
        let dataset = open_dataset_from_bytes("view.geojson", geojson.as_slice()).unwrap();
        let reader = dataset.layer("view").unwrap();
        let full = reader.read().unwrap();
        let view = reader
            .read_for_view(
                ViewReadOptions::new(GeoBounds::from_coords(-5.0, -5.0, 5.0, 5.0), 0.0)
                    .with_detail(512.0, 4.0),
            )
            .unwrap();

        assert_eq!(full.len(), 3);
        assert_eq!(
            view.iter()
                .filter_map(|feature| match feature.source {
                    ViewportFeatureSource::Record { record_index } => Some(record_index),
                    ViewportFeatureSource::PointCluster { .. } => None,
                })
                .collect::<Vec<_>>(),
            [0, 1]
        );
        let Geometry::LineString(line) = &view[0].feature.geometry else {
            panic!("expected simplified line")
        };
        assert_eq!(line.coords.len(), 2);
        let Geometry::LineString(original_line) = &full.features[0].geometry else {
            panic!("expected original line")
        };
        assert_eq!(original_line.coords.len(), 5);
        assert_eq!(
            view[1]
                .feature
                .property("name")
                .and_then(PropertyValue::as_str),
            Some("visible")
        );
    }

    #[test]
    fn view_read_handles_antimeridian_and_rejects_invalid_zoom() {
        let geojson = br#"{
            "type":"FeatureCollection",
            "features":[
                {"type":"Feature","properties":{},"geometry":{"type":"Point","coordinates":[179,0]}},
                {"type":"Feature","properties":{},"geometry":{"type":"Point","coordinates":[-179,0]}},
                {"type":"Feature","properties":{},"geometry":{"type":"Point","coordinates":[0,0]}}
            ]
        }"#;
        let dataset = open_dataset_from_bytes("wrapped.geojson", geojson.as_slice()).unwrap();
        let reader = dataset.layer("wrapped").unwrap();
        let view = reader
            .read_for_view(ViewReadOptions::new(
                GeoBounds::from_coords(170.0, -10.0, -170.0, 10.0),
                2.0,
            ))
            .unwrap();
        assert_eq!(
            view.iter()
                .filter_map(|feature| match feature.source {
                    ViewportFeatureSource::Record { record_index } => Some(record_index),
                    ViewportFeatureSource::PointCluster { .. } => None,
                })
                .collect::<Vec<_>>(),
            [0, 1]
        );

        assert!(matches!(
            reader.read_for_view(ViewReadOptions::new(
                GeoBounds::from_coords(-10.0, -10.0, 10.0, 10.0),
                31.0
            )),
            Err(DataError::InvalidViewOptions(_))
        ));
    }

    #[test]
    fn view_index_keeps_geometries_crossing_the_antimeridian() {
        let geojson = br#"{
            "type":"FeatureCollection",
            "features":[
                {"type":"Feature","properties":{},"geometry":{"type":"LineString",
                    "coordinates":[[179,0],[-179,0]]}}
            ]
        }"#;
        let dataset = open_dataset_from_bytes("crossing.geojson", geojson.as_slice()).unwrap();
        let view = dataset
            .layer("crossing")
            .unwrap()
            .read_for_view(ViewReadOptions::new(
                GeoBounds::from_coords(179.5, -1.0, -179.5, 1.0),
                5.0,
            ))
            .unwrap();
        assert_eq!(view.len(), 1);
        assert_eq!(
            view[0].source,
            ViewportFeatureSource::Record { record_index: 0 }
        );
    }

    #[test]
    fn view_read_aggregates_dense_points_but_keeps_all_table_rows() {
        let features = (0..256)
            .map(|index| {
                format!(
                    r#"{{"type":"Feature","properties":{{"row":{index}}},"geometry":{{"type":"Point","coordinates":[{},{}]}}}}"#,
                    (index % 16) as f64 * 0.0001,
                    (index / 16) as f64 * 0.0001
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let geojson = format!(r#"{{"type":"FeatureCollection","features":[{features}]}}"#);
        let dataset = open_dataset_from_bytes("points.geojson", geojson.into_bytes()).unwrap();
        let reader = dataset.layer("points").unwrap();
        let view = reader
            .read_for_view(ViewReadOptions::new(
                GeoBounds::from_coords(-1.0, -1.0, 1.0, 1.0),
                0.0,
            ))
            .unwrap();
        assert_eq!(view.len(), 1);
        assert!(matches!(
            view[0].source,
            ViewportFeatureSource::PointCluster {
                point_count: 256,
                ..
            }
        ));
        assert_eq!(
            view[0]
                .feature
                .property("point_count")
                .and_then(PropertyValue::as_f64),
            Some(256.0)
        );
        assert_eq!(reader.read().unwrap().len(), 256);
    }

    #[test]
    fn batches_preserve_wgs84_view_filters() {
        let geojson = br#"{
            "type":"FeatureCollection",
            "features":[
                {"type":"Feature","properties":{"name":"first"},"geometry":{"type":"Point","coordinates":[0,0]}},
                {"type":"Feature","properties":{"name":"outside"},"geometry":{"type":"Point","coordinates":[30,0]}},
                {"type":"Feature","properties":{"name":"last"},"geometry":{"type":"Point","coordinates":[1,0]}}
            ]
        }"#;
        let dataset = open_dataset_from_bytes("batches.geojson", geojson.as_slice()).unwrap();
        let batches: Vec<_> = dataset
            .layer("batches")
            .unwrap()
            .read_batches(
                ReadOptions::default()
                    .with_wgs84_bounds(GeoBounds::from_coords(-2.0, -2.0, 2.0, 2.0))
                    .with_batch_size(1),
            )
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let names: Vec<_> = batches
            .iter()
            .map(|batch| {
                batch.features.features[0]
                    .property("name")
                    .and_then(PropertyValue::as_str)
                    .unwrap()
            })
            .collect();
        assert_eq!(names, ["first", "last"]);
    }

    #[test]
    fn cloning_dataset_for_batch_readers_shares_the_loaded_memory_store() {
        let geojson = br#"{
            "type":"FeatureCollection",
            "features":[
                {"type":"Feature","properties":{},"geometry":{"type":"Point","coordinates":[1,2]}}
            ]
        }"#;
        let dataset = open_dataset_from_bytes("shared.geojson", geojson.as_slice()).unwrap();
        let reader = dataset
            .layer("shared")
            .unwrap()
            .read_batches(ReadOptions::default())
            .unwrap();
        assert_eq!(reader.count(), 1);
        assert_eq!(dataset.read_layer("shared").unwrap().len(), 1);
    }
}

#[cfg(test)]
#[cfg(feature = "geopackage")]
mod tests {
    use super::*;
    use crate::formats::geopackage_fixture::{self as fixture, TempGeoPackage};
    use crate::geometry::Geometry;

    fn open_nodes() -> (TempGeoPackage, Dataset) {
        open_fixture(&fixture::nodes_bytes())
    }

    fn open_edges() -> (TempGeoPackage, Dataset) {
        open_fixture(&fixture::edges_bytes())
    }

    fn open_fixture(bytes: &[u8]) -> (TempGeoPackage, Dataset) {
        let file = TempGeoPackage::new(bytes);
        let dataset = open_dataset(file.path()).unwrap();
        (file, dataset)
    }

    fn filter_bounds() -> SourceBounds {
        let [min_x, min_y, max_x, max_y] = fixture::FILTER_BOUNDS;
        SourceBounds::new(min_x, min_y, max_x, max_y)
    }

    #[test]
    fn open_dataset_discovers_geopackage_layers() {
        let (_file, dataset) = open_edges();
        assert_eq!(dataset.format(), DatasetFormat::GeoPackage);
        assert_eq!(dataset.layers().len(), 1);

        let layer = dataset.layer(fixture::EDGES_LAYER).unwrap();
        assert_eq!(layer.info().geometry_type, GeometryType::MultiLineString);
        assert_eq!(layer.info().feature_count, fixture::EDGE_COUNT);
        assert_eq!(layer.info().crs.epsg_code(), Some(32633));
        assert!(layer
            .info()
            .fields
            .iter()
            .any(|field| field.name == "width_m"));
        assert_eq!(
            layer.info().source_bounds,
            Some(SourceBounds::new(
                fixture::BOUNDS[0],
                fixture::BOUNDS[1],
                fixture::BOUNDS[2],
                fixture::BOUNDS[3]
            ))
        );
    }

    #[test]
    fn opens_uploaded_geopackage_bytes_and_reads_layer() {
        let bytes = fixture::nodes_bytes();
        let dataset = open_geopackage_from_bytes("uploads/nodes.gpkg", bytes).unwrap();

        assert_eq!(dataset.path(), Path::new("uploads/nodes.gpkg"));
        assert_eq!(dataset.format(), DatasetFormat::GeoPackage);
        assert_eq!(dataset.layers().len(), 1);
        assert_eq!(dataset.layers()[0].name, fixture::NODES_LAYER);

        let collection = dataset.read_layer(fixture::NODES_LAYER).unwrap();
        assert_eq!(collection.len(), fixture::NODE_COUNT);
        assert!(collection.features[0].property("name").is_some());
        match &collection.features[0].geometry {
            Geometry::Point(point) => {
                assert!(point.coord.lat > 0.0 && point.coord.lat < 84.0);
                assert!(point.coord.lon > 12.0 && point.coord.lon < 18.0);
            }

            geometry => panic!("expected Point, got {}", geometry.type_name()),
        }
    }

    #[test]
    fn generic_uploaded_geopackage_uses_wkt_without_epsg_metadata() {
        let bytes = fixture::nodes_bytes();
        let mut connection = rusqlite::Connection::open_in_memory().unwrap();
        connection
            .deserialize_read_exact(rusqlite::MAIN_DB, bytes.as_slice(), bytes.len(), false)
            .unwrap();
        let wkt = crs_definitions::EPSG_32633
            .wkt
            .replace(",AUTHORITY[\"EPSG\",\"32633\"]", "");
        connection.execute(
            "update gpkg_spatial_ref_sys set organization = 'NONE', organization_coordsys_id = 0, definition = ? where srs_id = 32633",
            [&wkt],
        ).unwrap();
        let bytes = connection.serialize(rusqlite::MAIN_DB).unwrap().to_vec();
        let dataset = open_dataset_from_bytes("custom.gpkg", bytes.clone()).unwrap();
        assert_eq!(dataset.layers()[0].crs.epsg_code(), None);
        let extent = dataset.layers()[0].wgs84_bounds().unwrap().unwrap();
        assert!(extent.south() > 0.0 && extent.north() < 84.0);
        assert!(extent.west() > 12.0 && extent.east() < 18.0);
        assert_eq!(
            dataset.read_layer(fixture::NODES_LAYER).unwrap().len(),
            fixture::NODE_COUNT
        );
        let options = OpenOptions {
            source_crs: Some(CrsInfo::from_epsg(32632).unwrap()),
            ..Default::default()
        };
        let dataset =
            open_dataset_from_bytes_with_options("override.gpkg", bytes, options).unwrap();
        assert_eq!(dataset.layers()[0].crs.epsg_code(), Some(32632));
        assert_eq!(dataset.layers()[0].crs.srs_id, 32633);
        assert_eq!(
            dataset.read_layer(fixture::NODES_LAYER).unwrap().len(),
            fixture::NODE_COUNT
        );

        const WKT2: &str = r#"PROJCRS["WGS 84 / UTM zone 33N",BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],ID["EPSG",4326]],CONVERSION["UTM zone 33N",METHOD["Transverse Mercator",ID["EPSG",9807]],PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8801]],PARAMETER["Longitude of natural origin",15,ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8802]],PARAMETER["Scale factor at natural origin",0.9996,SCALEUNIT["unity",1],ID["EPSG",8805]],PARAMETER["False easting",500000,LENGTHUNIT["metre",1],ID["EPSG",8806]],PARAMETER["False northing",0,LENGTHUNIT["metre",1],ID["EPSG",8807]]],CS[Cartesian,2],AXIS["(E)",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["(N)",north,ORDER[2],LENGTHUNIT["metre",1]]]"#;
        connection
            .execute(
                "alter table gpkg_spatial_ref_sys add column definition_12_063 text",
                [],
            )
            .unwrap();
        connection.execute("update gpkg_spatial_ref_sys set definition = 'undefined', definition_12_063 = ? where srs_id = 32633", [WKT2]).unwrap();
        let dataset = open_dataset_from_bytes(
            "wkt2.gpkg",
            connection.serialize(rusqlite::MAIN_DB).unwrap().to_vec(),
        )
        .unwrap();
        assert!(dataset.layers()[0].crs.definition.starts_with("PROJCRS["));
        assert_eq!(
            dataset.read_layer(fixture::NODES_LAYER).unwrap().len(),
            fixture::NODE_COUNT
        );
        assert!(dataset.layers()[0].wgs84_bounds().unwrap().unwrap().west() > 12.0);
    }

    #[test]
    fn uploaded_geopackage_bytes_return_error_for_invalid_database() {
        let result = open_geopackage_from_bytes("invalid.gpkg", b"not a database".to_vec());
        assert!(result.is_err());
    }

    #[test]
    fn read_layer_through_unified_api() {
        let (_file, dataset) = open_nodes();
        let collection = dataset.read_layer(fixture::NODES_LAYER).unwrap();
        assert_eq!(collection.len(), fixture::NODE_COUNT);

        let feature = collection.features.first().unwrap();
        assert!(feature.property("name").is_some());
        let fields = &dataset.layer(fixture::NODES_LAYER).unwrap().info().fields;
        assert!(fields.iter().any(|field| field.name == "fid"));
        assert!(fields.iter().any(|field| field.name == "name"));
        assert!(fields.iter().all(|field| field.name != "geom"));
        match &feature.geometry {
            Geometry::Point(point) => {
                assert!(point.coord.lat > 0.0 && point.coord.lat < 84.0);
                assert!(point.coord.lon > 12.0 && point.coord.lon < 18.0);
            }
            geometry => panic!("expected Point, got {}", geometry.type_name()),
        }
    }

    #[test]
    fn read_layer_with_property_fields_projects_attributes() {
        let (_file, dataset) = open_nodes();
        let collection = dataset
            .read_layer_with_options(
                fixture::NODES_LAYER,
                ReadOptions::with_limit(1).with_property_fields(["name"]),
            )
            .unwrap();

        let feature = collection.features.first().unwrap();
        assert!(feature.property("name").is_some());
        assert!(feature.property("fid").is_none());
        match &feature.geometry {
            Geometry::Point(point) => assert!(point.coord.lat.is_finite()),
            geometry => panic!("expected Point, got {}", geometry.type_name()),
        }
    }

    #[test]
    fn read_layer_batches_are_lazy_and_ordered() {
        let (_file, dataset) = open_edges();
        let layer = dataset.layer(fixture::EDGES_LAYER).unwrap();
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
        let (_file, dataset) = open_nodes();
        let layer = dataset.layer(fixture::NODES_LAYER).unwrap();
        let options = ReadOptions::with_limit(2)
            .with_batch_size(1)
            .with_property_fields(["name"]);
        let batches: Vec<FeatureBatch> = layer
            .read_batches(options)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();

        assert_eq!(batches.len(), 2);
        for batch in batches {
            let feature = batch.features.features.first().unwrap();
            assert!(feature.property("name").is_some());
            assert!(feature.property("fid").is_none());
        }
    }

    #[test]
    fn read_layer_with_source_bounds_spatially_filters() {
        let (_file, dataset) = open_nodes();
        let layer = dataset.layer(fixture::NODES_LAYER).unwrap();
        let collection = layer
            .read_with_options(ReadOptions::default().with_source_bounds(filter_bounds()))
            .unwrap();

        assert_eq!(collection.len(), fixture::FILTERED_NODE_COUNT);
    }

    #[test]
    fn read_layer_with_wgs84_bounds_spatially_filters() {
        let (_file, dataset) = open_nodes();
        let layer = dataset.layer(fixture::NODES_LAYER).unwrap();
        let source_bounds = filter_bounds();
        let wgs84_bounds = wgs84_bounds_for_source_bounds(&layer.info().crs, source_bounds);
        let collection = layer
            .read_with_options(ReadOptions::default().with_wgs84_bounds(wgs84_bounds))
            .unwrap();

        assert_eq!(collection.len(), fixture::FILTERED_NODE_COUNT);
    }

    #[test]
    fn read_layer_batches_accept_source_bounds() {
        let (_file, dataset) = open_edges();
        let layer = dataset.layer(fixture::EDGES_LAYER).unwrap();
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
        let (_file, dataset) = open_nodes();
        let error = dataset
            .read_layer_with_options(
                fixture::NODES_LAYER,
                ReadOptions::default().with_source_bounds(SourceBounds::new(1.0, 0.0, 0.0, 1.0)),
            )
            .unwrap_err();

        assert!(matches!(error, DataError::InvalidSourceBounds { .. }));
    }

    #[test]
    fn read_layer_rejects_invalid_wgs84_bounds() {
        let (_file, dataset) = open_nodes();
        let error = dataset
            .read_layer_with_options(
                fixture::NODES_LAYER,
                ReadOptions::default()
                    .with_wgs84_bounds(GeoBounds::from_coords(1.0, 0.0, 0.0, 1.0)),
            )
            .unwrap_err();

        assert!(matches!(error, DataError::InvalidWgs84Bounds { .. }));
    }

    #[test]
    fn read_layer_rejects_unknown_property_field() {
        let (_file, dataset) = open_nodes();
        let error = dataset
            .read_layer_with_options(
                fixture::NODES_LAYER,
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
        let (_file, dataset) = open_nodes();
        let error = dataset
            .read_layer_with_options(
                fixture::NODES_LAYER,
                ReadOptions::default().with_property_fields(["name", "name"]),
            )
            .unwrap_err();

        assert!(matches!(
            error,
            DataError::DuplicatePropertyField { field } if field == "name"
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
        let (_file, dataset) = open_nodes();
        let collections = dataset.read_all_layers().unwrap();
        assert_eq!(collections[fixture::NODES_LAYER].len(), fixture::NODE_COUNT);
    }

    #[test]
    fn offset_read_starts_after_skipped_rows() {
        let (_file, dataset) = open_nodes();
        let first = dataset
            .read_layer_with_options(fixture::NODES_LAYER, ReadOptions::with_limit(1))
            .unwrap();
        let second = dataset
            .read_layer_with_options(
                fixture::NODES_LAYER,
                ReadOptions::with_limit(1).with_offset(1),
            )
            .unwrap();

        assert_ne!(
            first.features[0].property("fid"),
            second.features[0].property("fid")
        );
    }
}
