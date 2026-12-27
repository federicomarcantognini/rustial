//! Shapefile dataset loading from files, companion buffers, and ZIP archives.

use super::*;
use std::collections::BTreeMap;
use std::io::{Cursor, Read};

/// Uploaded Shapefile components. SHX, DBF, PRJ, and CPG are optional.
///
/// Missing PRJ requires an explicit [`OpenOptions::source_crs`]. Without DBF,
/// features have no attributes. SHX is not needed for sequential import.
#[derive(Debug, Clone, Default)]
pub struct ShapefileParts {
    /// Shape geometry bytes.
    pub shp: Arc<[u8]>,
    /// Optional shape index bytes.
    pub shx: Option<Arc<[u8]>>,
    /// Optional attribute table bytes.
    pub dbf: Option<Arc<[u8]>>,
    /// Optional WKT or EPSG projection definition.
    pub prj: Option<String>,
    /// Optional DBF code-page label.
    pub cpg: Option<String>,
}

impl ShapefileParts {
    /// Create a geometry-only set of uploaded components.
    pub fn new(shp: impl Into<Arc<[u8]>>) -> Self {
        Self {
            shp: shp.into(),
            ..Self::default()
        }
    }
}

/// Open uploaded Shapefile companion buffers without filesystem access.
pub fn open_shapefile_from_parts(
    path_or_name: impl AsRef<Path>,
    parts: ShapefileParts,
    options: OpenOptions,
) -> Result<Dataset, DataError> {
    let path = path_or_name.as_ref();
    Ok(memory_dataset(
        path,
        DatasetFormat::Shapefile,
        decode_parts(path, parts, &options)?,
    ))
}

pub(super) fn open_path(path: &Path, options: &OpenOptions) -> Result<Dataset, DataError> {
    let parts = ShapefileParts {
        shp: read_dataset_file(path)?,
        shx: read_sidecar(path, "shx")?,
        dbf: read_sidecar(path, "dbf")?,
        prj: if options.source_crs.is_none() {
            read_sidecar(path, "prj")?
                .map(|bytes| text_component(&bytes, "PRJ"))
                .transpose()?
        } else {
            None
        },
        cpg: if options.dbf_encoding.is_none() {
            read_sidecar(path, "cpg")?
                .map(|bytes| text_component(&bytes, "CPG"))
                .transpose()?
        } else {
            None
        },
    };
    Ok(memory_dataset(
        path,
        DatasetFormat::Shapefile,
        decode_parts(path, parts, options)?,
    ))
}

fn read_sidecar(path: &Path, extension: &str) -> Result<Option<Arc<[u8]>>, DataError> {
    let expected = path.with_extension(extension);
    if expected.is_file() {
        return read_dataset_file(&expected).map(Some);
    }
    let parent = path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let entries = std::fs::read_dir(parent).map_err(|error| DataError::FileRead {
        path: parent.to_path_buf(),
        message: error.to_string(),
    })?;
    for entry in entries {
        let entry = entry.map_err(|error| DataError::FileRead {
            path: parent.to_path_buf(),
            message: error.to_string(),
        })?;
        if entry.file_name().to_string_lossy().eq_ignore_ascii_case(
            &expected
                .file_name()
                .map(|name| name.to_string_lossy())
                .unwrap_or_default(),
        ) {
            return read_dataset_file(&entry.path()).map(Some);
        }
    }
    Ok(None)
}

fn text_component(bytes: &[u8], component: &str) -> Result<String, DataError> {
    std::str::from_utf8(bytes)
        .map(|text| text.trim_start_matches('\u{feff}').trim().to_owned())
        .map_err(|error| backend(format!("{component} is not UTF-8 text: {error}")))
}

fn decode_parts(
    path: &Path,
    parts: ShapefileParts,
    options: &OpenOptions,
) -> Result<MemoryDataset, DataError> {
    let crs = match &options.source_crs {
        Some(crs) => crs.clone(),
        None => CrsInfo::from_definition(parts.prj.as_deref().ok_or_else(|| {
            DataError::MissingProjection {
                path: path.with_extension("prj"),
            }
        })?)?,
    };
    let transform = crs.transform()?;
    let mut shapes = match parts.shx {
        Some(shx) => shapefile::ShapeReader::with_shx(Cursor::new(parts.shp), Cursor::new(shx)),
        None => shapefile::ShapeReader::new(Cursor::new(parts.shp)),
    }
    .map_err(shapefile_backend_error)?;
    let header = *shapes.header();
    let (fields, records) = match parts.dbf {
        Some(bytes) => {
            let mut reader = open_dbf(
                bytes,
                options.dbf_encoding.as_deref().or(parts.cpg.as_deref()),
            )?;
            let fields = reader
                .fields()
                .iter()
                .map(dbase_field_to_property_field)
                .collect();
            let records = reader.read().map_err(dbase_backend_error)?;
            (fields, Some(records))
        }
        None => (Vec::new(), None),
    };
    let mut source_bounds = Vec::new();
    let mut features = shapes
        .iter_shapes()
        .map(|shape| {
            let shape = shape.map_err(shapefile_backend_error)?;
            let bounds = shape_bounds(&shape);
            if let Some(bounds) = bounds {
                bounds.validate()?;
            }
            source_bounds.push(bounds);
            Ok(Feature {
                geometry: shape_to_geometry_with_transform(shape, &transform)
                    .map_err(shapefile_data_error)?,
                properties: HashMap::new(),
            })
        })
        .collect::<Result<Vec<_>, DataError>>()?;
    if let Some(records) = records {
        if records.len() != features.len() {
            return Err(backend(format!(
                "SHP has {} shapes but DBF has {} readable records",
                features.len(),
                records.len()
            )));
        }
        for (feature, record) in features.iter_mut().zip(records) {
            feature.properties = dbase_record_to_properties(record);
        }
    }
    let features = FeatureCollection { features };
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
        feature_count: features.len(),
        source_bounds: header_source_bounds(
            header.bbox.min.x,
            header.bbox.min.y,
            header.bbox.max.x,
            header.bbox.max.y,
        ),
        imported_wgs84_bounds: collection_bounds(&features),
        fields,
    };
    Ok(MemoryDataset::new(layer, features, source_bounds))
}

fn shape_bounds(shape: &shapefile::Shape) -> Option<SourceBounds> {
    macro_rules! bbox {
        ($shape:expr) => {{
            let bounds = $shape.bbox();
            SourceBounds::new(bounds.min.x, bounds.min.y, bounds.max.x, bounds.max.y)
        }};
    }

    use shapefile::Shape;
    Some(match shape {
        Shape::NullShape => return None,
        Shape::Point(p) => SourceBounds::new(p.x, p.y, p.x, p.y),
        Shape::PointM(p) => SourceBounds::new(p.x, p.y, p.x, p.y),
        Shape::PointZ(p) => SourceBounds::new(p.x, p.y, p.x, p.y),
        Shape::Multipoint(s) => bbox!(s),
        Shape::MultipointM(s) => bbox!(s),
        Shape::MultipointZ(s) => bbox!(s),
        Shape::Polyline(s) => bbox!(s),
        Shape::PolylineM(s) => bbox!(s),
        Shape::PolylineZ(s) => bbox!(s),
        Shape::Polygon(s) => bbox!(s),
        Shape::PolygonM(s) => bbox!(s),
        Shape::PolygonZ(s) => bbox!(s),
        Shape::Multipatch(s) => bbox!(s),
    })
}

pub(super) fn open_zip(
    path: &Path,
    bytes: Arc<[u8]>,
    options: &OpenOptions,
) -> Result<Dataset, DataError> {
    let mut archive =
        zip::ZipArchive::new(Cursor::new(bytes)).map_err(|error| backend(error.to_string()))?;
    let mut components = BTreeMap::<String, Arc<[u8]>>::new();
    let mut remaining = options.max_archive_uncompressed_bytes;
    for index in 0..archive.len() {
        let mut entry = archive
            .by_index(index)
            .map_err(|error| backend(error.to_string()))?;
        if entry.is_dir() {
            continue;
        }
        let name = entry
            .name()
            .map_err(|error| backend(error.to_string()))?
            .replace('\\', "/")
            .to_ascii_lowercase();
        if !matches!(
            normalized_extension(Path::new(&name)).as_deref(),
            Some("shp" | "shx" | "dbf" | "prj" | "cpg")
        ) {
            continue;
        }
        if components.contains_key(&name) {
            return Err(backend(format!(
                "duplicate Shapefile archive component: {name}"
            )));
        }
        if entry.size() > remaining {
            return Err(backend(
                "Shapefile archive exceeds the uncompressed byte budget".into(),
            ));
        }
        let mut data = Vec::new();
        entry
            .by_ref()
            .take(remaining.saturating_add(1))
            .read_to_end(&mut data)
            .map_err(|error| backend(error.to_string()))?;
        remaining = remaining.checked_sub(data.len() as u64).ok_or_else(|| {
            backend("Shapefile archive exceeds the uncompressed byte budget".into())
        })?;
        components.insert(name, Arc::<[u8]>::from(data));
    }
    let names = components
        .keys()
        .filter(|name| name.ends_with(".shp"))
        .cloned()
        .collect::<Vec<_>>();
    if names.is_empty() {
        return Err(backend("archive contains no Shapefile geometry".into()));
    }
    let mut datasets = Vec::new();
    let mut layers = Vec::new();
    for name in names {
        let shp = components
            .remove(&name)
            .ok_or_else(|| backend(format!("missing archive component: {name}")))?;
        let base = &name[..name.len() - 4];
        let parts = ShapefileParts {
            shp,
            shx: components.remove(&format!("{base}.shx")),
            dbf: components.remove(&format!("{base}.dbf")),
            prj: if options.source_crs.is_none() {
                components
                    .remove(&format!("{base}.prj"))
                    .map(|bytes| text_component(&bytes, "PRJ"))
                    .transpose()?
            } else {
                None
            },
            cpg: if options.dbf_encoding.is_none() {
                components
                    .remove(&format!("{base}.cpg"))
                    .map(|bytes| text_component(&bytes, "CPG"))
                    .transpose()?
            } else {
                None
            },
        };
        let dataset = decode_parts(Path::new(&name), parts, options)?;
        if layers
            .iter()
            .any(|existing: &LayerInfo| existing.name == dataset.layer.name)
        {
            return Err(backend(format!(
                "duplicate layer name in archive: {}",
                dataset.layer.name
            )));
        }
        layers.push(dataset.layer.clone());
        datasets.push(dataset);
    }
    Ok(Dataset {
        path: path.to_path_buf(),
        format: DatasetFormat::Shapefile,
        layers,
        inner: DatasetInner::Memory(Arc::new(datasets)),
    })
}

fn backend(message: String) -> DataError {
    DataError::Backend {
        format: DatasetFormat::Shapefile,
        message,
    }
}

fn open_dbf(
    bytes: Arc<[u8]>,
    label: Option<&str>,
) -> Result<shapefile::dbase::Reader<Cursor<Arc<[u8]>>>, DataError> {
    use shapefile::dbase::{Reader, ReaderBuilder};
    use yore::code_pages::*;
    let cursor = Cursor::new(bytes);
    let Some(label) = label else {
        return Reader::new(cursor).map_err(dbase_backend_error);
    };
    let label = label
        .trim()
        .trim_start_matches('\u{feff}')
        .trim_matches('"');
    let normalized = label.to_ascii_lowercase().replace(['-', '_', ' '], "");
    let code = normalized
        .strip_prefix("windows")
        .or_else(|| normalized.strip_prefix("cp"))
        .or_else(|| normalized.strip_prefix("ansi"))
        .unwrap_or(&normalized);
    let builder = ReaderBuilder::new();
    let builder = match code {
        "utf8" | "65001" => builder.with_encoding(shapefile::dbase::Unicode),
        "1250" => builder.with_encoding(CP1250),
        "1251" => builder.with_encoding(CP1251),
        "1252" => builder.with_encoding(CP1252),
        "1253" => builder.with_encoding(CP1253),
        "1254" => builder.with_encoding(CP1254),
        "1255" => builder.with_encoding(CP1255),
        "1256" => builder.with_encoding(CP1256),
        "437" => builder.with_encoding(CP437),
        "850" => builder.with_encoding(CP850),
        "852" => builder.with_encoding(CP852),
        "861" => builder.with_encoding(CP861),
        "865" => builder.with_encoding(CP865),
        "866" => builder.with_encoding(CP866),
        "874" => builder.with_encoding(CP874),
        _ => return Err(DataError::UnsupportedEncoding(label.to_owned())),
    };
    builder.build(cursor).map_err(dbase_backend_error)
}
