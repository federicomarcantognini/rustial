//! GeoJSON, GeoPackage, MVT, Shapefile, and TileJSON parsers.

#[cfg(feature = "geojson")]
pub mod geojson;
#[cfg(feature = "geopackage")]
pub(crate) mod geopackage;
pub mod mvt;
#[cfg(feature = "shapefile")]
pub mod shapefile_parser;
pub mod tilejson;
