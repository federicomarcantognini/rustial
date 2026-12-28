//! GeoPackage upload import executed inside `wasm32-unknown-unknown`.
//!
//! Run with:
//! `cargo test -p rustial-engine --target wasm32-unknown-unknown --features geopackage --test wasm_geopackage`
//! (requires `clang` with the WebAssembly backend on `PATH` and
//! `wasm-bindgen-test-runner` matching the locked `wasm-bindgen` version).
#![cfg(all(target_family = "wasm", target_os = "unknown", feature = "geopackage"))]

use rustial_engine::data::{
    open_dataset, open_dataset_from_bytes, open_dataset_from_bytes_with_options, DatasetFormat,
    OpenOptions,
};
use rustial_engine::{CrsInfo, Geometry};
use wasm_bindgen_test::wasm_bindgen_test;

#[path = "../src/formats/geopackage_fixture.rs"]
mod fixture;

#[wasm_bindgen_test]
fn uploaded_geopackage_reprojects_utm_to_wgs84() {
    let dataset = open_dataset_from_bytes("upload.gpkg", fixture::nodes_bytes()).unwrap();
    assert_eq!(dataset.format(), DatasetFormat::GeoPackage);
    let layer = &dataset.layers()[0];
    assert_eq!(layer.name, fixture::NODES_LAYER);
    assert_eq!(layer.crs.epsg_code(), Some(32633));
    let extent = layer.wgs84_bounds().unwrap().unwrap();
    assert!(extent.west() > 12.0 && extent.east() < 18.0);

    let collection = dataset.read_layer(fixture::NODES_LAYER).unwrap();
    assert_eq!(collection.len(), fixture::NODE_COUNT);
    assert!(collection.features[0].property("name").is_some());
    let Geometry::Point(point) = &collection.features[0].geometry else {
        panic!("Point expected");
    };
    assert!(point.coord.lat > 0.0 && point.coord.lat < 84.0);
    assert!(point.coord.lon > 12.0 && point.coord.lon < 18.0);
}

#[wasm_bindgen_test]
fn uploaded_geopackage_honours_crs_override() {
    let options = OpenOptions {
        source_crs: Some(CrsInfo::from_epsg(32632).unwrap()),
        ..Default::default()
    };
    let dataset =
        open_dataset_from_bytes_with_options("upload.gpkg", fixture::nodes_bytes(), options)
            .unwrap();
    assert_eq!(dataset.layers()[0].crs.epsg_code(), Some(32632));
    assert_eq!(
        dataset.read_layer(fixture::NODES_LAYER).unwrap().len(),
        fixture::NODE_COUNT
    );
}

#[wasm_bindgen_test]
fn invalid_upload_and_filesystem_paths_are_errors() {
    assert!(open_dataset_from_bytes("bad.gpkg", b"not a database".to_vec()).is_err());
    assert!(open_dataset("missing.gpkg").is_err());
}
