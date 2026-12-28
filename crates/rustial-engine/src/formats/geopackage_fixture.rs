//! Synthetic GeoPackage test data, built in memory.
//!
//! Contains a regular grid in EPSG:32633, not data about a real place. Shared
//! by the native unit tests and the WebAssembly integration test.
#![allow(dead_code)]

use rusqlite::{params, Connection, MAIN_DB};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

pub(crate) const SRS_ID: i32 = 32633;
pub(crate) const NODES_LAYER: &str = "nodes";
/// Dotted on purpose: layer names may contain characters that need quoting.
pub(crate) const EDGES_LAYER: &str = "edges.network";
pub(crate) const NODE_COUNT: usize = COLUMNS * ROWS;
pub(crate) const EDGE_COUNT: usize = (COLUMNS - 1) * ROWS;
/// Layer extent as `[min_x, min_y, max_x, max_y]` in source metres.
pub(crate) const BOUNDS: [f64; 4] = [640_000.0, 5_660_000.0, 640_700.0, 5_660_400.0];
/// Covers the four nodes in columns 2-3 and rows 1-2.
pub(crate) const FILTER_BOUNDS: [f64; 4] = [640_150.0, 5_660_050.0, 640_350.0, 5_660_250.0];
pub(crate) const FILTERED_NODE_COUNT: usize = 4;

const COLUMNS: usize = 8;
const ROWS: usize = 5;
const SPACING: f64 = 100.0;

/// Point layer with `fid`, `name` and `kind` attributes.
pub(crate) fn nodes_bytes() -> Vec<u8> {
    let mut connection = create(NODES_LAYER, "POINT", "name TEXT, kind TEXT");
    for row in 0..ROWS {
        for column in 0..COLUMNS {
            let (x, y) = position(column, row);
            let mut geometry = geometry_header();
            push_point(&mut geometry, x, y);
            connection
                .execute(
                    &format!(
                        "insert into \"{NODES_LAYER}\" (geom, name, kind) values (?1, ?2, ?3)"
                    ),
                    params![geometry, format!("Node {column}-{row}"), "junction"],
                )
                .unwrap();
            index_last_row(&connection, NODES_LAYER, [x, x, y, y]);
        }
    }
    connection.serialize(MAIN_DB).unwrap().to_vec()
}

/// Multi-line layer with `fid` and `width_m` attributes.
pub(crate) fn edges_bytes() -> Vec<u8> {
    let mut connection = create(EDGES_LAYER, "MULTILINESTRING", "width_m REAL");
    for row in 0..ROWS {
        for column in 0..COLUMNS - 1 {
            let (start_x, y) = position(column, row);
            let (end_x, _) = position(column + 1, row);
            let mut geometry = geometry_header();
            push_wkb_header(&mut geometry, 5);
            geometry.extend(1_u32.to_le_bytes());
            push_wkb_header(&mut geometry, 2);
            geometry.extend(2_u32.to_le_bytes());
            for value in [start_x, y, end_x, y] {
                geometry.extend(value.to_le_bytes());
            }
            connection
                .execute(
                    &format!("insert into \"{EDGES_LAYER}\" (geom, width_m) values (?1, ?2)"),
                    params![geometry, 3.0 + column as f64],
                )
                .unwrap();
            index_last_row(&connection, EDGES_LAYER, [start_x, end_x, y, y]);
        }
    }
    connection.serialize(MAIN_DB).unwrap().to_vec()
}

/// GeoPackage file removed when dropped.
pub(crate) struct TempGeoPackage(PathBuf);

impl TempGeoPackage {
    pub(crate) fn new(bytes: &[u8]) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "rustial-fixture-{}-{}.gpkg",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempGeoPackage {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn position(column: usize, row: usize) -> (f64, f64) {
    (
        BOUNDS[0] + column as f64 * SPACING,
        BOUNDS[1] + row as f64 * SPACING,
    )
}

fn create(layer: &str, geometry_type: &str, attributes: &str) -> Connection {
    let connection = Connection::open_in_memory().unwrap();
    connection
        .execute_batch(&format!(
            "create table gpkg_spatial_ref_sys (
                 srs_name text not null, srs_id integer not null primary key,
                 organization text not null, organization_coordsys_id integer not null,
                 definition text not null, description text);
             create table gpkg_contents (
                 table_name text not null primary key, data_type text not null,
                 identifier text unique, description text default '',
                 min_x double, min_y double, max_x double, max_y double, srs_id integer);
             create table gpkg_geometry_columns (
                 table_name text not null, column_name text not null,
                 geometry_type_name text not null, srs_id integer not null,
                 z tinyint not null, m tinyint not null);
             create table \"{layer}\" (
                 fid integer primary key autoincrement not null, geom blob, {attributes});
             create virtual table \"rtree_{layer}_geom\"
                 using rtree(id, minx, maxx, miny, maxy);"
        ))
        .unwrap();
    connection
        .execute(
            "insert into gpkg_spatial_ref_sys values
                 ('WGS 84 / UTM zone 33N', ?1, 'EPSG', ?1, ?2, null)",
            params![SRS_ID, crs_definitions::EPSG_32633.wkt],
        )
        .unwrap();
    let [min_x, min_y, max_x, max_y] = BOUNDS;
    connection
        .execute(
            "insert into gpkg_contents values (?1, 'features', ?1, '', ?2, ?3, ?4, ?5, ?6)",
            params![layer, min_x, min_y, max_x, max_y, SRS_ID],
        )
        .unwrap();
    connection
        .execute(
            "insert into gpkg_geometry_columns values (?1, 'geom', ?2, ?3, 0, 0)",
            params![layer, geometry_type, SRS_ID],
        )
        .unwrap();
    connection
}

fn index_last_row(connection: &Connection, layer: &str, [min_x, max_x, min_y, max_y]: [f64; 4]) {
    connection
        .execute(
            &format!("insert into \"rtree_{layer}_geom\" values (?1, ?2, ?3, ?4, ?5)"),
            params![connection.last_insert_rowid(), min_x, max_x, min_y, max_y],
        )
        .unwrap();
}

/// Little-endian GeoPackage geometry header without an envelope.
fn geometry_header() -> Vec<u8> {
    let mut bytes = vec![b'G', b'P', 0, 1];
    bytes.extend(SRS_ID.to_le_bytes());
    bytes
}

fn push_wkb_header(bytes: &mut Vec<u8>, geometry_type: u32) {
    bytes.push(1);
    bytes.extend(geometry_type.to_le_bytes());
}

fn push_point(bytes: &mut Vec<u8>, x: f64, y: f64) {
    push_wkb_header(bytes, 1);
    bytes.extend(x.to_le_bytes());
    bytes.extend(y.to_le_bytes());
}
