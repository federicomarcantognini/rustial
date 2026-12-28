# rustial-engine

Framework-agnostic map engine for Rustial.

This crate contains the engine-side geospatial math, camera model, tile pipeline,
style/runtime orchestration, interaction state, and retained scene data shared by
all renderer backends.

Most applications should depend on the [`rustial`](https://crates.io/crates/rustial) facade crate instead.

## Bounds fitting

`MapState::try_fit_bounds` fits Web Mercator and equirectangular bounds using
the camera's actual perspective or orthographic frustum. It accounts for the
requested (or retained) bearing and pitch and places the projected bounds center
in the center of the padded viewport. `Contain` keeps every bounds corner
visible; `Cover` keeps the padded viewport's ground footprint inside the bounds.
The maximum-zoom cap takes precedence over `Cover`. Negative or excessive
padding, a required ground intersection outside the camera frustum, a zero-area
`Cover`, and experimental nonplanar projections return an error without changing
the camera.

## Model import and processing

`import_model` is the format boundary for in-memory glTF, GLB, and OBJ data.
Referenced buffers, MTL files, and images are supplied through
`ModelResources`; absent resources are errors rather than silently omitted.
IFC is explicitly reported as unsupported at this boundary.

Imports produce a clone-cheap, immutable `ModelAsset` containing every scene,
node, geometry primitive, PBR material, and decoded RGBA8 image. `ModelPlacement`
separates geographic placement from source geometry. Processing preserves the
full source hierarchy in f64, resolves terrain altitude, converts to the active
map projection, then subtracts the camera origin before producing
`PreparedModelDraw` f32 transforms. A prepared draw is emitted for every
primitive referenced by the selected scene.

The `gltf` feature supports static triangle primitives, PBR materials, textures,
multiple meshes and primitives, hierarchy transforms, and Y-up-to-Z-up source
conversion. Compression, quantization, skinning, morph targets, and unsupported
geometry extensions are rejected. The `obj` feature preserves all OBJ models and
groups, resolves MTL libraries and textures from `ModelResources`, and
triangulates geometry for rendering.

## Vector dataset import

Enable `geojson`, `shapefile`, or `geopackage` on the `rustial` facade.
`rustial::data::open_dataset` opens local files, and
`open_dataset_from_bytes` opens uploaded GeoJSON, GeoPackage, and Shapefile ZIPs
without temporary files. The upload name selects the format and layer name;
it need not exist. ZIPs can contain multiple layers and match sidecars
case-insensitively within each archive directory. The default combined
decompressed-component limit is 256 MiB, configurable through `OpenOptions`.

`open_shapefile_from_parts` accepts a `ShapefileParts` bundle containing SHP and
optional SHX, DBF, PRJ, and CPG buffers. Sequential reads do not require SHX.
Without DBF the import is geometry-only. A missing PRJ is an error unless
`OpenOptions::source_crs` supplies the CRS. Both path and byte opening have
`*_with_options` variants; an explicit CRS overrides source metadata.

DBF decoding follows **encoding override > CPG > DBF header**. Supported labels
include UTF-8/65001, Windows/CP1250 through CP1256, and CP437, CP850, CP852,
CP861, CP865, CP866, and CP874. Numeric, `CP`, `windows-`, and `ANSI` forms
are accepted. Unknown labels and invalid encoded text return errors.
Shapefile 0.9/DBF 0.8 applies overrides before interpreting a possibly unknown
header code-page mark.

All imported geometry is returned in WGS84. `CrsInfo::from_epsg` resolves the
bundled EPSG catalogue, including 2180, 25832-25835, 3035, 27700, 2056, 28992,
and 2154. `CrsInfo::from_definition` accepts WKT1, WKT2, and PROJ strings,
including PRJ and GeoPackage definitions without a projected EPSG authority.
GeoPackages also honor the optional `definition_12_063` WKT2 column.
`CrsInfo::transform` compiles a reusable forward/inverse `CrsTransform`.
Unsupported projection methods and invalid coordinates return errors.
EPSG metadata is taken only from the declared authority; custom SRS ids and
WKT names are not guessed to be EPSG codes.

**CRS convention and accuracy:** source XY is easting/northing or
longitude/latitude degrees, not EPSG authority axis order. Reprojection uses
pure-Rust code vendored from `proj4rs` 0.3.1, not native PROJ. Datum accuracy depends on the definition's
parameters; national correction grids and time-dependent transformations are
not bundled. Custom WKT must include the required datum-shift parameters for
non-WGS84 datums. Altitudes remain physical metres unchanged; no vertical
datum correction is performed. This is not a survey-grade national-grid
transformation service.

GeoJSON defaults to RFC 7946 WGS84 longitude/latitude and validates every
coordinate in debug and release builds. Document-level legacy named/EPSG `crs`
members are reprojected, or callers can use `parse_geojson_in_crs` and import
options. Linked CRS definitions are rejected rather than fetched implicitly.
Nested declarations differing from the document CRS are rejected, not silently
ignored; declare a common document CRS or supply an explicit source override.

`LayerInfo::source_bounds` stays in the source CRS. `LayerInfo::wgs84_bounds()`
transforms that metadata without reading geometry, sampling 32 segments on
every bounding-box edge. It returns an envelope estimate, not exact transformed
geometry. Missing bounds return `None`; invalid bounds or unsupported CRS
return errors. Antimeridian-spanning results can be broad.

```rust
use rustial::crs::CrsInfo;
use rustial::data::{open_dataset_from_bytes_with_options, OpenOptions};

let options = OpenOptions {
    source_crs: Some(CrsInfo::from_epsg(2180)?),
    ..Default::default()
};
let dataset = open_dataset_from_bytes_with_options("site.zip", uploaded_bytes, options)?;
for layer in dataset.layers() {
    let extent = layer.wgs84_bounds()?;
    // The host can decide which layers to read before loading their geometry.
}
```

The optional `geopackage` importer uses `rusqlite` 0.41 with bundled SQLite
3.54 or newer. A runtime-version regression test prevents reintroducing the
older SQLite bundles affected by
[RUSTSEC-2026-0459](https://rustsec.org/advisories/RUSTSEC-2026-0459).
With the `geopackage` feature enabled, `data::open_geopackage_from_bytes`
accepts uploaded database bytes without a filesystem dependency. It uses
rusqlite's `serialize` feature to deserialize into an in-memory SQLite
connection; rusqlite 0.41's default features include its
`ffi-sqlite-wasm-rs` backend for `wasm32-unknown-unknown`. For that target,
the `geopackage` feature also enables sqlite-wasm-rs's `wasm-bindgen` host
functions. In the browser, use the bytes APIs; there is no filesystem, so
`open_dataset` path opens return an error.

Building `geopackage` for `wasm32-unknown-unknown` compiles SQLite's C source,
so `clang` with the WebAssembly backend must be on `PATH` (Ubuntu's `clang`
package and the official LLVM releases include it). The WASM import is
exercised in a real WebAssembly runtime by `tests/wasm_geopackage.rs`:

```sh
CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner \
  cargo test -p rustial-engine --target wasm32-unknown-unknown \
  --features geopackage --test wasm_geopackage
```

`wasm-bindgen-test-runner` must match the resolved `wasm-bindgen` version.
Reprojection and WKT-to-PROJ conversion are vendored from `proj4rs` and
`proj4wkt` (MIT) without their JS bindings: upstream always exports a
`#[wasm_bindgen(start)]` function or generic names such as `Point` and
`transform`, which collide with host application exports.

## Map-independent local metres

`rustial::math::LocalMetricFrame` converts geographic points to an anchored
WGS84 ECEF tangent frame and back, without a map, camera, terrain, or renderer.
Its local components are east, north, up in metres. The conversion is an exact
ECEF/ENU coordinate change, not the first-order projected scene transform from
`MapState::local_frame`.

```rust
use rustial::math::{GeoCoord, LocalMetricFrame};

let frame = LocalMetricFrame::new(GeoCoord::try_new(51.0, 17.0, 100.0)?)?;
let site_metres = frame.geographic_to_local(GeoCoord::try_new(51.0001, 17.0001, 103.0)?)?;
let geographic = frame.local_to_geographic(site_metres)?;
```

Altitudes are WGS84 ellipsoidal metres, not terrain or orthometric heights.
Local horizontal distances are tangent-frame/chord coordinates, not geodesic
surface distances; distant points acquire curvature-related local Z. Use an
appropriate projected CRS for regional planar engineering grids. Invalid
inputs return `LocalMetricFrameError`. CAD/circulation-object conversion and
application-specific policy remain host-owned (for example, Mobilitx).

## Frame-budget contract

`MapState` exposes a core-engine frame-budget policy through
`FrameBudgetConfig`. The default policy targets 60 FPS, records per-update wall
time, and bounds async data-task admission for terrain, vector tessellation,
per-tile vector buckets, and MVT decode work.

Hosts can tune the policy with `MapState::set_frame_budget_config`, then inspect
`MapState::frame_budget_diagnostics` or `FrameOutput::frame_budget` to detect
over-budget engine updates, admitted async work, deferred async work, and pending
task pressure by task family.

For pure-std hosts, `BoundedThreadDataTaskPool` provides a fixed-size worker
pool for terrain, vector, bucket, and decode tasks. Bevy or custom hosts can
still inject their own `DataTaskPool` implementation.