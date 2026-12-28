# Rustial

Scientific-grade 2.5D geospatial map library for Rust.

## Features

- WGS-84 geodetic coordinates with Web Mercator projection and reusable CRS metadata/reprojection
- 2.5D camera with orthographic and perspective modes
- Cross-platform rendering via WGPU (Vulkan, Metal, DX12, WebGPU)
- Optional Bevy Engine 0.20 integration, including WebGL2 in browsers
- Optional [Scena](https://github.com/johannesPettersson80/scena) scene-graph renderer

## Installation

Requires Rust 1.97.1 or newer.

```toml
[dependencies]
rustial = "0.9.2"
```

For Bevy apps, enable `bevy-renderer` with `bevy-zstd-c` or `bevy-zstd-rust`:

```toml
[dependencies]
rustial = { version = "0.9.2", default-features = false, features = ["bevy-zstd-c"] }
```

## Quick Start

```rust
use rustial::MapBuilder;

let mut state = MapBuilder::new()
    .center(51.09916, 17.03664)
    .zoom(10)
    .viewport(1280, 720)
    .build();

state.update();
```

## Feature Flags

| Flag | Default | Description |
|---|---|---|
| `wgpu-renderer` | yes | Enables the pure WGPU renderer integration. |
| `bevy-renderer` | no | Enables the Bevy renderer integration, without a zstd backend or tonemapping LUTs. |
| `bevy-zstd-c` | no | Adds Bevy's C zstd backend and tonemapping/SMAA LUTs. |
| `bevy-zstd-rust` | no | Adds Bevy's pure-Rust zstd backend and tonemapping/SMAA LUTs. |
| `scena-renderer` | no | Enables the Scena scene-graph renderer integration. |
| `geojson` | no | Enables GeoJSON vector file import through `rustial::data::open_dataset`, plus direct parsing support. |
| `geopackage` | no | Enables GeoPackage vector layer import through `rustial::data::open_dataset`, with CRS/schema metadata, property projection, and WGS84/source-CRS spatial reads. |
| `style-json` | no | Enables style-document parsing support. |
| `disk-cache` | no | Enables on-disk tile caching support. |
| `gltf` | no | Enables glTF model loading support. |
| `obj` | no | Enables OBJ model loading support. |
| `shapefile` | no | Enables Shapefile file/parts/ZIP import with DBF/CPG decoding and CRS overrides. |
| `terrain-rgb` | no | Enables built-in AWS, MapTiler, and Mapbox Terrain-RGB helpers. |

## Vector uploads and local metres

`rustial::data` exposes path, byte-upload, and Shapefile-parts opening APIs.
`OpenOptions` supplies missing/overridden CRS and DBF encoding, while
`LayerInfo::wgs84_bounds()` converts source metadata extents. `rustial::crs`
exposes EPSG/WKT/PROJ reprojection, and `rustial::math::LocalMetricFrame`
converts geographic points to/from anchored ENU metres without a live map.

See the [engine import and metre-frame guide](https://crates.io/crates/rustial-engine#vector-dataset-import)
for examples, supported encodings, datum/vertical accuracy limits, and web
build requirements.
