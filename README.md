# Rustial 2.5D

A scientific-grade precision geospatial library written in pure Rust.

## Features

- **2.5D basemap** with full 3D rotation capability (pitch, yaw, zoom)
- **Orthographic and perspective cameras** with smooth animation and momentum
- **Cross-platform rendering** via WGPU (Vulkan, Metal, DX12, WebGPU)
- **Multiple renderers**: pure WGPU, Bevy Engine, and Scena scene-graph backends
- **Framework-agnostic engine** � embed in any application, no windowing dependency
- **Terrain elevation** with displaced mesh rendering, hillshade, and elevation queries
- **Vector data layers** with GeoJSON parsing, polygon tessellation, and terrain draping
- **3D model placement** with altitude modes (Absolute, RelativeToGround, ClampToGround)
- **Geodetic math**: WGS-84 ellipsoid, Vincenty geodesic, Web Mercator + Equirectangular projections, reusable CRS metadata/reprojection
- **Tile management**: LRU cache, parent fallback, HTTP tile source with abstract client
- **Performance**: frustum culling, Douglas-Peucker LOD, concurrent fetch pool with priority queue
- **Zero-cost abstractions** and idiomatic Rust throughout

## Crate Architecture

| Crate | Description |
|---|---|
| `rustial-engine` | Framework-agnostic map engine including geodetic math, projections, tiling, camera, layers, terrain, vector data, and models |
| `rustial-renderer-wgpu` | Pure Rust + WGPU renderer (tile, terrain, vector pipelines) |
| `rustial-renderer-bevy` | Bevy Engine renderer (behaviour-identical to WGPU) |
| `rustial-renderer-scena` | [Scena](https://github.com/johannesPettersson80/scena) scene-graph renderer |
| `rustial` | Public API � thin wrapper, `MapBuilder`, `MapHandle`, re-exports |

## Quick Start

```rust
use rustial::{MapBuilder, MapHandle};

// Build the map state.
let state = MapBuilder::new()
    .center(51.1, 17.0)    // Wroclaw, Poland
    .zoom(10)
    .viewport(1280, 720)
    .build();

// Wrap in a thread-safe handle for multi-threaded access.
let handle = MapHandle::new(state);
```

## Feature Flags

| Flag | Default | Description |
|---|---|---|
| `wgpu-renderer` | yes | Pure WGPU renderer |
| `bevy-renderer` | | Bevy Engine renderer |
| `scena-renderer` | | Scena scene-graph renderer |
| `terrain-rgb` | | Built-in AWS / MapTiler / Mapbox terrain elevation sources (reqwest + image) |
| `geojson` | | GeoJSON vector file import through `rustial::data::open_dataset`, plus direct parsing support |
| `shapefile` | | ESRI Shapefile vector import through `rustial::data::open_dataset` with DBF attributes and PRJ CRS validation |
| `geopackage` | | GeoPackage vector layer import through `rustial::data::open_dataset`, with CRS/schema metadata, property projection, and WGS84/source-CRS spatial reads |
| `gltf` | | GLTF 3D model loading |
| `obj` | | OBJ 3D model loading |
| `disk-cache` | | On-disk tile cache |

## Documentation

| Document | Description |
|---|---|
| [`docs/roadmap.md`](docs/roadmap.md) | Unified v1.0 roadmap: support contract (source families, formats, projections, camera modes), performance envelope, completed milestones, and open work items. |
| [`CHANGELOG.md`](CHANGELOG.md) | All notable changes by milestone. |

## Building

```bash
cargo build                         # Default (WGPU renderer)
cargo build --all-features          # Everything
cargo test --workspace --all-features
cargo clippy --workspace --all-targets --all-features
```

## License

MIT � see [LICENSE](LICENSE).
