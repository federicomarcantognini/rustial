# Rustial 2.5D

A scientific-grade precision geospatial library written in pure Rust.

## Features

- **2.5D basemap** with full 3D rotation capability (pitch, yaw, zoom)
- **Orthographic and perspective cameras** with smooth animation and momentum
- **Cross-platform rendering** via WGPU (Vulkan, Metal, DX12, WebGPU); the Bevy
  renderer also runs in browsers over WebGL2
- **Multiple renderers**: pure WGPU, Bevy Engine, and Scena scene-graph backends
- **Framework-agnostic engine** — embed in any application, no windowing dependency
- **Terrain elevation** with displaced mesh rendering, hillshade, and elevation queries
- **Vector data layers** with GeoJSON parsing, polygon tessellation, terrain draping,
  host-pinned labels, collision placement, route casings, and direction arrows
- **Vector uploads** from GeoJSON, GeoPackage, Shapefile parts and ZIPs, with
  EPSG/WKT reprojection, DBF code pages, WGS84 extents, and independent ENU metres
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
| `rustial-renderer-bevy` | Bevy Engine renderer, driven by the same engine output as WGPU (see [remaining parity gaps](docs/roadmap.md#2-renderer-parity-gaps--partial)) |
| `rustial-renderer-scena` | [Scena](https://github.com/johannesPettersson80/scena) scene-graph renderer |
| `rustial` | Public API — thin wrapper, `MapBuilder`, re-exports |

## Using Rustial in your project

Depend only on the `rustial` facade crate; renderers are enabled through its
feature flags and re-exported from it. See [`CHANGELOG.md`](CHANGELOG.md) for
available versions and breaking changes.

```toml
[dependencies]
rustial = { version = "0.9.2", features = ["gltf", "obj"] }
```

Rustial uses the stock crates.io `wgpu`, `naga` and Bevy crates; no `[patch]`
section is required. These problems in stock wgpu 30 and Bevy 0.20 are not
worked around:

- On DX12, shaders that copy `vertex_index` or `instance_index` into a variable
  apply the draw's base offset twice (fixed in Naga 31).
- The Bevy renderer may not recover after the GPU device is lost.
- On WebGL2, BGRA8 images fail to upload; create your images as RGBA8.
- Bevy may log a one-time unresolved-import warning for `mesh_bindings`.

- For Bevy apps, use Bevy 0.20 (Rust 1.97.1 or newer), enable `bevy-renderer`
  with `bevy-zstd-c` or `bevy-zstd-rust` (optionally with
  `default-features = false` to drop the standalone WGPU renderer), and add
  `RustialBevyPlugin`. The plugin owns the 3D camera; do not spawn another
  `Camera3d`.

## Quick Start

```rust
use rustial::MapBuilder;

// Build the map state.
let mut state = MapBuilder::new()
    .center(51.1, 17.0)    // Wroclaw, Poland
    .zoom(10)
    .viewport(1280, 720)
    .build();

// Advance one frame: select tiles and prepare layer output for a renderer.
state.update();
```

**The default Natural Earth raster source stops at zoom 6.** It is a global
overview, not a street/building basemap. Configure your provider URL/key for
local-scale maps and set an application-specific HTTP user agent; see
[attribution and tile sources](docs/guides/attribution-and-tile-sources.md).

## Feature Flags

| Flag | Default | Description |
|---|---|---|
| `wgpu-renderer` | yes | Pure WGPU renderer |
| `bevy-renderer` | | Bevy Engine renderer (no zstd backend or tonemapping LUTs; add one of the next two) |
| `bevy-zstd-c` | | Bevy zstd through `zstd-sys` plus tonemapping and SMAA LUTs; native apps |
| `bevy-zstd-rust` | | Bevy zstd through pure-Rust `ruzstd` plus the same LUTs; no C toolchain |
| `scena-renderer` | | Scena scene-graph renderer |
| `terrain-rgb` | | Built-in AWS / MapTiler / Mapbox terrain elevation sources (reqwest + image) |
| `geojson` | | GeoJSON vector file import through `rustial::data::open_dataset`, plus direct parsing support |
| `shapefile` | | Shapefile file/parts/ZIP import with DBF/CPG decoding and explicit CRS overrides |
| `style-json` | | MapLibre/Mapbox style JSON parsing, ingestion and compatibility audit, plus TileJSON parsing |
| `geopackage` | | GeoPackage vector layer import through `rustial::data::open_dataset`, with CRS/schema metadata, property projection, and WGS84/source-CRS spatial reads |
| `gltf` | | GLTF 3D model loading |
| `obj` | | OBJ 3D model loading |
| `disk-cache` | | On-disk tile cache |

## Examples

Bevy and WGPU examples build by default:

```bash
cargo run -p rustial-examples --bin bevy_basic
```

| Example | Shows |
|---|---|
| `bevy_basic`, `wgpu_basic` | Minimal map in each renderer. |
| `bevy_camera_switch` | Switching camera mode at runtime. |
| `bevy_flyto` | `fly_to` camera animation. |
| `bevy_terrain`, `wgpu_winit_terrain` | Terrain from real elevation data. |
| `bevy_flyto_terrain`, `bevy_flyto_terrain_ground`, `bevy_flyto_terrain_notile` | Camera flights over terrain. |
| `bevy_viz`, `wgpu_viz` | Visualization overlays. |
| `bevy_geojson_overlay` | Spatial overlays on the basemap. |
| `bevy_network_gpkg -- <file.gpkg>` | The first layer of your GeoPackage. |
| `bevy_model_placement -- <model.glb>` | Importing and placing a 3D model. |
| `wgpu_offline_tiles -- [tile_dir]` | A custom tile source reading local `{z}/{x}/{y}.png` files. |
| `scena_basic`, `scena_flyto` | Scena rendering; add `--no-default-features --features scena-examples`. |

## Documentation

| Document | Description |
|---|---|
| [`docs/README.md`](docs/README.md) | Index of all guides, references and development notes. |
| [`docs/status.md`](docs/status.md) | Current release state, architecture and known limits. |
| [`docs/roadmap.md`](docs/roadmap.md) | Open work only. |
| [`docs/reference/support-contract.md`](docs/reference/support-contract.md) | Supported sources, formats, layers, projections and cameras, their stability tier, enforcing tests, and release gates. |
| [`docs/guides/geographic-host-integration.md`](docs/guides/geographic-host-integration.md) | Metre-authored frames/models, viewport-local projection, pinned labels, Bevy routing, same-frame picking, and elevated camera targets. |
| [`docs/guides/route-line-rendering.md`](docs/guides/route-line-rendering.md) | Route-line casings, repeated direction arrows, and depth policies in both renderers. |
| [`docs/guides/attribution-and-tile-sources.md`](docs/guides/attribution-and-tile-sources.md) | Attribution overlay, application user-agent requirements, and the Natural Earth default's zoom-6 limit. |
| [`docs/migrations/v0.5.1-to-v0.6.0.md`](docs/migrations/v0.5.1-to-v0.6.0.md) | Bevy lighting-unit conversion, exposure defaults, and tonemapping. |
| [`crates/rustial-engine/README.md`](crates/rustial-engine/README.md#vector-dataset-import) | EPSG/WKT imports, uploaded bytes, Shapefile encoding/options, WGS84 extents, and map-independent local metres. |
| [`CHANGELOG.md`](CHANGELOG.md) | All notable changes by milestone. |

## Building

```bash
cargo build -p rustial             # WGPU facade
cargo test -p rustial-engine -p rustial-renderer-wgpu --all-features -j 1
cargo test -p rustial-renderer-bevy --lib --test host_api --test plugin_startup --test shader_sources --test parity_test -j 1
cargo test -p rustial --no-default-features --features bevy-renderer,wgpu-renderer -j 1
cargo test -p rustial --no-default-features --features scena-renderer,wgpu-renderer -j 1
cargo fmt --all -- --check
```

Scena enables glam's `scalar-math`, which is incompatible with Bevy's SIMD
reflect types when both resolve to the same glam release. Today Scena links
glam 0.32 and Bevy 0.20 glam 0.33, so `--workspace --all-features` builds, but
that depends on the two version lines staying apart. The
[CI workflow](.github/workflows/ci.yml) therefore covers all optional engine
features, examples, renderer tests, and Clippy in renderer-disjoint columns.

### Documentation feature matrix

docs.rs builds the `rustial` facade with the WGPU renderer and its supported
optional engine features. It does not enable `bevy-renderer`,
`scena-renderer`, or `cross-parity`, so the published facade docs do not
depend on the Bevy and Scena glam lines staying apart.

Dedicated published documentation is available separately:

- `rustial-renderer-wgpu`: WGPU-only renderer crate.
- `rustial-renderer-bevy`: Bevy renderer crate.
- `rustial-renderer-scena`: Scena renderer crate.

Build facade docs and CI checks with one of the renderer-disjoint feature
columns shown above rather than `--all-features`.

CI sets `CARGO_PROFILE_DEV_DEBUG=0`, `CARGO_PROFILE_TEST_DEBUG=0`, and
`CARGO_INCREMENTAL=0` so the full example matrix fits hosted-runner disks.
This removes debug symbols and incremental state, not assertions or tests.
Build caches use a separate `no-debug-` namespace to avoid restoring the old
large artifacts. Local development profiles remain unchanged.

## License

MIT — see [LICENSE](LICENSE).
