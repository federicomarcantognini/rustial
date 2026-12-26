# Rustial 2.5D

A scientific-grade precision geospatial library written in pure Rust.

## Features

- **2.5D basemap** with full 3D rotation capability (pitch, yaw, zoom)
- **Orthographic and perspective cameras** with smooth animation and momentum
- **Cross-platform rendering** via WGPU (Vulkan, Metal, DX12, WebGPU)
- **Multiple renderers**: pure WGPU, Bevy Engine, and Scena scene-graph backends
- **Framework-agnostic engine** � embed in any application, no windowing dependency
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
| `rustial-renderer-bevy` | Bevy Engine renderer (behaviour-identical to WGPU) |
| `rustial-renderer-scena` | [Scena](https://github.com/johannesPettersson80/scena) scene-graph renderer |
| `rustial` | Public API — thin wrapper, `MapBuilder`, `MapHandle`, re-exports |

## Using Rustial in your project

Rustial is not published on crates.io yet. Depend on it from Git, pinned to a
release tag (see [`CHANGELOG.md`](CHANGELOG.md) for available versions and
breaking changes). Depend only on the `rustial` facade crate; renderers are
enabled through its feature flags and re-exported from it.

```toml
[dependencies]
rustial = { git = "https://github.com/federicomarcantognini/rustial.git", tag = "v0.9.0", features = ["gltf", "obj"] }

# Rustial ships fixed wgpu/naga/Bevy crates under `patches/`. Cargo never applies
# `[patch]` sections declared by dependencies, so applications must repeat this
# block. Keep every line on the same tag as the `rustial` dependency.
[patch.crates-io]
wgpu = { git = "https://github.com/federicomarcantognini/rustial.git", tag = "v0.9.0" }
naga = { git = "https://github.com/federicomarcantognini/rustial.git", tag = "v0.9.0" }
# Only with the `bevy-renderer` feature (Cargo warns about unused patches otherwise):
bevy_render  = { git = "https://github.com/federicomarcantognini/rustial.git", tag = "v0.9.0" }
bevy_pbr     = { git = "https://github.com/federicomarcantognini/rustial.git", tag = "v0.9.0" }
# Only when the application itself depends on these crates:
bevy_egui        = { git = "https://github.com/federicomarcantognini/rustial.git", tag = "v0.9.0" }
bevy_mod_outline = { git = "https://github.com/federicomarcantognini/rustial.git", tag = "v0.9.0" }
```

The repository is private: Cargo must fetch through the system `git` so your
GitHub credentials are used. Add this to the application's `.cargo/config.toml`:

```toml
[net]
git-fetch-with-cli = true
```

- For Bevy apps, use Bevy 0.20 (Rust 1.97.1 or newer), enable `bevy-renderer`
  with `bevy-zstd-c` or `bevy-zstd-rust` (optionally with
  `default-features = false` to drop the standalone WGPU renderer), and add
  `RustialBevyPlugin`. The plugin owns the 3D camera; do not spawn another
  `Camera3d`.
- To upgrade, change the tag on every line together and run `cargo update`.
- Do not depend on a moving branch (`branch = "main"`); builds would change
  whenever new commits are pushed.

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

**The default Natural Earth raster source stops at zoom 6.** It is a global
overview, not a street/building basemap. Configure your provider URL/key for
local-scale maps and set an application-specific HTTP user agent; see
[attribution and tile sources](docs/attribution-and-tile-sources.md).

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
| `geopackage` | | GeoPackage vector layer import through `rustial::data::open_dataset`, with CRS/schema metadata, property projection, and WGS84/source-CRS spatial reads |
| `gltf` | | GLTF 3D model loading |
| `obj` | | OBJ 3D model loading |
| `disk-cache` | | On-disk tile cache |

## Documentation

| Document | Description |
|---|---|
| [`docs/geographic-host-integration.md`](docs/geographic-host-integration.md) | Metre-authored frames/models, viewport-local projection, pinned labels, Bevy routing, same-frame picking, and elevated camera targets. |
| [`docs/route-line-rendering.md`](docs/route-line-rendering.md) | Route-line casings, repeated direction arrows, and depth policies in both renderers. |
| [`docs/migration-v0.5.1-to-v0.6.0.md`](docs/migration-v0.5.1-to-v0.6.0.md) | Bevy lighting-unit conversion, exposure defaults, and tonemapping. |
| [`crates/rustial-engine/README.md`](crates/rustial-engine/README.md#vector-dataset-import) | EPSG/WKT imports, uploaded bytes, Shapefile encoding/options, WGS84 extents, and map-independent local metres. |
| [`docs/attribution-and-tile-sources.md`](docs/attribution-and-tile-sources.md) | Attribution overlay, application user-agent requirements, and the Natural Earth default's zoom-6 limit. |
| [`docs/roadmap.md`](docs/roadmap.md) | Unified v1.0 roadmap: support contract (source families, formats, projections, camera modes), performance envelope, completed milestones, and open work items. |
| [`CHANGELOG.md`](CHANGELOG.md) | All notable changes by milestone. |

## Building

```bash
cargo build -p rustial             # WGPU facade
cargo test -p rustial-engine -p rustial-renderer-wgpu --all-features -j 1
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

MIT � see [LICENSE](LICENSE).
