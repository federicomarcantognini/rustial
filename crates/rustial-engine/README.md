# rustial-engine

Framework-agnostic map engine for Rustial.

This crate contains the engine-side geospatial math, camera model, tile pipeline,
style/runtime orchestration, interaction state, and retained scene data shared by
all renderer backends.

See the workspace README for project-level usage and release notes.

## Bounds fitting and model loading

`MapState::try_fit_bounds` fits Web Mercator and equirectangular bounds using
the camera's actual perspective or orthographic frustum. It accounts for the
requested (or retained) bearing and pitch and places the projected bounds center
in the center of the padded viewport. `Contain` keeps every bounds corner
visible; `Cover` keeps the padded viewport's ground footprint inside the bounds.
The maximum-zoom cap takes precedence over `Cover`. Negative or excessive
padding, a required ground intersection outside the camera frustum, a zero-area
`Cover`, and experimental nonplanar projections return an error without changing
the camera.

The optional `gltf` loader resolves material textures through the validated
document's image IDs. It does not force the dependency's `allow_empty_texture`
feature, which changes `Texture::source()` incompatibly with Bevy's glTF loader.
The loader also handles missing image IDs when a consumer enables that feature.
Material tests run both with and without it; no feature-dependent API adapter
is needed.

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
functions. Building that target requires `clang` for sqlite-wasm-rs's SQLite
C shim.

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