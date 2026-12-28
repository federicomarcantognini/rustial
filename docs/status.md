# Rustial — Status

Current state of Rustial 0.9.1. Open work is in the [roadmap](roadmap.md);
supported surfaces and release gates are in the
[support contract](reference/support-contract.md). Past validation notes are
in the [validation log](archive/validation-log.md).

## Release

| Item | State |
|---|---|
| Version | Rustial 0.9.1, released on GitHub as `v0.9.1`. |
| crates.io | 0.9.1 published from tag `v0.9.1` (`rustial-engine`, `rustial-renderer-wgpu`, `rustial-renderer-bevy`, `rustial-renderer-scena`, `rustial`). Depends only on stock crates.io `wgpu`, `naga` and Bevy; no `[patch]` section. |
| Toolchain | Rust 1.97.1 (MSRV), Bevy 0.20, WGPU 30.0.2. |
| Release evidence | Each GitHub release carries the `scripts/release.ps1 -Stage Validate` record from `target/release-evidence/`. |
| CI | GitHub Actions is blocked by an account billing problem; local release validation is currently the enforced gate. |

## Architecture

| Area | State | Notes |
|---|---|---|
| Engine boundary | Stable | `rustial-engine` owns geospatial state and frame output and has no Bevy or WGPU dependency. |
| Renderers | Separate | Bevy and WGPU consume the same engine output; Scena is a separate optional backend. |
| Tile pipeline | Stable | Selection, source I/O, cache, retries, retained output and predictive prefetch. |
| Renderer parity | Partial | Both renderers draw placed and host-pinned labels, collision placement, dashed, cased and directional lines, depth policies, and strict-RMSE visualization updates. Remaining gaps are in the [roadmap](roadmap.md#2-renderer-parity-gaps--partial). |
| Default raster source | Limited | Natural Earth covers source zoom 0–6 only; detailed maps need a host-configured provider. |
| Vector ingestion | Implemented | EPSG/WKT/PROJ reprojection, byte/parts/ZIP imports, CRS and DBF encoding overrides, and WGS84 extent estimates. |
| Independent local metres | Implemented | WGS84 ECEF/ENU `LocalMetricFrame`, independent of the map and renderers. |
| Web | Implemented | Engine, facade and Bevy renderer build for `wasm32-unknown-unknown`; Bevy renders over WebGL2 and WebGPU. |

## Symbols and icons

The engine parses icon style fields, places style and host-submitted symbols,
and tracks sprite metadata. Both renderers draw host-registered RGBA and SDF
sprite crops and can draw dim copies when scene depth hides a pinned label.
Bevy accepts loaded texture handles; WGPU accepts decoded RGBA images. Hosts
load style sprite assets and register their resolved IDs.

## Dependencies

Rustial depends only on stock crates.io crates. These known problems in
stock wgpu 30 and Bevy 0.20 are therefore not worked around: the Naga HLSL
base-instance offset on DX12 (fixed in Naga 31), Bevy GPU device-loss recovery,
WebGL2 BGRA uploads and `mesh_bindings` load order.
