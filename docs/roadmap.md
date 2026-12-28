# Rustial Roadmap

Open work only, for Rustial 0.9.2. The current state is in
[status.md](status.md); supported surfaces and release gates are in the
[support contract](reference/support-contract.md). Completed phases and their
design notes are in the [archived roadmap](archive/roadmap-v1.md).

Status key: `NEXT` is the highest priority, `PARTIAL` means core pieces exist
but end-to-end integration is missing, `OPEN` means not started, `LATER` means
deliberately deferred.

## 1. Release robustness — `NEXT`

Rustial has a large surface, so release confidence depends on explicit gates
rather than broad "done" labels.

| Workstream | Remaining outcome | Status |
|---|---|---|
| Publication hygiene | 0.9.2 is prepared; the latest version on crates.io is 0.9.1. Rustial depends only on stock crates.io crates. Keep the tag, changelog and crates.io version identical for every release. | `PARTIAL` |
| Upstream fixes | None submitted yet. Propose the WebGL2 BGRA and `mesh_bindings` fixes, then the remaining device-loss gaps, to `bevyengine/bevy`, and a fallible `create_buffer_init` to `gfx-rs/wgpu`. The Naga HLSL base-instance bug is already fixed in Naga 31 and arrives when Bevy moves to wgpu 31. | `NEXT` |
| Support-contract traceability | Link every remaining stable claim in the README and crate docs to a test, example or the support contract. | `NEXT` |
| Public API panic policy | `MapBuilder::build()` documents its panic and `try_build()` returns the error. Audit the rest of the stable facade for undocumented panics. | `PARTIAL` |
| GPU/headless reliability | WGPU headless tests are tiered and gated in CI ([GPU test tiers](development/gpu-test-tiers.md)). Tier the Bevy headless tests the same way. | `PARTIAL` |
| CI availability | GitHub Actions has not run since December 2026 because of an account billing problem. Until that is resolved, `scripts/release.ps1 -Stage Validate` is the only enforced gate. | `NEXT` |

Acceptance:

- `scripts/release.ps1 -ContractOnly -Version <version>` and
  `-Stage Validate` pass for the version being published.
- CI passes on Linux, Windows and macOS.
- No "on par with MapLibre/Mapbox" claim is made without reproducible
  tile-pipeline evidence.

## 2. Renderer parity gaps — `PARTIAL`

| Item | Gap | Status |
|---|---|---|
| Style sprites | Both renderers draw host-registered sprite images; Rustial does not fetch or decode a style's `sprite` URL itself. | `PARTIAL` |
| Weather / precipitation | Engine config, style parsing and a WGPU particle pipeline exist. Bevy has no precipitation runtime or screen-space vignette. | `PARTIAL` |
| Raster particle / flow | Engine types and a WGPU pipeline exist. Bevy does not upload raster arrays or run particle advection. | `PARTIAL` |
| Line draping | Fill and generic vector batches drape onto terrain in WGPU; line batches still render directly in the opaque pass. | `PARTIAL` |
| Additional projections | Albers, Lambert, Equal Earth, Natural Earth and Winkel Tripel are implemented in the engine, with a segmented tile mesh generator. Renderer integration and projection-specific resampling remain. | `PARTIAL` |

Acceptance: each item has a draw-path test in both renderers. Compiling is
not evidence of parity.

## 3. Advanced features — `PARTIAL` / `OPEN`

| Item | Gap | Status |
|---|---|---|
| Custom GPU layer API | Bevy offers `PainterSet::CustomScene` for host ECS geometry and materials; there is no raw render-pass callback contract. | `PARTIAL` |
| Indoor mapping | Footprints, level state, a level filter and a Bevy floor picker exist. Indoor vector-tile parsing and wiring the picker to style re-evaluation remain. | `PARTIAL` |
| SVG icons | Bevy rasterizes SVG to RGBA or SDF textures; automatic atlas packing remains. | `PARTIAL` |
| Draco / meshopt | Compressed glTF is rejected; no decompressor is wired into the loader. | `OPEN` |
| Mapbox v3 style surfaces | `imports`, `config`, `featuresets` and top-level `models` are recognised but marked `planned` in the [compatibility matrix](reference/style-spec-compatibility.md). | `OPEN` |

Acceptance:

- Bevy rain and snow render at 60 FPS with configurable density.
- Bevy wind-flow visualisation animates on raster weather data.
- A host custom-layer callback draws arbitrary geometry in map coordinates.
- Indoor tiles select and display the correct floor.
- Placing 10,000+ symbols stays under 2 ms per frame.

## 4. Developer experience — `LATER`

| Item | Description |
|---|---|
| Debug overlays | Wireframe, tile borders and collision boxes. |
| GPU profiling | Per-pipeline timestamps via `wgpu` timestamp queries and a metrics export. |
| WebAssembly test suite | Run the full engine suite under `wasm32-unknown-unknown` and validate WebGPU in browsers. |
| Documentation site | mdBook or similar with guides, API reference, migrations and cookbook examples. |
| Style editor | Live-reloading style editor built on the public API. |
| Extension API | Trait-based extension points for custom sources, layers and controls. |

## 5. Code health

These changes are tracked separately from features and must not change
behaviour:

- Break up `WgpuMapRenderer::render_full` (about 1,570 lines in
  `rustial-renderer-wgpu/src/renderer/frame.rs`) into per-stage methods. The
  engine module layout, `vector_layer`, `style_json` and the WGPU `renderer`
  file splits are done.

## Non-goals

Simulation-specific KPIs, screen-space dashboards, application chart
abstractions and domain-specific legends belong in host applications.
Accessibility support is deferred until a web target needs it.
