# Support Contract

What Rustial promises to support, how stable each surface is, and which test
or check enforces each claim. A claim without an enforcing test does not belong
in this document.

Tiers:

- **stable**: covered by the semver policy; regressions block a release.
- **experimental**: public and tested, but behaviour or API may change in a
  minor release.

Section numbers in the *Enforced by* column refer to the section comments in
[`support_contract.rs`](../../crates/rustial-engine/src/contracts/support_contract.rs).
Those tests run in CI without a GPU.

## Source families

| Source | Style `type` | Tier | Enforced by |
|---|---|---|---|
| Raster tiles | `raster` | stable | §2, `all_source_kinds_have_stable_names` |
| Terrain (raster-dem) | `terrain` | stable | §2, §5 |
| GeoJSON (incl. clustering) | `geojson` | stable | §2 `geojson_source_round_trip` |
| Vector tiles (MVT) | `vector` | stable | §2 `vector_tile_source_round_trip` |
| Static image | `image` | stable | §2 |
| Video | `video` | stable | §2 |
| Canvas | `canvas` | stable | §2 |
| 3D models | `model` | stable | §2 `model_source_round_trip` |

## Data formats

| Format | Cargo feature | Tier | Enforced by |
|---|---|---|---|
| GeoJSON | `geojson` | stable | §3 `geojson_parser_all_geometry_types` |
| Shapefile | `shapefile` | stable | §3 `shapefile_parser_rejects_invalid` |
| glTF / GLB | `gltf` | stable | §3 `gltf_loader_rejects_invalid` |
| OBJ | `obj` | stable | §3 `obj_loader_triangle` |
| MapLibre/Mapbox style JSON | `style-json` | stable, per-property status in the [compatibility matrix](style-spec-compatibility.md) | `style_json` tests, `validate-style-compatibility-contract.ps1` |

Draco and meshopt-compressed glTF are rejected with an error (see the
[roadmap](../roadmap.md)).

## Style layers

`background`, `hillshade`, `raster`, `fill`, `line`, `circle`, `symbol`,
`fill-extrusion`, `heatmap`, `model` and the generic vector layer are
**stable**. Enforced by §4 and `style_document_assembles_with_all_stable_layer_types`.

## Projections and cameras

| Surface | Tier | Enforced by |
|---|---|---|
| Web Mercator | stable | §6, §8a–§8h |
| Equirectangular | stable | §6, §8a–§8c |
| Globe | experimental | §6, §8g |
| Vertical perspective | experimental | §6, §8a |
| Perspective and orthographic camera modes | stable | §7, §9 |

Additional conic and pseudo-cylindrical projections exist in the engine but
are not yet integrated into the renderers; see the [roadmap](../roadmap.md).

## Geospatial precision

All internal linear and world-space units are metres. §8 covers projection
round-trips, anti-meridian wrapping, high latitudes, large-world precision,
terrain sampling and tile selection invariants. §9 covers the camera-relative
origin and the `f64` → `f32` hand-off that both renderers rely on.

## Renderer parity

The WGPU and Bevy renderers consume the same engine output. Parity is enforced
by `crates/rustial/tests/cross_renderer_parity.rs` and each renderer's
`tests/parity_test.rs`. GPU-dependent tests are tiered in
[GPU test tiers](../development/gpu-test-tiers.md). Known renderer gaps are
listed in the [roadmap](../roadmap.md).

## Release gates

Every gate below runs in `scripts/release.ps1`; the contract gates also run in
CI and through `scripts/release.ps1 -ContractOnly`.

| Gate | What it enforces |
|---|---|
| Release contract enforcement | `scripts/internal/validate-release-contract.ps1` fails when crate versions, internal dependency pins, the changelog, `RELEASING.md`, [status.md](../status.md), the [roadmap](../roadmap.md), CI/release workflow gates, support-contract tests or the facade panic policy drift out of sync. |
| Style-spec compatibility contract | `rustial_engine::style_json` generates the matrix in [style-spec-compatibility.md](style-spec-compatibility.md); a unit test keeps that file byte-identical, and `scripts/internal/validate-style-compatibility-contract.ps1` checks the wiring. |
| Performance regression budget | Criterion benchmarks cover `mvt_decode`, `vector_tessellation`, `symbol_placement`, `tile_selection`, frame preparation, geometry predicates, raster-particle preparation and terrain meshes. CI compares each PR against its base at a 10% noise threshold; `scripts/internal/validate-performance-contract.ps1` guards the corpus. |
| Validation evidence | `scripts/release.ps1 -Stage Validate` writes the command set, platform, toolchains and results to `target/release-evidence/`, and the record is attached to the GitHub release. |
| Documentation examples | The README quick starts compile as doctests of the `rustial` crate. |
| Dependency posture | `cargo audit`, the MSRV (1.97.1) check and WebAssembly compile checks. |
