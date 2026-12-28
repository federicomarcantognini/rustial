# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.2] - 2026-12-28

### Changed
- Bevy debug files (`DebugConfig::log_file_txt`, `log_file_csv`,
  `log_file_jpg`) are now written to `target/rustial-debug` instead of
  `docs/debug`. Insert the new `DebugOutputDir` resource before adding
  `RustialBevyPlugin` to choose another directory.
- Reorganised `docs/`: `docs/README.md` indexes guides, reference,
  development notes, migrations and an archive. `roadmap.md` now lists open
  work only and `status.md` describes the current release only; the previous
  roadmap and validation log moved to `docs/archive/`. The new
  `docs/reference/support-contract.md` lists every support claim with the
  test that enforces it, plus the release gates.
- Removed the `bevy_egui` and `bevy_mod_outline` patches. No Rustial crate
  depends on them; applications that need them must maintain them separately.
  Drop those two lines from your `[patch.crates-io]` block.
- `CONTRIBUTING.md` now describes the current crates, branch, test commands
  and release process.
- `rustial-engine` now uses ordinary nested modules (`math`, `camera`,
  `formats`, `geometry`, `interaction`, `tiles`, `contracts`, `style`) instead
  of 54 `#[path]` attributes. Public paths such as `rustial_engine::mvt` and
  `rustial_engine::query` still resolve to the same items.
- Split `rustial-engine`'s `layers/vector_layer.rs` and
  `style/style_json.rs` into module directories with focused submodules
  (style, mesh, edits, symbol placement, tessellation, draping; sources,
  layers, ingestion, compatibility, values, expressions). Public paths are
  unchanged.
- Split the 10,151-line `rustial-renderer-wgpu` `renderer.rs` into a
  `renderer/` module with focused submodules (construction, resources, frame,
  passes, terrain, models, overlays, readback, caches and helpers). The public
  API is unchanged.

### Fixed
- The WGPU renderer no longer panics when the GPU device is lost while a
  buffer is being created: it uses its own non-panicking buffer initialization
  instead of `wgpu::util::DeviceExt::create_buffer_init`.
- Rustial no longer requires or carries the `patches/` overrides: it builds,
  renders and passes its tests with stock crates.io `wgpu`, `naga` and Bevy,
  and the workspace has no `[patch.crates-io]` section. Remove the Rustial
  `wgpu`, `naga`, `bevy_render` and `bevy_pbr` lines from your
  `[patch.crates-io]` block. See "Known limitations" for what they covered.
- The release scripts and `RELEASING.md` publish `rustial-renderer-scena`
  before `rustial`, which depends on it.
- The release contract fails when `docs/status.md` or `docs/roadmap.md`
  describe a different version, and the README quick starts are compiled as
  `rustial` doctests.
- Replaced code comments that cited a `docs/fix.md` that never existed with
  the reasoning itself, and fixed corrupted characters in several files.
- Added the `style-json` flag to the README feature table.
- The READMEs list the examples, the Scena renderer and the known upstream
  limitations, no longer claim full Bevy/WGPU parity, and the crate READMEs no
  longer link to files that are missing from crates.io.
- `scripts/release.ps1 -Stage Validate` now runs the Bevy renderer tests, and
  outside GitHub Actions GPU tests fail instead of skipping when no adapter is
  available.

### Removed
- The `assets/` test datasets. Tests now generate synthetic data, and the
  `bevy_network_gpkg` example takes the GeoPackage to open as an argument.

### Known limitations
Applications that used the `patches/` overrides lose these fixes, which stock
wgpu 30 and Bevy 0.20 do not include:
- On DX12, shaders that copy `vertex_index` or `instance_index` into a variable
  apply the draw's base offset twice. Fixed upstream in Naga 31.
- The Bevy renderer may not recover after the GPU device is lost.
- On WebGL2, BGRA8 images fail to upload; use RGBA8 images instead.
- Bevy may log a one-time unresolved-import warning for `mesh_bindings`.

## [0.9.1] - 2026-12-27

### Fixed
- WebGL2: BGRA8 image assets no longer fail to upload with
  `texSubImage2D: invalid format`. The patched `bevy_render` converts them to
  RGBA8 before upload, preserving colors and the sRGB setting.
- WebGL2: the patched `bevy_pbr` registers `mesh_bindings` before the first
  render extraction, so `tile_fog.wesl` no longer logs an unresolved import on
  startup.
- The README quick starts no longer import the removed `MapHandle`.

Applications must update their `[patch.crates-io]` entries for `bevy_render`
and `bevy_pbr` to `v0.9.1` to receive the WebGL2 fixes.

## [0.9.0] - 2026-12-26

### Removed
- `StyleValue<T>`, a second name for `Expression<T>`; style layer fields and
  constructors use `Expression<T>` directly.
- `initial_bearing`; use `bearing`.
- `WorldBounds::from_min_max`; use `WorldBounds::new`.
- `TileManagerCounters::cancel_no_longer_desired()` and
  `cancel_evicted_while_pending()`; read the `cancelled_stale_pending` and
  `cancelled_evicted_pending` fields.

### Changed
- The Bevy renderer's zstd backend is a feature: `zstd_c` (default) or
  `zstd_rust`, exposed by the facade as `bevy-zstd-c` and `bevy-zstd-rust`.
  The facade's `bevy-renderer` feature no longer selects one, so web builds
  need no C toolchain. Bevy's tonemapping and SMAA LUTs follow the zstd
  feature.

### Fixed
- The Bevy renderer runs on WebGL2: ground tile, terrain, and hillshade
  instance data moved from a vertex-stage storage buffer to a float texture.
  It also runs on browser WebGPU.
- Bevy terrain finds imagery from up to eight ancestor zooms, matching the
  WGPU renderer, so terrain finer than the raster source's maximum zoom is no
  longer left blank.
- Bevy raster drape: shaders no longer read mesh UVs that line and fill
  meshes lack. The drape camera skips tonemapping, the atlas uses an sRGB
  format, and the drape pipeline matches the main pass's depth format.

## [0.8.3] - 2026-12-21

### Fixed
- Tilted Perspective maps preserve raster coverage by keeping coarser tiles
  where finer tiles would exceed the layer's draw or cache budget. Selection
  follows the current view and respects each layer's source zoom range.

## [0.8.2] - 2026-12-21

### Fixed
- Tilted Parallel maps retain coarse raster coverage across the rotated
  viewport while refining tiles near the camera target within budget.
- Bounds-based tile selection keeps tiles nearest the map target before
  applying cache and draw limits.

## [0.8.1] - 2026-12-19

### Added
- Public `AttributionRoot` marker for distinguishing the attribution panel's
  root from host UI targeting the same camera.

### Fixed
- `rustial::bevy` now directly exports `GeoUiMarker`, `GeoUiLabelRef`, and
  `GeoUiMarkerOccluder`.
- Geographic UI markers no longer mark unchanged layout, visibility, or
  camera-target components as modified, and hide when `UiScale` is invalid.

## [0.8.0] - 2026-12-19

### Added
- Data-driven vector stroke color, width, and opacity, with explicit
  `Srgba` and `LinearRgba` constructors for authored colors.
- Geographic conversion from and to a Bevy `GeoFrame`'s local coordinates,
  inherent vector-layer names, and prefix-based layer removal.
- Pickable Bevy UI markers anchored to geographic points, with optional
  map-label collision binding and anchor occlusion.
- Line dash sequences, round dash caps for dotted strokes, ground-metre
  widths, and host-controlled playback time for animated dash flow.
- Optional screen-facing, constant-size route arrows in Bevy and WGPU.

### Changed
- **Breaking:** `VectorLayer::style` is now private. Read it with `style()` and change it
  with `set_style()` or `style_mut()`; both invalidate cached tessellation.
- **Breaking:** Callers using public struct literals for `VectorStyle`,
  `VectorMeshData`, `LineStyleLayer`, `MapLabel`, or `SymbolCandidate` need to
  initialize the new fields; prefer the constructors where available.
- `VectorLayer::data_generation()` and the new `style_revision()` are
  process-unique revisions instead of per-layer counters starting at zero.

### Fixed
- Replacing a vector layer with a new layer of the same name no longer reuses
  the previous layer's cached geometry on the async pipeline, so every feature
  of the replacement draws.
- Style and paint-expression changes now re-tessellate vector layers on both
  the sync and async pipelines, including streamed per-tile buckets.
- Style-document updates of a vector layer now always replace its features and
  invalidate cached geometry.

## [0.7.0] - 2026-12-18

### Added
- Host-authored `MapLabel` layers for map-anchored, screen-sized labels with
  optional renderer-registered icons, shared symbol collision placement,
  z-order and configurable dim copies when scene geometry occludes them.
- Route-line casing, repeated direction arrows and explicit depth policies.
  Engine tessellation is shared by Bevy and WGPU, including arrows on dashed
  lines and always-on-top rendering.
- `MapStateResource::geo_to_viewport` for map-viewport-local logical pixels;
  `geo_to_screen` continues to use render-target-relative logical pixels.
- A Bevy lighting-unit migration note covering the 0.6.0 intensity change,
  exposure default and tonemapping.

### Changed
- **BREAKING:** public `PlacedSymbol`, `VectorStyle`, `VectorMeshData` and
  `LineStyleLayer` struct literals must account for the new symbol-occlusion
  and route-line fields. Existing constructor calls remain unchanged; use
  `..Default::default()` for struct literals where the type supports it.

## [0.6.0] - 2026-12-18

### Added
- Construction grid for CAD content on the map. `ConstructionGrid` describes a
  shader-drawn plane grid anchored at a `GeoCoord` with a heading and an
  `AltitudeMode`. You set its unit, subdivisions, minimum on-screen spacing,
  line width, minor/major/axis colours, horizon fade and depth policy.
  `MapState::try_set_construction_grid` adds or updates it as a named layer.
  Levels fade in and out per pixel from screen-space derivatives, so the grid
  looks endless, does not shimmer, and costs the same at any zoom. The grid
  works from below the ground in subsurface orbit. The WGPU and Bevy renderers
  draw it identically. `MapState::construction_grid_spacing_at` returns the
  spacing visible under a screen pixel, plus a snapped local position, using
  the shaders' level rule, so snapping can match the drawn lines.
  `Camera::far_distance` exposes the far plane distance.
- Bevy lighting defaults now provide stronger ambient fill and calibrated
  directional illuminance so lit white geometry retains distinct face shades.
  `RustialBevyConfig` exposes camera exposure and tone mapping. Engine lighting
  supports configured directional fill lights, and the public
  `RustialDirectionalLight` marker identifies Rustial's sun.
- Bevy applies `ShadowConfig` cascade count, map resolution, normal bias and
  maximum distance to Rustial's sun. Bevy's standard shadow path has no
  per-light fractional shadow opacity, so `ShadowConfig::intensity` can only
  disable shadows at zero; nonzero values use Bevy's native shadow strength.
- The Bevy host API now provides `MapStateResource::ground_point` and
  `pixels_per_metre`, plus `GeoFrame` local/world and ray conversions based on
  the current camera-relative scene frame.

## [0.5.1] - 2026-12-17

### Fixed
- Bevy no longer rewrites every cached tile material each frame. Terrain,
  raster tiles and hillshade share one GPU uniform for camera, atmosphere,
  lighting and drape parameters. Texture-only materials use mesh instance
  data for terrain reconstruction, fallback cropping and fades. Camera pans
  no longer rewrite terrain bounds. Circle batches reuse one material across layers.

## [0.5.0] - 2026-12-16

### Added
- Large vector datasets: GeoJSON FeatureCollections parse incrementally, avoiding
  a document-wide JSON value tree. `LayerReader::read_for_view` with
  `ViewReadOptions` returns only the features inside the viewport, from an
  in-memory spatial index, with stable source-row identities
  (`ViewportFeatureSource`), screen-tolerance geometry simplification, and
  zoom-dependent point clustering. Hosts can load every record for listing
  and render only what is on screen at the right level of detail.
- Subsurface orbit for inspecting models below the terrain: a `max_pitch` above
  90° (up to 180°) lets the camera rotate below the target horizon and look up
  at the ground. `Camera::ground_pitch()` and `MAX_GROUND_PITCH` give the
  mirrored above-ground pitch used for tile selection, LOD, fog and far planes.
- `MapState::set_ground_translucency` with `GroundTranslucency` renders the
  terrain and basemap with separate front- and back-side opacity, so subsurface
  content stays visible through the surface. The WGPU and Bevy renderers draw
  the ground double-sided and blend it over opaque 3D content.

### Changed
- **BREAKING:** the Bevy `FogUniforms` block gains a `ground_translucency`
  field. Code that builds it with a struct literal must set the field or use
  `..Default::default()`.
- With subsurface orbit enabled, the Bevy camera no longer lifts the eye above
  the terrain, so it can pass through the surface.

### Fixed
- The Bevy hillshade overlay now reads its fog and hillshade uniforms at the
  correct offsets. Its shader struct was missing `loading_color`, which shifted
  every later field by one slot.
- Cloning a GeoJSON or Shapefile dataset for batched reads now shares the
  immutable feature store instead of cloning every feature.
- Batched reads now retain WGS-84 viewport filters between batches.
- Engine, WGPU and Bevy API documentation builds without rustdoc warnings
  (broken and private intra-doc links resolved).

### Validation
The full `scripts/release.ps1 -Stage Validate` gate passed locally on Windows
with Rust 1.97.1: native and WASM builds, Clippy with `-D warnings`, rustfmt,
rustdoc, MSRV checks and `cargo audit` (two allowed unmaintained advisories).
Test results: 1,829 all-feature engine tests, 155 Bevy unit tests, and WGPU and
Bevy headless GPU render tests, including new subsurface-orbit renders. This
release is available as a Git tag, not on crates.io.

## [0.4.0] - 2026-12-15

### Added
- Indoor building footprints and floor-level filters, with a Bevy floor picker.
- Bevy cooperative gestures, SVG and sprite-sheet icon registration,
  a custom-scene scheduling set, and performance trace snapshots.
- Projection-aware tile grid meshes for renderer and host integrations.

### Changed
- **BREAKING:** MVT `$id` values are exact decimal strings rather than floating-point
  numbers. In queries and feature state, the intrinsic MVT ID takes precedence
  over attributes named `id` or `feature_id`.
- **BREAKING:** `RustialBevyConfig` is no longer `Clone`: the previous clone silently
  dropped its terrain configuration. Construct a config for each plugin instance.
- **BREAKING:** obtain `LayerInfo` from `Dataset::layers()` instead of constructing
  it with a struct literal. It now stores the imported WGS84 bounds internally.
- **BREAKING:** update exhaustive matches on `BoolExpression` (indoor level),
  `PainterPass` and `PainterSet` (custom scene), and `SymbolIconTextureError`
  (SVG errors).

### Fixed
- MVT vertices now inverse-project fractional Web Mercator tile coordinates,
  fixing latitude drift away from tile edges.
- GeoJSON and Shapefile bounds filters retain the original coordinate space,
  including projections whose geographic extrema occur inside the query.
- Stacked raster sources composite in layer order using pixel alpha and layer
  opacity. Renderers refresh imagery when pixels change at the same XYZ tile.
- Box selection is independent of drag direction, and terrain ray intersections
  no longer depend on direction-vector magnitude.
- Tile request budgets avoid integer overflow and continue serving sources when
  scheduling weights are zero.

## [0.3.2] - 2026-12-15

### Added
- Public `MapState::animate_rotate`, `stop_camera_animation`, and fallible
  `try_ease_to` / `try_fly_to` APIs for rotation-only smoothing, interruption,
  and explicit camera-animation validation.

### Fixed
- `ease_to` and `fly_to` preserve orbit-target altitude, including at the
  animation endpoint and on globe projections. Omitted center and zoom
  properties no longer rewrite the current camera pose.
- Camera input cancels an active transition, and zero-delta camera refreshes
  no longer advance animations or alter motion tracking.

## [0.3.1] - 2026-12-14

### Added
- General pure-Rust EPSG/WKT1/WKT2/PROJ dataset reprojection, including the
  requested European grids; reusable compiled forward/inverse `CrsTransform`.
  EPSG codes absent from the bundled catalogue fall back to the source WKT/PROJ.
- GeoJSON/Shapefile/ZIP upload-byte opening, Shapefile companion buffers,
  explicit CRS/DBF encoding options, CPG decoding, and bounded multi-layer ZIP
  imports. GeoPackage WKT2 metadata is honored when available.
- Metadata-only WGS84 layer extent estimates and map-independent
  `LocalMetricFrame` geographic/ECEF-ENU metre conversion.
- Engine geographic local metre frames and inverse usage, plus Bevy `GeoFrame`
  roots with Z-up/Y-up children and projection-correct full transforms.
- Current-frame Bevy `screen_ray` and render-target logical viewport helpers;
  planar geographic ray picking at an absolute altitude.
- `MapState::set_camera_orbit` places the camera from an ENU-metre eye offset.
- TileJSON/style attribution propagation and opt-in Bevy attribution overlay.
  Named Natural Earth source preset, documented zoom-6 limit, and a real
  versioned library user agent (applications must supply their own identity).
- Bevy renderer draws the engine's placed text labels: a new
  `VectorSymbolTextMaterial` samples an R8 SDF `GlyphAtlas` texture with the
  same fill/halo composite as WGPU's `symbol.wgsl`. Glyphs come from the
  replaceable `SymbolGlyphProvider` resource (default
  `ProceduralGlyphProvider`). Labels are drawn by one `SymbolTextEntity` mesh,
  which is rebuilt only when the label content or glyph set changes.
- Bevy renderer draws placed sprite icons through `SymbolIconProvider`,
  including host-provided sprite-sheet crops, RGBA textures, and SDF tinting.
  The WGPU renderer adds the same draw path for host-registered decoded RGBA
  images, with texture sharing, sprite crops, and SDF tinting. Sprite
  fetching/decoding remains host-owned.
- The required Bevy GPU gate now verifies that vector fill, solid and dashed
  lines, text, circles, and symbols change rendered pixels, and that dashed
  output differs from solid output. A no-GPU test parses every embedded WESL
  shader source.

### Changed
- Reorganized Rustial engine sources into camera, formats, geometry,
  interaction, tiles, and contracts directories without changing module paths.
- Updated the live status and roadmap to distinguish renderer parity from
  style parsing support.

### Fixed
- GeoJSON coordinates are checked in all builds instead of relying on debug
  assertions. Document-level legacy CRS declarations are reprojected.
- GeoPackage import works on `wasm32-unknown-unknown` and is tested inside a
  WebAssembly runtime. WKT conversion is now an engine module vendored from
  `proj4wkt` 0.2.0 without that crate's unconditional
  `#[wasm_bindgen(start)]` export, which collided with host start functions
  and test harnesses. Reprojection is likewise vendored from `proj4rs` 0.3.1
  without its always-on JS exports (`Projection`, `Point`, `transform`,
  `add_nadgrid`). Criterion is now a native-only dev-dependency.
- Shapefile DBF overrides now take precedence over CPG and even unknown header
  code-page marks, using Shapefile 0.9 and DBF 0.8.
- `MapBuilder::build()` no longer silently builds from defaults after invalid
  input; it reports the validation error by panicking, while `try_build()`
  remains the non-panicking path.
- Model placement now applies the projection's local horizontal metric basis;
  vertical offsets stay physical metres, consistent with terrain.
- Camera targets retain absolute altitude. Ray/terrain intersections subtract
  the full scene origin, including altitude.
- Bevy viewport synchronization and window input now respect camera viewport
  size, offset, target DPI, and window ownership instead of the full window.
- Bevy line shader (`vector_line.wesl`) now applies the layer's dash/gap
  lengths and the cap/join and edge anti-aliasing. Previously every
  non-draped line rendered solid. Line meshes carry a new
  `ATTRIBUTE_LINE_DATA` vertex attribute (normal, distance, cap/join flag).

### Removed
- **BREAKING:** removed `rustial-geo` and the `rustial::geo` re-export.
  Rustapp's local planar geometry helpers now live in `rustapp-geometry`;
  other consumers can use `geo` directly. Rustial's geographic geometry
  API (`rustial::geometry`) is unchanged.
- **BREAKING:** the tile-pipeline debug regression harness: the engine
  `regression` module and its `TilePipeline{Regression,Certification}*`
  re-exports, `rustial_renderer_bevy::debug_regression` (and its
  `rustial::bevy` re-export), and the `bevy_debug_regression_check` example.
  They graded a git-ignored `docs/debug/` capture, so their tests only ever
  ran against hard-coded fallback rows. The debug HUD can still write CSV
  captures.
- Stale `docs/reconciliation-plan.md`, the copied upstream `docs/scena/`
  guides, and the committed SQLite `-shm`/`-wal` sidecars
  (sidecars are now ignored).

## [0.3.0] - 2026-12-12

### Changed
- **BREAKING:** upgraded the renderer stack to Bevy 0.20.1, WGPU/Naga 30.0.2,
  glam 0.33, `bevy_egui` 0.43 and `bevy_mod_outline` 0.14. The MSRV is now
  Rust 1.97.1 (required by Bevy 0.20).
- **BREAKING (consumers):** the `[patch.crates-io]` block shrinks to six
  entries (`wgpu`, `naga`, `bevy_render`, `bevy_pbr`, `bevy_egui`,
  `bevy_mod_outline`); remove the `bevy_reflect` line, which Bevy 0.20 no
  longer needs. All six patches were re-ported onto the new upstream releases;
  WGPU 30 upstreamed the fallible mapped-range API, so the WGPU patch now only
  hardens `create_buffer_init` and pins the companion Naga release.
- Engine and renderer camera matrices use glam 0.33's explicit
  `glam::dcamera::rh::{view, proj::directx}` constructors instead of the
  deprecated `DMat4::{look_at_rh, perspective_rh, orthographic_rh}`.
- `scena` is constrained to `~1.7`: scena 1.8+ enables gltf's
  `allow_empty_texture`, which breaks `bevy_gltf` 0.20 under feature
  unification. scena keeps its own unpatched WGPU 29 / glam 0.32 stack, so the
  Scena backend does not receive the vendored HLSL and device-loss fixes.
- WGPU renderer frame readback now treats a failed `get_mapped_range` (WGPU 30
  `Result`) as a dropped frame instead of panicking.
- Bevy renderer shaders were translated from the naga_oil dialect to WESL
  (`src/shaders/*.wesl`), as Bevy 0.20 removed naga_oil. Embedded shaders are
  now registered before the material plugins, because Bevy 0.20 loads
  material shaders while those plugins are being built.

### Fixed
- WGPU solid and pattern line shaders read their dash/width parameters from a
  field of the frame-global uniform that actually holds the hillshade highlight
  colour, so every line rendered as a 1 m dash / 1 m gap stipple. Line style now
  lives in a per-batch `LineStyleUniform` (group 1).
- WGPU shared-grid terrain and hillshade sampled their atlas pages with
  tile-local UVs, so only a sliver of each tile's imagery was visible. The
  per-tile terrain uniform now carries an `atlas_uv_rect` (parent-fallback
  region composed with the atlas slot) that is part of the bind-group cache
  identity. The hillshade and terrain-data passes also honour the DEM
  `elev_region` and height clamp so they displace the same surface as the
  colour pass.
- Basic symbol markers (`VectorStyle::symbol` without text or icon) were drawn
  by Bevy but silently dropped by WGPU. WGPU now draws them with a dedicated
  non-depth-writing marker pipeline. Symbols with `symbol_text_field` or
  `symbol_icon_image` no longer tessellate marker quads, so they render only
  through placed symbols (labels no longer get a box behind them in Bevy).
- The cross-renderer parity tests compared WGPU output against Bevy's CPU-side
  render-target buffer, which never contained the rendered frame. The Bevy
  harness now drives a winit-less app headlessly, reads the frame back from the
  GPU, and installs the test scene after the plugin's camera seeding. The tests
  run on every platform again, including Windows.
- The Bevy grid-scalar overlay used a non-existent WGSL `isNan` builtin, and
  the hillshade overlay used `Vertex` without importing it, so neither pipeline
  compiled. Both shaders now compile; NaN cells are detected with `value != value`.
- The Bevy map camera disables deband dithering, which Bevy 0.20 rejects
  alongside `Tonemapping::None`.

## [0.2.0] - 2026-12-11

### Changed
- **BREAKING:** replaced the owned `ModelMesh`/`ModelInstance` model contract
  with shared immutable `ModelAsset`, scene/node/geometry primitive data,
  independent `ModelPlacement` values, and engine-prepared camera-relative
  primitive draws. glTF import now preserves all meshes, primitives, materials,
  images, scenes, nodes, and transforms; OBJ import preserves all models/groups
  and resolves MTL and texture resources. Missing resources, unsupported
  geometry extensions, malformed geometry, and non-finite data are rejected.
  IFC is explicitly unsupported at the format import boundary.
- **BREAKING:** replaced `VincentyConvergenceError` with `GeodesicError`
  (`NonFiniteInput`, `DidNotConverge { iterations }`). `geodesic_distance*` and
  `geodesic_destination*` now reject NaN/infinite inputs up front instead of
  reporting them as convergence failures.
- Expanded `rustial-engine` hot-path benchmarks with streamed vector query-load,
  polygon validation scaling, and repeated line-label metric-reuse scenarios.
  Bench runs now separate streamed `update` from `query` cost, emit sparse/broad
  query-result counts and selectivity against total visible features, and report
  measured line-label cache hits/misses/evictions for regression/perf review
  without changing engine runtime behavior.

### Fixed
- Geodesic longitude wrapping is now O(1) (`rem_euclid`) instead of iterative
  ±360° loops, so very large finite longitudes no longer stall the solvers.
- Feature picking hit tolerances now use a local ground-meter frame, and planar
  ring/box tests unwrap longitude around the query or antimeridian. Queries
  outside the supported Web Mercator latitude range return no hit.
- Terrain raster-ancestor lookup now walks the quadtree parent chain to zoom 0,
  so zoom-22 terrain tiles can correctly find loaded zoom-0 raster ancestors.
- Streamed feature queries now deduplicate with source/layer and stable feature
  IDs instead of formatting geometry debug strings. Multi-geometry hit testing
  matches component references without temporary geometry allocations.
- Streamed vector tile query payloads now build a per-tile spatial shortlist
  grid at payload-build time. Box queries visit only intersecting grid cells
  (plus conservative spill features) before exact geometry predicates.
- Streamed payload index candidate deduplication now uses a sparse per-query
  index set sized to visited cells/candidates, removing the prior full-feature
  `Vec<bool>` allocation/clear cost for every indexed payload query.
- Line-label text-run metrics now use a bounded global cache keyed by
  transformed text and shaping inputs, so repeated candidate-generation calls
  reuse measurements across frames instead of rebuilding per-call caches.
- Line-label text metrics are now retained in 16 independent bounded cache
  shards. Cache hits refresh per-shard LRU recency, while candidate
  measurements run outside cache locks and concurrent label work is distributed
  across independent shards instead of serialized by one process-wide mutex.
- WGPU vector batch cache identity now fingerprints full live mesh content at
  cache-key generation time, preventing stale GPU batch reuse when callers
  mutate public mesh fields without refreshing precomputed mesh fingerprints.
- WGPU vector-batch cache-key generation now hashes live mesh payload content
  on every key build. This removes periodic revalidation windows so in-place
  mesh edits invalidate cached GPU batches immediately.
- WGPU tile, vector, symbol, terrain, and visualization cache keys now retain
  exact camera-origin f64 bits instead of quantizing origins to centimeters.
  Sub-centimeter origin shifts invalidate camera-relative GPU geometry and
  uniforms without relying on lossy integer conversion.
- WGPU model mesh/material and transform caches now pair compact fingerprints
  with exact content identities. GPU reuse requires both a fingerprint match
  and exact geometry/material/transform equality, preventing hash collisions
  or mutated mesh fields from returning stale GPU resources.
- Fallback feature IDs now use an explicitly versioned FNV-1a encoding over
  length-delimited little-endian bytes. Intrinsic `id`/`feature_id` properties
  remain preferred; fallback 64-bit hashes can collide and callers must treat
  them as identifiers rather than uniqueness guarantees.
- Fetch-pool force cancellation now keeps cancelled transports counted as
  in-flight until their real completion. Ghost responses are discarded, queued
  work cannot exceed the physical concurrency limit, and re-enqueuing the same
  URL restores the existing logical request without a duplicate transport.
- Fetch-pool queues are now bounded. `new` uses a 1024-request pending capacity;
  `new_bounded` defines an explicit capacity. `enqueue` returns `false` and
  leaves existing work unchanged when overload is reached, while a capacity of
  zero rejects all pending admissions.
- docs.rs now builds the `rustial` facade using the supported WGPU feature
  column instead of incompatible `all-features` unification. Bevy and Scena
  retain separate dedicated renderer documentation crates.
- Polygon antimeridian box broad-phases now retain crossing longitude ranges,
  preventing wrapped `min_lon > max_lon` rings from rejecting real hits.
- Fetch-pool lock acquisition no longer permits a known/cancelled lock-order
  cycle. Queue rejection is propagated through pooled tile sources, which clear
  rejected pending markers so tiles remain retryable.
- Geometry validation now uses segment AABB rejection and sweep-line candidate
  phases for ring self-intersections and ring-to-ring checks. The sweep active
  set is now also ordered by min-latitude so each edge probes only overlapping
  latitude intervals before exact tests. This reduces typical candidate checks,
  but highly overlapping inputs can still approach quadratic behavior.
- Vector-layer feature payloads are no longer publicly mutable. Feature updates
  now go through layer APIs that rebuild the geographic shortlist grid, and
  point/box picking uses that grid before exact predicates.
- WGPU vector-batch caching now fingerprints render-affecting mesh content
  (including data generation) plus projection/origin, preventing stale cached
  batches when geometry/style changes keep vertex/index counts unchanged.
- Vector mesh cache fingerprints are now computed once during mesh build and
  stored on `VectorMeshData`, so WGPU vector-batch cache keys no longer hash
  full mesh payloads every frame.
- WGPU symbol atlas/batch cache keys now include a glyph-provider revision.
  Swapping glyph providers bumps the revision and forces deterministic atlas
  and symbol-geometry rebuilds for unchanged text inputs.
- WGPU model transform cache identity now hashes the exact camera-origin bits
  used by transform generation, so sub-centimeter origin shifts invalidate
  cached transforms instead of reusing stale matrices.
- WGPU symbol rendering now retains glyph atlas uploads and symbol GPU batches
  across frames. Atlas uploads are invalidated only when glyph dependencies
  change; symbol batch rebuilds are keyed to symbol/layout/camera inputs.
- Async covering-tile recompute now keeps raster/vector tile selection on a
  safe view-based fallback while the first (or next) covering result is still
  in flight, instead of selecting from an empty bootstrap covering set.
- Geodesic inverse/direct solvers now fall back to a robust spherical path
  when Vincenty does not converge (notably near antipodes), avoiding hard
  convergence failures on finite global-coordinate inputs.
- Polygon point-in-ring hit tests now stream ring edges directly in a reusable
  local ground frame, removing per-query projected-ring allocations while
  preserving antimeridian-aware local distance semantics.
- Async vector dispatch now memoizes per-source feature-state snapshots within
  a frame, avoiding repeated HashMap filtering/cloning when multiple layers
  share the same feature-state source.
- Async decoded-tile promotion now avoids cloning the full decoded response
  vector when only one tile layer is active, and moves the original payload
  into the final layer when multiple tile layers are present.
- Streamed vector dispatch now skips per-payload bucket-miss scans when layer
  data is already dirty/changed, and hoists stable key fields out of payload
  loops to reduce repeated work in async dispatch hot paths.
- Async vector dispatch/collection now memoizes per-source feature-state
  generation values per frame, avoiding repeated source-generation lookups
  when multiple layers share the same feature-state source.
- Streamed vector payload fallback feature ids now use the same stable
  query-time fingerprinting contract as non-streamed features, restoring
  cross-tile deduplication for rendered/source feature queries.
- Removed unused Cargo patch overrides for `bevy_egui` and
  `bevy_mod_outline`, eliminating persistent "patch not used" warnings during
  workspace validation.
- WGPU model transform caching now fingerprints the full transform inputs
  (altitude, altitude mode, heading/pitch/roll, projection mode, and resolved
  terrain-relative altitude), preventing stale model transforms when those
  values change without mesh-count changes.
- Streamed picking/source queries now build and reuse per-feature and per-tile
  conservative geographic bounds in retained tile payloads, so point/box
  queries shortlist streamed candidates before exact geometry predicates.
- WGPU model mesh/material caches now enforce explicit byte budgets with
  end-of-frame LRU eviction, and expose model-cache diagnostics (bytes,
  entry counts, and per-frame eviction counts) for tuning and monitoring.
- Line-label candidate spacing now uses cached text-run metrics keyed by
  transformed text/font/style inputs, with an optional text-shaping path
  (`text-shaping` feature + global shaping registry) and a deterministic
  fallback estimate when shaped metrics are unavailable.
- Bevy generic vector fallback rendering now uses a dedicated
  `VectorGenericMaterial` shader that consumes mesh `ATTRIBUTE_COLOR`,
  restoring per-vertex colour parity with engine vector meshes instead of
  a uniform fallback tint.
- Box feature queries now preserve wide viewport longitude spans using a
  world-space longitude-span hint, preventing low-zoom screen boxes from
  collapsing into antimeridian complements.

## [0.1.0] - 2026-09-14

### Changed
- Updated the renderer stack to Bevy 0.19, WGPU 29.0.3, and Rust 1.95.
- **BREAKING:** reorganized `rustial` into a curated host API — namespaced modules
  (`camera`, `layers`, `geometry`, `style`, `tile`, `terrain`, `visualization`,
  `picking`, renderer modules) plus an `engine` escape hatch — and decomposed the
  `MapState` god object into submodules.
- Renamed the `rustgeo` crate to `rustial-geo`.
- Reworked CI and the release checklist onto a buildable, renderer-disjoint
  feature-column matrix (renderer-independent core, Bevy + wgpu, scena + wgpu).
  A single `--workspace --all-features` build is impossible — the `scena` renderer
  forces glam `scalar-math`, incompatible with Bevy's reflect types under feature
  unification — so `.github/workflows/ci.yml`, `scripts/release.ps1`,
  `RELEASING.md`, and both contract validators validate every feature across the
  three columns instead.

### Added
- Required GPU render gate: the WGPU headless render tests run under Mesa lavapipe
  with `RUSTIAL_REQUIRE_GPU=1` so they execute rather than skipping silently on
  adapterless runners. Tests are categorized (`required` / `flaky-with-owner` /
  `allowed-to-skip`) in `docs/gpu-test-tiers.md`.

### Fixed
- The gltf loader is robust to the `allow_empty_texture` feature (Cargo unifies it
  in via `scena`), so `--features gltf` compiles in every column.
- The style-spec audit fixture test is self-contained — no gitignored
  `resources/mapbox-gl-js` checkout dependency.
- The facade `bevy` dev-dependency is gated behind `cross-parity` so the scena
  column builds and tests without a conflicting Bevy in-graph.

## [0.0.1] - 2026-04-02

### Geospatial Correctness
- Added engine-level validation tests in `crates/rustial-engine/src/support_contract.rs` covering stable projection round-trips, anti-meridian wrapping equivalence, high-latitude Mercator finiteness, large-world meter-scale precision, and terrain elevation sampling.
- Added renderer-path precision validation tests in `support_contract.rs` covering camera-relative origin consistency, view-projection matrix f64?f32 conversion fidelity, tile and model vertex camera-relative positioning, cross-projection/cross-mode matrix finiteness, scene-origin quantisation stability, and elevation data f32 fidelity.
- Added `crates/rustial-engine/src/precision_invariants.rs` documenting all meter-based precision invariants across engine and renderer paths: internal units, f64/f32 separation, camera-relative rendering, projection round-trip guarantees, anti-meridian handling, high-latitude behaviour, large-world numeric stability, terrain elevation, scale factor, tile coordinate contract, and renderer parity contract.
- Roadmap section 5.2 (Precision and geospatial correctness) is COMPLETE.

### Support Contract
- Added `docs/roadmap.md` §1 defining the explicit `v1.0` support contract for source families, data-format parsers, style-layer types, terrain sources, projection modes, camera modes, and renderer parity with stable/partial/experimental tier classifications.
- Merged `docs/supported_formats.md` and `docs/performance.md` into the unified `docs/roadmap.md`.
- Added `crates/rustial-engine/src/support_contract.rs` with 36 engine-level validation tests exercising every stable claim in the support contract document.
- Roadmap section 8.4 is COMPLETE.

### Async Data Pipeline
- Added `crates/rustial-engine/src/async_data.rs` implementing the MapLibre/Mapbox web worker-equivalent architecture.
- Added `DataTaskPool` trait (executor-agnostic) and built-in `ThreadDataTaskPool` (std::thread-based).
- `AsyncDataPipeline` dispatches terrain mesh generation and vector tessellation to background tasks with per-key cache deduplication (`TerrainCacheKey`, `VectorCacheKey`).
- Symbol candidates produced as by-product of vector tasks; collision placement remains on main thread.
- `MapState::set_task_pool()` / `clear_task_pool()` / `has_async_pipeline()` public API surface.
- `data_update_interval` throttle bypassed when async pipeline is active.
- 11 tests covering dispatch/receive, deduplication, cache-hit prevention, pruning, generation tracking, end-to-end MapState integration, and sync fallback.
- Roadmap section 5.3 is COMPLETE.

### Per-Tile Vector Bucket Partitioning
- Added `VectorBucketKey` composite cache key (`layer_id + tile + generation + projection`) for per-tile vector tessellation caching, matching MapLibre's per-tile bucket architecture.
- Added `partition_features_by_tile()` that spatially bins features into per-tile sub-collections using each feature's representative coordinate (first vertex) and the current zoom level.
- Added `AsyncDataPipeline::dispatch_vector_buckets()` to dispatch one background tessellation task per visible tile per layer with per-key deduplication.
- Added `AsyncDataPipeline::poll_vector_buckets()` for non-blocking result polling.
- Added `AsyncDataPipeline::collect_vector_buckets()` with visibility-filtered collection — only buckets whose tiles are in the visible set are assembled into the frame output.
- Added `AsyncDataPipeline::prune_vector_buckets()` (layer-level) and `prune_vector_buckets_for_layer()` (per-layer tile-level) pruning strategies.
- Per-layer `VectorCacheKey` path retained as backward-compatible fallback.
- 11 new tests covering spatial partitioning, dispatch/receive, deduplication, cache-hit prevention, layer pruning, tile pruning, visibility-filtered collection, and representative-coordinate extraction for all geometry types.
- Roadmap §3.8 retained vector buckets now at full parity (?) with MapLibre/Mapbox.

### Tile Selection
- Added `TileSelectionStats` and `TileManagerCounters` in `rustial-engine` for per-frame tile-selection diagnostics and cumulative tuning counters.
- `TileManager` / `TileLayer` now expose `last_selection_stats()` and `counters()` accessors.
- Added backend-owned fallback texture metadata via `TileTextureRegion` and `TilePixelRect` in `rustial-engine`.
- `VisibleTile` now exposes shared `texture_region()` and `pixel_crop_rect(...)` helpers so renderer fallback semantics are not duplicated.
- `rustial-renderer-wgpu` and `rustial-renderer-bevy` now consume the shared backend fallback mapping contract.
- Added explicit backend tile-selection policy types: `FlatTileSelectionConfig` in `rustial-math` and `TileSelectionConfig` in `rustial-engine`.
- `TileManager` / `TileLayer` can now be constructed with an explicit visible tile budget instead of relying only on implicit cache-derived limits.
- Added configurable `visible_tiles_flat_view_with_config(...)` and `visible_tiles_flat_view_capped_with_config(...)` helpers.
- Added shared footprint-aware flat tile selection via `FlatTileView` + `visible_tiles_flat_view` in `rustial-math`.
- Added `visible_tiles_flat_view_capped(...)` to enforce a bounded flat-tile budget with nearest-tile prioritisation under extreme pitch/zoom.
- `TileManager` / `TileLayer`, Bevy HTTP tile fetching, and Bevy tile entity sync now use the same steep-pitch flat-tile selection path for renderer parity.
- Added MapLibre-equivalent covering-tiles traversal via `visible_tiles_covering()` in `rustial-math` with per-tile variable zoom heuristics, frustum culling, and antimeridian wrap handling.
- Added `CoveringTilesOptions` and `CoveringCamera` configuration types for the covering-tiles path.
- Added pitch-aware per-tile zoom heuristic (`default_calculate_tile_zoom`) ported from MapLibre's `createCalculateTileZoomFunction`.
- Added `TileManager::update_with_covering()` in `rustial-engine` to wire covering-tiles traversal into the cache/fallback/request pipeline.
- Added source-level zoom range constraints (`source_min_zoom`, `source_max_zoom`) to `TileSelectionConfig` with MapLibre-equivalent overzoom support.
- `TileManager` now clamps tile requests to the source zoom range and emits overzoomed `VisibleTile` entries where `target` records the display-zoom tile ID and `actual` records the source-zoom tile ID.
- Added `VisibleTile::is_overzoomed()` helper and `overzoomed_visible_tiles` counter in `TileSelectionStats`.
- Added `overzoomed_display_targets()` helper that computes display-zoom tile IDs from a clamped source tile, matching MapLibre's `OverscaledTileID` model.

### M0 -- Foundation
- Workspace layout with 5 crates (`rustial`, `rustial-math`, `rustial-engine`, `rustial-renderer-wgpu`, `rustial-renderer-bevy`).
- Basic coordinate types (`GeoCoord`, `WorldCoord`).
- Camera state with pitch/yaw/distance.
- Layer trait definition.
- Facade crate with feature flags (`wgpu-renderer`, `bevy-renderer`).

### M1 -- Math & Geodesy
- `Ellipsoid` struct with WGS-84 constants.
- Vincenty geodesic distance (inverse) and destination (direct) formulas.
- `Projection` trait with `WebMercator` and `Equirectangular` implementations.
- Tile math: `geo_to_tile`, `tile_to_geo`, `tile_bounds_world`, `visible_tiles`.
- `GeoBounds` and `WorldBounds` with intersection, union, contains operations.

### M2 -- Tile Engine Core
- `TileSource` trait with polling pattern (no async runtime dependency).
- `HttpTileSource` with URL template and `HttpClient` abstraction.
- `TileCache` with LRU eviction.
- `TileManager` with parent tile fallback.
- `TileLayer` wrapping a `TileManager`.
- `LayerStack` for ordered layer management.

### M3 -- WGPU Renderer: First Tiles on Screen
- `TilePipeline` with `tile.wgsl` shader.
- `TileVertex` with position + UV.
- Camera-relative tile mesh generation (avoids f32 jitter).
- `ViewProjUniform` with f64?f32 conversion.
- Depth buffer (`Depth32Float`).
- `WgpuMapRenderer` with texture upload, uniform update, and draw calls.

### M4 -- Bevy Renderer: Parity
- Camera sync system (`sync_camera`).
- Tile sync system (`sync_tiles`) with spawn/despawn.
- Terrain sync system (`sync_terrain`).
- Vector sync system (`sync_vectors`).
- Model sync system (`sync_models`).
- Texture upload system (`upload_textures`).
- `MapCamera`, `TileEntity`, `TerrainEntity`, `VectorEntity`, `ModelEntity` marker components.
- `RustialBevyPlugin` with full system registration.
- Parity validation: headless tests for tile, terrain, vector, and model sync.

### M5 -- Camera & Interaction
- `InputEvent` enum (Pan, Zoom, Rotate, Resize).
- `CameraController::handle_event()` dispatch.
- `CameraController::pan()` with screen-to-world conversion.
- `CameraAnimator` with smooth zoom, rotation, and momentum.
- `CameraConstraints` with distance, pitch limits.
- Perspective and orthographic projection matrices on `Camera`.

### M6 -- Terrain Elevation
- `ElevationGrid` with bilinear interpolation and `sample_geo()`.
- `ElevationSource` trait with polling pattern.
- `FlatElevationSource` for testing.
- `TerrainRgbEncoding` (Terrarium and Mapbox decoders).
- `TerrainManager` with cache and mesh generation.
- `build_terrain_mesh()` with configurable resolution, exaggeration, and skirts.
- `terrain.wgsl` shader with hillshade.
- `TerrainPipeline` for WGPU renderer.
- Terrain mesh rendering in Bevy via `sync_terrain`.
- `MapState::elevation_at()` query API.

### M7 -- Vector Data & Layers
- Internal geometry model (Point, LineString, Polygon, Multi*, GeometryCollection).
- GeoJSON parser behind `geojson` feature flag.
- `VectorLayer` with `VectorStyle`.
- `triangulate_polygon` (fan triangulation).
- `stroke_line` (thick line generation).
- `drape_on_terrain()` for vector features.
- `vector.wgsl` shader and `VectorPipeline` for WGPU renderer.

### M8 -- 3D Model Support
- `ModelMesh` data structure.
- `ModelInstance` with `AltitudeMode` (Absolute, RelativeToGround, ClampToGround).
- `ModelLayer` for placing instances on the map.
- `resolve_altitude()` with terrain integration.

### M9 -- Performance & Large Datasets
- `Frustum` extraction from view-projection matrix.
- `frustum_intersects_aabb()` for culling.
- `simplify_douglas_peucker()` for vector LOD.
- Terrain LOD: distance-based mesh resolution reduction in `TerrainManager`.
- `FetchPool` with concurrency limit and viewport-center priority.
- `DiskCache` flat-file on-disk tile cache behind `disk-cache` feature flag.
- Criterion benchmarks for tile math and terrain mesh generation.

### M10 -- Public API Stabilisation
- `MapBuilder` fluent API with center, zoom, terrain, layers.
- `MapHandle` thread-safe wrapper with `RwLock`.
- `RustialError` top-level error enum.
- `#[deny(clippy::unwrap_used)]` enforced on all library crates.
- `#[warn(missing_docs)]` enforced on all library crates.

### M11 -- Examples, CI, Release
- CI with GitHub Actions (build, test, clippy, fmt, doc, WASM, benchmarks).
- `LICENSE` (MIT).
- `CHANGELOG.md`.
- Crate metadata (description, keywords, categories) in all `Cargo.toml`.
- Workspace dependency versions for `cargo publish --dry-run` compatibility.
- Example binaries for WGPU, Bevy, GeoJSON, terrain, model placement, and offline tiles.

### Dependency Upgrades
- Upgraded Bevy from 0.15 to 0.18.1 (latest).
- Upgraded wgpu from 24 to 25.
- Upgraded glam from 0.29 to 0.30.
- Bumped workspace `rust-version` to 1.89 (required by Bevy 0.18.1).
- Updated Bevy renderer for 0.18 API changes: `bevy::mesh` imports, `PerspectiveProjection::near_clip_plane`, `Query::single()`.
