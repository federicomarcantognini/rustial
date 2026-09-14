# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
- Added `docs/roadmap.md` �1 defining the explicit `v1.0` support contract for source families, data-format parsers, style-layer types, terrain sources, projection modes, camera modes, and renderer parity with stable/partial/experimental tier classifications.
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
- Added `AsyncDataPipeline::collect_vector_buckets()` with visibility-filtered collection � only buckets whose tiles are in the visible set are assembled into the frame output.
- Added `AsyncDataPipeline::prune_vector_buckets()` (layer-level) and `prune_vector_buckets_for_layer()` (per-layer tile-level) pruning strategies.
- Per-layer `VectorCacheKey` path retained as backward-compatible fallback.
- 11 new tests covering spatial partitioning, dispatch/receive, deduplication, cache-hit prevention, layer pruning, tile pruning, visibility-filtered collection, and representative-coordinate extraction for all geometry types.
- Roadmap �3.8 retained vector buckets now at full parity (?) with MapLibre/Mapbox.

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
