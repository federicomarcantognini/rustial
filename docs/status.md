# Rustial — Live Status

> **Purpose:** a living snapshot of where Rustial stands *right now* and the
> next concrete steps. Unlike `docs/roadmap.md` (the canonical phase plan), this
> file is meant to be edited frequently as work lands. Keep entries short and
> dated; move durable decisions into the roadmap.
>
> **Authoritative companions:**
> - `docs/roadmap.md` — canonical phase/status plan and support contract.
> - `CHANGELOG.md` — released/unreleased change log.
> - `docs/style-spec-compatibility.md` — MapLibre/Mapbox style parity matrix.

_Last updated: 2026-11-12_

---

## 1. Snapshot

| Area | State | Notes |
|---|---|---|
| Crate separation (engine / facade / renderers) | Stable | `rustial-engine` stays framework-agnostic; Bevy + WGPU renderers behind it. |
| Tile pipeline (selection → fetch → cache → upload) | Stable | All phases incl. speculative prefetch. |
| Streamed vector-tile runtime | Stable | Tile-owned query/dependency/symbol state with asset-driven invalidation. |
| Terrain mesh + raster/hillshade | Stable | Retained rendering on both renderer paths. |
| Async data pipeline | Stable | `AsyncDataPipeline` (worker-equivalent) for terrain/vector/bucket/decode. |
| Renderer parity (WGPU ↔ Bevy) | Verified | Headless parity enforced for basemap, vector, terrain, and visualization overlays. |
| Version metadata vs. roadmap | **Synchronized** | Workspace package and workspace dependency manifests reconciled to `0.3.0`. |
| Feature builds | Verified | `cargo check --workspace --all-targets --all-features` and `cargo check -p rustial --all-features` pass 100%. |
| Toolchain | Current | Bevy 0.20.1, WGPU 30.0.2, Rust 1.97.1. |

Overall: v0.3.0 (Bevy 0.20) release-hardened; all-features compilation, public facade re-exports,
and headless integration test suites are fully verified.

---

## 2. Recently landed

### Complete Facade Re-exports and All-Features Workspace Alignment

- **All-Features Build & Patching**: Fixed `bevy_reflect` SIMD trait-bound incompatibility for `glam::BVec3A`/`BVec4A` via workspace patch. `cargo check --workspace --all-targets --all-features` and `cargo check -p rustial --all-features` now pass cleanly.
- **Version Alignment**: Workspace package version and dependency requirements updated to `0.1.0`.
- **Public Facade Polish**: Curated `rustial` facade re-exports missing picking, query, gesture, camera options (`FitBoundsOptions`, `FitBoundsPadding`), and event types (`EventEmitter`, `ListenerId`, `InteractionEventKind`, `PickQuery`, `QueriedFeature`, `QueryOptions`) so host applications do not need `rustial::engine` escape hatches for normal workflows.
- **VerticalPerspective GeoCoord NaN Guard**: Fixed `VerticalPerspective::unproject` NaN-latitude panic when unprojecting off-horizon points, preventing panics in pitched orthographic rendering.
- **Style Reload Reselection**: Added `request_tile_reselection()` and `clear_vectors()` invocation on style/source reloads to immediately re-query and re-tessellate reloaded vector tile sources.
is exact for a parallel projection (visible ground = quad of the unprojected
corners), so a pitched orthographic view now selects the full near/far
footprint. The perspective pitch-horizon disc clamp is applied only in
perspective mode (it is tuned to the narrower perspective footprint and would
re-crop a parallel view); orthographic uses the sampled AABB with a generous
per-axis safety cap (`ORTHOGRAPHIC_FOOTPRINT_CAP_FACTOR`) to bound tile
enumeration near the horizon. The duplicated perspective sampling code in the two
functions was also collapsed into the shared helper.

Files: `crates/rustial-engine/src/map_state/mod.rs`. Regression test:
`viewport_bounds_cover_dense_hits_for_pitched_orthographic` (asserts every
sampled ground hit stays inside the bounds and the pitched footprint exceeds the
top-down one).

### Idle-gating pipeline correctness (engine)

The `MapState::update_with_dt` idle-gate was rewritten to key on a single
`pipeline_active` signal instead of camera movement alone. Camera-only gating
orphaned tiles that were requested on one frame but only polled on the next
stationary frame, leaving the map blank until the camera moved.

`pipeline_active` now stays live while any of the following hold:

- the camera is flying or the view changed this frame;
- a one-shot `request_tile_reselection()` was issued (e.g. a source swap);
- a short post-motion **settle window** (`PIPELINE_SETTLE_FRAMES`) is still open;
- the async pipeline reports `has_pending_tasks()`;
- **any visible tile layer still has queued or in-flight source requests**
  (`has_tiles_in_flight()` via `TileSource::diagnostics()`);
- **a failed tile of a visible tile layer's current view has come due for
  retry** (`has_due_tile_retries()`); or
- streamed-symbol regeneration is still dirty.

Raster tile downloads run on a fetch path that is **not** tracked by the async
pipeline, so the in-flight check is what keeps the loop polling until the network
responds. This closed the "blank basemap until you zoom" class of bug at the
engine level, and the Bevy headless parity test (`bevy_headless_produces_non_trivial_output`)
now passes for the stationary case.

Failed fetches back off exponentially (`tile_retry.rs`), and nothing is in
flight while a backoff runs, so the due-retry check is what lets a stationary
map re-request a tile that failed once. The synchronous path (no task pool,
e.g. wasm32 browsers) services terrain only in the heavy-layer pass, which also
runs while `TerrainManager::needs_update()` reports work: a mesh rebuild after
terrain was enabled or reconfigured, DEM requests in flight, or a due DEM
retry. Regression tests: `stationary_map_retries_failed_tiles_once_backoff_elapses`,
`stationary_map_builds_terrain_enabled_after_it_settled`.

Files: `crates/rustial-engine/src/map_state/mod.rs`,
`crates/rustial-engine/src/map_state/api.rs`,
`crates/rustial-engine/src/async_data.rs`,
`crates/rustial-engine/src/tile_retry.rs`,
`crates/rustial-engine/src/terrain/terrain_manager.rs`.

### Theme-swap blank basemap (rustapp integration)

Toggling the map theme in the rustapp client swaps the built-in raster source
(new tile URL template). The Bevy renderer rebuilds the source, clears the old
imagery, and calls `request_tile_reselection()`. Combined with the engine
`has_tiles_in_flight()` gate above, the new tiles are now polled and integrated
without requiring a manual camera zoom.

Files: `rustapp` `ui/map.rs` (`sync_tile_source_theme`),
`rustial-renderer-bevy` `systems/tile_fetch.rs` (source rebuild + reselection),
engine gate.

### WebGPU browsers: drape sampling in uniform control flow (Bevy renderer)

Showing the basemap in a WebGPU browser failed pipeline creation for the tile
material, which invalidated every later command buffer and turned the whole
canvas black. `tile_fog.wesl` sampled the drape atlas inside the per-fragment
bounds test, and Tint (Chrome/Edge) rejects implicit-derivative operations
(`textureSample`, `textureSampleCompare`, `dpdx`/`dpdy`/`fwidth`) outside
uniform control flow. naga turns this fragment-stage rule off, so native builds
never report it. The sample now runs before the bounds test, still inside the
uniform `drape.options` branch. Mip selection is unchanged, and quad derivatives
at the atlas edge are now well defined. Verified by compiling the composed module
with Tint in Edge: the old module fails with the browser's error, the new one
compiles cleanly.

Files: `crates/rustial-renderer-bevy/src/shaders/tile_fog.wesl`.

### Validation

- `cargo test -p rustial-engine --lib` — 1424 passed / 0 failed.
- `cargo test -p rustial-engine --lib map_state` — 89 passed / 0 failed
  (previously 14 pre-existing streamed-vector/symbol failures, now green).
- WGPU headless tile regression + Bevy headless parity — passing.
- `rustial-engine`, both renderers, and `rustapp` build with **0 warnings**.

---

## 3. Next proposed steps

Ordered by priority. These refine the roadmap's Phase 10 hardening track.

1. **Regression-lock the idle-gate fix.** Add an engine test that reselects a
   pooled/async raster source while stationary and asserts the tiles integrate
   over subsequent idle frames (i.e. `has_tiles_in_flight()` keeps the pipeline
   live until downloads drain). Guards against a future re-introduction of
   camera-only gating.

2. **Reconcile version metadata.** Align workspace manifests (`0.0.1`) with the
   intended release line before any tag/publish, and record the decision in
   `CHANGELOG.md` + roadmap §1.1.

3. **Tighten renderer parity assertions.** Convert the remaining
   tolerate-non-changing headless cases (`GridScalarMaterial`,
   `PointCloudMaterial`) into strict RMSE assertions so renderer parity is
   release-grade across all material paths.

4. **Panic policy for the facade.** Replace panics on recoverable lock poisoning
   in the public `rustial` API with fallible variants or a documented policy,
   before declaring the facade production-hardened.

5. **Release-gate checklist.** Capture the exact validated command set,
   platform, toolchain, feature flags, and any skipped GPU/headless tests for
   each release, so `DONE` claims stay auditable.

---

## 4. Known gaps / watch items

- **Status drift is the top risk.** Keep `DONE` labels pointing at tests,
  examples, or docs; keep release gates separate and auditable (roadmap §1.1).
- **Settle-window sizing.** `PIPELINE_SETTLE_FRAMES` is a small fixed bridge for
  sync sources; the in-flight check covers async/network. If a new source type
  neither reports diagnostics nor completes within the settle window, it could
  re-expose idle-gating blanks — prefer implementing `TileSource::diagnostics()`
  for any new fetching source.
- **WGSL uniformity is browser-only.** naga does not enforce the fragment-stage
  derivative-uniformity rule, so a shader that passes native validation can
  still fail pipeline creation in Chrome/Edge (Tint). Keep implicit-derivative
  operations out of branches that depend on varyings or texture reads. The WGPU
  renderer has not been browser-validated: `textureSampleCompare` runs inside
  the per-fragment shadow-cascade bounds tests (`shadow_prelude.wgsl`,
  `fill_extrusion.wgsl`, `model.wgsl`) and needs a fix before that renderer
  ships to browsers.
- **Visual realism parity (roadmap Phases 7–9):** sky, shadows, lighting,
  transitions, weather remain product work beyond the current hardening track.
