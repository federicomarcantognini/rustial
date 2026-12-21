# Rustial Roadmap

> **Audience:** maintainers, contributors, and integration authors deciding what
> still remains before Rustial fully converges on its intended
> MapLibre/Mapbox-class architecture.
>
> **Primary references:**
>
> - `resources/maplibre-gl-js`
> - `resources/mapbox-gl-js`
>
> This file is the single canonical roadmap. The other documents remain useful
> as design and reference material, but their status text is not authoritative.
>
> Roadmap status must describe the repository as it exists now, not only the
> intended release story. A feature can be marked `DONE` only when the code,
> tests, public API/docs, and release metadata all agree.
>
> `docs/roadmap.md` is the canonical roadmap. Keep links here limited to files
> that exist in the repository.

## Status key

| Badge | Meaning |
|---|---|
| `DONE` | Implemented in the current codebase and reflected in existing engine or renderer wiring/tests. |
| `PARTIAL` | Core primitives exist, but end-to-end runtime integration, product parity, or broader validation is still incomplete. |
| `NEXT` | Highest-priority remaining work. |
| `LATER` | Important follow-up after the current runtime gaps are closed. |

---

## 1. Executive summary

Rustial has strong foundations in the areas that are hardest to change later:

- clean crate separation
- a framework-agnostic engine
- retained raster/terrain rendering architecture
- both WGPU and Bevy renderer paths
- complete tile pipeline (all 10 phases including speculative prefetch)
- source-driven streamed vector tile runtime
- tile-owned query/dependency/symbol state with asset-driven invalidation
- style/source orchestration with unified source lifecycle
- geospatial visualization overlays as first-class engine concepts
- interaction manager with hover, click, selection, and feature state

The runtime integration work is now complete (Phases 0–3 `DONE`).
Phase 4 (renderer and feature parity) remains `PARTIAL`: host-pinned labels,
shared collision placement, and route-line casing/arrows/depth policies now
have Bevy and WGPU paths with focused tests. Sprite-icon loading remains
host-driven, and other renderer capabilities still need per-backend
verification.
Phase 5 (visualization hardening and public-facing polish) is also `DONE`.
Phase 6 (release automation and documented execution flow) is also `DONE`.
Publication claims must still be checked against the current manifest version,
release tag, and crates.io state during each release.

All v1.0 implementation roadmap phases (0–6) are complete, but long-term
release robustness now becomes the active leadership track. The repository must
keep version metadata, CI validation, renderer parity, public API behavior, and
documentation synchronized before any future release is declared complete.

In short:

1. Rustial `0.8.3` passed the full release matrix and is released on GitHub as
  `v0.8.3`; crates.io publication is not part of this GitHub-only release.
2. All dedicated vector-layer GPU pipelines (line, fill, circle, heatmap,
   fill-extrusion, symbol) are complete in WGPU, including line-pattern and
   fill-pattern texture support.
3. The source-driven vector tile runtime, tile-owned query state, and
   style/source orchestration are all implemented and tested.
4. Speculative prefetch with camera velocity prediction, route-aware loading,
   and budget caps goes beyond Mapbox/MapLibre capabilities.
5. The active robustness work is Phase 10: release gates, version hygiene,
   stricter parity tests, panic policy, and performance regression controls.
6. The remaining product work (Phases 7–9) targets visual realism parity with
   Mapbox GL JS v3 (sky, shadows, lighting, transitions, weather) and
   Rust-native advantages that neither Mapbox nor MapLibre can deliver.

### 1.1 Release-readiness posture — `NEXT`

The strongest long-term risk is not a missing feature; it is status drift.
Rustial now has enough surface area that release confidence depends on explicit
gates rather than broad `DONE` labels.

Current hardening findings from this review:

- Renderer parity is not complete: both symbol renderers require host-registered
  textures, and several other capabilities still need strict per-backend tests.
- Bevy visualization parity tests still tolerate non-changing headless output
  for custom `GridScalarMaterial` and `PointCloudMaterial` update cases. These
  should become strict RMSE assertions before renderer parity is considered
  release-grade for those paths.
- Release validation is documented and scripted, but long-term robustness needs
  every release to record the exact command set, platform, toolchain, feature
  flags, and any skipped GPU/headless tests.
- `MapBuilder::build()` must not hide invalid configuration behind default
  values. It now documents its intentional panic and directs recoverable callers
  to `try_build()`; the broader facade error/panic policy audit remains open.
- `DONE` claims must point to tests, examples, or docs. Historical completion
  notes can remain, but current release gates must be separate and auditable.

---

## 2. Verified current state

### 2.1 Implemented now � `DONE`

The following items are already in the current codebase and should not be kept
as open roadmap phases.

### Core architecture

- framework-agnostic `rustial-engine`
- public facade crate `rustial`
- separate `rustial-renderer-wgpu` and `rustial-renderer-bevy` backends
- headless and renderer-local validation infrastructure

### Vector dataset ingestion

- general bundled EPSG lookup and pure-Rust WKT1/WKT2/PROJ reprojection,
  including the requested European national grids and ETRS89 UTM zones
- path and byte-upload APIs for GeoJSON, GeoPackage, raw SHP, Shapefile parts,
  and multi-layer Shapefile ZIPs
- explicit source CRS for missing/overridden projection metadata; DBF CPG
  handling and encoding override precedence
- checked GeoJSON coordinates in all builds and document-level legacy CRS
  reprojection
- metadata-only WGS84 extent estimates and a map-independent WGS84 ECEF/ENU
  `LocalMetricFrame`

See the [import guide](../crates/rustial-engine/README.md#vector-dataset-import)
for datum/grid accuracy limits. Native PROJ correction grids, vertical datum
transforms, and survey-grade national transformations are not claimed.

### Raster / terrain / cache foundations

- retained raster/terrain tile pipeline
- fallback and overzoom handling
- cache statistics and tile-manager counters
- tile freshness metadata via `TileFreshness`
- cache states for `Pending`, `Loaded`, `Expired`, `Reloading`, and
  failed-with-stale-payload retention

### Tile pipeline � all 10 phases complete

- per-tile vector render buckets with cached tessellated geometry
- background MVT decode and tessellation via `DataTaskPool`
- tile fade-in transitions with configurable raster fade duration
- child-tile fallback (underzoom) coverage
- cache and network improvements (stale-while-revalidate, conditional
  revalidation, byte-budget eviction, O(1) LRU)
- incremental atlas and GPU upload with deferred per-tile writes
- raster DEM backfilling and terrain seam elimination
- cross-tile symbol index for label deduplication
- loading placeholders and skeleton rendering
- speculative prefetch and predictive loading (camera velocity, zoom-direction,
  route-aware, budget-capped)

### Vector-tile foundations

- binary HTTP vector tile source support via `HttpVectorTileSource`
- MVT/PBF decode into `TileData::Vector` / `VectorTileData`
- optional `TileJson` metadata attachment for HTTP vector sources
- style/runtime source kinds for `VectorTile`
- source-layer-aware in-memory `VectorTileSource`
- full GeoJSON source with feature collection parsing and dynamic updates
- comprehensive error handling and graceful degradation: `TileError` enum,
  stale-while-revalidate caching, failed-tile parent/child fallback,
  corrupt MVT decode recovery

### Visualization foundations

- `GeoGrid`
- `ScalarField2D`
- `ColorRamp`
- `LegendSpec`
- `GridScalarLayer`
- `GridExtrusionLayer`
- `InstancedColumnLayer`
- `PointCloudLayer`
- dedicated `LayerKind::Visualization`
- `FrameOutput::visualization`
- engine-side CPU picking for visualization overlays

### Renderer support already present

- WGPU support for grid scalar, grid extrusion, instanced column, and
  point-cloud overlays
- Bevy support for grid scalar, grid extrusion, instanced column, and
  point-cloud overlays
- WGPU headless rendering support via `render_to_buffer`
- cross-renderer parity infrastructure in `crates/rustial/tests`
- renderer-local retained-update tests for visualization paths
- WGPU retained-path tests for streamed vector tile rendering through the
  full style-document → source → fetch → tessellate → GPU pipeline
  (fill, line, circle, combined, source-layer selection, source reload
  invalidation, streamed-vs-empty comparison)
- dedicated fill-extrusion GPU pipeline in WGPU (shader + vertex format +
  batch routing) and lit `StandardMaterial` in Bevy
- raster tile pipeline (`tile.wgsl`) with fade, horizon fade, grayscale
- terrain mesh pipeline (`terrain.wgsl`, `terrain_data.wgsl`) with DEM
  backfilling and seam elimination
- hillshade pipeline (`hillshade.wgsl`, `shared_hillshade.wgsl`) with
  directional lighting and color ramps
- 3D model pipeline (`model.wgsl`) with GLTF/OBJ loading and instancing
- fog / horizon fade via `fog_params` uniform in vector and tile shaders

### 2.2 Implemented foundations that still do not amount to full product parity � `PARTIAL`

| Area | Current code status | Why it is still roadmap work |
|---|---|---|
| Symbol rendering | Engine has `GlyphAtlas` with SDF distance transform, `GlyphProvider` trait, `PlacedSymbol`, variable anchors, collision boxes, and host-submitted `MapLabelLayer` candidates sharing symbol collision placement. | WGPU and Bevy render text and host-registered icons. Both support dim occlusion fallbacks for host labels; `ShapedGlyphProvider` supplies font-based text with `text-shaping`. |
| Heatmap rendering | `HeatmapStyleLayer` evaluates to runtime layer. | Full two-pass GPU pipeline (R16Float accumulation + colourmap composite) in WGPU; headless pipeline validation test. |
| Line layer GPU | `LineStyleLayer` with color/width, casing, repeated direction arrows and depth policy; engine tessellation shares decorated geometry across renderers. | WGPU and Bevy support dashed route strokes, casing, direction arrows and depth-aware/on-top rendering; WGPU also supports line pattern textures. |
| Fill layer GPU | `FillStyleLayer` with fill_color/outline; dedicated `fill.wgsl` and `fill_pattern.wgsl` shaders. | Fully wired in WGPU (solid + pattern pipelines); Bevy uses StandardMaterial. |
| Circle layer GPU | `CircleStyleLayer` with color/radius; SDF quad pipeline with `CircleInstanceData`. | Dedicated SDF circle pipeline in WGPU with blur, stroke, fog; headless pixel-diff validation test. |
| Point clustering | Not implemented. | MapLibre/Mapbox core feature required for real-world point datasets. |
| Live media sources | `StyleSourceKind::Image/Video/Canvas` exist with `ImageSource` factory. | Runtime capture/upload path not wired to actual media input. |
| Non-Mercator projections | `Globe`, `VerticalPerspective`, `Equirectangular` implement `Projection`. | Both WGPU and Bevy renderers validated; all headless tests pass. |
| Public API surface | `flyTo`, `easeTo`, zoom/bearing via `Camera`; layer/source CRUD via `MapStyle`. | Missing `fitBounds`, `queryRenderedFeatures`, `querySourceFeatures`, event subscription API. |
| Touch/gesture recognition | Raw `TouchStart`/`TouchMove`/`TouchEnd`/`TouchCancel` events in engine. | No higher-level gesture recognition: pinch-zoom, two-finger rotation, pan disambiguation. |
| Visualization stack | Core engine models and both renderer paths exist. | Remaining work is mostly hardening, examples, broader parity coverage, and large-dataset polish. |

---

## 3. Single roadmap

### Phase 0 � Completed foundations � `DONE`

This phase is complete and should only be maintained, not re-planned.

### Completed scope

- engine/render crate split
- retained raster/terrain foundations
- tile freshness and stale/reload cache states
- binary vector tile fetch/decode primitives
- visualization layer family foundations
- visualization renderer implementations in both backends
- headless render/parity test infrastructure
- vector pipeline GPU validation tests (fill, line, circle, heatmap,
  fill-extrusion, symbol) — end-to-end headless render with pixel-diff
  assertions confirming shader compilation, bind-group layout matching,
  vertex format compatibility, and batch routing correctness
- streamed vector tile retained-path tests — 7 tests validating the full
  style-document → VectorTileSource::streamed → tile fetch → tessellate →
  GPU render pipeline (fill, line, circle, combined, source-layer selection,
  source reload invalidation, streamed-vs-empty comparison)

### Why this matters

The project already has the right long-lived abstractions. The remaining work is
primarily about integration depth and product parity, not replacing the current
architecture.

---

### Phase 1 � Source-driven vector tile runtime � `DONE`

### Objective

Make fetched vector tiles a first-class runtime path flowing through style
application, source ownership, tile retention, bucket preparation, and renderer
consumption.

### Implementation

- `VectorTileSource::streamed(factory)` creates a source-owned tile-source
  factory; `build_streamed_vector_sources()` instantiates a per-source
  `TileLayer` during `apply_style_document()`.
- `refresh_streamed_vector_layer_features()` pulls visible tile payloads
  from each source's `TileLayer`, resolves `source-layer` selection via
  `StreamedPayloadView`, and feeds decoded features into `VectorLayer`
  for tessellation and rendering through `FrameOutput::vectors`.
- Fingerprint-based change detection in `streamed_vector_layer_fingerprints`
  avoids re-tessellation when tile contents have not changed.
- `evaluate_vector_runtime_layer()` starts streamed layers with empty
  features; the retained pipeline populates them from tile data each frame.
- Tests: `streamed_vector_style_source_populates_runtime_vector_layer_from_visible_tiles`,
  `streamed_vector_style_source_respects_source_layer_selection`.

---

### Phase 2 � Tile-owned query, dependency, and symbol state � `DONE`

### Objective

Move query/index and invalidation behavior closer to retained tile buckets so
reloading and partial invalidation behave more like MapLibre / Mapbox.

### Implementation

- `TileQueryPayload` retained per-layer in `streamed_vector_query_payloads`;
  `SymbolQueryPayload` and `SymbolDependencyPayload` retained per-layer for
  placed symbols.
- `streamed_payload_view_for()` and `streamed_symbol_query_payloads_for()`
  provide unified tile-owned lookup for pick, query, and regeneration paths.
- `invalidate_symbol_dependency_tiles()` with `dirty_streamed_symbol_tiles`
  invalidates only tiles whose glyph/icon/pattern dependencies match;
  `invalidate_symbol_glyph_dependency()` and `invalidate_symbol_image_dependency()`
  expose asset-specific invalidation.
- `PickHit` and `QueriedFeature` carry `source_id`, `source_layer`, and
  `source_tile` provenance end-to-end.
- Tests: `streamed_vector_pick_reports_tile_owned_provenance`,
  `streamed_vector_pick_uses_tile_owned_query_payload_when_flattened_layer_features_are_cleared`,
  `async_symbol_dependency_invalidation_bumps_only_affected_layer_generation`.

---

### Phase 3 � Style/source orchestration parity � `DONE`

### Objective

Make style/runtime source ownership explicit and central.

### Implementation

- `apply_style_document()` ? `to_runtime_layers()` + `build_streamed_vector_sources()`
  establishes the explicit `Style ? source runtime ? tile manager` ownership flow.
- `reload_style_source()` and `clear_style_source()` provide source-specific
  reload/clear with automatic style re-application.
- `style_source_is_used()` and `layer_ids_using_source()` track source usage.
- `StyleSource` enum (`Raster`, `Terrain`, `VectorTile`, `GeoJson`, `Image`,
  `Video`, `Canvas`, `Model`) follows one coherent model � all resolve through
  `to_runtime_layers()` and `to_terrain_config()`.
- `VectorTileSource` documents the factory, cache capacity, selection policy,
  and streamed-vs-resolved lifecycle contract.
- Tests: `map_state_can_reload_style_source`, `style_source_is_used` assertions.

---

### Phase 4 — Remaining renderer and feature parity gaps — `PARTIAL`

Core text and vector rendering paths exist, but cross-renderer feature parity is
not complete. Bevy and WGPU both draw sprite icons from host-registered images;
automatic style sprite fetching remains host-owned.

### Objective

Close the largest remaining behavior gaps between Rustial and the target
MapLibre / Mapbox feature envelope.

### Current status per item

| Item | Engine | Renderer | Status |
|------|--------|----------|--------|
| SDF glyph/text rendering | `GlyphAtlas` with SDF distance transform (Felzenszwalb & Huttenlocher), `GlyphProvider` trait with `render_em_pixels()`, `ProceduralGlyphProvider`, `PlacedSymbol`, variable anchors, collision boxes. SDF buffer = 3px padding per glyph. | WGPU: symbol GPU pipeline wired end-to-end (SDF shader with halo + fog, atlas upload, batch builder with dynamic scale from `render_em_px`, `Box<dyn GlyphProvider>`, `set_glyph_provider()` API). Bevy: SDF text material sampling the same `GlyphAtlas` (fill + halo, replaceable `SymbolGlyphProvider` resource). 10 SDF/EDT unit tests. | `DONE` — real SDF atlas; font-based rendering via `ShapedGlyphProvider` when `text-shaping` enabled |
| Host-pinned map labels | `MapLabelLayer` submits fixed-screen-size geographic labels into shared symbol collision placement; supports icons, priority, z-order and occlusion opacity. | Bevy and WGPU render the placed labels with dim depth-independent fallbacks when opted-in labels are hidden by scene geometry. | `DONE` — shared engine placement and renderer draw paths |
| Sprite symbol icons | `SpriteSheet` metadata and `icon-image` placement inputs exist; sprite decoding remains host-owned. | Bevy: textured icon meshes from host-registered handles. WGPU: textured batches from host-registered decoded images. Both support sprite crops and SDF tinting. | `PARTIAL` — hosts own sprite loading |
| Text shaping / RTL | `text_shaper` module: `rustybuzz` (HarfBuzz port) for shaping, `ttf-parser` for font loading, `unicode-bidi` for BiDi reordering. `FontRegistry`, `ShapedGlyphProvider`, `shape_text()` pipeline, line wrapping with badness DP, anchor alignment. Feature-gated (`text-shaping`). | `ShapedGlyphProvider` implements `GlyphProvider` trait → drops into existing atlas/renderer pipeline | `DONE` — full pipeline, 17 tests |
| GPU heatmap | `HeatmapStyleLayer` evaluates to runtime layer | WGPU: full two-pass pipeline — accumulation (R16Float off-screen) + colourmap fullscreen composite with default colour ramp. Bevy: additive-blend `StandardMaterial` for heat accumulation. | `DONE` |
| 3D fill-extrusion | `FillExtrusionStyleLayer` evaluates to runtime layer; per-face normals in tessellation | Dedicated lit pipeline in WGPU (shader + vertex format + batch routing) and lit Bevy material | `DONE` |
| Dedicated line GPU pipeline | `LineStyleLayer` with dash, casing, repeated arrowheads and `OverlayDepthPolicy`; casing and arrow geometry is appended during engine tessellation. | WGPU: solid and line-pattern pipelines. Bevy: policy-aware line material; explicit depth policies bypass terrain draping where needed. Both draw shared casing/arrow geometry and on-top lines. | `DONE` — engine tessellation and renderer parity tests |
| Dedicated fill GPU pipeline | `FillStyleLayer` with fill_color/outline; dedicated `fill.wgsl` shader. `fill_pattern` field with dedicated `fill_pattern.wgsl` shader. | WGPU: solid fill pipeline + fill-pattern pipeline (dedicated shader, texture upload, repeat sampler). Bevy: mode-aware unlit `StandardMaterial` with `fill_opacity` applied. | `DONE` |
| Dedicated circle GPU pipeline | `CircleStyleLayer` with color/radius; `CircleInstanceData` | WGPU: SDF quad pipeline with blur, stroke, fog. Bevy: mode-aware unlit `StandardMaterial`. | `DONE` |
| Point clustering | `PointCluster` with grid-based spatial index, supercluster-equivalent API. `GeoJsonSource::with_clustering()` wires clustering into the style evaluation pipeline; `features_at_zoom()` resolves zoom-appropriate clustered features. | Clustered features flow through existing circle/vector render paths in both WGPU and Bevy. | `DONE` — engine (10 tests) + style integration (3 tests) |
| Live image/video/canvas | `StyleSourceKind::Image/Video/Canvas`. `ImageOverlayLayer` for static images; `DynamicImageOverlayLayer` + `FrameProvider` trait for video/canvas. `VideoSource` and `CanvasSource` hold geographic coordinates + `FrameProviderFactory`. `CallbackFrameProvider` convenience wrapper. | Engine: `ImageOverlayLayer` + `ImageOverlayData` (7 tests); `DynamicImageOverlayLayer` + `FrameProvider` with poll/generation tracking (11 tests); style integration produces `DynamicImageOverlayLayer` from Video/Canvas sources (2 tests). WGPU: `ImageOverlayPipeline` with generation-based texture caching (Arc pointer identity skip, same-dim `write_texture` reuse). Bevy: `sync_image_overlays` with data-change detection via Arc pointer identity. | `DONE` — image overlay + video/canvas frame-provider pipeline wired end-to-end in both renderers |
| Globe / vertical perspective | `Globe` and `VerticalPerspective` implement `Projection`; `StyleProjection` maps all 4 | WGPU: terrain pipeline tile bind-group visibility fixed (`VERTEX_FRAGMENT`); all 35 headless render tests pass including globe (ortho + perspective), VP (ortho + perspective), terrain/hillshade, vector pipeline GPU validation (fill, line, circle, heatmap, fill-extrusion, symbol), and streamed vector tile retained-path tests (fill, line, circle, combined, source-layer selection, source reload, streamed-vs-empty). Bevy: WinitPlugin disabled for headless; manual `app.update()` loop with GPU readback; all 7 parity tests pass. | `DONE` — both renderers validated |
| Public API surface | `flyTo`, `easeTo`, `fitBounds`, `geo_to_screen`, `on`/`off`/`once` event subscription, `MapHandle` convenience methods, layer/source CRUD | All implemented | `DONE` |
| Multi-touch gesture recognition | `TouchContact`, `TouchPhase`, `GestureRecognizer` in engine. Pinch-zoom (log₂ distance), two-finger rotation (adaptive threshold), two-finger pitch (vertical drag detection), single/multi-finger pan. | Bevy `TouchInput` bridge in `map_input.rs`. `MapState::handle_input` auto-routes `Touch` events through gesture recognizer. | `DONE` — 14 tests |
| Fly-to animation performance | `CameraProjection::project_tile_center()` replaces 4× corner projections per tile per frame in `tile_sync`. Terrain spawn path moves data instead of cloning normals/uvs/indices. Height texture cache uses lazy eviction (2× headroom). | All sync systems benefit; tile_sync ~4× fewer projection calls during fly-to. | `DONE` |
| Multi-pass tile postprocess | Hillshade pipeline + terrain data pipeline; engine-centralised `FogConfig` / `ComputedFog` with style-document integration | Fog config centralised in engine with 8 unit tests + 2 GPU headless tests; both renderers consume `computed_fog()` | `DONE` |

### Needed steps

**Tier 1 — highest impact:**

- ~~implement a symbol GPU pipeline (SDF glyph atlas upload, quad instancing,
  collision-aware draw) in both WGPU and Bevy renderers~~ `DONE` (WGPU wired end-to-end with SDF distance transform, dynamic `Box<dyn GlyphProvider>`, `set_glyph_provider()` API, 10 SDF/EDT tests; Bevy draws placed labels with an SDF text material over the same atlas)
- ~~integrate a text shaping engine (harfbuzz-rs or equivalent) for correct glyph
  cluster handling, RTL/BiDi text, and CJK support~~ `DONE` (`rustybuzz` + `ttf-parser` + `unicode-bidi`, feature-gated)
- ~~implement a dedicated GPU heatmap pipeline with framebuffer accumulation~~ `DONE` (WGPU full two-pass: R16Float accumulation + colourmap composite)
- ~~implement point clustering (MapLibre supercluster-equivalent) in the engine
  with cluster source type and automatic zoom-based aggregation~~ `DONE` (engine `PointCluster` with 10 tests + style/renderer integration with 3 tests)

**Tier 2 — vector layer GPU specialization:**

- ~~implement a dedicated line GPU pipeline with dash patterns, line-cap/join
  styles, and data-driven per-vertex width~~ `DONE` (WGPU pipeline wired; data-driven per-feature width/colour via expression evaluation; cap/join tessellation geometry complete; SDF cap/join shader AA with circumscribed polygon fans and smoothstep fragment clipping; line gradient via per-vertex ColorRamp evaluation; line-pattern via dedicated `line_pattern.wgsl` shader with per-vertex UV mapping and texture repeat, 5 tests)
- ~~implement a dedicated fill GPU pipeline with fill-pattern atlas support~~ `DONE` (WGPU pipeline wired; fill-pattern via dedicated `fill_pattern.wgsl` shader with world-space UV mapping and texture repeat)
- ~~implement a dedicated circle GPU pipeline using SDF quads instead of
  polygon tessellation, with circle-blur and stroke-opacity~~ `DONE` (WGPU pipeline complete)

**Tier 3 — remaining feature gaps:**

- ~~wire image/video/canvas runtime capture into the tile-source path~~ `DONE` (`DynamicImageOverlayLayer` + `FrameProvider` trait; `VideoSource`/`CanvasSource` hold coordinates + `FrameProviderFactory`; style evaluator produces `DynamicImageOverlayLayer`; WGPU texture caching with Arc pointer identity + same-dim reuse; Bevy data-change detection; 13 new tests)
- ~~fix the 4 Bevy headless test failures (event loop creation in CI/headless)~~ `DONE` (WinitPlugin + LogPlugin disabled; manual `app.update()` loop; GPU readback via `Readback::texture()` + `ReadbackComplete` observer; all 7 Bevy parity tests green)
- ~~validate globe and vertical-perspective rendering end-to-end~~ `DONE` (WGPU: terrain pipeline tile bind-group visibility fixed, all globe/VP headless tests green; Bevy: headless event loop fixed, all parity tests green)
- ~~complete public API surface: `fitBounds`, `queryRenderedFeatures`,
  `querySourceFeatures`, typed event subscription (`on`/`off`)~~ `DONE`
- ~~implement multi-touch gesture recognition (pinch-zoom, two-finger rotation,
  pan disambiguation)~~ `DONE` (engine `GestureRecognizer` with 14 tests, Bevy `TouchInput` bridge)
- ~~broaden multi-pass postprocess support beyond terrain and hillshade~~ `DONE` (engine `FogConfig` / `ComputedFog` with style-document + `MapState` API; `compute_fog()` centralises fog math; both renderers deduplicated; 8 engine tests + 2 WGPU headless GPU tests)
- ~~complete heatmap two-pass rendering (accumulation texture + colormap pipeline)~~ `DONE`
- wire Bevy renderer for new pipelines (symbol text/icons, line, fill, circle, heatmap) `PARTIAL` — icon textures are host-registered; style sprite loading is not automatic
- optimise fly-to animation frame budget (tile_sync, terrain_sync hot paths) `DONE`
- throttle PostUpdate texture uploads to per-frame mip-chain budget `DONE`
- Arc-wrap terrain elevation data to eliminate deep-clone cascade in engine_update `DONE`
- use bytemuck::cast_slice for Bevy height texture bytes (matching WGPU renderer) `DONE`

### Acceptance criteria

- symbol output renders real SDF text with correct shaping
- text shaping handles RTL scripts and CJK correctly
- heatmap is represented by a true production GPU renderer path
- dedicated line/fill/circle GPU pipelines replace the generic vector path
- point clustering works automatically on GeoJSON point sources
- `fitBounds` and `queryRenderedFeatures` are available in the public API
- non-mercator experimental projections have explicit validation status
- postprocess/layer-family support is documented with clear stable vs partial
  boundaries

---

### Phase 5 — Visualization hardening and public-facing polish — `DONE`

The visualization roadmap is no longer about inventing the overlay stack.
That stack already exists. This phase delivered the polish, coverage, and
public usage guidance needed to make the visualization stack production-ready.

### Objective

Turn the implemented visualization stack into a clearly documented and broadly
validated public capability.

### Implementation

- **Cross-renderer parity**: added `GridExtrusionLayer` and
  `InstancedColumnLayer` parity tests to both the WGPU single-renderer suite
  (6 new tests: non-trivial output, value update, off-origin for each) and
  the cross-renderer (WGPU vs Bevy) suite (4 new tests: base + updated
  for each layer type).
- **Public examples**: added `wgpu_viz` binary example showcasing all four
  visualization primitives (grid scalar, grid extrusion, instanced columns,
  point cloud) with interactive pan/rotate/zoom and camera mode toggle.
- **Client ownership documentation**: expanded `visualization/mod.rs` module
  docs with tables clarifying engine-owned vs host-application-owned concerns,
  retained-update contract (value-only vs structural), and async preprocessing
  reference.
- **Async preprocessing pipeline**: added `AsyncVisualizationPipeline` and
  `VisualizationTaskOutput` to `async_data.rs`, enabling offloaded
  visualization data preparation via the existing `DataTaskPool`
  infrastructure. 4 tests validate dispatch/receive for scalar, column,
  point cloud, and multi-task independence.
- **Retained-update performance budgets**: 4 new tests in
  `visualization_contract.rs` enforce value-only vs structural update
  semantics and verify round-trip through `MapState` → `FrameOutput`.

### Acceptance criteria — all met

- users can find complete examples for each visualization primitive ✓
- docs clearly explain what belongs in Rustial versus the host application ✓
- parity and retained-update expectations are documented and tested ✓

---

### Phase 6 — Release execution — `DONE`

### Objective

Finish the actual release and publication process from a repository-enabled
environment.

### Implementation

The release execution has been completed:

- release validation and publish order are documented in `RELEASING.md`
- `scripts/release.ps1` provides reproducible `Validate`, `DryRun`, and
  `Publish` stages, including crates.io propagation waits between dependent
  crate publishes
- `.github/workflows/release.yml` wires the scripted release flow into manual
  and tag-driven GitHub Actions execution
- workspace `repository` URL set to `https://github.com/federicomarcantognini/rustial`
- keywords fixed for crates.io compliance (max 5, no leading-digit keywords)
- crate metadata validated: description, license, edition, rust-version all consistent

### Current publication status

Rustial `0.8.3` is validated and released on GitHub. Crates.io publication was
not requested and remains unverified; verify it separately before advertising
crates.io availability.

| Crate | crates.io | Status |
|-------|-----------|--------|
| `rustial-engine` | [crates.io/crates/rustial-engine](https://crates.io/crates/rustial-engine) | Not published by GitHub-only `v0.8.3` release |
| `rustial-renderer-wgpu` | [crates.io/crates/rustial-renderer-wgpu](https://crates.io/crates/rustial-renderer-wgpu) | Not published by GitHub-only `v0.8.3` release |
| `rustial-renderer-bevy` | [crates.io/crates/rustial-renderer-bevy](https://crates.io/crates/rustial-renderer-bevy) | Not published by GitHub-only `v0.8.3` release |
| `rustial` | [crates.io/crates/rustial](https://crates.io/crates/rustial) | Not published by GitHub-only `v0.8.3` release |

### Acceptance criteria

- ~~dry-run publishing succeeds for every intended crate when executed in
  dependency order from the repository-enabled environment~~ `DONE`
- ~~crate metadata is complete and consistent~~ `DONE`
- ~~release validation is documented~~ `DONE`
- ~~version tag and publication steps are reproducible~~ `DONE`

---

## 4. Phase dependencies and delivery order

The roadmap phases are intentionally ordered. Several later items depend on the
runtime shape established by the earlier phases.

| Phase | Status | Depends on |
|---|---|---|
| Phase 0 | `DONE` | � |
| Phase 1 | `DONE` | Phase 0 |
| Phase 2 | `DONE` | Phase 1 |
| Phase 3 | `DONE` | Phase 1, Phase 2 |
| Phase 4 | `PARTIAL` | Phase 1, Phase 3 (both done) |
| Phase 5 | `DONE` | Phase 0 (can proceed independently) |
| Phase 6 | `DONE` | All prior phases at release bar |

### Recommended delivery order inside the active work

1. Fix the 5 engine doctest failures (simplify.rs, tessellator.rs).
2. ~~Fix the 4 Bevy headless test failures (event loop creation).~~ `DONE`
3. Integrate text shaping engine (harfbuzz-rs or equivalent) for RTL/BiDi/CJK.
4. Implement the symbol GPU pipeline in WGPU and Bevy renderers.
5. Implement point clustering in the engine.
6. Implement the heatmap GPU pipeline.
7. Implement dedicated line GPU pipeline (dash, cap, join, data-driven width).
8. Implement dedicated fill GPU pipeline (fill-pattern atlas).
9. Implement dedicated circle GPU pipeline (SDF quads).
10. Complete public API surface (`fitBounds`, `queryRenderedFeatures`, events).
11. Implement multi-touch gesture recognition.
12. Wire live video/canvas runtime capture (image overlay done).
13. Validate globe and vertical-perspective rendering end-to-end.
14. Expand examples, docs, and release execution.

---

## 5. Validation strategy

Each roadmap phase should close with explicit validation, not just code merge.

### 5.1 Engine-level validation

- style/runtime tests for vector source metadata, tile URL handling, and
  `source-layer` routing
- tile-manager tests for stale/reload behavior, source lifecycle, and
  dependency-driven invalidation
- query tests for tile-owned feature provenance and per-tile index resolution
- support-contract updates where a feature moves from `PARTIAL` to effectively
  supported

### 5.2 Renderer-level validation

- WGPU retained-path tests for fetched vector tile rendering and invalidation
  (`DONE` — 7 tests: streamed fill/line/circle/combined, source-layer
  selection, source reload invalidation, streamed-vs-empty comparison)
- Bevy sync-path tests for the same runtime outputs
- parity tests for scenes using the streamed vector-tile path, not only
  in-memory feature collections
- retained-update tests to ensure reload/invalidation only rebuilds what changed
- dedicated pipeline validation for each vector layer type (line, fill, circle,
  symbol, heatmap) comparing output against MapLibre reference renders
- text shaping validation with RTL, BiDi, and CJK test strings
- clustering validation at multiple zoom levels with large point datasets

### 5.3 Visualization validation

- retained-update tests for value-only versus structural updates
- off-origin precision scenes
- large-dataset validation for grid and instanced overlays
- example coverage for each supported visualization primitive

### 5.4 Release validation

- `cargo check` and `cargo test` on stable Rust
- renderer-targeted validation for both WGPU and Bevy paths
- `cargo publish --dry-run` across publishable crates
- roadmap/support-contract/docs updates aligned with the actual shipped surface

---

## 6. Deferred scope and non-goals

The following are intentionally not part of the immediate critical path unless a
phase above forces them in:

- simulation-specific KPI semantics
- screen-space dashboards and non-geographic UI widgets
- domain-specific legends beyond generic legend metadata
- fully general custom render-pass injection API
- unrelated renderer refactors that do not advance source/runtime parity
- replacing the current visualization stack with application-specific chart
  abstractions
- accessibility / screen-reader support (relevant for web targets but not
  currently blocking library-level production use)
- GPU render-time profiling and frame-time instrumentation (CPU-side tile
  manager counters and cache statistics already exist; GPU query integration
  is a post-parity enhancement)
- background-pattern rendering (solid background color is supported; patterns
  are low priority relative to vector layer GPU work)

These belong either in client applications or in post-parity follow-up work.

---

## 7. Explicitly still incomplete — resolved

All items previously listed in this section have been completed as part of
Phases 4–6. This section is retained for historical reference.

- ~~GPU rendering pipelines~~ — all `DONE` (symbol, heatmap, line, fill, circle)
- ~~Engine features~~ — all `DONE` (clustering, public API, gestures)
- ~~Integration and validation~~ — all `DONE` (media sources, globe, fog, Bevy headless)
- ~~fill-extrusion GPU pipeline~~ — `DONE`

---

## 8. What changed versus the older roadmap docs

### 8.1 Visualization roadmap adjustment

The visualization roadmap previously described phased future work for the first
implementation of the overlay stack. That is no longer accurate.

These are already implemented foundations:

- visualization data models
- `LayerKind::Visualization`
- `FrameOutput::visualization`
- grid scalar rendering
- grid extrusion rendering
- instanced columns
- point-cloud overlay support
- visualization picking hooks

That roadmap should now be read as design rationale and follow-up polish, not
as a list of missing first implementations.

### 8.2 Tile-pipeline roadmap adjustment

The tile-pipeline roadmap is now **fully complete**. All 10 phases have been
implemented, tested, and verified:

| Phase | Description | Status |
|-------|-------------|--------|
| Phase 1 | Per-tile vector render buckets | `DONE` |
| Phase 2 | Background MVT decode and tessellation | `DONE` |
| Phase 3 | Tile fade-in transitions | `DONE` |
| Phase 4 | Child-tile fallback (underzoom) | `DONE` |
| Phase 5 | Cache and network improvements | `DONE` |
| Phase 6 | Incremental atlas and GPU upload | `DONE` |
| Phase 7 | Raster DEM backfilling | `DONE` |
| Phase 8 | Cross-tile symbol index | `DONE` |
| Phase 9 | Loading placeholders and skeleton rendering | `DONE` |
| Phase 10 | Speculative prefetch and predictive loading | `DONE` |

Phase 10 goes beyond MapLibre / Mapbox with:

- camera velocity tracking and predicted viewport bounds
- speculative tile ring prefetch from predicted pan direction
- budget-capped speculative requests (25 % of per-source allocation)
- zoom-direction prefetch (child tiles on zoom-in, parent tiles on zoom-out)
- route-aware prefetch along geographic polylines
- telemetry counters for speculative request tracking

### 8.3 Previous roadmap adjustment (historical)

Earlier versions of this roadmap implied that runtime integration (Phases 1–3)
was still the main open work. That is no longer accurate — those phases are now
`DONE`. The remaining work is renderer feature parity (Phase 4), test stability,
visualization polish (Phase 5), and release execution (Phase 6).

### 8.4 April 2026 corrections

The following corrections were applied based on verified codebase state:

- **Test failure count**: previously claimed 9 engine + 6 Bevy = 15 failures.
  Actual: 5 engine doctest failures (simplify.rs, tessellator.rs) + 4 Bevy
  headless failures (event loop creation). All 1012 engine unit tests pass.
  All 35 WGPU headless tests pass (including 8 vector pipeline GPU validation tests and 7 streamed vector tile retained-path tests). All 57 Bevy unit tests pass.
- **Fill-extrusion status**: upgraded from `PARTIAL` to `DONE`. WGPU has a
  dedicated lit shader (`fill_extrusion.wgsl`), vertex format, and batch
  routing. Bevy uses a lit `StandardMaterial`. Removed from open work.
- **Missing production areas added to Phase 4**: dedicated line/fill/circle GPU
  pipelines, point clustering, text shaping/RTL, public API surface
  completeness (`fitBounds`, `queryRenderedFeatures`, event subscription),
  multi-touch gesture recognition.
- **Deferred scope expanded**: accessibility, GPU profiling, and background
  patterns explicitly listed as post-parity items.
- **Renderer inventory expanded in Section 2.1**: raster, terrain, hillshade,
  3D model, fog, and fill-extrusion pipelines now documented as `DONE`.

### 8.5 Fog centralisation and historical Phase 4 completion claim

- **Fog configuration centralised**: `FogConfig` / `ComputedFog` added to engine
  `style.rs` with style-document integration. `compute_fog()` centralises all fog
  math (pitch-dependent density, visible range, start/end). Both WGPU and Bevy
  renderers now consume `MapState::computed_fog()` instead of duplicating fog
  computation locally.
- **Multi-pass tile postprocess**: upgraded from `PARTIAL` to `DONE`. Fog config
  is now style-configurable (color, density, range, horizon_color, horizon_blend)
  with auto-computed defaults when fields are `None`.
- **Phase 4 status at that time**: marked `DONE`; this historical assessment is
  superseded by the current `PARTIAL` status above, which records the remaining
  sprite-icon and renderer-parity gaps.
- **Test counts**: engine 1124 (8 new fog tests), WGPU headless 37 (2 new fog
  GPU tests), facade 7.

### 8.6 Phase 5 completion — visualization hardening

- **Cross-renderer parity expanded**: 6 new WGPU parity tests
  (`GridExtrusionLayer` × 3, `InstancedColumnLayer` × 3) and 4 new
  cross-renderer (WGPU vs Bevy) tests. Total WGPU parity: 15. Fixed
  pre-existing compile errors in `cross_renderer_parity.rs` (stale
  `rustial_math` import, missing `fade_opacity` field).
- **Public examples**: `wgpu_viz` binary example added to
  `rustial-examples` showcasing all 4 visualization primitives.
- **Client ownership docs**: `visualization/mod.rs` expanded with engine-owned
  vs host-owned tables, retained-update contract, and async preprocessing
  reference.
- **Async visualization pipeline**: `AsyncVisualizationPipeline` and
  `VisualizationTaskOutput` added to `async_data.rs` (4 tests). Re-exported
  from engine and facade crates.
- **Retained-update perf budgets**: 4 new tests in `visualization_contract.rs`
  (scalar field update semantics, column set replacement, grid-scalar
  round-trip through `FrameOutput`, point-cloud round-trip through
  `FrameOutput`).
- **Phase 5 status**: upgraded from `LATER` to `DONE`.
- **Test counts**: engine 1132, WGPU parity 15, WGPU headless 37 (1
  pre-existing terrain failure), facade 7.

---

## 9. Bottom line — implementation maturity

Rustial has reached v1.0-class implementation maturity across the planned
Phases 0–6. The library delivers MapLibre-class feature parity with some
Mapbox-class features (fill-extrusion, heatmap, globe, text shaping,
point clustering, speculative prefetch).

For release communication, the checked-in manifest version is the source of
truth. Do not describe a future release as complete until the workspace
versions, changelog, release tag, crates.io state, and validation logs all
match.

---

## 10. Long-term release robustness — `NEXT`

This phase is the active lead track. It exists to make Rustial boring to ship:
predictable, auditable, testable, and honest about support boundaries.

### Objective

Convert the current feature-rich codebase into a release train that can be
maintained for years without roadmap drift, accidental semver breaks, hidden
renderer regressions, or unmeasured performance loss.

### Workstreams

| Workstream | Required outcome | Status |
|---|---|---|
| Release contract enforcement | `scripts/release.ps1 -ContractOnly` fails when Cargo versions, internal workspace dependency versions, changelog, release docs, CI/release workflow gates, support-contract tests, or facade panic policy drift out of sync. | `DONE` |
| Version and publication hygiene | Workspace version, changelog entry, release tag, script examples, and crates.io target version all match before publish. | `NEXT` |
| Validation evidence | `scripts/release.ps1 -Stage Validate` records exact command set, OS, Rust toolchains, requested version, status, and any failure under `target/release-evidence/`. GPU/backend-specific skips remain captured by the CI job result. | `DONE` |
| Renderer parity strictness | Bevy headless GridScalar and PointCloud update tests require RMSE > 1.0, verifying that value updates materially change rendered pixels. | `DONE` |
| Public API panic policy | `MapBuilder::build()` documents and tests its intentional panic on invalid configuration; `try_build()` returns the validation error. The broader stable-facade audit remains open. | `PARTIAL` |
| Performance regression budget | Criterion baselines cover `mvt_decode`, `vector_tessellation`, `symbol_placement`, `tile_selection`, engine frame preparation, geometry predicates, raster-particle prep, and terrain mesh generation. CI selects the Criterion targets with `--bench '*'`, compiles and smoke-runs them, then measures the exact PR base on the same runner as `ci-base` before comparing with `--baseline-lenient ci-base --noise-threshold 0.10`. Empty baseline output fails the job; new cases are measured without a historical comparison. Baseline data is not restored from a stale branch cache. Branch pushes also measure the benchmarks, and `scripts/internal/validate-performance-contract.ps1` guards the required corpus. | `DONE` |
| Style-spec compatibility contract | `rustial_engine::style_json` exposes a generated MapLibre/Mapbox compatibility matrix plus `audit_style_json_compatibility()` findings for `supported`, `ignored-with-warning`, `rejected`, and `planned` style surfaces. `docs/style-spec-compatibility.md` is test-synchronized with the Rust matrix, fixture audits cover a real Mapbox render-test style and a MapLibre/Mapbox degradation style, and `scripts/internal/validate-style-compatibility-contract.ps1` is wired into CI and `scripts/release.ps1 -ContractOnly`. | `DONE` |
| Production style/source ingestion | `StyleSpecDocument::ingest()` and `ingest_style_json()` preflight runtime source bindings, TileJSON/tile-template metadata, inline GeoJSON data, glyph templates, sprite JSON/image bindings, and host-consumed camera state before returning an executable `StyleDocument`. The focused `style_json::tests::production_ingestion_*` tests cover missing-binding diagnostics and successful resolution. | `DONE` |
| Tile-pipeline parity certification | Engine telemetry can classify a run as instrumented, failed, or MapLibre/Mapbox parity-candidate using explicit FPS and coverage thresholds. | `DONE` |
| Support-contract traceability | Every stable support-contract claim links to a test module, example, or public documentation section. | `NEXT` |
| GPU/headless reliability | WGPU headless render tests are categorized (required / flaky-with-owner / allowed-to-skip) and enforced by a required `GPU Render Gate` CI job that runs them under Mesa lavapipe with `RUSTIAL_REQUIRE_GPU=1`, so a missing adapter is a hard failure rather than a silent skip (see `docs/gpu-test-tiers.md`). Bevy headless-test categorization remains open. | `PARTIAL` |
| Dependency and security posture | `cargo audit`, MSRV checks, docs.rs all-features build, and wasm compile checks are mandatory release gates. | `NEXT` |

### Acceptance criteria

- `scripts/release.ps1 -Stage Validate` passes on the release platform with the
  version intended for publication.
- `./scripts/release.ps1 -ContractOnly -Version <version>` passes before
  any expensive release validation command runs.
- `target/release-evidence/` contains the validation record for the release
  candidate.
- CI passes on Linux, Windows, and macOS, with any GPU parity allowance recorded
  as a non-release-blocking environmental limitation rather than an unknown.
- The workspace manifest version, `CHANGELOG.md`, `RELEASING.md`, release tag,
  and crates.io target version are identical.
- Bevy and WGPU parity tests either assert meaningful image deltas or are
  explicitly excluded from release-grade parity claims.
- No public "on par with MapLibre/Mapbox" claim is made without committed,
  reproducible tile-pipeline evidence.
- Public facade methods have a documented error/panic contract and tests for
  the contract.
- The roadmap contains no unqualified `DONE` claim for behavior that lacks a
  test, example, or support-contract entry.

---

## 11. Post-1.0 roadmap — surpassing Mapbox GL JS

The following phases target the gaps between Rustial v1.0 and full Mapbox GL JS
v3 feature parity, plus Rust-native advantages that neither Mapbox nor MapLibre
can deliver.

### Where Rustial already outperforms Mapbox GL JS

| Area | Rustial advantage |
|------|-------------------|
| Rendering backend | Vulkan / Metal / DX12 / WebGPU via WGPU — not limited to WebGL2 |
| Tile prefetch | Speculative prefetch with camera velocity prediction, route-aware loading, budget caps — Mapbox has none |
| Framework integration | First-class Bevy ECS plugin — Mapbox is browser-only |
| Platform reach | Native desktop, mobile, embedded, WASM — not JavaScript-only |
| Visualization overlays | Grid scalar, grid extrusion, instanced columns, point cloud as first-class engine concepts — Mapbox requires deck.gl |
| Memory model | Rust ownership + zero-cost abstractions — no GC pauses |
| Disk cache | Native on-disk tile caching — Mapbox relies on browser cache |
| Data formats | Native shapefile, GeoJSON, GLTF, OBJ — Mapbox requires external conversion |

### Where Mapbox GL JS still leads

| Area | Gap | Impact |
|------|-----|--------|
| Sky / atmosphere | Rustial has a `SkyAtmosphere` render pass stub but no gradient sky, Rayleigh/Mie scattering, or star field | Visual polish at low zoom |
| Shadow rendering | No shadow maps — Mapbox has cascaded shadow maps (CSM) for buildings and terrain | Realism for 3D scenes |
| Lighting model | Hardcoded directional sun in fill-extrusion/model shaders — no configurable ambient/directional/flat lights, no PBR materials | Style-driven scene lighting |
| Style transitions | No timed interpolation of paint/layout property changes — camera animations exist but style properties snap | Smooth visual updates |
| Weather effects | WGPU has precipitation particles; Bevy has no matching runtime or style integration | Atmospheric realism |
| Raster particle / flow | WGPU pipeline and engine flow data exist; Bevy has no raster-array upload or particle advection | Scientific / weather use cases |
| Indoor mapping | Core footprint/level selection and a Bevy floor-picker UI exist; automatic vector-tile parsing and style wiring remain open | Building interiors |
| Custom GPU layer API | Bevy offers `PainterSet::CustomScene` for host-managed ECS geometry/materials; no raw render-pass callback exists | Extensibility |
| Free camera | ~~Pitch/bearing orbit model only~~ — quaternion-based `FreeCamera` now ships alongside the orbit `Camera` with `from_orbit()` interop for seamless mode switches. | Cinematic camera paths (resolved) |
| Additional projections | 9 projections (Mercator, Globe, VerticalPerspective, Equirectangular, AlbersEqualAreaConic, LambertConformalConic, EqualEarth, NaturalEarth, WinkelTripel) vs Mapbox's 10 | Cartographic flexibility |
| Layer draping on terrain | No render-to-texture draping of vector/raster layers onto 3D terrain | Fill/line on terrain |
| Collision spatial index | ~~Label collision is O(n²) brute-force~~ — `symbols::grid_index::GridIndex<T>` (public `Aabb2`/`GridIndex`) now backs `SymbolPlacementEngine::place_candidates` with O(n) amortised queries. 12 unit tests. | Performance with dense labels (resolved) |
| SVG icon rasterization | Bevy `SymbolIconProvider::register_svg` supports color RGBA and SDF textures; automatic atlas packing remains open | Icon support |
| Draco/meshopt mesh compression | No compressed 3D model loading | Large 3D model efficiency |
| Cooperative gestures | Bevy supports Ctrl+scroll and two-finger touch gating with an overlay prompt | Embedded map UX (implemented) |
| Slot-based layer ordering | ~~Layer order is stack-based~~ — `LayerSlot::{Bottom, Middle, Top}` now ships in `rustial_engine::style`; `StyleDocument::add_layer` places slotted layers in rank order (`Bottom` → `Middle` → `Top` → un-slotted) while preserving insertion order within each slot. Style-JSON `"slot"` field parsed. 9 unit tests. | Style composability (resolved) |
| Debug / devtools | Env-var traces only — no wireframe overlay, tile borders, GPU profiling | Developer experience |

---

### Phase 7 — Rendering realism — `DONE`

The highest-impact visual gaps. These are what users notice first.

| Item | Description | Priority |
|------|-------------|----------|
| Sky / atmosphere shader | Rayleigh + Mie scattering sky dome (12+4 ray-march steps), horizon gradient, configurable sun position, sun disk, Uncharted 2 tonemapping. Fullscreen-triangle pipeline in WGPU, `SkyConfig`/`ComputedSky` engine types, style-json `"sky"` parsing. Bevy sun-direction sync via `sky_sync` system. | `DONE` |
| Configurable lighting | Engine `LightConfig` with ambient (color, intensity), directional (color, intensity, direction, cast-shadows), and flat mode. Style-document integration (`lights` array). Uniform buffer shared across all lit shaders (fill-extrusion, model, terrain). Bevy `sync_lights` system for PBR parity. | `DONE` |
| Cascaded shadow maps | 2 cascade depth-only render passes with texel-grid snapping, slope-scale depth bias, and hardware PCF (`sampler_comparison`). `ShadowConfig` + `ComputedShadow` engine types with `compute_shadow_cascades()` frustum-slice algorithm. Shadow depth shader (`shadow_depth.wgsl`) with fill-extrusion & model caster pipelines. Shadow receiver sampling in `fill_extrusion.wgsl` and `model.wgsl`. Separate shadow bind groups (group 1 / group 2). Per-cascade uniform buffers. `PainterPass::ShadowDepth` inserted before OpaqueScene. Bevy `DirectionalLight::shadows_enabled` sync. 7 unit tests. Configurable via `LightConfig::shadow`. | `DONE` |
| Style transitions | `TransitionSpec` (duration + delay), `Transitioning<T>` wrapper with cubic ease-in-out, `LayerTransitionState` per layer in `MapState`. Per-frame zoom-dependent re-evaluation in `sync_attached_style_runtime()`. Global + per-layer transition specs. JSON `"transition"` parsing. 10 unit tests. | `DONE` |
| Layer draping / RTT | Per-tile 512×512 off-screen textures. Fill and generic vector batches rendered via orthographic projection matching tile geo bounds (`drape.wgsl`). Terrain shader composites drape over raster imagery with alpha blending (`terrain_drape.wgsl`). `DrapePipeline` + `DrapeTerrainPipeline` in WGPU. `PainterPass::DrapeLayers` inserted before OpaqueScene. `StyleLayer::is_draped()` + `VectorRenderMode::is_draped()` engine predicates. `FrameOutput::drape_enabled` flag. Bevy `PainterPass::DrapeLayers` variant. Cache with per-frame pruning. **Partial**: line batches use a different vertex format and still render directly in OpaqueScene. 14 engine unit tests + 1 headless GPU test + 2 painter-plan tests. | `DONE` |
| PBR materials for models | Cook-Torrance metallic-roughness PBR shader (`model.wgsl`) with GGX NDF, Smith-Joint visibility, Schlick Fresnel, Lambertian diffuse. Screen-space normal mapping via cotangent frame (`dpdx`/`dpdy`). Engine `PbrMaterial`, `TextureImage`, `AlphaMode` types. GLTF loader extracts base color, normal, metallic-roughness, occlusion, emissive textures. WGPU: material bind group (group 3) with uniform + 5 textures + sampler, 1×1 white placeholder for missing slots, `CachedModelMaterial` cache. Bevy: per-mesh `StandardMaterial` from `PbrMaterial`. 9 unit tests. | `DONE` |

### Acceptance criteria

- sky renders a physically plausible gradient with configurable sun angle
- buildings and models cast shadows that respond to light direction changes
- changing a paint property (e.g. `fill-color`) animates over the transition duration
- vector layers drape onto terrain without z-fighting ✅
- GLTF models render with full PBR material properties (textures, metallic, roughness, emissive) ✅

---

### Phase 8 — Advanced features — `IN PROGRESS`

Features that bring Rustial to full Mapbox v3 parity and beyond.

| Item | Description | Priority |
|------|-------------|----------|
| Weather / precipitation | Engine config + style-spec integration and a WGPU particle pipeline exist. No Bevy precipitation runtime, screen-space vignette or style-to-Bevy effect wiring. | Tier 1 — `PARTIAL` |
| Spatial predicates & geometry algorithms | `point_in_polygon`, `point_in_ring`, `geometry_contains_point`, `segments_intersect`, `segment_intersection`, `polygon_intersects_polygon`, `line_intersects_polygon`, `point_in_multi_polygon`. Distance ops: `point_to_segment_distance`, `point_to_line_distance`, `nearest_point_on_line`, `geometry_distance`. Computational geometry: `convex_hull` (Andrew's monotone chain), `polylabel` (pole of inaccessibility for label placement), `clip_line_to_bbox` (Cohen–Sutherland), `clip_polygon_to_bbox` (Sutherland–Hodgman), `classify_rings` (MVT ring classification). `Geometry::contains_point()` / `Geometry::distance_to()` trait extensions. `BoolExpression::Within(Geometry)` and `NumericExpression::Distance(Geometry)` spatial filter expressions. 53 unit tests. | Tier 1 — `DONE` |
| Raster particle / flow | Engine flow/config/style types and WGPU pipeline exist. Bevy does not currently upload raster arrays or run particle advection. | Tier 1 — `PARTIAL` |
| Free camera API | Quaternion-based `FreeCamera` alongside the existing orbit camera. Arbitrary position, orientation, up vector. `setFreeCameraOptions()` / `getFreeCameraOptions()`. Shipped as `rustial_engine::FreeCamera` (re-exported from facade) with `new()`, `from_orbit()`, `look_at()`, per-axis getters (`forward`/`up`/`right`), camera-relative and absolute view matrices, perspective/ortho switching, and 11 unit tests. | Tier 2 — `DONE` |
| Custom GPU layer API | Bevy exposes `PainterSet::CustomScene`, ordered after core scene sync and before overlays. Hosts can schedule custom ECS geometry/material updates there and register Bevy `Material` implementations. There is no raw render-pass callback contract. | Tier 2 — `PARTIAL` |
| Indoor mapping | Core provides building footprints, viewport intersection, active-level state and a level-tag filter. Bevy provides an `IndoorFloorPicker` UI node. Automatic indoor vector-tile parsing and wiring the picker to style reevaluation remain open. | Tier 2 — `PARTIAL` |
| Collision spatial index | Replace O(n²) brute-force collision with grid-based spatial index (matching Mapbox `grid_index.ts`). O(n log n) symbol placement. `GridIndex<T>` + `Aabb2` in `rustial_engine::symbols::grid_index`; cell size tied to `meters_per_pixel` (~64 px of world extent). 12 unit tests incl. brute-force equivalence on 500-box random workload. | Tier 2 — `DONE` |
| SVG icon pipeline | Bevy's `SymbolIconProvider::register_svg()` rasterizes SVG to color RGBA or linear R8 SDF textures, then registers them with the same symbol path as raster sprites. Existing sprite-sheet registration supplies atlas crops; automatic atlas packing is still open. | Tier 3 — `PARTIAL` |
| Additional projections | All five named projections are implemented. Core now exposes a segmented, UV-mapped tile projection mesh generator; renderer integration and projection-specific adaptive resampling/validation remain open. | Tier 3 — `PARTIAL` |
| Draco / meshopt decompression | glTF import rejects unsupported compression extensions; no Draco or meshopt decompressor is wired into the loader. | Tier 3 — `OPEN` |
| Slot-based layer ordering | Named insertion slots (`bottom`, `middle`, `top`) for Standard-style composability. `addLayer(layer, { slot: 'middle' })`. Shipped as `rustial_engine::LayerSlot` (`Bottom`/`Middle`/`Top` with `rank()`, `as_str()`, `from_str_ci()`), `StyleLayerMeta::slot: Option<LayerSlot>`, `StyleDocument::add_layer_in_slot()`, `layer_slot()`, `layer_ids_in_slot()`. Slotted layers sort by rank; un-slotted layers are appended on top (preserves legacy behaviour). Style-JSON `"slot"` field parsed case-insensitively with invalid-value error. 9 unit tests. | Tier 3 — `DONE` |
| Cooperative gestures | Bevy supports configurable Ctrl+scroll and two-finger touch gating, with a built-in prompt and public status resource. | Tier 3 — `DONE` |

### Acceptance criteria

- Bevy rain/snow particles render at 60 FPS with configurable density — open
- spatial predicates (point-in-polygon, intersection, containment, distance) with 53 passing tests ✅
- Bevy wind flow visualization animates on raster weather data — open
- free camera can orbit, fly through, and look in any direction
- a Bevy custom shader callback draws arbitrary geometry in map coordinates — open
- indoor vector-tile parsing and floor picker select and display the correct floor — open
- symbol placement with 10K+ labels stays under 2ms per frame

---

### Phase 9 — Developer experience and ecosystem — `LATER`

| Item | Description |
|------|-------------|
| Debug wireframe overlay | Toggle wireframe rendering for all geometry. Tile borders. Collision box visualization. |
| GPU profiling integration | `wgpu::RenderPassTimestampWrites` for per-pipeline frame timing. Dashboard-friendly metrics export. |
| Performance benchmarks | Criterion benchmarks for core-engine production paths with CI regression tracking. `rustial-engine` ships `terrain_mesh` (terrain mesh build 64×64 / 128×128 and cached terrain-manager updates) and `hot_paths` (`mvt_decode`, `vector_tessellation`, `symbol_placement`, `tile_selection`, engine frame preparation, point_in_polygon, polygon_intersects_polygon, convex_hull, polylabel, linestring_length, compute_raster_particle, FlowField::derived_max_speed). CI compiles, smoke-runs, saves `ci-master`, compares PRs at `--noise-threshold 0.10`, and validates the required corpus with `scripts/internal/validate-performance-contract.ps1`. GPU timestamp profiling remains a renderer/devtools track, not a core-engine blocker. |
| WASM target validation | Full test suite running under `wasm32-unknown-unknown`. WebGPU backend validation in browsers. |
| Documentation site | `mdbook` or equivalent with guides, API reference, migration notes, and cookbook examples. |
| Style editor | Interactive style-spec editor that live-reloads Rustial via the public API. |
| Plugin / extension API | Trait-based extension points for custom sources, custom layers, and custom controls. |

---

### Phase dependencies

| Phase | Depends on |
|-------|------------|
| Phase 7 (rendering realism) | v1.0-class implementation surface complete |
| Phase 8 (advanced features) | Phase 7 lighting + shadows (for indoor, weather, PBR) |
| Phase 9 (developer experience) | Independent, can proceed in parallel |
| Phase 10 (release robustness) | Independent; blocks every future public release |
