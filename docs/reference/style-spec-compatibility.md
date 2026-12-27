# Style Spec Compatibility Matrix

Generated from `rustial_engine::style_json::style_spec_compatibility_matrix()`.

| Area | Item | Status | Notes |
| --- | --- | --- | --- |
| top-level | version, name, sources, layers | supported | Parsed as the core declarative style document. |
| top-level | projection, terrain, lights, sky, rain, snow, transition | supported | Resolved into runtime camera, terrain, lighting, weather, and transition state. |
| top-level | glyphs, sprite, metadata, center, zoom, bearing, pitch | supported | Parsed and included in ingestion preflight; sprite image loading is host-provided. Bevy and WGPU draw registered sprite icons. |
| top-level | imports, config, featuresets, models | planned | Recognized Mapbox v3 surfaces that need dedicated runtime support before they can be rendered faithfully. |
| sources | raster, raster-dem, geojson, vector, image, video, canvas, model, raster-array | supported | Source declarations parse to Rustial source kinds; resolve still requires host-provided runtime bindings. |
| sources | url, tiles, data, attribution, tileSize, minzoom, maxzoom, bounds, scheme | supported | Parsed into source metadata; tile min/max zoom is applied to runtime tile selection. `StyleSpecSource::tilejson_metadata` resolves explicit style overrides over host-fetched TileJSON and retains attribution for tile configuration/UI. See [provider guidance](../guides/attribution-and-tile-sources.md) for the integer source-zoom contract and host responsibilities. |
| sources | cluster, clusterMaxZoom, clusterRadius, clusterMinPoints, promoteId, generateId, lineMetrics, buffer, tolerance, volatile | supported | GeoJSON cluster options are applied to runtime sources; remaining source options are parsed and audited for ingestion/source factories. |
| layers | background, hillshade, raster, fill, line, circle, heatmap, fill-extrusion, symbol, model, raster-particle | supported | Mapped into runtime style-layer variants. |
| layers | source, source-layer, minzoom, maxzoom, slot, layout.visibility | supported | Mapped into layer metadata and source-layer selection. |
| paint/layout | background, raster opacity, hillshade colors, fill, line, circle, heatmap, fill-extrusion, raster-particle paint | supported | Parsed as constants, zoom stops, or supported expressions where the runtime layer exposes equivalent state. |
| paint/layout | symbol text/icon fields, placement, spacing, overlap, anchors, writing mode, fit, offset, opacity | supported | Mapped into symbol layout and collision placement. Bevy and WGPU draw icons registered through their host-owned SymbolIconProvider APIs. |
| paint/layout | filter | supported | Parsed as executable boolean predicates and evaluated before vector rendering, tile query payload construction, and source-layer refresh. |
| paint/layout | unsupported paint/layout properties | planned | Detected by the audit so styles can degrade predictably instead of silently claiming full support. |
| expressions | literal, get, has, feature-state, zoom, pitch, interpolate, step, match, case, coalesce, numeric/string/bool conversion and arithmetic | supported | Parsed for the value types implemented by the current style runtime. |
| expressions | unsupported expression operators in parsed properties | rejected | Rejected with StyleSpecError instead of being rendered incorrectly. |
| unknown spec items | unknown source types and layer types | rejected | Rejected by the audit because Rustial cannot infer their render semantics. |

## Contract

- `supported` means Rustial parses the field and resolves it into runtime style state.
- `ignored-with-warning` means Rustial accepts the field for compatibility audits and reports that a host/runtime integration must handle it explicitly.
- `rejected` means Rustial refuses the style surface because rendering it would be misleading.
- `planned` means the audit recognizes the style-spec surface but the runtime does not yet implement it.

The CI style-compatibility contract checks this document against the Rust matrix and runs fixture audits for representative MapLibre/Mapbox style JSON.
