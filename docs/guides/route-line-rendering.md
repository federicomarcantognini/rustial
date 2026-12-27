# Route line rendering

`VectorStyle::line` and runtime `LineStyleLayer` expose three engine-owned
route-line options:

- `with_line_casing(color, additional_width_pixels)` tessellates a wider stroke
  behind the main stroke. The supplied width is added on each side; casing
  shares the primary line's cap, join, and dash settings.
- `with_direction_arrows(spacing_pixels, size_pixels)` places forward-pointing
  triangles at regular intervals along each line. Spacing and size are screen
  pixels converted with the current metres-per-pixel value. Arrowheads inherit
  the line color (or gradient) and share the line's pattern/depth pipeline.
- `with_depth_policy(OverlayDepthPolicy::AlwaysOnTop)` disables scene-depth
  occlusion for the line. `DepthTest` and `DepthTestWithBias` retain depth
  interaction. Both Bevy and WGPU consume the same engine-tessellated geometry
  and the same policy.

These are host-authored Rust options on `VectorStyle` and `LineStyleLayer`, not
new Mapbox style-JSON paint properties. The checked-in `LineStyleLayer` is a
runtime typed layer (not a serde style-JSON schema); integrations that load
style JSON should configure these options through their host-side layer setup.

The casing and arrows are appended to the ordinary engine line mesh, so each
renderer uses its existing line tessellation upload and line pipeline. No
renderer-specific geometry or geospatial placement is introduced.

Arrow triangles carry a line-mesh marker that makes both renderers bypass dash
fragment rejection for the triangles; route dashes therefore do not hide
direction arrows.

## Mapbox reference behavior

The checked-in Mapbox GL JS source declares line paint properties such as
`line-width`, `line-gap-width`, `line-offset`, `line-dasharray`, `line-pattern`,
and `line-gradient`
(`resources/mapbox-gl-js/src/style/style_layer/line_style_layer_properties.ts`,
lines 47–60); this checkout has no separate native `line-casing` paint
property. The casing API here therefore provides an engine-side equivalent of
the common stacked-line-layer casing treatment, without claiming a new
Mapbox-style JSON property.

Mapbox declares `symbol-placement` values `point`, `line`, and `line-center`,
plus `symbol-spacing`
(`resources/mapbox-gl-js/src/style/style_layer/symbol_style_layer_properties.ts`,
lines 22–26). Its `symbol_layout.ts` line-placement branch calls `getAnchors`
with the configured spacing (lines 1087–1105), and
`resources/mapbox-gl-js/src/symbol/get_anchors.ts` resamples the path at those
intervals. Rustial's route arrows use the same path-following, repeated-anchor
idea, but generate simple arrow triangles directly; they are not a full
Mapbox symbol-placement/collision implementation and are not style-JSON
`symbol` icons.

When Bevy has terrain draping enabled, a line with an explicit non-default
depth policy is routed through the direct line material so the selected depth
pipeline is honored; default depth-tested lines retain the terrain drape path.
WGPU line layers already render through the direct line pipeline.
