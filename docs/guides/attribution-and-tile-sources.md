# Tile providers and attribution

## Default basemap: Natural Earth, **source zoom 0–6 only**

Rustial's default raster endpoint is OpenFreeMap's Natural Earth imagery.
It needs no API key, but **camera zoom above 6 only magnifies zoom-6 tiles**.
It is not a street-level basemap. `TileFetchConfig::natural_earth()` names this
preset explicitly; `Default` selects the same source. Replace the URL and
source zoom limits together when selecting a detailed provider.

## Identify your application

Native default requests identify the library as
`rustial/<crate-version> (+https://github.com/federicomarcantognini/rustial)`.
**Applications must set their own name, version and contact URL** and follow
the provider's request, caching and attribution policies. Set
`TileFetchConfig::user_agent` in Bevy, or the `User-Agent` entry in
`PooledRasterTileSourceConfig::headers` for engine/WGPU hosts. Browsers control
`User-Agent`; they may ignore or forbid custom values. Do not rely on this
header to identify a browser application to its provider.

## Preserve source metadata

Both tile configurations retain `attribution: Option<String>`. The engine
does not render UI; each host is responsible for displaying provider credits.
Attribution changes do not rebuild the Bevy tile layer; user-agent changes do
so new requests use the new identity.

Use `PooledRasterTileSourceConfig::from_tilejson(&metadata)` or
`TileFetchConfig::from_tilejson(&metadata)` instead of copying only its URL.
These pass through the first template, source zoom limits and attribution
verbatim, including HTML. Missing attribution remains `None`, never the
Natural Earth credits. Empty/missing URLs and invalid zoom ranges fail.
The pooled engine source supports TileJSON TMS through `{-y}` URL expansion.
Bounds and additional templates remain available in the original metadata;
these convenience configurations do not implement bounds clipping or
load balancing among templates.

For style sources, fetch URL-backed TileJSON in the host, then resolve it:

```rust,ignore
let mut config = TileFetchConfig::from_style_source(&style_source, Some(&fetched_tilejson))?;
config.user_agent = "my-map/1.0 (+https://example.org/contact)".into();
```

`TileFetchConfig::from_style_source` (enable the renderer's `style-json`
feature) and `PooledRasterTileSourceConfig::from_style_source` (enable the
engine's `style-json` feature) both call `tilejson_metadata` internally before
constructing a config. These are the concrete style-to-fetch construction
seams; hosts do not need to remember a separate resolution step.

For inline style templates use `tilejson_metadata(None)`. Explicit style
templates, attribution, zoom range, bounds and scheme override fetched
TileJSON, matching MapLibre's `src/source/load_tilejson.ts`. An explicit empty
attribution clears fetched credits; only omit credits if provider terms allow
it. The resolver accepts integer source zoom levels in 0–30, as required by
the engine tile config; it rejects fractional values instead of silently
rounding. It does not fetch metadata or construct runtime sources.

## Optional Bevy attribution panel

With Bevy UI/text plugins installed:

```rust,ignore
use rustial_renderer_bevy::{AttributionOverlay, AttributionPlugin, MapCamera};
use bevy::prelude::*;

app.add_plugins(AttributionPlugin);
// Run once after Rustial has spawned its MapCamera:
fn enable_credits(mut commands: Commands, cameras: Query<Entity, With<MapCamera>>) {
    for camera in &cameras {
        commands.entity(camera).insert(AttributionOverlay::default());
    }
}
```

The plugin and camera component are both opt-in. `None` follows the built-in
HTTP configuration's credits live (with `http-tiles`) and combines them with
`AttributionSources`, a resource initialized by the plugin. After successful
configuration/loading of each host-owned source, call
`sources.set_tilejson(source_id, &resolved_metadata)`. Remove its entry from
`sources.attributions` when unloading or hiding that source. Credits are
deduplicated after HTML-to-text conversion; shorter entries already contained
in a longer entry are omitted, matching MapLibre's aggregation policy.
`AttributionOverlay { attribution: Some(combined_credits) }` instead supplies
an explicit replacement for the aggregated list. No automatic visible-source
discovery is implied. Removing the component/camera removes
its panel. Empty credits and inactive cameras hide it.

The panel uses `MapStateResource::logical_viewport_rect()` for current-frame
size. A root `UiTargetCamera` targets the map camera, so Bevy applies that
camera's viewport origin and render-target scale, including offscreen targets,
non-primary windows and HiDPI displays. `UiScale` is accounted for separately.
There is no primary-window query or engine map/camera mutation.

The generated root carries `rustial::bevy::AttributionRoot` (also exported
by `rustial_renderer_bevy`). Use `Without<AttributionRoot>` in queries for
host UI roots with `UiTargetCamera` to skip the attribution panel. To find the
panel root specifically, use `With<AttributionRoot>`.

The bottom-right panel clips to the map viewport and displays readable plain
text on a translucent background. HTML tags are not executed, and common
entities are decoded. **Links are not clickable.** If provider terms require
links, logos, a full credit list that will not fit, or a different presentation,
use host-owned UI with the retained attribution HTML rather than this panel.
WGPU hosts likewise provide their own UI using the same source metadata.

Reference behavior: MapLibre `src/ui/control/attribution_control.ts` reads
credits from used sources. This minimal Bevy panel follows the built-in
source, or explicitly supplied host credits; it is not a full DOM control.

## Network validation limits

Focused tests use deterministic metadata and headless Bevy UI layout. They do
not validate live provider availability, licensing compliance, quotas or rate
limits. A valid application user agent does **not** guarantee that HTTP 429
responses disappear: concurrent traffic, provider quotas, shared IP addresses,
request cadence and provider policy still apply.
