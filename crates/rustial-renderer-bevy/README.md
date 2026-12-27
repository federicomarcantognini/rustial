# rustial-renderer-bevy

Bevy renderer integration for Rustial.

This crate bridges retained frame output from `rustial-engine` into Bevy 0.20
so client applications can use Rustial through a Bevy-native renderer path.

Rustial selects Bevy's 2D, 3D, UI, audio, animation, and glTF capabilities
explicitly rather than through Bevy 0.20's `default`/`3d` bundles, which force
the pure-Rust `ruzstd` decoder; its releases before 0.9.1 are affected by
[RUSTSEC-2026-0344](https://rustsec.org/advisories/RUSTSEC-2026-0344).
Hosts should also set `default-features = false` on their Bevy dependency.

Zstd is only needed for Bevy's compressed tonemapping and SMAA lookup tables
(`tonemapping_luts`, `smaa_luts`). Rustial's own camera uses
`Tonemapping::None`, so the decoder is a feature choice:

| Feature | Decoder | Notes |
| --- | --- | --- |
| `zstd_c` (default) | `zstd-sys` | Compiles C; wasm32 builds need clang. |
| `zstd_rust` | `ruzstd` | Pure Rust; lock `ruzstd` 0.9.1 or newer. |
| neither | none | No LUT-based tonemappers or SMAA LUTs. |

Through the `rustial` facade, `bevy-renderer` enables no decoder; add
`bevy-zstd-c` or `bevy-zstd-rust` to choose one.

## WebAssembly

The renderer builds for `wasm32-unknown-unknown` with Bevy's `webgl2` or
`webgpu` feature. Ground tiles, terrain, and hillshade read their per-instance
data from a float texture rather than a storage buffer, so the same shaders run
on WebGL2, which has no vertex-stage storage buffers. Hosts targeting both can
enable Bevy's `webgpu` feature: browsers with WebGPU use it, and the rest fall
back to WebGL2.

The workspace's Bevy PBR patch registers `bevy_pbr::render::mesh_bindings`
before the first render extraction, after the GPU limits are known. Hosts
using unpatched Bevy may still see a transient unresolved-import warning
while Bevy loads that module asynchronously and retries affected pipelines.

On WebGL2, the workspace's Bevy render patch stores BGRA8 image assets as
RGBA8 and swaps their red and blue bytes before upload. This preserves their
colors and sRGB setting without using WebGL2's unsupported BGRA pixel format.
Rustial itself creates no BGRA8 images; with unpatched Bevy, hosts targeting
WebGL2 must create their own images as RGBA8. Hosts that bypass Bevy's image
assets and upload raw textures must always supply RGBA8 bytes and use an RGBA8
texture format.

See the workspace README for project-level usage and release notes.

## Symbol icons

The Bevy renderer draws placed `icon-image` symbols from host-loaded textures.
Rustial does not fetch or decode style sprite assets for the host. Register each
resolved sprite id with its texture handle, full texture size, and crop metadata
using `SymbolIconProvider`:

```rust,no_run
use bevy::prelude::*;
use rustial_engine::SpriteImage;
use rustial_renderer_bevy::{SymbolIconProvider, SymbolIconTexture};

fn register_symbol_sprite(
    provider: &mut SymbolIconProvider,
    texture: Handle<Image>,
    sprite_sheet_size: UVec2,
    sprite: &SpriteImage,
) -> Result<(), rustial_renderer_bevy::SymbolIconTextureError> {
    let icon = SymbolIconTexture::from_sprite(texture, sprite_sheet_size, sprite, false)?;
    provider.register(sprite.id.clone(), icon);
    Ok(())
}
```

Set `sdf` to `true` for a signed-distance image; it uses the symbol fill color.
SDF textures must use a linear format such as `R8Unorm` or `Rgba8Unorm`, not
an sRGB format. Color sprites preserve their source colors and use symbol
opacity. The WGPU renderer supports the same placed icon geometry through its
host-owned `SymbolIconProvider`, which accepts decoded RGBA images.

## Tile providers and credits

**The default Natural Earth basemap stops at source zoom 6.** Higher camera
zooms only magnify that imagery. Use `TileFetchConfig::natural_earth()` to name
this preset, or configure a different provider for detailed maps.

Applications must replace the native library `User-Agent` with their own
identity/contact URL and display their provider's required attribution.
`TileFetchConfig::from_tilejson` retains URL, zoom limits and attribution.
With `style-json`, `TileFetchConfig::from_style_source` resolves explicit style
overrides over fetched TileJSON before constructing the configuration.

`AttributionPlugin` plus `AttributionOverlay` on a `MapCamera` opt into a
viewport-local, plain-text credit panel. It follows built-in credits live,
and deduplicates loaded host-source credits registered in `AttributionSources`,
or accepts an explicit credits override. Providers requiring clickable links
need a host-owned UI.
See [tile providers and attribution](../../docs/guides/attribution-and-tile-sources.md)
for metadata resolution, browser restrictions and viewport behavior.

## Custom Bevy layers

Use the engine's `LayerKind::Custom` for host-owned layer data and register a
Bevy system in the public painter schedule to synchronize its entities. The
system can downcast custom layers through `MapStateResource::layers()` and own
its mesh, material, and entity lifecycle. `PainterSet::CustomScene` runs after
Rustial's scene synchronization and before overlays:

```rust,no_run
use bevy::prelude::*;
use rustial_renderer_bevy::{MapStateResource, PainterSet, RustialBevyPlugin};

fn configure(app: &mut App) {
    app.add_plugins(RustialBevyPlugin)
        .add_systems(Update, sync_my_layer.in_set(PainterSet::CustomScene));
}

fn sync_my_layer(map: Res<MapStateResource>, mut commands: Commands) {
    // Read host-owned LayerKind::Custom data from `map.layers()` and update
    // entities owned by the host. Tag spawned entities for later replacement.
    let _ = (&map, &mut commands);
}
```

Use Bevy's normal ECS and material APIs to own custom draw pipelines. Mutate
the engine map in `RustialSet::Host` and use `RustialSet::PostEngine` when custom
synchronization needs freshly computed frame output.

## Indoor floors

`rustial_engine::IndoorBuilding` stores a footprint, ordered levels and the
selected floor. `intersects_viewport` discovers buildings in the current view;
`level_filter("level")` creates a filter for integer or semicolon/comma
separated level tags. Attach `IndoorFloorPicker::new(&building)` to a Bevy UI
`Node` to create level buttons. Read its selected level and apply it to the
building and active style filter in a host system.

## Geographic UI markers

Attach `GeoUiMarker` to a root Bevy UI `Node` to place that node and its
children at a `GeoCoord`. Rustial updates the root's absolute `left`/`top`
values against the current map camera and viewport before Bevy UI layout. The
geographic point is the root node's top-left; use `with_offset_px` to position
the node around it. Each marker remains its own ECS entity, so picking events
are delivered to the corresponding marker rather than a shared batch.

```rust,no_run
use bevy::picking::events::{PointerClick, PointerOver};
use bevy::prelude::*;
use rustial_engine::GeoCoord;
use rustial_renderer_bevy::{GeoUiMarker, RustialBevyPlugin};

fn spawn_marker(mut commands: Commands) {
    commands
        .spawn((
            Node {
                width: Val::Px(36.0),
                height: Val::Px(36.0),
                ..default()
            },
            BackgroundColor(Color::srgb(0.9, 0.2, 0.1)),
            GeoUiMarker::new(GeoCoord::from_lat_lon(48.8566, 2.3522))
                .with_offset_px(Vec2::new(-18.0, -36.0)),
            Pickable::default(),
        ))
        .observe(|_: On<PointerClick>| println!("map marker clicked"))
        .observe(|_: On<PointerOver>| println!("map marker hovered"));
}
```

This uses Bevy 0.20's concrete event types (`PointerClick` and `PointerOver`).
The host must enable Bevy's `ui` feature and install the UI and picking plugins;
`DefaultPlugins` does so when the `ui`/picking features are enabled. If building
a custom plugin set, install `UiPlugin` and `DefaultPickingPlugins` (and keep
the `ui_picking` backend feature enabled). Markers draw over the scene by
default. Call `with_occlusion()` to hide the UI tree (including from picking)
when the anchor is behind map ground or a mesh tagged with
`GeoUiMarkerOccluder`. Tag the opaque `Mesh3d` entities that should obstruct
markers; this tests the anchor against CPU geometry, not individual UI
pixels or the GPU depth buffer. To mirror Rustial's map-label collision visibility, use
`GeoUiMarker::with_collision_label(layer_name, feature_id)` matching a
`MapLabelLayer` name and `MapLabel.id`; the marker hides when that engine label
is collision-hidden. For UI-only content, submit a `MapLabel::for_ui` with
the node's logical-pixel bounds relative to its anchor. For example, a 36×36
pill offset by `(-18, -36)` reserves `[-18, -36, 18, 0]`. This rectangle
competes with map text and other markers without rendering a duplicate label.

## Screen-facing line direction arrows

Line direction arrows are ground-plane triangles by default. To keep the route
arrows screen-facing and fixed in logical pixels while zooming and rotating the
map, opt into billboard mode on the engine style:

```rust,no_run
use rustial_engine::VectorStyle;

let route_style = VectorStyle::line([0.1, 0.5, 0.9, 1.0], 4.0)
    .with_direction_arrows(72.0, 12.0)
    .with_screen_facing_direction_arrows();
```

The shared engine line mesh carries the route anchor and projected tangent;
Bevy and WGPU apply the same viewport-space triangle expansion in their line
vertex shaders. Billboard arrows use the direct depth-tested line pass in Bevy
rather than the offscreen terrain-drape pass. The engine still samples terrain
elevations into the line geometry, and the layer's configured depth policy is
preserved (the default depth-test policy keeps terrain occlusion).

## SVG symbol icons

`SymbolIconProvider::register_svg` rasterizes SVG bytes directly into the
symbol icon path. Set `sdf` to `true` for a linear R8 signed-distance texture,
or `false` for color RGBA. The existing `register_sprite_sheet` method can
register crops from a texture atlas:

```rust,no_run
use bevy::prelude::*;
use rustial_renderer_bevy::SymbolIconProvider;

fn register_icons(
    mut provider: ResMut<SymbolIconProvider>,
    mut images: ResMut<Assets<Image>>,
    svg_bytes: &[u8],
) {
    let _ = provider.register_svg(&mut images, "station", svg_bytes, 128, true);
}
```
