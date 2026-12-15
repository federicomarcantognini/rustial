# rustial-renderer-bevy

Bevy renderer integration for Rustial.

This crate bridges retained frame output from `rustial-engine` into Bevy 0.20
so client applications can use Rustial through a Bevy-native renderer path.

The native renderer uses Bevy's `zstd_c` decoder for KTX2 textures, retaining
the default 2D, 3D, UI, audio, animation, and glTF capabilities. Bevy 0.20's
`default`/`3d` feature bundles instead select the pure-Rust `ruzstd` decoder
(`zstd_rust`), whose releases before 0.9.1 are affected by
[RUSTSEC-2026-0344](https://rustsec.org/advisories/RUSTSEC-2026-0344), so those
capabilities are selected explicitly instead of enabling that bundle.
Hosts should also set `default-features = false` on their Bevy dependency;
a host that does enable `zstd_rust` must lock `ruzstd` 0.9.1 or newer.
The separate WGPU-only WebAssembly build does not depend on this native decoder.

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
See [tile providers and attribution](../../docs/attribution-and-tile-sources.md)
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
