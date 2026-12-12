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