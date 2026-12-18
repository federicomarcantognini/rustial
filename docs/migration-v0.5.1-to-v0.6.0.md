# Migration notes: v0.5.1 to v0.6.0

## Bevy lighting

In v0.5.1, Bevy used fixed global ambient brightness of **80 cd/m²** and
**10,000 lux** for the sun. The engine's light intensity was baked into each
light's color. In v0.6.0, Bevy maps intensity multipliers to **800 cd/m²**
ambient brightness and **2,400 lux** for the sun or each configured fill light.
The default ambient and sun intensities remain `0.5`; this gives 400 cd/m²
ambient brightness and 1,200 lux direct illuminance. Fill lights are new and
none are configured by default; choose fill intensity as desired lux / 2,400.
Rustial's WGPU renderer continues to consume intensities as renderer-independent
multipliers rather than photometric units.

To approximately preserve the former Bevy intensity and white-light output,
scale old ambient intensities by `0.1` and old sun intensities by
`10,000 / 2,400` (about `4.17`). For example, the former default `0.5` values
map to ambient `0.05` and sun `2.08`. This is a starting point for matching
Bevy light output, not a guarantee of pixel-identical rendering.

`RustialBevyConfig` now exposes camera settings: tone mapping defaults to
`Tonemapping::None` (as it did in v0.5.1), and exposure defaults to
`Exposure::default()` (`EV100 = 9.7` in Bevy 0.20). v0.5.1 did not expose or
explicitly attach an exposure setting.
