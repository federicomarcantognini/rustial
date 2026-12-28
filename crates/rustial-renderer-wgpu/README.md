# rustial-renderer-wgpu

Pure Rust WGPU renderer for Rustial.

This crate consumes retained frame output from `rustial-engine` and renders the
map through WGPU for native and WebGPU-capable targets.

Most applications should depend on the [`rustial`](https://crates.io/crates/rustial) facade crate instead.

The shared engine `VectorStyle` can opt line arrows into screen-facing
billboards with `.with_direction_arrows(spacing_px, size_px)` followed by
`.with_screen_facing_direction_arrows()`. Spacing and size are logical pixels;
the renderer applies the current output pixel ratio. Ground-plane arrows
remain the default.