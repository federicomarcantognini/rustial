# rustial-renderer-bevy

Bevy renderer integration for Rustial.

This crate bridges retained frame output from `rustial-engine` into Bevy 0.19
so client applications can use Rustial through a Bevy-native renderer path.

The native renderer uses Bevy's `zstd_c` decoder for KTX2 textures, retaining
the default 2D, 3D, UI, audio, animation, and glTF capabilities. Bevy 0.19's
`default`/`3d` feature bundles select an older Rust decoder affected by
[RUSTSEC-2026-0344](https://rustsec.org/advisories/RUSTSEC-2026-0344), so those
capabilities are selected explicitly instead of enabling that bundle.
Hosts should also set `default-features = false` on their Bevy dependency
to avoid re-enabling the vulnerable decoder through Cargo feature unification.
The separate WGPU-only WebAssembly build does not depend on this native decoder.

See the workspace README for project-level usage and release notes.