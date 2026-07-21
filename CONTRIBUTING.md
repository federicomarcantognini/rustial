# Contributing to Rustial

Thank you for your interest in contributing!

## Getting Started

```bash
git clone https://github.com/user/rustial.git
cd rustial
cargo build --workspace --all-features
cargo test --workspace --all-features
```

## Coding Standards

- **Idiomatic Rust** with zero-cost abstractions.
- `#![warn(missing_docs)]` on all library crates.
- `clippy --all-targets --all-features -- -D warnings` must pass.
- `cargo fmt --all` before every commit.
- No `unwrap()` outside of tests (`#[cfg_attr(not(test), deny(clippy::unwrap_used))]`).

See `IMPLEMENTATION_PLAN.md` section 6 for the full coding standards.

## Testing Strategy

- **Unit tests** alongside the code they test (`#[cfg(test)] mod tests`).
- **Property-based tests** via `proptest` for math crates.
- **Benchmarks** via `criterion` for engine and math crates.
- Run the full suite: `cargo test --workspace --all-features`.

See `IMPLEMENTATION_PLAN.md` section 7 for the testing strategy.

## Workspace Layout

| Crate | Purpose |
|-------|---------|
| `rustial-math` | Pure math: ellipsoid, projections, tile math |
| `rustial-engine` | Framework-agnostic engine: camera, layers, tiles, terrain |
| `rustial-renderer-wgpu` | Pure WGPU renderer |
| `rustial-renderer-bevy` | Bevy Engine renderer |
| `rustial` | Public facade (thin wrapper + re-exports) |
| `rustial-examples` | Example binaries |

## Feature Flags

| Flag | Crate | Description |
|------|-------|-------------|
| `geojson` | engine | GeoJSON parsing |
| `shapefile` | engine | Shapefile parsing |
| `gltf` | engine | GLTF 3D model loading |
| `obj` | engine | OBJ 3D model loading |
| `disk-cache` | engine | On-disk tile cache |
| `wgpu-renderer` | facade | WGPU renderer (default) |
| `bevy-renderer` | facade | Bevy renderer |

## Pull Request Process

1. Create a feature branch from `master`.
2. Make your changes with tests.
3. Ensure `cargo test --workspace --all-features` passes.
4. Ensure `cargo clippy --workspace --all-targets --all-features -- -D warnings` passes.
5. Ensure `cargo fmt --all -- --check` passes.
6. Open a PR with a description of what changed and why.

## Reporting Issues

Open an issue on GitHub with:
- What you expected to happen.
- What actually happened.
- Steps to reproduce.
- Rust version (`rustc --version`) and OS.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
