# Contributing to Rustial

Thank you for your interest in contributing!

## Getting Started

```bash
git clone https://github.com/federicomarcantognini/rustial.git
cd rustial
cargo build -p rustial
cargo test -p rustial-engine -p rustial-renderer-wgpu --all-features -j 1
```

The repository is private; use an account with access to it.

## Coding Standards

- **Idiomatic Rust** with zero-cost abstractions.
- Internal world-space and linear units are metres.
- Every library crate sets `#![warn(missing_docs)]` and
  `#![cfg_attr(not(test), deny(clippy::unwrap_used))]`: no `unwrap()` outside
  tests.
- Clippy must pass with `-D warnings` (see the commands below).
- Run `cargo fmt --all` before every commit.
- The Bevy and WGPU renderers must stay behaviour-identical. Engine logic
  belongs in `rustial-engine`, not in a renderer.

## Testing Strategy

- **Unit tests** live alongside the code they test (`#[cfg(test)] mod tests`).
- **Integration and headless render tests** live in each crate's `tests/`.
- **Benchmarks** use `criterion` in `rustial-engine` and
  `rustial-renderer-bevy` (`benches/`).

Don't build the Bevy and Scena renderers together with `--all-features`:
Scena forces glam's `scalar-math`, which conflicts with Bevy's SIMD reflect
types once both share a glam release. Test in renderer-disjoint columns
instead:

```bash
cargo test -p rustial-engine -p rustial-renderer-wgpu --all-features -j 1
cargo test -p rustial --no-default-features --features bevy-renderer,wgpu-renderer -j 1
cargo test -p rustial --no-default-features --features scena-renderer,wgpu-renderer -j 1
cargo clippy -p rustial-engine -p rustial-renderer-wgpu --all-features --all-targets -- -D warnings
cargo fmt --all -- --check
```

The full release matrix (examples, docs, MSRV, audit and wasm builds) is listed
in [RELEASING.md](RELEASING.md) and runs with
`./scripts/release.ps1 -Stage Validate`.

## Workspace Layout

| Crate | Purpose |
|-------|---------|
| `rustial-engine` | Framework-agnostic engine: geodetic math, projections, camera, tiles, layers, terrain, styles, data import |
| `rustial-renderer-wgpu` | Pure WGPU renderer |
| `rustial-renderer-bevy` | Bevy Engine renderer (behaviour-identical to WGPU) |
| `rustial-renderer-scena` | Scena scene-graph renderer |
| `rustial` | Public facade (thin wrapper + re-exports) |
| `rustial-examples` | Example binaries (`bevy_*`, `wgpu_*`, `wgpu_winit_*`, `scena_*`) |

`patches/` holds vendored wgpu, naga and Bevy crates with local fixes; read
[patches/README.md](patches/README.md) before changing them.

Feature flags are documented in the [README](README.md#feature-flags).

## Pull Request Process

1. Create a feature branch from `main`.
2. Make your changes with tests.
3. Run the test, Clippy and format commands above for every renderer column
   your change affects.
4. Add an entry under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for
   user-visible changes.
5. Open a PR with a description of what changed and why.

## Reporting Issues

Open an issue on GitHub with:
- What you expected to happen.
- What actually happened.
- Steps to reproduce.
- Rust version (`rustc --version`), OS, and renderer (WGPU, Bevy or Scena;
  native or browser backend).

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
