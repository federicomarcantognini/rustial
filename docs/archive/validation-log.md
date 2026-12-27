# Validation log (archived)

> Historical validation notes for releases up to 0.8.3, moved out of
> [status.md](../status.md). New release evidence is written by
> `scripts/release.ps1 -Stage Validate` under `target/release-evidence/`
> and attached to each GitHub release; per-change results belong in the
> pull request.

Latest release validation for Rustial 0.8.3 (Windows):

- `.\scripts\release.ps1 -Stage Validate -Version 0.8.3` — passed the full
  build, test, Clippy (`-D warnings`), formatting, documentation, MSRV,
  cross-parity compile and WebAssembly gates. Evidence:
  `target/release-evidence/validation-0.8.3-20261221_205353.md`.
- After the shallow-view selection guard was tightened, all 1,858
  `rustial-engine` tests passed and strict engine/WGPU Clippy passed.
- `cargo audit` passed with two configured allowlisted unmaintained-dependency
  warnings: `rustybuzz` (`RUSTSEC-2026-0206`) and `ttf-parser`
  (`RUSTSEC-2026-0192`). No compiler or Clippy warnings were emitted.

Latest Bevy visualization-update validation:

- `RUSTIAL_REQUIRE_GPU=1 cargo test -p rustial-renderer-bevy --test parity_test bevy_ -- --nocapture` — 9 passed; includes strict GridScalar and PointCloud RMSE update assertions.

Latest public-builder error-policy validation:

- `cargo test -p rustial` — 11 unit tests, 5 integration tests, and 1 doctest passed.
- `.\scripts\release.ps1 -ContractOnly -Version 0.3.0` — release and style compatibility contract checks passed.

Latest vector-import and independent-metre validation (Windows, Rust 1.97.1):

- `cargo test -p rustial-engine --all-features --quiet` — 1606 unit tests and
  11 doctests passed; 12 existing ignored doctests remain ignored.
- `cargo test -p rustial --no-default-features --features geojson,shapefile,geopackage --quiet`
  — 11 unit tests, 5 integration tests, and 1 doctest passed; 3 doctests ignored.
- `cargo test -p rustial-engine --release --features geojson --lib geojson::tests --quiet`
  — 7 tests passed, including rejected out-of-range and malformed coordinates.
- `cargo clippy -p rustial-engine -p rustial --all-features --all-targets -- -D warnings`
  — passed. Engine library Clippy also passed independently without features
  and with each of `geojson`, `shapefile`, and `geopackage`.
- `cargo check --workspace --all-features` — passed.
- `cargo check -p rustial --target wasm32-unknown-unknown --no-default-features --features geojson,shapefile`
  — passed; the pure-Rust upload/reprojection paths compile for the web.
- `cargo test -p rustial-engine --target wasm32-unknown-unknown --features geopackage --test wasm_geopackage`
  with `wasm-bindgen-test-runner` and LLVM `clang` — 3 tests passed inside
  WebAssembly (UTM reprojection of 716 features, CRS override, error paths).
  `rustial` also builds for the web with `geojson,geopackage,shapefile`.
- Bevy renderer on the web: the facade with `bevy-renderer,terrain-rgb,geojson`
  and the renderer with `bevy/webgpu` build for `wasm32-unknown-unknown` without
  a C toolchain. A terrain, hillshade, fill, dashed-line, and circle scene
  renders without validation errors in Edge over WebGL2 (ANGLE D3D11) and
  browser WebGPU.
- `cargo fmt --all -- --check` and release/style contract validation — passed.

The [import guide](../../crates/rustial-engine/README.md#vector-dataset-import)
documents the bundled EPSG catalogue, datum/grid and vertical limits, extent
estimates, CPG precedence, ZIP budget, and host-owned CAD conversion.
