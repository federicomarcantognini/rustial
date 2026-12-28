# Releasing `rustial`

## Prerequisites

- Rust `1.97.1` installed.
- MSRV toolchain installed with `rustup toolchain install 1.97.1`.
- `wasm32-unknown-unknown` target installed with `rustup target add wasm32-unknown-unknown`.
- `cargo-audit` installed with `cargo install cargo-audit --locked`.
- crates.io owner access for all published crates.
- PowerShell available when using the scripted release flow locally.

## Validation checklist

Before running validation, confirm the intended release version is already set
consistently in the workspace manifest and release notes:

- `Cargo.toml` workspace package version
- internal workspace dependency versions in `Cargo.toml`
- `CHANGELOG.md` release heading
- planned git tag
- `scripts/release.ps1 -Stage DryRun -Version <version>` argument

The checked-in manifest version is the source of truth. Do not publish or tag a
release when the roadmap, changelog, and Cargo metadata disagree.

Run these checks before publishing.

The `scena` renderer forces glam's `scalar-math` feature, which is incompatible
with Bevy's SIMD reflect types once Cargo unifies features on a shared glam
release. Today scena links glam 0.32 and Bevy 0.20 glam 0.33, so the conflict is
dormant, but the gate stays independent of that coincidence: it covers every
feature across three renderer-disjoint invocations — the renderer-independent
core (engine + wgpu), the Bevy + wgpu column, and the scena + wgpu column:

- `./scripts/release.ps1 -ContractOnly -Version <version>`
- `cargo build -p rustial-engine -p rustial-renderer-wgpu --all-features -j 1`
- `cargo test -p rustial-engine -p rustial-renderer-wgpu --all-features -j 1 -- --test-threads=1`
- `cargo clippy -p rustial-engine -p rustial-renderer-wgpu --all-features --all-targets -- -D warnings`
- `cargo test -p rustial-renderer-bevy --lib --test host_api --test plugin_startup --test shader_sources --test parity_test -j 1 -- --test-threads=1`
- `cargo test -p rustial --no-default-features --features bevy-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj -j 1 -- --test-threads=1`
- `cargo test -p rustial-examples --no-default-features --features bevy-examples,wgpu-examples -j 1 -- --test-threads=1`
- `cargo clippy -p rustial --no-default-features --features bevy-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj --all-targets -- -D warnings`
- `cargo clippy -p rustial-examples --no-default-features --features bevy-examples,wgpu-examples --all-targets -- -D warnings`
- `cargo test -p rustial --no-default-features --features scena-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj -j 1 -- --test-threads=1`
- `cargo test -p rustial-examples --no-default-features --features scena-examples,wgpu-examples -j 1 -- --test-threads=1`
- `cargo clippy -p rustial --no-default-features --features scena-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj --all-targets -- -D warnings`
- `cargo clippy -p rustial-examples --no-default-features --features scena-examples,wgpu-examples --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `cargo doc -p rustial-engine -p rustial-renderer-wgpu --no-deps --all-features`
- `cargo doc -p rustial --no-default-features --features bevy-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj --no-deps`
- `cargo doc -p rustial --no-default-features --features scena-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj --no-deps`
- `cargo +1.97.1 check -p rustial-engine -p rustial-renderer-wgpu --all-features`
- `cargo +1.97.1 check -p rustial --no-default-features --features bevy-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj`
- `cargo +1.97.1 check -p rustial --no-default-features --features scena-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj`
- `cargo audit`
- `cargo test --package rustial --features cross-parity --no-run`
- `cargo build --target wasm32-unknown-unknown -p rustial --features wgpu-renderer --no-default-features`
- `cargo build --target wasm32-unknown-unknown -p rustial --no-default-features --features bevy-renderer,terrain-rgb,geojson`
- `cargo build --target wasm32-unknown-unknown -p rustial-renderer-bevy --no-default-features --features http-tiles,bevy/webgpu`

The serialized `-j 1` build and test commands are intentional for release validation on Windows. They avoid a toolchain/linker stability issue seen when many example binaries are compiled in parallel.

The same validation set is automated by `scripts/release.ps1 -Stage Validate`
and by the manual/tag-driven GitHub Actions release workflow.

`scripts/release.ps1 -Stage Validate` writes a validation record under
`target/release-evidence/` containing the exact command set, OS, toolchain
versions, requested crate version, status, and any failure. Keep the relevant
evidence file with the release notes or release issue when publishing.

The release contract validator is intentionally separate from the expensive
build/test commands. It fails fast when Cargo versions, internal workspace
dependency versions, `CHANGELOG.md`, release documentation, CI/release workflow
gates, style-spec compatibility documentation, support-contract tests, or the
public facade panic policy drift out of sync. `-ContractOnly` also runs the
style-compatibility contract guard so the committed matrix in
`docs/reference/style-spec-compatibility.md` stays tied to the Rust audit API.

## Publish order

Workspace crates must be published in dependency order:

1. `rustial-engine`
2. `rustial-renderer-wgpu`
3. `rustial-renderer-bevy`
4. `rustial-renderer-scena`
5. `rustial`

`rustial` depends on every renderer crate, including the optional
`rustial-renderer-scena`. crates.io rejects a package whose dependencies,
optional ones included, are not published, so all three renderers must be
published before the facade.

`rustial-examples` is `publish = false` and should not be released.

## Dry-run sequence

Because Cargo validates dependency versions against crates.io during packaging, later crates cannot pass `cargo publish --dry-run` until their internal dependencies are already available on crates.io.

Run dry-runs in the same order as publication:

1. `cargo publish --dry-run -p rustial-engine`
2. Wait for `rustial-engine` `<version>` to become available on crates.io.
3. `cargo publish --dry-run -p rustial-renderer-wgpu`
4. `cargo publish --dry-run -p rustial-renderer-bevy`
5. `cargo publish --dry-run -p rustial-renderer-scena`
6. Wait for all three renderer crates to become available on crates.io.
7. `cargo publish --dry-run -p rustial`

The reproducible scripted path is:

- `pwsh ./scripts/release.ps1 -Stage Validate`
- `pwsh ./scripts/release.ps1 -Stage DryRun -Version <version>`

The dry-run stage stops with a clear message whenever a dependency crate version
has not propagated to crates.io yet.

## Publish sequence

After the dry-runs succeed, publish in the same order:

1. `cargo publish -p rustial-engine`
2. `cargo publish -p rustial-renderer-wgpu`
3. `cargo publish -p rustial-renderer-bevy`
4. `cargo publish -p rustial-renderer-scena`
5. `cargo publish -p rustial`

The reproducible scripted path is:

- create and push the release tag `v<version>`
- run `pwsh ./scripts/release.ps1 -Stage Publish -Version v<version>`

For a GitHub-only release, create the release from the merged, validated tag
without running the crates.io publish stage.

During publish, the script waits for each just-published crate version to appear
on crates.io before continuing to the dependent crate.

## GitHub Actions flow

The repository includes `.github/workflows/release.yml`.

- `workflow_dispatch` supports `validate`, `dry-run`, and `publish` stages.
- pushing a tag matching `v*` runs the publish stage automatically only if the
  repository Actions variable `PUBLISH_TO_CRATES_IO` is `true`. Publishing also
  requires the `CARGO_REGISTRY_TOKEN` Actions secret.
- the workflow installs the stable toolchain, adds `wasm32-unknown-unknown`,
  runs the same validation checklist, and then executes the scripted release
  sequence.
