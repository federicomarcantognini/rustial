# Reconciliation plan: `claude/rustial-api-design-review-acb9a0` → in-progress refactor

> **Status:** blocked on prerequisites (see bottom). This document is the plan to
> land the three commits on this branch onto the large, still-uncommitted
> refactor in the main worktree without losing work.

## Two divergent lines of work

**This branch** (`claude/rustial-api-design-review-acb9a0`, 3 commits ahead of the
import commit `8d4d7bf`):

| Commit | Summary |
|---|---|
| `d661880` | Reorganize the `rustial` facade into domain modules + prune the surface |
| `8014ed2` | Replace the impossible `--workspace --all-features` gate with an honest renderer-column matrix; fix the clippy/build debt it exposed; make the gltf loader robust to `allow_empty_texture`; self-contain the style-json fixture |
| `3e5b020` | Add a required GPU render gate (lavapipe) with tiered headless tests |

**The main worktree** (`C:/Users/feder/Dev/Active/rustial`, uncommitted): a large
refactor — ~80 changed files. Key moves:

- **MapState decomposition**: `map_state/mod.rs` split into `map_state/api.rs`,
  `map_state/update_cycle.rs` (the "god object" cleanup).
- **Module-dir splits**: `style.rs` → `style/`, `renderer-bevy/plugin.rs` →
  `plugin/`, `renderer-bevy/systems/texture_upload.rs` → `texture_upload/`.
- **Curated facade**: `rustial/src/lib.rs` reworked into namespaced modules +
  `prelude` + an **`engine` escape-hatch** module; `rustial/src/handle.rs`
  (`MapHandle`) removed in favor of a Bevy host API (`RustialSet::Host`).
- **`rustgeo` renamed to `rustial-geo`** (crate dir + all path deps).
- **Workspace version bumped `0.0.1` → `0.1.0`.**
- New surface: `geometry_validation.rs`, `renderer-bevy/schedule.rs`,
  `renderer-bevy/embed_shaders.rs`, `tests/host_api.rs`, `tests/editor_regression.rs`.

## Key finding: convergence, not collision

The refactor **independently arrived at this branch's facade design** — namespaced
modules (`camera`, `tile`, `prelude`, `bevy::prelude`) — and went further with an
`engine` escape hatch and `MapHandle` removal. So the facade commit is
**superseded**, while the gate/infra commits are **almost entirely conflict-free**
(they touch files the refactor does not). The refactor also currently has **no
green CI to prove it didn't break anything** — which is exactly what the gate work
provides.

## Per-commit disposition

| Commit | Disposition | Rationale |
|---|---|---|
| `d661880` (facade) | **Drop — superseded** | The curated facade is a superset; also its `pub use rustgeo;` re-export breaks under the `rustial-geo` rename. |
| `8014ed2` (gate + fixes) | **Split** (below) | Infra half is conflict-free (needs only the `rustgeo`→`rustial-geo`/`0.1.0` string swap); clippy half overlaps restructured/deleted files. |
| `3e5b020` (GPU gate) | **Keep wholesale** | `headless_render.rs`, the GPU CI jobs, `docs/gpu-test-tiers.md`, roadmap — untouched by the refactor. |

### Splitting `8014ed2`

**Keep** (files the refactor never touched — apply cleanly after the rename swap):

- CI feature-column matrix + `scripts/release.ps1` + `RELEASING.md` + both
  contract validators
- gltf `allow_empty_texture` loader robustness + `rustial-engine/Cargo.toml`
- self-contained `style_json.rs` fixture
- facade `bevy` dev-dep gating (`rustial/Cargo.toml`)
- clippy fixes in `camera.rs`, `data.rs`, `map_state/async_pipeline.rs`,
  `map_state/picking.rs`, `visualization/marker.rs` (untouched there)

**Drop / re-derive** (moot or conflicting — do **not** textually merge):

- clippy edits in `renderer-bevy/systems/texture_upload.rs`,
  `renderer-bevy/plugin.rs`, `engine/src/style.rs` → **moot** (those files were
  split into dirs)
- clippy edits in `async_data.rs`, `layers/vector_layer.rs`,
  `map_state/tile_selection.rs`, wgpu `renderer.rs`, and the restructured bevy
  `systems/*` (e.g. `vector_sync.rs`) → **re-derive by running the gate**

## Execution sequence

### Phase 0 — Baseline
In the main worktree, commit the refactor (with the `0.1.0` bump and the
`rustial-geo` rename). Nothing merges onto an uncommitted tree.

### Phase 1 — Land the durable, conflict-free infrastructure
Off the committed refactor baseline:

```bash
git cherry-pick 3e5b020            # GPU render gate — expected clean
```

Then apply the *kept* half of `8014ed2`. It mixes clean-infra with
conflicting-clippy, so cherry-pick expecting conflicts and resolve with **one
rule**: for source files the refactor changed (`async_data`, `vector_layer`,
`tile_selection`, `renderer.rs`, all `bevy/systems/*`, and the deleted
`texture_upload`/`plugin`/`style`) keep **their** version; for the infra/untouched
files keep **mine**:

```bash
git cherry-pick -n 8014ed2
# keep theirs for restructured source files:
git checkout --theirs -- <restructured source files listed above>
git add -A && git cherry-pick --continue
```

Do **not** cherry-pick `d661880`.

**Then apply the rename/version swap** (`rustgeo` → `rustial-geo`, `0.0.1` →
`0.1.0`) across the infra — see the checklist and ready-to-paste commands below.

### Phase 2 — Re-derive quality on the merged tree
The gate is now the tool that certifies the refactor. Run it and fix the
**current** lint/format set (my deleted-file edits are gone; whatever their new
code trips, fix fresh):

```bash
cargo fmt --all
# core column, plus the bevy and scena columns (see command set below)
```

### Phase 3 — Verify + publish
Run the full gate against the merged tree (core `cargo test` + renderer columns +
`RUSTIAL_REQUIRE_GPU=1` render tests locally + both validators). Then configure a
remote, push, and open the PR.

## Rename / version checklist (`rustgeo` → `rustial-geo`, `0.0.1` → `0.1.0`)

Every place the kept infra names the geometry crate or the version:

- `.github/workflows/ci.yml` — `-p rustgeo` in the test / clippy / doc / msrv
  jobs (×4) and the explanatory comment.
- `scripts/release.ps1` — `-p rustgeo` in the build / test / clippy / doc / msrv
  command entries.
- `RELEASING.md` — the checklist bullets (×~6) and the prose "engine + rustgeo +
  wgpu".
- `scripts/internal/validate-release-contract.ps1` — the pinned `RELEASING.md`
  needle (`cargo +1.97.1 check -p rustial-engine -p rustgeo …`) and the CHANGELOG
  dated-heading expectation (now `## [0.1.0] - <date>`).
- `scripts/internal/validate-style-compatibility-contract.ps1` — the pinned
  `ci.yml` needle (`cargo test -p rustial-engine -p rustgeo …`).
- `CHANGELOG.md` — add a dated `## [0.1.0]` heading (the release-contract
  validator matches the workspace version).

## Ready-to-paste gate command set (rename-adapted)

> Verify the facade feature names against the committed `crates/rustial/Cargo.toml`
> before relying on these — the refactor may have added/renamed features (it added
> an `engine` module; the manifest was untouched at last check, but re-confirm).

**Renderer-independent core** (`--all-features` safe):

```bash
cargo build  -p rustial-engine -p rustial-geo -p rustial-renderer-wgpu --all-features -j 1
cargo test   -p rustial-engine -p rustial-geo -p rustial-renderer-wgpu --all-features -j 1 -- --test-threads=1
cargo clippy -p rustial-engine -p rustial-geo -p rustial-renderer-wgpu --all-features --all-targets -- -D warnings
cargo doc    -p rustial-engine -p rustial-geo -p rustial-renderer-wgpu --no-deps --all-features
cargo +1.97.1 check -p rustial-engine -p rustial-geo -p rustial-renderer-wgpu --all-features
```

**Bevy + wgpu column** (facade + examples):

```bash
cargo test   -p rustial --no-default-features --features bevy-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj -j 1 -- --test-threads=1
cargo clippy -p rustial --no-default-features --features bevy-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj --all-targets -- -D warnings
cargo test   -p rustial-examples --no-default-features --features bevy-examples,wgpu-examples -j 1 -- --test-threads=1
cargo clippy -p rustial-examples --no-default-features --features bevy-examples,wgpu-examples --all-targets -- -D warnings
```

**scena + wgpu column** (facade + examples):

```bash
cargo test   -p rustial --no-default-features --features scena-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj -j 1 -- --test-threads=1
cargo clippy -p rustial --no-default-features --features scena-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj --all-targets -- -D warnings
cargo test   -p rustial-examples --no-default-features --features scena-examples,wgpu-examples -j 1 -- --test-threads=1
cargo clippy -p rustial-examples --no-default-features --features scena-examples,wgpu-examples --all-targets -- -D warnings
```

**Required GPU render gate** (from `3e5b020`, unaffected by the rename):

```bash
RUSTIAL_REQUIRE_GPU=1 cargo test -p rustial-renderer-wgpu --test headless_render
```

The bevy⊕scena incompatibility (scena forces glam `scalar-math`, which breaks
Bevy reflect) is currently dormant: scena still links glam 0.32 while Bevy 0.20
uses glam 0.33, so `--workspace --all-features` builds. The three-column split
stays because the conflict returns as soon as both share a glam release.

## Prerequisites (currently unmet — plan is blocked)

1. **The main-worktree refactor must be committed** (clean `0.1.0` baseline). As
   of the last check it was still uncommitted (~80 files), and `main` is still at
   `8d4d7bf`.
2. **A git remote must be configured** (none exists; the GitHub URL in
   `Cargo.toml` is metadata only) before any push/PR.

Until both hold, this branch stays as-is; nothing is merged, reset, or pushed.
