# GPU / headless render test tiers

Headless GPU render tests validate the WGPU render path (tiles, terrain,
hillshade, vector fill/line, visualization overlays, fog) by rendering to an
off-screen texture and reading the pixels back. On the adapterless GitHub
runners these tests historically **skipped silently** — passing without
validating anything. This document defines how they are now categorized and
gated so "supported" is auditable rather than asserted.

## The `RUSTIAL_REQUIRE_GPU` switch

`crates/rustial-renderer-wgpu/tests/headless_render.rs` acquires its device
through a single `create_device()` helper. When the environment variable
`RUSTIAL_REQUIRE_GPU` is truthy (`1`/`true`/`yes`), a missing adapter or a
failed device request becomes a **hard test failure** instead of a silent skip.

- **CI** sets `RUSTIAL_REQUIRE_GPU=1` in the GPU jobs (backed by Mesa lavapipe,
  a software Vulkan device) so the required tests actually execute and cannot
  pass vacuously.
- **Local development** leaves it unset, so contributors without a usable GPU
  still get graceful skips.

The Bevy renderer's `parity_test` suite uses the same switch: unavailable pixel
readback fails the required gate. Its harness compiles render pipelines
synchronously so capture does not race cold shader compilation, and respects
`WGPU_BACKEND` rather than overriding CI's lavapipe selection. Renderer unit,
host-API, and plugin-startup tests also run directly in the platform matrix.

Linux jobs share `.github/actions/setup-linux`, which installs and verifies
Bevy's ALSA, udev, X11, Wayland, and keyboard development dependencies.
Standalone renderer builds need the Wayland headers even when a combined host
feature graph happens to use dynamic loading. GPU jobs also install Mesa,
discover its installed lavapipe ICD manifest instead of assuming an
architecture-specific filename, and verify it with `vulkaninfo --summary`
before running tests. `VK_DRIVER_FILES` pins both renderers to that device.

## Tiers

| Tier | Meaning | Mechanism | CI job |
|------|---------|-----------|--------|
| **required** | Must obtain the (lavapipe) adapter and pass. A skip is a failure. | Default test (not `#[ignore]`d); adapter presence enforced by `RUSTIAL_REQUIRE_GPU`. | `GPU Render Gate (lavapipe, required)` — **blocking** |
| **flaky-with-owner** | Known-unreliable across drivers; must be triaged by the owning team, not silently trusted. | `#[ignore = "flaky-with-owner: …"]` with an explanatory comment naming the owner. | `GPU Parity + Quarantine (lavapipe)` runs them via `-- --ignored` — **non-blocking** |
| **allowed-to-skip** | Legitimately cannot run in a given environment (a GPU feature lavapipe lacks, or cross-renderer RMSE that is inherently driver-sensitive). | The test detects the missing capability and returns early, or lives in the non-blocking parity job. | `GPU Parity + Quarantine` — **non-blocking** |

There is no fourth "silently passes without running" state — that is the exact
failure mode this scheme removes.

## Current membership

- **required** — every test in `headless_render.rs` except the two below. This
  covers the tile raster pipeline, terrain mesh + hillshade, vector fill/line,
  equirectangular/orthographic projections, retained-buffer updates, and the
  visualization overlays (grid scalar/extrusion, instanced columns, point
  cloud).
- **required** — all Bevy `parity_test` cases: raster/terrain readback,
  stationary terrain stability, and grid-scalar/point-cloud rendering and updates.
- **flaky-with-owner** (renderer team):
  - `fog_color_override_affects_clear_color`
  - `fog_density_override_changes_output`
  - _Why:_ both assert that a fog override changes rendered output by a fixed
    pixel-diff threshold over a tiny pitched polygon. `clear_color` derives from
    `FogConfig::horizon_color`, not `FogConfig::color`, so these lean on a small
    in-shader fog-blend delta that is GPU/driver-sensitive and fails on some
    real adapters. **Triage:** re-express the assertion against a deterministic
    signal (e.g. drive `horizon_color` and compare `computed_fog().clear_color`
    on the CPU) before promoting back to `required`.
- **allowed-to-skip** — the cross-renderer parity RMSE comparison
  (`--features cross-parity`; lavapipe vs Bevy's PBR pipeline differ), and any
  per-test capability skips.

## Promoting / demoting a test

- **Quarantine** a newly-flaky test: add `#[ignore = "flaky-with-owner: <reason>"]`
  with a comment naming the owner and the triage plan, and add it to the list
  above. It keeps running (non-blocking) in the quarantine job.
- **Promote** a fixed test: remove the `#[ignore]`, delete its entry here. It is
  now part of the blocking required gate.

## Running locally (with a GPU)

```bash
# Required tier (as CI runs it):
RUSTIAL_REQUIRE_GPU=1 cargo test -p rustial-renderer-wgpu --test headless_render
RUSTIAL_REQUIRE_GPU=1 cargo test -p rustial-renderer-bevy --test parity_test -- --test-threads=1

# Flaky-with-owner tier:
RUSTIAL_REQUIRE_GPU=1 cargo test -p rustial-renderer-wgpu --test headless_render -- --ignored
```
