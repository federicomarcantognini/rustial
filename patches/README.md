# Maintained renderer patches

These are complete published crate sources with narrow local changes, not
edited Cargo registry-cache files. Keep their licenses and
`.cargo_vcs_info.json` when the publisher shipped one. `Cargo.toml.orig`
records the published manifest;
`Cargo.toml` is Cargo's normalized published manifest with any necessary local
dependency constraint.

## Provenance

| Directory | Published version | Upstream source revision |
|---|---|---|
| `wgpu` | 30.0.2 | Published without `.cargo_vcs_info.json`; diff against the crates.io 30.0.2 source |
| `naga` | 30.0.2 | Published without `.cargo_vcs_info.json`; diff against the crates.io 30.0.2 source |
| `bevy_render` | 0.20.1 | `bevyengine/bevy` at `a0577b5c6a7b208719dd761c5c6a7a539e472a97` |
| `bevy_pbr` | 0.20.1 | Same Bevy revision |
| `bevy_egui` | 0.43.2 | `vladbat00/bevy_egui` at `dd1f8d8a31db7e0f3a31093ad06f5ab028e58ab4` |
| `bevy_mod_outline` | 0.14.0 | `komadori/bevy_mod_outline` at `254017634a5f4378526502049cc04911723d4658` |

The former `bevy_reflect` patch (glam `BVec3A`/`BVec4A` reflection without
serde) is gone: Bevy 0.20.1 builds against glam 0.33 unmodified.

The `scena` renderer backend is the exception to this patch set. `scena` 1.7
links its own WGPU 29 / glam 0.32 stack, which Rustial does not patch, so that
backend has neither the HLSL fix nor the device-loss hardening below.

## Why an application-only handler is insufficient

After device loss, the published mapping APIs can panic before Bevy invokes
`RenderErrorHandler`. Successful replacement also leaves plugin-owned GPU
caches referring to the old device unless their lifecycle is fixed. Upgrading
without checking those paths is not a substitute for the regression test.

### WGPU

WGPU 30 upstreamed most of the former patch: `get_mapped_range[_mut]` now
returns `Result<_, MapRangeError>` on every backend, download-buffer and
surface-discard failures no longer panic, and every 30.x HAL contains the
Vulkan memory-scope fix (`VUID-RuntimeSpirv-vulkanMemoryModel-06265`). Rustial
adopts upstream's contract: map failures are returned to the caller, not
reported to the device error sink. What remains local:

- `DeviceExt::create_buffer_init` no longer `expect`s the mapped range. On
  failure it logs, destroys the buffer and returns the destroyed handle, rather
  than exposing usable but uninitialized data or turning device loss into a
  second synchronous panic. The host must stop that device.
- The `naga` dependency is pinned to exactly `=30.0.2` so a newer registry
  release cannot silently bypass the companion Naga patch.

### Naga

- Do not apply HLSL vertex/instance draw offsets again when reading a named
  expression that already includes them. Resolve baked expressions before
  adjusting raw builtin inputs.
- This is a compiler fix, not a backend-specific outline shader workaround.
  DX12's flood seed draw used instances `1..2`; the generated HLSL added the
  base instance twice and read the wrong instance. Constant-index probes
  isolated the defect, and the CPU regression reproduces the double addition.
- Keep both named-struct and direct-argument builtin tests. Changing the order
  must not remove the original offset when it is actually needed.

### Bevy render/PBR

- Renderer creation returns a typed result. Replacement initialization failures
  enter the normal error-policy loop; initial startup still requires a device.
- Respect the requested backend even when `raw_vulkan_init` is enabled. Without
  custom hooks, use WGPU's normal instance/device initialization rather than
  forcing Vulkan and bypassing WGPU's device feature negotiation.
- Preserve device-loss precedence over cascading validation errors and ignore
  retiring-device callbacks during replacement.
- Poll errors after render schedules and startup, and notify CPU-only observers
  through `RenderFrameCompleted` only after an error-free render pass sequence.
- Make readbacks, slab uploads, diagnostics, screenshots, and GPU-clustering
  readback mapping fallible. Failed work is logged/cancelled, not an empty
  successful result.
- Reset readback resources on `RenderStartup`. Ignore late screenshot delivery
  to a cancelled entity.
- Acquire the clustering readback mutex only after mapped access/unmapping.

- Bevy 0.20's error wrapper is `WgpuError`; the regression tests construct
  device-loss errors through `WgpuError::new`.

#### WebGL2

- `MeshRenderPlugin::finish` inserts `bevy_pbr::render::mesh_bindings` into
  `Assets<Shader>` directly, under a fixed UUID, with the device-dependent
  shader defs. Upstream loads it asynchronously, so pipelines that import it
  (Rustial's `tile_fog.wesl`) are queued first and the shader cache logs an
  unresolved-import warning before retrying.
- On the GL backend in wasm, `GpuImage::prepare_asset` converts `Bgra8Unorm`
  and `Bgra8UnormSrgb` images to their RGBA8 equivalents, swapping red and
  blue bytes and mapping view formats. WGPU's GLES backend uploads BGRA8 with
  the `BGRA` pixel format, which WebGL2 rejects with
  `texSubImage2D: invalid format`. Both the creation and update uploads are
  covered.

The patched Bevy render manifest requires **exactly WGPU 30.0.2**, and the
patched WGPU requires exactly Naga 30.0.2. A newer compatible registry version
must not silently bypass either companion patch.

### Egui and outlines

- Recreate egui's GPU pipeline, specialized cache, transform buffer, and render
  data on `RenderStartup`.
- Fully populate each declared bindless texture/sampler array with valid
  descriptors, repeating a valid entry in unused slots. Keep the texture-ID
  mapping limited to active entries. Partially populated arrays produced
  intermittent sRGB sampling differences on DX12, even before device loss;
  ordinary constant-color geometry remained stable. Both FXC and DXC reproduced
  it. Padding the arrays preserves bindless rendering and stabilized the same
  raw-pixel test without weakening its assertions or switching backends.
- Reset outline pipeline/queue/specialization caches and flood uniforms.
- Mark newly empty outline view caches for complete specialization/requeue,
  including otherwise unchanged visible meshes.

### Rustial's own renderer

The non-vendored changes are in
[`agent_sync.rs`](../crates/rustial-renderer-bevy/src/systems/agent_sync.rs),
[`halo_sync.rs`](../crates/rustial-renderer-bevy/src/systems/halo_sync.rs),
[`instanced_bars.rs`](../crates/rustial-renderer-bevy/src/overlays/instanced_bars.rs),
and [`drape.rs`](../crates/rustial-renderer-bevy/src/drape.rs).
They reset specialized pipeline caches and stale instance-buffer components
without changing CPU versions, and retain the drape render-target descriptor
without allocating a redundant CPU pixel fill.

## Publishing and consumer rules

Cargo patches are not inherited from dependencies, so a consumer must repeat
them in its root manifest:

- `wgpu` and `naga`: always.
- `bevy_render` and `bevy_pbr`: with the `bevy-renderer` feature.
- `bevy_egui` and `bevy_mod_outline`: only when the application itself depends
  on them. No Rustial crate does, but Rustapp does, and its engine-pin guard
  requires all six.

Pin every Rustial dependency and patch to the **same published 40-character
Git revision** (or release tag), and commit the resulting lockfile.

Do not publish a lockfile produced by local path overrides. Rustapp's engine-pin
guard rejects missing, registry-resolved, mixed-revision, and local-path patches.
The outline dependency is constrained to its patched 0.14.0 release.

Patch crates are excluded from the release workspace so their unit tests can
run independently with dev-dependencies. They do not inherit the consumer's
test profile. From the Rustial root, in a fresh PowerShell session:

```powershell
$env:CARGO_PROFILE_TEST_DEBUG = '0'
cargo test --manifest-path patches\bevy_render\Cargo.toml --target-dir target --config "patch.crates-io.wgpu.path='patches\wgpu'" --config "patch.crates-io.naga.path='patches\naga'" --lib error_handler::tests -j 1
cargo test --manifest-path patches\naga\Cargo.toml --target-dir target --test hlsl_builtin_aliases --features wgsl-in,hlsl-out -j 1
```

When using local overrides, make editor background Cargo invocations use the
same sources as the validation command. Otherwise they can rewrite the lockfile
back to registry packages while the local check is running.

## Verified integration

For the Bevy 0.20 / WGPU 30 port, the standalone regressions pass: three Bevy
error-handler tests and two Naga builtin-offset tests. Rustial's workspace
builds, lints and tests cleanly against the ported sources.

Rustapp's real-device acceptance (20 healthy images, three device
replacements, fourth-loss stop on DX12 and Vulkan) was last run against the
Bevy 0.19 / WGPU 29 ports. It must be repeated for this port before a
consumer release; it does not run in Rustial's CI. These checks never certified
actual OS standby/swapchain transitions, Metal, browser runtime, or independent
simulation-compute recovery. Keep the host's manual acceptance checklist when
rebasing or deploying on another adapter.

## Rebase/removal checklist

1. Compare each directory with its published crate source, using the provenance
   above. Carry forward only the changes listed here; retain licenses.
2. Check native and WebGPU implementations whenever changing dispatch traits.
3. Audit **resources, entity components, pipeline IDs, visibility caches, and
   CPU asset retention**, not just `RenderErrorHandler`.
4. Run the Naga builtin-offset tests, Bevy error-handler tests, and Rustapp's
   recovery/persistence tests.
5. Run Rustapp's real-device fault injection on each supported native backend.
   It must regain the same visible static overlays, outlines, and egui fonts.
6. Check the browser target and perform browser runtime acceptance separately.
7. Publish the focused Rustial commit, update every consumer pin/patch together,
   then test a plain locked consumer build with no local overrides.

Remove a patch only when the replacement upstream implementation provides its
contract and the complete recovery test still passes. Remove the corresponding
pin-guard requirement in the same change, not as a way to bypass a failing pin
check.

The host retry budget, native recovery-file policy, test commands, and remaining
OS/driver acceptance work are documented in Rustapp's
[`renderer-recovery.md`](../../rustapp/docs/renderer-recovery.md).
