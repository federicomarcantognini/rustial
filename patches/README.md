# Maintained renderer patches

These are complete published crate sources with narrow local changes, not
edited Cargo registry-cache files. Keep their licenses and
`.cargo_vcs_info.json`. `Cargo.toml.orig` records the published manifest;
`Cargo.toml` is Cargo's normalized published manifest with any necessary local
dependency constraint.

## Provenance

| Directory | Published version | Upstream source revision |
|---|---|---|
| `wgpu` | 29.0.4 | `gfx-rs/wgpu` at `e99f5305ded96ff7006f0714d043a7f735bd45c2` |
| `naga` | 29.0.3 | `gfx-rs/wgpu` at `4cbe6232b2d7c289b6e1a38416a6ae1461a22e81` |
| `bevy_render` | 0.19.1 | `bevyengine/bevy` at `b56fc29d3016e641754765244b5ba3f9cc504671` |
| `bevy_pbr` | 0.19.1 | Same Bevy revision |
| `bevy_egui` | 0.41.1 | `mvlabat/bevy_egui` at `5543857353a391d97a362cb5a319654f694c2284` |
| `bevy_mod_outline` | 0.13.0 | `komadori/bevy_mod_outline` at `61151fbdce82f40f06e19379457285b3f76f22c2` |

The pre-existing `bevy_reflect` patch is independent of device recovery, but
consumers pin it to the same published Rustial revision.

## Why an application-only handler is insufficient

After device loss, the published mapping APIs can panic before Bevy invokes
`RenderErrorHandler`. Successful replacement also leaves plugin-owned GPU
caches referring to the old device unless their lifecycle is fixed. Upgrading
without checking those paths is not a substitute for the regression test.

### WGPU

- Require HAL 29.0.4 or newer in this release line. Its upstream Vulkan
  device-memory-scope fix is necessary for valid storage-atomic shaders;
  replacement alone does not fix `VUID-RuntimeSpirv-vulkanMemoryModel-06265`.
- Add fallible `Buffer`/`BufferSlice` mapped-range accessors and a
  `MapRangeError`; propagate backend failures on native and browser backends.
- Preserve range/aliasing validation. Failed backend access releases its
  reserved CPU range; there is no fabricated mapped view or invalid pointer.
- Report backend failures through the normal error sink. Failed buffer
  initialization destroys the handle before returning it, rather than exposing
  usable but uninitialized data or panicking during the CPU copy. The host must
  stop that device.
- Propagate download-buffer access failures to the callback.
- Report surface-discard errors instead of forcing a second panic during
  cleanup of a failed frame.

The ordinary infallible public accessors retain their normal API contract.
Host code that handles device loss must use the fallible operations.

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

The patched Bevy render manifest requires **exactly WGPU 29.0.4 and Naga
29.0.3**. A newer compatible registry version must not silently bypass either
companion patch.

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

Cargo patches are not inherited from dependencies. A consumer must declare
**all seven** crates.io patches (`bevy_reflect` plus the six above) in its root
manifest. Pin every Rustial dependency and patch to the **same published
40-character Git revision**, and commit the resulting lockfile.

Do not publish a lockfile produced by local path overrides. Rustapp's engine-pin
guard rejects missing, registry-resolved, mixed-revision, and local-path patches.
The outline dependency is constrained to its patched 0.13.0 release.

Patch crates are excluded from the release workspace so their unit tests can
run independently with dev-dependencies. They do not inherit the consumer's
test profile. From the Rustial root, in a fresh PowerShell session:

```powershell
$env:CARGO_PROFILE_TEST_DEBUG = '0'
cargo test --manifest-path patches\bevy_render\Cargo.toml --target-dir target --config "patch.crates-io.wgpu.path='patches\wgpu'" --config "patch.crates-io.naga.path='patches\naga'" --config "patch.crates-io.bevy_reflect.path='patches\bevy_reflect'" --lib error_handler::tests -j 1
cargo test --manifest-path patches\naga\Cargo.toml --target-dir target --test hlsl_builtin_aliases --features wgsl-in,hlsl-out -j 1
```

When using local overrides, make editor background Cargo invocations use the
same sources as the validation command. Otherwise they can rewrite the lockfile
back to registry packages while the local check is running.

## Verified integration

The standalone regressions pass: three Bevy error-handler tests and two Naga
builtin-offset tests. Rustapp's native acceptance passed on an NVIDIA GeForce
RTX 3050 Ti Laptop GPU using both DX12 (driver `32.0.16.1060`) and Vulkan
(driver `610.60`), with graphics validation and egui bindless arrays enabled.
Each run checked 20 healthy images, three device replacements, and the
fourth-loss stop. All seven rendered feature counts remained unchanged, with
no renderer errors before fault injection.

The consumer's `wasm32-unknown-unknown` check also passed. These checks do not
certify actual OS standby/swapchain transitions, Metal, browser runtime, or
independent simulation-compute recovery. Keep the host's manual acceptance
checklist when rebasing or deploying on another adapter.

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
