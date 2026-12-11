//! # GPU-instanced bar overlay
//!
//! A single-draw-call renderer for camera-relative cuboid bars.
//!
//! ## Why this exists
//!
//! Spawning one Bevy entity per bar (mesh + material + `Transform`)
//! becomes the dominant frame cost above a few thousand bars:
//! archetype churn, transform propagation, and per-entity
//! render-graph queueing all scale linearly with N.
//!
//! [`InstancedBars`] collapses that into a **single** entity carrying
//! an immutable `Arc<[BarInstance]>` slab and a shared unit-cube mesh.
//! A specialized `MeshPipeline` rebuilds the per-instance model matrix
//! entirely from vertex attributes, so render-graph cost is `O(1)` in
//! the number of bars and the only per-frame work is one buffer write
//! when (and only when) the slab changes.
//!
//! ## Robustness / scalability properties
//!
//! - **Zero-copy extraction.** [`InstancedBars`] holds an
//!   `Arc<[BarInstance]>`; main → render-world propagation is a
//!   refcount bump, never a slab copy.
//! - **Dirty tracking via versioning.** Each mutation increments a
//!   monotonic `version`.  The render-world buffer remembers the last
//!   uploaded version and skips re-uploads when the slab is clean,
//!   so static slabs cost zero GPU bandwidth.
//! - **Per-slab AABB cache.** The host computes a conservative AABB
//!   inside `set` (not every frame).  The queue system uses the AABB
//!   centre to compute the back-to-front depth-sort key.  Frustum
//!   culling is intentionally **not** performed in the render world:
//!   the bars' AABB lives in rustial's scene-origin-relative frame
//!   while `ExtractedView::clip_from_world` is in absolute world
//!   space, so an identity-transform OBB test would silently reject
//!   every slab for any non-trivial geographic camera.  The component
//!   therefore requires `NoFrustumCulling` and culling is the host's
//!   responsibility (toggle `Visibility`, despawn the entity, or
//!   split data into multiple `InstancedBars` slabs).
//! - **Compact GPU layout.** Each [`GpuBarInstance`] is exactly
//!   **64 bytes** (4× `vec4<f32>`); colour is packed into the unused
//!   `w` lanes of the basis vectors.
//! - **Component lifecycle hook.** Inserting [`InstancedBars`] on an
//!   entity automatically attaches the shared cuboid mesh -- the
//!   public API is a single component, no setup choreography.
//! - **Configurable phase.** The plugin accepts a
//!   [`BarsPhaseSelection`] -- `Auto` (sniff alpha), `Transparent`,
//!   or `Opaque` -- so callers can opt in to the semantics that match
//!   their data.
//!
//! ## Usage
//!
//! ```rust,no_run
//! use bevy::prelude::*;
//! use rustial_renderer_bevy::overlays::{
//!     BarInstance, BarsRendererPlugin, InstancedBars,
//! };
//!
//! fn setup(mut commands: Commands) {
//!     let bars: Vec<BarInstance> = (0..10_000)
//!         .map(|i| BarInstance::vertical(
//!             Vec3::new(i as f32 * 2.0, 0.0, 0.0),
//!             1.0, (i as f32).sin().abs() * 50.0 + 5.0,
//!             LinearRgba::rgb(1.0, 0.4, 0.2),
//!         ))
//!         .collect();
//!     commands.spawn(InstancedBars::new(bars));
//! }
//!
//! App::new()
//!     .add_plugins(BarsRendererPlugin::default())
//!     .add_systems(Startup, setup);
//! ```
//!
//! ## Coordinate convention
//!
//! `footprint_scene` is the position of the bar's base (the centre of
//! the `-up` face), in metres, expressed in **the same frame the
//! host's `Camera3d` renders in**.  The shader applies
//! [`bevy_pbr::view_transformations::position_world_to_clip`] without
//! adding any offset, so:
//!
//! * In a stock Bevy app, `footprint_scene` is plain Bevy world space.
//! * Inside rustial's own [`MapPlugin`](crate::MapPlugin), the engine
//!   keeps the camera at a small offset from the origin and maps
//!   geographic coordinates into a scene frame that is
//!   `world - scene_world_origin`.  Use
//!   [`MapStateResource::scene_world_origin`](crate::MapStateResource)
//!   to convert, or call [`rustial::project_geo_batch`] to fill an
//!   entire slab in one pass.
//!
//! In other words: this field is *not* "absolute Bevy world space"
//! when running under rustial's map camera -- it is whatever frame
//! the host is rendering in.
//!
//! `up` defines the bar's height axis (typically `Vec3::Z`); `along`
//! defines the bar's first horizontal axis.  The shader
//! re-orthogonalises `along` against `up`, so callers may pass any
//! roughly-perpendicular vector.  `size` is `(width, depth, height)`
//! in metres along `(along, forward, up)`.

use std::sync::Arc;

use bevy::asset::load_embedded_asset;
use bevy::camera::primitives::Aabb;
use bevy::camera::visibility::{self, NoFrustumCulling, VisibilityClass};
use bevy::core_pipeline::core_3d::{
    Opaque3d, Opaque3dBatchSetKey, Opaque3dBinKey, Transparent3d, TransparentSortingInfo3d,
};
use bevy::ecs::lifecycle::HookContext;
use bevy::ecs::query::QueryItem;
use bevy::ecs::system::{lifetimeless::SRes, SystemParamItem};
use bevy::ecs::world::DeferredWorld;
use bevy::math::{Vec3, Vec3A, Vec4};
use bevy::mesh::{MeshVertexBufferLayoutRef, VertexBufferLayout};
use bevy::pbr::{
    MeshPipeline, MeshPipelineKey, MeshPipelineSystems, SetMeshViewBindGroup,
    SetMeshViewBindingArrayBindGroup, ViewKeyCache,
};
use bevy::prelude::*;
use bevy::render::extract_component::{ExtractComponent, ExtractComponentPlugin};
use bevy::render::mesh::allocator::MeshAllocator;
use bevy::render::mesh::{RenderMesh, RenderMeshBufferInfo};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_phase::{
    AddRenderCommand, BinnedRenderPhaseType, DrawFunctions, InputUniformIndex, PhaseItem,
    PhaseItemExtraIndex, RenderCommand, RenderCommandResult, SetItemPipeline, TrackedRenderPass,
    ViewBinnedRenderPhases, ViewSortedRenderPhases,
};
use bevy::render::render_resource::{
    BufferUsages, RawBufferVec, RenderPipelineDescriptor, SpecializedMeshPipeline,
    SpecializedMeshPipelineError, SpecializedMeshPipelines, VertexAttribute, VertexFormat,
    VertexStepMode,
};
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::render::sync_component::SyncComponent;
use bevy::render::sync_world::MainEntity;
use bevy::render::view::{ExtractedView, NoIndirectDrawing};
use bevy::render::{GpuResourceAppExt, Render, RenderApp, RenderStartup, RenderSystems};
use bevy::shader::Shader;
use bytemuck::{Pod, Zeroable};

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// One bar in an [`InstancedBars`] slab.
///
/// All fields are in metres / linear-RGB.  `footprint_scene` is in
/// the **same coordinate frame the host's `Camera3d` renders in** --
/// see the [module-level coordinate convention](self#coordinate-convention).
/// Inside rustial's own plugin that frame is
/// `world - scene_world_origin`; in standalone Bevy apps it is plain
/// Bevy world space.
#[derive(Debug, Clone, Copy)]
pub struct BarInstance {
    /// Position of the bar's footprint (centre of the `-up` face), in
    /// metres, expressed in the host camera's render frame.
    pub footprint_scene: Vec3,
    /// Unit vector pointing along the bar's height (e.g. `Vec3::Z`).
    pub up: Vec3,
    /// Unit vector along the bar's "width" axis.  Must not be parallel
    /// to `up`; the shader re-orthogonalises it against `up`.
    pub along: Vec3,
    /// `(width, depth, height)` in metres along the
    /// `(along, forward, up)` axes.
    pub size: Vec3,
    /// Linear-RGB colour with alpha.
    pub color: LinearRgba,
}

impl BarInstance {
    /// Build a vertical (Z-up) bar with default `+X` "along" axis.
    #[inline]
    pub fn vertical(footprint_scene: Vec3, width: f32, height: f32, color: LinearRgba) -> Self {
        Self {
            footprint_scene,
            up: Vec3::Z,
            along: Vec3::X,
            size: Vec3::new(width, width, height),
            color,
        }
    }
}

/// Phase-selection policy for a [`BarsRendererPlugin`].
///
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BarsPhaseSelection {
    /// Sniff alpha from the slab; route fully opaque slabs to `Opaque3d`
    /// and translucent slabs to `Transparent3d`.
    #[default]
    Auto,
    /// Force `Transparent3d` regardless of slab content.
    Transparent,
    /// Force `Opaque3d` regardless of slab content.
    Opaque,
}

/// Configuration accepted by [`BarsRendererPlugin`].
#[derive(Debug, Clone, Copy)]
pub struct BarsRendererConfig {
    /// Render-phase routing policy.
    pub phase: BarsPhaseSelection,
    /// When `true` (default), the plugin automatically inserts
    /// [`NoIndirectDrawing`] on every `Camera3d` entity that lacks it.
    ///
    /// [`DrawBarsCommand`] uses a manual `draw_indexed` path which is
    /// incompatible with Bevy's multi-draw-indirect / GPU culling
    /// pipeline.  Disable this only if you manage the marker yourself.
    pub auto_no_indirect_drawing: bool,
    /// Number of frames to wait before warning when an `InstancedBars`
    /// entity exists in the main world but never gains a `Mesh3d`
    /// (which prevents [`ExtractComponent`] from forwarding it to the
    /// render world).  Set to `0` to disable the diagnostic.  Default
    /// is `8` frames.
    pub diagnostic_warn_after_frames: u32,
}

impl Default for BarsRendererConfig {
    fn default() -> Self {
        Self {
            phase: BarsPhaseSelection::default(),
            auto_no_indirect_drawing: true,
            diagnostic_warn_after_frames: 8,
        }
    }
}

/// A slab of GPU-instanced bars, rendered with one draw call.
///
/// The slab is held behind an `Arc<[BarInstance]>` so main → render
/// world extraction is a refcount bump rather than a copy.  The
/// host-computed `aabb` is reused for the depth-sort distance and
/// is exposed via [`Self::aabb`] for host-side culling; it is
/// recomputed only inside [`Self::set`].
///
/// Mutation is intentionally restricted to whole-slab replacement
/// ([`Self::set`] / [`Self::set_arc`]) -- this keeps the `Arc`
/// genuinely shared (no `make_mut` clones) and the `version` counter
/// authoritative.
#[derive(Component, Debug, Clone)]
#[require(Transform, Visibility, NoFrustumCulling, VisibilityClass)]
#[component(on_add = on_add_instanced_bars)]
pub struct InstancedBars {
    instances: Arc<[BarInstance]>,
    aabb: SlabAabb,
    has_translucency: bool,
    validation: SlabValidation,
    version: u64,
}

impl Default for InstancedBars {
    #[inline]
    fn default() -> Self {
        Self {
            instances: Arc::from([] as [BarInstance; 0]),
            aabb: SlabAabb::EMPTY,
            has_translucency: false,
            validation: SlabValidation::VALID,
            version: 0,
        }
    }
}

impl InstancedBars {
    /// Construct a new slab from a `Vec<BarInstance>`.
    #[inline]
    pub fn new(instances: Vec<BarInstance>) -> Self {
        Self::from_arc(Arc::<[BarInstance]>::from(instances))
    }

    /// Construct from a caller-provided `Arc`.  Useful when the slab
    /// is already shared between threads / produced by a pipeline.
    #[inline]
    pub fn from_arc(instances: Arc<[BarInstance]>) -> Self {
        let analysis = analyze_slab(&instances);
        log_invalid_slab(analysis.validation, instances.len());
        Self {
            instances,
            aabb: analysis.aabb,
            has_translucency: analysis.has_translucency,
            validation: analysis.validation,
            version: 1,
        }
    }

    /// Replace the slab.  Increments the version counter, recomputes
    /// the AABB, and marks the entity dirty for the next render-world
    /// upload.
    #[inline]
    pub fn set(&mut self, instances: Vec<BarInstance>) {
        self.set_arc(Arc::<[BarInstance]>::from(instances));
    }

    /// Zero-copy variant of [`Self::set`] that accepts a caller-owned
    /// `Arc`.
    #[inline]
    pub fn set_arc(&mut self, instances: Arc<[BarInstance]>) {
        let analysis = analyze_slab(&instances);
        log_invalid_slab(analysis.validation, instances.len());
        self.aabb = analysis.aabb;
        self.has_translucency = analysis.has_translucency;
        self.validation = analysis.validation;
        self.instances = instances;
        self.version = self.version.wrapping_add(1);
    }

    /// Read-only view of the slab.
    #[inline]
    pub fn instances(&self) -> &[BarInstance] {
        &self.instances
    }

    /// Number of bars in the slab.
    #[inline]
    pub fn len(&self) -> usize {
        self.instances.len()
    }

    /// True when the slab contains zero bars.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }

    /// Monotonic version, incremented on every [`Self::set`] /
    /// [`Self::set_arc`].
    #[inline]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// True when at least one bar has `color.alpha < 1.0`.
    #[inline]
    pub fn has_translucency(&self) -> bool {
        self.has_translucency
    }

    /// Returns `true` when every instance in the slab is renderable.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.validation.is_valid()
    }

    /// First validation failure as `(instance_index, reason)`.
    #[inline]
    pub fn validation_error(&self) -> Option<(usize, &'static str)> {
        self.validation.error_message()
    }

    /// Conservative AABB of the slab in camera-relative metres.
    #[inline]
    pub fn aabb(&self) -> Aabb {
        Aabb {
            center: Vec3A::from(self.aabb.center),
            half_extents: Vec3A::from(self.aabb.half_extents),
        }
    }
}

// ---------------------------------------------------------------------------
// AABB helper
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct SlabAabb {
    center: Vec3,
    half_extents: Vec3,
}

impl SlabAabb {
    const EMPTY: Self = Self {
        center: Vec3::ZERO,
        half_extents: Vec3::ZERO,
    };
}

#[derive(Debug, Clone, Copy)]
struct SlabAnalysis {
    aabb: SlabAabb,
    has_translucency: bool,
    validation: SlabValidation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SlabValidation {
    first_error: Option<(usize, SlabInvalidReason)>,
}

impl SlabValidation {
    const VALID: Self = Self { first_error: None };

    #[inline]
    fn invalid(index: usize, reason: SlabInvalidReason) -> Self {
        Self {
            first_error: Some((index, reason)),
        }
    }

    #[inline]
    fn is_valid(self) -> bool {
        self.first_error.is_none()
    }

    #[inline]
    fn error_message(self) -> Option<(usize, &'static str)> {
        self.first_error
            .map(|(index, reason)| (index, reason.message()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlabInvalidReason {
    NonFiniteFootprint,
    NonFiniteSize,
    NonPositiveSize,
    NonFiniteUp,
    DegenerateUp,
    NonFiniteAlong,
    DegenerateAlong,
    ParallelBasis,
    NonFiniteColor,
    AlphaOutOfRange,
}

impl SlabInvalidReason {
    #[inline]
    const fn message(self) -> &'static str {
        match self {
            Self::NonFiniteFootprint => "footprint_scene contains a non-finite coordinate",
            Self::NonFiniteSize => "size contains a non-finite component",
            Self::NonPositiveSize => "size components must be positive",
            Self::NonFiniteUp => "up contains a non-finite component",
            Self::DegenerateUp => "up must be nonzero",
            Self::NonFiniteAlong => "along contains a non-finite component",
            Self::DegenerateAlong => "along must be nonzero",
            Self::ParallelBasis => "up and along must not be parallel",
            Self::NonFiniteColor => "color contains a non-finite component",
            Self::AlphaOutOfRange => "alpha must be in the inclusive range 0..=1",
        }
    }
}

fn analyze_slab(bars: &[BarInstance]) -> SlabAnalysis {
    if bars.is_empty() {
        return SlabAnalysis {
            aabb: SlabAabb::EMPTY,
            has_translucency: false,
            validation: SlabValidation::VALID,
        };
    }

    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    let mut has_translucency = false;

    for (index, bar) in bars.iter().enumerate() {
        if let Err(reason) = validate_bar_instance(bar) {
            return SlabAnalysis {
                aabb: SlabAabb::EMPTY,
                has_translucency: false,
                validation: SlabValidation::invalid(index, reason),
            };
        }
        has_translucency |= bar.color.alpha < 1.0;

        // Conservative sphere bound around the footprint: the bar
        // extends at most `size.length()` from `footprint_scene`
        // in any direction (this is a strict upper bound -- the
        // bar's actual extent along `up` is `size.z`, along
        // `along`/`forward` is `size.x`/`size.y`, but we lack an
        // axis-aligned representation here).
        let radius = bar.size.length();
        min = min.min(bar.footprint_scene - Vec3::splat(radius));
        max = max.max(bar.footprint_scene + Vec3::splat(radius));
    }

    let center = (min + max) * 0.5;
    let half_extents = (max - min) * 0.5;
    SlabAnalysis {
        aabb: SlabAabb {
            center,
            half_extents,
        },
        has_translucency,
        validation: SlabValidation::VALID,
    }
}

fn validate_bar_instance(bar: &BarInstance) -> Result<(), SlabInvalidReason> {
    if !bar.footprint_scene.is_finite() {
        return Err(SlabInvalidReason::NonFiniteFootprint);
    }
    if !bar.size.is_finite() {
        return Err(SlabInvalidReason::NonFiniteSize);
    }
    if bar.size.x <= 0.0 || bar.size.y <= 0.0 || bar.size.z <= 0.0 {
        return Err(SlabInvalidReason::NonPositiveSize);
    }
    if !bar.up.is_finite() {
        return Err(SlabInvalidReason::NonFiniteUp);
    }
    let up_len_sq = bar.up.length_squared();
    if up_len_sq <= 1.0e-12 {
        return Err(SlabInvalidReason::DegenerateUp);
    }
    if !bar.along.is_finite() {
        return Err(SlabInvalidReason::NonFiniteAlong);
    }
    let along_len_sq = bar.along.length_squared();
    if along_len_sq <= 1.0e-12 {
        return Err(SlabInvalidReason::DegenerateAlong);
    }
    let cross_len_sq = bar.up.cross(bar.along).length_squared();
    if cross_len_sq <= 1.0e-8 * up_len_sq * along_len_sq {
        return Err(SlabInvalidReason::ParallelBasis);
    }
    if !bar.color.red.is_finite()
        || !bar.color.green.is_finite()
        || !bar.color.blue.is_finite()
        || !bar.color.alpha.is_finite()
    {
        return Err(SlabInvalidReason::NonFiniteColor);
    }
    if !(0.0..=1.0).contains(&bar.color.alpha) {
        return Err(SlabInvalidReason::AlphaOutOfRange);
    }
    Ok(())
}

fn log_invalid_slab(validation: SlabValidation, len: usize) {
    if let Some((index, reason)) = validation.error_message() {
        log::warn!(
            target: "rustial::bars",
            "invalid InstancedBars slab skipped during extraction: len={len} first_invalid_index={index} reason={reason}"
        );
    }
}

// ---------------------------------------------------------------------------
// Plugin
// ---------------------------------------------------------------------------

/// Bevy plugin that registers the instanced-bars rendering path.
///
/// Idempotent: adding the plugin multiple times is a no-op.
#[derive(Debug, Clone, Copy, Default)]
pub struct BarsRendererPlugin {
    /// Plugin configuration.  See [`BarsRendererConfig`].
    pub config: BarsRendererConfig,
}

impl BarsRendererPlugin {
    /// Construct with explicit configuration.
    #[inline]
    pub fn with_config(config: BarsRendererConfig) -> Self {
        Self { config }
    }
}

impl Plugin for BarsRendererPlugin {
    fn build(&self, app: &mut App) {
        if app.is_plugin_added::<Self>() {
            return;
        }

        // Stash config as a resource so render-world systems can read it
        // without capturing the plugin instance.
        app.insert_resource(BarsRendererConfigResource(self.config));

        app.add_plugins(ExtractComponentPlugin::<InstancedBars>::default());

        // Embed the WGSL shader so downstream applications don't need
        // to ship our `assets/` directory.
        bevy::asset::embedded_asset!(app, "../shaders/instanced_bars.wesl");

        // Create the shared unit-cube mesh up front so the `on_add`
        // hook on `InstancedBars` can attach `Mesh3d` synchronously
        // (commands queued in hooks flush before extraction in the
        // same frame, eliminating the race that previously required
        // an `Update`-stage safety net).
        ensure_shared_cube_mesh(app.world_mut());
        // Idempotent attach: covers any entity whose `on_add` hook
        // ran while a downstream user temporarily removed `Mesh3d`,
        // and powers the missing-mesh diagnostic below.
        app.init_resource::<BarsDiagnosticState>();
        app.add_systems(Update, (attach_shared_mesh, bars_extraction_diagnostic));
        if self.config.auto_no_indirect_drawing {
            app.add_systems(Update, ensure_no_indirect_drawing_on_cameras);
        }

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .insert_resource(BarsRendererConfigResource(self.config))
            .add_render_command::<Opaque3d, DrawBarsInstanced>()
            .add_render_command::<Transparent3d, DrawBarsInstanced>()
            .init_gpu_resource::<SpecializedMeshPipelines<BarsPipeline>>()
            .add_systems(RenderStartup, init_bars_pipeline.after(MeshPipelineSystems))
            .add_systems(
                Render,
                (
                    queue_bars.in_set(RenderSystems::QueueMeshes),
                    prepare_bar_instance_buffers.in_set(RenderSystems::PrepareResources),
                ),
            );
    }
}

#[derive(Resource, Debug, Clone, Copy)]
struct BarsRendererConfigResource(BarsRendererConfig);

// ---------------------------------------------------------------------------
// Shared unit-cube mesh
// ---------------------------------------------------------------------------

/// Stores the shared unit-cube `Handle<Mesh>` so every
/// [`InstancedBars`] entity reuses the same geometry.
#[derive(Resource, Debug, Clone)]
struct SharedBarMesh(Handle<Mesh>);

/// Eagerly add the unit cube to `Assets<Mesh>` and store the handle
/// as a resource.  Called from `Plugin::build` (rather than a
/// `Startup` system) so that the resource is guaranteed to exist
/// before any user code can spawn an [`InstancedBars`] entity.
fn ensure_shared_cube_mesh(world: &mut World) {
    if world.contains_resource::<SharedBarMesh>() {
        return;
    }
    world.init_resource::<Assets<Mesh>>();
    let handle = world
        .resource_mut::<Assets<Mesh>>()
        .add(Mesh::from(bevy::shape::Cuboid::new(1.0, 1.0, 1.0)));
    world.insert_resource(SharedBarMesh(handle));
}

/// Auto-insert `NoIndirectDrawing` on every `Camera3d` lacking it.
///
/// `DrawBarsCommand` issues a manual `draw_indexed` and is
/// incompatible with Bevy's GPU-driven multi-draw-indirect culling
/// pipeline (see the upstream `custom_shader_instancing` example).
fn ensure_no_indirect_drawing_on_cameras(
    mut commands: Commands,
    cameras: Query<Entity, (With<Camera3d>, Without<NoIndirectDrawing>)>,
) {
    for entity in &cameras {
        commands.entity(entity).insert(NoIndirectDrawing);
    }
}

/// Per-app diagnostic state for [`bars_extraction_diagnostic`].
#[derive(Resource, Debug, Default)]
struct BarsDiagnosticState {
    frames_with_unattached_mesh: u32,
    warned: bool,
}

/// Warn (once) if any `InstancedBars` lingers without a `Mesh3d`
/// component for more than `diagnostic_warn_after_frames` frames.
///
/// Without `Mesh3d` the [`ExtractComponent`] query for
/// [`ExtractedBars`] never matches and the slab is silently dropped
/// before reaching the render world -- historically the hardest
/// failure mode of this plugin to diagnose.
fn bars_extraction_diagnostic(
    config: Res<BarsRendererConfigResource>,
    mut state: ResMut<BarsDiagnosticState>,
    unattached: Query<Entity, (With<InstancedBars>, Without<Mesh3d>)>,
) {
    let threshold = config.0.diagnostic_warn_after_frames;
    if threshold == 0 || state.warned {
        return;
    }
    if unattached.is_empty() {
        state.frames_with_unattached_mesh = 0;
        return;
    }
    state.frames_with_unattached_mesh = state.frames_with_unattached_mesh.saturating_add(1);
    if state.frames_with_unattached_mesh >= threshold {
        let count = unattached.iter().count();
        log::warn!(
            target: "rustial::bars",
            "{count} `InstancedBars` entit{plural} ha{verb} no `Mesh3d` after {frames} frames; \
             slab(s) will be silently dropped during extraction. The plugin attaches the \
             shared cube mesh automatically -- check that `BarsRendererPlugin` is added to \
             the `App`, and that no system is removing `Mesh3d` from these entities.",
            count = count,
            plural = if count == 1 { "y" } else { "ies" },
            verb = if count == 1 { "s" } else { "ve" },
            frames = state.frames_with_unattached_mesh,
        );
        state.warned = true;
    }
}

/// Idempotent system that attaches the shared cube mesh to any
/// [`InstancedBars`] entity that does not already carry a [`Mesh3d`].
///
/// The component's `on_add` hook also defers an attach via the
/// [`DeferredWorld`] command queue, but the resource may not yet
/// exist at the time the hook runs (for entities spawned in a
/// `Startup` system that runs before [`ensure_shared_cube_mesh`]),
/// so this `Update`-stage system is a robust safety net.
fn attach_shared_mesh(
    mut commands: Commands,
    shared: Option<Res<SharedBarMesh>>,
    query: Query<Entity, (With<InstancedBars>, Without<Mesh3d>)>,
) {
    let Some(shared) = shared else {
        return;
    };
    for entity in &query {
        commands.entity(entity).insert(Mesh3d(shared.0.clone()));
    }
}

/// Combined component `on_add` hook -- registers the visibility
/// class for [`InstancedBars`] and attaches the shared cube mesh.
///
/// Because `BarsRendererPlugin::build` eagerly populates the
/// [`SharedBarMesh`] resource (rather than deferring to a `Startup`
/// system), this hook can attach `Mesh3d` synchronously via the
/// deferred command queue, which Bevy applies before extraction in
/// the same frame -- so `ExtractComponent` always sees the mesh on
/// the very first frame the entity exists.
fn on_add_instanced_bars(mut world: DeferredWorld, ctx: HookContext) {
    visibility::add_visibility_class::<InstancedBars>(world.reborrow(), ctx);

    if world.entity(ctx.entity).get::<Mesh3d>().is_some() {
        return;
    }
    let Some(shared) = world.get_resource::<SharedBarMesh>() else {
        // Should not happen: `BarsRendererPlugin::build` inserts the
        // resource before any user code can run.  If it does, the
        // `attach_shared_mesh` `Update`-stage safety net will pick
        // the entity up and `bars_extraction_diagnostic` will warn.
        log::error!(
            target: "rustial::bars",
            "InstancedBars added to entity {:?} but `SharedBarMesh` resource is missing -- \
             did you forget to add `BarsRendererPlugin` to the App?",
            ctx.entity
        );
        return;
    };
    let handle = shared.0.clone();
    world.commands().entity(ctx.entity).insert(Mesh3d(handle));
}

// ---------------------------------------------------------------------------
// GPU instance struct
// ---------------------------------------------------------------------------

/// GPU-side per-instance struct (4 × `vec4<f32>` = **64 bytes**).
///
/// Layout:
///
/// | Field        | Bytes | WGSL location | Components                                |
/// |--------------|-------|----------------|-------------------------------------------|
/// | `footprint_r`| 0..16 | `@location(3)` | `xyz = footprint_scene`, `w = color.r`    |
/// | `up_g`       | 16..32| `@location(4)` | `xyz = up`,             `w = color.g`     |
/// | `along_b`    | 32..48| `@location(5)` | `xyz = along`,          `w = color.b`     |
/// | `size_a`     | 48..64| `@location(6)` | `xyz = size`,           `w = color.a`     |
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GpuBarInstance {
    footprint_r: Vec4,
    up_g: Vec4,
    along_b: Vec4,
    size_a: Vec4,
}

impl From<&BarInstance> for GpuBarInstance {
    #[inline]
    fn from(bar: &BarInstance) -> Self {
        Self {
            footprint_r: Vec4::new(
                bar.footprint_scene.x,
                bar.footprint_scene.y,
                bar.footprint_scene.z,
                bar.color.red,
            ),
            up_g: Vec4::new(bar.up.x, bar.up.y, bar.up.z, bar.color.green),
            along_b: Vec4::new(bar.along.x, bar.along.y, bar.along.z, bar.color.blue),
            size_a: Vec4::new(bar.size.x, bar.size.y, bar.size.z, bar.color.alpha),
        }
    }
}

const _: () = assert!(std::mem::size_of::<GpuBarInstance>() == 64);

// ---------------------------------------------------------------------------
// ExtractComponent: zero-copy slab → render world
// ---------------------------------------------------------------------------

/// Render-world mirror of [`InstancedBars`].
///
/// Holds an `Arc<[BarInstance]>` clone (refcount bump only -- the
/// slab is never copied), the host-computed AABB, the source
/// version counter, and the [`AssetId<Mesh>`] of the shared cuboid
/// geometry.  The render-world buffer system uses the version to
/// skip redundant GPU uploads.
///
/// Carrying the mesh asset id directly is what lets the bars
/// renderer be **self-contained**: it never reads `RenderMeshInstances`
/// or any other PBR-internal mesh-extraction state, so changes to
/// Bevy's mesh-rendering plumbing across versions cannot drift the
/// bars draw path.
#[derive(Component, Debug, Clone)]
#[doc(hidden)]
pub struct ExtractedBars {
    instances: Arc<[BarInstance]>,
    aabb_center: Vec3,
    has_translucency: bool,
    version: u64,
    mesh_asset_id: AssetId<Mesh>,
}

// Bevy 0.20 moved extraction into `bevy_extract`, generic over the target
// sub-app; Rustial extracts into the main render world (`RenderApp`).
impl ExtractComponent<RenderApp> for InstancedBars {
    type QueryData = (&'static InstancedBars, &'static Mesh3d);
    type QueryFilter = ();
    type Out = ExtractedBars;

    fn extract_component(item: QueryItem<'_, '_, Self::QueryData>) -> Option<Self::Out> {
        let (bars, mesh) = item;
        if bars.is_empty() {
            log::debug!(
                target: "rustial::bars",
                "InstancedBars extraction skipped empty slab mesh_asset_id={:?}",
                mesh.id()
            );
            return None;
        }
        if let Some((index, reason)) = bars.validation_error() {
            log::debug!(
                target: "rustial::bars",
                "InstancedBars extraction skipped invalid slab mesh_asset_id={:?} first_invalid_index={index} reason={reason}",
                mesh.id()
            );
            return None;
        }
        Some(ExtractedBars {
            instances: Arc::clone(&bars.instances),
            aabb_center: bars.aabb.center,
            has_translucency: bars.has_translucency,
            version: bars.version,
            mesh_asset_id: mesh.id(),
        })
    }
}

// ---------------------------------------------------------------------------
// Render-world: per-entity GPU buffer with version-aware uploads
// ---------------------------------------------------------------------------

#[derive(Component)]
#[doc(hidden)]
pub struct BarInstanceBuffer {
    buffer: RawBufferVec<GpuBarInstance>,
    length: u32,
    /// Version of the source [`InstancedBars`] last uploaded to the
    /// GPU.  Compared against the extracted version to skip redundant
    /// uploads -- static slabs cost zero GPU bandwidth per frame.
    uploaded_version: u64,
}

impl Default for BarInstanceBuffer {
    fn default() -> Self {
        Self {
            buffer: RawBufferVec::new(BufferUsages::VERTEX),
            length: 0,
            uploaded_version: 0,
        }
    }
}

impl SyncComponent<RenderApp> for InstancedBars {
    type Target = (ExtractedBars, BarInstanceBuffer);
}

fn prepare_bar_instance_buffers(
    mut commands: Commands,
    mut existing: Query<(Entity, &ExtractedBars, &mut BarInstanceBuffer)>,
    fresh: Query<(Entity, &ExtractedBars), Without<BarInstanceBuffer>>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    // Update path: persistent buffer, skip upload when version matches.
    for (_entity, bars, mut buf) in &mut existing {
        if buf.uploaded_version == bars.version {
            continue;
        }
        upload_slab(&mut buf, &bars.instances, &render_device, &render_queue);
        buf.uploaded_version = bars.version;
        log::trace!(
            "rustial bars prepare: updated buffer len={} version={} mesh_asset_id={:?}",
            buf.length,
            bars.version,
            bars.mesh_asset_id
        );
    }
    // Insert path: brand-new render-world entities (or freshly
    // re-extracted ones) get a fresh buffer.
    for (entity, bars) in &fresh {
        let mut buf = BarInstanceBuffer::default();
        upload_slab(&mut buf, &bars.instances, &render_device, &render_queue);
        buf.uploaded_version = bars.version;
        log::trace!(
            "rustial bars prepare: inserted buffer render_entity={entity:?} len={} version={} mesh_asset_id={:?}",
            buf.length,
            bars.version,
            bars.mesh_asset_id
        );
        commands.entity(entity).insert(buf);
    }
}

#[inline]
fn upload_slab(
    buf: &mut BarInstanceBuffer,
    bars: &[BarInstance],
    render_device: &RenderDevice,
    render_queue: &RenderQueue,
) {
    buf.buffer.clear();
    buf.buffer.reserve(bars.len(), render_device);
    for bar in bars {
        buf.buffer.push(GpuBarInstance::from(bar));
    }
    buf.buffer.write_buffer(render_device, render_queue);
    buf.length = bars.len() as u32;
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

#[derive(Resource)]
struct BarsPipeline {
    mesh_pipeline: MeshPipeline,
    shader: Handle<Shader>,
}

fn init_bars_pipeline(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mesh_pipeline: Res<MeshPipeline>,
    buffers: Query<Entity, With<BarInstanceBuffer>>,
) {
    for entity in &buffers {
        commands.entity(entity).remove::<BarInstanceBuffer>();
    }
    let shader: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "../shaders/instanced_bars.wesl");
    commands.insert_resource(BarsPipeline {
        mesh_pipeline: mesh_pipeline.clone(),
        shader,
    });
}

impl SpecializedMeshPipeline for BarsPipeline {
    type Key = MeshPipelineKey;

    fn specialize(
        &self,
        key: Self::Key,
        layout: &MeshVertexBufferLayoutRef,
    ) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
        let mut descriptor = self.mesh_pipeline.specialize(key, layout)?;

        descriptor.vertex.shader = self.shader.clone();
        if let Some(fragment) = descriptor.fragment.as_mut() {
            fragment.shader = self.shader.clone();
        }

        // Append the per-instance vertex buffer layout. Locations
        // 0..=2 are reserved for the shared cuboid mesh's
        // POSITION/NORMAL/UV attributes.
        const VEC4_BYTES: u64 = 16;
        descriptor.vertex.buffers.push(VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuBarInstance>() as u64,
            step_mode: VertexStepMode::Instance,
            attributes: vec![
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 0,
                    shader_location: 3,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: VEC4_BYTES,
                    shader_location: 4,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: VEC4_BYTES * 2,
                    shader_location: 5,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: VEC4_BYTES * 3,
                    shader_location: 6,
                },
            ],
        });

        // Bevy's `MeshPipeline` layout is
        // `[view(0), view_binding_array(1), mesh(2)]`. `DrawBarsInstanced`
        // deliberately omits `SetMeshBindGroup<2>` (the WGSL shader rebuilds
        // the model matrix from per-instance vertex data and never reads the
        // mesh uniform), so the trailing mesh bind group layout must be dropped
        // to keep the pipeline layout consistent with the groups the draw
        // command actually sets. Without this, wgpu raises a validation error:
        // "the current set RenderPipeline expects a BindGroup at index 2".
        descriptor.layout.truncate(2);

        Ok(descriptor)
    }
}

// ---------------------------------------------------------------------------
// Queue: depth-sort + coarse frustum reject
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn queue_bars(
    opaque_3d_draw_functions: Res<DrawFunctions<Opaque3d>>,
    transparent_3d_draw_functions: Res<DrawFunctions<Transparent3d>>,
    bars_pipeline: Res<BarsPipeline>,
    mut pipelines: ResMut<SpecializedMeshPipelines<BarsPipeline>>,
    pipeline_cache: Res<bevy::render::render_resource::PipelineCache>,
    meshes: Res<RenderAssets<RenderMesh>>,
    config: Res<BarsRendererConfigResource>,
    bars_query: Query<(Entity, &MainEntity, &ExtractedBars)>,
    mut opaque_render_phases: ResMut<ViewBinnedRenderPhases<Opaque3d>>,
    mut transparent_render_phases: ResMut<ViewSortedRenderPhases<Transparent3d>>,
    views: Query<&ExtractedView>,
    view_key_cache: Res<ViewKeyCache>,
) {
    let opaque_draw_function = opaque_3d_draw_functions.read().id::<DrawBarsInstanced>();
    let draw_function = transparent_3d_draw_functions
        .read()
        .id::<DrawBarsInstanced>();

    for view in &views {
        let Some(&view_key) = view_key_cache.get(&view.retained_view_entity) else {
            log::trace!(
                "rustial bars queue: drop reason=no_view_key view={:?}",
                view.retained_view_entity
            );
            continue;
        };

        // Camera world position derived from the view -> world transform.
        // Used purely for the back-to-front depth-sort key.
        let view_pos = view.world_from_view.translation();

        for (entity, main_entity, bars) in &bars_query {
            if bars.instances.is_empty() {
                continue;
            }

            // NOTE: we deliberately do NOT perform a render-world
            // frustum cull here.  The `InstancedBars` component
            // requires `NoFrustumCulling` (see component declaration)
            // because its AABB is expressed in rustial's
            // **scene-origin-relative** frame, while
            // `ExtractedView::clip_from_world` is in **absolute**
            // Bevy world space.  For any non-trivial geographic
            // camera the two frames differ by millions of metres and
            // an identity-transform OBB test would reject every slab.
            // Coarse culling is the host's responsibility (drop the
            // entity, hide via `Visibility`, or split into multiple
            // `InstancedBars` entities).  The slab AABB is still
            // computed in `set` and remains available on
            // `ExtractedBars` for higher-level culling strategies.

            // The mesh asset id rides on `ExtractedBars`, so we never
            // touch `RenderMeshInstances` -- decoupling the bars
            // renderer from PBR's mesh-extraction internals.
            let Some(mesh) = meshes.get(bars.mesh_asset_id) else {
                log::trace!(
                    "rustial bars queue: drop reason=mesh_not_in_render_assets_yet \
                     entity={entity:?} mesh_asset_id={:?}",
                    bars.mesh_asset_id
                );
                continue;
            };
            let key = view_key
                | MeshPipelineKey::from_primitive_topology_and_strip_index(
                    mesh.primitive_topology(),
                    mesh.index_format(),
                );
            let pipeline = match pipelines.specialize(
                &pipeline_cache,
                bars_pipeline.as_ref(),
                key,
                &mesh.layout,
            ) {
                Ok(p) => p,
                Err(err) => {
                    log::error!(
                        "rustial bars queue: drop reason=pipeline_specialize_failed \
                         entity={entity:?} err={err}"
                    );
                    continue;
                }
            };

            // Distance for back-to-front sort (transparent meshes
            // require descending sort by distance from the camera).
            let distance = (bars.aabb_center - view_pos).length();

            if should_use_opaque_phase(config.0.phase, bars.has_translucency) {
                let Some(opaque_phase) = opaque_render_phases.get_mut(&view.retained_view_entity)
                else {
                    log::trace!(
                        "rustial bars queue: drop reason=no_opaque_phase_for_view view={:?}",
                        view.retained_view_entity
                    );
                    continue;
                };
                opaque_phase.add(
                    Opaque3dBatchSetKey {
                        pipeline,
                        draw_function: opaque_draw_function,
                        material_bind_group_index: None,
                        slabs: Default::default(),
                        lightmap_slab: None,
                    },
                    Opaque3dBinKey {
                        asset_id: bars.mesh_asset_id.into(),
                    },
                    (entity, *main_entity),
                    InputUniformIndex::default(),
                    BinnedRenderPhaseType::NonMesh,
                );
                log::trace!(
                    "rustial bars queue: queued phase=opaque view={:?} render_entity={entity:?} main_entity={:?} instances={} distance={:.3}",
                    view.retained_view_entity,
                    *main_entity,
                    bars.instances.len(),
                    distance
                );
            } else {
                let Some(transparent_phase) =
                    transparent_render_phases.get_mut(&view.retained_view_entity)
                else {
                    log::trace!(
                        "rustial bars queue: drop reason=no_transparent_phase_for_view view={:?}",
                        view.retained_view_entity
                    );
                    continue;
                };
                transparent_phase.add_transient(Transparent3d {
                    sorting_info: TransparentSortingInfo3d::Sorted {
                        mesh_center: bars.aabb_center,
                        depth_bias: 0.0,
                    },
                    entity: (entity, *main_entity),
                    pipeline,
                    draw_function,
                    batch_range: 0..1,
                    extra_index: PhaseItemExtraIndex::None,
                    indexed: matches!(&mesh.buffer_info, RenderMeshBufferInfo::Indexed { .. }),
                    distance,
                });
                log::trace!(
                    "rustial bars queue: queued phase=transparent view={:?} render_entity={entity:?} main_entity={:?} instances={} distance={:.3}",
                    view.retained_view_entity,
                    *main_entity,
                    bars.instances.len(),
                    distance
                );
            }
        }
    }
}

fn should_use_opaque_phase(phase: BarsPhaseSelection, has_translucency: bool) -> bool {
    match phase {
        BarsPhaseSelection::Auto => !has_translucency,
        BarsPhaseSelection::Transparent => false,
        BarsPhaseSelection::Opaque => true,
    }
}

// ---------------------------------------------------------------------------
// Draw command
// ---------------------------------------------------------------------------

// We deliberately omit `SetMeshBindGroup<2>`: our WGSL shader rebuilds
// the per-instance model matrix from vertex attributes and never
// samples a `MeshUniform`, so the per-mesh bind group would be both
// unused and a needless coupling to PBR's mesh-extraction internals.
type DrawBarsInstanced = (
    SetItemPipeline,
    SetMeshViewBindGroup<0>,
    SetMeshViewBindingArrayBindGroup<1>,
    DrawBarsCommand,
);

struct DrawBarsCommand;

impl<P: PhaseItem> RenderCommand<P> for DrawBarsCommand {
    type Param = (SRes<RenderAssets<RenderMesh>>, SRes<MeshAllocator>);
    type ViewQuery = ();
    type ItemQuery = (
        bevy::ecs::system::lifetimeless::Read<BarInstanceBuffer>,
        bevy::ecs::system::lifetimeless::Read<ExtractedBars>,
    );

    #[inline]
    fn render<'w>(
        _item: &P,
        _view: (),
        item_query: Option<(&'w BarInstanceBuffer, &'w ExtractedBars)>,
        (meshes, mesh_allocator): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let mesh_allocator = mesh_allocator.into_inner();

        let Some((instance_buffer, bars)) = item_query else {
            log::trace!("rustial bars draw: skip reason=no_item_query");
            return RenderCommandResult::Skip;
        };
        if instance_buffer.length == 0 {
            log::trace!(
                "rustial bars draw: skip reason=empty_instance_buffer mesh_asset_id={:?}",
                bars.mesh_asset_id
            );
            return RenderCommandResult::Success;
        }
        let Some(gpu_mesh) = meshes.into_inner().get(bars.mesh_asset_id) else {
            log::trace!(
                "rustial bars draw: skip reason=no_gpu_mesh mesh_asset_id={:?}",
                bars.mesh_asset_id
            );
            return RenderCommandResult::Skip;
        };
        let Some(gpu_instance_buffer) = instance_buffer.buffer.buffer() else {
            log::trace!(
                "rustial bars draw: skip reason=no_gpu_instance_buffer mesh_asset_id={:?} len={}",
                bars.mesh_asset_id,
                instance_buffer.length
            );
            return RenderCommandResult::Skip;
        };
        let Some(vertex_buffer_slice) = mesh_allocator.mesh_vertex_slice(&bars.mesh_asset_id)
        else {
            log::trace!(
                "rustial bars draw: skip reason=no_vertex_buffer_slice mesh_asset_id={:?}",
                bars.mesh_asset_id
            );
            return RenderCommandResult::Skip;
        };

        pass.set_vertex_buffer(0, vertex_buffer_slice.buffer.slice(..));
        pass.set_vertex_buffer(1, gpu_instance_buffer.slice(..));

        match &gpu_mesh.buffer_info {
            RenderMeshBufferInfo::Indexed {
                index_format,
                count,
            } => {
                let Some(index_buffer_slice) = mesh_allocator.mesh_index_slice(&bars.mesh_asset_id)
                else {
                    log::trace!(
                        "rustial bars draw: skip reason=no_index_buffer_slice mesh_asset_id={:?}",
                        bars.mesh_asset_id
                    );
                    return RenderCommandResult::Skip;
                };
                pass.set_index_buffer(index_buffer_slice.buffer.slice(..), *index_format);
                pass.draw_indexed(
                    index_buffer_slice.range.start..(index_buffer_slice.range.start + count),
                    vertex_buffer_slice.range.start as i32,
                    0..instance_buffer.length,
                );
            }
            RenderMeshBufferInfo::NonIndexed => {
                pass.draw(vertex_buffer_slice.range.clone(), 0..instance_buffer.length);
            }
        }
        log::trace!(
            "rustial bars draw: issued mesh_asset_id={:?} instances={} indexed={}",
            bars.mesh_asset_id,
            instance_buffer.length,
            matches!(gpu_mesh.buffer_info, RenderMeshBufferInfo::Indexed { .. })
        );
        RenderCommandResult::Success
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instanced_bars_default_is_empty() {
        let bars = InstancedBars::default();
        assert!(bars.is_empty());
        assert_eq!(bars.len(), 0);
        assert_eq!(bars.version(), 0);
        assert!(!bars.has_translucency());
    }

    #[test]
    fn instanced_bars_set_bumps_version() {
        let mut bars = InstancedBars::new(vec![BarInstance::vertical(
            Vec3::ZERO,
            1.0,
            5.0,
            LinearRgba::WHITE,
        )]);
        let v0 = bars.version();
        bars.set(vec![
            BarInstance::vertical(Vec3::ZERO, 1.0, 5.0, LinearRgba::WHITE),
            BarInstance::vertical(Vec3::X, 2.0, 10.0, LinearRgba::RED),
        ]);
        assert_eq!(bars.len(), 2);
        assert!(bars.version() > v0);
    }

    #[test]
    fn instanced_bars_arc_extraction_is_zero_copy() {
        let bars = InstancedBars::new(vec![BarInstance::vertical(
            Vec3::ZERO,
            1.0,
            5.0,
            LinearRgba::WHITE,
        )]);
        let arc1 = Arc::clone(&bars.instances);
        let arc2 = Arc::clone(&bars.instances);
        // Two clones share storage.
        assert!(Arc::ptr_eq(&arc1, &arc2));
        // Cloning the component clones the Arc handle, not the slab.
        let bars2 = bars.clone();
        assert!(Arc::ptr_eq(&bars.instances, &bars2.instances));
    }

    #[test]
    fn translucency_is_detected_from_alpha() {
        let opaque = InstancedBars::new(vec![BarInstance::vertical(
            Vec3::ZERO,
            1.0,
            5.0,
            LinearRgba::rgb(1.0, 0.0, 0.0),
        )]);
        assert!(!opaque.has_translucency());

        let translucent = InstancedBars::new(vec![BarInstance::vertical(
            Vec3::ZERO,
            1.0,
            5.0,
            LinearRgba::new(1.0, 0.0, 0.0, 0.5),
        )]);
        assert!(translucent.has_translucency());
    }

    #[test]
    fn invalid_size_marks_slab_invalid() {
        let bars = InstancedBars::new(vec![BarInstance::vertical(
            Vec3::ZERO,
            0.0,
            5.0,
            LinearRgba::WHITE,
        )]);

        assert!(!bars.is_valid());
        assert_eq!(bars.validation_error().map(|(index, _)| index), Some(0));
    }

    #[test]
    fn parallel_basis_marks_slab_invalid() {
        let bars = InstancedBars::new(vec![BarInstance {
            footprint_scene: Vec3::ZERO,
            up: Vec3::Z,
            along: Vec3::Z,
            size: Vec3::ONE,
            color: LinearRgba::WHITE,
        }]);

        assert!(!bars.is_valid());
        assert_eq!(
            bars.validation_error(),
            Some((0, "up and along must not be parallel"))
        );
    }

    #[test]
    fn auto_phase_routes_only_opaque_slabs_to_opaque_phase() {
        assert!(should_use_opaque_phase(BarsPhaseSelection::Auto, false));
        assert!(!should_use_opaque_phase(BarsPhaseSelection::Auto, true));
        assert!(!should_use_opaque_phase(
            BarsPhaseSelection::Transparent,
            false
        ));
        assert!(should_use_opaque_phase(BarsPhaseSelection::Opaque, true));
    }

    #[test]
    fn aabb_contains_all_bars() {
        let bars = InstancedBars::new(vec![
            BarInstance::vertical(Vec3::new(-100.0, 0.0, 0.0), 1.0, 5.0, LinearRgba::WHITE),
            BarInstance::vertical(Vec3::new(100.0, 0.0, 0.0), 1.0, 5.0, LinearRgba::WHITE),
        ]);
        let aabb = bars.aabb();
        let center = Vec3::from(aabb.center);
        let half = Vec3::from(aabb.half_extents);
        assert!((center.x).abs() < 1e-3);
        // Half-extents must cover at least the 100 m offset; conservative
        // bound includes the size length on top.
        assert!(half.x > 100.0);
    }

    #[test]
    fn empty_aabb_has_zero_extents() {
        let bars = InstancedBars::default();
        let aabb = bars.aabb();
        assert_eq!(Vec3::from(aabb.half_extents), Vec3::ZERO);
    }

    #[test]
    fn gpu_bar_instance_layout_is_64_bytes() {
        assert_eq!(std::mem::size_of::<GpuBarInstance>(), 64);
        assert!(std::mem::align_of::<GpuBarInstance>() >= 4);
    }

    #[test]
    fn gpu_bar_instance_packs_color_into_w_lanes() {
        let bar = BarInstance {
            footprint_scene: Vec3::new(1.0, 2.0, 3.0),
            up: Vec3::Z,
            along: Vec3::X,
            size: Vec3::new(4.0, 5.0, 6.0),
            color: LinearRgba::new(0.1, 0.2, 0.3, 0.4),
        };
        let gpu = GpuBarInstance::from(&bar);
        assert_eq!(gpu.footprint_r, Vec4::new(1.0, 2.0, 3.0, 0.1));
        assert_eq!(gpu.up_g, Vec4::new(0.0, 0.0, 1.0, 0.2));
        assert_eq!(gpu.along_b, Vec4::new(1.0, 0.0, 0.0, 0.3));
        assert_eq!(gpu.size_a, Vec4::new(4.0, 5.0, 6.0, 0.4));
    }

    #[test]
    fn slab_packing_scales_to_one_million() {
        // 1M instances must fit in well under a frame budget on any
        // sane CPU.  Asserts only that we can do it without blowing
        // up; absolute timing is in the Criterion benches.
        let bars: Vec<BarInstance> = (0..1_000_000)
            .map(|i| {
                BarInstance::vertical(
                    Vec3::new(i as f32 * 0.1, 0.0, 0.0),
                    1.0,
                    1.0,
                    LinearRgba::WHITE,
                )
            })
            .collect();
        let slab = InstancedBars::new(bars);
        assert_eq!(slab.len(), 1_000_000);
    }
}
