//! # GPU-instanced mobile-agent overlay
//!
//! Synchronises `VisualizationOverlay::Agents` (vehicles, pedestrians,
//! cyclists, rail, ...) into a fixed, small number of GPU-instanced draw
//! calls, regardless of agent count.
//!
//! ## Why this is not built like markers / points / columns
//!
//! Those primitives spawn one Bevy entity per instance. That is fine at
//! the cardinality they target (tens to low thousands) but cannot survive
//! agent-simulation scale (hundreds of thousands to ~1,000,000 actively
//! moving agents): ECS archetype churn, transform propagation, and
//! per-entity render-graph queueing all scale linearly with instance
//! count, and at 1M instances that linear cost dominates the frame
//! budget long before the GPU does.
//!
//! Instead, this module partitions the engine's flat `AgentInstanceSet`
//! into a **small, fixed number of "shape bucket" entities** (currently
//! 3: vehicle-shaped, pedestrian-shaped, cyclist-shaped -- see
//! [`RenderShapeBucket`]), each carrying every agent of that shape as one
//! `Arc`-shared GPU instance buffer. This mirrors
//! [`crate::overlays::instanced_bars`]'s single-draw-call architecture
//! directly: ECS overhead is `O(buckets)` (at most 3 per agent layer),
//! never `O(agents)`.
//!
//! ## Avoiding per-frame rebuilds when only the camera moves
//!
//! Agent positions are projected from `GeoCoord` into the host's render
//! frame (`world - scene_world_origin`) once, when the data actually
//! changes (tracked via [`AgentInstanceSet::generation`]). When the
//! camera moves but the agent data does not, re-projecting and
//! re-uploading the full instance buffer every frame would cost
//! `O(agents)` per frame for no visual benefit. Instead this system uses
//! [`MapState::origin_shift_since`] to detect when the floating origin
//! has drifted past a threshold and applies a cheap per-instance
//! translate-by-delta pass (additions only, no re-projection, no terrain
//! lookups) instead of a full rebuild.

use std::collections::HashMap;
use std::sync::Arc;

use bevy::asset::load_embedded_asset;
use bevy::camera::visibility::{self, NoFrustumCulling, VisibilityClass};
use bevy::core_pipeline::core_3d::{
    Opaque3d, Opaque3dBatchSetKey, Opaque3dBinKey, Transparent3d, TransparentSortingInfo3d,
};
use bevy::ecs::lifecycle::HookContext;
use bevy::ecs::query::QueryItem;
use bevy::ecs::system::{lifetimeless::SRes, SystemParamItem};
use bevy::ecs::world::DeferredWorld;
use bevy::math::{Vec3, Vec4};
use bevy::mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology, VertexBufferLayout};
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
use bevy::render::view::ExtractedView;
use bevy::render::{GpuResourceAppExt, Render, RenderApp, RenderStartup, RenderSystems};
use bevy::shader::Shader;
use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use rustial_engine::{AgentInstance, AgentKind, LayerId, MapState, VisualizationOverlay};

use crate::plugin::MapStateResource;
use crate::systems::frame_change_detection::FrameChangeDetection;
use crate::systems::visualization_sync_stats::VisualizationSyncStats;

/// How far (in meters) the floating origin must drift before the agent
/// sync system pays for a per-instance translate pass. Chosen to keep
/// the f32 GPU buffer's camera-relative coordinates well within
/// single-digit-centimeter precision (agents are visualized at vehicle /
/// pedestrian scale, where that is far below visible error) while
/// avoiding a translate pass on every frame of ordinary panning.
const ORIGIN_SHIFT_THRESHOLD_METERS: f64 = 2_000.0;

// ---------------------------------------------------------------------------
// Shape buckets
// ---------------------------------------------------------------------------

/// Renderer-side shape grouping. Multiple [`AgentKind`]s can share a
/// render shape (e.g. `Car`/`Truck`/`Train` are all the same oriented,
/// nose-forward shape -- they read as different vehicle types because
/// their `length_meters`/`width_meters` differ, not because they use
/// different meshes). Keeping this to 3 buckets keeps the draw-call
/// count bounded regardless of how many [`AgentKind`] variants exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum RenderShapeBucket {
    /// Heading-oriented "nose forward" pentagon: cars, trucks, trains,
    /// and any custom kind.
    Vehicle,
    /// Heading-agnostic disc: pedestrians.
    Pedestrian,
    /// Thin heading-oriented diamond: cyclists.
    Cyclist,
}

impl RenderShapeBucket {
    const ALL: [RenderShapeBucket; 3] = [Self::Vehicle, Self::Pedestrian, Self::Cyclist];

    #[inline]
    fn of(kind: AgentKind) -> Self {
        match kind {
            AgentKind::Car | AgentKind::Truck | AgentKind::Train | AgentKind::Custom => {
                Self::Vehicle
            }
            AgentKind::Pedestrian => Self::Pedestrian,
            AgentKind::Cyclist => Self::Cyclist,
        }
    }
}

// ---------------------------------------------------------------------------
// Per-instance data
// ---------------------------------------------------------------------------

/// One agent, already projected into the host's render frame
/// (camera-relative meters, matching [`crate::overlays::instanced_bars::BarInstance`]'s
/// coordinate convention).
#[derive(Debug, Clone, Copy)]
struct InstancedAgentInstance {
    position: Vec3,
    heading: f32,
    length_meters: f32,
    width_meters: f32,
    color: Vec4,
}

/// GPU-side per-instance struct (3 x `vec4<f32>` = **48 bytes**).
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GpuAgentInstance {
    footprint_heading: Vec4,
    size_color_rg: Vec4,
    color_ba: Vec4,
}

impl From<&InstancedAgentInstance> for GpuAgentInstance {
    #[inline]
    fn from(agent: &InstancedAgentInstance) -> Self {
        Self {
            footprint_heading: Vec4::new(
                agent.position.x,
                agent.position.y,
                agent.position.z,
                agent.heading,
            ),
            size_color_rg: Vec4::new(
                agent.length_meters,
                agent.width_meters,
                agent.color.x,
                agent.color.y,
            ),
            color_ba: Vec4::new(agent.color.z, agent.color.w, 0.0, 0.0),
        }
    }
}

const _: () = assert!(std::mem::size_of::<GpuAgentInstance>() == 48);

// ---------------------------------------------------------------------------
// Main-world bucket component
// ---------------------------------------------------------------------------

/// One shape bucket's worth of agents, rendered with one draw call.
///
/// Spawned, updated, and despawned exclusively by [`sync_agents`]; hosts
/// never construct this directly (the public API is
/// [`MapState::set_agents`](rustial_engine::MapState::set_agents)).
#[derive(Component, Debug, Clone)]
#[require(Transform, Visibility, NoFrustumCulling, VisibilityClass)]
#[component(on_add = on_add_instanced_agent_bucket)]
pub(crate) struct InstancedAgentBucket {
    instances: Arc<[InstancedAgentInstance]>,
    has_translucency: bool,
    version: u64,
}

impl InstancedAgentBucket {
    fn new(instances: Vec<InstancedAgentInstance>) -> Self {
        let has_translucency = instances.iter().any(|agent| agent.color.w < 1.0);
        Self {
            instances: Arc::from(instances),
            has_translucency,
            version: 1,
        }
    }

    /// Replace the instance list in place (full rebuild path).
    fn set(&mut self, instances: Vec<InstancedAgentInstance>) {
        self.has_translucency = instances.iter().any(|agent| agent.color.w < 1.0);
        self.instances = Arc::from(instances);
        self.version = self.version.wrapping_add(1);
    }

    /// Cheap incremental update for a floating-origin shift: add `delta`
    /// to every cached position without re-projecting from `GeoCoord` or
    /// re-querying terrain elevation.
    fn translate(&mut self, delta: Vec3) {
        let translated: Vec<InstancedAgentInstance> = self
            .instances
            .iter()
            .map(|agent| InstancedAgentInstance {
                position: agent.position + delta,
                ..*agent
            })
            .collect();
        self.instances = Arc::from(translated);
        self.version = self.version.wrapping_add(1);
    }
}

/// Registers the Bevy visibility class for [`InstancedAgentBucket`].
///
/// Unlike `InstancedBars`, this hook does not need to attach a mesh --
/// [`rebuild_layer`] always spawns bucket entities with `Mesh3d` already
/// present in the same spawn call -- but the visibility class
/// registration itself is still required for Bevy's visibility
/// propagation to consider these entities at all.
fn on_add_instanced_agent_bucket(world: DeferredWorld, ctx: HookContext) {
    visibility::add_visibility_class::<InstancedAgentBucket>(world, ctx);
}

// ---------------------------------------------------------------------------
// Shared shape meshes
// ---------------------------------------------------------------------------

/// Shared procedural shape meshes reused across every agent bucket
/// entity, regardless of agent count.
#[derive(Resource)]
pub struct SharedAgentMeshes {
    vehicle: Handle<Mesh>,
    pedestrian: Handle<Mesh>,
    cyclist: Handle<Mesh>,
}

impl SharedAgentMeshes {
    fn handle(&self, shape: RenderShapeBucket) -> Handle<Mesh> {
        match shape {
            RenderShapeBucket::Vehicle => self.vehicle.clone(),
            RenderShapeBucket::Pedestrian => self.pedestrian.clone(),
            RenderShapeBucket::Cyclist => self.cyclist.clone(),
        }
    }
}

fn ensure_shared_agent_meshes(world: &mut World) {
    if world.contains_resource::<SharedAgentMeshes>() {
        return;
    }
    let mut meshes = world.resource_mut::<Assets<Mesh>>();
    let vehicle = meshes.add(build_polygon_mesh(&[
        [-0.5, -0.5, 0.0],
        [0.5, -0.5, 0.0],
        [0.5, 0.25, 0.0],
        [0.0, 0.5, 0.0],
        [-0.5, 0.25, 0.0],
    ]));
    let pedestrian = meshes.add(build_circle_mesh(16));
    let cyclist = meshes.add(build_polygon_mesh(&[
        [0.0, -0.5, 0.0],
        [0.2, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [-0.2, 0.0, 0.0],
    ]));
    world.insert_resource(SharedAgentMeshes {
        vehicle,
        pedestrian,
        cyclist,
    });
}

fn build_polygon_mesh(points: &[[f32; 3]]) -> Mesh {
    let mut indices = Vec::with_capacity((points.len() - 2) * 3);
    for index in 1..(points.len() - 1) {
        indices.extend_from_slice(&[0, index as u32, index as u32 + 1]);
    }
    let normals = vec![[0.0, 0.0, 1.0]; points.len()];
    let uvs = points
        .iter()
        .map(|point| [point[0] + 0.5, point[1] + 0.5])
        .collect::<Vec<_>>();
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, points.to_vec());
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

fn build_circle_mesh(segments: usize) -> Mesh {
    let mut positions = Vec::with_capacity(segments + 1);
    let mut uvs = Vec::with_capacity(segments + 1);
    let mut indices = Vec::with_capacity(segments * 3);
    positions.push([0.0, 0.0, 0.0]);
    uvs.push([0.5, 0.5]);
    for index in 0..segments {
        let angle = index as f32 / segments as f32 * std::f32::consts::TAU;
        let (sin, cos) = angle.sin_cos();
        positions.push([cos * 0.5, sin * 0.5, 0.0]);
        uvs.push([cos * 0.5 + 0.5, sin * 0.5 + 0.5]);
    }
    for index in 1..=segments {
        let next = if index == segments { 1 } else { index + 1 };
        indices.extend_from_slice(&[0, index as u32, next as u32]);
    }
    let normals = vec![[0.0, 0.0, 1.0]; positions.len()];
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

// ---------------------------------------------------------------------------
// Main-world sync
// ---------------------------------------------------------------------------

struct AgentLayerCache {
    last_generation: u64,
    last_origin: DVec3,
    buckets: HashMap<RenderShapeBucket, Entity>,
}

/// Retained sync state: per-layer generation/origin tracking plus the
/// bucket entities currently spawned for each layer.
#[derive(Resource, Default)]
pub struct AgentSyncState {
    layers: HashMap<LayerId, AgentLayerCache>,
    /// Cumulative sync activity.
    pub stats: VisualizationSyncStats,
}

/// Synchronise `VisualizationOverlay::Agents` into shape-bucket entities.
pub(crate) fn sync_agents(
    mut commands: Commands,
    state: Res<MapStateResource>,
    mut buckets: Query<&mut InstancedAgentBucket>,
    meshes: Option<Res<SharedAgentMeshes>>,
    mut sync_state: ResMut<AgentSyncState>,
    detection: Res<FrameChangeDetection>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_agents");
    if !detection.changed() {
        sync_state.stats.skipped_frames += 1;
        return;
    }
    let Some(meshes) = meshes else {
        return;
    };

    let frame = state.0.frame_output();
    let agent_overlays: Vec<(LayerId, &rustial_engine::AgentInstanceSet)> = frame
        .visualization
        .iter()
        .filter_map(|overlay| match overlay {
            VisualizationOverlay::Agents { layer_id, agents } => Some((*layer_id, agents)),
            _ => None,
        })
        .collect();

    let mut seen_layers = std::collections::HashSet::new();
    // Destructure into disjoint `&mut` bindings up front: `layers` and
    // `stats` are independent fields, but borrowing `cache` from
    // `sync_state.layers` via `.entry()` and later writing
    // `sync_state.stats` in the same scope is not provably disjoint to
    // the borrow checker through a method-call chain. Matching on `&mut
    // *sync_state` makes the field-level split explicit.
    let AgentSyncState { layers, stats } = &mut *sync_state;

    for (layer_id, agents) in &agent_overlays {
        seen_layers.insert(*layer_id);
        let scene_origin = state.0.scene_world_origin();
        let cache = layers.entry(*layer_id).or_insert_with(|| AgentLayerCache {
            last_generation: u64::MAX,
            last_origin: scene_origin,
            buckets: HashMap::new(),
        });

        if cache.last_generation != agents.generation {
            rebuild_layer(
                &mut commands,
                &mut buckets,
                &meshes,
                *layer_id,
                agents,
                &state.0,
                scene_origin,
                cache,
                stats,
            );
            cache.last_generation = agents.generation;
            cache.last_origin = scene_origin;
            continue;
        }

        if let Some(shift) = state
            .0
            .origin_shift_since(cache.last_origin, ORIGIN_SHIFT_THRESHOLD_METERS)
        {
            let delta = Vec3::new(
                shift.delta.x as f32,
                shift.delta.y as f32,
                shift.delta.z as f32,
            );
            for &entity in cache.buckets.values() {
                if let Ok(mut bucket) = buckets.get_mut(entity) {
                    bucket.translate(delta);
                    stats.updated_entities += 1;
                }
            }
            cache.last_origin = shift.new;
        }
    }

    // Despawn every bucket belonging to a layer that no longer has an
    // agent overlay this frame (layer removed, emptied, or hidden).
    layers.retain(|layer_id, cache| {
        if seen_layers.contains(layer_id) {
            return true;
        }
        for entity in cache.buckets.values() {
            commands.entity(*entity).despawn();
            stats.despawned_entities += 1;
        }
        false
    });
}

#[allow(clippy::too_many_arguments)]
fn rebuild_layer(
    commands: &mut Commands,
    buckets: &mut Query<&mut InstancedAgentBucket>,
    meshes: &SharedAgentMeshes,
    layer_id: LayerId,
    agents: &rustial_engine::AgentInstanceSet,
    state: &MapState,
    scene_origin: DVec3,
    cache: &mut AgentLayerCache,
    stats: &mut VisualizationSyncStats,
) {
    let viewport_bounds = state.scene_viewport_bounds();
    let mut by_shape: HashMap<RenderShapeBucket, Vec<InstancedAgentInstance>> = HashMap::new();

    for agent in agents.agents.iter() {
        if !agent.is_valid() {
            continue;
        }
        let projected = state.camera().projection().project(&agent.position);
        let z = resolve_agent_altitude(agent, state) + agent.clearance_meters as f64;
        let absolute =
            rustial_engine::WorldCoord::new(projected.position.x, projected.position.y, z);
        if !viewport_bounds.contains_point(&absolute) {
            continue;
        }
        let position = Vec3::new(
            (projected.position.x - scene_origin.x) as f32,
            (projected.position.y - scene_origin.y) as f32,
            (z - scene_origin.z) as f32,
        );
        by_shape
            .entry(RenderShapeBucket::of(agent.kind))
            .or_default()
            .push(InstancedAgentInstance {
                position,
                heading: agent.heading,
                length_meters: agent.length_meters,
                width_meters: agent.width_meters,
                color: Vec4::from_array(agent.color),
            });
    }

    for shape in RenderShapeBucket::ALL {
        let instances = by_shape.remove(&shape).unwrap_or_default();
        if instances.is_empty() {
            if let Some(entity) = cache.buckets.remove(&shape) {
                commands.entity(entity).despawn();
                stats.despawned_entities += 1;
            }
            continue;
        }

        if let Some(&entity) = cache.buckets.get(&shape) {
            if let Ok(mut bucket) = buckets.get_mut(entity) {
                bucket.set(instances);
                stats.updated_entities += 1;
                continue;
            }
        }

        let entity = commands
            .spawn((
                InstancedAgentBucket::new(instances),
                Mesh3d(meshes.handle(shape)),
                Transform::default(),
                Visibility::Visible,
            ))
            .id();
        cache.buckets.insert(shape, entity);
        stats.spawned_entities += 1;
    }

    log::trace!(
        target: "rustial::agents",
        "agent layer rebuilt layer={layer_id:?} agents={} buckets={}",
        agents.len(),
        cache.buckets.len()
    );
}

fn resolve_agent_altitude(agent: &AgentInstance, state: &MapState) -> f64 {
    let terrain = state.elevation_at(&agent.position).unwrap_or(0.0);
    match agent.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => terrain,
        rustial_engine::AltitudeMode::RelativeToGround => terrain + agent.position.alt,
        rustial_engine::AltitudeMode::Absolute => agent.position.alt,
    }
}

// ---------------------------------------------------------------------------
// ExtractComponent: zero-copy bucket -> render world
// ---------------------------------------------------------------------------

#[derive(Component, Debug, Clone)]
pub(crate) struct ExtractedAgentBucket {
    instances: Arc<[InstancedAgentInstance]>,
    has_translucency: bool,
    version: u64,
    mesh_asset_id: AssetId<Mesh>,
}

// Bevy 0.20 moved extraction into `bevy_extract`, generic over the target
// sub-app; Rustial extracts into the main render world (`RenderApp`).
impl ExtractComponent<RenderApp> for InstancedAgentBucket {
    type QueryData = (&'static InstancedAgentBucket, &'static Mesh3d);
    type QueryFilter = ();
    type Out = ExtractedAgentBucket;

    fn extract_component(item: QueryItem<'_, '_, Self::QueryData>) -> Option<Self::Out> {
        let (bucket, mesh) = item;
        if bucket.instances.is_empty() {
            return None;
        }
        Some(ExtractedAgentBucket {
            instances: Arc::clone(&bucket.instances),
            has_translucency: bucket.has_translucency,
            version: bucket.version,
            mesh_asset_id: mesh.id(),
        })
    }
}

// ---------------------------------------------------------------------------
// Render-world: per-entity GPU buffer with version-aware uploads
// ---------------------------------------------------------------------------

#[derive(Component)]
pub(crate) struct AgentInstanceBuffer {
    buffer: RawBufferVec<GpuAgentInstance>,
    length: u32,
    uploaded_version: u64,
}

impl Default for AgentInstanceBuffer {
    fn default() -> Self {
        Self {
            buffer: RawBufferVec::new(BufferUsages::VERTEX),
            length: 0,
            uploaded_version: 0,
        }
    }
}

impl SyncComponent<RenderApp> for InstancedAgentBucket {
    type Target = (ExtractedAgentBucket, AgentInstanceBuffer);
}

fn prepare_agent_instance_buffers(
    mut commands: Commands,
    mut existing: Query<(Entity, &ExtractedAgentBucket, &mut AgentInstanceBuffer)>,
    fresh: Query<(Entity, &ExtractedAgentBucket), Without<AgentInstanceBuffer>>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    for (_entity, bucket, mut buf) in &mut existing {
        if buf.uploaded_version == bucket.version {
            continue;
        }
        upload_bucket(&mut buf, &bucket.instances, &render_device, &render_queue);
        buf.uploaded_version = bucket.version;
    }
    for (entity, bucket) in &fresh {
        let mut buf = AgentInstanceBuffer::default();
        upload_bucket(&mut buf, &bucket.instances, &render_device, &render_queue);
        buf.uploaded_version = bucket.version;
        commands.entity(entity).insert(buf);
    }
}

#[inline]
fn upload_bucket(
    buf: &mut AgentInstanceBuffer,
    instances: &[InstancedAgentInstance],
    render_device: &RenderDevice,
    render_queue: &RenderQueue,
) {
    buf.buffer.clear();
    buf.buffer.reserve(instances.len(), render_device);
    for instance in instances {
        buf.buffer.push(GpuAgentInstance::from(instance));
    }
    buf.buffer.write_buffer(render_device, render_queue);
    buf.length = instances.len() as u32;
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

#[derive(Resource)]
struct AgentsPipeline {
    mesh_pipeline: MeshPipeline,
    shader: Handle<Shader>,
}

fn init_agents_pipeline(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mesh_pipeline: Res<MeshPipeline>,
    buffers: Query<Entity, With<AgentInstanceBuffer>>,
) {
    // Source versions do not change when the GPU changes. Removing the old
    // buffers forces even static buckets through the fresh upload path.
    for entity in &buffers {
        commands.entity(entity).remove::<AgentInstanceBuffer>();
    }
    let shader: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "../shaders/instanced_agents.wesl");
    commands.insert_resource(AgentsPipeline {
        mesh_pipeline: mesh_pipeline.clone(),
        shader,
    });
}

impl SpecializedMeshPipeline for AgentsPipeline {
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
        descriptor.primitive.cull_mode = None;

        const VEC4_BYTES: u64 = 16;
        descriptor.vertex.buffers.push(VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuAgentInstance>() as u64,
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
            ],
        });

        // See `BarsPipeline::specialize` for why the trailing mesh bind
        // group must be dropped: the shader never reads a `MeshUniform`.
        descriptor.layout.truncate(2);

        Ok(descriptor)
    }
}

// ---------------------------------------------------------------------------
// Queue
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn queue_agents(
    opaque_3d_draw_functions: Res<DrawFunctions<Opaque3d>>,
    transparent_3d_draw_functions: Res<DrawFunctions<Transparent3d>>,
    agents_pipeline: Res<AgentsPipeline>,
    mut pipelines: ResMut<SpecializedMeshPipelines<AgentsPipeline>>,
    pipeline_cache: Res<bevy::render::render_resource::PipelineCache>,
    meshes: Res<RenderAssets<RenderMesh>>,
    bucket_query: Query<(Entity, &MainEntity, &ExtractedAgentBucket)>,
    mut opaque_render_phases: ResMut<ViewBinnedRenderPhases<Opaque3d>>,
    mut transparent_render_phases: ResMut<ViewSortedRenderPhases<Transparent3d>>,
    views: Query<&ExtractedView>,
    view_key_cache: Res<ViewKeyCache>,
) {
    let opaque_draw_function = opaque_3d_draw_functions.read().id::<DrawAgentsInstanced>();
    let draw_function = transparent_3d_draw_functions
        .read()
        .id::<DrawAgentsInstanced>();

    for view in &views {
        let Some(&view_key) = view_key_cache.get(&view.retained_view_entity) else {
            continue;
        };
        let view_pos = view.world_from_view.translation();

        for (entity, main_entity, bucket) in &bucket_query {
            if bucket.instances.is_empty() {
                continue;
            }
            let Some(mesh) = meshes.get(bucket.mesh_asset_id) else {
                continue;
            };
            let key = view_key
                | MeshPipelineKey::from_primitive_topology_and_strip_index(
                    mesh.primitive_topology(),
                    mesh.index_format(),
                );
            let pipeline = match pipelines.specialize(
                &pipeline_cache,
                agents_pipeline.as_ref(),
                key,
                &mesh.layout,
            ) {
                Ok(p) => p,
                Err(err) => {
                    log::error!(
                        "rustial agents queue: drop reason=pipeline_specialize_failed entity={entity:?} err={err}"
                    );
                    continue;
                }
            };

            // Bucket entities have no meaningful single AABB centre (they
            // span however far apart the agents of this shape happen to
            // be), so the distance key uses the view's own position as a
            // stable, cheap fallback. This only affects transparent
            // back-to-front ordering between *different* bucket entities,
            // which is rare (at most 3 exist per layer).
            if !bucket.has_translucency {
                let Some(opaque_phase) = opaque_render_phases.get_mut(&view.retained_view_entity)
                else {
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
                        asset_id: bucket.mesh_asset_id.into(),
                    },
                    (entity, *main_entity),
                    InputUniformIndex::default(),
                    BinnedRenderPhaseType::NonMesh,
                );
            } else {
                let Some(transparent_phase) =
                    transparent_render_phases.get_mut(&view.retained_view_entity)
                else {
                    continue;
                };
                transparent_phase.add_transient(Transparent3d {
                    sorting_info: TransparentSortingInfo3d::Sorted {
                        mesh_center: view_pos,
                        depth_bias: 0.0,
                    },
                    entity: (entity, *main_entity),
                    pipeline,
                    draw_function,
                    batch_range: 0..1,
                    extra_index: PhaseItemExtraIndex::None,
                    indexed: matches!(&mesh.buffer_info, RenderMeshBufferInfo::Indexed { .. }),
                    distance: 0.0,
                });
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Draw command
// ---------------------------------------------------------------------------

type DrawAgentsInstanced = (
    SetItemPipeline,
    SetMeshViewBindGroup<0>,
    SetMeshViewBindingArrayBindGroup<1>,
    DrawAgentsCommand,
);

struct DrawAgentsCommand;

impl<P: PhaseItem> RenderCommand<P> for DrawAgentsCommand {
    type Param = (SRes<RenderAssets<RenderMesh>>, SRes<MeshAllocator>);
    type ViewQuery = ();
    type ItemQuery = (
        bevy::ecs::system::lifetimeless::Read<AgentInstanceBuffer>,
        bevy::ecs::system::lifetimeless::Read<ExtractedAgentBucket>,
    );

    #[inline]
    fn render<'w>(
        _item: &P,
        _view: (),
        item_query: Option<(&'w AgentInstanceBuffer, &'w ExtractedAgentBucket)>,
        (meshes, mesh_allocator): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let mesh_allocator = mesh_allocator.into_inner();
        let Some((instance_buffer, bucket)) = item_query else {
            return RenderCommandResult::Skip;
        };
        if instance_buffer.length == 0 {
            return RenderCommandResult::Success;
        }
        let Some(gpu_mesh) = meshes.into_inner().get(bucket.mesh_asset_id) else {
            return RenderCommandResult::Skip;
        };
        let Some(gpu_instance_buffer) = instance_buffer.buffer.buffer() else {
            return RenderCommandResult::Skip;
        };
        let Some(vertex_buffer_slice) = mesh_allocator.mesh_vertex_slice(&bucket.mesh_asset_id)
        else {
            return RenderCommandResult::Skip;
        };

        pass.set_vertex_buffer(0, vertex_buffer_slice.buffer.slice(..));
        pass.set_vertex_buffer(1, gpu_instance_buffer.slice(..));

        match &gpu_mesh.buffer_info {
            RenderMeshBufferInfo::Indexed {
                index_format,
                count,
            } => {
                let Some(index_buffer_slice) =
                    mesh_allocator.mesh_index_slice(&bucket.mesh_asset_id)
                else {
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
        RenderCommandResult::Success
    }
}

// ---------------------------------------------------------------------------
// Plugin wiring (called from `RustialBevyPlugin::build`)
// ---------------------------------------------------------------------------

/// Register the agent overlay's main-world and render-world systems.
///
/// Unlike [`crate::overlays::instanced_bars::BarsRendererPlugin`], this is
/// not a standalone `Plugin` -- agents are a `GeoCoord`-anchored
/// visualization overlay like markers/points/columns, so they are wired
/// directly into [`crate::plugin::RustialBevyPlugin`], whose camera setup
/// already attaches [`NoIndirectDrawing`] (required by this module's
/// manual `draw_indexed` path) to every spawned `Camera3d`.
pub(crate) fn build(app: &mut App) {
    app.add_plugins(ExtractComponentPlugin::<InstancedAgentBucket>::default());
    bevy::asset::embedded_asset!(app, "../shaders/instanced_agents.wesl");
    ensure_shared_agent_meshes(app.world_mut());
    app.init_resource::<AgentSyncState>();

    let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    render_app
        .add_render_command::<Opaque3d, DrawAgentsInstanced>()
        .add_render_command::<Transparent3d, DrawAgentsInstanced>()
        .init_gpu_resource::<SpecializedMeshPipelines<AgentsPipeline>>()
        .add_systems(
            RenderStartup,
            init_agents_pipeline.after(MeshPipelineSystems),
        )
        .add_systems(
            Render,
            (
                queue_agents.in_set(RenderSystems::QueueMeshes),
                prepare_agent_instance_buffers.in_set(RenderSystems::PrepareResources),
            ),
        );
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustial_engine::{AgentInstanceSet, GeoCoord};

    #[test]
    fn render_shape_bucket_groups_kinds_correctly() {
        assert_eq!(
            RenderShapeBucket::of(AgentKind::Car),
            RenderShapeBucket::Vehicle
        );
        assert_eq!(
            RenderShapeBucket::of(AgentKind::Truck),
            RenderShapeBucket::Vehicle
        );
        assert_eq!(
            RenderShapeBucket::of(AgentKind::Train),
            RenderShapeBucket::Vehicle
        );
        assert_eq!(
            RenderShapeBucket::of(AgentKind::Custom),
            RenderShapeBucket::Vehicle
        );
        assert_eq!(
            RenderShapeBucket::of(AgentKind::Pedestrian),
            RenderShapeBucket::Pedestrian
        );
        assert_eq!(
            RenderShapeBucket::of(AgentKind::Cyclist),
            RenderShapeBucket::Cyclist
        );
    }

    #[test]
    fn gpu_agent_instance_layout_is_48_bytes() {
        assert_eq!(std::mem::size_of::<GpuAgentInstance>(), 48);
    }

    #[test]
    fn gpu_agent_instance_packs_fields_correctly() {
        let agent = InstancedAgentInstance {
            position: Vec3::new(1.0, 2.0, 3.0),
            heading: 0.7,
            length_meters: 4.5,
            width_meters: 1.8,
            color: Vec4::new(0.1, 0.2, 0.3, 0.4),
        };
        let gpu = GpuAgentInstance::from(&agent);
        assert_eq!(gpu.footprint_heading, Vec4::new(1.0, 2.0, 3.0, 0.7));
        assert_eq!(gpu.size_color_rg, Vec4::new(4.5, 1.8, 0.1, 0.2));
        assert_eq!(gpu.color_ba, Vec4::new(0.3, 0.4, 0.0, 0.0));
    }

    #[test]
    fn bucket_translate_shifts_every_instance_without_changing_count() {
        let mut bucket = InstancedAgentBucket::new(vec![
            InstancedAgentInstance {
                position: Vec3::new(0.0, 0.0, 0.0),
                heading: 0.0,
                length_meters: 4.0,
                width_meters: 2.0,
                color: Vec4::ONE,
            },
            InstancedAgentInstance {
                position: Vec3::new(10.0, 0.0, 0.0),
                heading: 0.0,
                length_meters: 4.0,
                width_meters: 2.0,
                color: Vec4::ONE,
            },
        ]);
        let v0 = bucket.version;
        bucket.translate(Vec3::new(5.0, 0.0, 0.0));
        assert!(bucket.version > v0);
        assert_eq!(bucket.instances.len(), 2);
        assert_eq!(bucket.instances[0].position, Vec3::new(5.0, 0.0, 0.0));
        assert_eq!(bucket.instances[1].position, Vec3::new(15.0, 0.0, 0.0));
    }

    #[test]
    fn bucket_packing_scales_to_one_million() {
        let instances: Vec<InstancedAgentInstance> = (0..1_000_000)
            .map(|i| InstancedAgentInstance {
                position: Vec3::new(i as f32 * 0.1, 0.0, 0.0),
                heading: 0.0,
                length_meters: 4.5,
                width_meters: 1.8,
                color: Vec4::ONE,
            })
            .collect();
        let bucket = InstancedAgentBucket::new(instances);
        assert_eq!(bucket.instances.len(), 1_000_000);
    }

    #[test]
    fn agent_overlay_with_mixed_kinds_partitions_into_at_most_three_shapes() {
        let mut agents = Vec::new();
        for i in 0..30 {
            let kind = match i % 5 {
                0 => AgentKind::Car,
                1 => AgentKind::Truck,
                2 => AgentKind::Pedestrian,
                3 => AgentKind::Cyclist,
                _ => AgentKind::Train,
            };
            agents.push(
                AgentInstance::new(GeoCoord::from_lat_lon(0.0, 0.0), 0.0, 4.0, 2.0).with_kind(kind),
            );
        }
        let set = AgentInstanceSet::from_vec(agents);
        let mut shapes = std::collections::HashSet::new();
        for agent in set.agents.iter() {
            shapes.insert(RenderShapeBucket::of(agent.kind));
        }
        assert!(shapes.len() <= 3);
    }
}
