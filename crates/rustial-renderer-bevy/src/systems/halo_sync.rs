//! GPU-instanced camera-facing halo overlay synchronisation.

use std::collections::HashMap;
use std::sync::Arc;

use bevy::asset::load_embedded_asset;
use bevy::camera::visibility::{self, NoFrustumCulling, VisibilityClass};
use bevy::core_pipeline::core_3d::{Transparent3d, TransparentSortingInfo3d};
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
    AddRenderCommand, DrawFunctions, PhaseItem, PhaseItemExtraIndex, RenderCommand,
    RenderCommandResult, SetItemPipeline, TrackedRenderPass, ViewSortedRenderPhases,
};
use bevy::render::render_resource::{
    BlendState, BufferUsages, CompareFunction, RawBufferVec, RenderPipelineDescriptor,
    SpecializedMeshPipeline, SpecializedMeshPipelineError, SpecializedMeshPipelines,
    VertexAttribute, VertexFormat, VertexStepMode,
};
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::render::sync_component::SyncComponent;
use bevy::render::sync_world::MainEntity;
use bevy::render::view::ExtractedView;
use bevy::render::{GpuResourceAppExt, Render, RenderApp, RenderStartup, RenderSystems};
use bevy::shader::Shader;
use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use rustial_engine::{
    GeoCoord, HaloInstance, LayerId, MapState, MarkerSizeMode, OverlayDepthPolicy,
};

use crate::components::MapCamera;
use crate::plugin::MapStateResource;
use crate::systems::frame_change_detection::FrameChangeDetection;
use crate::systems::visualization_sync_stats::VisualizationSyncStats;
use crate::systems::visualization_visibility::halos_intersect_scene_viewport;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum HaloDepthBucket {
    DepthTest,
    DepthBias,
    AlwaysOnTop,
}

impl HaloDepthBucket {
    const ALL: [Self; 3] = [Self::DepthTest, Self::DepthBias, Self::AlwaysOnTop];

    fn of(depth_policy: OverlayDepthPolicy) -> Self {
        match depth_policy {
            OverlayDepthPolicy::DepthTest => Self::DepthTest,
            OverlayDepthPolicy::DepthTestWithBias => Self::DepthBias,
            OverlayDepthPolicy::AlwaysOnTop => Self::AlwaysOnTop,
        }
    }

    fn key(self) -> u8 {
        match self {
            Self::DepthTest => 0,
            Self::DepthBias => 1,
            Self::AlwaysOnTop => 2,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct InstancedHaloInstance {
    anchor: Vec3,
    right: Vec3,
    up: Vec3,
    half_width: f32,
    half_height: f32,
    inner_radius: f32,
    feather: f32,
    color: Vec4,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GpuHaloInstance {
    anchor_half_width: Vec4,
    right_half_height: Vec4,
    up_inner_radius: Vec4,
    color: Vec4,
    params: Vec4,
}

impl From<&InstancedHaloInstance> for GpuHaloInstance {
    fn from(halo: &InstancedHaloInstance) -> Self {
        Self {
            anchor_half_width: Vec4::new(
                halo.anchor.x,
                halo.anchor.y,
                halo.anchor.z,
                halo.half_width,
            ),
            right_half_height: Vec4::new(
                halo.right.x,
                halo.right.y,
                halo.right.z,
                halo.half_height,
            ),
            up_inner_radius: Vec4::new(halo.up.x, halo.up.y, halo.up.z, halo.inner_radius),
            color: halo.color,
            params: Vec4::new(halo.feather, 0.0, 0.0, 0.0),
        }
    }
}

const _: () = assert!(std::mem::size_of::<GpuHaloInstance>() == 80);

#[derive(Resource, Debug, Clone)]
pub(crate) struct SharedHaloMesh(Handle<Mesh>);

fn ensure_shared_halo_mesh(world: &mut World) {
    if world.contains_resource::<SharedHaloMesh>() {
        return;
    }
    let handle = world
        .resource_mut::<Assets<Mesh>>()
        .add(build_halo_quad_mesh());
    world.insert_resource(SharedHaloMesh(handle));
}

fn build_halo_quad_mesh() -> Mesh {
    let positions = vec![
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ];
    let normals = vec![[0.0, 0.0, 1.0]; 4];
    let uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, Default::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(vec![0, 1, 2, 0, 2, 3]));
    mesh
}

#[derive(Component, Debug, Clone)]
#[require(Transform, Visibility, NoFrustumCulling, VisibilityClass)]
#[component(on_add = on_add_instanced_halo_bucket)]
pub(crate) struct InstancedHaloBucket {
    instances: Arc<[InstancedHaloInstance]>,
    depth_bucket: HaloDepthBucket,
    aabb_center: Vec3,
    version: u64,
}

impl InstancedHaloBucket {
    fn new(depth_bucket: HaloDepthBucket, instances: Vec<InstancedHaloInstance>) -> Self {
        let aabb_center = halo_instances_center(&instances);
        Self {
            instances: Arc::from(instances),
            depth_bucket,
            aabb_center,
            version: 1,
        }
    }

    fn set(&mut self, instances: Vec<InstancedHaloInstance>) {
        self.aabb_center = halo_instances_center(&instances);
        self.instances = Arc::from(instances);
        self.version = self.version.wrapping_add(1);
    }
}

fn halo_instances_center(instances: &[InstancedHaloInstance]) -> Vec3 {
    if instances.is_empty() {
        return Vec3::ZERO;
    }
    let mut min = instances[0].anchor;
    let mut max = instances[0].anchor;
    for instance in instances.iter().skip(1) {
        min = min.min(instance.anchor);
        max = max.max(instance.anchor);
    }
    (min + max) * 0.5
}

fn on_add_instanced_halo_bucket(world: DeferredWorld, ctx: HookContext) {
    visibility::add_visibility_class::<InstancedHaloBucket>(world, ctx);
}

struct HaloLayerCache {
    buckets: HashMap<HaloDepthBucket, Entity>,
}

#[derive(Resource, Default)]
pub(crate) struct HaloSyncState {
    layers: HashMap<LayerId, HaloLayerCache>,
    /// Cumulative sync activity.
    pub stats: VisualizationSyncStats,
}

/// Synchronise `VisualizationOverlay::Halos` into depth-policy bucket entities.
pub(crate) fn sync_halos(
    mut commands: Commands,
    state: Res<MapStateResource>,
    mut buckets: Query<&mut InstancedHaloBucket>,
    shared_mesh: Option<Res<SharedHaloMesh>>,
    camera: Query<&Transform, With<MapCamera>>,
    mut sync_state: ResMut<HaloSyncState>,
    detection: Res<FrameChangeDetection>,
) {
    let _phase_timer = crate::systems::performance::PhaseTimer::start("sync_halos");
    if !detection.changed() {
        sync_state.stats.skipped_frames += 1;
        return;
    }
    let Some(shared_mesh) = shared_mesh else {
        return;
    };

    let frame = state.0.frame_output();
    let halo_overlays: Vec<_> = frame
        .visualization
        .iter()
        .filter_map(|overlay| match overlay {
            rustial_engine::VisualizationOverlay::Halos { layer_id, halos } => {
                Some((*layer_id, halos))
            }
            _ => None,
        })
        .collect();

    let scene_origin = state.0.scene_world_origin();
    let camera_rotation = camera.iter().next().map(|transform| transform.rotation);
    let mut seen_layers = std::collections::HashSet::new();
    let HaloSyncState { layers, stats } = &mut *sync_state;

    for (layer_id, halos) in &halo_overlays {
        seen_layers.insert(*layer_id);
        let cache = layers.entry(*layer_id).or_insert_with(|| HaloLayerCache {
            buckets: HashMap::new(),
        });
        let mut by_depth: HashMap<HaloDepthBucket, Vec<InstancedHaloInstance>> = HashMap::new();

        if halos_intersect_scene_viewport(halos, &state.0, scene_origin) {
            for (index, halo) in halos.halos.iter().enumerate() {
                if !halo.is_valid() {
                    log::warn!(
                        target: "rustial::halos",
                        "halo layer={layer_id:?} index={index} skipped by Bevy renderer: invalid halo instance"
                    );
                    continue;
                }
                if let Some(instance) =
                    build_halo_instance(halo, &state.0, scene_origin, camera_rotation)
                {
                    by_depth
                        .entry(HaloDepthBucket::of(halo.depth_policy))
                        .or_default()
                        .push(instance);
                }
            }
        }

        for depth_bucket in HaloDepthBucket::ALL {
            let instances = by_depth.remove(&depth_bucket).unwrap_or_default();
            if instances.is_empty() {
                if let Some(entity) = cache.buckets.remove(&depth_bucket) {
                    commands.entity(entity).despawn();
                    stats.despawned_entities += 1;
                }
                continue;
            }

            if let Some(&entity) = cache.buckets.get(&depth_bucket) {
                if let Ok(mut bucket) = buckets.get_mut(entity) {
                    bucket.set(instances);
                    stats.updated_entities += 1;
                    continue;
                }
            }

            let entity = commands
                .spawn((
                    InstancedHaloBucket::new(depth_bucket, instances),
                    Mesh3d(shared_mesh.0.clone()),
                    Transform::default(),
                    Visibility::Visible,
                ))
                .id();
            cache.buckets.insert(depth_bucket, entity);
            stats.spawned_entities += 1;
        }
    }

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

fn build_halo_instance(
    halo: &HaloInstance,
    state: &MapState,
    scene_origin: DVec3,
    camera_rotation: Option<Quat>,
) -> Option<InstancedHaloInstance> {
    let resolved_position = resolved_halo_position(halo, state);
    let projected = state.camera().projection().project(&resolved_position);
    let absolute = rustial_engine::WorldCoord::new(
        projected.position.x,
        projected.position.y,
        projected.position.z,
    );
    let (width, height) = resolve_marker_size(halo.size, state.camera().meters_per_pixel());
    if !halo_instance_intersects_view(&absolute, width.max(height) * 0.5, state) {
        return None;
    }
    let half_width = (width * 0.5) as f32;
    let half_height = (height * 0.5) as f32;
    let min_half = half_width.min(half_height).max(0.001);
    let thickness = (halo.thickness_pixels as f64 * state.camera().meters_per_pixel()) as f32;
    let feather = (halo.feather_pixels as f64 * state.camera().meters_per_pixel()) as f32;
    let inner_radius = ((min_half - thickness.min(min_half)) / min_half).clamp(0.0, 1.0);
    let feather = (feather / min_half).clamp(0.0, 1.0);
    let rotation = camera_rotation.unwrap_or(Quat::IDENTITY);
    Some(InstancedHaloInstance {
        anchor: Vec3::new(
            (projected.position.x - scene_origin.x) as f32,
            (projected.position.y - scene_origin.y) as f32,
            (projected.position.z - scene_origin.z) as f32,
        ),
        right: rotation * Vec3::X,
        up: rotation * Vec3::Y,
        half_width,
        half_height,
        inner_radius,
        feather,
        color: Vec4::from_array(halo.color),
    })
}

fn halo_instance_intersects_view(
    center: &rustial_engine::WorldCoord,
    radius: f64,
    state: &MapState,
) -> bool {
    if state.camera().projection().is_tile_compatible() {
        // The scene viewport bounds have z = 0 for flat (WebMercator /
        // Equirectangular) projections, but halos carry a non-zero z due
        // to altitude clearance.  A full 3-D contains_point check would
        // therefore cull every halo even when it is inside the viewport.
        // Check only the XY (geographic) extents.
        let vp = state.scene_viewport_bounds();
        return center.position.x >= vp.min.position.x
            && center.position.x <= vp.max.position.x
            && center.position.y >= vp.min.position.y
            && center.position.y <= vp.max.position.y;
    }

    state
        .frustum()
        .is_some_and(|frustum| frustum.intersects_sphere(center, radius))
}

fn resolved_halo_position(halo: &HaloInstance, state: &MapState) -> GeoCoord {
    GeoCoord::new(
        halo.position.lat,
        halo.position.lon,
        resolve_halo_altitude(halo, state) + halo.clearance_meters,
    )
}

fn resolve_marker_size(size: MarkerSizeMode, meters_per_pixel: f64) -> (f64, f64) {
    match size {
        MarkerSizeMode::Meters { width, height } => (width, height),
        MarkerSizeMode::Pixels { width, height } => (
            width as f64 * meters_per_pixel,
            height as f64 * meters_per_pixel,
        ),
        MarkerSizeMode::Hybrid {
            pixels_width,
            pixels_height,
            min_width_meters,
            min_height_meters,
        } => (
            (pixels_width as f64 * meters_per_pixel).max(min_width_meters),
            (pixels_height as f64 * meters_per_pixel).max(min_height_meters),
        ),
    }
}

fn resolve_halo_altitude(halo: &HaloInstance, state: &MapState) -> f64 {
    let terrain = state.elevation_at(&halo.position).unwrap_or(0.0);
    match halo.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => terrain,
        rustial_engine::AltitudeMode::RelativeToGround => terrain + halo.position.alt,
        rustial_engine::AltitudeMode::Absolute => halo.position.alt,
    }
}

#[derive(Component, Debug, Clone)]
pub(crate) struct ExtractedHaloBucket {
    instances: Arc<[InstancedHaloInstance]>,
    depth_bucket: HaloDepthBucket,
    aabb_center: Vec3,
    version: u64,
    mesh_asset_id: AssetId<Mesh>,
}

// Bevy 0.20 moved extraction into `bevy_extract`, generic over the target
// sub-app; Rustial extracts into the main render world (`RenderApp`).
impl ExtractComponent<RenderApp> for InstancedHaloBucket {
    type QueryData = (&'static InstancedHaloBucket, &'static Mesh3d);
    type QueryFilter = ();
    type Out = ExtractedHaloBucket;

    fn extract_component(item: QueryItem<'_, '_, Self::QueryData>) -> Option<Self::Out> {
        let (bucket, mesh) = item;
        if bucket.instances.is_empty() {
            return None;
        }
        Some(ExtractedHaloBucket {
            instances: Arc::clone(&bucket.instances),
            depth_bucket: bucket.depth_bucket,
            aabb_center: bucket.aabb_center,
            version: bucket.version,
            mesh_asset_id: mesh.id(),
        })
    }
}

#[derive(Component)]
pub(crate) struct HaloInstanceBuffer {
    buffer: RawBufferVec<GpuHaloInstance>,
    length: u32,
    uploaded_version: u64,
}

impl Default for HaloInstanceBuffer {
    fn default() -> Self {
        Self {
            buffer: RawBufferVec::new(BufferUsages::VERTEX),
            length: 0,
            uploaded_version: 0,
        }
    }
}

impl SyncComponent<RenderApp> for InstancedHaloBucket {
    type Target = (ExtractedHaloBucket, HaloInstanceBuffer);
}

fn prepare_halo_instance_buffers(
    mut commands: Commands,
    mut existing: Query<(Entity, &ExtractedHaloBucket, &mut HaloInstanceBuffer)>,
    fresh: Query<(Entity, &ExtractedHaloBucket), Without<HaloInstanceBuffer>>,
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
        let mut buf = HaloInstanceBuffer::default();
        upload_bucket(&mut buf, &bucket.instances, &render_device, &render_queue);
        buf.uploaded_version = bucket.version;
        commands.entity(entity).insert(buf);
    }
}

fn upload_bucket(
    buf: &mut HaloInstanceBuffer,
    instances: &[InstancedHaloInstance],
    render_device: &RenderDevice,
    render_queue: &RenderQueue,
) {
    buf.buffer.clear();
    buf.buffer.reserve(instances.len(), render_device);
    for instance in instances {
        buf.buffer.push(GpuHaloInstance::from(instance));
    }
    buf.buffer.write_buffer(render_device, render_queue);
    buf.length = instances.len() as u32;
}

#[derive(Resource)]
struct HalosPipeline {
    mesh_pipeline: MeshPipeline,
    shader: Handle<Shader>,
}

fn init_halos_pipeline(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mesh_pipeline: Res<MeshPipeline>,
    buffers: Query<Entity, With<HaloInstanceBuffer>>,
) {
    for entity in &buffers {
        commands.entity(entity).remove::<HaloInstanceBuffer>();
    }
    let shader: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "../shaders/instanced_halos.wesl");
    commands.insert_resource(HalosPipeline {
        mesh_pipeline: mesh_pipeline.clone(),
        shader,
    });
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct HalosPipelineKey {
    mesh: MeshPipelineKey,
    depth_policy: u8,
}

impl SpecializedMeshPipeline for HalosPipeline {
    type Key = HalosPipelineKey;

    fn specialize(
        &self,
        key: Self::Key,
        layout: &MeshVertexBufferLayoutRef,
    ) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
        let mut descriptor = self.mesh_pipeline.specialize(key.mesh, layout)?;
        descriptor.vertex.shader = self.shader.clone();
        if let Some(fragment) = descriptor.fragment.as_mut() {
            fragment.shader = self.shader.clone();
            for target in fragment.targets.iter_mut().flatten() {
                target.blend = Some(BlendState::ALPHA_BLENDING);
            }
        }
        descriptor.primitive.cull_mode = None;
        if let Some(depth) = descriptor.depth_stencil.as_mut() {
            depth.depth_write_enabled = Some(false);
            depth.depth_compare = if key.depth_policy == 2 {
                Some(CompareFunction::Always)
            } else {
                Some(CompareFunction::GreaterEqual)
            };
            depth.bias.constant = if key.depth_policy == 1 { 1_000 } else { 0 };
        }

        const VEC4_BYTES: u64 = 16;
        descriptor.vertex.buffers.push(VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuHaloInstance>() as u64,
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
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: VEC4_BYTES * 4,
                    shader_location: 7,
                },
            ],
        });
        descriptor.layout.truncate(2);

        Ok(descriptor)
    }
}

#[allow(clippy::too_many_arguments)]
fn queue_halos(
    transparent_3d_draw_functions: Res<DrawFunctions<Transparent3d>>,
    halos_pipeline: Res<HalosPipeline>,
    mut pipelines: ResMut<SpecializedMeshPipelines<HalosPipeline>>,
    pipeline_cache: Res<bevy::render::render_resource::PipelineCache>,
    meshes: Res<RenderAssets<RenderMesh>>,
    bucket_query: Query<(Entity, &MainEntity, &ExtractedHaloBucket)>,
    mut transparent_render_phases: ResMut<ViewSortedRenderPhases<Transparent3d>>,
    views: Query<&ExtractedView>,
    view_key_cache: Res<ViewKeyCache>,
) {
    let draw_function = transparent_3d_draw_functions
        .read()
        .id::<DrawHalosInstanced>();

    for view in &views {
        let Some(&view_key) = view_key_cache.get(&view.retained_view_entity) else {
            continue;
        };
        for (entity, main_entity, bucket) in &bucket_query {
            if bucket.instances.is_empty() {
                continue;
            }
            let Some(mesh) = meshes.get(bucket.mesh_asset_id) else {
                continue;
            };
            let key = HalosPipelineKey {
                mesh: view_key
                    | MeshPipelineKey::from_primitive_topology_and_strip_index(
                        mesh.primitive_topology(),
                        mesh.index_format(),
                    ),
                depth_policy: bucket.depth_bucket.key(),
            };
            let pipeline = match pipelines.specialize(
                &pipeline_cache,
                halos_pipeline.as_ref(),
                key,
                &mesh.layout,
            ) {
                Ok(pipeline) => pipeline,
                Err(err) => {
                    log::error!(
                        "rustial halos queue: drop reason=pipeline_specialize_failed entity={entity:?} err={err}"
                    );
                    continue;
                }
            };

            let Some(transparent_phase) =
                transparent_render_phases.get_mut(&view.retained_view_entity)
            else {
                continue;
            };
            transparent_phase.add_transient(Transparent3d {
                sorting_info: TransparentSortingInfo3d::Sorted {
                    mesh_center: bucket.aabb_center,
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

type DrawHalosInstanced = (
    SetItemPipeline,
    SetMeshViewBindGroup<0>,
    SetMeshViewBindingArrayBindGroup<1>,
    DrawHalosCommand,
);

struct DrawHalosCommand;

impl<P: PhaseItem> RenderCommand<P> for DrawHalosCommand {
    type Param = (SRes<RenderAssets<RenderMesh>>, SRes<MeshAllocator>);
    type ViewQuery = ();
    type ItemQuery = (
        bevy::ecs::system::lifetimeless::Read<HaloInstanceBuffer>,
        bevy::ecs::system::lifetimeless::Read<ExtractedHaloBucket>,
    );

    fn render<'w>(
        _item: &P,
        _view: (),
        item_query: Option<(&'w HaloInstanceBuffer, &'w ExtractedHaloBucket)>,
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

pub(crate) fn build(app: &mut App) {
    app.add_plugins(ExtractComponentPlugin::<InstancedHaloBucket>::default());
    bevy::asset::embedded_asset!(app, "../shaders/instanced_halos.wesl");
    ensure_shared_halo_mesh(app.world_mut());
    app.init_resource::<HaloSyncState>();

    let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    render_app
        .add_render_command::<Transparent3d, DrawHalosInstanced>()
        .init_gpu_resource::<SpecializedMeshPipelines<HalosPipeline>>()
        .add_systems(
            RenderStartup,
            init_halos_pipeline.after(MeshPipelineSystems),
        )
        .add_systems(
            Render,
            (
                queue_halos.in_set(RenderSystems::QueueMeshes),
                prepare_halo_instance_buffers.in_set(RenderSystems::PrepareResources),
            ),
        );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_halo_instance_is_80_bytes() {
        assert_eq!(std::mem::size_of::<GpuHaloInstance>(), 80);
    }

    #[test]
    fn halo_depth_bucket_matches_overlay_policy() {
        assert_eq!(
            HaloDepthBucket::of(OverlayDepthPolicy::DepthTest),
            HaloDepthBucket::DepthTest
        );
        assert_eq!(
            HaloDepthBucket::of(OverlayDepthPolicy::DepthTestWithBias),
            HaloDepthBucket::DepthBias
        );
        assert_eq!(
            HaloDepthBucket::of(OverlayDepthPolicy::AlwaysOnTop),
            HaloDepthBucket::AlwaysOnTop
        );
    }

    #[test]
    fn halo_instance_uses_resolved_projected_globe_position() {
        let here = GeoCoord::from_lat_lon(21.0285, 105.8542);
        let mut state = MapState::new();
        state.set_camera_projection(rustial_engine::CameraProjection::Globe);
        state.set_viewport(800, 600);
        state.set_camera_target(here);
        state.set_camera_distance(500.0);
        state.update_camera(1.0 / 60.0);

        let halo = HaloInstance::from_geo_meters(here, 4.0).with_clearance_meters(1.0);

        assert!(
            build_halo_instance(&halo, &state, state.scene_world_origin(), None).is_some(),
            "a halo at the camera target must project to the globe surface"
        );
    }
}
