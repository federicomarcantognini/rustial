// ---------------------------------------------------------------------------
//! # Top-level WGPU renderer
//!
//! [`WgpuMapRenderer`] is the single entry-point for drawing the map with
//! a pure-WGPU backend.  The host application creates it once during
//! initialisation and calls [`render`](WgpuMapRenderer::render) (or the
//! richer [`render_full`](WgpuMapRenderer::render_full)) each frame.
//!
//! ## Ownership model
//!
//! The renderer **does not** own the `wgpu::Device`, `wgpu::Queue`, or
//! surface.  These are provided by the host (typically via winit + WGPU
//! surface setup) and passed in by reference.  This keeps the renderer
//! framework-agnostic: it works identically inside a winit event loop,
//! an egui integration, or a headless offscreen test.
//!
//! ## Camera-relative rendering
//!
//! All world-space positions (tiles, terrain, vectors, models) are
#![allow(clippy::many_single_char_names)]
//! transformed to *camera-relative* f32 coordinates before upload.
//! The camera's world-space origin is subtracted on the CPU so that
//! vertices near the camera are close to `(0, 0, 0)`.  This avoids
//! catastrophic f32 precision loss when the camera is far from the
//! Web Mercator origin (e.g. at longitude 170 degrees, x ~ 19 million meters).
//!
//! The view-projection matrix is similarly computed relative to the
//! camera origin and uploaded as a single shared uniform buffer.
//!
//! ## GPU resource layout
//!
//! | Resource | Lifetime | Notes |
//! |----------|----------|-------|
//! | Pipelines (tile, terrain, vector, model) | Renderer | Created once |
//! | Uniform buffer + bind groups | Renderer | One buffer, four BGs (shared layout) |
//! | Tile atlas (`TileAtlas`) | Renderer | Grows lazily, evicted per-frame |
//! | Page bind groups | Renderer | Rebuilt when atlas pages are added |
//! | Tile batch buffers | Cached | Invalidated when visible set or camera origin changes |
//! | Vector batch buffers | Cached | Invalidated when mesh data or camera origin changes |
//! | Terrain batch buffers | Per-frame | CPU-displaced projection paths |
//! | Model primitives   | Cached | Keyed by asset/geometry/primitive identity |
//! | Model transform buffers | Cached | Invalidated when instance set or camera origin changes |
//! | Shared terrain grid meshes | Cached | One per resolution, reused across all tiles |
//! | Elevation textures | Cached | Per-tile R32Float, invalidated on generation change |
//! | Depth texture | Renderer | Recreated on `resize()` |
//! | Sampler | Renderer | Bilinear, clamp-to-edge |
//!
//! ## Frame lifecycle
//!
//! ```text
//! render_full(params)
//!   1. Upload view-proj uniform
//!   2. Upload new tile textures into the atlas
//!   3. Mark visible tiles + terrain tiles as used
//!   4. Cache prepared model primitive, material, image, and transform resources
//!   5. Build batched geometry (tiles, terrain, vectors)
//!   6. Begin render pass (clear colour + depth)
//!      a. Draw terrain batches  -- OR --  flat tile batches
//!      b. Draw vector overlays
//!      c. Draw 3D model instances
//!   7. Submit command buffer
//!   8. Atlas end-of-frame eviction
//! ```
// ---------------------------------------------------------------------------

use crate::gpu::agent_vertex::{AgentInstanceData, AgentVertex};
use crate::gpu::batch::{
    build_circle_batch, build_fill_batch, build_fill_extrusion_batch, build_fill_pattern_batch,
    build_heatmap_batch, build_hillshade_batches, build_line_batch, build_line_pattern_batch,
    build_placeholder_batches, build_symbol_batch, build_terrain_batches, build_tile_batches,
    build_vector_batch, find_terrain_texture_actual, CircleBatchEntry, FillBatchEntry,
    FillExtrusionBatchEntry, FillPatternBatchEntry, HeatmapBatchEntry, HillshadeBatch,
    LineBatchEntry, LinePatternBatchEntry, SymbolBatchEntry, TerrainBatch, TilePageBatches,
    VectorBatchEntry,
};
use crate::gpu::column_vertex::{ColumnInstanceData, ColumnVertex};
use crate::gpu::depth::create_depth_texture;
use crate::gpu::grid_extrusion_vertex::GridExtrusionVertex;
use crate::gpu::grid_scalar_vertex::GridScalarVertex;
use crate::gpu::halo_vertex::{HaloInstanceData, HaloVertex};
use crate::gpu::image_overlay_vertex::ImageOverlayVertex;
use crate::gpu::model_vertex::ModelVertex;
use crate::gpu::symbol_icon_vertex::build_symbol_icon_vertices;
use crate::gpu::terrain_buffers::TerrainInteractionBuffers;
use crate::gpu::terrain_grid_vertex::TerrainGridVertex;
use crate::gpu::tile_atlas::TileAtlas;
use crate::painter::{PainterPass, PainterPlan};
use crate::pipeline::agent_pipeline::AgentPipeline;
use crate::pipeline::circle_pipeline::CirclePipeline;
use crate::pipeline::column_pipeline::ColumnPipeline;
use crate::pipeline::construction_grid_pipeline::{
    ConstructionGridPipeline, CONSTRUCTION_GRID_UNIFORM_SIZE,
};
use crate::pipeline::fill_extrusion_pipeline::FillExtrusionPipeline;
use crate::pipeline::fill_pattern_pipeline::FillPatternPipeline;
use crate::pipeline::fill_pipeline::FillPipeline;
use crate::pipeline::grid_extrusion_pipeline::GridExtrusionPipeline;
use crate::pipeline::grid_scalar_pipeline::GridScalarPipeline;
use crate::pipeline::halo_pipeline::{HaloPipeline, HaloRenderPass};
use crate::pipeline::heatmap_colormap_pipeline::HeatmapColormapPipeline;
use crate::pipeline::heatmap_pipeline::HeatmapPipeline;
use crate::pipeline::hillshade_pipeline::HillshadePipeline;
use crate::pipeline::image_overlay_pipeline::ImageOverlayPipeline;
use crate::pipeline::line_pattern_pipeline::LinePatternPipeline;
use crate::pipeline::line_pipeline::LinePipeline;
use crate::pipeline::model_pipeline::{
    MaterialFlags, MaterialUniform, ModelPipeline, ModelTransformUniform,
};
use crate::pipeline::precipitation_pipeline::{
    generate_particle_indices, generate_particle_vertices, PrecipitationPipeline,
    PrecipitationUniform, MAX_PARTICLES,
};
use crate::pipeline::raster_particle_pipeline::{
    generate_initial_positions, RasterParticlePipeline, RasterParticleUniform, TRAIL_TEXTURE_SIZE,
};
use crate::pipeline::sky_pipeline::{SkyPipeline, SkyUniform};
use crate::pipeline::symbol_icon_pipeline::SymbolIconPipeline;
use crate::pipeline::symbol_pipeline::SymbolPipeline;
use crate::pipeline::terrain_data_pipeline::TerrainDataPipeline;
use crate::pipeline::terrain_pipeline::TerrainPipeline;
use crate::pipeline::tile_pipeline::TilePipeline;
use crate::pipeline::uniforms::ViewProjUniform;
use crate::pipeline::vector_pipeline::VectorPipeline;
use crate::symbol_icons::{SymbolIconProvider, SymbolIconTexture};
use glam::{DVec3, Mat3, Mat4};
use rustial_engine as rustial_math;
use rustial_engine::TileId;
use rustial_engine::{
    materialize_terrain_mesh, AlphaMode, CameraProjection, DecodedImage, HaloInstance,
    HaloInstanceSet, LayerId, MapMarkerInstance, MapMarkerInstanceSet, MapState, MarkerAlignment,
    MarkerGlyph, MarkerSizeMode, ModelAsset, ModelGeometryId, ModelImage, ModelImageId,
    ModelMaterialId, ModelPrimitive, OverlayDepthPolicy, PbrMaterial, PreparedModelDraw,
    TerrainMeshData, TileData, VectorMeshData, VectorRenderMode, VisibleTile, VisualizationOverlay,
};
use std::collections::hash_map::DefaultHasher;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TerrainTileUniform {
    geo_bounds: [f32; 4],
    scene_origin: [f32; 4],
    elev_params: [f32; 4],
    elev_region: [f32; 4],
    /// Tile colour rect inside its atlas page as `(u_min, v_min, u_max, v_max)`.
    ///
    /// The shared terrain grid only carries tile-local `[0, 1]` UVs, so the
    /// textured passes remap through this rect in the fragment shader. It
    /// composes the parent-fallback texture region with the atlas slot inset
    /// (both affine), see [`WgpuMapRenderer::terrain_atlas_uv_rect`].
    atlas_uv_rect: [f32; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SymbolIconTextureKey {
    data_ptr: usize,
    width: u32,
    height: u32,
    sdf: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SymbolIconBatchCacheKey {
    symbols_fingerprint: u64,
    origin: SceneOriginKey,
    provider_revision: u64,
}

impl SymbolIconBatchCacheKey {
    fn new(
        symbols: &[rustial_engine::symbols::PlacedSymbol],
        camera_origin: DVec3,
        provider_revision: u64,
    ) -> Self {
        let mut hasher = DefaultHasher::new();
        hash_placed_symbols(symbols, &mut hasher);
        Self {
            symbols_fingerprint: hasher.finish(),
            origin: exact_scene_origin_key(camera_origin),
            provider_revision,
        }
    }
}

fn symbols_for_occlusion(
    symbols: &[rustial_engine::symbols::PlacedSymbol],
) -> Vec<rustial_engine::symbols::PlacedSymbol> {
    symbols
        .iter()
        .filter(|symbol| symbol.visible && symbol.opacity > 0.0 && symbol.occluded_opacity > 0.0)
        .cloned()
        .map(|mut symbol| {
            symbol.opacity *= symbol.occluded_opacity;
            symbol.halo_color[3] *= symbol.occluded_opacity;
            symbol
        })
        .collect()
}

struct SharedTerrainGridMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

struct CachedSymbolIconBatch {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    texture: Arc<CachedSymbolIconTexture>,
}

struct CachedSymbolIconTexture {
    _texture: wgpu::Texture,
    _texture_view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
}

struct CachedHeightTexture {
    generation: u64,
    view: wgpu::TextureView,
}

/// Cached per-tile drape texture and bind group for terrain compositing.
struct CachedDrapeTile {
    /// Off-screen Rgba8 texture holding rendered drapeable layers.
    _texture: wgpu::Texture,
    /// View into the drape texture.
    view: wgpu::TextureView,
    /// Bind group for the drape-terrain pipeline (group 3: texture + sampler).
    bind_group: wgpu::BindGroup,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GridScalarUniform {
    origin_counts: [f32; 4],
    grid_params: [f32; 4],
    scene_origin: [f32; 4],
    value_params: [f32; 4],
    base_altitude: [f32; 4],
}

struct SharedColumnMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

struct CachedGridScalarOverlay {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    vertex_count: usize,
    _uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    _scalar_texture: wgpu::Texture,
    _ramp_texture: wgpu::Texture,
    generation: u64,
    value_generation: u64,
    ramp_fingerprint: u64,
    grid_fingerprint: u64,
    terrain_fingerprint: u64,
    projection: rustial_engine::CameraProjection,
    origin_key: SceneOriginKey,
}

struct CachedGridExtrusionOverlay {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    vertex_count: usize,
    generation: u64,
    value_generation: u64,
    origin_key: SceneOriginKey,
    grid_fingerprint: u64,
    params_fingerprint: u64,
    ramp_fingerprint: u64,
    terrain_fingerprint: u64,
}

struct CachedColumnOverlay {
    instance_buffer: wgpu::Buffer,
    instance_count: u32,
    generation: u64,
    origin_key: SceneOriginKey,
    columns_fingerprint: u64,
    ramp_fingerprint: u64,
    instance_data: Vec<ColumnInstanceData>,
}

struct CachedPointCloudOverlay {
    instance_buffer: wgpu::Buffer,
    instance_count: u32,
    generation: u64,
    origin_key: SceneOriginKey,
    points_fingerprint: u64,
    ramp_fingerprint: u64,
    instance_data: Vec<ColumnInstanceData>,
}

/// Render shape used for one mobile agent. Multiple [`rustial_engine::AgentKind`]
/// values share a shape, keeping the per-frame ECS-equivalent bucket count
/// fixed at 3 regardless of how many distinct kinds are in play -- the same
/// grouping the Bevy backend uses in `agent_sync::RenderShapeBucket`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum AgentShape {
    Vehicle,
    Pedestrian,
    Cyclist,
}

impl AgentShape {
    const ALL: [AgentShape; 3] = [
        AgentShape::Vehicle,
        AgentShape::Pedestrian,
        AgentShape::Cyclist,
    ];

    fn of(kind: rustial_engine::AgentKind) -> Self {
        use rustial_engine::AgentKind;
        match kind {
            AgentKind::Car | AgentKind::Truck | AgentKind::Train | AgentKind::Custom => {
                AgentShape::Vehicle
            }
            AgentKind::Pedestrian => AgentShape::Pedestrian,
            AgentKind::Cyclist => AgentShape::Cyclist,
        }
    }
}

struct AgentShapeMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

struct SharedAgentMeshes {
    vehicle: AgentShapeMesh,
    pedestrian: AgentShapeMesh,
    cyclist: AgentShapeMesh,
}

impl SharedAgentMeshes {
    fn mesh(&self, shape: AgentShape) -> &AgentShapeMesh {
        match shape {
            AgentShape::Vehicle => &self.vehicle,
            AgentShape::Pedestrian => &self.pedestrian,
            AgentShape::Cyclist => &self.cyclist,
        }
    }
}

/// One shape bucket's worth of agent instances within a layer.
///
/// `instance_data` is retained (not just uploaded) so an origin shift can
/// be applied as a cheap in-place translate instead of a full re-project.
struct CachedAgentBucket {
    instance_buffer: wgpu::Buffer,
    instance_capacity: u32,
    instance_count: u32,
    instance_data: Vec<AgentInstanceData>,
}

struct CachedAgentLayer {
    buckets: std::collections::HashMap<AgentShape, CachedAgentBucket>,
    generation: u64,
    /// Scene origin as of the last full rebuild or translate. Kept as a
    /// `DVec3` (not a quantized key) so a pure camera-target shift can be
    /// applied as a cheap in-place delta instead of a full re-project --
    /// the dominant cost at one-million-agent scale.
    last_origin: DVec3,
}

/// Re-baking a one-million-agent buffer on every floating-origin shift
/// would defeat the point of having an origin shift at all. Below this
/// threshold the existing camera-relative coordinates stay numerically
/// fine, so cheap per-instance translation is skipped entirely; matches
/// the Bevy backend's `agent_sync::ORIGIN_SHIFT_THRESHOLD_METERS`.
const AGENT_ORIGIN_SHIFT_THRESHOLD_METERS: f64 = 2_000.0;

struct SharedHaloMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

#[derive(Default)]
struct HaloInstanceBuckets {
    depth_test: Vec<HaloInstanceData>,
    depth_bias: Vec<HaloInstanceData>,
    always_on_top: Vec<HaloInstanceData>,
}

impl HaloInstanceBuckets {
    fn instances_mut(&mut self, pass: HaloRenderPass) -> &mut Vec<HaloInstanceData> {
        match pass {
            HaloRenderPass::DepthTest => &mut self.depth_test,
            HaloRenderPass::DepthBias => &mut self.depth_bias,
            HaloRenderPass::AlwaysOnTop => &mut self.always_on_top,
        }
    }
}

struct CachedHaloBucket {
    instance_buffer: wgpu::Buffer,
    instance_count: u32,
}

struct CachedConstructionGrid {
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    depth: OverlayDepthPolicy,
}

struct CachedHaloOverlay {
    depth_test: Option<CachedHaloBucket>,
    depth_bias: Option<CachedHaloBucket>,
    always_on_top: Option<CachedHaloBucket>,
    generation: u64,
    origin_key: SceneOriginKey,
    halos_fingerprint: u64,
    camera_fingerprint: u64,
    terrain_fingerprint: u64,
}

impl CachedHaloOverlay {
    fn bucket(&self, pass: HaloRenderPass) -> Option<&CachedHaloBucket> {
        match pass {
            HaloRenderPass::DepthTest => self.depth_test.as_ref(),
            HaloRenderPass::DepthBias => self.depth_bias.as_ref(),
            HaloRenderPass::AlwaysOnTop => self.always_on_top.as_ref(),
        }
    }
}

struct CachedMarkerGeometry {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

struct CachedMarkerOverlay {
    depth_test_opaque: Option<CachedMarkerGeometry>,
    depth_test_blend: Option<CachedMarkerGeometry>,
    depth_bias_opaque: Option<CachedMarkerGeometry>,
    depth_bias_blend: Option<CachedMarkerGeometry>,
    always_on_top: Option<CachedMarkerGeometry>,
    generation: u64,
    origin_key: SceneOriginKey,
    markers_fingerprint: u64,
    camera_fingerprint: u64,
    terrain_fingerprint: u64,
}

impl CachedMarkerOverlay {
    fn geometry(&self, pass: MarkerRenderPass) -> Option<&CachedMarkerGeometry> {
        match pass {
            MarkerRenderPass::DepthTestOpaque => self.depth_test_opaque.as_ref(),
            MarkerRenderPass::DepthTestBlend => self.depth_test_blend.as_ref(),
            MarkerRenderPass::DepthBiasOpaque => self.depth_bias_opaque.as_ref(),
            MarkerRenderPass::DepthBiasBlend => self.depth_bias_blend.as_ref(),
            MarkerRenderPass::AlwaysOnTop => self.always_on_top.as_ref(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MarkerRenderPass {
    DepthTestOpaque,
    DepthTestBlend,
    DepthBiasOpaque,
    DepthBiasBlend,
    AlwaysOnTop,
}

/// Per-frame visualization cache activity recorded during the last render.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VisualizationPerfStats {
    /// Number of grid-scalar overlay cache rebuilds.
    pub grid_scalar_rebuilds: u32,
    /// Number of grid-scalar value-texture updates.
    pub grid_scalar_value_updates: u32,
    /// Number of grid-extrusion overlay rebuilds.
    pub grid_extrusion_rebuilds: u32,
    /// Number of grid-extrusion vertex-buffer updates.
    pub grid_extrusion_value_updates: u32,
    /// Number of column overlay rebuilds.
    pub column_rebuilds: u32,
    /// Number of partial column buffer writes.
    pub column_partial_writes: u32,
    /// Number of changed contiguous column ranges written this frame.
    pub column_partial_write_ranges: u32,
    /// Number of point-cloud overlay rebuilds.
    pub point_cloud_rebuilds: u32,
    /// Number of point-cloud partial retained writes.
    pub point_cloud_partial_writes: u32,
    /// Number of changed contiguous point-cloud ranges written this frame.
    pub point_cloud_partial_write_ranges: u32,
    /// Number of marker overlay cache rebuilds.
    pub marker_rebuilds: u32,
    /// Number of halo overlay cache rebuilds.
    pub halo_rebuilds: u32,
}

/// Snapshot of model GPU-cache usage and eviction activity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModelCacheDiagnostics {
    /// Total estimated GPU bytes held by cached model geometry buffers.
    pub geometry_bytes: usize,
    /// Total estimated GPU bytes held by cached model material resources.
    pub material_bytes: usize,
    /// Total estimated GPU bytes held by cached model images.
    pub image_bytes: usize,
    /// Maximum allowed geometry cache bytes before LRU eviction.
    pub geometry_budget_bytes: usize,
    /// Maximum allowed material cache bytes before LRU eviction.
    pub material_budget_bytes: usize,
    /// Maximum allowed image cache bytes before LRU eviction.
    pub image_budget_bytes: usize,
    /// Number of geometry cache entries currently retained.
    pub geometry_entries: usize,
    /// Number of material cache entries currently retained.
    pub material_entries: usize,
    /// Number of image cache entries currently retained.
    pub image_entries: usize,
    /// Number of geometry entries evicted during the most recent frame.
    pub geometry_evictions_last_frame: u32,
    /// Number of material entries evicted during the most recent frame.
    pub material_evictions_last_frame: u32,
    /// Number of image entries evicted during the most recent frame.
    pub image_evictions_last_frame: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MarkerVertex {
    position: [f32; 3],
    local: [f32; 2],
    color: [f32; 4],
    glyph: f32,
}

const MARKER_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 4] = [
    wgpu::VertexAttribute {
        offset: 0,
        shader_location: 0,
        format: wgpu::VertexFormat::Float32x3,
    },
    wgpu::VertexAttribute {
        offset: 12,
        shader_location: 1,
        format: wgpu::VertexFormat::Float32x2,
    },
    wgpu::VertexAttribute {
        offset: 20,
        shader_location: 2,
        format: wgpu::VertexFormat::Float32x4,
    },
    wgpu::VertexAttribute {
        offset: 36,
        shader_location: 3,
        format: wgpu::VertexFormat::Float32,
    },
];

impl MarkerVertex {
    fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<MarkerVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &MARKER_VERTEX_ATTRIBUTES,
        }
    }
}

#[derive(Default)]
struct MarkerGeometry {
    vertices: Vec<MarkerVertex>,
    indices: Vec<u32>,
}

#[derive(Default)]
struct MarkerGeometrySet {
    depth_test_opaque: MarkerGeometry,
    depth_test_blend: MarkerGeometry,
    depth_bias_opaque: MarkerGeometry,
    depth_bias_blend: MarkerGeometry,
    always_on_top: MarkerGeometry,
}

impl MarkerGeometrySet {
    fn geometry_mut(&mut self, pass: MarkerRenderPass) -> &mut MarkerGeometry {
        match pass {
            MarkerRenderPass::DepthTestOpaque => &mut self.depth_test_opaque,
            MarkerRenderPass::DepthTestBlend => &mut self.depth_test_blend,
            MarkerRenderPass::DepthBiasOpaque => &mut self.depth_bias_opaque,
            MarkerRenderPass::DepthBiasBlend => &mut self.depth_bias_blend,
            MarkerRenderPass::AlwaysOnTop => &mut self.always_on_top,
        }
    }
}

struct MarkerBuildItem {
    anchor: DVec3,
    right: DVec3,
    up: DVec3,
    half_width: f64,
    half_height: f64,
    color: [f32; 4],
    glyph: f32,
    pass: MarkerRenderPass,
    distance_sq: f64,
}

struct MarkerPipeline {
    depth_test_opaque: wgpu::RenderPipeline,
    depth_test_blend: wgpu::RenderPipeline,
    depth_bias_opaque: wgpu::RenderPipeline,
    depth_bias_blend: wgpu::RenderPipeline,
    always_on_top: wgpu::RenderPipeline,
    uniform_bind_group_layout: wgpu::BindGroupLayout,
}

impl MarkerPipeline {
    fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("marker_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/marker.wgsl").into()),
        });
        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("marker_uniform_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<ViewProjUniform>() as u64,
                        ),
                    },
                    count: None,
                }],
            });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("marker_pipeline_layout"),
            bind_group_layouts: &[Some(&uniform_bind_group_layout)],
            immediate_size: 0,
        });
        let depth_test_opaque = create_marker_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "marker_depth_test_opaque_pipeline",
            wgpu::CompareFunction::LessEqual,
            wgpu::DepthBiasState::default(),
            true,
            None,
        );
        let depth_test_blend = create_marker_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "marker_depth_test_blend_pipeline",
            wgpu::CompareFunction::LessEqual,
            wgpu::DepthBiasState::default(),
            false,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );
        let depth_bias_opaque = create_marker_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "marker_depth_bias_opaque_pipeline",
            wgpu::CompareFunction::LessEqual,
            wgpu::DepthBiasState {
                constant: -1_000,
                slope_scale: 0.0,
                clamp: 0.0,
            },
            true,
            None,
        );
        let depth_bias_blend = create_marker_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "marker_depth_bias_blend_pipeline",
            wgpu::CompareFunction::LessEqual,
            wgpu::DepthBiasState {
                constant: -1_000,
                slope_scale: 0.0,
                clamp: 0.0,
            },
            false,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );
        let always_on_top = create_marker_pipeline(
            device,
            surface_format,
            &shader,
            &pipeline_layout,
            "marker_always_on_top_pipeline",
            wgpu::CompareFunction::Always,
            wgpu::DepthBiasState::default(),
            false,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );
        Self {
            depth_test_opaque,
            depth_test_blend,
            depth_bias_opaque,
            depth_bias_blend,
            always_on_top,
            uniform_bind_group_layout,
        }
    }

    fn pipeline(&self, pass: MarkerRenderPass) -> &wgpu::RenderPipeline {
        match pass {
            MarkerRenderPass::DepthTestOpaque => &self.depth_test_opaque,
            MarkerRenderPass::DepthTestBlend => &self.depth_test_blend,
            MarkerRenderPass::DepthBiasOpaque => &self.depth_bias_opaque,
            MarkerRenderPass::DepthBiasBlend => &self.depth_bias_blend,
            MarkerRenderPass::AlwaysOnTop => &self.always_on_top,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn create_marker_pipeline(
    device: &wgpu::Device,
    surface_format: wgpu::TextureFormat,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    label: &'static str,
    depth_compare: wgpu::CompareFunction,
    depth_bias: wgpu::DepthBiasState,
    depth_write_enabled: bool,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(MarkerVertex::layout())],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: surface_format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::gpu::depth::DEPTH_FORMAT,
            depth_write_enabled: Some(depth_write_enabled),
            depth_compare: Some(depth_compare),
            stencil: wgpu::StencilState::default(),
            bias: depth_bias,
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// Cached per-tile terrain uniform buffer + bind group.
///
/// Matches MapLibre's approach of retaining per-tile GPU state across
/// frames and only recreating when the tile's data or the camera origin
/// changes.  This avoids allocating a fresh `wgpu::Buffer` and
/// `wgpu::BindGroup` for every terrain tile on every frame.
struct CachedTerrainTileBind {
    _uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// Quantised scene origin used when this entry was created.
    origin_key: SceneOriginKey,
    /// Elevation data generation when this entry was created.
    generation: u64,
    /// Atlas rect baked into the uniform. Atlas slots move on eviction and
    /// the colour source changes when a parent fallback is replaced by the
    /// real tile, so a changed rect must rebuild the entry.
    atlas_uv_rect: [f32; 4],
}

/// Cache key for per-tile terrain uniform/bind-group entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TerrainTileBindKey {
    tile: TileId,
    /// Which pipeline family created this entry.
    pipeline: TerrainPipelineKind,
}

/// Frame-wide inputs shared by every per-tile terrain bind-group refresh.
#[derive(Clone, Copy)]
struct TerrainTileBindContext<'a> {
    state: &'a MapState,
    /// Camera-relative origin the tile uniforms are expressed against.
    scene_origin: DVec3,
    /// Used to resolve parent-fallback colour tiles for the atlas UV rect.
    visible_tiles: &'a [VisibleTile],
}

/// Distinguish terrain vs terrain-data vs hillshade pipeline bind groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum TerrainPipelineKind {
    Terrain,
    TerrainData,
    Hillshade,
}

/// Dirty-tracking state for the terrain-data interaction pass.
///
/// Mirrors MapLibre's `terrainFacilitator` pattern: the depth/coordinate
/// framebuffers are only redrawn when the VP matrix or the visible terrain
/// set has changed, rather than unconditionally every frame.
struct TerrainDataDirtyState {
    /// Whether an explicit dirty flag has been set (e.g. after resize).
    dirty: bool,
    /// Last VP matrix (f32, column-major) that was rendered into the
    /// terrain-data buffers.
    last_vp: [f32; 16],
    /// Tile set fingerprint (sorted tile IDs + generations).
    last_terrain_fingerprint: u64,
}

impl Default for TerrainDataDirtyState {
    fn default() -> Self {
        Self {
            dirty: true,
            last_vp: [0.0; 16],
            last_terrain_fingerprint: 0,
        }
    }
}

impl TerrainDataDirtyState {
    /// Check whether the terrain-data pass needs to be redrawn.
    fn needs_update(&self, vp: &glam::DMat4, terrain_meshes: &[TerrainMeshData]) -> bool {
        if self.dirty {
            return true;
        }
        let vp_f32 = vp.to_cols_array().map(|v| v as f32);
        if vp_f32 != self.last_vp {
            return true;
        }
        let fp = Self::terrain_fingerprint(terrain_meshes);
        fp != self.last_terrain_fingerprint
    }

    /// Record that the terrain-data pass was just rendered with these inputs.
    fn mark_clean(&mut self, vp: &glam::DMat4, terrain_meshes: &[TerrainMeshData]) {
        self.dirty = false;
        self.last_vp = vp.to_cols_array().map(|v| v as f32);
        self.last_terrain_fingerprint = Self::terrain_fingerprint(terrain_meshes);
    }

    fn terrain_fingerprint(terrain_meshes: &[TerrainMeshData]) -> u64 {
        let mut h: u64 = terrain_meshes.len() as u64;
        for mesh in terrain_meshes {
            h = h
                .wrapping_mul(31)
                .wrapping_add(mesh.tile.zoom as u64)
                .wrapping_mul(31)
                .wrapping_add(mesh.tile.x as u64)
                .wrapping_mul(31)
                .wrapping_add(mesh.tile.y as u64)
                .wrapping_mul(31)
                .wrapping_add(mesh.generation);
        }
        h
    }
}

/// Exact scene-origin identity used by cache entries that bake
/// camera-relative geometry or uniforms. Float drift is represented by
/// separate DVec3 values, so cache reuse requires the exact f64 bits.
type SceneOriginKey = [u64; 3];

fn exact_scene_origin_key(origin: DVec3) -> SceneOriginKey {
    [origin.x.to_bits(), origin.y.to_bits(), origin.z.to_bits()]
}

#[allow(clippy::single_range_in_vec_init)]
fn diff_column_instance_ranges(
    old: &[ColumnInstanceData],
    new: &[ColumnInstanceData],
) -> Vec<std::ops::Range<usize>> {
    if old.len() != new.len() {
        return if new.is_empty() {
            Vec::new()
        } else {
            vec![(0..new.len())]
        };
    }

    let mut ranges = Vec::new();
    let mut current_start: Option<usize> = None;

    for (index, (old_item, new_item)) in old.iter().zip(new.iter()).enumerate() {
        if old_item != new_item {
            if current_start.is_none() {
                current_start = Some(index);
            }
        } else if let Some(start) = current_start.take() {
            ranges.push(start..index);
        }
    }

    if let Some(start) = current_start {
        ranges.push(start..new.len());
    }

    ranges
}

/// Cache key for tile batch buffers.  When the visible tile set and camera
/// origin haven't changed, the GPU buffers from the previous frame are
/// reused instead of being rebuilt.
#[derive(Debug, Clone, PartialEq)]
struct TileBatchCacheKey {
    /// Ordered list of (target, actual, fade_opacity_bits) tuples.
    ///
    /// `fade_opacity` is part of the key because tile vertex opacity is
    /// baked into the cached tile batch geometry.  Omitting it would allow
    /// a retained batch to freeze an in-progress fade transition until some
    /// unrelated input invalidated the cache.
    tiles: Vec<(TileId, TileId, u32)>,
    /// Exact f64 origin bits used to build camera-relative geometry.
    origin: SceneOriginKey,
    /// Active projection.
    projection: rustial_engine::CameraProjection,
}

impl TileBatchCacheKey {
    fn new(
        visible_tiles: &[VisibleTile],
        camera_origin: DVec3,
        projection: rustial_engine::CameraProjection,
    ) -> Self {
        let tiles: Vec<(TileId, TileId, u32)> = visible_tiles
            .iter()
            .map(|vt| (vt.target, vt.actual, vt.fade_opacity.to_bits()))
            .collect();
        let origin = exact_scene_origin_key(camera_origin);
        Self {
            tiles,
            origin,
            projection,
        }
    }
}

/// Cache identity for vector GPU batches.
#[derive(Debug, Clone, PartialEq, Eq)]
struct VectorBatchCacheKey {
    layers: Vec<u64>,
    /// Exact f64 origin bits used to build camera-relative geometry.
    origin: SceneOriginKey,
}

impl VectorBatchCacheKey {
    fn new(layers: Vec<u64>, camera_origin: DVec3) -> Self {
        let origin = exact_scene_origin_key(camera_origin);
        Self { layers, origin }
    }
}

fn vector_mesh_fingerprint(mesh: &VectorMeshData, content_fingerprint: u64) -> u64 {
    let mut hasher = DefaultHasher::new();
    // Keep mesh metadata stable but fold the live content fingerprint into
    // the final cache identity so externally mutated mesh payloads cannot
    // silently reuse an earlier GPU batch.
    mesh.layer_name.hash(&mut hasher);
    mesh.data_generation.hash(&mut hasher);
    mesh.batch_index.hash(&mut hasher);
    content_fingerprint.hash(&mut hasher);
    hasher.finish()
}

fn hash_f32_slice(values: &[f32], hasher: &mut DefaultHasher) {
    values.len().hash(hasher);
    for value in values {
        value.to_bits().hash(hasher);
    }
}

fn hash_f64_vec3_slice(values: &[[f64; 3]], hasher: &mut DefaultHasher) {
    values.len().hash(hasher);
    for item in values {
        for value in item {
            value.to_bits().hash(hasher);
        }
    }
}

/// Cache key for symbol glyph-atlas uploads.  Only glyph dependencies are
/// tracked here so we can reuse the atlas across frames when symbol geometry
/// changes but requested glyphs do not.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SymbolAtlasCacheKey {
    glyphs: Vec<(String, char)>,
    /// Revision of the active glyph provider when this atlas key was built.
    ///
    /// This prevents atlas reuse across provider swaps that may change glyph
    /// metrics/bitmaps for the same (font, codepoint) set.
    provider_revision: SymbolProviderRevision,
}

impl SymbolAtlasCacheKey {
    fn new(
        symbols: &[rustial_engine::symbols::PlacedSymbol],
        provider_revision: SymbolProviderRevision,
    ) -> Self {
        let mut glyphs = BTreeSet::new();
        for symbol in symbols {
            if !symbol.visible || symbol.opacity <= 0.0 {
                continue;
            }
            let Some(text) = symbol.text.as_deref() else {
                continue;
            };
            if text.is_empty() {
                continue;
            }
            for codepoint in text.chars() {
                glyphs.insert((symbol.font_stack.clone(), codepoint));
            }
        }
        Self {
            glyphs: glyphs.into_iter().collect(),
            provider_revision,
        }
    }

    fn fingerprint(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.glyphs.hash(&mut hasher);
        self.provider_revision.hash(&mut hasher);
        hasher.finish()
    }
}

/// Cache key for symbol vertex/index batches.  Includes full symbol-layout
/// inputs plus camera-relative inputs so symbol GPU buffers are reused only
/// when their final geometry would be identical.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SymbolBatchCacheKey {
    symbols_fingerprint: u64,
    atlas_fingerprint: u64,
    origin: SceneOriginKey,
    projection: rustial_engine::CameraProjection,
    provider_revision: SymbolProviderRevision,
}

impl SymbolBatchCacheKey {
    fn new(
        symbols: &[rustial_engine::symbols::PlacedSymbol],
        camera_origin: DVec3,
        projection: rustial_engine::CameraProjection,
        atlas_fingerprint: u64,
        provider_revision: SymbolProviderRevision,
    ) -> Self {
        let mut hasher = DefaultHasher::new();
        hash_placed_symbols(symbols, &mut hasher);
        let symbols_fingerprint = hasher.finish();
        let origin = exact_scene_origin_key(camera_origin);
        Self {
            symbols_fingerprint,
            atlas_fingerprint,
            origin,
            projection,
            provider_revision,
        }
    }
}

/// Monotonic revision for the renderer's active glyph provider.
///
/// The revision is folded into symbol atlas/batch cache keys so provider swaps
/// cannot reuse stale glyph textures or geometry even when symbol text is
/// unchanged.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
struct SymbolProviderRevision(u64);

fn hash_placed_symbols(
    symbols: &[rustial_engine::symbols::PlacedSymbol],
    hasher: &mut DefaultHasher,
) {
    symbols.len().hash(hasher);
    for symbol in symbols {
        symbol.id.hash(hasher);
        symbol.layer_id.hash(hasher);
        symbol.source_id.hash(hasher);
        symbol.source_layer.hash(hasher);
        symbol.source_tile.hash(hasher);
        symbol.feature_id.hash(hasher);
        symbol.feature_index.hash(hasher);
        symbol_placement_tag(symbol.placement).hash(hasher);
        symbol.anchor.lat.to_bits().hash(hasher);
        symbol.anchor.lon.to_bits().hash(hasher);
        symbol.anchor.alt.to_bits().hash(hasher);
        hash_f64_vec3_slice(&[symbol.world_anchor], hasher);
        symbol.text.hash(hasher);
        symbol.icon_image.hash(hasher);
        symbol.font_stack.hash(hasher);
        symbol.cross_tile_id.hash(hasher);
        symbol.rotation_rad.to_bits().hash(hasher);
        hash_f64_vec2_slice(&[symbol.collision_box.min], hasher);
        hash_f64_vec2_slice(&[symbol.collision_box.max], hasher);
        symbol_anchor_tag(symbol.anchor_mode).hash(hasher);
        symbol_writing_mode_tag(symbol.writing_mode).hash(hasher);
        hash_f32_slice(&symbol.offset_px, hasher);
        symbol.radial_offset.map(f32::to_bits).hash(hasher);
        symbol.text_max_width.map(f32::to_bits).hash(hasher);
        symbol.text_line_height.map(f32::to_bits).hash(hasher);
        symbol.text_letter_spacing.map(f32::to_bits).hash(hasher);
        symbol_icon_text_fit_tag(symbol.icon_text_fit).hash(hasher);
        hash_f32_slice(&symbol.icon_text_fit_padding, hasher);
        symbol.size_px.to_bits().hash(hasher);
        hash_f32_slice(&symbol.fill_color, hasher);
        hash_f32_slice(&symbol.halo_color, hasher);
        symbol.opacity.to_bits().hash(hasher);
        symbol.occluded_opacity.to_bits().hash(hasher);
        symbol.visible.hash(hasher);
    }
}

fn hash_f64_vec2_slice(values: &[[f64; 2]], hasher: &mut DefaultHasher) {
    values.len().hash(hasher);
    for item in values {
        for value in item {
            value.to_bits().hash(hasher);
        }
    }
}

fn symbol_placement_tag(mode: rustial_engine::symbols::SymbolPlacement) -> u8 {
    match mode {
        rustial_engine::symbols::SymbolPlacement::Point => 0,
        rustial_engine::symbols::SymbolPlacement::Line => 1,
    }
}

fn symbol_anchor_tag(anchor: rustial_engine::symbols::SymbolAnchor) -> u8 {
    match anchor {
        rustial_engine::symbols::SymbolAnchor::Center => 0,
        rustial_engine::symbols::SymbolAnchor::Top => 1,
        rustial_engine::symbols::SymbolAnchor::Bottom => 2,
        rustial_engine::symbols::SymbolAnchor::Left => 3,
        rustial_engine::symbols::SymbolAnchor::Right => 4,
        rustial_engine::symbols::SymbolAnchor::TopLeft => 5,
        rustial_engine::symbols::SymbolAnchor::TopRight => 6,
        rustial_engine::symbols::SymbolAnchor::BottomLeft => 7,
        rustial_engine::symbols::SymbolAnchor::BottomRight => 8,
    }
}

fn symbol_writing_mode_tag(mode: rustial_engine::symbols::SymbolWritingMode) -> u8 {
    match mode {
        rustial_engine::symbols::SymbolWritingMode::Horizontal => 0,
        rustial_engine::symbols::SymbolWritingMode::Vertical => 1,
    }
}

fn symbol_icon_text_fit_tag(mode: rustial_engine::symbols::SymbolIconTextFit) -> u8 {
    match mode {
        rustial_engine::symbols::SymbolIconTextFit::None => 0,
        rustial_engine::symbols::SymbolIconTextFit::Width => 1,
        rustial_engine::symbols::SymbolIconTextFit::Height => 2,
        rustial_engine::symbols::SymbolIconTextFit::Both => 3,
    }
}

// ---------------------------------------------------------------------------
// RenderParams
// ---------------------------------------------------------------------------

/// All inputs needed for a full render frame.
///
/// Aggregated into a single struct to keep [`WgpuMapRenderer::render_full`]'s
/// signature manageable.  Lifetimes are tied to the caller's frame data.
pub struct RenderParams<'a> {
    /// Engine map state (camera, layers, terrain manager).
    pub state: &'a MapState,
    /// WGPU device for buffer/texture/bind-group creation.
    pub device: &'a wgpu::Device,
    /// WGPU queue for `write_buffer` / `write_texture` / `submit`.
    pub queue: &'a wgpu::Queue,
    /// Colour attachment view (the surface texture for this frame).
    pub color_view: &'a wgpu::TextureView,
    /// Visible tile set for this frame (from engine's tile manager).
    pub visible_tiles: &'a [VisibleTile],
    /// Tessellated vector meshes to render (one per visible vector layer).
    pub vector_meshes: &'a [VectorMeshData],
    /// Background / clear colour `[r, g, b, a]` in linear sRGB.
    ///
    /// Also used as the fog horizon colour.  Defaults to white if not set.
    pub clear_color: [f32; 4],
}

// ---------------------------------------------------------------------------
// WgpuMapRenderer
// ---------------------------------------------------------------------------

/// The WGPU-based map renderer.
///
/// Owns all persistent GPU resources (pipelines, uniform buffer, atlas,
/// sampler, depth texture) and provides [`render`](Self::render) /
/// [`render_full`](Self::render_full) to draw one frame.
///
/// See the module-level documentation for the full resource
/// layout and frame lifecycle.
///
/// ## Construction
///
/// ```ignore
/// let renderer = WgpuMapRenderer::new(&device, &queue, surface_format, width, height);
/// ```
///
/// ## Resize
///
/// Call [`resize`](Self::resize) whenever the surface dimensions change.
/// This recreates the depth texture.  Passing `width=0` or `height=0` is
/// clamped to 1x1 to avoid WGPU validation errors.
///
/// ## GPU batching
///
/// Tile textures are packed into shared 4096x4096 atlas pages
/// ([`TileAtlas`]).  All tiles on the same page are drawn in a single
/// batched draw call, reducing draw calls from N (one per tile) to P
/// (one per atlas page, typically 1-2).  Terrain meshes are batched
/// identically.  Vector layers are one draw call each.  Model mesh
/// GPU buffers are cached by identity fingerprint across frames.
pub struct WgpuMapRenderer {
    // -- Pipelines --------------------------------------------------------
    tile_pipeline: TilePipeline,
    terrain_pipeline: TerrainPipeline,
    terrain_data_pipeline: TerrainDataPipeline,
    hillshade_pipeline: HillshadePipeline,
    grid_scalar_pipeline: GridScalarPipeline,
    grid_extrusion_pipeline: GridExtrusionPipeline,
    column_pipeline: ColumnPipeline,
    agent_pipeline: AgentPipeline,
    vector_pipeline: VectorPipeline,
    fill_pipeline: FillPipeline,
    fill_pattern_pipeline: FillPatternPipeline,
    fill_extrusion_pipeline: FillExtrusionPipeline,
    line_pipeline: LinePipeline,
    line_pattern_pipeline: LinePatternPipeline,
    circle_pipeline: CirclePipeline,
    marker_pipeline: MarkerPipeline,
    halo_pipeline: HaloPipeline,
    construction_grid_pipeline: ConstructionGridPipeline,
    heatmap_pipeline: HeatmapPipeline,
    /// Heatmap colour-mapping pipeline (Pass 2: fullscreen ramp composite).
    heatmap_colormap_pipeline: HeatmapColormapPipeline,
    symbol_pipeline: SymbolPipeline,
    symbol_icon_pipeline: SymbolIconPipeline,
    model_pipeline: ModelPipeline,
    image_overlay_pipeline: ImageOverlayPipeline,
    /// Sky / atmosphere fullscreen pipeline.
    sky_pipeline: SkyPipeline,

    // -- Shared uniform ---------------------------------------------------
    /// A single 64-byte uniform buffer holding the view-projection matrix.
    /// Shared by all four pipelines (each has its own bind group pointing
    /// to this buffer).
    uniform_buffer: wgpu::Buffer,
    /// Tile pipeline's uniform bind group (group 0).
    uniform_bind_group: wgpu::BindGroup,
    /// Terrain pipeline's uniform bind group (group 0).
    terrain_uniform_bind_group: wgpu::BindGroup,
    /// Terrain data pipeline's uniform bind group (group 0).
    terrain_data_uniform_bind_group: wgpu::BindGroup,
    /// Hillshade pipeline's uniform bind group (group 0).
    hillshade_uniform_bind_group: wgpu::BindGroup,
    /// Grid scalar pipeline's uniform bind group (group 0).
    grid_scalar_uniform_bind_group: wgpu::BindGroup,
    /// Grid extrusion pipeline's uniform bind group (group 0).
    grid_extrusion_uniform_bind_group: wgpu::BindGroup,
    /// Column pipeline's uniform bind group (group 0).
    column_uniform_bind_group: wgpu::BindGroup,
    /// Agent pipeline's uniform bind group (group 0).
    agent_uniform_bind_group: wgpu::BindGroup,
    /// Vector pipeline's uniform bind group (group 0).
    vector_uniform_bind_group: wgpu::BindGroup,
    /// Fill-extrusion pipeline's uniform bind group (group 0).
    fill_extrusion_uniform_bind_group: wgpu::BindGroup,
    /// Model pipeline's uniform bind group (group 0).
    model_uniform_bind_group: wgpu::BindGroup,
    /// Line pipeline's uniform bind group (group 0).
    line_uniform_bind_group: wgpu::BindGroup,
    /// Circle pipeline's uniform bind group (group 0).
    circle_uniform_bind_group: wgpu::BindGroup,
    /// Marker pipeline's uniform bind group (group 0).
    marker_uniform_bind_group: wgpu::BindGroup,
    /// Halo pipeline's uniform bind group (group 0).
    halo_uniform_bind_group: wgpu::BindGroup,
    /// Construction grid pipeline's uniform bind group (group 0).
    construction_grid_view_bind_group: wgpu::BindGroup,
    /// Heatmap pipeline's uniform bind group (group 0).
    heatmap_uniform_bind_group: wgpu::BindGroup,
    /// Heatmap colormap pipeline's uniform bind group (group 0).
    heatmap_colormap_uniform_bind_group: wgpu::BindGroup,
    /// Off-screen R16Float accumulation texture for heatmap Pass 1.
    heatmap_accum_texture: wgpu::Texture,
    /// View into the accumulation texture.
    heatmap_accum_view: wgpu::TextureView,
    /// 256×1 Rgba8Unorm colour ramp texture for heatmap Pass 2.
    _heatmap_ramp_texture: wgpu::Texture,
    /// View into the colour ramp texture.
    heatmap_ramp_view: wgpu::TextureView,
    /// Heatmap colormap textures bind group (group 1: heat + ramp + sampler).
    heatmap_colormap_textures_bind_group: wgpu::BindGroup,
    /// Symbol pipeline's uniform bind group (group 0).
    symbol_uniform_bind_group: wgpu::BindGroup,
    /// Image overlay pipeline's uniform bind group (group 0).
    image_overlay_uniform_bind_group: wgpu::BindGroup,
    /// Sky pipeline's dedicated uniform buffer.
    sky_uniform_buffer: wgpu::Buffer,
    /// Sky pipeline's uniform bind group (group 0).
    sky_uniform_bind_group: wgpu::BindGroup,

    // -- Precipitation (rain / snow) resources ----------------------------
    /// Precipitation particle + vignette pipeline.
    precipitation_pipeline: PrecipitationPipeline,
    /// Precipitation uniform buffer.
    precipitation_uniform_buffer: wgpu::Buffer,
    /// Precipitation uniform bind group (group 0).
    precipitation_uniform_bind_group: wgpu::BindGroup,
    /// Static particle vertex buffer (generated once).
    precipitation_vertex_buffer: wgpu::Buffer,
    /// Particle index buffer.
    precipitation_index_buffer: wgpu::Buffer,

    // -- Raster-particle flow-field resources ------------------------------
    /// Raster-particle pipeline set (fade, draw, advect, composite).
    raster_particle_pipeline: RasterParticlePipeline,
    /// Raster-particle uniform buffer.
    raster_particle_uniform_buffer: wgpu::Buffer,
    /// Raster-particle uniform bind group (group 0).
    raster_particle_uniform_bg: wgpu::BindGroup,
    /// Particle position storage buffer (`vec2<f32>` per particle).
    _raster_particle_position_buffer: wgpu::Buffer,
    /// Storage bind group (read-only, group 2 for draw pass).
    raster_particle_storage_ro_bg: wgpu::BindGroup,
    /// Storage bind group (read-write, group 2 for advect pass).
    raster_particle_storage_rw_bg: wgpu::BindGroup,
    /// Velocity texture (Rg32Float, uploaded from FlowField).
    _raster_particle_velocity_texture: wgpu::Texture,
    /// Velocity texture view.
    _raster_particle_velocity_view: wgpu::TextureView,
    /// Velocity texture bind group (group 1 for draw + advect).
    raster_particle_velocity_bg: wgpu::BindGroup,
    /// Trail textures (ping-pong pair, Rgba8Unorm).
    _raster_particle_trail_textures: [wgpu::Texture; 2],
    /// Trail texture views.
    raster_particle_trail_views: [wgpu::TextureView; 2],
    /// Trail texture bind groups (group 1 for fade, one per ping-pong).
    raster_particle_trail_bgs: [wgpu::BindGroup; 2],
    /// Composite trail bind group (group 1, samples current trail).
    raster_particle_composite_bgs: [wgpu::BindGroup; 2],
    /// Linear sampler for velocity + trail textures.
    _raster_particle_sampler: wgpu::Sampler,
    /// Current ping-pong index (0 or 1).
    raster_particle_ping: usize,

    // -- Shadow map resources ---------------------------------------------
    /// Shadow depth pipeline for fill-extrusion casters.
    shadow_fill_extrusion_pipeline: crate::pipeline::shadow_pipeline::ShadowFillExtrusionPipeline,
    /// Shadow depth pipeline for model casters.
    shadow_model_pipeline: crate::pipeline::shadow_pipeline::ShadowModelPipeline,
    /// Per-cascade depth textures (one per cascade, kept alive for GPU).
    _shadow_map_textures: Vec<wgpu::Texture>,
    /// Per-cascade depth texture views.
    shadow_map_views: Vec<wgpu::TextureView>,
    /// Comparison sampler for shadow map sampling (kept alive for GPU).
    _shadow_comparison_sampler: wgpu::Sampler,
    /// Shadow params uniform buffer (2 light matrices + config).
    shadow_params_buffer: wgpu::Buffer,
    /// Shadow depth pass uniform buffer (single light VP per cascade).
    shadow_depth_uniform_buffers: Vec<wgpu::Buffer>,
    /// Shadow depth pass bind groups (group 0 for depth-only pipelines, one per cascade).
    shadow_depth_bind_groups: Vec<wgpu::BindGroup>,
    /// Shadow receiver bind group (group 1/2 for fill-extrusion / model).
    shadow_receiver_bind_group: wgpu::BindGroup,

    // -- Drape (render-to-texture for terrain) ----------------------------
    /// Off-screen pipeline for rendering drapeable layers into per-tile textures.
    drape_pipeline: crate::pipeline::drape_pipeline::DrapePipeline,
    /// Drape-aware terrain pipeline (samples imagery + drape textures).
    drape_terrain_pipeline: crate::pipeline::drape_pipeline::DrapeTerrainPipeline,
    /// Per-tile drape uniform buffer (orthographic projection).
    drape_uniform_buffer: wgpu::Buffer,
    /// Per-tile drape uniform bind group.
    drape_uniform_bind_group: wgpu::BindGroup,
    /// Cached per-tile drape textures, views, and bind groups.
    drape_tile_cache: std::collections::HashMap<TileId, CachedDrapeTile>,
    /// Filtering sampler for drape texture lookups.
    drape_sampler: wgpu::Sampler,

    // -- Shared sampler ---------------------------------------------------
    /// Bilinear, clamp-to-edge sampler shared across all atlas page bind
    /// groups (tile + terrain).
    sampler: wgpu::Sampler,
    /// Filtering sampler for grid scalar ramp textures.
    grid_scalar_ramp_sampler: wgpu::Sampler,
    /// Repeat-mode sampler for fill-pattern textures.
    fill_pattern_sampler: wgpu::Sampler,

    // -- Depth ------------------------------------------------------------
    /// Depth texture view (`Depth32Float`), recreated on [`resize`](Self::resize).
    depth_view: wgpu::TextureView,
    /// Current surface width in pixels (? 1).
    width: u32,
    /// Current surface height in pixels (? 1).
    height: u32,
    /// Renderer-owned terrain depth / coordinate buffers.
    terrain_interaction_buffers: TerrainInteractionBuffers,

    // -- Atlas + page bind groups -----------------------------------------
    /// Tile texture atlas (persists across frames, evicted per-frame).
    tile_atlas: TileAtlas,
    /// Prepared hillshade texture atlas.
    hillshade_atlas: TileAtlas,
    /// Per-atlas-page bind groups for the **tile** pipeline (group 1:
    /// texture view + sampler).  Rebuilt incrementally when new pages are
    /// allocated.
    page_bind_groups: Vec<wgpu::BindGroup>,
    /// Per-atlas-page bind groups for the **terrain** pipeline (group 1).
    page_terrain_bind_groups: Vec<wgpu::BindGroup>,
    /// Per-atlas-page bind groups for the **hillshade** pipeline (group 1).
    page_hillshade_bind_groups: Vec<wgpu::BindGroup>,

    // -- Model asset caches -----------------------------------------------
    /// Shared asset allocations receive stable renderer-local identities.
    model_assets: Vec<ModelAsset>,
    /// Primitive GPU buffers keyed by asset, geometry, and primitive identity.
    model_geometry_cache: std::collections::HashMap<ModelGeometryCacheKey, CachedModelGeometry>,
    /// Material bind groups keyed by asset and material identity.
    model_material_cache: std::collections::HashMap<ModelMaterialCacheKey, CachedModelMaterial>,
    /// Decoded image textures keyed by asset and image identity.
    model_image_cache: std::collections::HashMap<ModelImageCacheKey, CachedModelImage>,
    /// Total estimated GPU bytes retained by the geometry cache.
    model_geometry_cache_bytes: usize,
    /// Total estimated GPU bytes retained by [`Self::model_material_cache`].
    model_material_cache_bytes: usize,
    /// Total estimated GPU bytes retained by the image cache.
    model_image_cache_bytes: usize,
    /// Geometry cache byte budget for LRU eviction.
    model_geometry_cache_budget_bytes: usize,
    /// Material cache byte budget for LRU eviction.
    model_material_cache_budget_bytes: usize,
    /// Image cache byte budget for LRU eviction.
    model_image_cache_budget_bytes: usize,
    /// Frame-local geometry evictions reported by diagnostics.
    model_geometry_evictions_last_frame: u32,
    /// Frame-local material evictions reported by diagnostics.
    model_material_evictions_last_frame: u32,
    /// Frame-local image evictions reported by diagnostics.
    model_image_evictions_last_frame: u32,
    /// Monotonic usage epoch used for cache LRU ordering.
    model_cache_epoch: u64,
    /// Filtering sampler shared across all model material bind groups.
    model_material_sampler: wgpu::Sampler,
    /// 1×1 white RGBA8 texture used as placeholder for missing material textures.
    _model_placeholder_texture: wgpu::Texture,
    /// View into the placeholder texture.
    model_placeholder_texture_view: wgpu::TextureView,
    /// Shared reusable terrain grid meshes keyed by grid resolution.
    shared_terrain_grids: std::collections::HashMap<u16, SharedTerrainGridMesh>,
    /// Cached GPU elevation textures keyed by terrain tile id.
    height_texture_cache: std::collections::HashMap<TileId, CachedHeightTexture>,
    /// Shared unit-box mesh for instanced columns.
    shared_column_mesh: Option<SharedColumnMesh>,
    /// Cached per-layer grid scalar GPU state.
    grid_scalar_overlay_cache: std::collections::HashMap<LayerId, CachedGridScalarOverlay>,
    /// Cached per-layer grid extrusion GPU state.
    grid_extrusion_overlay_cache: std::collections::HashMap<LayerId, CachedGridExtrusionOverlay>,
    /// Cached per-layer instanced column GPU state.
    column_overlay_cache: std::collections::HashMap<LayerId, CachedColumnOverlay>,
    /// Cached per-layer point-cloud GPU state.
    point_cloud_overlay_cache: std::collections::HashMap<LayerId, CachedPointCloudOverlay>,
    /// Shared unit-footprint meshes for instanced mobile agents (vehicle /
    /// pedestrian / cyclist), reused across every agent layer.
    shared_agent_meshes: Option<SharedAgentMeshes>,
    /// Cached per-layer instanced agent GPU state.
    agent_overlay_cache: std::collections::HashMap<LayerId, CachedAgentLayer>,
    /// Shared unit quad mesh for instanced camera-facing halos.
    shared_halo_mesh: Option<SharedHaloMesh>,
    /// Cached per-layer instanced halo GPU state.
    halo_overlay_cache: std::collections::HashMap<LayerId, CachedHaloOverlay>,
    /// Per-layer construction grid uniform buffers, rewritten every frame.
    construction_grid_cache: std::collections::HashMap<LayerId, CachedConstructionGrid>,
    /// Cached per-layer marker overlay GPU state.
    marker_overlay_cache: std::collections::HashMap<LayerId, CachedMarkerOverlay>,

    // -- Batch buffer caches ----------------------------------------------
    /// Cached tile batch GPU buffers from the previous frame.
    cached_tile_batches: Vec<TilePageBatches>,
    /// Cache key for the current tile batch buffers.
    tile_batch_cache_key: Option<TileBatchCacheKey>,
    /// Cached vector batch GPU buffers from the previous frame.
    cached_vector_batches: Vec<Option<VectorBatchEntry>>,
    /// Basic symbol marker batches (`VectorRenderMode::Symbol` meshes).
    cached_symbol_marker_batches: Vec<Option<VectorBatchEntry>>,
    /// Cache key for the current vector batch buffers.
    vector_batch_cache_key: Option<VectorBatchCacheKey>,
    /// Cached fill-extrusion batch GPU buffers from the previous frame.
    cached_fill_extrusion_batches: Vec<Option<FillExtrusionBatchEntry>>,
    /// Cached fill batch GPU buffers from the previous frame.
    cached_fill_batches: Vec<Option<FillBatchEntry>>,
    /// Cached fill-pattern batch GPU buffers from the previous frame.
    cached_fill_pattern_batches: Vec<Option<FillPatternBatchEntry>>,
    /// Cached line batch GPU buffers from the previous frame.
    cached_line_batches: Vec<Option<LineBatchEntry>>,
    /// Cached line-pattern batch GPU buffers from the previous frame.
    cached_line_pattern_batches: Vec<Option<LinePatternBatchEntry>>,
    /// Cached circle batch GPU buffers from the previous frame.
    cached_circle_batches: Vec<Option<CircleBatchEntry>>,
    /// Cached heatmap batch GPU buffers from the previous frame.
    cached_heatmap_batches: Vec<Option<HeatmapBatchEntry>>,
    /// Cached symbol batch GPU buffers from the previous frame.
    cached_symbol_batch: Option<SymbolBatchEntry>,
    /// Always-on-top dim copy used beneath occluded labels.
    cached_occlusion_symbol_batch: Option<SymbolBatchEntry>,
    /// GPU glyph atlas texture and view for the symbol pipeline.
    symbol_atlas_texture: Option<(wgpu::Texture, wgpu::TextureView)>,
    /// Symbol atlas bind group (group 1: texture + sampler).
    symbol_atlas_bind_group: Option<wgpu::BindGroup>,
    /// Cache key for glyph dependencies currently uploaded to the symbol atlas.
    symbol_atlas_cache_key: Option<SymbolAtlasCacheKey>,
    /// Identity of the provider that populated the cached glyph atlas.
    symbol_provider_revision: SymbolProviderRevision,
    /// Cache key for the current symbol vertex/index GPU batch.
    symbol_batch_cache_key: Option<SymbolBatchCacheKey>,
    /// Engine-side glyph atlas used for symbol rendering.
    symbol_glyph_atlas: rustial_engine::symbols::GlyphAtlas,
    /// Glyph provider for symbol rendering (font-based or procedural).
    symbol_glyph_provider: Box<dyn rustial_engine::symbols::GlyphProvider>,
    /// Host-provided sprite images used by placed symbol icons.
    symbol_icon_provider: SymbolIconProvider,
    /// Revision of the active symbol-icon provider.
    symbol_icon_provider_revision: u64,
    /// Cached textured icon batches.
    cached_symbol_icon_batches: Vec<CachedSymbolIconBatch>,
    /// Always-on-top dim copies used beneath occluded icons.
    cached_occlusion_symbol_icon_batches: Vec<CachedSymbolIconBatch>,
    /// GPU textures shared by icon draw batches that reference the same image.
    cached_symbol_icon_textures: HashMap<SymbolIconTextureKey, Arc<CachedSymbolIconTexture>>,
    /// Cache key for the current icon batches.
    symbol_icon_batch_cache_key: Option<SymbolIconBatchCacheKey>,
    /// Missing registrations already reported to the host.
    missing_symbol_icon_ids: std::collections::HashSet<String>,

    // -- Per-tile terrain bind caches -------------------------------------
    /// Cached per-tile terrain uniform buffers and bind groups.
    terrain_tile_bind_cache: std::collections::HashMap<TerrainTileBindKey, CachedTerrainTileBind>,

    // -- Terrain-data dirty tracking --------------------------------------
    /// Dirty-tracking for the terrain-data interaction pass (MapLibre's
    /// `maybeDrawDepthAndCoords` pattern).
    terrain_data_dirty: TerrainDataDirtyState,

    // -- Model transform cache --------------------------------------------
    /// Cached model instance transform buffer + bind group.
    cached_model_transforms: Option<CachedModelTransforms>,
    /// Cached placeholder quad batch from the previous frame.
    cached_placeholder_batch: Option<VectorBatchEntry>,
    /// Cached image overlay GPU resources from the previous frame.
    cached_image_overlay_batches: Vec<CachedImageOverlayBatch>,
    /// Visualization cache activity from the last render.
    visualization_perf_stats: VisualizationPerfStats,
}

// ---------------------------------------------------------------------------
// Stable model asset caches
// ---------------------------------------------------------------------------

const DEFAULT_MODEL_GEOMETRY_CACHE_BUDGET_BYTES: usize = 256 * 1024 * 1024;
const DEFAULT_MODEL_MATERIAL_CACHE_BUDGET_BYTES: usize = 256 * 1024 * 1024;
const DEFAULT_MODEL_IMAGE_CACHE_BUDGET_BYTES: usize = 256 * 1024 * 1024;

type ModelAssetCacheId = usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ModelGeometryCacheKey {
    asset: ModelAssetCacheId,
    geometry: ModelGeometryId,
    primitive: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ModelMaterialCacheKey {
    asset: ModelAssetCacheId,
    material: ModelMaterialId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ModelImageCacheKey {
    asset: ModelAssetCacheId,
    image: ModelImageId,
}

struct CachedModelGeometry {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    gpu_bytes: usize,
    last_used_epoch: u64,
}

struct CachedModelImage {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    gpu_bytes: usize,
    last_used_epoch: u64,
}

struct CachedModelMaterial {
    _uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    image_keys: Vec<ModelImageCacheKey>,
    gpu_bytes: usize,
    last_used_epoch: u64,
}

struct CachedModelTransforms {
    _buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    stride: usize,
    draw_count: usize,
    fingerprint: u64,
    exact_identity: ModelTransformExactIdentity,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ModelTransformExactIdentity {
    transforms: Vec<[[u32; 4]; 4]>,
}

impl ModelTransformExactIdentity {
    fn new(draws: &[PreparedModelDraw]) -> Self {
        Self {
            transforms: draws
                .iter()
                .map(|draw| {
                    draw.transform
                        .to_cols_array_2d()
                        .map(|column| column.map(f32::to_bits))
                })
                .collect(),
        }
    }
}

#[derive(Clone, Copy)]
struct CacheEvictionCandidate<K> {
    key: K,
    last_used_epoch: u64,
    bytes: usize,
}

/// Cached GPU resources for a single image overlay.
struct CachedImageOverlayBatch {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    texture: wgpu::Texture,
    _texture_view: wgpu::TextureView,
    texture_bind_group: wgpu::BindGroup,
    /// Layer id that produced this overlay (for cache key matching).
    layer_id: rustial_engine::LayerId,
    /// Texture dimensions `(width, height)` for reuse checks.
    tex_dimensions: (u32, u32),
    /// Data pointer identity for fast same-frame skip.
    data_arc_ptr: usize,
}

// ---------------------------------------------------------------------------
// impl WgpuMapRenderer
// ---------------------------------------------------------------------------

impl WgpuMapRenderer {
    /// Create a new renderer.
    ///
    /// # Arguments
    ///
    /// * `device` -- WGPU device.
    /// * `_queue` -- WGPU queue (reserved for future lazy init; unused today).
    /// * `format` -- Colour target format (must match the surface's preferred format).
    /// * `width`  -- Initial surface width in pixels.
    /// * `height` -- Initial surface height in pixels.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let tile_pipeline = TilePipeline::new(device, format);
        let terrain_pipeline =
            TerrainPipeline::new(device, format, &tile_pipeline.uniform_bind_group_layout);
        let terrain_data_pipeline = TerrainDataPipeline::new(device);
        let hillshade_pipeline = HillshadePipeline::new(device, format);
        let grid_scalar_pipeline = GridScalarPipeline::new(device, format);
        let grid_extrusion_pipeline = GridExtrusionPipeline::new(device, format);
        let column_pipeline = ColumnPipeline::new(device, format);
        let agent_pipeline = AgentPipeline::new(device, format);
        let vector_pipeline = VectorPipeline::new(device, format);
        let fill_pipeline = FillPipeline::new(device, format);
        let fill_pattern_pipeline = FillPatternPipeline::new(device, format);
        let fill_extrusion_pipeline = FillExtrusionPipeline::new(device, format);
        let line_pipeline = LinePipeline::new(device, format);
        let line_pattern_pipeline = LinePatternPipeline::new(device, format);
        let circle_pipeline = CirclePipeline::new(device, format);
        let marker_pipeline = MarkerPipeline::new(device, format);
        let halo_pipeline = HaloPipeline::new(device, format);
        let construction_grid_pipeline = ConstructionGridPipeline::new(device, format);
        let heatmap_pipeline = HeatmapPipeline::new(device);
        let heatmap_colormap_pipeline = HeatmapColormapPipeline::new(device, format);
        let symbol_pipeline = SymbolPipeline::new(device, format);
        let symbol_icon_pipeline =
            SymbolIconPipeline::new(device, format, &symbol_pipeline.uniform_bind_group_layout);
        let model_pipeline = ModelPipeline::new(device, format);
        let image_overlay_pipeline = ImageOverlayPipeline::new(device, format);
        let sky_pipeline = SkyPipeline::new(device, format);
        let precipitation_pipeline = PrecipitationPipeline::new(device, format);

        // Shared uniform buffer (view-projection + fog parameters).
        let uniform_data = ViewProjUniform::from_dmat4(&glam::DMat4::IDENTITY);
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rustial_uniform_buf"),
            contents: bytemuck::bytes_of(&uniform_data),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // Four bind groups pointing to the same buffer -- one per pipeline.
        // Each pipeline may have a different `BindGroupLayout` (even though
        // the layout *happens* to be identical today) so we create separate
        // bind groups to stay correct if layouts diverge.
        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_uniform_bg"),
            layout: &tile_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let column_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_column_uniform_bg"),
            layout: &column_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let agent_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_agent_uniform_bg"),
            layout: &agent_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let grid_extrusion_uniform_bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rustial_grid_extrusion_uniform_bg"),
                layout: &grid_extrusion_pipeline.uniform_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            });

        let terrain_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_terrain_uniform_bg"),
            layout: &terrain_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let hillshade_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_hillshade_uniform_bg"),
            layout: &hillshade_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let grid_scalar_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_grid_scalar_uniform_bg"),
            layout: &grid_scalar_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let vector_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_vector_uniform_bg"),
            layout: &vector_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let fill_extrusion_uniform_bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rustial_fill_extrusion_uniform_bg"),
                layout: &fill_extrusion_pipeline.uniform_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            });

        let model_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_model_uniform_bg"),
            layout: &model_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let line_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_line_uniform_bg"),
            layout: &line_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let circle_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_circle_uniform_bg"),
            layout: &circle_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let marker_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_marker_uniform_bg"),
            layout: &marker_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let halo_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_halo_uniform_bg"),
            layout: &halo_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let construction_grid_view_bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rustial_construction_grid_view_bg"),
                layout: &construction_grid_pipeline.view_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            });

        let heatmap_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_heatmap_uniform_bg"),
            layout: &heatmap_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let heatmap_colormap_uniform_bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rustial_heatmap_colormap_uniform_bg"),
                layout: &heatmap_colormap_pipeline.uniform_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            });

        let symbol_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_symbol_uniform_bg"),
            layout: &symbol_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let image_overlay_uniform_bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rustial_image_overlay_uniform_bg"),
                layout: &image_overlay_pipeline.uniform_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            });

        // Sky pipeline has its own dedicated uniform buffer (different layout).
        let sky_uniform_data = SkyUniform::default();
        let sky_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rustial_sky_uniform_buf"),
            contents: bytemuck::bytes_of(&sky_uniform_data),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let sky_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_sky_uniform_bg"),
            layout: &sky_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: sky_uniform_buffer.as_entire_binding(),
            }],
        });

        // Precipitation uniform buffer + static particle VBO.
        let precip_uniform_data = PrecipitationUniform::default();
        let precipitation_uniform_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rustial_precipitation_uniform_buf"),
                contents: bytemuck::bytes_of(&precip_uniform_data),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let precipitation_uniform_bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rustial_precipitation_uniform_bg"),
                layout: &precipitation_pipeline.uniform_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: precipitation_uniform_buffer.as_entire_binding(),
                }],
            });
        let particle_verts = generate_particle_vertices(MAX_PARTICLES);
        let precipitation_vertex_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rustial_precipitation_vbo"),
                contents: bytemuck::cast_slice(&particle_verts),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let particle_indices = generate_particle_indices(MAX_PARTICLES);
        let _precipitation_index_count = particle_indices.len() as u32;
        let precipitation_index_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rustial_precipitation_ibo"),
                contents: bytemuck::cast_slice(&particle_indices),
                usage: wgpu::BufferUsages::INDEX,
            });

        // -- Raster-particle flow-field resources -------------------------
        let trail_format = wgpu::TextureFormat::Rgba8Unorm;
        let raster_particle_pipeline = RasterParticlePipeline::new(device, format, trail_format);

        let rp_uniform_data = RasterParticleUniform::default();
        let raster_particle_uniform_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rustial_rp_uniform_buf"),
                contents: bytemuck::bytes_of(&rp_uniform_data),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let raster_particle_uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_rp_uniform_bg"),
            layout: &raster_particle_pipeline.uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: raster_particle_uniform_buffer.as_entire_binding(),
            }],
        });

        // Initial particle positions (deterministic).
        let rp_default_count = 4096u32;
        let rp_positions = generate_initial_positions(rp_default_count);
        let raster_particle_position_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rustial_rp_positions"),
                contents: bytemuck::cast_slice(&rp_positions),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });

        let raster_particle_storage_ro_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_rp_storage_ro_bg"),
            layout: &raster_particle_pipeline.storage_ro_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: raster_particle_position_buffer.as_entire_binding(),
            }],
        });
        let raster_particle_storage_rw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_rp_storage_rw_bg"),
            layout: &raster_particle_pipeline.storage_rw_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: raster_particle_position_buffer.as_entire_binding(),
            }],
        });

        // Velocity texture (1×1 placeholder; replaced when FlowField is set).
        let raster_particle_velocity_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rustial_rp_velocity_tex"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let raster_particle_velocity_view =
            raster_particle_velocity_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let raster_particle_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rustial_rp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Rg32Float velocity textures are non-filterable, so the sampler bound
        // alongside them must use Nearest filtering and be NonFiltering at the
        // bind-group-layout level.
        let raster_particle_velocity_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rustial_rp_velocity_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let raster_particle_velocity_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_rp_velocity_bg"),
            layout: &raster_particle_pipeline.velocity_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Sampler(&raster_particle_velocity_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&raster_particle_velocity_view),
                },
            ],
        });

        // Trail textures (ping-pong pair).
        let create_trail_tex = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: TRAIL_TEXTURE_SIZE,
                    height: TRAIL_TEXTURE_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: trail_format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
        };
        let raster_particle_trail_textures = [
            create_trail_tex("rustial_rp_trail_0"),
            create_trail_tex("rustial_rp_trail_1"),
        ];
        let raster_particle_trail_views = [
            raster_particle_trail_textures[0].create_view(&wgpu::TextureViewDescriptor::default()),
            raster_particle_trail_textures[1].create_view(&wgpu::TextureViewDescriptor::default()),
        ];

        let make_trail_bg = |idx: usize, label: &str| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &raster_particle_pipeline.texture_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Sampler(&raster_particle_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            &raster_particle_trail_views[idx],
                        ),
                    },
                ],
            })
        };
        let raster_particle_trail_bgs = [
            make_trail_bg(0, "rustial_rp_trail_bg_0"),
            make_trail_bg(1, "rustial_rp_trail_bg_1"),
        ];
        let raster_particle_composite_bgs = [
            make_trail_bg(0, "rustial_rp_composite_bg_0"),
            make_trail_bg(1, "rustial_rp_composite_bg_1"),
        ];

        let terrain_data_uniform_bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rustial_terrain_data_uniform_bg"),
                layout: &terrain_data_pipeline.uniform_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rustial_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });

        let grid_scalar_ramp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rustial_grid_scalar_ramp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let fill_pattern_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rustial_fill_pattern_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // Clamp to at least 1x1 so the depth texture is always valid.
        let w = width.max(1);
        let h = height.max(1);
        let depth_view = create_depth_texture(device, w, h);
        let terrain_interaction_buffers = TerrainInteractionBuffers::new(device, w, h);

        // -- Heatmap off-screen resources ---------------------------------
        let (heatmap_accum_texture, heatmap_accum_view) =
            create_heatmap_accum_texture(device, w, h);
        let heatmap_ramp_texture = create_default_heatmap_ramp_texture(device, queue);
        let heatmap_ramp_view =
            heatmap_ramp_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let heatmap_colormap_textures_bind_group = create_heatmap_colormap_bind_group(
            device,
            &heatmap_colormap_pipeline.textures_bind_group_layout,
            &heatmap_accum_view,
            &heatmap_ramp_view,
            &sampler,
        );

        // -- Shadow map resources -----------------------------------------
        let shadow_fill_extrusion_pipeline =
            crate::pipeline::shadow_pipeline::ShadowFillExtrusionPipeline::new(device);
        let shadow_model_pipeline =
            crate::pipeline::shadow_pipeline::ShadowModelPipeline::new(device);

        let shadow_map_resolution = 2048u32;
        let (shadow_map_textures, shadow_map_views) =
            create_shadow_map_textures(device, shadow_map_resolution, 2);

        let shadow_comparison_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rustial_shadow_comparison_sampler"),
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let shadow_params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rustial_shadow_params_buffer"),
            size: 160, // 2 × mat4 (128) + 2 × vec4 (32) = 160
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shadow_depth_uniform_buffers: Vec<wgpu::Buffer> = (0..2)
            .map(|i| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("rustial_shadow_depth_uniform_{i}")),
                    size: 64, // mat4x4<f32>
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();

        let shadow_depth_bind_groups: Vec<wgpu::BindGroup> = shadow_depth_uniform_buffers
            .iter()
            .enumerate()
            .map(|(i, buf)| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("rustial_shadow_depth_bg_{i}")),
                    layout: &shadow_fill_extrusion_pipeline.uniform_bind_group_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    }],
                })
            })
            .collect();

        let shadow_receiver_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_shadow_receiver_bg"),
            layout: &fill_extrusion_pipeline.shadow_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shadow_params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_map_views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&shadow_map_views[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&shadow_comparison_sampler),
                },
            ],
        });

        // -- Drape (render-to-texture for terrain) ------------------------
        let drape_pipeline = crate::pipeline::drape_pipeline::DrapePipeline::new(device);
        let drape_terrain_pipeline = crate::pipeline::drape_pipeline::DrapeTerrainPipeline::new(
            device,
            format,
            &terrain_pipeline.uniform_bind_group_layout,
            &terrain_pipeline.texture_bind_group_layout,
            &terrain_pipeline.tile_bind_group_layout,
        );
        let drape_uniform_data = crate::pipeline::drape_pipeline::DrapeUniform {
            ortho_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
        };
        let drape_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rustial_drape_uniform_buf"),
            contents: bytemuck::bytes_of(&drape_uniform_data),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let drape_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rustial_drape_uniform_bg"),
            layout: &drape_pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: drape_uniform_buffer.as_entire_binding(),
            }],
        });
        let drape_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rustial_drape_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // -- 1×1 white placeholder texture for unused PBR material slots ----
        let model_placeholder_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("model_placeholder_1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &model_placeholder_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255u8, 255, 255, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let model_placeholder_texture_view =
            model_placeholder_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let model_material_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("model_material_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        Self {
            tile_pipeline,
            terrain_pipeline,
            terrain_data_pipeline,
            hillshade_pipeline,
            grid_scalar_pipeline,
            grid_extrusion_pipeline,
            column_pipeline,
            agent_pipeline,
            vector_pipeline,
            fill_pipeline,
            fill_pattern_pipeline,
            fill_extrusion_pipeline,
            line_pipeline,
            line_pattern_pipeline,
            circle_pipeline,
            marker_pipeline,
            halo_pipeline,
            construction_grid_pipeline,
            heatmap_pipeline,
            heatmap_colormap_pipeline,
            symbol_pipeline,
            symbol_icon_pipeline,
            model_pipeline,
            image_overlay_pipeline,
            sky_pipeline,
            uniform_buffer,
            uniform_bind_group,
            terrain_uniform_bind_group,
            terrain_data_uniform_bind_group,
            hillshade_uniform_bind_group,
            grid_scalar_uniform_bind_group,
            grid_extrusion_uniform_bind_group,
            column_uniform_bind_group,
            agent_uniform_bind_group,
            vector_uniform_bind_group,
            fill_extrusion_uniform_bind_group,
            model_uniform_bind_group,
            line_uniform_bind_group,
            circle_uniform_bind_group,
            marker_uniform_bind_group,
            halo_uniform_bind_group,
            construction_grid_view_bind_group,
            heatmap_uniform_bind_group,
            heatmap_colormap_uniform_bind_group,
            heatmap_accum_texture,
            heatmap_accum_view,
            _heatmap_ramp_texture: heatmap_ramp_texture,
            heatmap_ramp_view,
            heatmap_colormap_textures_bind_group,
            symbol_uniform_bind_group,
            image_overlay_uniform_bind_group,
            sky_uniform_buffer,
            sky_uniform_bind_group,
            precipitation_pipeline,
            precipitation_uniform_buffer,
            precipitation_uniform_bind_group,
            precipitation_vertex_buffer,
            precipitation_index_buffer,
            raster_particle_pipeline,
            raster_particle_uniform_buffer,
            raster_particle_uniform_bg,
            _raster_particle_position_buffer: raster_particle_position_buffer,
            raster_particle_storage_ro_bg,
            raster_particle_storage_rw_bg,
            _raster_particle_velocity_texture: raster_particle_velocity_texture,
            _raster_particle_velocity_view: raster_particle_velocity_view,
            raster_particle_velocity_bg,
            _raster_particle_trail_textures: raster_particle_trail_textures,
            raster_particle_trail_views,
            raster_particle_trail_bgs,
            raster_particle_composite_bgs,
            _raster_particle_sampler: raster_particle_sampler,
            raster_particle_ping: 0,
            shadow_fill_extrusion_pipeline,
            shadow_model_pipeline,
            _shadow_map_textures: shadow_map_textures,
            shadow_map_views,
            _shadow_comparison_sampler: shadow_comparison_sampler,
            shadow_params_buffer,
            shadow_depth_uniform_buffers,
            shadow_depth_bind_groups,
            shadow_receiver_bind_group,
            drape_pipeline,
            drape_terrain_pipeline,
            drape_uniform_buffer,
            drape_uniform_bind_group,
            drape_tile_cache: std::collections::HashMap::new(),
            drape_sampler,
            sampler,
            grid_scalar_ramp_sampler,
            fill_pattern_sampler,
            depth_view,
            width: w,
            height: h,
            terrain_interaction_buffers,
            tile_atlas: TileAtlas::new(),
            hillshade_atlas: TileAtlas::new(),
            page_bind_groups: Vec::new(),
            page_terrain_bind_groups: Vec::new(),
            page_hillshade_bind_groups: Vec::new(),
            model_assets: Vec::new(),
            model_geometry_cache: std::collections::HashMap::new(),
            model_material_cache: std::collections::HashMap::new(),
            model_image_cache: std::collections::HashMap::new(),
            model_geometry_cache_bytes: 0,
            model_material_cache_bytes: 0,
            model_image_cache_bytes: 0,
            model_geometry_cache_budget_bytes: DEFAULT_MODEL_GEOMETRY_CACHE_BUDGET_BYTES,
            model_material_cache_budget_bytes: DEFAULT_MODEL_MATERIAL_CACHE_BUDGET_BYTES,
            model_image_cache_budget_bytes: DEFAULT_MODEL_IMAGE_CACHE_BUDGET_BYTES,
            model_geometry_evictions_last_frame: 0,
            model_material_evictions_last_frame: 0,
            model_image_evictions_last_frame: 0,
            model_cache_epoch: 0,
            model_material_sampler,
            _model_placeholder_texture: model_placeholder_texture,
            model_placeholder_texture_view,
            shared_terrain_grids: std::collections::HashMap::new(),
            height_texture_cache: std::collections::HashMap::new(),
            shared_column_mesh: None,
            grid_scalar_overlay_cache: std::collections::HashMap::new(),
            grid_extrusion_overlay_cache: std::collections::HashMap::new(),
            column_overlay_cache: std::collections::HashMap::new(),
            point_cloud_overlay_cache: std::collections::HashMap::new(),
            shared_agent_meshes: None,
            agent_overlay_cache: std::collections::HashMap::new(),
            shared_halo_mesh: None,
            halo_overlay_cache: std::collections::HashMap::new(),
            construction_grid_cache: std::collections::HashMap::new(),
            marker_overlay_cache: std::collections::HashMap::new(),
            cached_tile_batches: Vec::new(),
            tile_batch_cache_key: None,
            cached_vector_batches: Vec::new(),
            cached_symbol_marker_batches: Vec::new(),
            vector_batch_cache_key: None,
            cached_fill_extrusion_batches: Vec::new(),
            cached_fill_batches: Vec::new(),
            cached_fill_pattern_batches: Vec::new(),
            cached_line_batches: Vec::new(),
            cached_line_pattern_batches: Vec::new(),
            cached_circle_batches: Vec::new(),
            cached_heatmap_batches: Vec::new(),
            cached_symbol_batch: None,
            cached_occlusion_symbol_batch: None,
            symbol_atlas_texture: None,
            symbol_atlas_bind_group: None,
            symbol_atlas_cache_key: None,
            symbol_provider_revision: SymbolProviderRevision::default(),
            symbol_batch_cache_key: None,
            symbol_glyph_atlas: rustial_engine::symbols::GlyphAtlas::new(),
            symbol_glyph_provider: Box::new(rustial_engine::symbols::ProceduralGlyphProvider::new()),
            symbol_icon_provider: SymbolIconProvider::default(),
            symbol_icon_provider_revision: 0,
            cached_symbol_icon_batches: Vec::new(),
            cached_occlusion_symbol_icon_batches: Vec::new(),
            cached_symbol_icon_textures: HashMap::new(),
            symbol_icon_batch_cache_key: None,
            missing_symbol_icon_ids: std::collections::HashSet::new(),
            terrain_tile_bind_cache: std::collections::HashMap::new(),
            terrain_data_dirty: TerrainDataDirtyState::default(),
            cached_model_transforms: None,
            cached_placeholder_batch: None,
            cached_image_overlay_batches: Vec::new(),
            visualization_perf_stats: VisualizationPerfStats::default(),
        }
    }

    // -- Surface management -----------------------------------------------

    /// Notify the renderer that the surface was resized.
    ///
    /// Recreates the depth texture.  Dimensions are clamped to at least
    /// 1x1 -- passing `0` is safe and produces a 1-pixel texture.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);
        self.depth_view = create_depth_texture(device, self.width, self.height);
        self.terrain_interaction_buffers
            .resize(device, self.width, self.height);
        self.terrain_data_dirty.dirty = true;

        // Recreate heatmap accumulation texture at new size and rebuild the
        // colour-map bind group that references it.
        let (tex, view) = create_heatmap_accum_texture(device, self.width, self.height);
        self.heatmap_accum_texture = tex;
        self.heatmap_accum_view = view;
        self.heatmap_colormap_textures_bind_group = create_heatmap_colormap_bind_group(
            device,
            &self.heatmap_colormap_pipeline.textures_bind_group_layout,
            &self.heatmap_accum_view,
            &self.heatmap_ramp_view,
            &self.sampler,
        );
    }

    /// Replace the glyph provider used for symbol text rendering.
    ///
    /// By default the renderer uses [`ProceduralGlyphProvider`](rustial_engine::ProceduralGlyphProvider) which
    /// produces placeholder glyphs.  Pass a
    /// [`ShapedGlyphProvider`](rustial_engine::symbols::text_shaper::ShapedGlyphProvider)
    /// (when the `text-shaping` feature is enabled) to render real
    /// font-based SDF text.
    pub fn set_glyph_provider(
        &mut self,
        provider: Box<dyn rustial_engine::symbols::GlyphProvider>,
    ) {
        self.symbol_glyph_provider = provider;
        // Bump revision first so all downstream cache keys are guaranteed to
        // represent the newly installed provider.
        self.symbol_provider_revision.0 = self.symbol_provider_revision.0.wrapping_add(1);
        // The provider defines glyph bitmaps/metrics, so both atlas texture and
        // symbol batch geometry must be rebuilt against the new source.
        self.symbol_glyph_atlas = rustial_engine::symbols::GlyphAtlas::new();
        self.symbol_atlas_texture = None;
        self.symbol_atlas_bind_group = None;
        self.cached_symbol_batch = None;
        self.cached_occlusion_symbol_batch = None;
        self.symbol_atlas_cache_key = None;
        self.symbol_batch_cache_key = None;
    }

    /// Replace the host-loaded images used for placed symbol icons.
    ///
    /// Any existing icon texture or geometry cache is invalidated so the next
    /// rendered frame uses the newly registered images.
    pub fn set_symbol_icon_provider(&mut self, provider: SymbolIconProvider) {
        self.symbol_icon_provider = provider;
        self.symbol_icon_provider_revision = self.symbol_icon_provider_revision.wrapping_add(1);
        self.cached_symbol_icon_batches.clear();
        self.cached_occlusion_symbol_icon_batches.clear();
        self.cached_symbol_icon_textures.clear();
        self.symbol_icon_batch_cache_key = None;
        self.missing_symbol_icon_ids.clear();
    }

    // -- Tile upload ------------------------------------------------------

    /// Enqueue a decoded tile image for deferred GPU upload.
    ///
    /// An unchanged image is a no-op. A replacement image at the same
    /// coordinates reuses the atlas slot. The actual GPU
    /// `write_texture` happens when [`flush_atlas_uploads`](Self::flush_atlas_uploads) is called
    /// during the frame.  Page bind groups are rebuilt if a new atlas page
    /// was created.
    pub fn upload_tile(&mut self, device: &wgpu::Device, tile_id: TileId, image: &DecodedImage) {
        if self.tile_atlas.contains_image(tile_id, image) {
            return;
        }

        if let Err(err) = image.validate_rgba8() {
            log::warn!(
                "wgpu upload_tile: skipping invalid tile {:?}: {}",
                tile_id,
                err
            );
            return;
        }

        self.tile_atlas.insert(device, tile_id, image);
        self.tile_batch_cache_key = None;

        // Rebuild page bind groups if new pages were created.
        self.rebuild_page_bind_groups(device);
    }

    /// Enqueue a prepared hillshade texture for deferred GPU upload.
    pub fn upload_hillshade(
        &mut self,
        device: &wgpu::Device,
        tile_id: TileId,
        image: &DecodedImage,
    ) {
        if self.hillshade_atlas.contains(&tile_id) {
            return;
        }
        if let Err(err) = image.validate_rgba8() {
            log::warn!(
                "wgpu upload_hillshade: skipping invalid tile {:?}: {}",
                tile_id,
                err
            );
            return;
        }
        self.hillshade_atlas.insert(device, tile_id, image);
        self.rebuild_page_bind_groups(device);
    }

    /// Flush all pending atlas texture uploads to the GPU.
    ///
    /// Writes only the affected slot pixel rectangles (partial writes)
    /// rather than re-uploading full atlas pages.  Call once per frame
    /// after all [`upload_tile`](Self::upload_tile) /
    /// [`upload_hillshade`](Self::upload_hillshade) calls and before
    /// building batched geometry.
    pub fn flush_atlas_uploads(&mut self, queue: &wgpu::Queue) {
        self.tile_atlas.flush_uploads(queue);
        self.hillshade_atlas.flush_uploads(queue);
    }

    fn get_or_create_shared_column_mesh(&mut self, device: &wgpu::Device) -> &SharedColumnMesh {
        if self.shared_column_mesh.is_none() {
            let (vertices, indices) = build_unit_column_mesh();
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("column_unit_box_vb"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("column_unit_box_ib"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            self.shared_column_mesh = Some(SharedColumnMesh {
                vertex_buffer,
                index_buffer,
                index_count: indices.len() as u32,
            });
        }
        self.shared_column_mesh.as_ref().expect("column mesh")
    }

    fn get_or_create_shared_agent_meshes(&mut self, device: &wgpu::Device) -> &SharedAgentMeshes {
        if self.shared_agent_meshes.is_none() {
            let (vehicle, pedestrian, cyclist) = build_unit_agent_meshes();
            let make_mesh = |label: &str, (vertices, indices): (Vec<AgentVertex>, Vec<u32>)| {
                let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("{label}_vb")),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("{label}_ib")),
                    contents: bytemuck::cast_slice(&indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
                AgentShapeMesh {
                    vertex_buffer,
                    index_buffer,
                    index_count: indices.len() as u32,
                }
            };
            self.shared_agent_meshes = Some(SharedAgentMeshes {
                vehicle: make_mesh("agent_vehicle", vehicle),
                pedestrian: make_mesh("agent_pedestrian", pedestrian),
                cyclist: make_mesh("agent_cyclist", cyclist),
            });
        }
        self.shared_agent_meshes.as_ref().expect("agent meshes")
    }

    fn get_or_create_shared_halo_mesh(&mut self, device: &wgpu::Device) -> &SharedHaloMesh {
        if self.shared_halo_mesh.is_none() {
            let vertices = [
                HaloVertex {
                    local: [-1.0, -1.0],
                },
                HaloVertex { local: [1.0, -1.0] },
                HaloVertex { local: [1.0, 1.0] },
                HaloVertex { local: [-1.0, 1.0] },
            ];
            let indices = [0_u32, 1, 2, 0, 2, 3];
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("halo_quad_vb"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("halo_quad_ib"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            self.shared_halo_mesh = Some(SharedHaloMesh {
                vertex_buffer,
                index_buffer,
                index_count: indices.len() as u32,
            });
        }
        self.shared_halo_mesh.as_ref().expect("halo mesh")
    }

    fn get_or_create_grid_scalar_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlay: &VisualizationOverlay,
        state: &MapState,
        scene_origin: DVec3,
        terrain_fingerprint: u64,
    ) -> Option<()> {
        let VisualizationOverlay::GridScalar {
            layer_id,
            grid,
            field,
            ramp,
        } = overlay
        else {
            return None;
        };

        let origin_key = exact_scene_origin_key(scene_origin);
        let ramp_fingerprint = grid_scalar_ramp_fingerprint(ramp);
        let grid_fingerprint = grid_extrusion_grid_fingerprint(grid);
        let projection = state.camera().projection();
        let (vertices, indices) = build_grid_scalar_geometry(grid, state, scene_origin);

        let recreate = if let Some(cached) = self.grid_scalar_overlay_cache.get(layer_id) {
            cached.generation != field.generation
                || cached.ramp_fingerprint != ramp_fingerprint
                || cached.grid_fingerprint != grid_fingerprint
                || cached.projection != projection
                || cached.index_count as usize != indices.len()
                || cached.vertex_count != vertices.len()
        } else {
            true
        };

        if recreate {
            self.visualization_perf_stats.grid_scalar_rebuilds += 1;
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("grid_scalar_vb_{layer_id}")),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("grid_scalar_ib_{layer_id}")),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            });
            let scalar_texture = create_grid_scalar_texture(device, queue, field);
            let scalar_view = scalar_texture.create_view(&wgpu::TextureViewDescriptor::default());
            let ramp_texture = create_grid_scalar_ramp_texture(device, queue, ramp);
            let ramp_view = ramp_texture.create_view(&wgpu::TextureViewDescriptor::default());
            let uniform = build_grid_scalar_uniform(grid, field, state, scene_origin, 1.0);
            let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("grid_scalar_uniform_{layer_id}")),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("grid_scalar_bg_{layer_id}")),
                layout: &self.grid_scalar_pipeline.overlay_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&scalar_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&ramp_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.grid_scalar_ramp_sampler),
                    },
                ],
            });
            self.grid_scalar_overlay_cache.insert(
                *layer_id,
                CachedGridScalarOverlay {
                    vertex_buffer,
                    index_buffer,
                    index_count: indices.len() as u32,
                    vertex_count: vertices.len(),
                    _uniform_buffer: uniform_buffer,
                    bind_group,
                    _scalar_texture: scalar_texture,
                    _ramp_texture: ramp_texture,
                    generation: field.generation,
                    value_generation: field.value_generation,
                    ramp_fingerprint,
                    grid_fingerprint,
                    terrain_fingerprint,
                    projection,
                    origin_key,
                },
            );
            return Some(());
        }

        if let Some(cached) = self.grid_scalar_overlay_cache.get_mut(layer_id) {
            let uniform = build_grid_scalar_uniform(grid, field, state, scene_origin, 1.0);
            if cached.value_generation != field.value_generation {
                self.visualization_perf_stats.grid_scalar_value_updates += 1;
                write_grid_scalar_texture(queue, &cached._scalar_texture, field);
                cached.value_generation = field.value_generation;
                queue.write_buffer(&cached._uniform_buffer, 0, bytemuck::bytes_of(&uniform));
            }
            if cached.origin_key != origin_key || cached.terrain_fingerprint != terrain_fingerprint
            {
                queue.write_buffer(
                    &cached.vertex_buffer,
                    0,
                    bytemuck::cast_slice::<GridScalarVertex, u8>(&vertices),
                );
                queue.write_buffer(&cached._uniform_buffer, 0, bytemuck::bytes_of(&uniform));
                cached.origin_key = origin_key;
                cached.terrain_fingerprint = terrain_fingerprint;
            }
        }

        Some(())
    }

    fn get_or_create_point_cloud_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlay: &VisualizationOverlay,
        state: &MapState,
        scene_origin: DVec3,
    ) -> Option<()> {
        let VisualizationOverlay::Points {
            layer_id,
            points,
            ramp,
        } = overlay
        else {
            return None;
        };

        let origin_key = exact_scene_origin_key(scene_origin);
        let points_fingerprint = point_set_fingerprint(points);
        let ramp_fingerprint = grid_scalar_ramp_fingerprint(ramp);
        let instances = build_point_instances(points, ramp, state, scene_origin);

        let needs_rebuild = if let Some(cached) = self.point_cloud_overlay_cache.get(layer_id) {
            cached.generation != points.generation
                || cached.ramp_fingerprint != ramp_fingerprint
                || cached.instance_count as usize != instances.len()
        } else {
            true
        };

        if needs_rebuild {
            self.visualization_perf_stats.point_cloud_rebuilds += 1;
            let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("point_cloud_instances_{layer_id}")),
                contents: bytemuck::cast_slice(&instances),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            self.point_cloud_overlay_cache.insert(
                *layer_id,
                CachedPointCloudOverlay {
                    instance_buffer,
                    instance_count: instances.len() as u32,
                    generation: points.generation,
                    origin_key,
                    points_fingerprint,
                    ramp_fingerprint,
                    instance_data: instances,
                },
            );
            return Some(());
        }

        if let Some(cached) = self.point_cloud_overlay_cache.get_mut(layer_id) {
            let ranges = diff_column_instance_ranges(&cached.instance_data, &instances);
            if !ranges.is_empty() {
                self.visualization_perf_stats.point_cloud_partial_writes += 1;
                self.visualization_perf_stats
                    .point_cloud_partial_write_ranges += ranges.len() as u32;
            }
            for range in ranges {
                let start = range.start;
                let end = range.end;
                let byte_offset =
                    (start * std::mem::size_of::<ColumnInstanceData>()) as wgpu::BufferAddress;
                queue.write_buffer(
                    &cached.instance_buffer,
                    byte_offset,
                    bytemuck::cast_slice::<ColumnInstanceData, u8>(&instances[start..end]),
                );
            }
            cached.instance_data = instances;
            cached.origin_key = origin_key;
            cached.points_fingerprint = points_fingerprint;
        }

        Some(())
    }

    fn get_or_create_marker_overlay(
        &mut self,
        device: &wgpu::Device,
        overlay: &VisualizationOverlay,
        state: &MapState,
        scene_origin: DVec3,
        terrain_fingerprint: u64,
    ) -> Option<()> {
        let VisualizationOverlay::Markers { layer_id, markers } = overlay else {
            return None;
        };

        let origin_key = exact_scene_origin_key(scene_origin);
        let markers_fingerprint = marker_set_fingerprint(markers);
        let camera_fingerprint = marker_camera_fingerprint(state);
        let geometry = build_marker_geometry(markers, state, scene_origin);
        let needs_rebuild = if let Some(cached) = self.marker_overlay_cache.get(layer_id) {
            cached.generation != markers.generation
                || cached.origin_key != origin_key
                || cached.markers_fingerprint != markers_fingerprint
                || cached.camera_fingerprint != camera_fingerprint
                || cached.terrain_fingerprint != terrain_fingerprint
                || cached
                    .depth_test_opaque
                    .as_ref()
                    .map_or(0, |entry| entry.index_count)
                    != geometry.depth_test_opaque.indices.len() as u32
                || cached
                    .depth_test_blend
                    .as_ref()
                    .map_or(0, |entry| entry.index_count)
                    != geometry.depth_test_blend.indices.len() as u32
                || cached
                    .depth_bias_opaque
                    .as_ref()
                    .map_or(0, |entry| entry.index_count)
                    != geometry.depth_bias_opaque.indices.len() as u32
                || cached
                    .depth_bias_blend
                    .as_ref()
                    .map_or(0, |entry| entry.index_count)
                    != geometry.depth_bias_blend.indices.len() as u32
                || cached
                    .always_on_top
                    .as_ref()
                    .map_or(0, |entry| entry.index_count)
                    != geometry.always_on_top.indices.len() as u32
        } else {
            true
        };

        if needs_rebuild {
            self.visualization_perf_stats.marker_rebuilds += 1;
            self.marker_overlay_cache.insert(
                *layer_id,
                CachedMarkerOverlay {
                    depth_test_opaque: upload_marker_geometry(
                        device,
                        &format!("marker_depth_test_opaque_{layer_id}"),
                        &geometry.depth_test_opaque,
                    ),
                    depth_test_blend: upload_marker_geometry(
                        device,
                        &format!("marker_depth_test_blend_{layer_id}"),
                        &geometry.depth_test_blend,
                    ),
                    depth_bias_opaque: upload_marker_geometry(
                        device,
                        &format!("marker_depth_bias_opaque_{layer_id}"),
                        &geometry.depth_bias_opaque,
                    ),
                    depth_bias_blend: upload_marker_geometry(
                        device,
                        &format!("marker_depth_bias_blend_{layer_id}"),
                        &geometry.depth_bias_blend,
                    ),
                    always_on_top: upload_marker_geometry(
                        device,
                        &format!("marker_always_on_top_{layer_id}"),
                        &geometry.always_on_top,
                    ),
                    generation: markers.generation,
                    origin_key,
                    markers_fingerprint,
                    camera_fingerprint,
                    terrain_fingerprint,
                },
            );
        }

        Some(())
    }

    fn get_or_create_halo_overlay(
        &mut self,
        device: &wgpu::Device,
        overlay: &VisualizationOverlay,
        state: &MapState,
        scene_origin: DVec3,
        terrain_fingerprint: u64,
    ) -> Option<()> {
        let VisualizationOverlay::Halos { layer_id, halos } = overlay else {
            return None;
        };

        let origin_key = exact_scene_origin_key(scene_origin);
        let halos_fingerprint = halo_set_fingerprint(halos);
        let camera_fingerprint = marker_camera_fingerprint(state);
        let instances = build_halo_instances(halos, state, scene_origin);
        let needs_rebuild = if let Some(cached) = self.halo_overlay_cache.get(layer_id) {
            cached.generation != halos.generation
                || cached.origin_key != origin_key
                || cached.halos_fingerprint != halos_fingerprint
                || cached.camera_fingerprint != camera_fingerprint
                || cached.terrain_fingerprint != terrain_fingerprint
                || cached
                    .depth_test
                    .as_ref()
                    .map_or(0, |bucket| bucket.instance_count)
                    != instances.depth_test.len() as u32
                || cached
                    .depth_bias
                    .as_ref()
                    .map_or(0, |bucket| bucket.instance_count)
                    != instances.depth_bias.len() as u32
                || cached
                    .always_on_top
                    .as_ref()
                    .map_or(0, |bucket| bucket.instance_count)
                    != instances.always_on_top.len() as u32
        } else {
            true
        };

        if needs_rebuild {
            self.visualization_perf_stats.halo_rebuilds += 1;
            self.halo_overlay_cache.insert(
                *layer_id,
                CachedHaloOverlay {
                    depth_test: upload_halo_instances(
                        device,
                        &format!("halo_depth_test_{layer_id}"),
                        &instances.depth_test,
                    ),
                    depth_bias: upload_halo_instances(
                        device,
                        &format!("halo_depth_bias_{layer_id}"),
                        &instances.depth_bias,
                    ),
                    always_on_top: upload_halo_instances(
                        device,
                        &format!("halo_always_on_top_{layer_id}"),
                        &instances.always_on_top,
                    ),
                    generation: halos.generation,
                    origin_key,
                    halos_fingerprint,
                    camera_fingerprint,
                    terrain_fingerprint,
                },
            );
        }

        Some(())
    }

    fn get_or_create_grid_extrusion_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlay: &VisualizationOverlay,
        state: &MapState,
        scene_origin: DVec3,
        terrain_fingerprint: u64,
    ) -> Option<()> {
        let VisualizationOverlay::GridExtrusion {
            layer_id,
            grid,
            field,
            ramp,
            params,
        } = overlay
        else {
            return None;
        };

        let origin_key = exact_scene_origin_key(scene_origin);
        let grid_fingerprint = grid_extrusion_grid_fingerprint(grid);
        let params_fingerprint = grid_extrusion_params_fingerprint(params);
        let ramp_fingerprint = grid_scalar_ramp_fingerprint(ramp);

        let (vertices, indices) =
            build_grid_extrusion_geometry(grid, field, ramp, params, state, scene_origin);

        let needs_rebuild = if let Some(cached) = self.grid_extrusion_overlay_cache.get(layer_id) {
            cached.generation != field.generation
                || cached.grid_fingerprint != grid_fingerprint
                || cached.params_fingerprint != params_fingerprint
                || cached.ramp_fingerprint != ramp_fingerprint
                || cached.terrain_fingerprint != terrain_fingerprint
                || cached.index_count as usize != indices.len()
                || cached.vertex_count != vertices.len()
        } else {
            true
        };

        if needs_rebuild {
            self.visualization_perf_stats.grid_extrusion_rebuilds += 1;
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("grid_extrusion_vb_{layer_id}")),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("grid_extrusion_ib_{layer_id}")),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            });

            self.grid_extrusion_overlay_cache.insert(
                *layer_id,
                CachedGridExtrusionOverlay {
                    vertex_buffer,
                    index_buffer,
                    index_count: indices.len() as u32,
                    vertex_count: vertices.len(),
                    generation: field.generation,
                    value_generation: field.value_generation,
                    origin_key,
                    grid_fingerprint,
                    params_fingerprint,
                    ramp_fingerprint,
                    terrain_fingerprint,
                },
            );
            return Some(());
        }

        if let Some(cached) = self.grid_extrusion_overlay_cache.get_mut(layer_id) {
            if cached.value_generation != field.value_generation || cached.origin_key != origin_key
            {
                self.visualization_perf_stats.grid_extrusion_value_updates += 1;
                let vertex_bytes = bytemuck::cast_slice::<GridExtrusionVertex, u8>(&vertices);
                queue.write_buffer(&cached.vertex_buffer, 0, vertex_bytes);
            }
            cached.value_generation = field.value_generation;
            cached.origin_key = origin_key;
            cached.terrain_fingerprint = terrain_fingerprint;
        }
        Some(())
    }

    fn get_or_create_column_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlay: &VisualizationOverlay,
        state: &MapState,
        scene_origin: DVec3,
    ) -> Option<()> {
        let VisualizationOverlay::Columns {
            layer_id,
            columns,
            ramp,
        } = overlay
        else {
            return None;
        };

        let origin_key = exact_scene_origin_key(scene_origin);
        let columns_fingerprint = column_set_fingerprint(columns);
        let ramp_fingerprint = grid_scalar_ramp_fingerprint(ramp);
        let instances = build_column_instances(columns, ramp, state, scene_origin);

        let needs_rebuild = if let Some(cached) = self.column_overlay_cache.get(layer_id) {
            cached.generation != columns.generation
                || cached.ramp_fingerprint != ramp_fingerprint
                || cached.instance_count as usize != instances.len()
        } else {
            true
        };

        if needs_rebuild {
            self.visualization_perf_stats.column_rebuilds += 1;
            let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("column_instances_{layer_id}")),
                contents: bytemuck::cast_slice(&instances),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
            self.column_overlay_cache.insert(
                *layer_id,
                CachedColumnOverlay {
                    instance_buffer,
                    instance_count: instances.len() as u32,
                    generation: columns.generation,
                    origin_key,
                    columns_fingerprint,
                    ramp_fingerprint,
                    instance_data: instances,
                },
            );
            return Some(());
        }

        if let Some(cached) = self.column_overlay_cache.get_mut(layer_id) {
            let ranges = diff_column_instance_ranges(&cached.instance_data, &instances);
            if !ranges.is_empty() {
                self.visualization_perf_stats.column_partial_writes += 1;
                self.visualization_perf_stats.column_partial_write_ranges += ranges.len() as u32;
            }
            for range in ranges {
                let start = range.start;
                let end = range.end;
                let byte_offset =
                    (start * std::mem::size_of::<ColumnInstanceData>()) as wgpu::BufferAddress;
                queue.write_buffer(
                    &cached.instance_buffer,
                    byte_offset,
                    bytemuck::cast_slice::<ColumnInstanceData, u8>(&instances[start..end]),
                );
            }
            cached.instance_data = instances;
            cached.origin_key = origin_key;
            cached.columns_fingerprint = columns_fingerprint;
        }

        Some(())
    }

    /// Build or refresh the GPU-instanced state for one agent layer.
    ///
    /// Unlike columns/points/markers, this does *not* unconditionally
    /// re-project every instance every frame: at one-million-agent scale
    /// that alone (plus the per-agent terrain lookups a naive port would
    /// imply) would dominate frame time even when nothing changed. Work
    /// only happens when [`rustial_engine::AgentInstanceSet::generation`]
    /// changes (full rebuild) or the scene origin has drifted past
    /// [`AGENT_ORIGIN_SHIFT_THRESHOLD_METERS`] (cheap in-place translate).
    fn get_or_create_agent_overlay(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlay: &VisualizationOverlay,
        state: &MapState,
        scene_origin: DVec3,
    ) -> Option<()> {
        let VisualizationOverlay::Agents { layer_id, agents } = overlay else {
            return None;
        };

        let layer = self
            .agent_overlay_cache
            .entry(*layer_id)
            .or_insert_with(|| CachedAgentLayer {
                buckets: std::collections::HashMap::new(),
                generation: u64::MAX,
                last_origin: scene_origin,
            });

        if layer.generation == agents.generation {
            let drift = (scene_origin - layer.last_origin).length();
            if drift < AGENT_ORIGIN_SHIFT_THRESHOLD_METERS {
                return Some(());
            }
            let delta = scene_origin - layer.last_origin;
            let delta_f32 = [delta.x as f32, delta.y as f32, delta.z as f32];
            for bucket in layer.buckets.values_mut() {
                for instance in &mut bucket.instance_data {
                    instance.footprint_heading[0] -= delta_f32[0];
                    instance.footprint_heading[1] -= delta_f32[1];
                    instance.footprint_heading[2] -= delta_f32[2];
                }
                queue.write_buffer(
                    &bucket.instance_buffer,
                    0,
                    bytemuck::cast_slice(&bucket.instance_data),
                );
            }
            layer.last_origin = scene_origin;
            return Some(());
        }

        let viewport_bounds = state.scene_viewport_bounds();
        let mut by_shape: std::collections::HashMap<AgentShape, Vec<AgentInstanceData>> =
            std::collections::HashMap::new();
        for agent in agents.agents.iter() {
            if !agent.is_valid() {
                continue;
            }
            let projected = state.camera().projection().project(&agent.position);
            let z = resolve_agent_altitude(agent, state) + agent.clearance_meters as f64;
            let absolute =
                rustial_math::WorldCoord::new(projected.position.x, projected.position.y, z);
            if !viewport_bounds.contains_point(&absolute) {
                continue;
            }
            let instance = AgentInstanceData {
                footprint_heading: [
                    (projected.position.x - scene_origin.x) as f32,
                    (projected.position.y - scene_origin.y) as f32,
                    (z - scene_origin.z) as f32,
                    agent.heading,
                ],
                size_color_rg: [
                    agent.length_meters,
                    agent.width_meters,
                    agent.color[0],
                    agent.color[1],
                ],
                color_ba: [agent.color[2], agent.color[3], 0.0, 0.0],
            };
            by_shape
                .entry(AgentShape::of(agent.kind))
                .or_default()
                .push(instance);
        }

        for shape in AgentShape::ALL {
            let instances = by_shape.remove(&shape).unwrap_or_default();
            if instances.is_empty() {
                layer.buckets.remove(&shape);
                continue;
            }
            match layer.buckets.get_mut(&shape) {
                Some(bucket) if bucket.instance_capacity as usize >= instances.len() => {
                    queue.write_buffer(
                        &bucket.instance_buffer,
                        0,
                        bytemuck::cast_slice(&instances),
                    );
                    bucket.instance_count = instances.len() as u32;
                    bucket.instance_data = instances;
                }
                _ => {
                    // Grow with headroom so a sim whose agent count
                    // fluctuates tick-to-tick (spawns/despawns) doesn't
                    // reallocate the whole buffer every generation bump.
                    let capacity = (instances.len() * 5 / 4).max(instances.len() + 64);
                    let mut padded = instances.clone();
                    padded.resize(
                        capacity,
                        AgentInstanceData {
                            footprint_heading: [0.0; 4],
                            size_color_rg: [0.0; 4],
                            color_ba: [0.0; 4],
                        },
                    );
                    let instance_buffer =
                        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some(&format!("agent_instances_{layer_id}_{shape:?}")),
                            contents: bytemuck::cast_slice(&padded),
                            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        });
                    layer.buckets.insert(
                        shape,
                        CachedAgentBucket {
                            instance_buffer,
                            instance_capacity: capacity as u32,
                            instance_count: instances.len() as u32,
                            instance_data: instances,
                        },
                    );
                }
            }
        }

        layer.generation = agents.generation;
        layer.last_origin = scene_origin;
        Some(())
    }

    fn vector_mesh_verified_content_fingerprint(&mut self, mesh: &VectorMeshData) -> u64 {
        // Always hash live mesh payload at the cache boundary so in-place
        // caller mutations invalidate GPU vector batches immediately.
        mesh.compute_cache_fingerprint()
    }

    fn build_vector_batch_cache_key(
        &mut self,
        vector_meshes: &[VectorMeshData],
        camera_origin: DVec3,
    ) -> VectorBatchCacheKey {
        let mut layers = Vec::with_capacity(vector_meshes.len());
        for mesh in vector_meshes {
            let content_fingerprint = self.vector_mesh_verified_content_fingerprint(mesh);
            layers.push(vector_mesh_fingerprint(mesh, content_fingerprint));
        }

        VectorBatchCacheKey::new(layers, camera_origin)
    }

    // -- Render entry points ----------------------------------------------

    /// Render one frame of the map (tiles only, no vectors or models).
    ///
    /// Convenience wrapper around [`render_full`](Self::render_full) that
    /// passes an empty vector slice; model draws come from the frame output.
    pub fn render(
        &mut self,
        state: &MapState,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_view: &wgpu::TextureView,
        visible_tiles: &[VisibleTile],
    ) {
        let clear_color = state.computed_fog().clear_color;
        self.render_full(&RenderParams {
            state,
            device,
            queue,
            color_view,
            visible_tiles,
            vector_meshes: &[],
            clear_color,
        });
    }

    /// Render one full frame: tiles (or terrain), vectors, and models.
    ///
    /// See the module-level frame lifecycle for the step-by-step
    /// breakdown.
    ///
    /// ## Batching strategy
    ///
    /// 1. **Tiles / terrain** -- all quads / meshes sharing the same atlas
    ///    page are merged into a single vertex + index buffer and drawn
    ///    with one `draw_indexed` call per page.
    /// 2. **Vectors** -- each vector layer produces one draw call (already
    ///    pre-merged by the engine tessellator).
    /// 3. **Models** -- mesh GPU buffers are cached by identity fingerprint;
    ///    per-instance transform uniform + bind group are allocated
    ///    per-frame (future: dynamic UBO).
    pub fn render_full(&mut self, params: &RenderParams<'_>) {
        self.visualization_perf_stats = VisualizationPerfStats::default();
        self.model_geometry_evictions_last_frame = 0;
        self.model_material_evictions_last_frame = 0;
        self.model_image_evictions_last_frame = 0;
        self.model_cache_epoch = self.model_cache_epoch.wrapping_add(1);
        // ?? 1. Camera-relative view-projection ??????????????????????????
        let scene_camera_origin = params.state.scene_world_origin();
        let frame = params.state.frame_output();
        let visualization = &frame.visualization;
        let view = params.state.camera().view_matrix(DVec3::ZERO);
        let proj = params.state.camera().projection_matrix();
        let vp = proj * view;

        // Fog: read pre-computed fog from the engine (centralised,
        // replaces the duplicated fog math that was previously inline here).
        let cam = params.state.camera();
        let eye = cam.eye_offset();
        let fog = params.state.computed_fog();
        let clear_color = fog.clear_color;

        let mut uniform = ViewProjUniform::from_dmat4(&vp);
        uniform.fog_color = fog.fog_color;
        uniform.eye_pos = [eye.x as f32, eye.y as f32, eye.z as f32, 0.0];
        uniform.fog_params = [
            fog.fog_start,
            fog.fog_end,
            fog.fog_density,
            fog.theme_darkness,
        ];
        if let Some(hillshade) = params.state.hillshade() {
            uniform.hillshade_highlight = hillshade.highlight_color;
            uniform.hillshade_shadow = hillshade.shadow_color;
            uniform.hillshade_accent = hillshade.accent_color;
            uniform.hillshade_light = [
                hillshade.illumination_direction,
                hillshade.illumination_altitude,
                hillshade.exaggeration,
                hillshade.opacity,
            ];
        }

        // Lighting: read pre-computed lighting from the engine.
        let lighting = params.state.computed_lighting();
        uniform.ambient_color = [
            lighting.ambient_color[0],
            lighting.ambient_color[1],
            lighting.ambient_color[2],
            lighting.lighting_enabled,
        ];
        uniform.directional_dir = [
            lighting.directional_dir[0],
            lighting.directional_dir[1],
            lighting.directional_dir[2],
            0.0,
        ];
        uniform.directional_color = [
            lighting.directional_color[0],
            lighting.directional_color[1],
            lighting.directional_color[2],
            0.0,
        ];
        uniform.ground_translucency =
            rustial_engine::GroundTranslucency::shader_params(params.state.ground_translucency());

        params
            .queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniform));

        // Upload sky uniform (separate buffer, different layout).
        {
            let sky = params.state.computed_sky();
            let inv_vp = vp.inverse();
            let inv_vp_f32 = inv_vp.as_mat4();
            let sky_uniform = SkyUniform {
                inv_view_proj: inv_vp_f32.to_cols_array_2d(),
                sun_dir: [
                    sky.sun_direction[0],
                    sky.sun_direction[1],
                    sky.sun_direction[2],
                    sky.sun_intensity,
                ],
                rayleigh_tint: [
                    sky.rayleigh_color[0],
                    sky.rayleigh_color[1],
                    sky.rayleigh_color[2],
                    sky.sky_enabled,
                ],
                mie_tint: [sky.mie_color[0], sky.mie_color[1], sky.mie_color[2], 1.0],
            };
            params.queue.write_buffer(
                &self.sky_uniform_buffer,
                0,
                bytemuck::bytes_of(&sky_uniform),
            );
        }

        // Upload precipitation uniform.
        let has_precipitation;
        {
            let rain = params.state.computed_rain();
            let snow = params.state.computed_snow();
            has_precipitation = rain.enabled || snow.enabled;

            if has_precipitation {
                // Pick the first enabled mode (rain takes priority).
                let (precip, is_snow) = if rain.enabled {
                    (rain, false)
                } else {
                    (snow, true)
                };

                let cam = params.state.camera();
                let target_world = cam.target_world();
                let view_mat = cam.view_matrix(target_world).as_mat4();
                let proj_mat = cam.projection_matrix().as_mat4();

                let precip_uniform = PrecipitationUniform {
                    modelview: view_mat.to_cols_array_2d(),
                    projection: proj_mat.to_cols_array_2d(),
                    cam_pos: [0.0, 0.0, 0.0, 0.0], // camera-relative origin
                    direction: [
                        precip.direction[0],
                        precip.direction[1],
                        precip.direction[2],
                        precip.cone_aperture,
                    ],
                    color: precip.color,
                    params_a: [
                        params.state.precipitation_time() as f32,
                        precip.velocity,
                        precip.box_size,
                        if is_snow { 1.0 } else { 0.0 },
                    ],
                    params_b: [
                        precip.particle_size[0],
                        precip.particle_size[1],
                        self.width as f32,
                        self.height as f32,
                    ],
                    thinning: [
                        precip.thinning_shape[0],
                        precip.thinning_shape[1],
                        precip.thinning_shape[2],
                        precip.thinning_affected_ratio,
                    ],
                    params_c: [
                        precip.thinning_particle_offset,
                        precip.oscillation_radius,
                        precip.oscillation_rate,
                        precip.billboard_size,
                    ],
                    params_d: [2.0, precip.vignette[0], 0.0, 0.0],
                };
                params.queue.write_buffer(
                    &self.precipitation_uniform_buffer,
                    0,
                    bytemuck::bytes_of(&precip_uniform),
                );
            }
        }

        // Upload raster-particle uniform.
        {
            let rp = params.state.computed_raster_particle();
            if rp.enabled {
                let rp_uniform = RasterParticleUniform {
                    velocity_params: [
                        rp.tex_size as f32,
                        rp.tex_size as f32,
                        rp.max_speed,
                        params.state.raster_particle_time() as f32,
                    ],
                    anim_params: [
                        rp.speed_factor,
                        rp.fade_opacity,
                        rp.reset_rate,
                        rp.particle_size,
                    ],
                    color: rp.color,
                    info: [
                        rp.particle_count as f32,
                        TRAIL_TEXTURE_SIZE as f32,
                        TRAIL_TEXTURE_SIZE as f32,
                        params.state.raster_particle_time() as f32,
                    ],
                };
                params.queue.write_buffer(
                    &self.raster_particle_uniform_buffer,
                    0,
                    bytemuck::bytes_of(&rp_uniform),
                );
            }
        }

        // Upload shadow params uniform.
        {
            let shadow = params.state.computed_shadow();
            let shadow_uniform = ShadowParamsUniform {
                light_matrix_0: shadow.light_matrices[0],
                light_matrix_1: shadow.light_matrices[1],
                shadow_config: [
                    shadow.intensity,
                    shadow.texel_size,
                    shadow.normal_offset,
                    shadow.cascade_split,
                ],
                shadow_dir: [
                    lighting.directional_dir[0],
                    lighting.directional_dir[1],
                    lighting.directional_dir[2],
                    if shadow.enabled { 1.0 } else { 0.0 },
                ],
            };
            params.queue.write_buffer(
                &self.shadow_params_buffer,
                0,
                bytemuck::bytes_of(&shadow_uniform),
            );
        }

        // ?? 2. Enqueue new tile textures into the atlas ??????????????????
        for vt in params.visible_tiles {
            if let Some(TileData::Raster(ref img)) = vt.data {
                self.upload_tile(params.device, vt.actual, img);
            }
        }
        for raster in params.state.hillshade_rasters() {
            self.upload_hillshade(params.device, raster.tile, &raster.image);
        }

        // ?? 2b. Flush deferred atlas uploads (partial texture writes) ??
        self.flush_atlas_uploads(params.queue);

        // ?? 3. Mark visible + terrain tiles as used (prevents eviction) ?
        for vt in params.visible_tiles {
            self.tile_atlas.mark_used(&vt.actual);
        }
        let terrain_meshes = params.state.terrain_meshes();
        for mesh in terrain_meshes {
            if let Some(actual_tile) = find_terrain_texture_actual(mesh.tile, params.visible_tiles)
            {
                self.tile_atlas.mark_used(&actual_tile);
            }
        }
        for raster in params.state.hillshade_rasters() {
            self.hillshade_atlas.mark_used(&raster.tile);
        }

        let use_shared_terrain = !terrain_meshes.is_empty()
            && matches!(
                params.state.camera().projection(),
                rustial_engine::CameraProjection::WebMercator
                    | rustial_engine::CameraProjection::Equirectangular
            )
            && terrain_meshes
                .iter()
                .all(|mesh| mesh.elevation_texture.is_some());

        let materialized_terrain_meshes: Vec<TerrainMeshData> = if use_shared_terrain {
            Vec::new()
        } else {
            terrain_meshes
                .iter()
                .map(|mesh| {
                    materialize_terrain_mesh(
                        mesh,
                        params.state.camera().projection(),
                        rustial_engine::effective_skirt_height(mesh),
                    )
                })
                .collect()
        };

        // 4. Cache prepared model resources.
        if !frame.models.is_empty() {
            self.cache_model_geometries(params.device, &frame.models);
            self.cache_model_images(params.device, params.queue, &frame.models);
            self.cache_model_materials(params.device, &frame.models);
            self.cache_model_transforms(params.device, &frame.models);
        } else {
            self.cached_model_transforms = None;
        }

        // ?? 5. Build batched geometry (tiles, terrain, vectors) ??????
        let tile_batch_key = TileBatchCacheKey::new(
            params.visible_tiles,
            scene_camera_origin,
            params.state.camera().projection(),
        );
        if self.tile_batch_cache_key.as_ref() != Some(&tile_batch_key) {
            self.cached_tile_batches = build_tile_batches(
                params.device,
                params.visible_tiles,
                &self.tile_atlas,
                scene_camera_origin,
                params.state.camera().projection(),
            );
            self.tile_batch_cache_key = Some(tile_batch_key);
        }

        let terrain_batches = if !use_shared_terrain && !materialized_terrain_meshes.is_empty() {
            build_terrain_batches(
                params.device,
                &materialized_terrain_meshes,
                &self.tile_atlas,
                scene_camera_origin,
                params.visible_tiles,
            )
        } else {
            Vec::new()
        };

        let hillshade_batches = if !materialized_terrain_meshes.is_empty()
            && !params.state.hillshade_rasters().is_empty()
        {
            build_hillshade_batches(
                params.device,
                &materialized_terrain_meshes,
                params.state.hillshade_rasters(),
                &self.hillshade_atlas,
                scene_camera_origin,
            )
        } else {
            Vec::new()
        };

        let vector_batch_key =
            self.build_vector_batch_cache_key(params.vector_meshes, scene_camera_origin);
        if self.vector_batch_cache_key.as_ref() != Some(&vector_batch_key) {
            self.cached_vector_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| mesh.render_mode == VectorRenderMode::Generic)
                .map(|mesh| build_vector_batch(params.device, mesh, scene_camera_origin))
                .collect();
            // Basic symbol markers are pre-tessellated, vertex-coloured quads
            // (text/icon symbols go through placed symbols instead), so they
            // reuse the generic vertex format but draw with the non-depth-
            // writing marker pipeline and are never draped.
            self.cached_symbol_marker_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| mesh.render_mode == VectorRenderMode::Symbol)
                .map(|mesh| build_vector_batch(params.device, mesh, scene_camera_origin))
                .collect();
            self.cached_fill_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| {
                    mesh.render_mode == VectorRenderMode::Fill && mesh.fill_pattern.is_none()
                })
                .map(|mesh| {
                    build_fill_batch(
                        params.device,
                        mesh,
                        scene_camera_origin,
                        &self.uniform_buffer,
                        &self.fill_pipeline.uniform_bind_group_layout,
                    )
                })
                .collect();
            self.cached_fill_pattern_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| {
                    mesh.render_mode == VectorRenderMode::Fill && mesh.fill_pattern.is_some()
                })
                .map(|mesh| {
                    build_fill_pattern_batch(
                        params.device,
                        params.queue,
                        mesh,
                        scene_camera_origin,
                        &self.uniform_buffer,
                        &self.fill_pattern_pipeline.uniform_bind_group_layout,
                        &self.fill_pattern_pipeline.texture_bind_group_layout,
                        &self.fill_pattern_sampler,
                    )
                })
                .collect();
            self.cached_fill_extrusion_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| mesh.render_mode == VectorRenderMode::FillExtrusion)
                .map(|mesh| build_fill_extrusion_batch(params.device, mesh, scene_camera_origin))
                .collect();
            self.cached_line_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| {
                    mesh.render_mode == VectorRenderMode::Line && mesh.line_pattern.is_none()
                })
                .map(|mesh| {
                    build_line_batch(
                        params.device,
                        mesh,
                        scene_camera_origin,
                        &self.line_pipeline.style_bind_group_layout,
                    )
                })
                .collect();
            self.cached_line_pattern_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| {
                    mesh.render_mode == VectorRenderMode::Line && mesh.line_pattern.is_some()
                })
                .map(|mesh| {
                    build_line_pattern_batch(
                        params.device,
                        params.queue,
                        mesh,
                        scene_camera_origin,
                        &self.uniform_buffer,
                        &self.line_pattern_pipeline.uniform_bind_group_layout,
                        &self.line_pattern_pipeline.texture_bind_group_layout,
                        &self.fill_pattern_sampler,
                    )
                })
                .collect();
            self.cached_circle_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| mesh.render_mode == VectorRenderMode::Circle)
                .map(|mesh| build_circle_batch(params.device, mesh, scene_camera_origin))
                .collect();
            self.cached_heatmap_batches = params
                .vector_meshes
                .iter()
                .filter(|mesh| mesh.render_mode == VectorRenderMode::Heatmap)
                .map(|mesh| build_heatmap_batch(params.device, mesh, scene_camera_origin))
                .collect();
            self.vector_batch_cache_key = Some(vector_batch_key);
        }

        let line_animation_time = frame.line_animation_time as f32;
        let line_pixel_ratio =
            self.height as f32 / params.state.camera().viewport_height().max(1) as f32;
        for batch in self.cached_line_batches.iter_mut().flatten() {
            let mut style_changed = false;
            if batch.style_uniform.animation[1] != 0.0
                && batch.style_uniform.animation[2] != line_animation_time
            {
                batch.style_uniform.animation[2] = line_animation_time;
                style_changed = true;
            }
            if batch.style_uniform.arrow[0] > 0.5 {
                let viewport = [self.width as f32, self.height as f32, line_pixel_ratio];
                if batch.style_uniform.arrow[2] != viewport[0]
                    || batch.style_uniform.arrow[3] != viewport[1]
                    || batch.style_uniform.arrow_viewport[0] != viewport[2]
                {
                    batch.style_uniform.arrow[2] = viewport[0];
                    batch.style_uniform.arrow[3] = viewport[1];
                    batch.style_uniform.arrow_viewport[0] = viewport[2];
                    style_changed = true;
                }
            }
            if style_changed {
                params.queue.write_buffer(
                    &batch.style_buffer,
                    0,
                    bytemuck::bytes_of(&batch.style_uniform),
                );
            }
        }
        for batch in self.cached_line_pattern_batches.iter_mut().flatten() {
            let mut style_changed = false;
            if batch.style_uniform.animation[1] != 0.0
                && batch.style_uniform.animation[2] != line_animation_time
            {
                batch.style_uniform.animation[2] = line_animation_time;
                style_changed = true;
            }
            if batch.style_uniform.arrow[0] > 0.5 {
                let viewport = [self.width as f32, self.height as f32, line_pixel_ratio];
                if batch.style_uniform.arrow[2] != viewport[0]
                    || batch.style_uniform.arrow[3] != viewport[1]
                    || batch.style_uniform.arrow_viewport[0] != viewport[2]
                {
                    batch.style_uniform.arrow[2] = viewport[0];
                    batch.style_uniform.arrow[3] = viewport[1];
                    batch.style_uniform.arrow_viewport[0] = viewport[2];
                    style_changed = true;
                }
            }
            if style_changed {
                params.queue.write_buffer(
                    &batch.style_buffer,
                    0,
                    bytemuck::bytes_of(&batch.style_uniform),
                );
            }
        }

        // Build symbol batch from placed symbols.
        {
            let symbols = &frame.symbols;
            if symbols.is_empty() {
                // Keep atlas resources alive for reuse, but drop draw buffers for
                // this frame because there is no symbol geometry to render.
                self.cached_symbol_batch = None;
                self.cached_occlusion_symbol_batch = None;
                self.symbol_batch_cache_key = None;
            } else {
                let atlas_cache_key =
                    SymbolAtlasCacheKey::new(symbols, self.symbol_provider_revision);
                if self.symbol_atlas_cache_key.as_ref() != Some(&atlas_cache_key) {
                    // Rebuild and upload the glyph atlas only when glyph
                    // dependencies (font stack + codepoints) change.
                    self.symbol_glyph_atlas = rustial_engine::symbols::GlyphAtlas::new();
                    for (font_stack, codepoint) in atlas_cache_key.glyphs.iter() {
                        self.symbol_glyph_atlas
                            .request_text(font_stack, &codepoint.to_string());
                    }
                    self.symbol_glyph_atlas
                        .load_requested(&*self.symbol_glyph_provider);

                    let dims = self.symbol_glyph_atlas.dimensions();
                    if dims[0] > 0 && dims[1] > 0 {
                        let tex = params.device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("symbol_atlas_tex"),
                            size: wgpu::Extent3d {
                                width: dims[0] as u32,
                                height: dims[1] as u32,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::R8Unorm,
                            usage: wgpu::TextureUsages::TEXTURE_BINDING
                                | wgpu::TextureUsages::COPY_DST,
                            view_formats: &[],
                        });
                        params.queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &tex,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            self.symbol_glyph_atlas.alpha(),
                            wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(dims[0] as u32),
                                rows_per_image: Some(dims[1] as u32),
                            },
                            wgpu::Extent3d {
                                width: dims[0] as u32,
                                height: dims[1] as u32,
                                depth_or_array_layers: 1,
                            },
                        );
                        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                        let atlas_bg =
                            params.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("symbol_atlas_bg"),
                                layout: &self.symbol_pipeline.atlas_bind_group_layout,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::TextureView(&view),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                                    },
                                ],
                            });
                        self.symbol_atlas_texture = Some((tex, view));
                        self.symbol_atlas_bind_group = Some(atlas_bg);
                    } else {
                        self.symbol_atlas_texture = None;
                        self.symbol_atlas_bind_group = None;
                    }
                    self.symbol_atlas_cache_key = Some(atlas_cache_key.clone());
                    // Atlas metrics feed glyph layout, so batch geometry must be
                    // recomputed whenever atlas content changes.
                    self.symbol_batch_cache_key = None;
                }

                let batch_cache_key = SymbolBatchCacheKey::new(
                    symbols,
                    scene_camera_origin,
                    params.state.camera().projection(),
                    atlas_cache_key.fingerprint(),
                    self.symbol_provider_revision,
                );
                if self.symbol_batch_cache_key.as_ref() != Some(&batch_cache_key) {
                    // Layout and batch upload are expensive; rebuild only when
                    // symbol content/layout inputs or camera-relative inputs change.
                    let mut laid_out_symbols: Vec<rustial_engine::symbols::PlacedSymbol> =
                        symbols.to_vec();
                    rustial_engine::symbols::layout_symbol_glyphs(
                        &mut laid_out_symbols,
                        &self.symbol_glyph_atlas,
                    );
                    self.cached_symbol_batch = build_symbol_batch(
                        params.device,
                        &laid_out_symbols,
                        &self.symbol_glyph_atlas,
                        scene_camera_origin,
                        self.symbol_glyph_atlas.render_em_px(),
                    );
                    let mut occlusion_symbols = symbols_for_occlusion(symbols);
                    rustial_engine::symbols::layout_symbol_glyphs(
                        &mut occlusion_symbols,
                        &self.symbol_glyph_atlas,
                    );
                    self.cached_occlusion_symbol_batch = build_symbol_batch(
                        params.device,
                        &occlusion_symbols,
                        &self.symbol_glyph_atlas,
                        scene_camera_origin,
                        self.symbol_glyph_atlas.render_em_px(),
                    );
                    self.symbol_batch_cache_key = Some(batch_cache_key);
                }
            }
        }

        self.build_symbol_icon_batches(
            params.device,
            params.queue,
            &frame.symbols,
            scene_camera_origin,
        );

        // Build placeholder quad batch for loading tiles.
        self.cached_placeholder_batch = build_placeholder_batches(
            params.device,
            &frame.placeholders,
            params.state.placeholder_style(),
            scene_camera_origin,
        );

        // Build image overlay batches.
        self.build_image_overlay_batches(
            params.device,
            params.queue,
            &frame.image_overlays,
            scene_camera_origin,
        );

        // Ensure shared terrain resources are prepared before render pass.
        if use_shared_terrain {
            for mesh in terrain_meshes {
                self.get_or_create_shared_grid(params.device, mesh.grid_resolution);
                // Prepare terrain tile bind groups for all three pipeline kinds.
                let ctx = TerrainTileBindContext {
                    state: params.state,
                    scene_origin: scene_camera_origin,
                    visible_tiles: params.visible_tiles,
                };
                for kind in [
                    TerrainPipelineKind::Terrain,
                    TerrainPipelineKind::TerrainData,
                    TerrainPipelineKind::Hillshade,
                ] {
                    self.get_or_create_terrain_tile_bind(
                        params.device,
                        params.queue,
                        mesh,
                        &ctx,
                        kind,
                    );
                }
            }
        }

        let grid_scalar_overlays: Vec<_> = visualization
            .iter()
            .filter(|overlay| matches!(overlay, VisualizationOverlay::GridScalar { .. }))
            .collect();
        let visible_grid_scalar_overlays: Vec<_> = grid_scalar_overlays
            .iter()
            .copied()
            .filter(|overlay| {
                visualization_overlay_intersects_scene_viewport(overlay, params.state)
            })
            .collect();
        let grid_extrusion_overlays: Vec<_> = visualization
            .iter()
            .filter(|overlay| matches!(overlay, VisualizationOverlay::GridExtrusion { .. }))
            .collect();
        let visible_grid_extrusion_overlays: Vec<_> = grid_extrusion_overlays
            .iter()
            .copied()
            .filter(|overlay| {
                visualization_overlay_intersects_scene_viewport(overlay, params.state)
            })
            .collect();
        let column_overlays: Vec<_> = visualization
            .iter()
            .filter(|overlay| matches!(overlay, VisualizationOverlay::Columns { .. }))
            .collect();
        let visible_column_overlays: Vec<_> = column_overlays
            .iter()
            .copied()
            .filter(|overlay| {
                visualization_overlay_intersects_scene_viewport(overlay, params.state)
            })
            .collect();
        let point_cloud_overlays: Vec<_> = visualization
            .iter()
            .filter(|overlay| matches!(overlay, VisualizationOverlay::Points { .. }))
            .collect();
        let visible_point_cloud_overlays: Vec<_> = point_cloud_overlays
            .iter()
            .copied()
            .filter(|overlay| {
                visualization_overlay_intersects_scene_viewport(overlay, params.state)
            })
            .collect();
        let marker_overlays: Vec<_> = visualization
            .iter()
            .filter(|overlay| matches!(overlay, VisualizationOverlay::Markers { .. }))
            .collect();
        let visible_marker_overlays: Vec<_> = marker_overlays
            .iter()
            .copied()
            .filter(|overlay| {
                visualization_overlay_intersects_scene_viewport(overlay, params.state)
            })
            .collect();
        let halo_overlays: Vec<_> = visualization
            .iter()
            .filter(|overlay| matches!(overlay, VisualizationOverlay::Halos { .. }))
            .collect();
        let visible_halo_overlays: Vec<_> = halo_overlays
            .iter()
            .copied()
            .filter(|overlay| {
                visualization_overlay_intersects_scene_viewport(overlay, params.state)
            })
            .collect();
        let agent_overlays: Vec<_> = visualization
            .iter()
            .filter(|overlay| matches!(overlay, VisualizationOverlay::Agents { .. }))
            .collect();
        let visible_agent_overlays: Vec<_> = agent_overlays
            .iter()
            .copied()
            .filter(|overlay| {
                visualization_overlay_intersects_scene_viewport(overlay, params.state)
            })
            .collect();
        let terrain_fingerprint = TerrainDataDirtyState::terrain_fingerprint(terrain_meshes);
        if !visible_grid_scalar_overlays.is_empty() {
            for overlay in &visible_grid_scalar_overlays {
                self.get_or_create_grid_scalar_overlay(
                    params.device,
                    params.queue,
                    overlay,
                    params.state,
                    scene_camera_origin,
                    terrain_fingerprint,
                );
            }
        }
        if !visible_column_overlays.is_empty() {
            self.get_or_create_shared_column_mesh(params.device);
            for overlay in &visible_column_overlays {
                self.get_or_create_column_overlay(
                    params.device,
                    params.queue,
                    overlay,
                    params.state,
                    scene_camera_origin,
                );
            }
        }
        if !visible_point_cloud_overlays.is_empty() {
            self.get_or_create_shared_column_mesh(params.device);
            for overlay in &visible_point_cloud_overlays {
                self.get_or_create_point_cloud_overlay(
                    params.device,
                    params.queue,
                    overlay,
                    params.state,
                    scene_camera_origin,
                );
            }
        }
        if !visible_marker_overlays.is_empty() {
            for overlay in &visible_marker_overlays {
                self.get_or_create_marker_overlay(
                    params.device,
                    overlay,
                    params.state,
                    scene_camera_origin,
                    terrain_fingerprint,
                );
            }
        }
        if !visible_agent_overlays.is_empty() {
            self.get_or_create_shared_agent_meshes(params.device);
            for overlay in &visible_agent_overlays {
                self.get_or_create_agent_overlay(
                    params.device,
                    params.queue,
                    overlay,
                    params.state,
                    scene_camera_origin,
                );
            }
        }
        if !visible_halo_overlays.is_empty() {
            self.get_or_create_shared_halo_mesh(params.device);
            for overlay in &visible_halo_overlays {
                self.get_or_create_halo_overlay(
                    params.device,
                    overlay,
                    params.state,
                    scene_camera_origin,
                    terrain_fingerprint,
                );
            }
        }
        let construction_grids = self.prepare_construction_grids(
            params.device,
            params.queue,
            visualization,
            params.state,
        );
        if !visible_grid_extrusion_overlays.is_empty() {
            for overlay in &visible_grid_extrusion_overlays {
                self.get_or_create_grid_extrusion_overlay(
                    params.device,
                    params.queue,
                    overlay,
                    params.state,
                    scene_camera_origin,
                    terrain_fingerprint,
                );
            }
        }

        // ?? 6. Render pass ??????????????????????????????????????????????
        let mut encoder = params
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("rustial_encoder"),
            });

        let has_heatmap = !self.cached_heatmap_batches.is_empty()
            && self.cached_heatmap_batches.iter().any(|b| b.is_some());

        let has_drape = frame.drape_enabled && !terrain_meshes.is_empty();

        let has_raster_particle = params.state.computed_raster_particle().enabled;

        let painter_plan = PainterPlan::full(
            !terrain_meshes.is_empty(),
            !params.state.hillshade_rasters().is_empty(),
            has_heatmap,
            params.state.computed_shadow().enabled,
            has_drape,
            has_precipitation,
            has_raster_particle,
        );

        for painter_pass in painter_plan.iter() {
            match painter_pass {
                PainterPass::SkyAtmosphere => {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("rustial_pass_sky_atmosphere"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: params.color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: clear_color[0] as f64,
                                    g: clear_color[1] as f64,
                                    b: clear_color[2] as f64,
                                    a: clear_color[3] as f64,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });

                    // Draw the atmosphere sky (fullscreen triangle at depth 1.0).
                    // The sky shader discards when sky_enabled < 0.5.
                    if params.state.computed_sky().sky_enabled > 0.5 {
                        pass.set_pipeline(&self.sky_pipeline.pipeline);
                        pass.set_bind_group(0, &self.sky_uniform_bind_group, &[]);
                        pass.draw(0..3, 0..1);
                    }
                }
                PainterPass::TerrainData => {
                    // Conditional terrain-data refresh: skip redrawing
                    // the depth / coordinate interaction buffers when the
                    // view-projection matrix and the terrain tile set
                    // haven't changed since the last render.  This mirrors
                    // MapLibre's `maybeDrawDepthAndCoords(false)` pattern.
                    if !self.terrain_data_dirty.needs_update(&vp, terrain_meshes) {
                        continue;
                    }
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("rustial_pass_terrain_data"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: self.terrain_interaction_buffers.coord_view(),
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: Some(
                                wgpu::RenderPassDepthStencilAttachment {
                                    view: self.terrain_interaction_buffers.depth_view(),
                                    depth_ops: Some(wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(1.0),
                                        store: wgpu::StoreOp::Store,
                                    }),
                                    stencil_ops: None,
                                },
                            ),
                            ..Default::default()
                        });
                        if use_shared_terrain {
                            self.render_shared_terrain_data_tiles(
                                &mut pass,
                                params.state,
                                terrain_meshes,
                            );
                        } else {
                            self.render_terrain_data_batches(&mut pass, &terrain_batches);
                        }
                    }
                    self.terrain_data_dirty.mark_clean(&vp, terrain_meshes);
                }
                PainterPass::ShadowDepth => {
                    let shadow = params.state.computed_shadow();
                    let cascade_count = (shadow.cascade_count as usize)
                        .min(self.shadow_map_views.len())
                        .min(self.shadow_depth_bind_groups.len());

                    // Upload all cascade light VPs upfront.
                    for cascade_idx in 0..cascade_count {
                        let light_vp_bytes: &[u8] =
                            bytemuck::cast_slice(&shadow.light_matrices[cascade_idx]);
                        params.queue.write_buffer(
                            &self.shadow_depth_uniform_buffers[cascade_idx],
                            0,
                            light_vp_bytes,
                        );
                    }

                    for cascade_idx in 0..cascade_count {
                        // Shadow depth render pass (depth-only, no colour attachment).
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("rustial_pass_shadow_depth"),
                            color_attachments: &[],
                            depth_stencil_attachment: Some(
                                wgpu::RenderPassDepthStencilAttachment {
                                    view: &self.shadow_map_views[cascade_idx],
                                    depth_ops: Some(wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(1.0),
                                        store: wgpu::StoreOp::Store,
                                    }),
                                    stencil_ops: None,
                                },
                            ),
                            ..Default::default()
                        });

                        // Render fill-extrusion casters into shadow map.
                        if self
                            .cached_fill_extrusion_batches
                            .iter()
                            .any(|b| b.is_some())
                        {
                            pass.set_pipeline(&self.shadow_fill_extrusion_pipeline.pipeline);
                            pass.set_bind_group(
                                0,
                                &self.shadow_depth_bind_groups[cascade_idx],
                                &[],
                            );
                            for batch in self.cached_fill_extrusion_batches.iter().flatten() {
                                pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
                                pass.set_index_buffer(
                                    batch.index_buffer.slice(..),
                                    wgpu::IndexFormat::Uint32,
                                );
                                pass.draw_indexed(0..batch.index_count, 0, 0..1);
                            }
                        }

                        // Render model casters into shadow map.
                        if let Some(ref cached) = self.cached_model_transforms {
                            if cached.draw_count > 0 {
                                pass.set_pipeline(&self.shadow_model_pipeline.pipeline);
                                pass.set_bind_group(
                                    0,
                                    &self.shadow_depth_bind_groups[cascade_idx],
                                    &[],
                                );
                                for (i, draw) in frame.models.iter().enumerate() {
                                    let dyn_offset = (i * cached.stride) as u32;
                                    if !matches!(draw.material().alpha_mode, AlphaMode::Blend) {
                                        if let Some(asset_id) = self.model_asset_id(&draw.asset) {
                                            let key = ModelGeometryCacheKey {
                                                asset: asset_id,
                                                geometry: draw.geometry,
                                                primitive: draw.primitive,
                                            };
                                            if let Some(cached_geometry) =
                                                self.model_geometry_cache.get(&key)
                                            {
                                                pass.set_bind_group(
                                                    1,
                                                    &cached.bind_group,
                                                    &[dyn_offset],
                                                );
                                                pass.set_vertex_buffer(
                                                    0,
                                                    cached_geometry.vertex_buffer.slice(..),
                                                );
                                                pass.set_index_buffer(
                                                    cached_geometry.index_buffer.slice(..),
                                                    wgpu::IndexFormat::Uint32,
                                                );
                                                pass.draw_indexed(
                                                    0..cached_geometry.index_count,
                                                    0,
                                                    0..1,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                PainterPass::DrapeLayers => {
                    // Render drapeable vector layers (fill, line, generic)
                    // into per-tile off-screen Rgba8 textures.  These
                    // textures are later sampled by the terrain drape
                    // pipeline in the OpaqueScene pass.
                    self.render_drape_tiles(
                        &mut encoder,
                        params.device,
                        params.queue,
                        params.state,
                        terrain_meshes,
                        scene_camera_origin,
                    );
                }
                PainterPass::OpaqueScene => {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("rustial_pass_opaque"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: params.color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });

                    // Translucent ground (subsurface inspection): opaque 3D
                    // content is drawn first so the ground, drawn without
                    // depth writes, blends over the parts buried beneath it.
                    let ground_translucent = params.state.ground_translucency().is_some();
                    if ground_translucent {
                        if !visible_grid_extrusion_overlays.is_empty() {
                            self.render_grid_extrusion_overlays(
                                &mut pass,
                                &visible_grid_extrusion_overlays,
                            );
                        }
                        if !visible_column_overlays.is_empty() {
                            self.render_column_overlays(&mut pass, &visible_column_overlays);
                        }
                        if !visible_point_cloud_overlays.is_empty() {
                            self.render_point_cloud_overlays(
                                &mut pass,
                                &visible_point_cloud_overlays,
                            );
                        }
                        self.render_fill_extrusion_batches(
                            &mut pass,
                            &self.cached_fill_extrusion_batches,
                        );
                        if !frame.models.is_empty() {
                            self.render_models(&mut pass, &frame.models);
                        }
                    } else if let Some(ref ph_batch) = self.cached_placeholder_batch {
                        // Draw loading placeholder quads behind tiles so
                        // loaded imagery naturally occludes them. They write
                        // depth, so they are skipped under a translucent
                        // ground where they would hide buried content.
                        pass.set_pipeline(&self.vector_pipeline.pipeline);
                        pass.set_bind_group(0, &self.vector_uniform_bind_group, &[]);
                        pass.set_vertex_buffer(0, ph_batch.vertex_buffer.slice(..));
                        pass.set_index_buffer(
                            ph_batch.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.draw_indexed(0..ph_batch.index_count, 0, 0..1);
                    }

                    if use_shared_terrain {
                        if has_drape {
                            self.render_shared_draped_terrain_tiles(
                                &mut pass,
                                terrain_meshes,
                                params.visible_tiles,
                                ground_translucent,
                            );
                        } else {
                            self.render_shared_terrain_tiles(
                                &mut pass,
                                terrain_meshes,
                                params.visible_tiles,
                                ground_translucent,
                            );
                        }
                    } else if !terrain_batches.is_empty() {
                        self.render_terrain_batches(
                            &mut pass,
                            &terrain_batches,
                            ground_translucent,
                        );
                    } else {
                        self.render_tile_batches(
                            &mut pass,
                            &self.cached_tile_batches,
                            ground_translucent,
                        );
                    }

                    if !visible_grid_scalar_overlays.is_empty() {
                        self.render_grid_scalar_overlays(&mut pass, &visible_grid_scalar_overlays);
                    }
                    if !ground_translucent {
                        if !visible_grid_extrusion_overlays.is_empty() {
                            self.render_grid_extrusion_overlays(
                                &mut pass,
                                &visible_grid_extrusion_overlays,
                            );
                        }
                        if !visible_column_overlays.is_empty() {
                            self.render_column_overlays(&mut pass, &visible_column_overlays);
                        }
                        if !visible_point_cloud_overlays.is_empty() {
                            self.render_point_cloud_overlays(
                                &mut pass,
                                &visible_point_cloud_overlays,
                            );
                        }
                    }
                    if !visible_marker_overlays.is_empty() {
                        self.render_marker_overlays(&mut pass, &visible_marker_overlays);
                    }
                    if !visible_agent_overlays.is_empty() {
                        self.render_agent_overlays(&mut pass, &visible_agent_overlays);
                    }

                    // When drape is active, drapeable layers (fill,
                    // generic vector) are already rendered into per-tile
                    // textures and composited via the drape-terrain
                    // pipeline.  Only non-draped layers render here.
                    // Line layers still render directly (different vertex
                    // format requires a dedicated drape line pipeline;
                    // future enhancement).
                    if !has_drape {
                        self.render_vector_batches(&mut pass, &self.cached_vector_batches);
                        self.render_fill_batches(&mut pass, &self.cached_fill_batches);
                        self.render_fill_pattern_batches(
                            &mut pass,
                            &self.cached_fill_pattern_batches,
                        );
                    }
                    if !ground_translucent {
                        self.render_fill_extrusion_batches(
                            &mut pass,
                            &self.cached_fill_extrusion_batches,
                        );
                    }
                    self.render_line_batches(&mut pass, &self.cached_line_batches, false);
                    self.render_line_pattern_batches(
                        &mut pass,
                        &self.cached_line_pattern_batches,
                        false,
                    );
                    self.render_circle_batches(&mut pass, &self.cached_circle_batches);
                    // Heatmap is now rendered in its own two-pass pipeline
                    // (HeatmapAccumulation → HeatmapColormap) rather than
                    // directly into the opaque scene.
                    self.render_image_overlay_batches(&mut pass);
                    // Basic markers sit with the symbol family: after the
                    // geometry layers, just before placed text/icon glyphs.
                    self.render_symbol_marker_batches(&mut pass);

                    if !ground_translucent && !frame.models.is_empty() {
                        self.render_models(&mut pass, &frame.models);
                    }

                    // Draw each opted-in label's dim fallback first with no
                    // depth test, then its ordinary depth-tested geometry.
                    self.render_symbol_icon_batches(&mut pass, true);
                    self.render_symbol_batch(&mut pass, true);
                    self.render_symbol_icon_batches(&mut pass, false);
                    self.render_symbol_batch(&mut pass, false);
                    // Always-on-top lines are deferred until every scene
                    // primitive (including models and placed symbols) has
                    // been drawn, matching the overlay policy's contract.
                    self.render_line_batches(&mut pass, &self.cached_line_batches, true);
                    self.render_line_pattern_batches(
                        &mut pass,
                        &self.cached_line_pattern_batches,
                        true,
                    );
                }
                PainterPass::HeatmapAccumulation => {
                    // Pass 1: Render Gaussian-weighted heatmap points into
                    // the off-screen R16Float accumulation texture.
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("rustial_pass_heatmap_accum"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.heatmap_accum_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.0,
                                    g: 0.0,
                                    b: 0.0,
                                    a: 0.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    self.render_heatmap_batches(&mut pass, &self.cached_heatmap_batches);
                }
                PainterPass::HeatmapColormap => {
                    // Pass 2: Fullscreen triangle reads the accumulated
                    // weight texture and maps it through a colour ramp,
                    // compositing onto the main surface.
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("rustial_pass_heatmap_colormap"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: params.color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        ..Default::default()
                    });
                    pass.set_pipeline(&self.heatmap_colormap_pipeline.pipeline);
                    pass.set_bind_group(0, &self.heatmap_colormap_uniform_bind_group, &[]);
                    pass.set_bind_group(1, &self.heatmap_colormap_textures_bind_group, &[]);
                    pass.draw(0..3, 0..1); // fullscreen triangle
                }
                PainterPass::HillshadeOverlay => {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("rustial_pass_hillshade_overlay"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: params.color_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });

                    if use_shared_terrain {
                        self.render_shared_hillshade_tiles(&mut pass, params.state, terrain_meshes);
                    } else {
                        self.render_hillshade_batches(&mut pass, &hillshade_batches);
                    }
                }
                PainterPass::Precipitation => {
                    // Compute how many particles to draw based on density.
                    let rain = params.state.computed_rain();
                    let snow = params.state.computed_snow();
                    let precip = if rain.enabled { rain } else { snow };
                    let draw_count = precip.particle_count.min(MAX_PARTICLES);
                    if draw_count == 0 {
                        continue;
                    }
                    let index_count = draw_count * 6;

                    // Particle pass (no depth, alpha blended).
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("rustial_pass_precipitation_particles"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: params.color_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            ..Default::default()
                        });
                        pass.set_pipeline(&self.precipitation_pipeline.particle_pipeline);
                        pass.set_bind_group(0, &self.precipitation_uniform_bind_group, &[]);
                        pass.set_vertex_buffer(0, self.precipitation_vertex_buffer.slice(..));
                        pass.set_index_buffer(
                            self.precipitation_index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.draw_indexed(0..index_count, 0, 0..1);
                    }

                    // Vignette overlay (fullscreen triangle).
                    if precip.vignette[0] > 0.001 {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("rustial_pass_precipitation_vignette"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: params.color_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            ..Default::default()
                        });
                        pass.set_pipeline(&self.precipitation_pipeline.vignette_pipeline);
                        pass.set_bind_group(0, &self.precipitation_uniform_bind_group, &[]);
                        pass.draw(0..3, 0..1);
                    }
                }
                PainterPass::RasterParticle => {
                    let rp = params.state.computed_raster_particle();
                    if !rp.enabled {
                        continue;
                    }
                    let particle_count = rp.particle_count;
                    let src = self.raster_particle_ping;
                    let dst = 1 - src;

                    // Sub-pass 1: Fade — read trail[src], write trail[dst].
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("rustial_rp_fade"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &self.raster_particle_trail_views[dst],
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            ..Default::default()
                        });
                        pass.set_pipeline(&self.raster_particle_pipeline.fade_pipeline);
                        pass.set_bind_group(0, &self.raster_particle_uniform_bg, &[]);
                        pass.set_bind_group(1, &self.raster_particle_trail_bgs[src], &[]);
                        pass.draw(0..3, 0..1);
                    }

                    // Sub-pass 2: Draw — render particles onto trail[dst].
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("rustial_rp_draw"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &self.raster_particle_trail_views[dst],
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            ..Default::default()
                        });
                        pass.set_pipeline(&self.raster_particle_pipeline.draw_pipeline);
                        pass.set_bind_group(0, &self.raster_particle_uniform_bg, &[]);
                        pass.set_bind_group(1, &self.raster_particle_velocity_bg, &[]);
                        pass.set_bind_group(2, &self.raster_particle_storage_ro_bg, &[]);
                        pass.draw(0..particle_count, 0..1);
                    }

                    // Sub-pass 3: Advect — compute shader advances positions.
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("rustial_rp_advect"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&self.raster_particle_pipeline.advect_pipeline);
                        pass.set_bind_group(0, &self.raster_particle_uniform_bg, &[]);
                        pass.set_bind_group(1, &self.raster_particle_velocity_bg, &[]);
                        pass.set_bind_group(2, &self.raster_particle_storage_rw_bg, &[]);
                        let workgroups = particle_count.div_ceil(64);
                        pass.dispatch_workgroups(workgroups, 1, 1);
                    }

                    // Sub-pass 4: Composite — blit trail[dst] onto the scene.
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("rustial_rp_composite"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: params.color_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            ..Default::default()
                        });
                        pass.set_pipeline(&self.raster_particle_pipeline.composite_pipeline);
                        pass.set_bind_group(0, &self.raster_particle_uniform_bg, &[]);
                        pass.set_bind_group(1, &self.raster_particle_composite_bgs[dst], &[]);
                        pass.draw(0..3, 0..1);
                    }

                    // Flip ping-pong.
                    self.raster_particle_ping = dst;
                }
            }
        }

        if !construction_grids.is_empty() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rustial_pass_construction_grid"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: params.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &self.construction_grid_view_bind_group, &[]);
            for layer_id in &construction_grids {
                let Some(cached) = self.construction_grid_cache.get(layer_id) else {
                    continue;
                };
                pass.set_pipeline(self.construction_grid_pipeline.pipeline(cached.depth));
                pass.set_bind_group(1, &cached.bind_group, &[]);
                pass.draw(0..6, 0..1);
            }
        }

        if !visible_halo_overlays.is_empty() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("rustial_pass_halo_overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: params.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            self.render_halo_overlays(&mut pass, &visible_halo_overlays);
        }

        // ?? 7. Submit ???????????????????????????????????????????????????
        params.queue.submit(std::iter::once(encoder.finish()));

        self.prune_height_texture_cache(terrain_meshes);
        self.prune_terrain_tile_bind_cache(terrain_meshes);
        self.prune_drape_tile_cache(terrain_meshes);
        self.prune_grid_scalar_overlay_cache(&grid_scalar_overlays);
        self.prune_grid_extrusion_overlay_cache(&grid_extrusion_overlays);
        self.prune_column_overlay_cache(&column_overlays);
        self.prune_point_cloud_overlay_cache(&point_cloud_overlays);
        self.prune_marker_overlay_cache(&marker_overlays);
        self.prune_agent_overlay_cache(&agent_overlays);
        self.prune_halo_overlay_cache(&halo_overlays);
        self.construction_grid_cache.retain(|layer_id, _| {
            visualization.iter().any(|overlay| {
                matches!(
                    overlay,
                    VisualizationOverlay::ConstructionGrid { layer_id: id, .. } if id == layer_id
                )
            })
        });
        self.prune_model_cache_to_budget();

        // ?? 8. Atlas end-of-frame eviction ??????????????????????????????
        let tile_count_before = self.tile_atlas.len();
        self.tile_atlas.end_frame();
        if self.tile_atlas.len() != tile_count_before {
            self.tile_batch_cache_key = None;
        }
        self.hillshade_atlas.end_frame();
    }

    // -- Batched tile rendering -------------------------------------------

    /// Issue one `draw_indexed` per atlas page that has visible tile geometry.
    fn render_tile_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [TilePageBatches],
        ground_translucent: bool,
    ) {
        pass.set_bind_group(0, &self.uniform_bind_group, &[]);
        let opaque_pipeline = if ground_translucent {
            &self.tile_pipeline.translucent_pipeline
        } else {
            &self.tile_pipeline.pipeline
        };

        for (page_idx, batch) in batches.iter().enumerate() {
            let bg = match self.page_bind_groups.get(page_idx) {
                Some(bg) => bg,
                None => continue,
            };

            if let Some(batch) = batch.opaque.as_ref() {
                pass.set_pipeline(opaque_pipeline);
                pass.set_bind_group(1, bg, &[]);
                pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
                pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..batch.index_count, 0, 0..1);
            }

            if let Some(batch) = batch.translucent.as_ref() {
                pass.set_pipeline(&self.tile_pipeline.translucent_pipeline);
                pass.set_bind_group(1, bg, &[]);
                pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
                pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..batch.index_count, 0, 0..1);
            }
        }
    }

    fn render_grid_scalar_overlays<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        overlays: &[&'a VisualizationOverlay],
    ) {
        pass.set_pipeline(&self.grid_scalar_pipeline.pipeline);
        pass.set_bind_group(0, &self.grid_scalar_uniform_bind_group, &[]);

        for overlay in overlays {
            let VisualizationOverlay::GridScalar { layer_id, .. } = overlay else {
                continue;
            };
            let Some(cached) = self.grid_scalar_overlay_cache.get(layer_id) else {
                continue;
            };
            pass.set_bind_group(1, &cached.bind_group, &[]);
            pass.set_vertex_buffer(0, cached.vertex_buffer.slice(..));
            pass.set_index_buffer(cached.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..cached.index_count, 0, 0..1);
        }
    }

    fn render_grid_extrusion_overlays<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        overlays: &[&'a VisualizationOverlay],
    ) {
        pass.set_pipeline(&self.grid_extrusion_pipeline.pipeline);
        pass.set_bind_group(0, &self.grid_extrusion_uniform_bind_group, &[]);

        for overlay in overlays {
            let VisualizationOverlay::GridExtrusion { layer_id, .. } = overlay else {
                continue;
            };
            let Some(cached) = self.grid_extrusion_overlay_cache.get(layer_id) else {
                continue;
            };
            pass.set_vertex_buffer(0, cached.vertex_buffer.slice(..));
            pass.set_index_buffer(cached.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..cached.index_count, 0, 0..1);
        }
    }

    fn render_column_overlays<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        overlays: &[&'a VisualizationOverlay],
    ) {
        let Some(mesh) = self.shared_column_mesh.as_ref() else {
            return;
        };

        pass.set_pipeline(&self.column_pipeline.pipeline);
        pass.set_bind_group(0, &self.column_uniform_bind_group, &[]);

        for overlay in overlays {
            let VisualizationOverlay::Columns { layer_id, .. } = overlay else {
                continue;
            };
            let Some(cached) = self.column_overlay_cache.get(layer_id) else {
                continue;
            };
            if cached.instance_count == 0 {
                continue;
            }
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_vertex_buffer(1, cached.instance_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..cached.instance_count);
        }
    }

    /// Render every mobile-agent layer: one draw call per (layer, shape)
    /// bucket -- at most 3 draw calls per layer regardless of how many
    /// agents or distinct kinds it holds.
    fn render_agent_overlays<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        overlays: &[&'a VisualizationOverlay],
    ) {
        let Some(meshes) = self.shared_agent_meshes.as_ref() else {
            return;
        };

        pass.set_pipeline(&self.agent_pipeline.pipeline);
        pass.set_bind_group(0, &self.agent_uniform_bind_group, &[]);

        for overlay in overlays {
            let VisualizationOverlay::Agents { layer_id, .. } = overlay else {
                continue;
            };
            let Some(layer) = self.agent_overlay_cache.get(layer_id) else {
                continue;
            };
            for shape in AgentShape::ALL {
                let Some(bucket) = layer.buckets.get(&shape) else {
                    continue;
                };
                if bucket.instance_count == 0 {
                    continue;
                }
                let mesh = meshes.mesh(shape);
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_vertex_buffer(1, bucket.instance_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.instance_count);
            }
        }
    }

    fn render_point_cloud_overlays<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        overlays: &[&'a VisualizationOverlay],
    ) {
        let Some(mesh) = self.shared_column_mesh.as_ref() else {
            return;
        };

        pass.set_pipeline(&self.column_pipeline.pipeline);
        pass.set_bind_group(0, &self.column_uniform_bind_group, &[]);

        for overlay in overlays {
            let VisualizationOverlay::Points { layer_id, .. } = overlay else {
                continue;
            };
            let Some(cached) = self.point_cloud_overlay_cache.get(layer_id) else {
                continue;
            };
            if cached.instance_count == 0 {
                continue;
            }
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_vertex_buffer(1, cached.instance_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..cached.instance_count);
        }
    }

    fn render_marker_overlays<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        overlays: &[&'a VisualizationOverlay],
    ) {
        for marker_pass in [
            MarkerRenderPass::DepthTestOpaque,
            MarkerRenderPass::DepthBiasOpaque,
            MarkerRenderPass::DepthTestBlend,
            MarkerRenderPass::DepthBiasBlend,
            MarkerRenderPass::AlwaysOnTop,
        ] {
            let mut pipeline_set = false;
            for overlay in overlays {
                let VisualizationOverlay::Markers { layer_id, .. } = overlay else {
                    continue;
                };
                let Some(cached) = self.marker_overlay_cache.get(layer_id) else {
                    continue;
                };
                let Some(geometry) = cached.geometry(marker_pass) else {
                    continue;
                };
                if !pipeline_set {
                    pass.set_pipeline(self.marker_pipeline.pipeline(marker_pass));
                    pass.set_bind_group(0, &self.marker_uniform_bind_group, &[]);
                    pipeline_set = true;
                }
                pass.set_vertex_buffer(0, geometry.vertex_buffer.slice(..));
                pass.set_index_buffer(geometry.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..geometry.index_count, 0, 0..1);
            }
        }
    }

    fn render_halo_overlays<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        overlays: &[&'a VisualizationOverlay],
    ) {
        let Some(mesh) = self.shared_halo_mesh.as_ref() else {
            return;
        };

        for halo_pass in [
            HaloRenderPass::DepthTest,
            HaloRenderPass::DepthBias,
            HaloRenderPass::AlwaysOnTop,
        ] {
            let mut pipeline_set = false;
            for overlay in overlays {
                let VisualizationOverlay::Halos { layer_id, .. } = overlay else {
                    continue;
                };
                let Some(cached) = self.halo_overlay_cache.get(layer_id) else {
                    continue;
                };
                let Some(bucket) = cached.bucket(halo_pass) else {
                    continue;
                };
                if bucket.instance_count == 0 {
                    continue;
                }
                if !pipeline_set {
                    pass.set_pipeline(self.halo_pipeline.pipeline(halo_pass));
                    pass.set_bind_group(0, &self.halo_uniform_bind_group, &[]);
                    pipeline_set = true;
                }
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_vertex_buffer(1, bucket.instance_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..bucket.instance_count);
            }
        }
    }

    // -- Batched terrain rendering ----------------------------------------

    /// Issue one `draw_indexed` per atlas page that has terrain geometry.
    fn render_terrain_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<TerrainBatch>],
        ground_translucent: bool,
    ) {
        pass.set_pipeline(self.terrain_pipeline.select(ground_translucent));
        pass.set_bind_group(0, &self.terrain_uniform_bind_group, &[]);

        for (page_idx, batch) in batches.iter().enumerate() {
            let batch = match batch {
                Some(b) => b,
                None => continue,
            };
            let bg = match self.page_terrain_bind_groups.get(page_idx) {
                Some(bg) => bg,
                None => continue,
            };

            pass.set_bind_group(1, bg, &[]);
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    /// Issue one `draw_indexed` per terrain batch into the renderer-owned
    /// depth / coordinate buffers.
    fn render_terrain_data_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<TerrainBatch>],
    ) {
        pass.set_pipeline(&self.terrain_data_pipeline.pipeline);
        pass.set_bind_group(0, &self.terrain_data_uniform_bind_group, &[]);

        for batch in batches.iter().flatten() {
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    // -- Batched hillshade rendering -------------------------------------

    /// Issue one `draw_indexed` per atlas page that has hillshade geometry.
    fn render_hillshade_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<HillshadeBatch>],
    ) {
        pass.set_pipeline(&self.hillshade_pipeline.pipeline);
        pass.set_bind_group(0, &self.hillshade_uniform_bind_group, &[]);

        for (page_idx, batch) in batches.iter().enumerate() {
            let batch = match batch {
                Some(b) => b,
                None => continue,
            };
            let bg = match self.page_hillshade_bind_groups.get(page_idx) {
                Some(bg) => bg,
                None => continue,
            };

            pass.set_bind_group(1, bg, &[]);
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    // -- Batched vector rendering -----------------------------------------

    /// Draw each non-empty vector layer.  Pipeline state is set lazily on
    /// the first actual draw to avoid overhead when there are no vectors.
    fn render_vector_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<VectorBatchEntry>],
    ) {
        let mut pipeline_set = false;

        for batch in batches.iter().flatten() {
            if !pipeline_set {
                pass.set_pipeline(&self.vector_pipeline.pipeline);
                pass.set_bind_group(0, &self.vector_uniform_bind_group, &[]);
                pipeline_set = true;
            }

            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    /// Draw basic symbol markers with the non-depth-writing marker pipeline
    /// so each layer's fill quad paints over its own coplanar halo quad.
    fn render_symbol_marker_batches<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        let mut batches = self
            .cached_symbol_marker_batches
            .iter()
            .flatten()
            .peekable();
        if batches.peek().is_none() {
            return;
        }
        pass.set_pipeline(&self.vector_pipeline.symbol_marker_pipeline);
        pass.set_bind_group(0, &self.vector_uniform_bind_group, &[]);
        for batch in batches {
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    // -- Batched fill rendering -------------------------------------------

    /// Draw each non-empty fill layer with per-batch fill params.
    fn render_fill_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<FillBatchEntry>],
    ) {
        for batch in batches.iter().flatten() {
            pass.set_pipeline(&self.fill_pipeline.pipeline);
            // Each batch has its own bind group (view-proj + fill params).
            pass.set_bind_group(0, &batch.bind_group, &[]);
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    // -- Batched fill-pattern rendering ------------------------------------

    /// Draw each non-empty fill-pattern layer with texture sampling.
    fn render_fill_pattern_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<FillPatternBatchEntry>],
    ) {
        for batch in batches.iter().flatten() {
            pass.set_pipeline(&self.fill_pattern_pipeline.pipeline);
            pass.set_bind_group(0, &batch.uniform_bind_group, &[]);
            pass.set_bind_group(1, &batch.texture_bind_group, &[]);
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    // -- Batched fill-extrusion rendering ---------------------------------

    /// Draw each non-empty fill-extrusion layer with per-face lighting.
    fn render_fill_extrusion_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<FillExtrusionBatchEntry>],
    ) {
        let mut pipeline_set = false;

        for batch in batches.iter().flatten() {
            if !pipeline_set {
                pass.set_pipeline(&self.fill_extrusion_pipeline.pipeline);
                pass.set_bind_group(0, &self.fill_extrusion_uniform_bind_group, &[]);
                pass.set_bind_group(1, &self.shadow_receiver_bind_group, &[]);
                pipeline_set = true;
            }

            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    fn render_line_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<LineBatchEntry>],
        on_top_pass: bool,
    ) {
        let mut active_policy = None;

        for batch in batches.iter().flatten() {
            if (batch.depth_policy == OverlayDepthPolicy::AlwaysOnTop) != on_top_pass {
                continue;
            }
            if active_policy != Some(batch.depth_policy) {
                pass.set_pipeline(self.line_pipeline.pipeline(batch.depth_policy));
                pass.set_bind_group(0, &self.line_uniform_bind_group, &[]);
                active_policy = Some(batch.depth_policy);
            }
            // Dash/gap/cap style differs per layer, so group 1 is rebound
            // for every batch.
            pass.set_bind_group(1, &batch.style_bind_group, &[]);

            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    fn render_line_pattern_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<LinePatternBatchEntry>],
        on_top_pass: bool,
    ) {
        for batch in batches.iter().flatten() {
            if (batch.depth_policy == OverlayDepthPolicy::AlwaysOnTop) != on_top_pass {
                continue;
            }
            pass.set_pipeline(self.line_pattern_pipeline.pipeline(batch.depth_policy));
            pass.set_bind_group(0, &batch.uniform_bind_group, &[]);
            pass.set_bind_group(1, &batch.texture_bind_group, &[]);
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    fn render_circle_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<CircleBatchEntry>],
    ) {
        let mut pipeline_set = false;

        for batch in batches.iter().flatten() {
            if !pipeline_set {
                pass.set_pipeline(&self.circle_pipeline.pipeline);
                pass.set_bind_group(0, &self.circle_uniform_bind_group, &[]);
                pipeline_set = true;
            }

            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    fn render_heatmap_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        batches: &'a [Option<HeatmapBatchEntry>],
    ) {
        let mut pipeline_set = false;

        for batch in batches.iter().flatten() {
            if !pipeline_set {
                pass.set_pipeline(&self.heatmap_pipeline.pipeline);
                pass.set_bind_group(0, &self.heatmap_uniform_bind_group, &[]);
                pipeline_set = true;
            }

            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    // -- Image overlay batches ---------------------------------------------

    /// Build GPU batches for image overlays.  Reuses textures and bind
    /// groups from the previous frame when the overlay data has not
    /// changed (Arc pointer identity) or when only the geometry moved
    /// (same dimensions → `write_texture` instead of recreating).
    fn build_image_overlay_batches(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlays: &[rustial_engine::layers::ImageOverlayData],
        camera_origin: glam::DVec3,
    ) {
        // Take the old cache so we can harvest reusable entries.
        let mut old_cache: Vec<CachedImageOverlayBatch> =
            std::mem::take(&mut self.cached_image_overlay_batches);

        for overlay in overlays {
            if overlay.width == 0 || overlay.height == 0 || overlay.data.is_empty() {
                continue;
            }

            let data_arc_ptr = Arc::as_ptr(&overlay.data) as usize;

            // Try to find a matching cached entry (by layer id).
            let cached_idx = old_cache
                .iter()
                .position(|c| c.layer_id == overlay.layer_id);

            // Corner UVs: [top-left, top-right, bottom-right, bottom-left]
            let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
            let vertices: Vec<ImageOverlayVertex> = overlay
                .corners
                .iter()
                .zip(uvs.iter())
                .map(|(corner, uv)| {
                    let rel = [
                        (corner[0] - camera_origin.x) as f32,
                        (corner[1] - camera_origin.y) as f32,
                        (corner[2] - camera_origin.z) as f32,
                    ];
                    ImageOverlayVertex {
                        position: rel,
                        uv: *uv,
                        opacity: overlay.opacity,
                    }
                })
                .collect();
            let indices: Vec<u32> = vec![0, 1, 2, 0, 2, 3];

            if let Some(idx) = cached_idx {
                let mut cached = old_cache.remove(idx);

                // Always rebuild vertex/index (positions may have changed).
                cached.vertex_buffer =
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("image_overlay_vb"),
                        contents: bytemuck::cast_slice(&vertices),
                        usage: wgpu::BufferUsages::VERTEX,
                    });
                cached.index_buffer =
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("image_overlay_ib"),
                        contents: bytemuck::cast_slice(&indices),
                        usage: wgpu::BufferUsages::INDEX,
                    });

                // If data pointer is identical, skip texture re-upload.
                if cached.data_arc_ptr != data_arc_ptr {
                    if cached.tex_dimensions == (overlay.width, overlay.height) {
                        // Same dimensions → write_texture (no reallocation).
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &cached.texture,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            &overlay.data,
                            wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(overlay.width * 4),
                                rows_per_image: Some(overlay.height),
                            },
                            wgpu::Extent3d {
                                width: overlay.width,
                                height: overlay.height,
                                depth_or_array_layers: 1,
                            },
                        );
                    } else {
                        // Dimensions changed → recreate texture + bind group.
                        let (texture, texture_view, texture_bind_group) =
                            self.create_overlay_texture(device, queue, overlay);
                        cached.texture = texture;
                        cached._texture_view = texture_view;
                        cached.texture_bind_group = texture_bind_group;
                        cached.tex_dimensions = (overlay.width, overlay.height);
                    }
                    cached.data_arc_ptr = data_arc_ptr;
                }

                self.cached_image_overlay_batches.push(cached);
            } else {
                // New overlay — full creation.
                let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("image_overlay_vb"),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("image_overlay_ib"),
                    contents: bytemuck::cast_slice(&indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
                let (texture, texture_view, texture_bind_group) =
                    self.create_overlay_texture(device, queue, overlay);

                self.cached_image_overlay_batches
                    .push(CachedImageOverlayBatch {
                        vertex_buffer,
                        index_buffer,
                        texture,
                        _texture_view: texture_view,
                        texture_bind_group,
                        layer_id: overlay.layer_id,
                        tex_dimensions: (overlay.width, overlay.height),
                        data_arc_ptr,
                    });
            }
        }
        // old_cache entries not matched are dropped (stale overlays).
    }

    /// Create a new GPU texture + bind group for an image overlay.
    fn create_overlay_texture(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        overlay: &rustial_engine::layers::ImageOverlayData,
    ) -> (wgpu::Texture, wgpu::TextureView, wgpu::BindGroup) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("image_overlay_tex"),
            size: wgpu::Extent3d {
                width: overlay.width,
                height: overlay.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &overlay.data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(overlay.width * 4),
                rows_per_image: Some(overlay.height),
            },
            wgpu::Extent3d {
                width: overlay.width,
                height: overlay.height,
                depth_or_array_layers: 1,
            },
        );
        let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let texture_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("image_overlay_tex_bg"),
            layout: &self.image_overlay_pipeline.texture_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        (texture, texture_view, texture_bind_group)
    }

    /// Draw all cached image overlay batches.
    fn render_image_overlay_batches<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        if self.cached_image_overlay_batches.is_empty() {
            return;
        }
        pass.set_pipeline(&self.image_overlay_pipeline.pipeline);
        pass.set_bind_group(0, &self.image_overlay_uniform_bind_group, &[]);
        for batch in &self.cached_image_overlay_batches {
            pass.set_bind_group(1, &batch.texture_bind_group, &[]);
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..6, 0, 0..1);
        }
    }

    fn build_symbol_icon_batches(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        symbols: &[rustial_engine::symbols::PlacedSymbol],
        camera_origin: DVec3,
    ) {
        let cache_key = SymbolIconBatchCacheKey::new(
            symbols,
            camera_origin,
            self.symbol_icon_provider_revision,
        );
        if self.symbol_icon_batch_cache_key.as_ref() == Some(&cache_key) {
            return;
        }

        let occlusion_symbols = symbols_for_occlusion(symbols);
        let (normal_batches, mut used_texture_keys) =
            self.build_symbol_icon_batches_for(device, queue, symbols, camera_origin);
        let (occlusion_batches, occlusion_texture_keys) =
            self.build_symbol_icon_batches_for(device, queue, &occlusion_symbols, camera_origin);
        used_texture_keys.extend(occlusion_texture_keys);
        self.cached_symbol_icon_textures
            .retain(|key, _| used_texture_keys.contains(key));
        self.cached_symbol_icon_batches = normal_batches;
        self.cached_occlusion_symbol_icon_batches = occlusion_batches;
        self.symbol_icon_batch_cache_key = Some(cache_key);
    }

    fn build_symbol_icon_batches_for(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        symbols: &[rustial_engine::symbols::PlacedSymbol],
        camera_origin: DVec3,
    ) -> (
        Vec<CachedSymbolIconBatch>,
        std::collections::HashSet<SymbolIconTextureKey>,
    ) {
        let mut groups = Vec::<(
            SymbolIconTextureKey,
            Vec<(&rustial_engine::symbols::PlacedSymbol, &SymbolIconTexture)>,
        )>::new();
        for symbol in symbols {
            if !symbol.visible || symbol.opacity <= 0.0 {
                continue;
            }
            let Some(icon_id) = symbol.icon_image.as_deref() else {
                continue;
            };
            let Some(icon) = self.symbol_icon_provider.get(icon_id) else {
                if self.missing_symbol_icon_ids.insert(icon_id.to_owned()) {
                    log::warn!(
                        "Placed symbol references unregistered icon image `{icon_id}`; register it with `set_symbol_icon_provider`"
                    );
                }
                continue;
            };
            self.missing_symbol_icon_ids.remove(icon_id);
            let key = SymbolIconTextureKey {
                data_ptr: Arc::as_ptr(&icon.image.data) as usize,
                width: icon.image.width,
                height: icon.image.height,
                sdf: icon.sdf,
            };
            if let Some((last_key, last_group)) = groups.last_mut() {
                if *last_key == key {
                    last_group.push((symbol, icon));
                    continue;
                }
            }
            groups.push((key, vec![(symbol, icon)]));
        }

        let mut next_batches = Vec::with_capacity(groups.len());
        let mut used_texture_keys = std::collections::HashSet::new();

        for (key, icon_symbols) in groups {
            let Some(build) = build_symbol_icon_vertices(&icon_symbols, camera_origin) else {
                continue;
            };
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("symbol_icon_batch_vb"),
                contents: bytemuck::cast_slice(&build.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("symbol_icon_batch_ib"),
                contents: bytemuck::cast_slice(&build.indices),
                usage: wgpu::BufferUsages::INDEX,
            });

            let icon = icon_symbols[0].1;
            let texture = self
                .cached_symbol_icon_textures
                .entry(key)
                .or_insert_with(|| {
                    let format = if key.sdf {
                        wgpu::TextureFormat::Rgba8Unorm
                    } else {
                        wgpu::TextureFormat::Rgba8UnormSrgb
                    };
                    let texture = device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("symbol_icon_texture"),
                        size: wgpu::Extent3d {
                            width: icon.image.width,
                            height: icon.image.height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                        view_formats: &[],
                    });
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        &icon.image.data,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(icon.image.width * 4),
                            rows_per_image: Some(icon.image.height),
                        },
                        wgpu::Extent3d {
                            width: icon.image.width,
                            height: icon.image.height,
                            depth_or_array_layers: 1,
                        },
                    );
                    let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("symbol_icon_texture_bg"),
                        layout: &self.symbol_icon_pipeline.texture_bind_group_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&texture_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(&self.sampler),
                            },
                        ],
                    });
                    Arc::new(CachedSymbolIconTexture {
                        _texture: texture,
                        _texture_view: texture_view,
                        bind_group,
                    })
                })
                .clone();
            used_texture_keys.insert(key);
            next_batches.push(CachedSymbolIconBatch {
                vertex_buffer,
                index_buffer,
                index_count: build.indices.len() as u32,
                texture,
            });
        }

        (next_batches, used_texture_keys)
    }

    fn render_symbol_icon_batches<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        occlusion_fallback: bool,
    ) {
        let batches = if occlusion_fallback {
            &self.cached_occlusion_symbol_icon_batches
        } else {
            &self.cached_symbol_icon_batches
        };
        if batches.is_empty() {
            return;
        }
        let pipeline = if occlusion_fallback {
            &self.symbol_icon_pipeline.occlusion_pipeline
        } else {
            &self.symbol_icon_pipeline.pipeline
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.symbol_uniform_bind_group, &[]);
        for batch in batches {
            pass.set_bind_group(1, &batch.texture.bind_group, &[]);
            pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
            pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..batch.index_count, 0, 0..1);
        }
    }

    fn render_symbol_batch<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        occlusion_fallback: bool,
    ) {
        let batch = match if occlusion_fallback {
            &self.cached_occlusion_symbol_batch
        } else {
            &self.cached_symbol_batch
        } {
            Some(b) => b,
            None => return,
        };
        let atlas_bg = match &self.symbol_atlas_bind_group {
            Some(bg) => bg,
            None => return,
        };

        let pipeline = if occlusion_fallback {
            &self.symbol_pipeline.occlusion_pipeline
        } else {
            &self.symbol_pipeline.pipeline
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.symbol_uniform_bind_group, &[]);
        pass.set_bind_group(1, atlas_bg, &[]);
        pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
        pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..batch.index_count, 0, 0..1);
    }

    fn model_asset_id(&self, asset: &ModelAsset) -> Option<ModelAssetCacheId> {
        self.model_assets
            .iter()
            .position(|cached| cached.ptr_eq(asset))
    }

    fn intern_model_asset(&mut self, asset: &ModelAsset) -> ModelAssetCacheId {
        if let Some(index) = self.model_asset_id(asset) {
            return index;
        }
        self.model_assets.push(asset.clone());
        self.model_assets.len() - 1
    }

    fn render_models<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, draws: &[PreparedModelDraw]) {
        let Some(cached_transforms) = &self.cached_model_transforms else {
            return;
        };
        if cached_transforms.draw_count != draws.len() {
            return;
        }
        pass.set_bind_group(0, &self.model_uniform_bind_group, &[]);
        pass.set_bind_group(2, &self.shadow_receiver_bind_group, &[]);

        let mut opaque: Vec<usize> = (0..draws.len())
            .filter(|&index| !matches!(draws[index].material().alpha_mode, AlphaMode::Blend))
            .collect();
        let mut blend: Vec<usize> = (0..draws.len())
            .filter(|&index| matches!(draws[index].material().alpha_mode, AlphaMode::Blend))
            .collect();
        blend.sort_by(|&a, &b| {
            let center_a = draws[a].bounds.min + (draws[a].bounds.max - draws[a].bounds.min) * 0.5;
            let center_b = draws[b].bounds.min + (draws[b].bounds.max - draws[b].bounds.min) * 0.5;
            center_b
                .length_squared()
                .total_cmp(&center_a.length_squared())
        });
        opaque.extend(blend);
        for draw_index in opaque {
            let draw = &draws[draw_index];
            let Some(asset_id) = self.model_asset_id(&draw.asset) else {
                continue;
            };
            let geometry_key = ModelGeometryCacheKey {
                asset: asset_id,
                geometry: draw.geometry,
                primitive: draw.primitive,
            };
            let material_key = ModelMaterialCacheKey {
                asset: asset_id,
                material: draw.primitive().material,
            };
            let Some(geometry) = self.model_geometry_cache.get(&geometry_key) else {
                continue;
            };
            let Some(material) = self.model_material_cache.get(&material_key) else {
                continue;
            };
            let draw_material = draw.material();
            pass.set_pipeline(
                self.model_pipeline
                    .pipeline_for(draw_material.alpha_mode, draw_material.double_sided),
            );
            pass.set_bind_group(
                1,
                &cached_transforms.bind_group,
                &[(draw_index * cached_transforms.stride) as u32],
            );
            pass.set_bind_group(3, &material.bind_group, &[]);
            pass.set_vertex_buffer(0, geometry.vertex_buffer.slice(..));
            pass.set_index_buffer(geometry.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..geometry.index_count, 0, 0..1);
        }
    }

    /// Cache all primitive geometry referenced by prepared model draws.
    pub fn cache_model_geometries(&mut self, device: &wgpu::Device, draws: &[PreparedModelDraw]) {
        for draw in draws {
            let asset_id = self.intern_model_asset(&draw.asset);
            let key = ModelGeometryCacheKey {
                asset: asset_id,
                geometry: draw.geometry,
                primitive: draw.primitive,
            };
            if let Some(cached) = self.model_geometry_cache.get_mut(&key) {
                cached.last_used_epoch = self.model_cache_epoch;
                continue;
            }
            let primitive = draw.primitive();
            let vertices = build_model_vertices(primitive, draw.material());
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cached_model_primitive_vb"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cached_model_primitive_ib"),
                contents: bytemuck::cast_slice(&primitive.indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            let gpu_bytes = vertices.len() * std::mem::size_of::<ModelVertex>()
                + primitive.indices.len() * std::mem::size_of::<u32>();
            self.model_geometry_cache.insert(
                key,
                CachedModelGeometry {
                    vertex_buffer,
                    index_buffer,
                    index_count: primitive.indices.len() as u32,
                    gpu_bytes,
                    last_used_epoch: self.model_cache_epoch,
                },
            );
            self.model_geometry_cache_bytes =
                self.model_geometry_cache_bytes.saturating_add(gpu_bytes);
        }
    }

    fn cache_model_images(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        draws: &[PreparedModelDraw],
    ) {
        let mut keys = Vec::new();
        for draw in draws {
            let Some(asset_id) = self.model_asset_id(&draw.asset) else {
                continue;
            };
            for texture in model_material_textures(draw.material())
                .into_iter()
                .flatten()
            {
                keys.push(ModelImageCacheKey {
                    asset: asset_id,
                    image: texture.image,
                });
            }
        }
        keys.sort_unstable();
        keys.dedup();
        for key in keys {
            if let Some(cached) = self.model_image_cache.get_mut(&key) {
                cached.last_used_epoch = self.model_cache_epoch;
                continue;
            }
            let image = &self.model_assets[key.asset].images()[key.image.index()];
            let texture = upload_model_image(device, queue, image);
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let gpu_bytes = image.width.saturating_mul(image.height).saturating_mul(4) as usize;
            self.model_image_cache.insert(
                key,
                CachedModelImage {
                    _texture: texture,
                    view,
                    gpu_bytes,
                    last_used_epoch: self.model_cache_epoch,
                },
            );
            self.model_image_cache_bytes = self.model_image_cache_bytes.saturating_add(gpu_bytes);
        }
    }

    /// Cache material uniforms and bind groups referenced by prepared draws.
    pub fn cache_model_materials(&mut self, device: &wgpu::Device, draws: &[PreparedModelDraw]) {
        for draw in draws {
            let Some(asset_id) = self.model_asset_id(&draw.asset) else {
                continue;
            };
            let material_id = draw.primitive().material;
            let key = ModelMaterialCacheKey {
                asset: asset_id,
                material: material_id,
            };
            if let Some(cached) = self.model_material_cache.get_mut(&key) {
                cached.last_used_epoch = self.model_cache_epoch;
                continue;
            }
            let material = draw.material();
            let image_keys: Vec<_> = model_material_textures(material)
                .into_iter()
                .flatten()
                .map(|texture| ModelImageCacheKey {
                    asset: asset_id,
                    image: texture.image,
                })
                .collect();
            let uniform = build_material_uniform(material);
            let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("model_material_ubo"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let texture_view = |texture: Option<rustial_engine::ModelTexture>| {
                texture
                    .and_then(|texture| {
                        self.model_image_cache
                            .get(&ModelImageCacheKey {
                                asset: asset_id,
                                image: texture.image,
                            })
                            .map(|image| &image.view)
                    })
                    .unwrap_or(&self.model_placeholder_texture_view)
            };
            let views = [
                texture_view(material.base_color_texture),
                texture_view(material.normal_texture),
                texture_view(material.metallic_roughness_texture),
                texture_view(material.occlusion_texture),
                texture_view(material.emissive_texture),
                texture_view(material.ambient_texture),
                texture_view(material.specular_texture),
                texture_view(material.shininess_texture),
                texture_view(material.opacity_texture),
            ];
            let mut entries = vec![wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }];
            entries.extend(
                views
                    .iter()
                    .enumerate()
                    .map(|(index, view)| wgpu::BindGroupEntry {
                        binding: index as u32 + 1,
                        resource: wgpu::BindingResource::TextureView(view),
                    }),
            );
            entries.push(wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::Sampler(&self.model_material_sampler),
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("model_material_bg"),
                layout: &self.model_pipeline.material_bind_group_layout,
                entries: &entries,
            });
            let gpu_bytes = std::mem::size_of::<MaterialUniform>();
            self.model_material_cache.insert(
                key,
                CachedModelMaterial {
                    _uniform_buffer: uniform_buffer,
                    bind_group,
                    image_keys,
                    gpu_bytes,
                    last_used_epoch: self.model_cache_epoch,
                },
            );
            self.model_material_cache_bytes =
                self.model_material_cache_bytes.saturating_add(gpu_bytes);
        }
    }

    /// Configure byte budgets for cached model geometry, materials, and images.
    pub fn set_model_cache_budgets(
        &mut self,
        geometry_budget_bytes: usize,
        material_budget_bytes: usize,
        image_budget_bytes: usize,
    ) {
        self.model_geometry_cache_budget_bytes = geometry_budget_bytes;
        self.model_material_cache_budget_bytes = material_budget_bytes;
        self.model_image_cache_budget_bytes = image_budget_bytes;
        self.prune_model_cache_to_budget();
    }

    /// Return current model-cache memory diagnostics.
    pub fn model_cache_diagnostics(&self) -> ModelCacheDiagnostics {
        ModelCacheDiagnostics {
            geometry_bytes: self.model_geometry_cache_bytes,
            material_bytes: self.model_material_cache_bytes,
            image_bytes: self.model_image_cache_bytes,
            geometry_budget_bytes: self.model_geometry_cache_budget_bytes,
            material_budget_bytes: self.model_material_cache_budget_bytes,
            image_budget_bytes: self.model_image_cache_budget_bytes,
            geometry_entries: self.model_geometry_cache.len(),
            material_entries: self.model_material_cache.len(),
            image_entries: self.model_image_cache.len(),
            geometry_evictions_last_frame: self.model_geometry_evictions_last_frame,
            material_evictions_last_frame: self.model_material_evictions_last_frame,
            image_evictions_last_frame: self.model_image_evictions_last_frame,
        }
    }

    fn prune_model_cache_to_budget(&mut self) {
        let geometry_candidates: Vec<CacheEvictionCandidate<ModelGeometryCacheKey>> = self
            .model_geometry_cache
            .iter()
            .map(|(key, entry)| CacheEvictionCandidate {
                key: *key,
                last_used_epoch: entry.last_used_epoch,
                bytes: entry.gpu_bytes,
            })
            .collect();
        for key in select_lru_eviction_keys(
            &geometry_candidates,
            self.model_geometry_cache_bytes,
            self.model_geometry_cache_budget_bytes,
        ) {
            if let Some(entry) = self.model_geometry_cache.remove(&key) {
                self.model_geometry_cache_bytes = self
                    .model_geometry_cache_bytes
                    .saturating_sub(entry.gpu_bytes);
                self.model_geometry_evictions_last_frame += 1;
            }
        }
        let material_candidates: Vec<CacheEvictionCandidate<ModelMaterialCacheKey>> = self
            .model_material_cache
            .iter()
            .map(|(key, entry)| CacheEvictionCandidate {
                key: *key,
                last_used_epoch: entry.last_used_epoch,
                bytes: entry.gpu_bytes,
            })
            .collect();
        for key in select_lru_eviction_keys(
            &material_candidates,
            self.model_material_cache_bytes,
            self.model_material_cache_budget_bytes,
        ) {
            if let Some(entry) = self.model_material_cache.remove(&key) {
                self.model_material_cache_bytes = self
                    .model_material_cache_bytes
                    .saturating_sub(entry.gpu_bytes);
                self.model_material_evictions_last_frame += 1;
            }
        }
        let referenced_images: std::collections::HashSet<_> = self
            .model_material_cache
            .values()
            .flat_map(|entry| entry.image_keys.iter().copied())
            .collect();
        let image_candidates: Vec<CacheEvictionCandidate<ModelImageCacheKey>> = self
            .model_image_cache
            .iter()
            .filter(|(key, _)| !referenced_images.contains(key))
            .map(|(key, entry)| CacheEvictionCandidate {
                key: *key,
                last_used_epoch: entry.last_used_epoch,
                bytes: entry.gpu_bytes,
            })
            .collect();
        for key in select_lru_eviction_keys(
            &image_candidates,
            self.model_image_cache_bytes,
            self.model_image_cache_budget_bytes,
        ) {
            if let Some(entry) = self.model_image_cache.remove(&key) {
                self.model_image_cache_bytes =
                    self.model_image_cache_bytes.saturating_sub(entry.gpu_bytes);
                self.model_image_evictions_last_frame += 1;
            }
        }
    }

    fn cache_model_transforms(&mut self, device: &wgpu::Device, draws: &[PreparedModelDraw]) {
        let min_alignment = device.limits().min_uniform_buffer_offset_alignment as usize;
        let stride =
            std::mem::size_of::<ModelTransformUniform>().div_ceil(min_alignment) * min_alignment;
        let fingerprint = Self::model_transform_fingerprint(draws);
        let exact_identity = ModelTransformExactIdentity::new(draws);
        if let Some(cached) = &self.cached_model_transforms {
            if cached.fingerprint == fingerprint
                && cached.draw_count == draws.len()
                && cached.exact_identity == exact_identity
            {
                return;
            }
        }
        let mut bytes = vec![0_u8; stride * draws.len()];
        for (index, draw) in draws.iter().enumerate() {
            let uniform = ModelTransformUniform {
                transform: draw.transform.to_cols_array_2d(),
                normal_matrix: model_normal_matrix(draw.transform).to_cols_array_2d(),
            };
            let offset = index * stride;
            bytes[offset..offset + std::mem::size_of::<ModelTransformUniform>()]
                .copy_from_slice(bytemuck::bytes_of(&uniform));
        }
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("model_draw_transforms"),
            contents: &bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group =
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("model_draw_transform_bg"),
                layout: &self.model_pipeline.model_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(
                            std::mem::size_of::<ModelTransformUniform>() as u64
                        ),
                    }),
                }],
            });
        self.cached_model_transforms = Some(CachedModelTransforms {
            _buffer: buffer,
            bind_group,
            stride,
            draw_count: draws.len(),
            fingerprint,
            exact_identity,
        });
    }

    fn model_transform_fingerprint(draws: &[PreparedModelDraw]) -> u64 {
        let mut fingerprint = draws.len() as u64;
        for draw in draws {
            for value in draw.transform.to_cols_array() {
                fingerprint = fingerprint
                    .rotate_left(5)
                    .wrapping_mul(0x9E3779B1)
                    .wrapping_add(value.to_bits() as u64);
            }
        }
        fingerprint
    }

    // -- Page bind group management ---------------------------------------

    /// Rebuild per-atlas-page bind groups when new atlas pages are created.
    fn rebuild_page_bind_groups(&mut self, device: &wgpu::Device) {
        let tile_pages = self.tile_atlas.page_count();
        while self.page_bind_groups.len() < tile_pages {
            let idx = self.page_bind_groups.len();
            let view = &self.tile_atlas.pages[idx].view;
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("rustial_tile_page_bg_{idx}")),
                layout: &self.tile_pipeline.texture_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            self.page_bind_groups.push(bg);

            let terrain_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("rustial_terrain_page_bg_{idx}")),
                layout: &self.terrain_pipeline.texture_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            self.page_terrain_bind_groups.push(terrain_bg);
        }

        let hillshade_pages = self.hillshade_atlas.page_count();
        while self.page_hillshade_bind_groups.len() < hillshade_pages {
            let idx = self.page_hillshade_bind_groups.len();
            let view = &self.hillshade_atlas.pages[idx].view;
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("rustial_hillshade_page_bg_{idx}")),
                layout: &self.hillshade_pipeline.texture_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            self.page_hillshade_bind_groups.push(bg);
        }
    }

    // -- Shared-grid terrain rendering ------------------------------------

    fn get_or_create_shared_grid(
        &mut self,
        device: &wgpu::Device,
        resolution: u16,
    ) -> &SharedTerrainGridMesh {
        self.shared_terrain_grids
            .entry(resolution)
            .or_insert_with(|| {
                let (vertices, indices) = build_shared_terrain_grid(resolution as usize);
                let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("terrain_grid_vb_{resolution}")),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("terrain_grid_ib_{resolution}")),
                    contents: bytemuck::cast_slice(&indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
                SharedTerrainGridMesh {
                    vertex_buffer: vb,
                    index_buffer: ib,
                    index_count: indices.len() as u32,
                }
            });
        #[allow(clippy::unwrap_used)] // Just inserted above.
        self.shared_terrain_grids.get(&resolution).unwrap()
    }

    fn get_or_create_terrain_tile_bind(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &TerrainMeshData,
        ctx: &TerrainTileBindContext<'_>,
        pipeline_kind: TerrainPipelineKind,
    ) -> Option<()> {
        let TerrainTileBindContext {
            state,
            scene_origin,
            visible_tiles,
        } = *ctx;
        let elevation = mesh.elevation_texture.as_ref()?;
        let key = TerrainTileBindKey {
            tile: mesh.tile,
            pipeline: pipeline_kind,
        };
        let origin_key = exact_scene_origin_key(scene_origin);

        // A textured pass without an atlas slot has nothing valid to sample:
        // drop any stale entry so the draw loop skips this tile instead of
        // sampling whatever slot the old rect pointed at.
        let Some(atlas_uv_rect) = self.terrain_atlas_uv_rect(mesh, visible_tiles, pipeline_kind)
        else {
            self.terrain_tile_bind_cache.remove(&key);
            return None;
        };

        // Check if already cached and valid.
        if let Some(cached) = self.terrain_tile_bind_cache.get(&key) {
            if cached.origin_key == origin_key
                && cached.generation == mesh.generation
                && cached.atlas_uv_rect == atlas_uv_rect
            {
                return Some(());
            }
        }

        // Ensure height texture is cached.
        let tile = mesh.tile;
        let gen = mesh.generation;
        let needs_height = self
            .height_texture_cache
            .get(&tile)
            .is_none_or(|c| c.generation != gen);
        if needs_height {
            let size = wgpu::Extent3d {
                width: elevation.width.max(1),
                height: elevation.height.max(1),
                depth_or_array_layers: 1,
            };
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("height_tex_{:?}", tile)),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&elevation.data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(elevation.width.max(1) * 4),
                    rows_per_image: None,
                },
                size,
            );
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.height_texture_cache.insert(
                tile,
                CachedHeightTexture {
                    generation: gen,
                    view,
                },
            );
        }

        // Build the tile uniform and bind group.
        let tile_uniform =
            build_terrain_tile_uniform(mesh, elevation, state, scene_origin, atlas_uv_rect);

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!(
                "terrain_tile_uniform_{:?}_{:?}",
                mesh.tile, pipeline_kind
            )),
            contents: bytemuck::bytes_of(&tile_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let layout = match pipeline_kind {
            TerrainPipelineKind::Terrain => &self.terrain_pipeline.tile_bind_group_layout,
            TerrainPipelineKind::TerrainData => &self.terrain_data_pipeline.tile_bind_group_layout,
            TerrainPipelineKind::Hillshade => &self.hillshade_pipeline.tile_bind_group_layout,
        };

        // Obtain the height texture view pointer safely.
        let height_view_ref = &self.height_texture_cache.get(&tile)?.view;
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!(
                "terrain_tile_bg_{:?}_{:?}",
                mesh.tile, pipeline_kind
            )),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(height_view_ref),
                },
            ],
        });

        self.terrain_tile_bind_cache.insert(
            key,
            CachedTerrainTileBind {
                _uniform_buffer: uniform_buffer,
                bind_group,
                origin_key,
                generation: mesh.generation,
                atlas_uv_rect,
            },
        );
        Some(())
    }

    /// Atlas UV rect for a shared-grid terrain tile, or `None` when the
    /// textured pass has no resident atlas slot for it yet.
    ///
    /// Mirrors the materialized path in `build_terrain_batches`: tile UVs go
    /// through the (possibly parent-fallback) texture region and then the
    /// atlas slot inset. Both maps are affine, so mapping the two corners
    /// yields a rect the shader can apply with a single `mix`.
    fn terrain_atlas_uv_rect(
        &self,
        mesh: &TerrainMeshData,
        visible_tiles: &[VisibleTile],
        pipeline_kind: TerrainPipelineKind,
    ) -> Option<[f32; 4]> {
        match pipeline_kind {
            // The data pass writes positions only and samples no atlas.
            TerrainPipelineKind::TerrainData => Some([0.0, 0.0, 1.0, 1.0]),
            TerrainPipelineKind::Terrain => {
                let actual =
                    find_terrain_texture_actual(mesh.tile, visible_tiles).unwrap_or(mesh.tile);
                let region = self.tile_atlas.get(&actual)?;
                let texture_region = VisibleTile {
                    target: mesh.tile,
                    actual,
                    data: None,
                    fade_opacity: 1.0,
                }
                .texture_region();
                let [u0, v0] = region.remap_uv(texture_region.u_min, texture_region.v_min);
                let [u1, v1] = region.remap_uv(texture_region.u_max, texture_region.v_max);
                Some([u0, v0, u1, v1])
            }
            // Hillshade rasters are keyed by the terrain tile itself.
            TerrainPipelineKind::Hillshade => {
                let region = self.hillshade_atlas.get(&mesh.tile)?;
                let [u0, v0] = region.remap_uv(0.0, 0.0);
                let [u1, v1] = region.remap_uv(1.0, 1.0);
                Some([u0, v0, u1, v1])
            }
        }
    }

    fn render_shared_terrain_tiles<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        terrain_meshes: &[TerrainMeshData],
        visible_tiles: &[VisibleTile],
        ground_translucent: bool,
    ) {
        pass.set_pipeline(self.terrain_pipeline.select(ground_translucent));
        pass.set_bind_group(0, &self.terrain_uniform_bind_group, &[]);

        for mesh in terrain_meshes {
            let grid = match self.shared_terrain_grids.get(&mesh.grid_resolution) {
                Some(g) => g,
                None => continue,
            };

            if let Some(actual) = find_terrain_texture_actual(mesh.tile, visible_tiles) {
                if let Some(region) = self.tile_atlas.get(&actual) {
                    if let Some(bg) = self.page_terrain_bind_groups.get(region.page) {
                        pass.set_bind_group(1, bg, &[]);
                    }
                }
            }

            let key = TerrainTileBindKey {
                tile: mesh.tile,
                pipeline: TerrainPipelineKind::Terrain,
            };
            if let Some(cached) = self.terrain_tile_bind_cache.get(&key) {
                pass.set_bind_group(2, &cached.bind_group, &[]);
                pass.set_vertex_buffer(0, grid.vertex_buffer.slice(..));
                pass.set_index_buffer(grid.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..grid.index_count, 0, 0..1);
            }
        }
    }

    fn render_shared_terrain_data_tiles<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        _state: &MapState,
        terrain_meshes: &[TerrainMeshData],
    ) {
        pass.set_pipeline(&self.terrain_data_pipeline.pipeline);
        pass.set_bind_group(0, &self.terrain_data_uniform_bind_group, &[]);

        for mesh in terrain_meshes {
            let grid = match self.shared_terrain_grids.get(&mesh.grid_resolution) {
                Some(g) => g,
                None => continue,
            };

            let key = TerrainTileBindKey {
                tile: mesh.tile,
                pipeline: TerrainPipelineKind::TerrainData,
            };
            if let Some(cached) = self.terrain_tile_bind_cache.get(&key) {
                pass.set_bind_group(1, &cached.bind_group, &[]);
                pass.set_vertex_buffer(0, grid.vertex_buffer.slice(..));
                pass.set_index_buffer(grid.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..grid.index_count, 0, 0..1);
            }
        }
    }

    fn render_shared_hillshade_tiles<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        _state: &MapState,
        terrain_meshes: &[TerrainMeshData],
    ) {
        pass.set_pipeline(&self.hillshade_pipeline.pipeline);
        pass.set_bind_group(0, &self.hillshade_uniform_bind_group, &[]);

        for mesh in terrain_meshes {
            let grid = match self.shared_terrain_grids.get(&mesh.grid_resolution) {
                Some(g) => g,
                None => continue,
            };

            if let Some(region) = self.hillshade_atlas.get(&mesh.tile) {
                if let Some(bg) = self.page_hillshade_bind_groups.get(region.page) {
                    pass.set_bind_group(1, bg, &[]);
                }
            }

            let key = TerrainTileBindKey {
                tile: mesh.tile,
                pipeline: TerrainPipelineKind::Hillshade,
            };
            if let Some(cached) = self.terrain_tile_bind_cache.get(&key) {
                pass.set_bind_group(2, &cached.bind_group, &[]);
                pass.set_vertex_buffer(0, grid.vertex_buffer.slice(..));
                pass.set_index_buffer(grid.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..grid.index_count, 0, 0..1);
            }
        }
    }

    // -- Cache pruning ----------------------------------------------------

    fn prune_height_texture_cache(&mut self, terrain_meshes: &[TerrainMeshData]) {
        let live: std::collections::HashSet<TileId> =
            terrain_meshes.iter().map(|m| m.tile).collect();
        self.height_texture_cache
            .retain(|tile, _| live.contains(tile));
    }

    fn prune_terrain_tile_bind_cache(&mut self, terrain_meshes: &[TerrainMeshData]) {
        let live: std::collections::HashSet<TileId> =
            terrain_meshes.iter().map(|m| m.tile).collect();
        self.terrain_tile_bind_cache
            .retain(|key, _| live.contains(&key.tile));
    }

    fn prune_drape_tile_cache(&mut self, terrain_meshes: &[TerrainMeshData]) {
        let live: std::collections::HashSet<TileId> =
            terrain_meshes.iter().map(|m| m.tile).collect();
        self.drape_tile_cache.retain(|tile, _| live.contains(tile));
    }

    // -- Drape (render-to-texture) ----------------------------------------

    /// Compute an orthographic projection that maps the given world-space
    /// AABB (derived from tile geo bounds projected to world meters, relative
    /// to `scene_origin`) into NDC `[-1, +1]`.
    fn compute_drape_ortho(mesh: &TerrainMeshData, scene_origin: glam::DVec3) -> glam::Mat4 {
        use rustial_engine::WebMercator;

        let nw = rustial_engine::tile_to_geo(&mesh.tile);
        let se = rustial_engine::tile_xy_to_geo(
            mesh.tile.zoom,
            mesh.tile.x as f64 + 1.0,
            mesh.tile.y as f64 + 1.0,
        );
        let nw_w = WebMercator::project_clamped(&nw);
        let se_w = WebMercator::project_clamped(&se);

        let left = (nw_w.position.x - scene_origin.x) as f32;
        let right = (se_w.position.x - scene_origin.x) as f32;
        // Note: in Web Mercator, NW has higher Y than SE.
        let bottom = (se_w.position.y - scene_origin.y) as f32;
        let top = (nw_w.position.y - scene_origin.y) as f32;

        glam::camera::rh::proj::directx::orthographic(left, right, bottom, top, -1.0, 1.0)
    }

    /// Create or retrieve a cached drape texture and bind group for a tile.
    fn get_or_create_drape_tile(
        &mut self,
        device: &wgpu::Device,
        tile: TileId,
    ) -> &CachedDrapeTile {
        use crate::pipeline::drape_pipeline::{DRAPE_TEXTURE_FORMAT, DRAPE_TEXTURE_SIZE};
        if !self.drape_tile_cache.contains_key(&tile) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("rustial_drape_tile_tex"),
                size: wgpu::Extent3d {
                    width: DRAPE_TEXTURE_SIZE,
                    height: DRAPE_TEXTURE_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DRAPE_TEXTURE_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rustial_drape_tile_bg"),
                layout: &self.drape_terrain_pipeline.drape_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.drape_sampler),
                    },
                ],
            });
            self.drape_tile_cache.insert(
                tile,
                CachedDrapeTile {
                    _texture: texture,
                    view,
                    bind_group,
                },
            );
        }
        self.drape_tile_cache
            .get(&tile)
            .expect("drape tile cached above")
    }

    /// Render drapeable vector layers into per-tile off-screen textures.
    fn render_drape_tiles(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _state: &MapState,
        terrain_meshes: &[TerrainMeshData],
        scene_origin: glam::DVec3,
    ) {
        use crate::pipeline::drape_pipeline::DrapeUniform;

        let has_vector = self.cached_vector_batches.iter().any(|b| b.is_some());
        let has_fill = self.cached_fill_batches.iter().any(|b| b.is_some());

        if !has_vector && !has_fill {
            return;
        }

        // Pre-create drape textures for all terrain tiles.
        let tile_ids: Vec<TileId> = terrain_meshes.iter().map(|m| m.tile).collect();
        for &tile in &tile_ids {
            self.get_or_create_drape_tile(device, tile);
        }

        // Now render into each tile's drape texture.
        for mesh in terrain_meshes {
            // Compute orthographic projection for this tile.
            let ortho = Self::compute_drape_ortho(mesh, scene_origin);
            let drape_uniform = DrapeUniform {
                ortho_proj: ortho.to_cols_array_2d(),
            };
            queue.write_buffer(
                &self.drape_uniform_buffer,
                0,
                bytemuck::bytes_of(&drape_uniform),
            );

            // Get the drape tile's texture view for the render pass.
            let drape_view = &self.drape_tile_cache[&mesh.tile].view;

            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("rustial_pass_drape_tile"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: drape_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });

                pass.set_pipeline(&self.drape_pipeline.pipeline);
                pass.set_bind_group(0, &self.drape_uniform_bind_group, &[]);

                // Render generic vector batches.
                for batch in self.cached_vector_batches.iter().flatten() {
                    pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
                    pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..batch.index_count, 0, 0..1);
                }

                // Render fill batches (same vertex format as VectorVertex).
                for batch in self.cached_fill_batches.iter().flatten() {
                    pass.set_vertex_buffer(0, batch.vertex_buffer.slice(..));
                    pass.set_index_buffer(batch.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..batch.index_count, 0, 0..1);
                }
            }
        }
    }

    /// Render terrain tiles using the drape-aware pipeline that composites
    /// per-tile drape textures over raster imagery.
    fn render_shared_draped_terrain_tiles<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        terrain_meshes: &[TerrainMeshData],
        visible_tiles: &[VisibleTile],
        ground_translucent: bool,
    ) {
        pass.set_pipeline(self.drape_terrain_pipeline.select(ground_translucent));
        pass.set_bind_group(0, &self.terrain_uniform_bind_group, &[]);

        for mesh in terrain_meshes {
            let grid = match self.shared_terrain_grids.get(&mesh.grid_resolution) {
                Some(g) => g,
                None => continue,
            };

            // Group 1: imagery texture.
            if let Some(actual) = find_terrain_texture_actual(mesh.tile, visible_tiles) {
                if let Some(region) = self.tile_atlas.get(&actual) {
                    if let Some(bg) = self.page_terrain_bind_groups.get(region.page) {
                        pass.set_bind_group(1, bg, &[]);
                    }
                }
            }

            // Group 2: per-tile uniform + elevation.
            let key = TerrainTileBindKey {
                tile: mesh.tile,
                pipeline: TerrainPipelineKind::Terrain,
            };
            if let Some(cached) = self.terrain_tile_bind_cache.get(&key) {
                pass.set_bind_group(2, &cached.bind_group, &[]);
            } else {
                continue;
            }

            // Group 3: drape texture.
            if let Some(drape) = self.drape_tile_cache.get(&mesh.tile) {
                pass.set_bind_group(3, &drape.bind_group, &[]);
            } else {
                // No drape texture for this tile; fall back to non-drape
                // rendering by skipping this tile (the regular terrain
                // pipeline would draw it without drape).
                continue;
            }

            pass.set_vertex_buffer(0, grid.vertex_buffer.slice(..));
            pass.set_index_buffer(grid.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..grid.index_count, 0, 0..1);
        }
    }

    fn prune_grid_scalar_overlay_cache(&mut self, overlays: &[&VisualizationOverlay]) {
        let live: std::collections::HashSet<LayerId> = overlays
            .iter()
            .filter_map(|overlay| match overlay {
                VisualizationOverlay::GridScalar { layer_id, .. } => Some(*layer_id),
                _ => None,
            })
            .collect();
        self.grid_scalar_overlay_cache
            .retain(|layer_id, _| live.contains(layer_id));
    }

    fn prune_grid_extrusion_overlay_cache(&mut self, overlays: &[&VisualizationOverlay]) {
        let live: std::collections::HashSet<LayerId> = overlays
            .iter()
            .filter_map(|overlay| match overlay {
                VisualizationOverlay::GridExtrusion { layer_id, .. } => Some(*layer_id),
                _ => None,
            })
            .collect();
        self.grid_extrusion_overlay_cache
            .retain(|layer_id, _| live.contains(layer_id));
    }

    fn prune_column_overlay_cache(&mut self, overlays: &[&VisualizationOverlay]) {
        let live: std::collections::HashSet<LayerId> = overlays
            .iter()
            .filter_map(|overlay| match overlay {
                VisualizationOverlay::Columns { layer_id, .. } => Some(*layer_id),
                _ => None,
            })
            .collect();
        self.column_overlay_cache
            .retain(|layer_id, _| live.contains(layer_id));
    }

    fn prune_agent_overlay_cache(&mut self, overlays: &[&VisualizationOverlay]) {
        let live: std::collections::HashSet<LayerId> = overlays
            .iter()
            .filter_map(|overlay| match overlay {
                VisualizationOverlay::Agents { layer_id, .. } => Some(*layer_id),
                _ => None,
            })
            .collect();
        self.agent_overlay_cache
            .retain(|layer_id, _| live.contains(layer_id));
    }

    fn prune_halo_overlay_cache(&mut self, overlays: &[&VisualizationOverlay]) {
        let live: std::collections::HashSet<LayerId> = overlays
            .iter()
            .filter_map(|overlay| match overlay {
                VisualizationOverlay::Halos { layer_id, .. } => Some(*layer_id),
                _ => None,
            })
            .collect();
        self.halo_overlay_cache
            .retain(|layer_id, _| live.contains(layer_id));
    }

    /// Write this frame's placement of every construction grid and return
    /// the layers to draw, in layer-stack order.
    fn prepare_construction_grids(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        visualization: &[VisualizationOverlay],
        state: &MapState,
    ) -> Vec<LayerId> {
        let pixel_ratio = self.height as f32 / state.camera().viewport_height().max(1) as f32;
        let mut drawn = Vec::new();
        for overlay in visualization {
            let VisualizationOverlay::ConstructionGrid {
                layer_id,
                grid,
                opacity,
            } = overlay
            else {
                continue;
            };
            let placement = match state.construction_grid_placement(grid) {
                Ok(placement) => placement,
                Err(error) => {
                    log::debug!("construction grid {layer_id} not drawn: {error}");
                    continue;
                }
            };
            let params = placement.shader_params(grid, *opacity, pixel_ratio);
            let layout = &self.construction_grid_pipeline.grid_bind_group_layout;
            let cached = self
                .construction_grid_cache
                .entry(*layer_id)
                .or_insert_with(|| {
                    let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("construction_grid_uniform"),
                        size: CONSTRUCTION_GRID_UNIFORM_SIZE,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("construction_grid_bg"),
                        layout,
                        entries: &[wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buffer.as_entire_binding(),
                        }],
                    });
                    CachedConstructionGrid {
                        uniform_buffer,
                        bind_group,
                        depth: grid.depth,
                    }
                });
            cached.depth = grid.depth;
            queue.write_buffer(&cached.uniform_buffer, 0, bytemuck::cast_slice(&params));
            drawn.push(*layer_id);
        }
        drawn
    }

    fn prune_point_cloud_overlay_cache(&mut self, overlays: &[&VisualizationOverlay]) {
        let live: std::collections::HashSet<LayerId> = overlays
            .iter()
            .filter_map(|overlay| match overlay {
                VisualizationOverlay::Points { layer_id, .. } => Some(*layer_id),
                _ => None,
            })
            .collect();
        self.point_cloud_overlay_cache
            .retain(|layer_id, _| live.contains(layer_id));
    }

    fn prune_marker_overlay_cache(&mut self, overlays: &[&VisualizationOverlay]) {
        let live: std::collections::HashSet<LayerId> = overlays
            .iter()
            .filter_map(|overlay| match overlay {
                VisualizationOverlay::Markers { layer_id, .. } => Some(*layer_id),
                _ => None,
            })
            .collect();
        self.marker_overlay_cache
            .retain(|layer_id, _| live.contains(layer_id));
    }

    // -- Headless capture -------------------------------------------------

    /// Render one full frame to an offscreen texture and return the pixel
    /// data as a `Vec<u8>` in RGBA8 format (4 bytes per pixel,
    /// `width * height * 4` total bytes).
    ///
    /// This is the primary entry-point for headless rendering and
    /// cross-renderer comparison tests.  It creates a transient
    /// colour texture, calls [`render_full`](Self::render_full), copies
    /// the result to a readback buffer, and returns the pixels.
    ///
    /// # Arguments
    ///
    /// * `state` - Engine map state (camera, layers, terrain).
    /// * `device` - WGPU device.
    /// * `queue` - WGPU queue.
    /// * `visible_tiles` - Tile set for this frame.
    /// * `vector_meshes` - Tessellated vector layers.
    ///
    /// # Returns
    ///
    /// `Some(pixels)` on success, `None` if the GPU readback fails.
    pub fn render_to_buffer(
        &mut self,
        state: &MapState,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        visible_tiles: &[VisibleTile],
        vector_meshes: &[VectorMeshData],
    ) -> Option<Vec<u8>> {
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;

        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("rustial_render_to_buffer_color"),
            size: wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let clear_color = state.computed_fog().clear_color;

        self.render_full(&RenderParams {
            state,
            device,
            queue,
            color_view: &color_view,
            visible_tiles,
            vector_meshes,
            clear_color,
        });

        let bytes_per_row = self.width * 4;
        let buffer_size = (bytes_per_row * self.height) as wgpu::BufferAddress;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rustial_render_to_buffer_readback"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rustial_render_to_buffer_encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;

        // wgpu 30 reports an unusable mapping (for example after device loss)
        // as an error; release the mapping and report "no frame" instead.
        let data = match slice.get_mapped_range() {
            Ok(view) => view.to_vec(),
            Err(error) => {
                log::warn!("Frame readback mapping failed: {error}");
                readback.unmap();
                return None;
            }
        };
        readback.unmap();
        Some(data)
    }

    /// Return the current renderer width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Return the current renderer height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Return per-frame visualization cache activity from the last render.
    pub fn visualization_perf_stats(&self) -> VisualizationPerfStats {
        self.visualization_perf_stats
    }

    /// Return atlas health diagnostics for the tile atlas.
    ///
    /// Useful for performance overlays and automated tests.  Call after
    /// [`render_full`](Self::render_full) for post-frame metrics, or at
    /// any time for the current snapshot.
    pub fn tile_atlas_diagnostics(&self) -> crate::gpu::tile_atlas::AtlasDiagnostics {
        self.tile_atlas.diagnostics()
    }

    /// Return atlas health diagnostics for the hillshade atlas.
    pub fn hillshade_atlas_diagnostics(&self) -> crate::gpu::tile_atlas::AtlasDiagnostics {
        self.hillshade_atlas.diagnostics()
    }
}

// ---------------------------------------------------------------------------
// Helpers (module-private)
// ---------------------------------------------------------------------------

fn select_lru_eviction_keys<K: Copy>(
    candidates: &[CacheEvictionCandidate<K>],
    current_bytes: usize,
    budget_bytes: usize,
) -> Vec<K> {
    if current_bytes <= budget_bytes {
        return Vec::new();
    }
    let mut ordered = candidates.to_vec();
    // Oldest touch first: this keeps hot meshes/materials resident while
    // trimming long-unseen entries under sustained content churn.
    ordered.sort_by_key(|candidate| candidate.last_used_epoch);

    let mut selected = Vec::new();
    let mut retained_bytes = current_bytes;
    for candidate in ordered {
        if retained_bytes <= budget_bytes {
            break;
        }
        retained_bytes = retained_bytes.saturating_sub(candidate.bytes);
        selected.push(candidate.key);
    }
    selected
}

fn build_grid_scalar_geometry(
    grid: &rustial_engine::GeoGrid,
    state: &MapState,
    scene_origin: DVec3,
) -> (Vec<GridScalarVertex>, Vec<u32>) {
    let rows = grid.rows.max(1);
    let cols = grid.cols.max(1);
    let mut vertices = Vec::with_capacity((rows + 1) * (cols + 1));
    let mut indices = Vec::with_capacity(rows * cols * 6);

    for row in 0..=rows {
        for col in 0..=cols {
            let u = col as f32 / cols as f32;
            let v = row as f32 / rows as f32;
            let coord = grid_corner_coord(grid, row, col, state);
            let projected = state.camera().projection().project(&coord);
            vertices.push(GridScalarVertex {
                position: [
                    (projected.position.x - scene_origin.x) as f32,
                    (projected.position.y - scene_origin.y) as f32,
                    (projected.position.z - scene_origin.z + 0.05) as f32,
                ],
                uv: [u, v],
            });
        }
    }

    for row in 0..rows {
        for col in 0..cols {
            let tl = (row * (cols + 1) + col) as u32;
            let tr = tl + 1;
            let bl = ((row + 1) * (cols + 1) + col) as u32;
            let br = bl + 1;
            indices.extend_from_slice(&[tl, bl, tr, tr, bl, br]);
        }
    }

    (vertices, indices)
}

fn grid_corner_coord(
    grid: &rustial_engine::GeoGrid,
    row: usize,
    col: usize,
    state: &MapState,
) -> rustial_math::GeoCoord {
    let dx = col as f64 * grid.cell_width;
    let dy = row as f64 * grid.cell_height;
    let (sin_r, cos_r) = grid.rotation.sin_cos();
    let rx = dx * cos_r - dy * sin_r;
    let ry = dx * sin_r + dy * cos_r;
    let coord = offset_geo_coord(&grid.origin, rx, ry);
    let altitude = resolve_grid_surface_altitude(grid, &coord, state);
    rustial_math::GeoCoord::new(coord.lat, coord.lon, altitude)
}

fn create_grid_scalar_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    field: &rustial_engine::ScalarField2D,
) -> wgpu::Texture {
    let size = wgpu::Extent3d {
        width: field.cols.max(1) as u32,
        height: field.rows.max(1) as u32,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("grid_scalar_field_texture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    write_grid_scalar_texture(queue, &texture, field);
    texture
}

fn write_grid_scalar_texture(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    field: &rustial_engine::ScalarField2D,
) {
    let size = wgpu::Extent3d {
        width: field.cols.max(1) as u32,
        height: field.rows.max(1) as u32,
        depth_or_array_layers: 1,
    };
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&field.data),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(field.cols.max(1) as u32 * 4),
            rows_per_image: Some(field.rows.max(1) as u32),
        },
        size,
    );
}

fn create_grid_scalar_ramp_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ramp: &rustial_engine::ColorRamp,
) -> wgpu::Texture {
    let width = 256u32;
    let data = ramp.as_texture_data(width);
    let size = wgpu::Extent3d {
        width,
        height: 1,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("grid_scalar_ramp_texture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(1),
        },
        size,
    );
    texture
}

// ---------------------------------------------------------------------------
// Heatmap two-pass helpers
// ---------------------------------------------------------------------------

/// Create the off-screen R16Float accumulation texture for heatmap Pass 1.
fn create_heatmap_accum_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("heatmap_accum_texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R16Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

/// Create a default 256×1 Rgba8Unorm heatmap colour ramp texture.
///
/// The ramp interpolates through: transparent → royal blue → cyan → lime →
/// yellow → red, matching the MapLibre default heat stops.
#[allow(clippy::needless_range_loop)]
fn create_default_heatmap_ramp_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> wgpu::Texture {
    const WIDTH: u32 = 256;
    let stops: &[(f32, [u8; 4])] = &[
        (0.00, [0, 0, 0, 0]),
        (0.10, [65, 105, 225, 255]),
        (0.30, [0, 255, 255, 255]),
        (0.50, [0, 255, 0, 255]),
        (0.70, [255, 255, 0, 255]),
        (1.00, [255, 0, 0, 255]),
    ];

    let mut data = vec![0u8; WIDTH as usize * 4];
    for i in 0..WIDTH as usize {
        let t = i as f32 / (WIDTH - 1) as f32;
        // Find the two surrounding stops.
        let mut lo = 0;
        for s in 1..stops.len() {
            if stops[s].0 >= t {
                lo = s - 1;
                break;
            }
        }
        let hi = (lo + 1).min(stops.len() - 1);
        let range = stops[hi].0 - stops[lo].0;
        let frac = if range > 0.0 {
            (t - stops[lo].0) / range
        } else {
            0.0
        };
        for c in 0..4 {
            let a = stops[lo].1[c] as f32;
            let b = stops[hi].1[c] as f32;
            data[i * 4 + c] = (a + (b - a) * frac).round() as u8;
        }
    }

    let size = wgpu::Extent3d {
        width: WIDTH,
        height: 1,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("heatmap_ramp_texture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(WIDTH * 4),
            rows_per_image: Some(1),
        },
        size,
    );
    texture
}

/// Create the bind group for heatmap colour-mapping Pass 2 (group 1).
fn create_heatmap_colormap_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    accum_view: &wgpu::TextureView,
    ramp_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("heatmap_colormap_textures_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(accum_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(ramp_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn build_grid_scalar_uniform(
    grid: &rustial_engine::GeoGrid,
    field: &rustial_engine::ScalarField2D,
    state: &MapState,
    scene_origin: DVec3,
    opacity: f32,
) -> GridScalarUniform {
    let projection_kind = match state.camera().projection() {
        rustial_engine::CameraProjection::WebMercator => 0.0,
        rustial_engine::CameraProjection::Equirectangular => 1.0,
        _ => 0.0,
    };
    let base_altitude = match grid.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => 0.0,
        rustial_engine::AltitudeMode::RelativeToGround => grid.origin.alt as f32,
        rustial_engine::AltitudeMode::Absolute => grid.origin.alt as f32,
    };
    GridScalarUniform {
        origin_counts: [
            grid.origin.lat as f32,
            grid.origin.lon as f32,
            grid.rows as f32,
            grid.cols as f32,
        ],
        grid_params: [
            grid.cell_width as f32,
            grid.cell_height as f32,
            grid.rotation as f32,
            opacity,
        ],
        scene_origin: [
            scene_origin.x as f32,
            scene_origin.y as f32,
            scene_origin.z as f32,
            projection_kind,
        ],
        value_params: [
            field.min,
            field.max,
            field.nan_value.unwrap_or(0.0),
            if field.nan_value.is_some() { 1.0 } else { 0.0 },
        ],
        base_altitude: [base_altitude, 0.0, 0.0, 0.0],
    }
}

fn grid_scalar_ramp_fingerprint(ramp: &rustial_engine::ColorRamp) -> u64 {
    let mut h = ramp.stops.len() as u64;
    for stop in &ramp.stops {
        h = h
            .wrapping_mul(31)
            .wrapping_add(stop.value.to_bits() as u64)
            .wrapping_mul(31)
            .wrapping_add(stop.color[0].to_bits() as u64)
            .wrapping_mul(31)
            .wrapping_add(stop.color[1].to_bits() as u64)
            .wrapping_mul(31)
            .wrapping_add(stop.color[2].to_bits() as u64)
            .wrapping_mul(31)
            .wrapping_add(stop.color[3].to_bits() as u64);
    }
    h
}

fn grid_extrusion_params_fingerprint(params: &rustial_engine::ExtrusionParams) -> u64 {
    (params.height_scale.to_bits())
        .wrapping_mul(31)
        .wrapping_add(params.base_meters.to_bits())
}

fn grid_extrusion_grid_fingerprint(grid: &rustial_engine::GeoGrid) -> u64 {
    let mut h = 17u64;
    h = h.wrapping_mul(31).wrapping_add(grid.origin.lat.to_bits());
    h = h.wrapping_mul(31).wrapping_add(grid.origin.lon.to_bits());
    h = h.wrapping_mul(31).wrapping_add(grid.origin.alt.to_bits());
    h = h.wrapping_mul(31).wrapping_add(grid.rows as u64);
    h = h.wrapping_mul(31).wrapping_add(grid.cols as u64);
    h = h.wrapping_mul(31).wrapping_add(grid.cell_width.to_bits());
    h = h.wrapping_mul(31).wrapping_add(grid.cell_height.to_bits());
    h = h.wrapping_mul(31).wrapping_add(grid.rotation.to_bits());
    h = h.wrapping_mul(31).wrapping_add(match grid.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => 0,
        rustial_engine::AltitudeMode::RelativeToGround => 1,
        rustial_engine::AltitudeMode::Absolute => 2,
    });
    h
}

fn build_grid_extrusion_geometry(
    grid: &rustial_engine::GeoGrid,
    field: &rustial_engine::ScalarField2D,
    ramp: &rustial_engine::ColorRamp,
    params: &rustial_engine::ExtrusionParams,
    state: &MapState,
    scene_origin: DVec3,
) -> (Vec<GridExtrusionVertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for row in 0..grid.rows {
        for col in 0..grid.cols {
            let Some(value) = field.sample(row, col) else {
                continue;
            };

            let t = field.normalized(row, col).unwrap_or(0.5);
            let color = ramp.evaluate(t);
            let corners = grid_cell_corners_world(grid, row, col, state, scene_origin, params);
            append_extruded_cell_geometry(
                &mut vertices,
                &mut indices,
                corners,
                value * params.height_scale as f32,
                color,
            );
        }
    }

    (vertices, indices)
}

fn append_extruded_cell_geometry(
    vertices: &mut Vec<GridExtrusionVertex>,
    indices: &mut Vec<u32>,
    corners: [[f32; 3]; 4],
    extrusion_height: f32,
    color: [f32; 4],
) {
    let [nw, ne, sw, se] = corners;
    let top = [
        [nw[0], nw[1], nw[2] + extrusion_height],
        [ne[0], ne[1], ne[2] + extrusion_height],
        [sw[0], sw[1], sw[2] + extrusion_height],
        [se[0], se[1], se[2] + extrusion_height],
    ];
    let base = [nw, ne, sw, se];

    append_quad(
        vertices,
        indices,
        top[0],
        top[1],
        top[2],
        top[3],
        [0.0, 0.0, 1.0],
        color,
    );
    append_quad(
        vertices,
        indices,
        base[0],
        base[1],
        top[0],
        top[1],
        [0.0, -1.0, 0.0],
        color,
    );
    append_quad(
        vertices,
        indices,
        top[2],
        top[3],
        base[2],
        base[3],
        [0.0, 1.0, 0.0],
        color,
    );
    append_quad(
        vertices,
        indices,
        base[0],
        top[0],
        base[2],
        top[2],
        [-1.0, 0.0, 0.0],
        color,
    );
    append_quad(
        vertices,
        indices,
        top[1],
        base[1],
        top[3],
        base[3],
        [1.0, 0.0, 0.0],
        color,
    );
}

#[allow(clippy::too_many_arguments)]
fn append_quad(
    vertices: &mut Vec<GridExtrusionVertex>,
    indices: &mut Vec<u32>,
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    d: [f32; 3],
    normal: [f32; 3],
    color: [f32; 4],
) {
    let base_index = vertices.len() as u32;
    vertices.extend_from_slice(&[
        GridExtrusionVertex {
            position: a,
            normal,
            color,
        },
        GridExtrusionVertex {
            position: b,
            normal,
            color,
        },
        GridExtrusionVertex {
            position: c,
            normal,
            color,
        },
        GridExtrusionVertex {
            position: d,
            normal,
            color,
        },
    ]);
    indices.extend_from_slice(&[
        base_index,
        base_index + 2,
        base_index + 1,
        base_index + 1,
        base_index + 2,
        base_index + 3,
    ]);
}

fn grid_cell_corners_world(
    grid: &rustial_engine::GeoGrid,
    row: usize,
    col: usize,
    state: &MapState,
    scene_origin: DVec3,
    params: &rustial_engine::ExtrusionParams,
) -> [[f32; 3]; 4] {
    let nw = project_grid_offset(
        grid,
        col as f64 * grid.cell_width,
        row as f64 * grid.cell_height,
        state,
        scene_origin,
        params,
    );
    let ne = project_grid_offset(
        grid,
        (col + 1) as f64 * grid.cell_width,
        row as f64 * grid.cell_height,
        state,
        scene_origin,
        params,
    );
    let sw = project_grid_offset(
        grid,
        col as f64 * grid.cell_width,
        (row + 1) as f64 * grid.cell_height,
        state,
        scene_origin,
        params,
    );
    let se = project_grid_offset(
        grid,
        (col + 1) as f64 * grid.cell_width,
        (row + 1) as f64 * grid.cell_height,
        state,
        scene_origin,
        params,
    );
    [nw, ne, sw, se]
}

fn project_grid_offset(
    grid: &rustial_engine::GeoGrid,
    dx: f64,
    dy: f64,
    state: &MapState,
    scene_origin: DVec3,
    params: &rustial_engine::ExtrusionParams,
) -> [f32; 3] {
    let (sin_r, cos_r) = grid.rotation.sin_cos();
    let rx = dx * cos_r - dy * sin_r;
    let ry = dx * sin_r + dy * cos_r;
    let coord = offset_geo_coord(&grid.origin, rx, ry);
    let altitude = resolve_grid_base_altitude(grid, &coord, state, params) as f64;
    let elevated_coord = rustial_math::GeoCoord::new(coord.lat, coord.lon, altitude);
    let projected = state.camera().projection().project(&elevated_coord);
    [
        (projected.position.x - scene_origin.x) as f32,
        (projected.position.y - scene_origin.y) as f32,
        (projected.position.z - scene_origin.z) as f32,
    ]
}

fn offset_geo_coord(
    origin: &rustial_math::GeoCoord,
    dx_meters: f64,
    dy_meters: f64,
) -> rustial_math::GeoCoord {
    const METERS_PER_DEG_LAT: f64 = 111_320.0;
    let lat = origin.lat - dy_meters / METERS_PER_DEG_LAT;
    let cos_lat = origin.lat.to_radians().cos().max(1e-10);
    let lon = origin.lon + dx_meters / (METERS_PER_DEG_LAT * cos_lat);
    rustial_math::GeoCoord::new(lat, lon, origin.alt)
}

fn resolve_grid_base_altitude(
    grid: &rustial_engine::GeoGrid,
    coord: &rustial_math::GeoCoord,
    state: &MapState,
    params: &rustial_engine::ExtrusionParams,
) -> f32 {
    let terrain = state.elevation_at(coord).unwrap_or(0.0);
    match grid.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => (terrain + params.base_meters) as f32,
        rustial_engine::AltitudeMode::RelativeToGround => {
            (terrain + grid.origin.alt + params.base_meters) as f32
        }
        rustial_engine::AltitudeMode::Absolute => (grid.origin.alt + params.base_meters) as f32,
    }
}

fn resolve_grid_surface_altitude(
    grid: &rustial_engine::GeoGrid,
    coord: &rustial_math::GeoCoord,
    state: &MapState,
) -> f64 {
    let terrain = state.elevation_at(coord).unwrap_or(0.0);
    match grid.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => terrain,
        rustial_engine::AltitudeMode::RelativeToGround => terrain + grid.origin.alt,
        rustial_engine::AltitudeMode::Absolute => grid.origin.alt,
    }
}

fn build_unit_column_mesh() -> (Vec<ColumnVertex>, Vec<u32>) {
    let vertices = vec![
        // top
        ColumnVertex {
            position: [-0.5, -0.5, 1.0],
            normal: [0.0, 0.0, 1.0],
        },
        ColumnVertex {
            position: [0.5, -0.5, 1.0],
            normal: [0.0, 0.0, 1.0],
        },
        ColumnVertex {
            position: [-0.5, 0.5, 1.0],
            normal: [0.0, 0.0, 1.0],
        },
        ColumnVertex {
            position: [0.5, 0.5, 1.0],
            normal: [0.0, 0.0, 1.0],
        },
        // bottom
        ColumnVertex {
            position: [-0.5, -0.5, 0.0],
            normal: [0.0, 0.0, -1.0],
        },
        ColumnVertex {
            position: [0.5, -0.5, 0.0],
            normal: [0.0, 0.0, -1.0],
        },
        ColumnVertex {
            position: [-0.5, 0.5, 0.0],
            normal: [0.0, 0.0, -1.0],
        },
        ColumnVertex {
            position: [0.5, 0.5, 0.0],
            normal: [0.0, 0.0, -1.0],
        },
        // north
        ColumnVertex {
            position: [-0.5, -0.5, 0.0],
            normal: [0.0, -1.0, 0.0],
        },
        ColumnVertex {
            position: [0.5, -0.5, 0.0],
            normal: [0.0, -1.0, 0.0],
        },
        ColumnVertex {
            position: [-0.5, -0.5, 1.0],
            normal: [0.0, -1.0, 0.0],
        },
        ColumnVertex {
            position: [0.5, -0.5, 1.0],
            normal: [0.0, -1.0, 0.0],
        },
        // south
        ColumnVertex {
            position: [-0.5, 0.5, 1.0],
            normal: [0.0, 1.0, 0.0],
        },
        ColumnVertex {
            position: [0.5, 0.5, 1.0],
            normal: [0.0, 1.0, 0.0],
        },
        ColumnVertex {
            position: [-0.5, 0.5, 0.0],
            normal: [0.0, 1.0, 0.0],
        },
        ColumnVertex {
            position: [0.5, 0.5, 0.0],
            normal: [0.0, 1.0, 0.0],
        },
        // west
        ColumnVertex {
            position: [-0.5, -0.5, 0.0],
            normal: [-1.0, 0.0, 0.0],
        },
        ColumnVertex {
            position: [-0.5, -0.5, 1.0],
            normal: [-1.0, 0.0, 0.0],
        },
        ColumnVertex {
            position: [-0.5, 0.5, 0.0],
            normal: [-1.0, 0.0, 0.0],
        },
        ColumnVertex {
            position: [-0.5, 0.5, 1.0],
            normal: [-1.0, 0.0, 0.0],
        },
        // east
        ColumnVertex {
            position: [0.5, -0.5, 1.0],
            normal: [1.0, 0.0, 0.0],
        },
        ColumnVertex {
            position: [0.5, -0.5, 0.0],
            normal: [1.0, 0.0, 0.0],
        },
        ColumnVertex {
            position: [0.5, 0.5, 1.0],
            normal: [1.0, 0.0, 0.0],
        },
        ColumnVertex {
            position: [0.5, 0.5, 0.0],
            normal: [1.0, 0.0, 0.0],
        },
    ];
    let indices = vec![
        0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 8, 10, 9, 9, 10, 11, 12, 14, 13, 13, 14, 15, 16, 18,
        17, 17, 18, 19, 20, 22, 21, 21, 22, 23,
    ];
    (vertices, indices)
}

/// Vertices and triangle indices of one unit agent footprint mesh.
type AgentMesh = (Vec<AgentVertex>, Vec<u32>);

/// Fan-triangulate a convex unit footprint polygon (x = right, y =
/// forward, nose at +y) into a flat, upward-facing mesh.
fn build_unit_agent_polygon(points: &[[f32; 2]]) -> AgentMesh {
    let vertices: Vec<AgentVertex> = points
        .iter()
        .map(|p| AgentVertex {
            position: [p[0], p[1], 0.0],
            normal: [0.0, 0.0, 1.0],
        })
        .collect();
    let mut indices = Vec::with_capacity((points.len().saturating_sub(2)) * 3);
    for i in 1..points.len().saturating_sub(1) {
        indices.push(0u32);
        indices.push(i as u32);
        indices.push((i + 1) as u32);
    }
    (vertices, indices)
}

fn build_unit_agent_circle(segments: u32) -> AgentMesh {
    let mut vertices = vec![AgentVertex {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 0.0, 1.0],
    }];
    for i in 0..segments {
        let angle = (i as f32 / segments as f32) * std::f32::consts::TAU;
        vertices.push(AgentVertex {
            position: [0.5 * angle.sin(), 0.5 * angle.cos(), 0.0],
            normal: [0.0, 0.0, 1.0],
        });
    }
    let mut indices = Vec::with_capacity(segments as usize * 3);
    for i in 0..segments {
        let next = if i + 1 == segments { 1 } else { i + 2 };
        indices.push(0u32);
        indices.push(i + 1);
        indices.push(next);
    }
    (vertices, indices)
}

/// Build the three shared unit-footprint meshes for instanced agent
/// rendering: a "house" pentagon (nose at +y) for vehicles, a circle for
/// pedestrians, and a thin diamond for cyclists. Mirrors the shapes used
/// by the Bevy backend's `agent_sync::ensure_shared_agent_meshes`.
fn build_unit_agent_meshes() -> (AgentMesh, AgentMesh, AgentMesh) {
    let vehicle = build_unit_agent_polygon(&[
        [-0.5, -0.5],
        [0.5, -0.5],
        [0.5, 0.2],
        [0.0, 0.5],
        [-0.5, 0.2],
    ]);
    let pedestrian = build_unit_agent_circle(16);
    let cyclist = build_unit_agent_polygon(&[[0.0, 0.5], [0.15, 0.0], [0.0, -0.5], [-0.15, 0.0]]);
    (vehicle, pedestrian, cyclist)
}

fn build_column_instances(
    columns: &rustial_engine::ColumnInstanceSet,
    ramp: &rustial_engine::ColorRamp,
    state: &MapState,
    scene_origin: DVec3,
) -> Vec<ColumnInstanceData> {
    let (min_height, max_height) = column_height_range(columns);
    columns
        .columns
        .iter()
        .map(|column| {
            let projected = state.camera().projection().project(&column.position);
            let base_z = resolve_column_base_altitude(column, state);
            let normalized = if (max_height - min_height).abs() < f64::EPSILON {
                0.5
            } else {
                ((column.height - min_height) / (max_height - min_height)).clamp(0.0, 1.0)
            } as f32;
            let color = column.color.unwrap_or_else(|| ramp.evaluate(normalized));
            ColumnInstanceData {
                base_position: [
                    (projected.position.x - scene_origin.x) as f32,
                    (projected.position.y - scene_origin.y) as f32,
                    (base_z - scene_origin.z) as f32,
                ],
                dimensions: [column.width as f32, column.height as f32, 0.0, 0.0],
                color,
            }
        })
        .collect()
}

fn build_point_instances(
    points: &rustial_engine::PointInstanceSet,
    ramp: &rustial_engine::ColorRamp,
    state: &MapState,
    scene_origin: DVec3,
) -> Vec<ColumnInstanceData> {
    points
        .points
        .iter()
        .map(|point| {
            let projected = state.camera().projection().project(&point.position);
            let center_z = resolve_point_altitude(point, state);
            let diameter = (point.radius * 2.0) as f32;
            let color = point
                .color
                .unwrap_or_else(|| ramp.evaluate(point.intensity.clamp(0.0, 1.0)));
            ColumnInstanceData {
                base_position: [
                    (projected.position.x - scene_origin.x) as f32,
                    (projected.position.y - scene_origin.y) as f32,
                    (center_z - scene_origin.z - point.radius) as f32,
                ],
                dimensions: [diameter, diameter, 0.0, 0.0],
                color,
            }
        })
        .collect()
}

fn build_marker_geometry(
    markers: &MapMarkerInstanceSet,
    state: &MapState,
    scene_origin: DVec3,
) -> MarkerGeometrySet {
    let mut geometry = MarkerGeometrySet::default();
    let mut items = Vec::with_capacity(markers.markers.len());
    let meters_per_pixel = state.camera().meters_per_pixel();
    let (screen_right, screen_up) = marker_screen_basis(state);
    let eye = state.camera().eye_offset();

    for (index, marker) in markers.markers.iter().enumerate() {
        if let Err(reason) = validate_marker_instance(marker) {
            log::warn!(
                target: "rustial::markers",
                "marker layer item index={index} skipped by WGPU renderer: {reason}"
            );
            continue;
        }

        let projected = state.camera().projection().project(&marker.position);
        let z = resolve_marker_altitude(marker, state) + marker.clearance_meters;
        let anchor = DVec3::new(projected.position.x, projected.position.y, z) - scene_origin;
        let (width, height) = resolve_marker_size(marker.size, meters_per_pixel);
        let (right, up) = match marker.alignment {
            MarkerAlignment::ScreenAligned => (screen_right, screen_up),
            MarkerAlignment::LocalUp => {
                marker_local_basis(state.camera().projection(), projected.position)
            }
        };
        let half_width = width * 0.5;
        let half_height = height * 0.5;
        items.push(MarkerBuildItem {
            anchor,
            right,
            up,
            half_width,
            half_height,
            color: marker.color,
            glyph: marker_glyph_code(&marker.glyph),
            pass: marker_render_pass(marker.depth_policy, marker.color),
            distance_sq: (anchor - eye).length_squared(),
        });
    }

    items.sort_by(|a, b| b.distance_sq.total_cmp(&a.distance_sq));
    for item in items {
        append_marker_build_item(&mut geometry, &item);
    }

    geometry
}

fn marker_render_pass(depth_policy: OverlayDepthPolicy, color: [f32; 4]) -> MarkerRenderPass {
    match depth_policy {
        OverlayDepthPolicy::DepthTest if marker_color_is_opaque(color) => {
            MarkerRenderPass::DepthTestOpaque
        }
        OverlayDepthPolicy::DepthTest => MarkerRenderPass::DepthTestBlend,
        OverlayDepthPolicy::DepthTestWithBias if marker_color_is_opaque(color) => {
            MarkerRenderPass::DepthBiasOpaque
        }
        OverlayDepthPolicy::DepthTestWithBias => MarkerRenderPass::DepthBiasBlend,
        OverlayDepthPolicy::AlwaysOnTop => MarkerRenderPass::AlwaysOnTop,
    }
}

fn marker_color_is_opaque(color: [f32; 4]) -> bool {
    color[3] >= 1.0
}

fn append_marker_build_item(geometry: &mut MarkerGeometrySet, item: &MarkerBuildItem) {
    let target = geometry.geometry_mut(item.pass);
    let base = target.vertices.len() as u32;
    for (local_x, local_y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let position = item.anchor
            + item.right * (local_x * item.half_width)
            + item.up * (local_y * item.half_height);
        target.vertices.push(MarkerVertex {
            position: [position.x as f32, position.y as f32, position.z as f32],
            local: [local_x as f32, local_y as f32],
            color: item.color,
            glyph: item.glyph,
        });
    }
    target
        .indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn upload_marker_geometry(
    device: &wgpu::Device,
    label: &str,
    geometry: &MarkerGeometry,
) -> Option<CachedMarkerGeometry> {
    if geometry.indices.is_empty() {
        return None;
    }
    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("{label}_vb")),
        contents: bytemuck::cast_slice(&geometry.vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("{label}_ib")),
        contents: bytemuck::cast_slice(&geometry.indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    Some(CachedMarkerGeometry {
        vertex_buffer,
        index_buffer,
        index_count: geometry.indices.len() as u32,
    })
}

struct HaloBuildItem {
    instance: HaloInstanceData,
    pass: HaloRenderPass,
    distance_sq: f64,
}

fn build_halo_instances(
    halos: &HaloInstanceSet,
    state: &MapState,
    scene_origin: DVec3,
) -> HaloInstanceBuckets {
    let mut buckets = HaloInstanceBuckets::default();
    let mut items = Vec::with_capacity(halos.halos.len());
    let meters_per_pixel = state.camera().meters_per_pixel();
    let (screen_right, screen_up) = marker_screen_basis(state);
    let eye = state.camera().eye_offset();

    for (index, halo) in halos.halos.iter().enumerate() {
        if !halo.is_valid() {
            log::warn!(
                target: "rustial::halos",
                "halo layer item index={index} skipped by WGPU renderer: invalid halo instance"
            );
            continue;
        }

        let resolved_position = rustial_math::GeoCoord::new(
            halo.position.lat,
            halo.position.lon,
            resolve_halo_altitude(halo, state) + halo.clearance_meters,
        );
        let projected = state.camera().projection().project(&resolved_position);
        let anchor = projected.position - scene_origin;
        let (width, height) = resolve_marker_size(halo.size, meters_per_pixel);
        let half_width = width * 0.5;
        let half_height = height * 0.5;
        let min_half = half_width.min(half_height).max(0.001);
        let thickness = (halo.thickness_pixels as f64 * meters_per_pixel).min(min_half);
        let feather = halo.feather_pixels as f64 * meters_per_pixel;
        let inner_radius = ((min_half - thickness) / min_half).clamp(0.0, 1.0);
        let feather_radius = (feather / min_half).clamp(0.0, 1.0);
        items.push(HaloBuildItem {
            instance: HaloInstanceData {
                anchor_half_width: [
                    anchor.x as f32,
                    anchor.y as f32,
                    anchor.z as f32,
                    half_width as f32,
                ],
                right_half_height: [
                    screen_right.x as f32,
                    screen_right.y as f32,
                    screen_right.z as f32,
                    half_height as f32,
                ],
                up_inner_radius: [
                    screen_up.x as f32,
                    screen_up.y as f32,
                    screen_up.z as f32,
                    inner_radius as f32,
                ],
                color: halo.color,
                params: [feather_radius as f32, 0.0, 0.0, 0.0],
            },
            pass: halo_render_pass(halo.depth_policy),
            distance_sq: (anchor - eye).length_squared(),
        });
    }

    items.sort_by(|a, b| b.distance_sq.total_cmp(&a.distance_sq));
    for item in items {
        buckets.instances_mut(item.pass).push(item.instance);
    }

    buckets
}

fn halo_render_pass(depth_policy: OverlayDepthPolicy) -> HaloRenderPass {
    match depth_policy {
        OverlayDepthPolicy::DepthTest => HaloRenderPass::DepthTest,
        OverlayDepthPolicy::DepthTestWithBias => HaloRenderPass::DepthBias,
        OverlayDepthPolicy::AlwaysOnTop => HaloRenderPass::AlwaysOnTop,
    }
}

fn upload_halo_instances(
    device: &wgpu::Device,
    label: &str,
    instances: &[HaloInstanceData],
) -> Option<CachedHaloBucket> {
    if instances.is_empty() {
        return None;
    }
    let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("{label}_instances")),
        contents: bytemuck::cast_slice(instances),
        usage: wgpu::BufferUsages::VERTEX,
    });
    Some(CachedHaloBucket {
        instance_buffer,
        instance_count: instances.len() as u32,
    })
}

fn column_height_range(columns: &rustial_engine::ColumnInstanceSet) -> (f64, f64) {
    let mut min_height = f64::INFINITY;
    let mut max_height = f64::NEG_INFINITY;
    for column in &columns.columns {
        min_height = min_height.min(column.height);
        max_height = max_height.max(column.height);
    }
    if min_height.is_infinite() || max_height.is_infinite() {
        (0.0, 0.0)
    } else {
        (min_height, max_height)
    }
}

fn resolve_point_altitude(point: &rustial_engine::PointInstance, state: &MapState) -> f64 {
    let terrain = state.elevation_at(&point.position).unwrap_or(0.0);
    match point.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => terrain,
        rustial_engine::AltitudeMode::RelativeToGround => terrain + point.position.alt,
        rustial_engine::AltitudeMode::Absolute => point.position.alt,
    }
}

fn resolve_column_base_altitude(column: &rustial_engine::ColumnInstance, state: &MapState) -> f64 {
    let terrain = state.elevation_at(&column.position).unwrap_or(0.0);
    match column.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => terrain + column.base,
        rustial_engine::AltitudeMode::RelativeToGround => {
            terrain + column.position.alt + column.base
        }
        rustial_engine::AltitudeMode::Absolute => column.position.alt + column.base,
    }
}

fn column_set_fingerprint(columns: &rustial_engine::ColumnInstanceSet) -> u64 {
    let mut h = columns.columns.len() as u64;
    for column in &columns.columns {
        h = h
            .wrapping_mul(31)
            .wrapping_add(column.position.lat.to_bits());
        h = h
            .wrapping_mul(31)
            .wrapping_add(column.position.lon.to_bits());
        h = h
            .wrapping_mul(31)
            .wrapping_add(column.position.alt.to_bits());
        h = h.wrapping_mul(31).wrapping_add(column.height.to_bits());
        h = h.wrapping_mul(31).wrapping_add(column.base.to_bits());
        h = h.wrapping_mul(31).wrapping_add(column.width.to_bits());
        h = h.wrapping_mul(31).wrapping_add(column.pick_id);
        h = h.wrapping_mul(31).wrapping_add(match column.altitude_mode {
            rustial_engine::AltitudeMode::ClampToGround => 0,
            rustial_engine::AltitudeMode::RelativeToGround => 1,
            rustial_engine::AltitudeMode::Absolute => 2,
        });
        if let Some(color) = column.color {
            h = h.wrapping_mul(31).wrapping_add(color[0].to_bits() as u64);
            h = h.wrapping_mul(31).wrapping_add(color[1].to_bits() as u64);
            h = h.wrapping_mul(31).wrapping_add(color[2].to_bits() as u64);
            h = h.wrapping_mul(31).wrapping_add(color[3].to_bits() as u64);
        }
    }
    h
}

fn point_set_fingerprint(points: &rustial_engine::PointInstanceSet) -> u64 {
    let mut h = points.points.len() as u64;
    for point in &points.points {
        h = h
            .wrapping_mul(31)
            .wrapping_add(point.position.lat.to_bits());
        h = h
            .wrapping_mul(31)
            .wrapping_add(point.position.lon.to_bits());
        h = h
            .wrapping_mul(31)
            .wrapping_add(point.position.alt.to_bits());
        h = h.wrapping_mul(31).wrapping_add(point.radius.to_bits());
        h = h
            .wrapping_mul(31)
            .wrapping_add(point.intensity.to_bits() as u64);
        h = h.wrapping_mul(31).wrapping_add(point.pick_id);
        h = h.wrapping_mul(31).wrapping_add(match point.altitude_mode {
            rustial_engine::AltitudeMode::ClampToGround => 0,
            rustial_engine::AltitudeMode::RelativeToGround => 1,
            rustial_engine::AltitudeMode::Absolute => 2,
        });
        if let Some(color) = point.color {
            h = h.wrapping_mul(31).wrapping_add(color[0].to_bits() as u64);
            h = h.wrapping_mul(31).wrapping_add(color[1].to_bits() as u64);
            h = h.wrapping_mul(31).wrapping_add(color[2].to_bits() as u64);
            h = h.wrapping_mul(31).wrapping_add(color[3].to_bits() as u64);
        }
    }
    h
}

fn marker_set_fingerprint(markers: &MapMarkerInstanceSet) -> u64 {
    let mut h = markers.generation.wrapping_mul(31) ^ markers.markers.len() as u64;
    for marker in &markers.markers {
        h = h
            .wrapping_mul(31)
            .wrapping_add(marker.position.lat.to_bits());
        h = h
            .wrapping_mul(31)
            .wrapping_add(marker.position.lon.to_bits());
        h = h
            .wrapping_mul(31)
            .wrapping_add(marker.position.alt.to_bits());
        h = hash_marker_size(h, marker.size);
        h = h.wrapping_mul(31).wrapping_add(match marker.glyph {
            MarkerGlyph::Circle => 0,
            MarkerGlyph::Square => 1,
            MarkerGlyph::Diamond => 2,
        });
        h = h.wrapping_mul(31).wrapping_add(match marker.alignment {
            MarkerAlignment::LocalUp => 0,
            MarkerAlignment::ScreenAligned => 1,
        });
        h = h.wrapping_mul(31).wrapping_add(match marker.depth_policy {
            OverlayDepthPolicy::DepthTest => 0,
            OverlayDepthPolicy::DepthTestWithBias => 1,
            OverlayDepthPolicy::AlwaysOnTop => 2,
        });
        h = h.wrapping_mul(31).wrapping_add(match marker.altitude_mode {
            rustial_engine::AltitudeMode::ClampToGround => 0,
            rustial_engine::AltitudeMode::RelativeToGround => 1,
            rustial_engine::AltitudeMode::Absolute => 2,
        });
        h = h
            .wrapping_mul(31)
            .wrapping_add(marker.clearance_meters.to_bits());
        for component in marker.color {
            h = h.wrapping_mul(31).wrapping_add(component.to_bits() as u64);
        }
        h = h.wrapping_mul(31).wrapping_add(marker.pick_id);
    }
    h
}

fn halo_set_fingerprint(halos: &HaloInstanceSet) -> u64 {
    let mut h = halos.generation.wrapping_mul(31) ^ halos.halos.len() as u64;
    for halo in &halos.halos {
        h = h.wrapping_mul(31).wrapping_add(halo.position.lat.to_bits());
        h = h.wrapping_mul(31).wrapping_add(halo.position.lon.to_bits());
        h = h.wrapping_mul(31).wrapping_add(halo.position.alt.to_bits());
        h = hash_marker_size(h, halo.size);
        h = h
            .wrapping_mul(31)
            .wrapping_add(halo.thickness_pixels.to_bits() as u64);
        h = h
            .wrapping_mul(31)
            .wrapping_add(halo.feather_pixels.to_bits() as u64);
        h = h.wrapping_mul(31).wrapping_add(match halo.depth_policy {
            OverlayDepthPolicy::DepthTest => 0,
            OverlayDepthPolicy::DepthTestWithBias => 1,
            OverlayDepthPolicy::AlwaysOnTop => 2,
        });
        h = h.wrapping_mul(31).wrapping_add(match halo.altitude_mode {
            rustial_engine::AltitudeMode::ClampToGround => 0,
            rustial_engine::AltitudeMode::RelativeToGround => 1,
            rustial_engine::AltitudeMode::Absolute => 2,
        });
        h = h
            .wrapping_mul(31)
            .wrapping_add(halo.clearance_meters.to_bits());
        for component in halo.color {
            h = h.wrapping_mul(31).wrapping_add(component.to_bits() as u64);
        }
        h = h.wrapping_mul(31).wrapping_add(halo.pick_id);
    }
    h
}

fn hash_marker_size(mut h: u64, size: MarkerSizeMode) -> u64 {
    match size {
        MarkerSizeMode::Meters { width, height } => {
            h = h.wrapping_mul(31).wrapping_add(0);
            h = h.wrapping_mul(31).wrapping_add(width.to_bits());
            h.wrapping_mul(31).wrapping_add(height.to_bits())
        }
        MarkerSizeMode::Pixels { width, height } => {
            h = h.wrapping_mul(31).wrapping_add(1);
            h = h.wrapping_mul(31).wrapping_add(width.to_bits() as u64);
            h.wrapping_mul(31).wrapping_add(height.to_bits() as u64)
        }
        MarkerSizeMode::Hybrid {
            pixels_width,
            pixels_height,
            min_width_meters,
            min_height_meters,
        } => {
            h = h.wrapping_mul(31).wrapping_add(2);
            h = h
                .wrapping_mul(31)
                .wrapping_add(pixels_width.to_bits() as u64);
            h = h
                .wrapping_mul(31)
                .wrapping_add(pixels_height.to_bits() as u64);
            h = h.wrapping_mul(31).wrapping_add(min_width_meters.to_bits());
            h.wrapping_mul(31).wrapping_add(min_height_meters.to_bits())
        }
    }
}

fn marker_camera_fingerprint(state: &MapState) -> u64 {
    let mut h = state.camera().meters_per_pixel().to_bits();
    for component in state.camera().view_matrix(DVec3::ZERO).to_cols_array() {
        h = h.wrapping_mul(31).wrapping_add(component.to_bits());
    }
    h
}

fn visualization_overlay_intersects_scene_viewport(
    overlay: &VisualizationOverlay,
    state: &MapState,
) -> bool {
    if let VisualizationOverlay::Halos { halos, .. } = overlay {
        if !state.camera().projection().is_tile_compatible() {
            return halos_intersect_frustum(halos, state);
        }
    }

    let scene_origin = state.scene_world_origin();
    let Some(bounds) = visualization_overlay_world_bounds(overlay, state, scene_origin) else {
        return false;
    };
    bounds.intersects(state.scene_viewport_bounds())
}

fn halos_intersect_frustum(halos: &HaloInstanceSet, state: &MapState) -> bool {
    let Some(frustum) = state.frustum() else {
        return false;
    };
    let meters_per_pixel = state.camera().meters_per_pixel();

    halos.halos.iter().any(|halo| {
        if !halo.is_valid() {
            return false;
        }
        let resolved_position = rustial_math::GeoCoord::new(
            halo.position.lat,
            halo.position.lon,
            resolve_halo_altitude(halo, state) + halo.clearance_meters,
        );
        let projected = state.camera().projection().project(&resolved_position);
        let (width, height) = resolve_marker_size(halo.size, meters_per_pixel);
        let radius = width.max(height) * 0.5;
        let center = rustial_math::WorldCoord::new(
            projected.position.x,
            projected.position.y,
            projected.position.z,
        );
        frustum.intersects_sphere(&center, radius)
    })
}

fn visualization_overlay_world_bounds(
    overlay: &VisualizationOverlay,
    state: &MapState,
    scene_origin: DVec3,
) -> Option<rustial_math::WorldBounds> {
    match overlay {
        VisualizationOverlay::GridScalar { grid, .. }
        | VisualizationOverlay::GridExtrusion { grid, .. } => {
            Some(grid_world_bounds(grid, state, scene_origin))
        }
        VisualizationOverlay::Columns { columns, .. } => {
            column_world_bounds(columns, state, scene_origin)
        }
        VisualizationOverlay::Points { points, .. } => {
            point_world_bounds(points, state, scene_origin)
        }
        VisualizationOverlay::Markers { markers, .. } => {
            marker_world_bounds(markers, state, scene_origin)
        }
        VisualizationOverlay::Agents { agents, .. } => agent_world_bounds(agents, state),
        VisualizationOverlay::Halos { halos, .. } => halo_world_bounds(halos, state, scene_origin),
        // Construction grids are centred below the eye and reach the far
        // plane, so they are drawn without bounds culling.
        VisualizationOverlay::ConstructionGrid { .. } => None,
    }
}

fn agent_world_bounds(
    agents: &rustial_engine::AgentInstanceSet,
    state: &MapState,
) -> Option<rustial_math::WorldBounds> {
    // Conservative altitude padding instead of a per-agent
    // `elevation_at` terrain lookup: at one-million-agent scale, an
    // exact terrain-clamped Z bound would mean a million raster
    // samples per frame just to answer a coarse "is this layer on
    // screen at all" visibility question. The padding generously
    // covers everything from below sea level to typical flight
    // ceilings, so culling stays correct (if slightly loose).
    const MIN_ALT_PAD_METERS: f64 = -1000.0;
    const MAX_ALT_PAD_METERS: f64 = 9000.0;

    let mut bounds: Option<rustial_math::WorldBounds> = None;
    for agent in agents.agents.iter() {
        if !agent.is_valid() {
            continue;
        }
        let projected = state.camera().projection().project(&agent.position);
        let radius = (agent.length_meters.max(agent.width_meters) as f64) * 0.5;
        let agent_bounds = rustial_math::WorldBounds::new(
            rustial_math::WorldCoord::new(
                projected.position.x - radius,
                projected.position.y - radius,
                projected.position.z + MIN_ALT_PAD_METERS,
            ),
            rustial_math::WorldCoord::new(
                projected.position.x + radius,
                projected.position.y + radius,
                projected.position.z + MAX_ALT_PAD_METERS,
            ),
        );
        if let Some(existing) = bounds.as_mut() {
            existing.extend(&agent_bounds);
        } else {
            bounds = Some(agent_bounds);
        }
    }
    bounds
}

fn marker_world_bounds(
    markers: &MapMarkerInstanceSet,
    state: &MapState,
    // Bounds are built in absolute projected meters to match
    // `scene_viewport_bounds`; the scene origin is intentionally not applied.
    _scene_origin: DVec3,
) -> Option<rustial_math::WorldBounds> {
    let mut bounds: Option<rustial_math::WorldBounds> = None;
    let meters_per_pixel = state.camera().meters_per_pixel();
    for marker in &markers.markers {
        if validate_marker_instance(marker).is_err() {
            continue;
        }
        let projected = state.camera().projection().project(&marker.position);
        let (width, height) = resolve_marker_size(marker.size, meters_per_pixel);
        let radius = width.max(height) * 0.5;
        let z = resolve_marker_altitude(marker, state) + marker.clearance_meters;
        let marker_bounds = rustial_math::WorldBounds::new(
            rustial_math::WorldCoord::new(
                projected.position.x - radius,
                projected.position.y - radius,
                z - radius,
            ),
            rustial_math::WorldCoord::new(
                projected.position.x + radius,
                projected.position.y + radius,
                z + radius,
            ),
        );
        if let Some(existing) = bounds.as_mut() {
            existing.extend(&marker_bounds);
        } else {
            bounds = Some(marker_bounds);
        }
    }
    bounds
}

fn halo_world_bounds(
    halos: &HaloInstanceSet,
    state: &MapState,
    _scene_origin: DVec3,
) -> Option<rustial_math::WorldBounds> {
    let mut bounds: Option<rustial_math::WorldBounds> = None;
    let meters_per_pixel = state.camera().meters_per_pixel();
    for halo in &halos.halos {
        if !halo.is_valid() {
            continue;
        }
        let resolved_position = rustial_math::GeoCoord::new(
            halo.position.lat,
            halo.position.lon,
            resolve_halo_altitude(halo, state) + halo.clearance_meters,
        );
        let projected = state.camera().projection().project(&resolved_position);
        let (width, height) = resolve_marker_size(halo.size, meters_per_pixel);
        let radius = width.max(height) * 0.5;
        let halo_bounds = rustial_math::WorldBounds::new(
            rustial_math::WorldCoord::new(
                projected.position.x - radius,
                projected.position.y - radius,
                projected.position.z - radius,
            ),
            rustial_math::WorldCoord::new(
                projected.position.x + radius,
                projected.position.y + radius,
                projected.position.z + radius,
            ),
        );
        if let Some(existing) = bounds.as_mut() {
            existing.extend(&halo_bounds);
        } else {
            bounds = Some(halo_bounds);
        }
    }
    bounds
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

fn resolve_marker_altitude(marker: &MapMarkerInstance, state: &MapState) -> f64 {
    let terrain = state.elevation_at(&marker.position).unwrap_or(0.0);
    match marker.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => terrain,
        rustial_engine::AltitudeMode::RelativeToGround => terrain + marker.position.alt,
        rustial_engine::AltitudeMode::Absolute => marker.position.alt,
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

fn resolve_agent_altitude(agent: &rustial_engine::AgentInstance, state: &MapState) -> f64 {
    match agent.altitude_mode {
        rustial_engine::AltitudeMode::ClampToGround => {
            state.elevation_at(&agent.position).unwrap_or(0.0)
        }
        rustial_engine::AltitudeMode::RelativeToGround => {
            state.elevation_at(&agent.position).unwrap_or(0.0) + agent.position.alt
        }
        rustial_engine::AltitudeMode::Absolute => agent.position.alt,
    }
}

fn validate_marker_instance(marker: &MapMarkerInstance) -> Result<(), &'static str> {
    if !marker.position.lat.is_finite()
        || !marker.position.lon.is_finite()
        || !marker.position.alt.is_finite()
    {
        return Err("position contains a non-finite coordinate");
    }
    if !marker.clearance_meters.is_finite() {
        return Err("clearance is not finite");
    }
    if marker.color.iter().any(|component| !component.is_finite()) {
        return Err("color contains a non-finite component");
    }
    match marker.size {
        MarkerSizeMode::Meters { width, height } => validate_marker_size_pair(width, height),
        MarkerSizeMode::Pixels { width, height } => {
            validate_marker_size_pair(width as f64, height as f64)
        }
        MarkerSizeMode::Hybrid {
            pixels_width,
            pixels_height,
            min_width_meters,
            min_height_meters,
        } => validate_marker_size_pair(pixels_width as f64, pixels_height as f64)
            .and_then(|_| validate_marker_size_pair(min_width_meters, min_height_meters)),
    }
}

fn validate_marker_size_pair(width: f64, height: f64) -> Result<(), &'static str> {
    if !width.is_finite() || !height.is_finite() {
        return Err("size contains a non-finite component");
    }
    if width <= 0.0 || height <= 0.0 {
        return Err("size must be positive");
    }
    Ok(())
}

fn marker_screen_basis(state: &MapState) -> (DVec3, DVec3) {
    let inv_view = state.camera().view_matrix(DVec3::ZERO).inverse();
    let right = normalize_or(inv_view.transform_vector3(DVec3::X), DVec3::X);
    let up = normalize_or(inv_view.transform_vector3(DVec3::Y), DVec3::Y);
    (right, up)
}

fn marker_local_basis(projection: CameraProjection, projected_position: DVec3) -> (DVec3, DVec3) {
    match projection {
        CameraProjection::Globe => {
            let normal = if projected_position.length_squared() > 1.0 {
                normalize_or(projected_position, DVec3::Z)
            } else {
                DVec3::Z
            };
            let reference = if normal.z.abs() < 0.9 {
                DVec3::Z
            } else {
                DVec3::Y
            };
            let right = normalize_or(reference.cross(normal), DVec3::X);
            let up = normalize_or(normal.cross(right), DVec3::Y);
            (right, up)
        }
        CameraProjection::WebMercator
        | CameraProjection::Equirectangular
        | CameraProjection::VerticalPerspective { .. } => (DVec3::X, DVec3::Y),
    }
}

fn normalize_or(value: DVec3, fallback: DVec3) -> DVec3 {
    if value.length_squared() > 1.0e-24 {
        value.normalize()
    } else {
        fallback
    }
}

fn marker_glyph_code(glyph: &MarkerGlyph) -> f32 {
    match glyph {
        MarkerGlyph::Circle => 0.0,
        MarkerGlyph::Square => 1.0,
        MarkerGlyph::Diamond => 2.0,
    }
}

fn grid_world_bounds(
    grid: &rustial_engine::GeoGrid,
    state: &MapState,
    // Bounds are built in absolute projected meters to match
    // `scene_viewport_bounds`; the scene origin is intentionally not applied.
    _scene_origin: DVec3,
) -> rustial_math::WorldBounds {
    let corners = [
        grid_corner_coord(grid, 0, 0, state),
        grid_corner_coord(grid, 0, grid.cols, state),
        grid_corner_coord(grid, grid.rows, 0, state),
        grid_corner_coord(grid, grid.rows, grid.cols, state),
    ];
    let projected: Vec<_> = corners
        .iter()
        .map(|coord| state.camera().projection().project(coord))
        .collect();
    let mut bounds = rustial_math::WorldBounds::new(
        rustial_math::WorldCoord::new(
            projected[0].position.x,
            projected[0].position.y,
            projected[0].position.z,
        ),
        rustial_math::WorldCoord::new(
            projected[0].position.x,
            projected[0].position.y,
            projected[0].position.z,
        ),
    );
    for projected in projected.into_iter().skip(1) {
        bounds.extend_point(&rustial_math::WorldCoord::new(
            projected.position.x,
            projected.position.y,
            projected.position.z,
        ));
    }
    bounds
}

fn point_world_bounds(
    points: &rustial_engine::PointInstanceSet,
    state: &MapState,
    // Bounds are built in absolute projected meters to match
    // `scene_viewport_bounds`; the scene origin is intentionally not applied.
    _scene_origin: DVec3,
) -> Option<rustial_math::WorldBounds> {
    let mut bounds: Option<rustial_math::WorldBounds> = None;
    for point in &points.points {
        let projected = state.camera().projection().project(&point.position);
        let radius = point.radius;
        let center_z = resolve_point_altitude(point, state);
        let point_bounds = rustial_math::WorldBounds::new(
            rustial_math::WorldCoord::new(
                projected.position.x - radius,
                projected.position.y - radius,
                center_z - radius,
            ),
            rustial_math::WorldCoord::new(
                projected.position.x + radius,
                projected.position.y + radius,
                center_z + radius,
            ),
        );
        if let Some(existing) = bounds.as_mut() {
            existing.extend(&point_bounds);
        } else {
            bounds = Some(point_bounds);
        }
    }
    bounds
}

fn column_world_bounds(
    columns: &rustial_engine::ColumnInstanceSet,
    state: &MapState,
    // Bounds are built in absolute projected meters to match
    // `scene_viewport_bounds`; the scene origin is intentionally not applied.
    _scene_origin: DVec3,
) -> Option<rustial_math::WorldBounds> {
    let mut bounds: Option<rustial_math::WorldBounds> = None;
    for column in &columns.columns {
        let projected = state.camera().projection().project(&column.position);
        let base_z = resolve_column_base_altitude(column, state);
        let half_width = column.width * 0.5;
        let column_bounds = rustial_math::WorldBounds::new(
            rustial_math::WorldCoord::new(
                projected.position.x - half_width,
                projected.position.y - half_width,
                base_z,
            ),
            rustial_math::WorldCoord::new(
                projected.position.x + half_width,
                projected.position.y + half_width,
                base_z + column.height,
            ),
        );
        if let Some(existing) = bounds.as_mut() {
            existing.extend(&column_bounds);
        } else {
            bounds = Some(column_bounds);
        }
    }
    bounds
}

fn build_shared_terrain_grid(resolution: usize) -> (Vec<TerrainGridVertex>, Vec<u32>) {
    let res = resolution.max(2);
    let mut vertices = Vec::with_capacity(res * res);
    let mut indices = Vec::with_capacity((res - 1) * (res - 1) * 6);

    for row in 0..res {
        for col in 0..res {
            let u = col as f32 / (res - 1) as f32;
            let v = row as f32 / (res - 1) as f32;
            vertices.push(TerrainGridVertex {
                uv: [u, v],
                skirt: 0.0,
            });
        }
    }

    for row in 0..(res - 1) {
        for col in 0..(res - 1) {
            let tl = (row * res + col) as u32;
            let tr = tl + 1;
            let bl = ((row + 1) * res + col) as u32;
            let br = bl + 1;
            indices.extend_from_slice(&[tl, bl, tr, tr, bl, br]);
        }
    }

    let edges: [Vec<usize>; 4] = [
        (0..res).collect(),
        ((res - 1) * res..res * res).collect(),
        (0..res).map(|r| r * res).collect(),
        (0..res).map(|r| r * res + res - 1).collect(),
    ];

    for edge in &edges {
        for i in 0..edge.len() - 1 {
            let a = edge[i] as u32;
            let b = edge[i + 1] as u32;
            let uv_a = vertices[edge[i]].uv;
            let uv_b = vertices[edge[i + 1]].uv;
            let base_a = vertices.len() as u32;
            let base_b = base_a + 1;
            vertices.push(TerrainGridVertex {
                uv: uv_a,
                skirt: 1.0,
            });
            vertices.push(TerrainGridVertex {
                uv: uv_b,
                skirt: 1.0,
            });
            indices.extend_from_slice(&[a, base_a, b, b, base_a, base_b]);
        }
    }

    (vertices, indices)
}

fn build_terrain_tile_uniform(
    mesh: &TerrainMeshData,
    elevation: &rustial_engine::TerrainElevationTexture,
    state: &MapState,
    scene_origin: DVec3,
    atlas_uv_rect: [f32; 4],
) -> TerrainTileUniform {
    let nw = rustial_math::tile_to_geo(&mesh.tile);
    let se = rustial_math::tile_xy_to_geo(
        mesh.tile.zoom,
        mesh.tile.x as f64 + 1.0,
        mesh.tile.y as f64 + 1.0,
    );
    let projection_kind = match state.camera().projection() {
        rustial_engine::CameraProjection::WebMercator => 0.0,
        rustial_engine::CameraProjection::Equirectangular => 1.0,
        _ => 0.0,
    };
    let skirt = rustial_engine::effective_skirt_height(mesh) as f32;
    let skirt_base = (elevation.min_elev * mesh.vertical_exaggeration - skirt).max(-skirt * 3.0);
    let elev_region = rustial_engine::elevation_region_in_texture_space(
        mesh.elevation_region,
        elevation.width,
        elevation.height,
    );
    TerrainTileUniform {
        geo_bounds: [nw.lat as f32, nw.lon as f32, se.lat as f32, se.lon as f32],
        scene_origin: [
            scene_origin.x as f32,
            scene_origin.y as f32,
            scene_origin.z as f32,
            projection_kind,
        ],
        elev_params: [
            mesh.vertical_exaggeration,
            skirt_base,
            elevation.min_elev,
            elevation.max_elev,
        ],
        elev_region: [
            elev_region.u_min,
            elev_region.v_min,
            elev_region.u_max,
            elev_region.v_max,
        ],
        atlas_uv_rect,
    }
}

fn build_material_uniform(mat: &PbrMaterial) -> MaterialUniform {
    let mut flags = 0_u32;
    if mat.base_color_texture.is_some() {
        flags |= MaterialFlags::HAS_BASE_COLOR_TEX;
    }
    if mat.normal_texture.is_some() {
        flags |= MaterialFlags::HAS_NORMAL_TEX;
    }
    if mat.metallic_roughness_texture.is_some() {
        flags |= MaterialFlags::HAS_METALLIC_ROUGHNESS_TEX;
    }
    if mat.occlusion_texture.is_some() {
        flags |= MaterialFlags::HAS_OCCLUSION_TEX;
    }
    if mat.emissive_texture.is_some() {
        flags |= MaterialFlags::HAS_EMISSIVE_TEX;
    }
    if mat.ambient_texture.is_some() {
        flags |= MaterialFlags::HAS_AMBIENT_TEX;
    }
    if mat.specular_texture.is_some() {
        flags |= MaterialFlags::HAS_SPECULAR_TEX;
    }
    if mat.shininess_texture.is_some() {
        flags |= MaterialFlags::HAS_SHININESS_TEX;
    }
    if mat.opacity_texture.is_some() {
        flags |= MaterialFlags::HAS_OPACITY_TEX;
    }
    if matches!(mat.alpha_mode, AlphaMode::Mask) {
        flags |= MaterialFlags::ALPHA_MASK;
    }
    if matches!(mat.alpha_mode, AlphaMode::Blend) {
        flags |= MaterialFlags::ALPHA_BLEND;
    }
    if mat.double_sided {
        flags |= MaterialFlags::DOUBLE_SIDED;
    }

    MaterialUniform {
        base_color_factor: mat.base_color_factor,
        emissive_factor: [
            mat.emissive_factor[0],
            mat.emissive_factor[1],
            mat.emissive_factor[2],
            mat.emissive_strength,
        ],
        ambient_factor: [
            mat.ambient_factor[0],
            mat.ambient_factor[1],
            mat.ambient_factor[2],
            0.0,
        ],
        specular_factor: [
            mat.specular_factor[0],
            mat.specular_factor[1],
            mat.specular_factor[2],
            0.0,
        ],
        surface: [
            mat.metallic_factor,
            mat.roughness_factor,
            mat.alpha_cutoff,
            mat.shininess.unwrap_or(-1.0),
        ],
        flags: [flags, 0, 0, 0],
    }
}

fn model_material_textures(material: &PbrMaterial) -> [Option<rustial_engine::ModelTexture>; 9] {
    [
        material.base_color_texture,
        material.normal_texture,
        material.metallic_roughness_texture,
        material.occlusion_texture,
        material.emissive_texture,
        material.ambient_texture,
        material.specular_texture,
        material.shininess_texture,
        material.opacity_texture,
    ]
}

fn build_model_vertices(primitive: &ModelPrimitive, material: &PbrMaterial) -> Vec<ModelVertex> {
    let uv = |texture: Option<rustial_engine::ModelTexture>, vertex: usize| {
        texture
            .and_then(|texture| primitive.texcoords.get(texture.texcoord_set as usize))
            .and_then(|values| values.get(vertex))
            .copied()
            .unwrap_or([0.0, 0.0])
    };
    primitive
        .positions
        .iter()
        .enumerate()
        .map(|(index, position)| ModelVertex {
            position: *position,
            normal: primitive.normals[index],
            color: primitive
                .colors
                .first()
                .and_then(|colors| colors.get(index))
                .copied()
                .unwrap_or([1.0; 4]),
            base_color_uv: uv(material.base_color_texture, index),
            normal_uv: uv(material.normal_texture, index),
            metallic_roughness_uv: uv(material.metallic_roughness_texture, index),
            occlusion_uv: uv(material.occlusion_texture, index),
            emissive_uv: uv(material.emissive_texture, index),
            ambient_uv: uv(material.ambient_texture, index),
            specular_uv: uv(material.specular_texture, index),
            shininess_uv: uv(material.shininess_texture, index),
            opacity_uv: uv(material.opacity_texture, index),
        })
        .collect()
}

fn model_normal_matrix(transform: Mat4) -> Mat4 {
    let normal = Mat3::from_mat4(transform).inverse().transpose();
    if normal.is_finite() {
        Mat4::from_mat3(normal)
    } else {
        Mat4::IDENTITY
    }
}

fn upload_model_image(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    image: &ModelImage,
) -> wgpu::Texture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: image.name.as_deref(),
        size: wgpu::Extent3d {
            width: image.width,
            height: image.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let unpadded_bytes_per_row = image.width as usize * 4;
    let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(256) * 256;
    let upload;
    let data = if padded_bytes_per_row == unpadded_bytes_per_row {
        image.data.as_ref()
    } else {
        upload = {
            let mut padded = vec![0_u8; padded_bytes_per_row * image.height as usize];
            for row in 0..image.height as usize {
                let source = row * unpadded_bytes_per_row;
                let destination = row * padded_bytes_per_row;
                padded[destination..destination + unpadded_bytes_per_row]
                    .copy_from_slice(&image.data[source..source + unpadded_bytes_per_row]);
            }
            padded
        };
        &upload
    };
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(padded_bytes_per_row as u32),
            rows_per_image: Some(image.height),
        },
        wgpu::Extent3d {
            width: image.width,
            height: image.height,
            depth_or_array_layers: 1,
        },
    );
    texture
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustial_engine::{
        symbols::{
            PlacedSymbol, SymbolAnchor, SymbolCollisionBox, SymbolIconTextFit, SymbolPlacement,
            SymbolWritingMode,
        },
        ColorRamp, ColorStop, ColumnInstance, ColumnInstanceSet, GeoCoord, GeoGrid,
        MapMarkerInstance, MapMarkerInstanceSet, ModelBounds, ModelGeometry, ModelMaterialId,
        ModelNode, ModelNodeId, ModelScene, ModelSceneId, ModelTexture, PointInstance,
        PointInstanceSet, VisualizationOverlay,
    };

    fn visible_tile_with_fade(fade_opacity: f32) -> VisibleTile {
        let id = TileId::new(3, 4, 2);
        VisibleTile {
            target: id,
            actual: id,
            data: None,
            fade_opacity,
        }
    }

    fn test_ramp() -> ColorRamp {
        ColorRamp::new(vec![
            ColorStop {
                value: 0.0,
                color: [0.0, 0.0, 1.0, 0.5],
            },
            ColorStop {
                value: 1.0,
                color: [1.0, 0.0, 0.0, 0.8],
            },
        ])
    }

    #[test]
    fn tile_batch_cache_key_changes_when_fade_opacity_changes() {
        let a = [visible_tile_with_fade(0.25)];
        let b = [visible_tile_with_fade(0.75)];

        let key_a = TileBatchCacheKey::new(
            &a,
            DVec3::ZERO,
            rustial_engine::CameraProjection::WebMercator,
        );
        let key_b = TileBatchCacheKey::new(
            &b,
            DVec3::ZERO,
            rustial_engine::CameraProjection::WebMercator,
        );

        assert_ne!(
            key_a, key_b,
            "tile batch cache key must include fade-sensitive inputs"
        );
    }

    #[test]
    fn tile_batch_cache_key_stays_equal_when_fade_opacity_matches() {
        let a = [visible_tile_with_fade(1.0)];
        let b = [visible_tile_with_fade(1.0)];

        let key_a = TileBatchCacheKey::new(
            &a,
            DVec3::ZERO,
            rustial_engine::CameraProjection::WebMercator,
        );
        let key_b = TileBatchCacheKey::new(
            &b,
            DVec3::ZERO,
            rustial_engine::CameraProjection::WebMercator,
        );

        assert_eq!(key_a, key_b);
    }

    fn test_symbol(id: &str, text: &str, font_stack: &str) -> PlacedSymbol {
        PlacedSymbol {
            id: id.to_owned(),
            layer_id: None,
            source_id: None,
            source_layer: None,
            source_tile: None,
            feature_id: format!("feature-{id}"),
            feature_index: 0,
            placement: SymbolPlacement::Point,
            anchor: GeoCoord::from_lat_lon(0.0, 0.0),
            world_anchor: [0.0, 0.0, 0.0],
            text: Some(text.to_owned()),
            icon_image: None,
            font_stack: font_stack.to_owned(),
            cross_tile_id: format!("cross-{id}"),
            rotation_rad: 0.0,
            collision_box: SymbolCollisionBox {
                min: [-8.0, -8.0],
                max: [8.0, 8.0],
            },
            anchor_mode: SymbolAnchor::Center,
            writing_mode: SymbolWritingMode::Horizontal,
            offset_px: [0.0, 0.0],
            radial_offset: None,
            text_max_width: None,
            text_line_height: None,
            text_letter_spacing: None,
            icon_text_fit: SymbolIconTextFit::None,
            icon_text_fit_padding: [0.0; 4],
            size_px: 16.0,
            fill_color: [1.0, 1.0, 1.0, 1.0],
            halo_color: [0.0, 0.0, 0.0, 1.0],
            opacity: 1.0,
            occluded_opacity: 0.0,
            visible: true,
            glyph_quads: Vec::new(),
        }
    }

    #[test]
    fn occlusion_symbol_copy_dims_fill_and_halo() {
        let mut symbol = test_symbol("harbor", "Harbor", "Noto Sans");
        symbol.opacity = 0.8;
        symbol.occluded_opacity = 0.25;
        symbol.halo_color[3] = 0.6;

        let dimmed = symbols_for_occlusion(&[symbol]);
        assert_eq!(dimmed.len(), 1);
        assert!((dimmed[0].opacity - 0.2).abs() < f32::EPSILON);
        assert!((dimmed[0].halo_color[3] - 0.15).abs() < f32::EPSILON);
    }

    fn vector_batch_cache_needs_rebuild(
        previous: Option<&VectorBatchCacheKey>,
        next: &VectorBatchCacheKey,
    ) -> bool {
        // Cache rebuild is required whenever the compact key changes.
        previous != Some(next)
    }

    #[test]
    fn symbol_atlas_cache_key_ignores_symbol_order_for_same_glyph_set() {
        let a = vec![
            test_symbol("a", "AB", "Inter"),
            test_symbol("b", "C", "Inter"),
        ];
        let b = vec![
            test_symbol("b", "C", "Inter"),
            test_symbol("a", "AB", "Inter"),
        ];

        let key_a = SymbolAtlasCacheKey::new(&a, SymbolProviderRevision(0));
        let key_b = SymbolAtlasCacheKey::new(&b, SymbolProviderRevision(0));

        assert_eq!(key_a, key_b);
    }

    #[test]
    fn symbol_batch_cache_key_changes_for_same_size_symbol_opacity_update() {
        let a = vec![test_symbol("a", "Main St", "Inter")];
        let mut b = a.clone();
        b[0].opacity = 0.4;

        let key_a = SymbolBatchCacheKey::new(
            &a,
            DVec3::ZERO,
            rustial_engine::CameraProjection::WebMercator,
            SymbolAtlasCacheKey::new(&a, SymbolProviderRevision(0)).fingerprint(),
            SymbolProviderRevision(0),
        );
        let key_b = SymbolBatchCacheKey::new(
            &b,
            DVec3::ZERO,
            rustial_engine::CameraProjection::WebMercator,
            SymbolAtlasCacheKey::new(&b, SymbolProviderRevision(0)).fingerprint(),
            SymbolProviderRevision(0),
        );

        assert_ne!(key_a, key_b);
    }

    #[test]
    fn symbol_cache_keys_change_when_provider_revision_changes() {
        let symbols = vec![test_symbol("a", "Main St", "Inter")];
        let atlas_v0 = SymbolAtlasCacheKey::new(&symbols, SymbolProviderRevision(0));
        let atlas_v1 = SymbolAtlasCacheKey::new(&symbols, SymbolProviderRevision(1));
        assert_ne!(atlas_v0, atlas_v1);

        let batch_v0 = SymbolBatchCacheKey::new(
            &symbols,
            DVec3::ZERO,
            rustial_engine::CameraProjection::WebMercator,
            atlas_v0.fingerprint(),
            SymbolProviderRevision(0),
        );
        let batch_v1 = SymbolBatchCacheKey::new(
            &symbols,
            DVec3::ZERO,
            rustial_engine::CameraProjection::WebMercator,
            atlas_v1.fingerprint(),
            SymbolProviderRevision(1),
        );
        assert_ne!(batch_v0, batch_v1);
    }

    fn simple_vector_mesh() -> VectorMeshData {
        let mut mesh = VectorMeshData {
            layer_name: "roads".to_owned(),
            data_generation: 1,
            batch_index: 0,
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            colors: vec![
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
            ],
            indices: vec![0, 1, 2],
            ..VectorMeshData::default()
        };
        mesh.refresh_cache_fingerprint();
        mesh
    }

    fn simple_circle_vector_mesh() -> VectorMeshData {
        let mut mesh = VectorMeshData {
            layer_name: "stations".to_owned(),
            data_generation: 1,
            render_mode: VectorRenderMode::Circle,
            circle_instances: vec![rustial_engine::CircleInstanceData {
                center: [1.0, 2.0, 3.0],
                radius: 10.0,
                color: [0.1, 0.2, 0.3, 0.4],
                stroke_color: [0.5, 0.6, 0.7, 0.8],
                stroke_width: 2.0,
                blur: 0.25,
            }],
            ..VectorMeshData::default()
        };
        mesh.refresh_cache_fingerprint();
        mesh
    }

    fn simple_model_asset() -> ModelAsset {
        ModelAsset::new(
            vec![ModelScene {
                name: None,
                roots: vec![ModelNodeId::new(0)],
            }],
            Some(ModelSceneId::new(0)),
            vec![ModelNode {
                name: None,
                local_transform: glam::DMat4::IDENTITY,
                geometry: Some(ModelGeometryId::new(0)),
                children: Vec::new(),
            }],
            vec![ModelGeometry {
                name: None,
                primitives: vec![ModelPrimitive {
                    positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    normals: vec![[0.0, 0.0, 1.0]; 3],
                    tangents: None,
                    texcoords: vec![vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]],
                    colors: vec![],
                    indices: vec![0, 1, 2],
                    material: ModelMaterialId::new(0),
                }],
            }],
            vec![PbrMaterial::default()],
            vec![],
            glam::DMat4::IDENTITY,
        )
        .expect("valid model asset")
    }

    fn simple_model_draw(transform: Mat4) -> PreparedModelDraw {
        PreparedModelDraw {
            asset: simple_model_asset(),
            placement: 7,
            scene: ModelSceneId::new(0),
            geometry: ModelGeometryId::new(0),
            primitive: 0,
            transform,
            bounds: ModelBounds {
                min: DVec3::ZERO,
                max: DVec3::ONE,
            },
        }
    }

    #[test]
    fn model_asset_clones_retain_stable_allocation_identity() {
        let asset = simple_model_asset();
        let cloned = asset.clone();
        assert!(asset.ptr_eq(&cloned));
    }

    #[test]
    fn prepared_transform_identity_tracks_exact_matrix_changes() {
        let draw = simple_model_draw(Mat4::IDENTITY);
        let exact_a = ModelTransformExactIdentity::new(std::slice::from_ref(&draw));
        let mut changed = draw;
        changed.transform.w_axis.x += 0.0001;
        let exact_b = ModelTransformExactIdentity::new(std::slice::from_ref(&changed));
        assert_ne!(exact_a, exact_b);
    }

    #[test]
    fn model_vertices_honor_each_texture_texcoord_set_and_vertex_color() {
        let mut primitive = simple_model_asset().geometries()[0].primitives[0].clone();
        primitive.texcoords.push(vec![[0.25, 0.5]; 3]);
        primitive.colors.push(vec![[0.25, 0.5, 0.75, 1.0]; 3]);
        let material = PbrMaterial {
            base_color_texture: Some(ModelTexture {
                image: rustial_engine::ModelImageId::new(0),
                texcoord_set: 0,
            }),
            normal_texture: Some(ModelTexture {
                image: rustial_engine::ModelImageId::new(0),
                texcoord_set: 1,
            }),
            ..PbrMaterial::default()
        };
        let vertices = build_model_vertices(&primitive, &material);
        assert_eq!(vertices[0].base_color_uv, [0.0, 0.0]);
        assert_eq!(vertices[0].normal_uv, [0.25, 0.5]);
        assert_eq!(vertices[0].color, [0.25, 0.5, 0.75, 1.0]);
    }

    fn test_vector_batch_cache_key(meshes: &[VectorMeshData]) -> VectorBatchCacheKey {
        let layers = meshes
            .iter()
            .map(|mesh| vector_mesh_fingerprint(mesh, mesh.compute_cache_fingerprint()))
            .collect();
        VectorBatchCacheKey::new(layers, DVec3::ZERO)
    }

    #[test]
    fn batch_cache_keys_use_exact_sub_centimeter_origin_bits() {
        let origin_a = DVec3::new(10.0, 20.0, 30.0);
        let origin_b = DVec3::new(10.004, 20.0, 30.0);

        let tile_a =
            TileBatchCacheKey::new(&[], origin_a, rustial_engine::CameraProjection::WebMercator);
        let tile_b =
            TileBatchCacheKey::new(&[], origin_b, rustial_engine::CameraProjection::WebMercator);
        assert_ne!(tile_a.origin, tile_b.origin);

        let vector_a = VectorBatchCacheKey::new(Vec::new(), origin_a);
        let vector_b = VectorBatchCacheKey::new(Vec::new(), origin_b);
        assert_ne!(vector_a.origin, vector_b.origin);

        let symbol_a = SymbolBatchCacheKey::new(
            &[],
            origin_a,
            rustial_engine::CameraProjection::WebMercator,
            0,
            SymbolProviderRevision::default(),
        );
        let symbol_b = SymbolBatchCacheKey::new(
            &[],
            origin_b,
            rustial_engine::CameraProjection::WebMercator,
            0,
            SymbolProviderRevision::default(),
        );
        assert_ne!(symbol_a.origin, symbol_b.origin);
        assert_ne!(
            exact_scene_origin_key(origin_a),
            exact_scene_origin_key(origin_b)
        );
    }

    #[test]
    fn vector_batch_cache_key_changes_on_same_size_data_generation_update() {
        let a = vec![simple_vector_mesh()];
        let mut b = a.clone();
        b[0].data_generation = 2;
        // Keep mesh sizes unchanged to guard the prior stale-cache failure.
        assert_eq!(a[0].positions.len(), b[0].positions.len());
        assert_eq!(a[0].indices.len(), b[0].indices.len());

        let key_a = test_vector_batch_cache_key(&a);
        let key_b = test_vector_batch_cache_key(&b);

        assert_ne!(key_a, key_b);
    }

    #[test]
    fn vector_batch_cache_key_changes_on_same_size_vertex_content_update() {
        let a = vec![simple_vector_mesh()];
        let mut b = a.clone();
        b[0].positions[0][0] = 2.0;
        assert_eq!(a[0].positions.len(), b[0].positions.len());
        assert_eq!(a[0].indices.len(), b[0].indices.len());
        assert_eq!(a[0].data_generation, b[0].data_generation);

        let key_a = test_vector_batch_cache_key(&a);
        let key_b = test_vector_batch_cache_key(&b);

        assert_ne!(key_a, key_b);
        assert!(vector_batch_cache_needs_rebuild(Some(&key_a), &key_b));
    }

    #[test]
    fn vector_batch_cache_key_ignores_stale_precomputed_mesh_fingerprint() {
        let a = vec![simple_vector_mesh()];
        let mut b = a.clone();
        // Mutate payload without refreshing `cache_fingerprint`: cache-key
        // generation must still detect the content delta.
        b[0].positions[1][1] += 3.5;
        let key_a = test_vector_batch_cache_key(&a);
        let key_b = test_vector_batch_cache_key(&b);
        assert_ne!(key_a, key_b);
    }

    #[test]
    fn vector_batch_cache_rebuilds_for_each_same_size_circle_field_update() {
        type CircleMutation = fn(&mut rustial_engine::CircleInstanceData);
        let cases: [(&str, CircleMutation); 6] = [
            ("center", |circle| circle.center[0] += 1.0),
            ("radius", |circle| circle.radius += 1.0),
            ("color", |circle| circle.color[0] += 0.1),
            ("stroke_color", |circle| circle.stroke_color[0] += 0.1),
            ("stroke_width", |circle| circle.stroke_width += 1.0),
            ("blur", |circle| circle.blur += 0.1),
        ];

        for (field, update) in cases {
            let a = vec![simple_circle_vector_mesh()];
            let mut b = a.clone();
            update(&mut b[0].circle_instances[0]);
            // Circle payload is part of the precomputed mesh fingerprint.
            b[0].refresh_cache_fingerprint();
            assert_eq!(
                a[0].circle_instances.len(),
                b[0].circle_instances.len(),
                "{field} mutation must preserve circle count"
            );
            assert_eq!(
                a[0].data_generation, b[0].data_generation,
                "{field} mutation must be detected independently of geometry generation"
            );

            let key_a = test_vector_batch_cache_key(&a);
            let key_b = test_vector_batch_cache_key(&b);

            assert_ne!(key_a, key_b, "{field} must invalidate the cache key");
            assert!(
                vector_batch_cache_needs_rebuild(Some(&key_a), &key_b),
                "{field} update must trigger a GPU batch rebuild"
            );
        }
    }

    #[test]
    fn model_transform_fingerprint_changes_for_exact_prepared_matrix_change() {
        let a = vec![simple_model_draw(Mat4::IDENTITY)];
        let mut b = a.clone();
        b[0].transform.w_axis.x += 0.000_1;
        let key_a = WgpuMapRenderer::model_transform_fingerprint(&a);
        let key_b = WgpuMapRenderer::model_transform_fingerprint(&b);
        assert_ne!(key_a, key_b);
    }

    #[test]
    fn model_normal_matrix_is_inverse_transpose_for_nonuniform_scale() {
        let transform = Mat4::from_scale(glam::Vec3::new(2.0, 4.0, 8.0));
        let normal = model_normal_matrix(transform);
        assert_eq!(normal.x_axis.x, 0.5);
        assert_eq!(normal.y_axis.y, 0.25);
        assert_eq!(normal.z_axis.z, 0.125);
    }

    #[test]
    fn select_lru_eviction_keys_evicts_oldest_entries_until_budget_fits() {
        let candidates = vec![
            CacheEvictionCandidate {
                key: 1_u32,
                last_used_epoch: 4,
                bytes: 50,
            },
            CacheEvictionCandidate {
                key: 2_u32,
                last_used_epoch: 1,
                bytes: 40,
            },
            CacheEvictionCandidate {
                key: 3_u32,
                last_used_epoch: 2,
                bytes: 35,
            },
        ];
        let evicted = select_lru_eviction_keys(&candidates, 125, 60);
        assert_eq!(evicted, vec![2, 3]);
    }

    #[test]
    fn material_uniform_encodes_alpha_and_sidedness_flags() {
        let material = PbrMaterial {
            alpha_mode: AlphaMode::Blend,
            double_sided: true,
            shininess: Some(32.0),
            ..PbrMaterial::default()
        };
        let uniform = build_material_uniform(&material);
        assert_ne!(uniform.flags[0] & MaterialFlags::ALPHA_BLEND, 0);
        assert_ne!(uniform.flags[0] & MaterialFlags::DOUBLE_SIDED, 0);
        assert_eq!(uniform.surface[3], 32.0);
    }

    #[test]
    fn diff_column_instance_ranges_tracks_contiguous_changes() {
        let old = vec![
            ColumnInstanceData {
                base_position: [0.0, 0.0, 0.0],
                dimensions: [1.0, 2.0, 0.0, 0.0],
                color: [1.0, 0.0, 0.0, 1.0],
            },
            ColumnInstanceData {
                base_position: [1.0, 0.0, 0.0],
                dimensions: [1.0, 2.0, 0.0, 0.0],
                color: [0.0, 1.0, 0.0, 1.0],
            },
            ColumnInstanceData {
                base_position: [2.0, 0.0, 0.0],
                dimensions: [1.0, 2.0, 0.0, 0.0],
                color: [0.0, 0.0, 1.0, 1.0],
            },
            ColumnInstanceData {
                base_position: [3.0, 0.0, 0.0],
                dimensions: [1.0, 2.0, 0.0, 0.0],
                color: [1.0, 1.0, 0.0, 1.0],
            },
        ];
        let mut new = old.clone();
        new[1].dimensions[1] = 4.0;
        new[2].color = [1.0, 0.0, 1.0, 1.0];

        assert_eq!(diff_column_instance_ranges(&old, &new), vec![1..3]);
    }

    #[test]
    fn diff_column_instance_ranges_splits_disjoint_changes() {
        let old = vec![
            ColumnInstanceData {
                base_position: [0.0, 0.0, 0.0],
                dimensions: [1.0, 2.0, 0.0, 0.0],
                color: [1.0, 0.0, 0.0, 1.0],
            },
            ColumnInstanceData {
                base_position: [1.0, 0.0, 0.0],
                dimensions: [1.0, 2.0, 0.0, 0.0],
                color: [0.0, 1.0, 0.0, 1.0],
            },
            ColumnInstanceData {
                base_position: [2.0, 0.0, 0.0],
                dimensions: [1.0, 2.0, 0.0, 0.0],
                color: [0.0, 0.0, 1.0, 1.0],
            },
        ];
        let mut new = old.clone();
        new[0].dimensions[0] = 3.0;
        new[2].base_position[2] = 5.0;

        assert_eq!(diff_column_instance_ranges(&old, &new), vec![0..1, 2..3]);
    }

    #[test]
    fn marker_local_basis_is_planar_for_stable_projections() {
        let projected = CameraProjection::WebMercator
            .project(&GeoCoord::from_lat_lon(51.5, -0.12))
            .position;

        assert_eq!(
            marker_local_basis(CameraProjection::WebMercator, projected),
            (DVec3::X, DVec3::Y)
        );
        assert_eq!(
            marker_local_basis(CameraProjection::Equirectangular, projected),
            (DVec3::X, DVec3::Y)
        );
    }

    #[test]
    fn marker_local_basis_uses_position_normal_for_globe() {
        let projected = CameraProjection::Globe
            .project(&GeoCoord::from_lat_lon(51.5, -0.12))
            .position;
        let (right, up) = marker_local_basis(CameraProjection::Globe, projected);
        let normal = projected.normalize();

        assert!(right.dot(normal).abs() < 1e-9);
        assert!(up.dot(normal).abs() < 1e-9);
        assert!(right.cross(up).normalize().abs_diff_eq(normal, 1e-9));
    }

    #[test]
    fn marker_render_pass_splits_opaque_from_blended_markers() {
        assert_eq!(
            marker_render_pass(OverlayDepthPolicy::DepthTest, [1.0, 1.0, 1.0, 1.0]),
            MarkerRenderPass::DepthTestOpaque
        );
        assert_eq!(
            marker_render_pass(OverlayDepthPolicy::DepthTest, [1.0, 1.0, 1.0, 0.5]),
            MarkerRenderPass::DepthTestBlend
        );
        assert_eq!(
            marker_render_pass(OverlayDepthPolicy::AlwaysOnTop, [1.0, 1.0, 1.0, 1.0]),
            MarkerRenderPass::AlwaysOnTop
        );
    }

    #[test]
    fn visualization_overlay_visibility_rejects_far_grid() {
        let mut state = MapState::new();
        state.set_viewport(1280, 720);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(1_000.0);
        state.update_camera(1.0 / 60.0);

        let overlay = VisualizationOverlay::GridScalar {
            layer_id: LayerId::next(),
            grid: GeoGrid::new(GeoCoord::from_lat_lon(70.0, 120.0), 2, 2, 50.0, 50.0),
            field: rustial_engine::ScalarField2D::from_data(2, 2, vec![1.0; 4]),
            ramp: test_ramp(),
        };

        assert!(!visualization_overlay_intersects_scene_viewport(
            &overlay, &state
        ));
    }

    #[test]
    fn visualization_overlay_visibility_accepts_near_columns() {
        let mut state = MapState::new();
        state.set_viewport(1280, 720);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(1_000.0);
        state.update_camera(1.0 / 60.0);

        let overlay = VisualizationOverlay::Columns {
            layer_id: LayerId::next(),
            columns: ColumnInstanceSet::new(vec![ColumnInstance::new(
                GeoCoord::from_lat_lon(0.0, 0.0),
                10.0,
                5.0,
            )]),
            ramp: test_ramp(),
        };

        assert!(visualization_overlay_intersects_scene_viewport(
            &overlay, &state
        ));
    }

    // The tests above use a camera target at the Web Mercator projection
    // origin (0,0), where origin-relative and absolute coordinate spaces
    // coincide. That masks bugs in how overlay bounds are built relative to
    // `scene_viewport_bounds` (which is always absolute). The tests below
    // use a real off-origin location to regression-guard that coordinate
    // space mismatch for every overlay kind routed through
    // `visualization_overlay_intersects_scene_viewport`.

    #[test]
    fn grid_visibility_accepts_grid_at_camera_target_far_from_projection_origin() {
        let here = GeoCoord::from_lat_lon(21.0285, 105.8542);
        let mut state = MapState::new();
        state.set_viewport(1280, 720);
        state.set_camera_target(here);
        state.set_camera_distance(1_000.0);
        state.update_camera(1.0 / 60.0);

        let overlay = VisualizationOverlay::GridScalar {
            layer_id: LayerId::next(),
            grid: GeoGrid::new(here, 2, 2, 50.0, 50.0),
            field: rustial_engine::ScalarField2D::from_data(2, 2, vec![1.0; 4]),
            ramp: test_ramp(),
        };

        assert!(
            visualization_overlay_intersects_scene_viewport(&overlay, &state),
            "a grid at the camera target must be inside the viewport"
        );
    }

    #[test]
    fn column_visibility_accepts_column_at_camera_target_far_from_projection_origin() {
        let here = GeoCoord::from_lat_lon(21.0285, 105.8542);
        let mut state = MapState::new();
        state.set_viewport(1280, 720);
        state.set_camera_target(here);
        state.set_camera_distance(1_000.0);
        state.update_camera(1.0 / 60.0);

        let overlay = VisualizationOverlay::Columns {
            layer_id: LayerId::next(),
            columns: ColumnInstanceSet::new(vec![ColumnInstance::new(here, 10.0, 5.0)]),
            ramp: test_ramp(),
        };

        assert!(
            visualization_overlay_intersects_scene_viewport(&overlay, &state),
            "a column at the camera target must be inside the viewport"
        );
    }

    #[test]
    fn point_visibility_accepts_point_at_camera_target_far_from_projection_origin() {
        let here = GeoCoord::from_lat_lon(21.0285, 105.8542);
        let mut state = MapState::new();
        state.set_viewport(1280, 720);
        state.set_camera_target(here);
        state.set_camera_distance(1_000.0);
        state.update_camera(1.0 / 60.0);

        let overlay = VisualizationOverlay::Points {
            layer_id: LayerId::next(),
            points: PointInstanceSet::new(vec![PointInstance::new(here, 4.0)]),
            ramp: test_ramp(),
        };

        assert!(
            visualization_overlay_intersects_scene_viewport(&overlay, &state),
            "a point at the camera target must be inside the viewport"
        );
    }

    #[test]
    fn marker_visibility_accepts_marker_at_camera_target_far_from_projection_origin() {
        let here = GeoCoord::from_lat_lon(21.0285, 105.8542);
        let mut state = MapState::new();
        state.set_viewport(1280, 720);
        state.set_camera_target(here);
        state.set_camera_distance(1_000.0);
        state.update_camera(1.0 / 60.0);

        let overlay = VisualizationOverlay::Markers {
            layer_id: LayerId::next(),
            markers: MapMarkerInstanceSet::new(vec![MapMarkerInstance::from_geo_meters(
                here, 4.0, 4.0,
            )]),
        };

        assert!(
            visualization_overlay_intersects_scene_viewport(&overlay, &state),
            "a marker at the camera target must be inside the viewport"
        );
    }
}

// ---------------------------------------------------------------------------
// Shadow map texture helpers
// ---------------------------------------------------------------------------

/// Create `cascade_count` Depth32Float textures (one per shadow cascade) and
/// their views.
fn create_shadow_map_textures(
    device: &wgpu::Device,
    resolution: u32,
    cascade_count: u32,
) -> (Vec<wgpu::Texture>, Vec<wgpu::TextureView>) {
    let mut textures = Vec::with_capacity(cascade_count as usize);
    let mut views = Vec::with_capacity(cascade_count as usize);
    for i in 0..cascade_count {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(&format!("shadow_cascade_{i}")),
            size: wgpu::Extent3d {
                width: resolution,
                height: resolution,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        textures.push(tex);
        views.push(view);
    }
    (textures, views)
}

/// GPU-side shadow parameters uniform (matches WGSL `ShadowParams`).
///
/// Layout: 2 × mat4x4 (128 B) + 2 × vec4 (32 B) = 160 B total.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ShadowParamsUniform {
    /// Light-space VP matrix for cascade 0.
    light_matrix_0: [[f32; 4]; 4],
    /// Light-space VP matrix for cascade 1.
    light_matrix_1: [[f32; 4]; 4],
    /// `[intensity, texel_size, normal_offset, cascade_split]`
    shadow_config: [f32; 4],
    /// `[dir.x, dir.y, dir.z, enabled (0 or 1)]`
    shadow_dir: [f32; 4],
}
