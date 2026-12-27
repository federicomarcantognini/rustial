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
//!
//! ## Module layout
//!
//! | Submodule | Concern |
//! |-----------|---------|
//! | `construction` | `WgpuMapRenderer::new`, pipelines, shadow-map resources |
//! | `resources` | Resize, tile/hillshade uploads, shared meshes, accessors |
//! | `frame` | `render` / `render_full` frame orchestration |
//! | `passes` | Per-layer encode passes (tiles, vectors, symbols, heatmap, ...) |
//! | `terrain` | Terrain tile binds, shared grids, drape, terrain passes |
//! | `models` | 3D model asset caches and model draws |
//! | `overlays` | Visualization overlay cache build-up and pruning |
//! | `readback` | Headless `render_to_buffer` capture |
//! | `caches` | Private cache entries, cache keys, fingerprints |
//! | `markers` | Marker vertex layout and pipeline |
//! | `grid`, `heatmap`, `visualization` | CPU geometry/texture helpers |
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
use crate::gpu::buffer_init::DeviceBufferInit;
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

mod caches;
mod construction;
mod frame;
mod grid;
mod heatmap;
mod markers;
mod models;
mod overlays;
mod passes;
mod readback;
mod resources;
mod terrain;
#[cfg(test)]
mod tests;
mod visualization;

use self::caches::*;
use self::construction::*;
use self::grid::*;
use self::heatmap::*;
use self::markers::*;
use self::models::*;
use self::terrain::*;
use self::visualization::*;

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
