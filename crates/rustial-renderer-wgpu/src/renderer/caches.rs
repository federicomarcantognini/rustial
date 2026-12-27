//! Private GPU cache entries, cache keys, and fingerprint helpers shared by
//! the renderer submodules.

use super::*;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct TerrainTileUniform {
    pub(super) geo_bounds: [f32; 4],
    pub(super) scene_origin: [f32; 4],
    pub(super) elev_params: [f32; 4],
    pub(super) elev_region: [f32; 4],
    /// Tile colour rect inside its atlas page as `(u_min, v_min, u_max, v_max)`.
    ///
    /// The shared terrain grid only carries tile-local `[0, 1]` UVs, so the
    /// textured passes remap through this rect in the fragment shader. It
    /// composes the parent-fallback texture region with the atlas slot inset
    /// (both affine), see [`WgpuMapRenderer::terrain_atlas_uv_rect`].
    pub(super) atlas_uv_rect: [f32; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct SymbolIconTextureKey {
    pub(super) data_ptr: usize,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) sdf: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SymbolIconBatchCacheKey {
    pub(super) symbols_fingerprint: u64,
    pub(super) origin: SceneOriginKey,
    pub(super) provider_revision: u64,
}

impl SymbolIconBatchCacheKey {
    pub(super) fn new(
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

pub(super) fn symbols_for_occlusion(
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

pub(super) struct SharedTerrainGridMesh {
    pub(super) vertex_buffer: wgpu::Buffer,
    pub(super) index_buffer: wgpu::Buffer,
    pub(super) index_count: u32,
}

pub(super) struct CachedSymbolIconBatch {
    pub(super) vertex_buffer: wgpu::Buffer,
    pub(super) index_buffer: wgpu::Buffer,
    pub(super) index_count: u32,
    pub(super) texture: Arc<CachedSymbolIconTexture>,
}

pub(super) struct CachedSymbolIconTexture {
    pub(super) _texture: wgpu::Texture,
    pub(super) _texture_view: wgpu::TextureView,
    pub(super) bind_group: wgpu::BindGroup,
}

pub(super) struct CachedHeightTexture {
    pub(super) generation: u64,
    pub(super) view: wgpu::TextureView,
}

/// Cached per-tile drape texture and bind group for terrain compositing.
pub(super) struct CachedDrapeTile {
    /// Off-screen Rgba8 texture holding rendered drapeable layers.
    pub(super) _texture: wgpu::Texture,
    /// View into the drape texture.
    pub(super) view: wgpu::TextureView,
    /// Bind group for the drape-terrain pipeline (group 3: texture + sampler).
    pub(super) bind_group: wgpu::BindGroup,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct GridScalarUniform {
    pub(super) origin_counts: [f32; 4],
    pub(super) grid_params: [f32; 4],
    pub(super) scene_origin: [f32; 4],
    pub(super) value_params: [f32; 4],
    pub(super) base_altitude: [f32; 4],
}

pub(super) struct SharedColumnMesh {
    pub(super) vertex_buffer: wgpu::Buffer,
    pub(super) index_buffer: wgpu::Buffer,
    pub(super) index_count: u32,
}

pub(super) struct CachedGridScalarOverlay {
    pub(super) vertex_buffer: wgpu::Buffer,
    pub(super) index_buffer: wgpu::Buffer,
    pub(super) index_count: u32,
    pub(super) vertex_count: usize,
    pub(super) _uniform_buffer: wgpu::Buffer,
    pub(super) bind_group: wgpu::BindGroup,
    pub(super) _scalar_texture: wgpu::Texture,
    pub(super) _ramp_texture: wgpu::Texture,
    pub(super) generation: u64,
    pub(super) value_generation: u64,
    pub(super) ramp_fingerprint: u64,
    pub(super) grid_fingerprint: u64,
    pub(super) terrain_fingerprint: u64,
    pub(super) projection: rustial_engine::CameraProjection,
    pub(super) origin_key: SceneOriginKey,
}

pub(super) struct CachedGridExtrusionOverlay {
    pub(super) vertex_buffer: wgpu::Buffer,
    pub(super) index_buffer: wgpu::Buffer,
    pub(super) index_count: u32,
    pub(super) vertex_count: usize,
    pub(super) generation: u64,
    pub(super) value_generation: u64,
    pub(super) origin_key: SceneOriginKey,
    pub(super) grid_fingerprint: u64,
    pub(super) params_fingerprint: u64,
    pub(super) ramp_fingerprint: u64,
    pub(super) terrain_fingerprint: u64,
}

pub(super) struct CachedColumnOverlay {
    pub(super) instance_buffer: wgpu::Buffer,
    pub(super) instance_count: u32,
    pub(super) generation: u64,
    pub(super) origin_key: SceneOriginKey,
    pub(super) columns_fingerprint: u64,
    pub(super) ramp_fingerprint: u64,
    pub(super) instance_data: Vec<ColumnInstanceData>,
}

pub(super) struct CachedPointCloudOverlay {
    pub(super) instance_buffer: wgpu::Buffer,
    pub(super) instance_count: u32,
    pub(super) generation: u64,
    pub(super) origin_key: SceneOriginKey,
    pub(super) points_fingerprint: u64,
    pub(super) ramp_fingerprint: u64,
    pub(super) instance_data: Vec<ColumnInstanceData>,
}

/// Render shape used for one mobile agent. Multiple [`rustial_engine::AgentKind`]
/// values share a shape, keeping the per-frame ECS-equivalent bucket count
/// fixed at 3 regardless of how many distinct kinds are in play -- the same
/// grouping the Bevy backend uses in `agent_sync::RenderShapeBucket`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum AgentShape {
    Vehicle,
    Pedestrian,
    Cyclist,
}

impl AgentShape {
    pub(super) const ALL: [AgentShape; 3] = [
        AgentShape::Vehicle,
        AgentShape::Pedestrian,
        AgentShape::Cyclist,
    ];

    pub(super) fn of(kind: rustial_engine::AgentKind) -> Self {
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

pub(super) struct AgentShapeMesh {
    pub(super) vertex_buffer: wgpu::Buffer,
    pub(super) index_buffer: wgpu::Buffer,
    pub(super) index_count: u32,
}

pub(super) struct SharedAgentMeshes {
    pub(super) vehicle: AgentShapeMesh,
    pub(super) pedestrian: AgentShapeMesh,
    pub(super) cyclist: AgentShapeMesh,
}

impl SharedAgentMeshes {
    pub(super) fn mesh(&self, shape: AgentShape) -> &AgentShapeMesh {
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
pub(super) struct CachedAgentBucket {
    pub(super) instance_buffer: wgpu::Buffer,
    pub(super) instance_capacity: u32,
    pub(super) instance_count: u32,
    pub(super) instance_data: Vec<AgentInstanceData>,
}

pub(super) struct CachedAgentLayer {
    pub(super) buckets: std::collections::HashMap<AgentShape, CachedAgentBucket>,
    pub(super) generation: u64,
    /// Scene origin as of the last full rebuild or translate. Kept as a
    /// `DVec3` (not a quantized key) so a pure camera-target shift can be
    /// applied as a cheap in-place delta instead of a full re-project --
    /// the dominant cost at one-million-agent scale.
    pub(super) last_origin: DVec3,
}

/// Re-baking a one-million-agent buffer on every floating-origin shift
/// would defeat the point of having an origin shift at all. Below this
/// threshold the existing camera-relative coordinates stay numerically
/// fine, so cheap per-instance translation is skipped entirely; matches
/// the Bevy backend's `agent_sync::ORIGIN_SHIFT_THRESHOLD_METERS`.
pub(super) const AGENT_ORIGIN_SHIFT_THRESHOLD_METERS: f64 = 2_000.0;

pub(super) struct SharedHaloMesh {
    pub(super) vertex_buffer: wgpu::Buffer,
    pub(super) index_buffer: wgpu::Buffer,
    pub(super) index_count: u32,
}

#[derive(Default)]
pub(super) struct HaloInstanceBuckets {
    pub(super) depth_test: Vec<HaloInstanceData>,
    pub(super) depth_bias: Vec<HaloInstanceData>,
    pub(super) always_on_top: Vec<HaloInstanceData>,
}

impl HaloInstanceBuckets {
    pub(super) fn instances_mut(&mut self, pass: HaloRenderPass) -> &mut Vec<HaloInstanceData> {
        match pass {
            HaloRenderPass::DepthTest => &mut self.depth_test,
            HaloRenderPass::DepthBias => &mut self.depth_bias,
            HaloRenderPass::AlwaysOnTop => &mut self.always_on_top,
        }
    }
}

pub(super) struct CachedHaloBucket {
    pub(super) instance_buffer: wgpu::Buffer,
    pub(super) instance_count: u32,
}

pub(super) struct CachedConstructionGrid {
    pub(super) uniform_buffer: wgpu::Buffer,
    pub(super) bind_group: wgpu::BindGroup,
    pub(super) depth: OverlayDepthPolicy,
}

pub(super) struct CachedHaloOverlay {
    pub(super) depth_test: Option<CachedHaloBucket>,
    pub(super) depth_bias: Option<CachedHaloBucket>,
    pub(super) always_on_top: Option<CachedHaloBucket>,
    pub(super) generation: u64,
    pub(super) origin_key: SceneOriginKey,
    pub(super) halos_fingerprint: u64,
    pub(super) camera_fingerprint: u64,
    pub(super) terrain_fingerprint: u64,
}

impl CachedHaloOverlay {
    pub(super) fn bucket(&self, pass: HaloRenderPass) -> Option<&CachedHaloBucket> {
        match pass {
            HaloRenderPass::DepthTest => self.depth_test.as_ref(),
            HaloRenderPass::DepthBias => self.depth_bias.as_ref(),
            HaloRenderPass::AlwaysOnTop => self.always_on_top.as_ref(),
        }
    }
}

pub(super) struct CachedMarkerGeometry {
    pub(super) vertex_buffer: wgpu::Buffer,
    pub(super) index_buffer: wgpu::Buffer,
    pub(super) index_count: u32,
}

pub(super) struct CachedMarkerOverlay {
    pub(super) depth_test_opaque: Option<CachedMarkerGeometry>,
    pub(super) depth_test_blend: Option<CachedMarkerGeometry>,
    pub(super) depth_bias_opaque: Option<CachedMarkerGeometry>,
    pub(super) depth_bias_blend: Option<CachedMarkerGeometry>,
    pub(super) always_on_top: Option<CachedMarkerGeometry>,
    pub(super) generation: u64,
    pub(super) origin_key: SceneOriginKey,
    pub(super) markers_fingerprint: u64,
    pub(super) camera_fingerprint: u64,
    pub(super) terrain_fingerprint: u64,
}

impl CachedMarkerOverlay {
    pub(super) fn geometry(&self, pass: MarkerRenderPass) -> Option<&CachedMarkerGeometry> {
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
pub(super) enum MarkerRenderPass {
    DepthTestOpaque,
    DepthTestBlend,
    DepthBiasOpaque,
    DepthBiasBlend,
    AlwaysOnTop,
}

/// Exact scene-origin identity used by cache entries that bake
/// camera-relative geometry or uniforms. Float drift is represented by
/// separate DVec3 values, so cache reuse requires the exact f64 bits.
pub(super) type SceneOriginKey = [u64; 3];

pub(super) fn exact_scene_origin_key(origin: DVec3) -> SceneOriginKey {
    [origin.x.to_bits(), origin.y.to_bits(), origin.z.to_bits()]
}

#[allow(clippy::single_range_in_vec_init)]
pub(super) fn diff_column_instance_ranges(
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
pub(super) struct TileBatchCacheKey {
    /// Ordered list of (target, actual, fade_opacity_bits) tuples.
    ///
    /// `fade_opacity` is part of the key because tile vertex opacity is
    /// baked into the cached tile batch geometry.  Omitting it would allow
    /// a retained batch to freeze an in-progress fade transition until some
    /// unrelated input invalidated the cache.
    pub(super) tiles: Vec<(TileId, TileId, u32)>,
    /// Exact f64 origin bits used to build camera-relative geometry.
    pub(super) origin: SceneOriginKey,
    /// Active projection.
    pub(super) projection: rustial_engine::CameraProjection,
}

impl TileBatchCacheKey {
    pub(super) fn new(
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
pub(super) struct VectorBatchCacheKey {
    pub(super) layers: Vec<u64>,
    /// Exact f64 origin bits used to build camera-relative geometry.
    pub(super) origin: SceneOriginKey,
}

impl VectorBatchCacheKey {
    pub(super) fn new(layers: Vec<u64>, camera_origin: DVec3) -> Self {
        let origin = exact_scene_origin_key(camera_origin);
        Self { layers, origin }
    }
}

pub(super) fn vector_mesh_fingerprint(mesh: &VectorMeshData, content_fingerprint: u64) -> u64 {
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

pub(super) fn hash_f32_slice(values: &[f32], hasher: &mut DefaultHasher) {
    values.len().hash(hasher);
    for value in values {
        value.to_bits().hash(hasher);
    }
}

pub(super) fn hash_f64_vec3_slice(values: &[[f64; 3]], hasher: &mut DefaultHasher) {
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
pub(super) struct SymbolAtlasCacheKey {
    pub(super) glyphs: Vec<(String, char)>,
    /// Revision of the active glyph provider when this atlas key was built.
    ///
    /// This prevents atlas reuse across provider swaps that may change glyph
    /// metrics/bitmaps for the same (font, codepoint) set.
    pub(super) provider_revision: SymbolProviderRevision,
}

impl SymbolAtlasCacheKey {
    pub(super) fn new(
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

    pub(super) fn fingerprint(&self) -> u64 {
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
pub(super) struct SymbolBatchCacheKey {
    pub(super) symbols_fingerprint: u64,
    pub(super) atlas_fingerprint: u64,
    pub(super) origin: SceneOriginKey,
    pub(super) projection: rustial_engine::CameraProjection,
    pub(super) provider_revision: SymbolProviderRevision,
}

impl SymbolBatchCacheKey {
    pub(super) fn new(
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
pub(super) struct SymbolProviderRevision(pub(super) u64);

pub(super) fn hash_placed_symbols(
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

pub(super) fn hash_f64_vec2_slice(values: &[[f64; 2]], hasher: &mut DefaultHasher) {
    values.len().hash(hasher);
    for item in values {
        for value in item {
            value.to_bits().hash(hasher);
        }
    }
}

pub(super) fn symbol_placement_tag(mode: rustial_engine::symbols::SymbolPlacement) -> u8 {
    match mode {
        rustial_engine::symbols::SymbolPlacement::Point => 0,
        rustial_engine::symbols::SymbolPlacement::Line => 1,
    }
}

pub(super) fn symbol_anchor_tag(anchor: rustial_engine::symbols::SymbolAnchor) -> u8 {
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

pub(super) fn symbol_writing_mode_tag(mode: rustial_engine::symbols::SymbolWritingMode) -> u8 {
    match mode {
        rustial_engine::symbols::SymbolWritingMode::Horizontal => 0,
        rustial_engine::symbols::SymbolWritingMode::Vertical => 1,
    }
}

pub(super) fn symbol_icon_text_fit_tag(mode: rustial_engine::symbols::SymbolIconTextFit) -> u8 {
    match mode {
        rustial_engine::symbols::SymbolIconTextFit::None => 0,
        rustial_engine::symbols::SymbolIconTextFit::Width => 1,
        rustial_engine::symbols::SymbolIconTextFit::Height => 2,
        rustial_engine::symbols::SymbolIconTextFit::Both => 3,
    }
}

#[derive(Clone, Copy)]
pub(super) struct CacheEvictionCandidate<K> {
    pub(super) key: K,
    pub(super) last_used_epoch: u64,
    pub(super) bytes: usize,
}

/// Cached GPU resources for a single image overlay.
pub(super) struct CachedImageOverlayBatch {
    pub(super) vertex_buffer: wgpu::Buffer,
    pub(super) index_buffer: wgpu::Buffer,
    pub(super) texture: wgpu::Texture,
    pub(super) _texture_view: wgpu::TextureView,
    pub(super) texture_bind_group: wgpu::BindGroup,
    /// Layer id that produced this overlay (for cache key matching).
    pub(super) layer_id: rustial_engine::LayerId,
    /// Texture dimensions `(width, height)` for reuse checks.
    pub(super) tex_dimensions: (u32, u32),
    /// Data pointer identity for fast same-frame skip.
    pub(super) data_arc_ptr: usize,
}

pub(super) fn select_lru_eviction_keys<K: Copy>(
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
