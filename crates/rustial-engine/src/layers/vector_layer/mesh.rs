//! GPU-ready tessellated vector mesh data and cache fingerprint hashing.

use super::*;

// ---------------------------------------------------------------------------
// VectorMeshData
// ---------------------------------------------------------------------------

/// Per-instance data for SDF circle rendering.
///
/// Each circle is rendered as a screen-aligned quad by the GPU.  The
/// fragment shader evaluates an SDF to produce anti-aliased circles with
/// optional stroke.
#[derive(Debug, Clone, Copy, Default)]
pub struct CircleInstanceData {
    /// Circle centre in world space `[x, y, z]` (f64 for precision).
    pub center: [f64; 3],
    /// Circle radius in world-space meters.
    pub radius: f32,
    /// Fill colour `[r, g, b, a]`.
    pub color: [f32; 4],
    /// Stroke colour `[r, g, b, a]`.
    pub stroke_color: [f32; 4],
    /// Stroke width in world-space meters.
    pub stroke_width: f32,
    /// Blur amount (0 = hard edge, 1 = fully soft).
    pub blur: f32,
}

/// CPU-side mesh data for vector rendering, ready for GPU upload.
///
/// Produced by [`VectorLayer::tessellate`] and consumed by renderers.
/// One instance per visible vector layer per frame.
///
/// All positions are in **Web Mercator world space** (f64 for precision).
/// The renderer converts them to camera-relative f32 before uploading.
///
#[derive(Debug, Clone)]
pub struct VectorMeshData {
    /// Stable host layer name this mesh was tessellated from.
    pub layer_name: String,
    /// [`VectorLayer::data_generation`] at tessellation time.
    pub data_generation: u64,
    /// Index of this batch within the layer (0 when the layer emits one mesh).
    pub batch_index: u32,
    /// Precomputed content fingerprint used by renderers for cache invalidation.
    ///
    /// This hash is computed when tessellation/building finishes so renderers
    /// can avoid re-hashing full mesh payloads on every frame.
    pub cache_fingerprint: u64,
    /// Vertex positions in world space `[x, y, z]` (f64 for precision).
    pub positions: Vec<[f64; 3]>,
    /// Per-vertex colour `[r, g, b, a]` (0--1 range, linear).
    pub colors: Vec<[f32; 4]>,
    /// Per-vertex surface normals `[nx, ny, nz]`.
    ///
    /// Empty for flat geometry (fills, lines, circles).  Populated for
    /// 3-D geometry such as fill-extrusions where per-face normals are
    /// needed for proper lighting.  When non-empty, the length **must**
    /// equal `positions.len()`.
    pub normals: Vec<[f32; 3]>,
    /// Triangle indices into `positions` / `colors` / `normals`.
    pub indices: Vec<u32>,
    /// High-level render family that produced this mesh.
    ///
    /// Renderers use this to select the appropriate GPU pipeline
    /// (e.g. lit fill-extrusion vs. flat fill).
    pub render_mode: VectorRenderMode,

    // -- Line-specific data -----------------------------------------------
    /// Per-vertex distance along the polyline centreline (meters in world
    /// space).  Non-empty only for `VectorRenderMode::Line`.  The GPU line
    /// shader uses this for dash-pattern evaluation.
    pub line_distances: Vec<f32>,
    /// Per-vertex extrusion normal `[nx, ny]` (unit-length direction
    /// perpendicular to the line centreline), or route tangent XY for
    /// billboard arrowhead vertices. Non-empty only for `VectorRenderMode::Line`.
    pub line_normals: Vec<[f32; 2]>,
    /// Per-vertex cap/join flag.  `1.0` for round cap/join fan vertices,
    /// `0.0` for ribbon body and non-round cap/join vertices.  The GPU
    /// line shader uses this to switch between linear edge AA and
    /// SDF circle-based AA.  Non-empty only for `VectorRenderMode::Line`.
    pub line_cap_joins: Vec<f32>,
    /// Per-vertex Z component of a billboard arrow's projected route tangent.
    /// Zero for ordinary line geometry and ground-plane arrows.
    pub line_arrow_direction_z: Vec<f32>,
    /// Billboard arrowhead size in logical pixels; zero when disabled.
    pub line_arrow_size: f32,
    /// Whether arrowheads in this mesh face the screen.
    pub line_arrow_billboard: bool,
    /// Line style parameters `[first_dash_m, first_gap_m, cap_round, 0]`.
    /// Uniform across all vertices in a single mesh.
    pub line_params: [f32; 4],
    /// Repeating dash lengths in projected metres, alternating dash/gap.
    /// Unused entries are zero; `line_dash_count` identifies active entries.
    pub line_dash_pattern: [f32; MAX_LINE_DASH_ENTRIES],
    /// Number of active lengths in `line_dash_pattern`.
    pub line_dash_count: u32,
    /// Signed flow speed in projected metres per second.
    pub line_flow_speed_mps: f32,
    /// Depth policy copied from the owning line style for renderers.
    pub line_depth_policy: OverlayDepthPolicy,

    // -- Circle-specific data ---------------------------------------------
    /// Per-instance circle data: `[center_x, center_y, center_z, radius]`
    /// in world space (f64 centre, f32 radius).
    pub circle_instances: Vec<CircleInstanceData>,

    // -- Heatmap-specific data --------------------------------------------
    /// Per-point heatmap data: `[x, y, weight, radius]` in world space.
    pub heatmap_points: Vec<[f64; 4]>,
    /// Heatmap intensity multiplier.
    pub heatmap_intensity: f32,

    // -- Fill-specific data -----------------------------------------------
    /// Fill-layer pixel translate offset `[tx, ty]`.
    pub fill_translate: [f32; 2],
    /// Fill-layer opacity (separate from vertex alpha).
    pub fill_opacity: f32,
    /// Whether fill edges should be antialiased.
    pub fill_antialias: bool,
    /// Outline colour override for fill outlines.
    /// When `[0,0,0,0]`, the outline uses the fill colour.
    pub fill_outline_color: [f32; 4],
    /// Optional pattern image for fill-pattern rendering.
    ///
    /// When present, the renderer creates a repeating texture and
    /// uses `fill_pattern_uvs` to sample it.  Non-empty only for
    /// `VectorRenderMode::Fill` with a pattern set.
    pub fill_pattern: Option<Arc<PatternImage>>,
    /// Per-vertex pattern UV coordinates `[u, v]`.
    ///
    /// Populated only when `fill_pattern` is `Some`.  The coordinates
    /// are in pattern-tile units: `(0,0)` is the pattern origin,
    /// `(1,1)` is one full pattern repetition.  Values outside `[0,1]`
    /// repeat via the GPU's `Repeat` address mode.
    pub fill_pattern_uvs: Vec<[f32; 2]>,

    // -- Line-pattern data ------------------------------------------------
    /// Optional pattern image for line-pattern rendering.
    ///
    /// When present, the renderer creates a repeating texture and
    /// uses `line_pattern_uvs` to sample it.  Non-empty only for
    /// `VectorRenderMode::Line` with a pattern set.
    pub line_pattern: Option<Arc<PatternImage>>,
    /// Per-vertex pattern UV coordinates `[u, v]` for line-pattern rendering.
    ///
    /// U maps along the line centreline (`distance / pattern_width`),
    /// V maps across the line width (`0.0` = left edge, `1.0` = right edge).
    /// Values outside `[0,1]` on the U axis repeat via the GPU's `Repeat`
    /// address mode.
    pub line_pattern_uvs: Vec<[f32; 2]>,
}

impl VectorMeshData {
    /// Whether the mesh contains no geometry.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Number of vertices.
    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Number of triangle indices (always a multiple of 3 in valid meshes).
    #[inline]
    pub fn index_count(&self) -> usize {
        self.indices.len()
    }

    /// Number of triangles.
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Whether this mesh carries per-vertex normals for lighting.
    #[inline]
    pub fn has_normals(&self) -> bool {
        !self.normals.is_empty()
    }

    /// Append another mesh into this one, adjusting indices.
    pub fn merge(&mut self, other: &VectorMeshData) {
        let base = self.positions.len() as u32;
        self.positions.extend_from_slice(&other.positions);
        self.colors.extend_from_slice(&other.colors);
        self.normals.extend_from_slice(&other.normals);
        self.line_distances.extend_from_slice(&other.line_distances);
        self.line_normals.extend_from_slice(&other.line_normals);
        self.line_cap_joins.extend_from_slice(&other.line_cap_joins);
        self.line_arrow_direction_z
            .extend_from_slice(&other.line_arrow_direction_z);
        self.fill_pattern_uvs
            .extend_from_slice(&other.fill_pattern_uvs);
        self.line_pattern_uvs
            .extend_from_slice(&other.line_pattern_uvs);
        self.indices.extend(other.indices.iter().map(|i| base + i));
        self.circle_instances
            .extend_from_slice(&other.circle_instances);
        self.heatmap_points.extend_from_slice(&other.heatmap_points);
        // Keep cache metadata coherent for callers that merge meshes.
        self.refresh_cache_fingerprint();
    }

    /// Remove all vertices and indices.
    pub fn clear(&mut self) {
        self.positions.clear();
        self.colors.clear();
        self.normals.clear();
        self.line_distances.clear();
        self.line_normals.clear();
        self.line_cap_joins.clear();
        self.line_arrow_direction_z.clear();
        self.line_arrow_size = 0.0;
        self.line_arrow_billboard = false;
        self.indices.clear();
        self.circle_instances.clear();
        self.heatmap_points.clear();
        self.fill_translate = [0.0, 0.0];
        self.fill_opacity = 1.0;
        self.fill_antialias = true;
        self.fill_outline_color = [0.0, 0.0, 0.0, 0.0];
        self.fill_pattern = None;
        self.fill_pattern_uvs.clear();
        self.line_pattern = None;
        self.line_pattern_uvs.clear();
        self.line_depth_policy = OverlayDepthPolicy::DepthTest;
        self.refresh_cache_fingerprint();
    }

    /// Recompute the mesh content fingerprint after in-place edits.
    pub fn refresh_cache_fingerprint(&mut self) {
        self.cache_fingerprint = self.compute_cache_fingerprint();
    }

    /// Compute a stable content fingerprint from mesh fields that influence
    /// GPU buffer contents and draw semantics.
    pub fn compute_cache_fingerprint(&self) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        vector_render_mode_tag(self.render_mode).hash(&mut hasher);
        hash_f64_vec3_slice(&self.positions, &mut hasher);
        hash_f32_array_slice(&self.colors, &mut hasher);
        hash_f32_array_slice(&self.normals, &mut hasher);
        self.indices.hash(&mut hasher);
        hash_f32_slice(&self.line_distances, &mut hasher);
        hash_f32_array_slice(&self.line_normals, &mut hasher);
        hash_f32_slice(&self.line_cap_joins, &mut hasher);
        hash_f32_slice(&self.line_arrow_direction_z, &mut hasher);
        self.line_arrow_size.to_bits().hash(&mut hasher);
        self.line_arrow_billboard.hash(&mut hasher);
        self.line_params.map(f32::to_bits).hash(&mut hasher);
        self.line_dash_pattern.map(f32::to_bits).hash(&mut hasher);
        self.line_dash_count.hash(&mut hasher);
        self.line_flow_speed_mps.to_bits().hash(&mut hasher);
        (self.line_depth_policy as u8).hash(&mut hasher);
        self.circle_instances.len().hash(&mut hasher);
        for circle in &self.circle_instances {
            circle.center.map(f64::to_bits).hash(&mut hasher);
            circle.radius.to_bits().hash(&mut hasher);
            circle.color.map(f32::to_bits).hash(&mut hasher);
            circle.stroke_color.map(f32::to_bits).hash(&mut hasher);
            circle.stroke_width.to_bits().hash(&mut hasher);
            circle.blur.to_bits().hash(&mut hasher);
        }
        hash_f64_array4_slice(&self.heatmap_points, &mut hasher);
        self.heatmap_intensity.to_bits().hash(&mut hasher);
        self.fill_translate.map(f32::to_bits).hash(&mut hasher);
        self.fill_opacity.to_bits().hash(&mut hasher);
        self.fill_antialias.hash(&mut hasher);
        self.fill_outline_color.map(f32::to_bits).hash(&mut hasher);
        hash_pattern_image(self.fill_pattern.as_deref(), &mut hasher);
        hash_f32_array_slice(&self.fill_pattern_uvs, &mut hasher);
        hash_pattern_image(self.line_pattern.as_deref(), &mut hasher);
        hash_f32_array_slice(&self.line_pattern_uvs, &mut hasher);
        hasher.finish()
    }
}

impl Default for VectorMeshData {
    fn default() -> Self {
        Self {
            layer_name: String::new(),
            data_generation: 0,
            batch_index: 0,
            cache_fingerprint: 0,
            positions: Vec::new(),
            colors: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
            render_mode: VectorRenderMode::Generic,
            line_distances: Vec::new(),
            line_normals: Vec::new(),
            line_cap_joins: Vec::new(),
            line_arrow_direction_z: Vec::new(),
            line_arrow_size: 0.0,
            line_arrow_billboard: false,
            line_params: [0.0; 4],
            line_dash_pattern: [0.0; MAX_LINE_DASH_ENTRIES],
            line_dash_count: 0,
            line_flow_speed_mps: 0.0,
            line_depth_policy: OverlayDepthPolicy::DepthTest,
            circle_instances: Vec::new(),
            heatmap_points: Vec::new(),
            heatmap_intensity: 0.0,
            fill_translate: [0.0, 0.0],
            fill_opacity: 1.0,
            fill_antialias: true,
            fill_outline_color: [0.0, 0.0, 0.0, 0.0],
            fill_pattern: None,
            fill_pattern_uvs: Vec::new(),
            line_pattern: None,
            line_pattern_uvs: Vec::new(),
        }
    }
}

fn vector_render_mode_tag(mode: VectorRenderMode) -> u8 {
    match mode {
        VectorRenderMode::Generic => 0,
        VectorRenderMode::Fill => 1,
        VectorRenderMode::Line => 2,
        VectorRenderMode::Circle => 3,
        VectorRenderMode::Heatmap => 4,
        VectorRenderMode::FillExtrusion => 5,
        VectorRenderMode::Symbol => 6,
    }
}

fn hash_pattern_image(
    image: Option<&PatternImage>,
    hasher: &mut std::collections::hash_map::DefaultHasher,
) {
    if let Some(image) = image {
        true.hash(hasher);
        image.width.hash(hasher);
        image.height.hash(hasher);
        image.data.hash(hasher);
    } else {
        false.hash(hasher);
    }
}

fn hash_f32_array_slice<const N: usize>(
    values: &[[f32; N]],
    hasher: &mut std::collections::hash_map::DefaultHasher,
) {
    values.len().hash(hasher);
    for item in values {
        for value in item {
            value.to_bits().hash(hasher);
        }
    }
}

fn hash_f64_array4_slice(
    values: &[[f64; 4]],
    hasher: &mut std::collections::hash_map::DefaultHasher,
) {
    values.len().hash(hasher);
    for item in values {
        for value in item {
            value.to_bits().hash(hasher);
        }
    }
}

fn hash_f32_slice(values: &[f32], hasher: &mut std::collections::hash_map::DefaultHasher) {
    values.len().hash(hasher);
    for value in values {
        value.to_bits().hash(hasher);
    }
}

fn hash_f64_vec3_slice(
    values: &[[f64; 3]],
    hasher: &mut std::collections::hash_map::DefaultHasher,
) {
    values.len().hash(hasher);
    for item in values {
        for value in item {
            value.to_bits().hash(hasher);
        }
    }
}
