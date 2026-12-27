//! Vector data layer -- geographic feature tessellation and terrain draping.
//!
//! [`VectorLayer`] holds a [`FeatureCollection`] and a [`VectorStyle`],
//! and provides two core operations consumed by the per-frame engine
//! update loop in [`MapState::update_layers`](crate::MapState):
//!
//! 1. **Terrain draping** ([`drape_on_terrain`](VectorLayer::drape_on_terrain))
//!    -- walk every vertex in the feature collection and set its altitude
//!    according to the style elevation mode. Ground-mode features clamp to
//!    terrain when available, or to the flat map plane when terrain is disabled.
//!
//! 2. **Tessellation** ([`tessellate`](VectorLayer::tessellate)) -- convert
//!    the geographic features into GPU-ready triangle meshes stored in
//!    [`VectorMeshData`].
//!
//! Rustial's style/runtime layer families such as `fill`, `line`, `circle`,
//! `heatmap`, `symbol`, and `fill-extrusion` are all currently lowered onto
//! this shared engine primitive via [`VectorRenderMode`].

use crate::camera::camera_projection::CameraProjection;
use crate::expression::{ExprEvalContext, Expression};
use crate::geometry::tessellator;
use crate::geometry::{Feature, FeatureCollection, Geometry, PropertyValue};
use crate::interaction::query::{
    feature_id_for_feature, intrinsic_feature_id, FeatureState, FeatureStateId,
};
use crate::layer::{Layer, LayerId};
use crate::style::LinearRgba;
#[cfg(feature = "text-shaping")]
use crate::symbols::text_shaper::{
    shape_text_with_global_registry, ShapeTextOptions, TextAnchor, TextJustify, ONE_EM,
};
use crate::symbols::{
    SymbolAnchor, SymbolCandidate, SymbolIconTextFit, SymbolPlacement, SymbolTextJustify,
    SymbolTextTransform, SymbolWritingMode,
};
use crate::terrain::TerrainManager;
use crate::visualization::{ColorRamp, OverlayDepthPolicy};
use rustial_math::{GeoBounds, GeoCoord, TileId, WorldCoord};
use std::any::Any;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Approximate meters per degree of latitude at the equator.
///
/// Used to convert pixel-space stroke widths into a geographic offset
/// for the stroke tessellator, and to size point-marker quads.  This
/// is a rough approximation; proper screen-to-world conversion
/// requires the camera's meters-per-pixel, which is not available at
const METERS_PER_DEGREE: f64 = 111_319.49;
/// Approximate metres-per-pixel used for zoom-independent symbol-spacing
/// calculations (roughly zoom level 17).  Not used for stroke tessellation,
/// which receives the actual `meters_per_pixel` from the camera.
const METERS_PER_PIXEL_APPROX: f64 = METERS_PER_DEGREE * 0.00001;
const DEFAULT_CIRCLE_SEGMENTS: usize = 20;

mod drape;
mod edit;
mod line_label_cache;
mod mesh;
mod style;
mod symbol_placement;
mod tessellation;

pub(crate) use self::drape::*;
pub use self::edit::*;
pub use self::line_label_cache::*;
pub use self::mesh::*;
pub use self::style::*;
use self::symbol_placement::*;
use self::tessellation::*;

// ---------------------------------------------------------------------------
// VectorLayer
// ---------------------------------------------------------------------------
static NEXT_VECTOR_REVISION: AtomicU64 = AtomicU64::new(1);

/// Allocate a process-unique vector revision.
///
/// Renderer caches key retained geometry by layer name plus revision, so a
/// replacement layer with a reused name must never repeat a prior revision.
fn next_vector_revision() -> u64 {
    NEXT_VECTOR_REVISION.fetch_add(1, Ordering::Relaxed)
}

/// A vector layer holding parsed geographic features with a render style.
///
/// See the module-level documentation for the tessellation
/// pipeline and coordinate flow.
pub struct VectorLayer {
    id: LayerId,
    name: String,
    visible: bool,
    opacity: f32,
    /// Optional originating style layer id for query APIs.
    pub query_layer_id: Option<String>,
    /// Optional originating style source id for query APIs.
    pub query_source_id: Option<String>,
    /// Optional originating style source-layer id for streamed vector sources.
    pub query_source_layer: Option<String>,
    /// The feature data.
    pub(crate) features: Arc<FeatureCollection>,
    /// Per-feature tile/source-layer provenance.
    pub feature_provenance: Arc<Vec<Option<FeatureProvenance>>>,
    /// Render style. Mutate through [`set_style`](VectorLayer::set_style) or
    /// [`style_mut`](VectorLayer::style_mut) so tessellation caches invalidate.
    style: VectorStyle,
    /// Per-feature geographic grid used to shortlist query candidates.
    spatial_grid: FeatureSpatialGrid,
    /// Process-unique revision of the feature data.
    data_generation: u64,
    /// Process-unique revision of the render style.
    style_revision: u64,
}

impl std::fmt::Debug for VectorLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VectorLayer")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("visible", &self.visible)
            .field("opacity", &self.opacity)
            .field("feature_count", &self.features.len())
            .field("style", &self.style)
            .finish()
    }
}

impl VectorLayer {
    /// Return feature indices whose geographic bounding boxes overlap `bounds`.
    pub(crate) fn feature_candidates(&self, bounds: GeoBounds) -> Vec<usize> {
        self.spatial_grid.candidates(bounds)
    }

    /// Create a new vector layer.
    pub fn new(
        name: impl Into<String>,
        features: impl Into<Arc<FeatureCollection>>,
        style: VectorStyle,
    ) -> Self {
        let features = features.into();
        Self {
            id: LayerId::next(),
            name: name.into(),
            visible: true,
            opacity: 1.0,
            query_layer_id: None,
            query_source_id: None,
            query_source_layer: None,
            feature_provenance: Arc::new(vec![None; features.len()]),
            spatial_grid: FeatureSpatialGrid::rebuild(&features),
            features,
            style,
            data_generation: next_vector_revision(),
            style_revision: next_vector_revision(),
        }
    }

    /// Render style.
    #[inline]
    pub fn style(&self) -> &VectorStyle {
        &self.style
    }

    /// Human-readable name used by [`LayerStack`](crate::layers::LayerStack)
    /// and renderer diagnostics.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Replace the render style and invalidate cached tessellation.
    pub fn set_style(&mut self, style: VectorStyle) {
        self.style = style;
        self.style_revision = next_vector_revision();
    }

    /// Mutable access to the render style.
    ///
    /// Taking mutable access invalidates cached tessellation for this layer,
    /// so in-place edits of colours, widths, and paint expressions redraw.
    pub fn style_mut(&mut self) -> &mut VectorStyle {
        self.style_revision = next_vector_revision();
        &mut self.style
    }

    /// Process-unique revision of the render style.
    ///
    /// Changes whenever the style is replaced or mutably borrowed.
    #[inline]
    pub fn style_revision(&self) -> u64 {
        self.style_revision
    }

    /// Attach style/runtime query metadata to this layer.
    pub fn with_query_metadata(
        mut self,
        layer_id: impl Into<Option<String>>,
        source_id: impl Into<Option<String>>,
    ) -> Self {
        self.query_layer_id = layer_id.into();
        self.query_source_id = source_id.into();
        self
    }

    /// Attach the originating source-layer id used by style/runtime evaluation.
    pub fn with_source_layer(mut self, source_layer: Option<String>) -> Self {
        self.query_source_layer = source_layer;
        self
    }

    /// Capture the authoritative feature payload for undo/redo or checkpointing.
    pub fn snapshot(&self) -> VectorLayerSnapshot {
        VectorLayerSnapshot {
            layer_id: self.id,
            features: Arc::clone(&self.features),
            feature_provenance: Arc::clone(&self.feature_provenance),
        }
    }

    /// Restore a snapshot created by this layer.
    ///
    /// Geometry is validated before replacement. A successful restore bumps
    /// the layer generation exactly once, invalidating renderer caches while
    /// preserving style, query metadata, and feature-state namespaces.
    pub fn restore_snapshot(
        &mut self,
        snapshot: &VectorLayerSnapshot,
    ) -> Result<(), VectorLayerSnapshotError> {
        if snapshot.layer_id != self.id {
            return Err(VectorLayerSnapshotError::LayerMismatch {
                snapshot_layer: snapshot.layer_id,
                target_layer: self.id,
            });
        }
        for feature in &snapshot.features.features {
            crate::geometry::geometry_validation::validate_feature(feature)
                .map_err(|source| VectorLayerSnapshotError::InvalidGeometry { source })?;
        }
        self.set_shared_features_with_provenance(
            Arc::clone(&snapshot.features),
            Arc::clone(&snapshot.feature_provenance),
        );
        Ok(())
    }

    /// Replace the feature set together with per-feature provenance.
    pub fn set_features_with_provenance(
        &mut self,
        features: FeatureCollection,
        mut provenance: Vec<Option<FeatureProvenance>>,
    ) {
        if provenance.len() < features.len() {
            provenance.resize(features.len(), None);
        } else if provenance.len() > features.len() {
            provenance.truncate(features.len());
        }
        self.spatial_grid = FeatureSpatialGrid::rebuild(&features);
        self.features = Arc::new(features);
        self.feature_provenance = Arc::new(provenance);
        self.data_generation = next_vector_revision();
    }

    /// Apply feature edits as one atomic collection transaction.
    ///
    /// Edits are validated against a cloned collection first. If any edit
    /// fails, the layer and its generation remain unchanged. A successful
    /// batch commits once and invalidates renderer tessellation caches once.
    pub fn apply_feature_edits(
        &mut self,
        edits: &[VectorFeatureEdit],
    ) -> Result<VectorFeatureEditSummary, VectorFeatureEditError> {
        let prepared = self.prepare_feature_edits(edits)?;
        Ok(self.commit_prepared_feature_edits(prepared))
    }

    pub(crate) fn prepare_feature_edits(
        &self,
        edits: &[VectorFeatureEdit],
    ) -> Result<PreparedVectorFeatureEdit, VectorFeatureEditError> {
        let mut features = (*self.features).clone();
        let mut provenance = (*self.feature_provenance).clone();
        let mut inserted = 0;
        let mut updated = 0;
        let mut removed = 0;

        if edits.is_empty() {
            return Ok(PreparedVectorFeatureEdit {
                features,
                provenance,
                inserted,
                updated,
                removed,
            });
        }

        let mut existing_ids = std::collections::HashSet::with_capacity(features.len());
        for (index, feature) in features.features.iter().enumerate() {
            let Some(id) = intrinsic_feature_id(feature) else {
                return Err(VectorFeatureEditError::MissingId { index });
            };
            if !existing_ids.insert(id.clone()) {
                return Err(VectorFeatureEditError::DuplicateId { id });
            }
        }

        for edit in edits {
            match edit {
                VectorFeatureEdit::Insert { id, feature } => {
                    validate_id(id)?;
                    crate::geometry::geometry_validation::validate_feature(feature)
                        .map_err(|source| VectorFeatureEditError::InvalidGeometry { source })?;
                    if features
                        .features
                        .iter()
                        .any(|f| intrinsic_feature_id(f).as_deref() == Some(id))
                    {
                        return Err(VectorFeatureEditError::DuplicateId { id: id.clone() });
                    }
                    let mut feature = feature.clone();
                    set_feature_id(&mut feature, id);
                    features.features.push(feature);
                    provenance.push(None);
                    inserted += 1;
                }
                VectorFeatureEdit::Update { id, feature } => {
                    validate_id(id)?;
                    crate::geometry::geometry_validation::validate_feature(feature)
                        .map_err(|source| VectorFeatureEditError::InvalidGeometry { source })?;
                    let index = feature_index(&features, id)?;
                    let mut feature = feature.clone();
                    set_feature_id(&mut feature, id);
                    features.features[index] = feature;
                    updated += 1;
                }
                VectorFeatureEdit::Remove { id } => {
                    validate_id(id)?;
                    let index = feature_index(&features, id)?;
                    features.features.remove(index);
                    provenance.remove(index);
                    removed += 1;
                }
            }
        }

        Ok(PreparedVectorFeatureEdit {
            features,
            provenance,
            inserted,
            updated,
            removed,
        })
    }

    pub(crate) fn commit_prepared_feature_edits(
        &mut self,
        prepared: PreparedVectorFeatureEdit,
    ) -> VectorFeatureEditSummary {
        if prepared.inserted == 0 && prepared.updated == 0 && prepared.removed == 0 {
            return VectorFeatureEditSummary {
                inserted: 0,
                updated: 0,
                removed: 0,
                data_generation: self.data_generation,
            };
        }
        self.set_features_with_provenance(prepared.features, prepared.provenance);
        VectorFeatureEditSummary {
            inserted: prepared.inserted,
            updated: prepared.updated,
            removed: prepared.removed,
            data_generation: self.data_generation,
        }
    }

    /// Replace the feature set with already shared storage.
    pub(crate) fn set_shared_features_with_provenance(
        &mut self,
        features: Arc<FeatureCollection>,
        mut provenance: Arc<Vec<Option<FeatureProvenance>>>,
    ) {
        if provenance.len() != features.len() {
            let mut owned = (*provenance).clone();
            if owned.len() < features.len() {
                owned.resize(features.len(), None);
            } else {
                owned.truncate(features.len());
            }
            provenance = Arc::new(owned);
        }
        self.spatial_grid = FeatureSpatialGrid::rebuild(&features);
        self.features = features;
        self.feature_provenance = provenance;
        self.data_generation = next_vector_revision();
    }

    /// Process-unique revision of the feature data.
    ///
    /// Changes whenever features are replaced or edited. A newly created
    /// layer never reuses another layer's revision, so caches keyed by layer
    /// name cannot alias a removed layer with the same name.
    #[inline]
    pub fn data_generation(&self) -> u64 {
        self.data_generation
    }

    /// Attach style/runtime query metadata to this layer in place.
    pub fn set_query_metadata(&mut self, layer_id: Option<String>, source_id: Option<String>) {
        self.query_layer_id = layer_id;
        self.query_source_id = source_id;
    }

    // -- Queries ----------------------------------------------------------

    /// Number of features in this layer.
    #[inline]
    pub fn feature_count(&self) -> usize {
        self.features.len()
    }

    /// Immutable feature payload.
    #[inline]
    pub fn features(&self) -> &FeatureCollection {
        &self.features
    }

    /// Total number of coordinate vertices across all features.
    #[inline]
    pub fn total_coords(&self) -> usize {
        self.features.total_coords()
    }

    // -- Terrain draping --------------------------------------------------

    /// Drape vector features onto terrain according to their elevation mode.
    ///
    /// The layer's [`VectorStyle::elevation_mode`] is used by default. If
    /// [`VectorStyle::elevation_mode_property`] names a feature property and
    /// that property contains a recognized string mode, the feature uses that
    /// mode instead. Missing or unrecognized properties are ignored.
    ///
    /// If terrain is disabled, ground-mode features clamp to the flat map
    /// plane. If elevation data is unavailable while terrain is enabled, that
    /// coordinate retains its original altitude.
    pub fn drape_on_terrain(&mut self, terrain: &TerrainManager) {
        let default_mode = self.style.elevation_mode;
        let elevation_offset = self.style.elevation_offset as f64;
        let mode_property = self.style.elevation_mode_property.clone();
        for feature in &mut Arc::make_mut(&mut self.features).features {
            let mode = feature_elevation_mode(feature, default_mode, mode_property.as_deref());
            drape_geometry(&mut feature.geometry, terrain, mode, elevation_offset);
        }
    }

    /// Apply sampled terrain elevations before tessellation.
    ///
    /// When `fallback_to_flat` is true, ground-mode coordinates without a
    /// sample are clamped to the flat background map plane.
    pub(crate) fn apply_elevation_samples(
        &mut self,
        samples: &[(GeoCoord, f64)],
        fallback_to_flat: bool,
    ) {
        let lookup: HashMap<(i64, i64), f64> = samples
            .iter()
            .map(|(coord, elev)| (terrain_sample_key(coord), *elev))
            .collect();

        let default_mode = self.style.elevation_mode;
        let elevation_offset = self.style.elevation_offset as f64;
        let mode_property = self.style.elevation_mode_property.clone();
        for feature in &mut Arc::make_mut(&mut self.features).features {
            let mode = feature_elevation_mode(feature, default_mode, mode_property.as_deref());
            apply_elevation_samples_to_geometry(
                &mut feature.geometry,
                &lookup,
                mode,
                elevation_offset,
                fallback_to_flat,
            );
        }
    }

    /// Clamp ground-mode vector features to the flat background map plane.
    pub fn drape_on_flat_map(&mut self) {
        self.apply_elevation_samples(&[], true);
    }

    // -- Tessellation -----------------------------------------------------

    /// Tessellate all features into GPU-ready mesh data.
    ///
    /// - **Polygons** are fan-triangulated (exterior ring only; holes
    ///   are not yet subtracted).
    /// - **Line strings** are stroke-expanded into ribbon quads with
    ///   the configured [`stroke_width`](VectorStyle::stroke_width).
    /// - **Points** are rendered as small axis-aligned quads.
    /// - **Multi\*** and **GeometryCollection** types recurse into
    ///   their children.
    ///
    /// When the style carries data-driven expressions for width or colour,
    /// those are evaluated per feature against each feature's properties.
    ///
    /// All output positions are in the active planar world-space meters.
    ///
    /// `meters_per_pixel` is the current camera resolution (world-space metres
    /// per screen pixel).  It is used to convert pixel-unit style properties
    /// (stroke width, point radius, …) into world-space degree widths so they
    /// render at the intended on-screen size.  Pass `Camera::meters_per_pixel()`
    /// or `Camera::near_meters_per_pixel()` for the calling view.
    pub fn tessellate(
        &self,
        projection: CameraProjection,
        meters_per_pixel: f64,
    ) -> VectorMeshData {
        self.tessellate_impl(projection, meters_per_pixel, None)
    }

    /// Tessellate all features while resolving feature-state-driven styles.
    pub fn tessellate_with_feature_state(
        &self,
        projection: CameraProjection,
        meters_per_pixel: f64,
        feature_state: &HashMap<FeatureStateId, FeatureState>,
    ) -> VectorMeshData {
        self.tessellate_impl(projection, meters_per_pixel, Some(feature_state))
    }

    fn tessellate_impl(
        &self,
        projection: CameraProjection,
        meters_per_pixel: f64,
        feature_state: Option<&HashMap<FeatureStateId, FeatureState>>,
    ) -> VectorMeshData {
        let mut mesh = VectorMeshData {
            layer_name: self.name.clone(),
            data_generation: self.data_generation,
            batch_index: 0,
            render_mode: self.style.render_mode,
            line_depth_policy: self.style.line_depth_policy,
            ..VectorMeshData::default()
        };

        // Convert the caller-supplied resolution to degrees/pixel so that
        // pixel-unit style sizes are correctly scaled in geographic space.
        let degrees_per_pixel = meters_per_pixel / METERS_PER_DEGREE;

        let dd_width = self.style.is_width_data_driven();
        let dd_fill = self.style.is_fill_color_data_driven();
        let dd_color = self.style.is_stroke_color_data_driven();
        let dd_radius = self.style.is_point_radius_data_driven();
        let dd_opacity = self.style.is_opacity_data_driven();
        let default_half_width = match self.style.line_width_unit {
            LineWidthUnit::Pixels => self.style.stroke_width as f64 * degrees_per_pixel,
            LineWidthUnit::Metres => 0.0,
        };

        if dd_width || dd_fill || dd_color || dd_radius || dd_opacity {
            // Data/state-driven path: evaluate style per feature.
            let feature_state_source_id = self.query_source_id.as_deref().unwrap_or(&self.name);
            for (feature_index, feature) in self.features.features.iter().enumerate() {
                let state = feature_state_for(
                    feature_state,
                    Some(feature_state_source_id),
                    feature,
                    feature_index,
                );
                let half_width = if dd_width && self.style.line_width_unit == LineWidthUnit::Pixels
                {
                    self.style.evaluate_width(feature, state) as f64 * degrees_per_pixel
                } else {
                    default_half_width
                };
                if dd_fill || dd_color || dd_radius || dd_width || dd_opacity {
                    let mut feature_style = self.style.clone();
                    if dd_width {
                        feature_style.stroke_width = self.style.evaluate_width(feature, state);
                    }
                    if dd_fill {
                        feature_style.fill_color = self.style.evaluate_fill_color(feature, state);
                    }
                    if dd_color {
                        feature_style.stroke_color =
                            self.style.evaluate_stroke_color(feature, state);
                    }
                    if dd_radius {
                        feature_style.point_radius =
                            self.style.evaluate_point_radius(feature, state);
                    }
                    if dd_opacity {
                        let opacity = self.style.evaluate_opacity(feature, state);
                        feature_style.fill_color[3] *= opacity;
                        feature_style.stroke_color[3] *= opacity;
                        feature_style.symbol_halo_color[3] *= opacity;
                        if let Some(color) = feature_style.line_casing_color.as_mut() {
                            color[3] *= opacity;
                        }
                        if let Some(color) = feature_style.fill_outline_color.as_mut() {
                            color[3] *= opacity;
                        }
                    }
                    tessellate_geometry(
                        &feature.geometry,
                        &feature_style,
                        projection,
                        half_width,
                        meters_per_pixel,
                        &mut mesh,
                    );
                }
            }
        } else {
            // Fast path: uniform width and color for all features.
            for feature in &self.features.features {
                tessellate_geometry(
                    &feature.geometry,
                    &self.style,
                    projection,
                    default_half_width,
                    meters_per_pixel,
                    &mut mesh,
                );
            }
        }

        // Propagate fill-specific style parameters to the mesh data so the
        // renderer has access without needing the full VectorStyle.
        if self.style.render_mode == VectorRenderMode::Fill {
            mesh.fill_translate = self.style.fill_translate;
            mesh.fill_opacity = self.style.fill_opacity;
            mesh.fill_antialias = self.style.fill_antialias;
            mesh.fill_outline_color = self
                .style
                .fill_outline_color
                .unwrap_or(self.style.stroke_color);
        }

        // Propagate line-specific style parameters so the GPU line shader
        // can evaluate dash patterns and cap styles without the full style.
        if self.style.render_mode == VectorRenderMode::Line {
            mesh.line_arrow_size = self.style.line_arrow_size;
            mesh.line_arrow_billboard = self.style.line_arrow_billboard
                && self.style.line_arrow_spacing > 0.0
                && self.style.line_arrow_size > 0.0;
            let valid_pattern = self
                .style
                .dash_array
                .as_ref()
                .filter(|pattern| validate_line_dash(pattern).is_ok());
            if self.style.dash_array.is_some() && valid_pattern.is_none() {
                log::warn!(
                    "vector layer `{}` has an invalid dash pattern; rendering it solid",
                    self.name
                );
            }
            if let Some(pattern) = valid_pattern {
                let scale = meters_per_pixel as f32;
                for (destination, source) in mesh.line_dash_pattern.iter_mut().zip(pattern) {
                    *destination = *source * scale;
                }
                let lengths = &mesh.line_dash_pattern[..pattern.len()];
                if lengths.iter().all(|length| *length > 0.0)
                    && lengths.iter().sum::<f32>().is_finite()
                {
                    mesh.line_dash_count = pattern.len() as u32;
                } else {
                    log::warn!("vector layer `{}` dash lengths are not representable at this view scale; rendering it solid", self.name);
                    mesh.line_dash_pattern.fill(0.0);
                }
            }
            let cap_round = match self.style.line_cap {
                LineCap::Round => 1.0,
                _ => 0.0,
            };
            mesh.line_params = [
                mesh.line_dash_pattern[0],
                mesh.line_dash_pattern[1],
                cap_round,
                0.0,
            ];
            mesh.line_flow_speed_mps = self.style.line_flow_speed_mps;
        }

        // Compute once at build time so renderers can reuse this compact key.
        mesh.refresh_cache_fingerprint();
        mesh
    }

    /// Build symbol-placement candidates for this layer.
    pub fn symbol_candidates(&self) -> Vec<SymbolCandidate> {
        self.symbol_candidates_for_features(&self.features, &self.feature_provenance)
    }

    /// Build symbol-placement candidates from an explicit feature/provenance set.
    pub fn symbol_candidates_for_features(
        &self,
        features: &FeatureCollection,
        feature_provenance: &[Option<FeatureProvenance>],
    ) -> Vec<SymbolCandidate> {
        if self.style.render_mode != VectorRenderMode::Symbol {
            return Vec::new();
        }

        let mut out = Vec::new();
        for (feature_index, feature) in features.features.iter().enumerate() {
            collect_symbol_candidates_from_geometry(
                self.id,
                self.query_layer_id.as_deref(),
                self.query_source_id.as_deref(),
                feature_provenance
                    .get(feature_index)
                    .and_then(|p| p.as_ref()),
                feature_index,
                0,
                feature,
                &feature.geometry,
                &self.style,
                &mut out,
            );
        }
        out
    }
}

fn validate_id(id: &str) -> Result<(), VectorFeatureEditError> {
    if id.trim().is_empty() {
        Err(VectorFeatureEditError::EmptyId)
    } else {
        Ok(())
    }
}

fn feature_index(
    features: &crate::geometry::FeatureCollection,
    id: &str,
) -> Result<usize, VectorFeatureEditError> {
    features
        .features
        .iter()
        .position(|feature| intrinsic_feature_id(feature).as_deref() == Some(id))
        .ok_or_else(|| VectorFeatureEditError::NotFound { id: id.to_owned() })
}

fn set_feature_id(feature: &mut crate::geometry::Feature, id: &str) {
    feature.properties.insert(
        "id".to_owned(),
        crate::geometry::PropertyValue::String(id.to_owned()),
    );
}

// ---------------------------------------------------------------------------
// Layer trait implementation
// ---------------------------------------------------------------------------

impl Layer for VectorLayer {
    fn id(&self) -> LayerId {
        self.id
    }

    fn kind(&self) -> crate::layer::LayerKind {
        crate::layer::LayerKind::Vector
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn visible(&self) -> bool {
        self.visible
    }

    fn set_visible(&mut self, visible: bool) {
        self.visible = visible;
    }

    fn opacity(&self) -> f32 {
        self.opacity
    }

    fn set_opacity(&mut self, opacity: f32) {
        self.opacity = opacity.clamp(0.0, 1.0);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests;
