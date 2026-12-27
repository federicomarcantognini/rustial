use crate::expression::BoolExpression;
use crate::geometry::{Feature, FeatureCollection, Geometry, PropertyValue};
use crate::interaction::query::{
    bbox_overlaps, geometry_bbox, merge_bboxes_conservative, streamed_feature_content_id, GeoBBox,
};
use crate::layer::LayerId;
use crate::layers::FeatureProvenance;
use crate::style::{feature_matches_filter, StyleEvalContext};
use crate::symbols::{PlacedSymbol, SymbolAssetDependencies};
use crate::tiles::tile_manager::VisibleTile;
use rustial_math::{GeoCoord, TileId};
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

pub(crate) type StreamedSymbolPayloadKey = (String, Option<TileId>);

#[derive(Debug, Clone)]
pub(crate) struct StreamedVectorLayerPayloadBuild {
    pub(crate) tile_payloads: Vec<TileQueryPayload>,
    pub(crate) fingerprint: u64,
    /// Per-tile input fingerprint recorded for each processed tile. A tile's
    /// built payload depends only on these inputs, so a matching fingerprint on
    /// the next refresh lets [`build_streamed_vector_layer_payload`] reuse the
    /// previously built payload by move instead of re-cloning its features.
    pub(crate) tile_input_fingerprints: HashMap<TileId, u64>,
}

#[derive(Debug, Clone)]
pub(crate) struct StreamedVectorLayerRefreshSpec {
    pub(crate) runtime_id: LayerId,
    pub(crate) layer_key: String,
    pub(crate) source_id: String,
    pub(crate) source_layer: Option<String>,
    pub(crate) filter: Option<BoolExpression>,
    pub(crate) zoom: f32,
    pub(crate) visible_tiles: Vec<VisibleTile>,
    /// Previously built payloads for this layer, keyed by tile, moved in so
    /// unchanged tiles can be reused without re-cloning their features.
    pub(crate) prev_payloads: HashMap<TileId, TileQueryPayload>,
    /// Per-tile input fingerprints recorded during the previous build.
    pub(crate) prev_tile_input_fingerprints: HashMap<TileId, u64>,
}

#[derive(Debug, Clone)]
pub(crate) struct StreamedVectorLayerRefreshResult {
    pub(crate) runtime_id: LayerId,
    pub(crate) layer_key: String,
    pub(crate) tile_payloads: Vec<TileQueryPayload>,
    pub(crate) fingerprint: u64,
    pub(crate) tile_input_fingerprints: HashMap<TileId, u64>,
}

impl StreamedVectorLayerRefreshResult {
    pub(crate) fn payload_view(&self) -> StreamedPayloadView<'_> {
        StreamedPayloadView::new(&self.tile_payloads)
    }

    pub(crate) fn rebuild_feature_inputs(
        &self,
    ) -> (FeatureCollection, Vec<Option<FeatureProvenance>>) {
        self.payload_view().rebuild_feature_inputs()
    }
}

pub(crate) fn resolve_streamed_vector_layer_refresh(
    specs: Vec<StreamedVectorLayerRefreshSpec>,
) -> Vec<StreamedVectorLayerRefreshResult> {
    specs
        .into_iter()
        .map(|spec| {
            let resolved_payload = build_streamed_vector_layer_payload(
                &spec.source_id,
                spec.source_layer.as_deref(),
                spec.filter.as_ref(),
                spec.zoom,
                &spec.visible_tiles,
                spec.prev_payloads,
                &spec.prev_tile_input_fingerprints,
            );

            StreamedVectorLayerRefreshResult {
                runtime_id: spec.runtime_id,
                layer_key: spec.layer_key,
                tile_payloads: resolved_payload.tile_payloads,
                fingerprint: resolved_payload.fingerprint,
                tile_input_fingerprints: resolved_payload.tile_input_fingerprints,
            }
        })
        .collect()
}

pub(crate) fn collect_affected_symbol_payloads(
    dependency_payloads: &HashMap<String, Vec<SymbolDependencyPayload>>,
    matches: impl Fn(&SymbolAssetDependencies) -> bool,
) -> HashSet<StreamedSymbolPayloadKey> {
    dependency_payloads
        .iter()
        .flat_map(|(layer_id, payloads)| {
            payloads
                .iter()
                .filter(|&payload| matches(&payload.dependencies))
                .map(|payload| (layer_id.clone(), payload.tile))
        })
        .collect()
}

pub(crate) fn prune_affected_symbol_payloads(
    affected: &HashSet<StreamedSymbolPayloadKey>,
    placed_symbols: &[PlacedSymbol],
    query_payloads: &mut HashMap<String, Vec<SymbolQueryPayload>>,
    dependency_payloads: &mut HashMap<String, Vec<SymbolDependencyPayload>>,
) -> Vec<PlacedSymbol> {
    query_payloads.retain(|layer_id, payloads| {
        payloads.retain(|payload| !affected.contains(&(layer_id.clone(), payload.tile)));
        !payloads.is_empty()
    });
    dependency_payloads.retain(|layer_id, payloads| {
        payloads.retain(|payload| !affected.contains(&(layer_id.clone(), payload.tile)));
        !payloads.is_empty()
    });

    placed_symbols
        .iter()
        .filter(|symbol| {
            let Some(layer_id) = symbol.layer_id.as_ref() else {
                return true;
            };
            !affected.contains(&(layer_id.clone(), symbol.source_tile))
        })
        .cloned()
        .collect()
}

/// Fast fingerprint for a streamed vector layer — same hash as
/// [`build_streamed_vector_layer_payload`] but without any feature cloning.
///
/// Used as a cheap first-pass staleness guard: only call
/// `build_streamed_vector_layer_payload` (and the downstream feature-clone
/// pipeline) when this fingerprint differs from the previously stored value.
pub(crate) fn fingerprint_streamed_vector_layer(
    source_id: &str,
    source_layer: Option<&str>,
    filter: Option<&BoolExpression>,
    visible_tiles: &[VisibleTile],
) -> u64 {
    let mut hasher = DefaultHasher::new();
    source_id.hash(&mut hasher);
    source_layer.hash(&mut hasher);
    if let Some(filter) = filter {
        format!("{filter:?}").hash(&mut hasher);
    }
    let mut seen_actual = HashSet::new();
    for visible in visible_tiles {
        if !seen_actual.insert(visible.actual) {
            continue;
        }
        visible.actual.hash(&mut hasher);
        let Some(vector) = visible
            .data
            .as_ref()
            .and_then(crate::tiles::tile_source::TileData::as_vector)
        else {
            continue;
        };
        if let Some(source_layer_name) = source_layer {
            if let Some(summary) = vector.layer_summary(source_layer_name) {
                summary.feature_count.hash(&mut hasher);
                summary.total_coords.hash(&mut hasher);
                summary.content_fingerprint.hash(&mut hasher);
            } else {
                0usize.hash(&mut hasher);
            }
        } else {
            vector.layer_count().hash(&mut hasher);
            vector.feature_count().hash(&mut hasher);
            vector.total_coords().hash(&mut hasher);
            vector.content_fingerprint().hash(&mut hasher);
        }
    }
    hasher.finish()
}

pub(crate) fn build_streamed_vector_layer_payload(
    source_id: &str,
    source_layer: Option<&str>,
    filter: Option<&BoolExpression>,
    zoom: f32,
    visible_tiles: &[VisibleTile],
    mut prev_payloads: HashMap<TileId, TileQueryPayload>,
    prev_tile_input_fingerprints: &HashMap<TileId, u64>,
) -> StreamedVectorLayerPayloadBuild {
    // `hasher` accumulates the layer-level fingerprint. Its hashing must stay
    // byte-identical to [`fingerprint_streamed_vector_layer`] so the cheap
    // phase-1 staleness scan and this full rebuild agree on whether a layer
    // changed; only the per-feature clone is made conditional below.
    let mut hasher = DefaultHasher::new();
    source_id.hash(&mut hasher);
    source_layer.hash(&mut hasher);
    if let Some(filter) = filter {
        format!("{filter:?}").hash(&mut hasher);
    }

    // `base_hash` captures the selection inputs shared by every tile (source,
    // source-layer, filter, zoom). Folded into each per-tile input fingerprint
    // so a change to any of them invalidates the whole reuse cache.
    let base_hash = {
        let mut base_hasher = DefaultHasher::new();
        source_id.hash(&mut base_hasher);
        source_layer.hash(&mut base_hasher);
        if let Some(filter) = filter {
            format!("{filter:?}").hash(&mut base_hasher);
        }
        zoom.to_bits().hash(&mut base_hasher);
        base_hasher.finish()
    };

    let mut seen_actual = HashSet::new();
    let mut tile_payloads = Vec::new();
    let mut tile_input_fingerprints = HashMap::new();

    for visible in visible_tiles {
        if !seen_actual.insert(visible.actual) {
            continue;
        }
        visible.actual.hash(&mut hasher);
        let Some(vector) = visible
            .data
            .as_ref()
            .and_then(crate::tiles::tile_source::TileData::as_vector)
        else {
            continue;
        };

        // Per-tile input fingerprint: identifies when this tile's built payload
        // can be reused verbatim from the previous refresh.
        let mut input_hasher = DefaultHasher::new();
        base_hash.hash(&mut input_hasher);
        visible.actual.hash(&mut input_hasher);

        let mut tile_features = Vec::new();
        let mut local_index = 0usize;

        if let Some(source_layer_name) = source_layer {
            if let Some(collection) = vector.layer(source_layer_name) {
                if let Some(summary) = vector.layer_summary(source_layer_name) {
                    summary.feature_count.hash(&mut hasher);
                    summary.total_coords.hash(&mut hasher);
                    summary.content_fingerprint.hash(&mut hasher);
                    summary.feature_count.hash(&mut input_hasher);
                    summary.total_coords.hash(&mut input_hasher);
                    summary.content_fingerprint.hash(&mut input_hasher);
                }

                let input_fp = input_hasher.finish();
                tile_input_fingerprints.insert(visible.actual, input_fp);
                if prev_tile_input_fingerprints.get(&visible.actual) == Some(&input_fp) {
                    if let Some(payload) = prev_payloads.remove(&visible.actual) {
                        tile_payloads.push(payload);
                    }
                    continue;
                }

                for feature in collection
                    .features
                    .iter()
                    .filter(|feature| streamed_feature_matches_filter(feature, filter, zoom))
                {
                    let feature_id = streamed_feature_id(feature, local_index);
                    let feature_provenance = FeatureProvenance {
                        source_layer: Some(source_layer_name.to_owned()),
                        source_tile: Some(visible.actual),
                    };
                    tile_features.push(TileQueryFeature {
                        feature_id,
                        feature_index: local_index,
                        geometry: feature.geometry.clone(),
                        bbox: geometry_bbox(&feature.geometry),
                        properties: feature.properties.clone(),
                        provenance: Some(feature_provenance),
                    });
                    local_index += 1;
                }
            } else {
                0usize.hash(&mut hasher);
                let input_fp = input_hasher.finish();
                tile_input_fingerprints.insert(visible.actual, input_fp);
                if prev_tile_input_fingerprints.get(&visible.actual) == Some(&input_fp) {
                    if let Some(payload) = prev_payloads.remove(&visible.actual) {
                        tile_payloads.push(payload);
                    }
                    continue;
                }
            }
        } else {
            let mut names = vector.layer_names();
            names.sort_unstable();
            names.hash(&mut hasher);
            vector.feature_count().hash(&mut hasher);
            vector.total_coords().hash(&mut hasher);
            vector.content_fingerprint().hash(&mut hasher);
            names.hash(&mut input_hasher);
            vector.feature_count().hash(&mut input_hasher);
            vector.total_coords().hash(&mut input_hasher);
            vector.content_fingerprint().hash(&mut input_hasher);

            let input_fp = input_hasher.finish();
            tile_input_fingerprints.insert(visible.actual, input_fp);
            if prev_tile_input_fingerprints.get(&visible.actual) == Some(&input_fp) {
                if let Some(payload) = prev_payloads.remove(&visible.actual) {
                    tile_payloads.push(payload);
                }
                continue;
            }

            for name in names {
                if let Some(collection) = vector.layer(name) {
                    for feature in collection
                        .features
                        .iter()
                        .filter(|feature| streamed_feature_matches_filter(feature, filter, zoom))
                    {
                        let feature_id = streamed_feature_id(feature, local_index);
                        let feature_provenance = FeatureProvenance {
                            source_layer: Some(name.to_owned()),
                            source_tile: Some(visible.actual),
                        };
                        tile_features.push(TileQueryFeature {
                            feature_id,
                            feature_index: local_index,
                            geometry: feature.geometry.clone(),
                            bbox: geometry_bbox(&feature.geometry),
                            properties: feature.properties.clone(),
                            provenance: Some(feature_provenance),
                        });
                        local_index += 1;
                    }
                }
            }
        }

        if !tile_features.is_empty() {
            let tile_fingerprint = fingerprint_tile_query_features(&tile_features);
            let tile_bounds = tile_features
                .iter()
                .filter_map(|feature| feature.bbox)
                .reduce(merge_bboxes_conservative);
            // Build the shortlist grid once during payload construction.
            let spatial_index = TileFeatureSpatialIndex::build(&tile_features, tile_bounds);
            tile_payloads.push(TileQueryPayload {
                tile: visible.actual,
                fingerprint: tile_fingerprint,
                tile_bounds,
                spatial_index,
                features: tile_features,
            });
        }
    }

    StreamedVectorLayerPayloadBuild {
        tile_payloads,
        fingerprint: hasher.finish(),
        tile_input_fingerprints,
    }
}

/// Derive the feature id for a streamed vector feature.
///
/// Use content identity when the source has no id so duplicate copies in
/// adjacent tiles deduplicate consistently. The local index remains the query
/// result's tile-local feature index, not part of this cross-tile identity.
fn streamed_feature_id(feature: &Feature, _local_index: usize) -> String {
    streamed_feature_content_id(feature)
}

pub(crate) fn fingerprint_tile_query_features(features: &[TileQueryFeature]) -> u64 {
    let mut hasher = DefaultHasher::new();
    features.len().hash(&mut hasher);
    for feature in features {
        feature.feature_id.hash(&mut hasher);
        feature.feature_index.hash(&mut hasher);
        hash_geometry(&feature.geometry, &mut hasher);
        let mut property_keys: Vec<&str> = feature.properties.keys().map(String::as_str).collect();
        property_keys.sort_unstable();
        for key in property_keys {
            key.hash(&mut hasher);
            if let Some(value) = feature.properties.get(key) {
                hash_property_value(value, &mut hasher);
            }
        }
        hash_feature_provenance(feature.provenance.as_ref(), &mut hasher);
    }
    hasher.finish()
}

fn hash_geo_coord(coord: &GeoCoord, hasher: &mut impl Hasher) {
    coord.lat.to_bits().hash(hasher);
    coord.lon.to_bits().hash(hasher);
    coord.alt.to_bits().hash(hasher);
}

fn hash_geometry(geometry: &Geometry, hasher: &mut impl Hasher) {
    match geometry {
        Geometry::Point(point) => {
            0u8.hash(hasher);
            hash_geo_coord(&point.coord, hasher);
        }
        Geometry::LineString(line) => {
            1u8.hash(hasher);
            line.coords.len().hash(hasher);
            for coord in &line.coords {
                hash_geo_coord(coord, hasher);
            }
        }
        Geometry::Polygon(poly) => {
            2u8.hash(hasher);
            poly.exterior.len().hash(hasher);
            for coord in &poly.exterior {
                hash_geo_coord(coord, hasher);
            }
            poly.interiors.len().hash(hasher);
            for ring in &poly.interiors {
                ring.len().hash(hasher);
                for coord in ring {
                    hash_geo_coord(coord, hasher);
                }
            }
        }
        Geometry::MultiPoint(points) => {
            3u8.hash(hasher);
            points.points.len().hash(hasher);
            for point in &points.points {
                hash_geo_coord(&point.coord, hasher);
            }
        }
        Geometry::MultiLineString(lines) => {
            4u8.hash(hasher);
            lines.lines.len().hash(hasher);
            for line in &lines.lines {
                line.coords.len().hash(hasher);
                for coord in &line.coords {
                    hash_geo_coord(coord, hasher);
                }
            }
        }
        Geometry::MultiPolygon(polys) => {
            5u8.hash(hasher);
            polys.polygons.len().hash(hasher);
            for poly in &polys.polygons {
                poly.exterior.len().hash(hasher);
                for coord in &poly.exterior {
                    hash_geo_coord(coord, hasher);
                }
                poly.interiors.len().hash(hasher);
                for ring in &poly.interiors {
                    ring.len().hash(hasher);
                    for coord in ring {
                        hash_geo_coord(coord, hasher);
                    }
                }
            }
        }
        Geometry::GeometryCollection(geometries) => {
            6u8.hash(hasher);
            geometries.len().hash(hasher);
            for geometry in geometries {
                hash_geometry(geometry, hasher);
            }
        }
    }
}

fn hash_property_value(value: &PropertyValue, hasher: &mut impl Hasher) {
    match value {
        PropertyValue::Null => 0u8.hash(hasher),
        PropertyValue::Bool(value) => {
            1u8.hash(hasher);
            value.hash(hasher);
        }
        PropertyValue::Number(value) => {
            2u8.hash(hasher);
            value.to_bits().hash(hasher);
        }
        PropertyValue::String(value) => {
            3u8.hash(hasher);
            value.hash(hasher);
        }
    }
}

fn hash_feature_provenance(provenance: Option<&FeatureProvenance>, hasher: &mut impl Hasher) {
    match provenance {
        Some(provenance) => {
            true.hash(hasher);
            provenance.source_layer.hash(hasher);
            provenance.source_tile.hash(hasher);
        }
        None => false.hash(hasher),
    }
}

fn streamed_feature_matches_filter(
    feature: &Feature,
    filter: Option<&BoolExpression>,
    zoom: f32,
) -> bool {
    filter
        .map(|filter| feature_matches_filter(feature, filter, StyleEvalContext::new(zoom)))
        .unwrap_or(true)
}

#[derive(Debug, Clone)]
pub(crate) struct TileQueryFeature {
    pub(crate) feature_id: String,
    pub(crate) feature_index: usize,
    pub(crate) geometry: crate::geometry::Geometry,
    /// Conservative geometry AABB used by streamed query broad phases.
    pub(crate) bbox: Option<GeoBBox>,
    pub(crate) properties: HashMap<String, PropertyValue>,
    pub(crate) provenance: Option<FeatureProvenance>,
}

#[derive(Debug, Clone)]
pub(crate) struct TileQueryPayload {
    pub(crate) tile: TileId,
    pub(crate) fingerprint: u64,
    /// Conservative union of all per-feature bounds for this tile payload.
    pub(crate) tile_bounds: Option<GeoBBox>,
    /// Spatial shortlist grid built once when the payload is assembled.
    ///
    /// Query call sites use this to visit only intersecting cells before exact
    /// geometry checks, avoiding full payload scans for small query boxes.
    spatial_index: Option<TileFeatureSpatialIndex>,
    pub(crate) features: Vec<TileQueryFeature>,
}

#[derive(Debug, Clone)]
struct TileFeatureSpatialIndex {
    min_lat: f64,
    max_lat: f64,
    min_lon_unwrapped: f64,
    max_lon_unwrapped: f64,
    center_lon: f64,
    cols: usize,
    rows: usize,
    cell_lon_span: f64,
    cell_lat_span: f64,
    /// Feature indices for each cell in row-major order.
    cells: Vec<Vec<usize>>,
    /// Features without usable bounds are always included as conservative
    /// candidates.
    spill_indices: Vec<usize>,
}

impl TileFeatureSpatialIndex {
    fn build(features: &[TileQueryFeature], tile_bounds: Option<GeoBBox>) -> Option<Self> {
        let bounds = tile_bounds?;
        if features.is_empty() {
            return None;
        }
        let mut min_lat = bounds.min_lat;
        let mut max_lat = bounds.max_lat;
        let mut lat_span = (max_lat - min_lat).abs();
        if !lat_span.is_finite() {
            return None;
        }
        let (mut min_lon_unwrapped, mut max_lon_unwrapped) =
            bbox_unwrapped_lon_interval(bounds, bounds.centre_lon)?;
        let mut lon_span = (max_lon_unwrapped - min_lon_unwrapped).abs();
        if !lon_span.is_finite() {
            return None;
        }
        // Single-point payloads still benefit from indexing. Expand
        // degenerate bounds to tiny spans so grid math stays finite.
        if lat_span <= f64::EPSILON {
            min_lat -= 1e-9;
            max_lat += 1e-9;
            lat_span = max_lat - min_lat;
        }
        if lon_span <= f64::EPSILON {
            min_lon_unwrapped -= 1e-9;
            max_lon_unwrapped += 1e-9;
            lon_span = max_lon_unwrapped - min_lon_unwrapped;
        }

        let target_cells = ((features.len() as f64) / 8.0).sqrt().ceil() as usize;
        let grid_dim = target_cells.clamp(2, 32);
        let cols = grid_dim;
        let rows = grid_dim;
        let cell_lon_span = lon_span / cols as f64;
        let cell_lat_span = lat_span / rows as f64;
        if cell_lon_span <= f64::EPSILON || cell_lat_span <= f64::EPSILON {
            return None;
        }

        let mut cells = vec![Vec::new(); cols * rows];
        let mut spill_indices = Vec::new();
        for (feature_index, feature) in features.iter().enumerate() {
            let Some(feature_bounds) = feature.bbox else {
                spill_indices.push(feature_index);
                continue;
            };
            if !bbox_overlaps(&bounds, &feature_bounds) {
                continue;
            }
            let Some((feature_min_lon, feature_max_lon)) =
                bbox_unwrapped_lon_interval(feature_bounds, bounds.centre_lon)
            else {
                spill_indices.push(feature_index);
                continue;
            };

            let row_start = cell_index_floor(feature_bounds.min_lat, min_lat, cell_lat_span, rows);
            let row_end = cell_index_floor(feature_bounds.max_lat, min_lat, cell_lat_span, rows);
            let col_start =
                cell_index_floor(feature_min_lon, min_lon_unwrapped, cell_lon_span, cols);
            let col_end = cell_index_floor(feature_max_lon, min_lon_unwrapped, cell_lon_span, cols);

            for row in row_start..=row_end {
                for col in col_start..=col_end {
                    cells[row * cols + col].push(feature_index);
                }
            }
        }

        Some(Self {
            min_lat,
            max_lat,
            min_lon_unwrapped,
            max_lon_unwrapped,
            center_lon: bounds.centre_lon,
            cols,
            rows,
            cell_lon_span,
            cell_lat_span,
            cells,
            spill_indices,
        })
    }

    fn candidate_feature_indices(&self, query: &GeoBBox) -> Vec<usize> {
        let Some((query_min_lon, query_max_lon)) =
            bbox_unwrapped_lon_interval(*query, self.center_lon)
        else {
            return self.spill_indices.clone();
        };
        if query.max_lat < self.min_lat || query.min_lat > self.max_lat {
            return self.spill_indices.clone();
        }
        if query_max_lon < self.min_lon_unwrapped || query_min_lon > self.max_lon_unwrapped {
            return self.spill_indices.clone();
        }

        let min_lat = query.min_lat.max(self.min_lat);
        let max_lat = query.max_lat.min(self.max_lat);
        let min_lon = query_min_lon.max(self.min_lon_unwrapped);
        let max_lon = query_max_lon.min(self.max_lon_unwrapped);
        let row_start = cell_index_floor(min_lat, self.min_lat, self.cell_lat_span, self.rows);
        let row_end = cell_index_floor(max_lat, self.min_lat, self.cell_lat_span, self.rows);
        let col_start = cell_index_floor(
            min_lon,
            self.min_lon_unwrapped,
            self.cell_lon_span,
            self.cols,
        );
        let col_end = cell_index_floor(
            max_lon,
            self.min_lon_unwrapped,
            self.cell_lon_span,
            self.cols,
        );

        let mut candidate_refs = self.spill_indices.len();
        for row in row_start..=row_end {
            for col in col_start..=col_end {
                candidate_refs += self.cells[row * self.cols + col].len();
            }
        }
        // Deduplicate with a sparse set keyed by feature index so per-query
        // work scales with visited cells/candidates, not full payload size.
        let mut visited: HashSet<usize> = HashSet::with_capacity(candidate_refs);
        let mut out = Vec::new();
        for row in row_start..=row_end {
            for col in col_start..=col_end {
                for &feature_index in &self.cells[row * self.cols + col] {
                    if visited.insert(feature_index) {
                        out.push(feature_index);
                    }
                }
            }
        }
        for &feature_index in &self.spill_indices {
            if visited.insert(feature_index) {
                out.push(feature_index);
            }
        }
        out
    }
}

fn wrap_longitude(lon: f64) -> f64 {
    ((lon + 180.0).rem_euclid(360.0)) - 180.0
}

fn unwrap_longitude_near(lon: f64, center_lon: f64) -> f64 {
    let wrapped_lon = wrap_longitude(lon);
    let wrapped_center = wrap_longitude(center_lon);
    wrapped_lon + ((wrapped_center - wrapped_lon) / 360.0).round() * 360.0
}

fn bbox_unwrapped_lon_interval(bbox: GeoBBox, center_lon: f64) -> Option<(f64, f64)> {
    if !bbox.min_lon.is_finite()
        || !bbox.max_lon.is_finite()
        || !center_lon.is_finite()
        || !bbox.min_lat.is_finite()
        || !bbox.max_lat.is_finite()
    {
        return None;
    }
    let mut a = unwrap_longitude_near(bbox.min_lon, center_lon);
    let mut b = unwrap_longitude_near(bbox.max_lon, center_lon);
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    Some((a, b))
}

fn cell_index_floor(value: f64, min: f64, span: f64, count: usize) -> usize {
    let raw = ((value - min) / span).floor() as isize;
    raw.clamp(0, count.saturating_sub(1) as isize) as usize
}

#[derive(Debug, Clone)]
pub(crate) struct SymbolQueryPayload {
    pub(crate) tile: Option<TileId>,
    pub(crate) symbols: Vec<PlacedSymbol>,
}

#[derive(Debug, Clone)]
pub(crate) struct SymbolDependencyPayload {
    pub(crate) tile: Option<TileId>,
    pub(crate) dependencies: SymbolAssetDependencies,
}

/// Return retained symbol query payloads or an empty slice.
///
/// Symbol query call sites frequently start from an optional map lookup, and
/// this keeps the fallback behavior consistent with the slice-based streamed
/// vector payload helpers.
pub(crate) fn symbol_query_payloads_from_optional(
    payloads: Option<&[SymbolQueryPayload]>,
) -> &[SymbolQueryPayload] {
    payloads.unwrap_or(&[])
}

#[derive(Clone, Copy)]
pub(crate) struct VisiblePlacedSymbolRef<'a> {
    pub(crate) symbol: &'a PlacedSymbol,
}

impl<'a> VisiblePlacedSymbolRef<'a> {
    pub(crate) fn layer_id(&self) -> Option<&'a str> {
        self.symbol.layer_id.as_deref()
    }

    pub(crate) fn source_tile(&self) -> Option<TileId> {
        self.symbol.source_tile
    }

    pub(crate) fn dependencies(&self) -> SymbolAssetDependencies {
        self.symbol.dependencies()
    }
}

#[derive(Clone, Copy)]
pub(crate) struct VisiblePlacedSymbolView<'a> {
    symbols: &'a [PlacedSymbol],
}

impl<'a> VisiblePlacedSymbolView<'a> {
    pub(crate) fn new(symbols: &'a [PlacedSymbol]) -> Self {
        Self { symbols }
    }

    pub(crate) fn iter(self) -> impl Iterator<Item = VisiblePlacedSymbolRef<'a>> + 'a {
        self.symbols
            .iter()
            .filter(|symbol| symbol.visible && symbol.opacity > 0.0)
            .map(|symbol| VisiblePlacedSymbolRef { symbol })
    }

    /// Iterate over all placed symbols regardless of visibility or opacity.
    ///
    /// Used for dependency tracking: asset invalidation must consider all
    /// symbols that have been placed, not just those currently rendered.
    pub(crate) fn iter_all(self) -> impl Iterator<Item = VisiblePlacedSymbolRef<'a>> + 'a {
        self.symbols
            .iter()
            .map(|symbol| VisiblePlacedSymbolRef { symbol })
    }

    pub(crate) fn rebuild_query_payloads(self) -> HashMap<String, Vec<SymbolQueryPayload>> {
        let mut grouped: HashMap<String, HashMap<Option<TileId>, Vec<PlacedSymbol>>> =
            HashMap::new();

        for entry in self.iter() {
            let Some(layer_id) = entry.layer_id() else {
                continue;
            };
            grouped
                .entry(layer_id.to_owned())
                .or_default()
                .entry(entry.source_tile())
                .or_default()
                .push(entry.symbol.clone());
        }

        grouped
            .into_iter()
            .map(|(layer_id, by_tile)| {
                let payloads = by_tile
                    .into_iter()
                    .map(|(tile, symbols)| SymbolQueryPayload { tile, symbols })
                    .collect();
                (layer_id, payloads)
            })
            .collect()
    }

    pub(crate) fn rebuild_dependency_payloads(
        self,
    ) -> HashMap<String, Vec<SymbolDependencyPayload>> {
        let mut grouped: HashMap<String, HashMap<Option<TileId>, SymbolAssetDependencies>> =
            HashMap::new();

        for entry in self.iter_all() {
            let Some(layer_id) = entry.layer_id() else {
                continue;
            };
            let deps = entry.dependencies();
            let grouped_entry = grouped
                .entry(layer_id.to_owned())
                .or_default()
                .entry(entry.source_tile())
                .or_default();
            grouped_entry.glyphs.extend(deps.glyphs);
            grouped_entry.images.extend(deps.images);
        }

        grouped
            .into_iter()
            .map(|(layer_id, by_tile)| {
                let payloads = by_tile
                    .into_iter()
                    .map(|(tile, dependencies)| SymbolDependencyPayload { tile, dependencies })
                    .collect();
                (layer_id, payloads)
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
pub(crate) struct StreamedPayloadFeatureRef<'a> {
    pub(crate) tile: TileId,
    pub(crate) feature: &'a TileQueryFeature,
}

impl<'a> StreamedPayloadFeatureRef<'a> {
    pub(crate) fn source_layer(&self, fallback: Option<&'a str>) -> Option<&'a str> {
        self.feature
            .provenance
            .as_ref()
            .and_then(|entry| entry.source_layer.as_deref())
            .or(fallback)
    }

    pub(crate) fn source_tile(&self) -> Option<TileId> {
        Some(self.tile).or_else(|| {
            self.feature
                .provenance
                .as_ref()
                .and_then(|entry| entry.source_tile)
        })
    }

    pub(crate) fn cloned_feature(&self) -> Feature {
        let mut properties = self.feature.properties.clone();
        properties
            .entry("id".to_owned())
            .or_insert_with(|| PropertyValue::String(self.feature.feature_id.clone()));
        Feature {
            geometry: self.feature.geometry.clone(),
            properties,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct StreamedPayloadView<'a> {
    payloads: &'a [TileQueryPayload],
}

impl<'a> StreamedPayloadView<'a> {
    /// Create an empty payload view.
    ///
    /// This is the canonical fallback when a layer has no retained tile-owned
    /// query payloads yet.
    pub(crate) fn empty() -> Self {
        Self { payloads: &[] }
    }

    pub(crate) fn new(payloads: &'a [TileQueryPayload]) -> Self {
        Self { payloads }
    }

    /// Create a payload view from an optional slice.
    ///
    /// `MapState` stores payloads in maps, so many callers naturally start from
    /// an optional borrowed slice and want the empty-view fallback without
    /// repeating the same `unwrap_or` logic.
    pub(crate) fn from_optional(payloads: Option<&'a [TileQueryPayload]>) -> Self {
        payloads.map(Self::new).unwrap_or_else(Self::empty)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.payloads.is_empty()
    }

    pub(crate) fn iter(self) -> impl Iterator<Item = StreamedPayloadFeatureRef<'a>> + 'a {
        self.payloads.iter().flat_map(|payload| {
            payload
                .features
                .iter()
                .map(|feature| StreamedPayloadFeatureRef {
                    tile: payload.tile,
                    feature,
                })
        })
    }

    /// Broad-phase shortlist for streamed payloads in a geographic bbox.
    ///
    /// The shortlist first rejects whole tile payloads by `tile_bounds`, then
    /// rejects individual features by per-feature bounds before exact geometry
    /// checks in picking/query call sites.
    pub(crate) fn candidate_features_in_bbox(
        self,
        bbox: &GeoBBox,
    ) -> Vec<StreamedPayloadFeatureRef<'a>> {
        let mut out = Vec::new();
        for payload in self.payloads {
            if let Some(tile_bounds) = payload.tile_bounds {
                if !bbox_overlaps(&tile_bounds, bbox) {
                    continue;
                }
            }
            if let Some(index) = &payload.spatial_index {
                for feature_index in index.candidate_feature_indices(bbox) {
                    let feature = &payload.features[feature_index];
                    if let Some(feature_bounds) = feature.bbox {
                        if !bbox_overlaps(&feature_bounds, bbox) {
                            continue;
                        }
                    }
                    out.push(StreamedPayloadFeatureRef {
                        tile: payload.tile,
                        feature,
                    });
                }
                continue;
            }

            // Defensive fallback for manually built payloads in tests that do
            // not carry the prebuilt spatial index.
            for feature in &payload.features {
                if let Some(feature_bounds) = feature.bbox {
                    if !bbox_overlaps(&feature_bounds, bbox) {
                        continue;
                    }
                }
                out.push(StreamedPayloadFeatureRef {
                    tile: payload.tile,
                    feature,
                });
            }
        }
        out
    }

    pub(crate) fn rebuild_feature_inputs(
        self,
    ) -> (FeatureCollection, Vec<Option<FeatureProvenance>>) {
        let mut features = Vec::new();
        let mut provenance = Vec::new();

        for entry in self.iter() {
            features.push(entry.cloned_feature());
            provenance.push(entry.feature.provenance.clone());
        }

        (FeatureCollection { features }, provenance)
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn rebuild_tile_buckets_for_tiles(
        self,
        included_tiles: Option<&HashSet<TileId>>,
    ) -> (
        HashMap<TileId, FeatureCollection>,
        HashMap<TileId, Vec<Option<FeatureProvenance>>>,
        HashMap<TileId, u64>,
    ) {
        let mut tile_features: HashMap<TileId, Vec<Feature>> = HashMap::new();
        let mut tile_provenance: HashMap<TileId, Vec<Option<FeatureProvenance>>> = HashMap::new();
        let mut tile_fingerprints: HashMap<TileId, u64> = HashMap::new();

        for payload in self.payloads {
            if included_tiles.is_some_and(|tiles| !tiles.contains(&payload.tile)) {
                continue;
            }
            tile_fingerprints.insert(payload.tile, payload.fingerprint);
            for feature in &payload.features {
                tile_features
                    .entry(payload.tile)
                    .or_default()
                    .push(Feature {
                        geometry: feature.geometry.clone(),
                        properties: feature.properties.clone(),
                    });
                tile_provenance
                    .entry(payload.tile)
                    .or_default()
                    .push(feature.provenance.clone());
            }
        }

        (
            tile_features
                .into_iter()
                .map(|(tile, features)| (tile, FeatureCollection { features }))
                .collect(),
            tile_provenance,
            tile_fingerprints,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::camera_projection::CameraProjection;
    use crate::geometry::{Feature, Geometry, Point};
    use crate::symbols::{
        SymbolAnchor, SymbolCollisionBox, SymbolIconTextFit, SymbolPlacement, SymbolWritingMode,
    };
    use crate::tiles::tile_source::{TileData, VectorTileData};
    use rustial_math::GeoCoord;

    fn point_feature(coord: GeoCoord, name: &str) -> Feature {
        let mut properties = HashMap::new();
        properties.insert("name".to_owned(), PropertyValue::String(name.to_owned()));
        Feature {
            geometry: Geometry::Point(Point { coord }),
            properties,
        }
    }

    fn visible_vector_tile(
        target: TileId,
        actual: TileId,
        layers: HashMap<String, FeatureCollection>,
    ) -> VisibleTile {
        VisibleTile {
            target,
            actual,
            data: Some(TileData::Vector(VectorTileData::new(layers))),
            fade_opacity: 1.0,
        }
    }

    fn payload_with_index(
        tile: TileId,
        fingerprint: u64,
        tile_bounds: Option<GeoBBox>,
        features: Vec<TileQueryFeature>,
    ) -> TileQueryPayload {
        let spatial_index = TileFeatureSpatialIndex::build(&features, tile_bounds);
        TileQueryPayload {
            tile,
            fingerprint,
            tile_bounds,
            spatial_index,
            features,
        }
    }

    fn placed_symbol(
        layer_id: &str,
        tile: TileId,
        feature_id: &str,
        text: Option<&str>,
        icon: Option<&str>,
        visible: bool,
    ) -> PlacedSymbol {
        let anchor = GeoCoord::from_lat_lon(0.0, 0.0);
        let world = CameraProjection::WebMercator.project(&anchor);
        PlacedSymbol {
            id: format!("symbol-{feature_id}"),
            layer_id: Some(layer_id.to_owned()),
            source_id: Some("streamed".to_owned()),
            source_layer: Some("labels".to_owned()),
            source_tile: Some(tile),
            feature_id: feature_id.to_owned(),
            feature_index: 0,
            placement: SymbolPlacement::Point,
            anchor,
            world_anchor: [world.position.x, world.position.y, world.position.z],
            text: text.map(ToOwned::to_owned),
            icon_image: icon.map(ToOwned::to_owned),
            font_stack: "Test Sans".to_owned(),
            cross_tile_id: feature_id.to_owned(),
            rotation_rad: 0.0,
            collision_box: SymbolCollisionBox {
                min: [world.position.x - 1.0, world.position.y - 1.0],
                max: [world.position.x + 1.0, world.position.y + 1.0],
            },
            anchor_mode: SymbolAnchor::Center,
            writing_mode: SymbolWritingMode::Horizontal,
            offset_px: [0.0, 0.0],
            radial_offset: None,
            text_max_width: None,
            text_line_height: None,
            text_letter_spacing: None,
            icon_text_fit: SymbolIconTextFit::None,
            icon_text_fit_padding: [0.0, 0.0, 0.0, 0.0],
            size_px: 16.0,
            fill_color: [1.0, 1.0, 1.0, 1.0],
            halo_color: [0.0, 0.0, 0.0, 1.0],
            occluded_opacity: 0.0,
            opacity: 1.0,
            visible,
            glyph_quads: Vec::new(),
        }
    }

    #[test]
    fn resolve_streamed_refresh_builds_deduped_tile_payloads() {
        let tile_a = TileId::new(4, 8, 8);
        let tile_b = TileId::new(4, 9, 8);

        let mut layers_a = HashMap::new();
        layers_a.insert(
            "poi".to_owned(),
            FeatureCollection {
                features: vec![point_feature(GeoCoord::from_lat_lon(51.5, -0.12), "A")],
            },
        );
        let mut layers_b = HashMap::new();
        layers_b.insert(
            "poi".to_owned(),
            FeatureCollection {
                features: vec![point_feature(GeoCoord::from_lat_lon(51.5005, -0.11), "B")],
            },
        );

        let spec = StreamedVectorLayerRefreshSpec {
            runtime_id: LayerId::next(),
            layer_key: "poi-circles".to_owned(),
            source_id: "streamed".to_owned(),
            source_layer: Some("poi".to_owned()),
            filter: None,
            zoom: 4.0,
            visible_tiles: vec![
                visible_vector_tile(tile_a, tile_a, layers_a.clone()),
                visible_vector_tile(TileId::new(4, 10, 8), tile_a, layers_a),
                visible_vector_tile(tile_b, tile_b, layers_b),
            ],
            prev_payloads: HashMap::new(),
            prev_tile_input_fingerprints: HashMap::new(),
        };

        let results = resolve_streamed_vector_layer_refresh(vec![spec.clone()]);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].runtime_id, spec.runtime_id);
        assert_eq!(results[0].layer_key, "poi-circles");
        assert_eq!(results[0].tile_payloads.len(), 2);
        assert_eq!(
            results[0]
                .tile_payloads
                .iter()
                .map(|payload| payload.tile)
                .collect::<Vec<_>>(),
            vec![tile_a, tile_b]
        );
        let (features, provenance) = results[0].rebuild_feature_inputs();
        assert_eq!(features.features.len(), 2);
        assert_eq!(provenance.len(), 2);
        assert_eq!(
            provenance[0]
                .as_ref()
                .and_then(|entry| entry.source_layer.as_deref()),
            Some("poi")
        );
        assert_eq!(
            provenance[0].as_ref().and_then(|entry| entry.source_tile),
            Some(tile_a)
        );

        let fingerprint_again = resolve_streamed_vector_layer_refresh(vec![spec])[0].fingerprint;
        assert_eq!(results[0].fingerprint, fingerprint_again);
    }

    #[test]
    fn streamed_vector_payload_honors_feature_filter() {
        let tile = TileId::new(4, 8, 8);
        let mut keep = point_feature(GeoCoord::from_lat_lon(51.5, -0.12), "A");
        keep.properties
            .insert("kind".to_owned(), PropertyValue::String("cafe".to_owned()));
        let mut drop = point_feature(GeoCoord::from_lat_lon(51.5005, -0.11), "B");
        drop.properties.insert(
            "kind".to_owned(),
            PropertyValue::String("school".to_owned()),
        );
        let mut layers = HashMap::new();
        layers.insert(
            "poi".to_owned(),
            FeatureCollection {
                features: vec![keep, drop],
            },
        );

        let filter = BoolExpression::StrEq(
            crate::expression::StringExpression::StringifyProperty {
                key: "kind".to_owned(),
                fallback: String::new(),
            },
            crate::expression::StringExpression::Literal("cafe".to_owned()),
        );
        let payload = build_streamed_vector_layer_payload(
            "streamed",
            Some("poi"),
            Some(&filter),
            4.0,
            &[visible_vector_tile(tile, tile, layers)],
            HashMap::new(),
            &HashMap::new(),
        );

        assert_eq!(payload.tile_payloads.len(), 1);
        assert!(
            payload.tile_payloads[0].spatial_index.is_some(),
            "streamed payloads should prebuild shortlist index"
        );
        assert_eq!(payload.tile_payloads[0].features.len(), 1);
        assert_eq!(
            payload.tile_payloads[0].features[0].properties.get("kind"),
            Some(&PropertyValue::String("cafe".to_owned()))
        );
    }

    #[test]
    fn symbol_payload_lifecycle_collects_and_prunes_affected_tiles() {
        let tile_a = TileId::new(4, 8, 8);
        let tile_b = TileId::new(4, 9, 8);
        let placed = vec![
            placed_symbol(
                "poi-labels",
                tile_a,
                "a",
                Some("Alpha"),
                Some("marker-a"),
                true,
            ),
            placed_symbol(
                "poi-labels",
                tile_b,
                "b",
                Some("Beta"),
                Some("marker-b"),
                true,
            ),
            placed_symbol(
                "poi-labels",
                TileId::new(4, 10, 8),
                "c",
                Some("Hidden"),
                None,
                false,
            ),
        ];

        let view = VisiblePlacedSymbolView::new(&placed);
        let mut query_payloads = view.rebuild_query_payloads();
        let mut dependency_payloads = view.rebuild_dependency_payloads();

        assert_eq!(query_payloads.get("poi-labels").map(Vec::len), Some(2));
        let affected = collect_affected_symbol_payloads(&dependency_payloads, |deps| {
            deps.images.contains("marker-a")
        });
        assert_eq!(affected.len(), 1);
        assert!(affected.contains(&("poi-labels".to_owned(), Some(tile_a))));

        let remaining = prune_affected_symbol_payloads(
            &affected,
            &placed,
            &mut query_payloads,
            &mut dependency_payloads,
        );

        assert_eq!(remaining.len(), 2);
        assert!(remaining
            .iter()
            .all(|symbol| symbol.source_tile != Some(tile_a)));
        assert_eq!(query_payloads.get("poi-labels").map(Vec::len), Some(1));
        // Dependency payloads track all symbols (including hidden ones).
        // After pruning tile_a, tile_b and the hidden tile remain.
        assert_eq!(dependency_payloads.get("poi-labels").map(Vec::len), Some(2));
        assert!(dependency_payloads["poi-labels"]
            .iter()
            .any(|payload| payload.dependencies.images.contains("marker-b")));
    }

    #[test]
    fn streamed_payload_view_rebuilds_feature_inputs_and_tile_buckets() {
        let tile_a = TileId::new(4, 8, 8);
        let tile_b = TileId::new(4, 9, 8);
        let alpha_coord = GeoCoord::from_lat_lon(51.5, -0.12);
        let beta_coord = GeoCoord::from_lat_lon(51.5005, -0.11);
        let payloads = vec![
            payload_with_index(
                tile_a,
                1,
                Some(GeoBBox::from_geo_coords(&alpha_coord, &alpha_coord)),
                vec![TileQueryFeature {
                    feature_id: "a".to_owned(),
                    feature_index: 0,
                    geometry: Geometry::Point(Point { coord: alpha_coord }),
                    bbox: Some(GeoBBox::from_geo_coords(&alpha_coord, &alpha_coord)),
                    properties: HashMap::from([(
                        "name".to_owned(),
                        PropertyValue::String("Alpha".to_owned()),
                    )]),
                    provenance: Some(FeatureProvenance {
                        source_layer: Some("poi".to_owned()),
                        source_tile: Some(tile_a),
                    }),
                }],
            ),
            payload_with_index(
                tile_b,
                2,
                Some(GeoBBox::from_geo_coords(&beta_coord, &beta_coord)),
                vec![TileQueryFeature {
                    feature_id: "b".to_owned(),
                    feature_index: 1,
                    geometry: Geometry::Point(Point { coord: beta_coord }),
                    bbox: Some(GeoBBox::from_geo_coords(&beta_coord, &beta_coord)),
                    properties: HashMap::from([(
                        "name".to_owned(),
                        PropertyValue::String("Beta".to_owned()),
                    )]),
                    provenance: Some(FeatureProvenance {
                        source_layer: Some("poi".to_owned()),
                        source_tile: Some(tile_b),
                    }),
                }],
            ),
        ];

        let view = StreamedPayloadView::new(&payloads);
        assert!(!view.is_empty());
        let entries = view.iter().collect::<Vec<_>>();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].source_layer(None), Some("poi"));
        assert_eq!(entries[0].source_tile(), Some(tile_a));

        let (features, provenance) = view.rebuild_feature_inputs();
        assert_eq!(features.features.len(), 2);
        assert_eq!(provenance.len(), 2);
        assert_eq!(
            features.features[0].properties.get("name"),
            Some(&PropertyValue::String("Alpha".to_owned()))
        );

        let (tile_features, tile_provenance, tile_fingerprints) =
            view.rebuild_tile_buckets_for_tiles(None);
        assert_eq!(tile_features.len(), 2);
        assert_eq!(tile_fingerprints.len(), 2);
        assert_eq!(tile_features[&tile_a].features.len(), 1);
        assert_eq!(tile_features[&tile_b].features.len(), 1);
        assert_eq!(
            tile_provenance[&tile_a][0]
                .as_ref()
                .and_then(|entry| entry.source_tile),
            Some(tile_a)
        );
    }

    #[test]
    fn streamed_payload_view_shortlists_features_by_bounds() {
        let tile_a = TileId::new(4, 8, 8);
        let tile_b = TileId::new(4, 9, 8);
        let alpha_coord = GeoCoord::from_lat_lon(51.5, -0.12);
        let beta_coord = GeoCoord::from_lat_lon(40.0, 120.0);
        let payloads = vec![
            payload_with_index(
                tile_a,
                1,
                Some(GeoBBox::from_geo_coords(&alpha_coord, &alpha_coord)),
                vec![TileQueryFeature {
                    feature_id: "a".to_owned(),
                    feature_index: 0,
                    geometry: Geometry::Point(Point { coord: alpha_coord }),
                    bbox: Some(GeoBBox::from_geo_coords(&alpha_coord, &alpha_coord)),
                    properties: HashMap::new(),
                    provenance: Some(FeatureProvenance {
                        source_layer: Some("poi".to_owned()),
                        source_tile: Some(tile_a),
                    }),
                }],
            ),
            payload_with_index(
                tile_b,
                2,
                Some(GeoBBox::from_geo_coords(&beta_coord, &beta_coord)),
                vec![TileQueryFeature {
                    feature_id: "b".to_owned(),
                    feature_index: 0,
                    geometry: Geometry::Point(Point { coord: beta_coord }),
                    bbox: Some(GeoBBox::from_geo_coords(&beta_coord, &beta_coord)),
                    properties: HashMap::new(),
                    provenance: Some(FeatureProvenance {
                        source_layer: Some("poi".to_owned()),
                        source_tile: Some(tile_b),
                    }),
                }],
            ),
        ];
        let view = StreamedPayloadView::new(&payloads);
        let query_bbox = GeoBBox::from_geo_coords(
            &GeoCoord::from_lat_lon(51.49, -0.13),
            &GeoCoord::from_lat_lon(51.51, -0.11),
        );
        let candidates = view.candidate_features_in_bbox(&query_bbox);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].feature.feature_id, "a");
    }

    #[test]
    fn streamed_payload_shortlist_deduplicates_features_across_overlapping_cells() {
        let tile = TileId::new(4, 8, 8);
        let tile_bounds = GeoBBox::from_geo_coords(
            &GeoCoord::from_lat_lon(51.49, -0.13),
            &GeoCoord::from_lat_lon(51.51, -0.11),
        );
        let payloads = vec![payload_with_index(
            tile,
            1,
            Some(tile_bounds),
            vec![
                TileQueryFeature {
                    feature_id: "wide".to_owned(),
                    feature_index: 0,
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(51.5, -0.12),
                    }),
                    // Span almost the whole tile so the index inserts this
                    // feature into many grid cells; shortlist must still
                    // return it once.
                    bbox: Some(tile_bounds),
                    properties: HashMap::new(),
                    provenance: None,
                },
                TileQueryFeature {
                    feature_id: "spill".to_owned(),
                    feature_index: 1,
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(51.5, -0.121),
                    }),
                    // Force spill bucket participation to prove spill
                    // candidates remain deduplicated with indexed matches.
                    bbox: None,
                    properties: HashMap::new(),
                    provenance: None,
                },
            ],
        )];
        let view = StreamedPayloadView::new(&payloads);
        let candidates = view.candidate_features_in_bbox(&tile_bounds);
        assert_eq!(candidates.len(), 2);
        let ids: HashSet<&str> = candidates
            .iter()
            .map(|entry| entry.feature.feature_id.as_str())
            .collect();
        assert_eq!(ids.len(), 2);
        assert!(ids.contains("wide"));
        assert!(ids.contains("spill"));
    }

    #[test]
    fn visible_placed_symbol_view_rebuilds_query_and_dependency_payloads() {
        let tile_a = TileId::new(4, 8, 8);
        let tile_b = TileId::new(4, 9, 8);
        let placed = vec![
            placed_symbol(
                "poi-labels",
                tile_a,
                "a",
                Some("Alpha"),
                Some("marker-a"),
                true,
            ),
            placed_symbol("poi-labels", tile_b, "b", Some("Beta"), None, true),
            placed_symbol(
                "poi-labels",
                TileId::new(4, 10, 8),
                "c",
                Some("Hidden"),
                Some("marker-c"),
                false,
            ),
        ];

        let view = VisiblePlacedSymbolView::new(&placed);
        let visible = view.iter().collect::<Vec<_>>();
        assert_eq!(visible.len(), 2);
        assert_eq!(visible[0].layer_id(), Some("poi-labels"));
        assert_eq!(visible[0].source_tile(), Some(tile_a));

        let query_payloads = view.rebuild_query_payloads();
        assert_eq!(query_payloads.get("poi-labels").map(Vec::len), Some(2));

        let dependency_payloads = view.rebuild_dependency_payloads();
        // Dependency payloads include all placed symbols (visible or not)
        // because asset invalidation must track dependencies from symbols
        // that are fading in or temporarily hidden.
        assert_eq!(dependency_payloads.get("poi-labels").map(Vec::len), Some(3));
        assert!(dependency_payloads["poi-labels"]
            .iter()
            .any(|payload| payload.tile == Some(tile_a)
                && payload.dependencies.images.contains("marker-a")));
        assert!(dependency_payloads["poi-labels"]
            .iter()
            .any(|payload| payload.tile == Some(tile_b)
                && payload
                    .dependencies
                    .glyphs
                    .iter()
                    .any(|glyph| glyph.codepoint == 'B')));
    }
}
