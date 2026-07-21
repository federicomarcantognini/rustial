use crate::expression::BoolExpression;
use crate::geometry::{Feature, FeatureCollection, Geometry, PropertyValue};
use crate::layer::LayerId;
use crate::layers::FeatureProvenance;
use crate::query::intrinsic_feature_id;
use crate::style::{feature_matches_filter, StyleEvalContext};
use crate::symbols::{PlacedSymbol, SymbolAssetDependencies};
use crate::tile_manager::VisibleTile;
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
            .and_then(crate::tile_source::TileData::as_vector)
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
            .and_then(crate::tile_source::TileData::as_vector)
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
                    let feature_id = streamed_feature_id(feature, visible.actual, local_index);
                    let feature_provenance = FeatureProvenance {
                        source_layer: Some(source_layer_name.to_owned()),
                        source_tile: Some(visible.actual),
                    };
                    tile_features.push(TileQueryFeature {
                        feature_id,
                        feature_index: local_index,
                        geometry: feature.geometry.clone(),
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
                        let feature_id = streamed_feature_id(feature, visible.actual, local_index);
                        let feature_provenance = FeatureProvenance {
                            source_layer: Some(name.to_owned()),
                            source_tile: Some(visible.actual),
                        };
                        tile_features.push(TileQueryFeature {
                            feature_id,
                            feature_index: local_index,
                            geometry: feature.geometry.clone(),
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
            tile_payloads.push(TileQueryPayload {
                tile: visible.actual,
                fingerprint: tile_fingerprint,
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
/// Features that carry an intrinsic `id`/`feature_id` property keep it. For
/// features without one, a bare per-tile index would collide across tiles
/// (every tile starts at `0`), so the id is qualified with the owning tile —
/// `"{zoom}/{x}/{y}:{local_index}"` — keeping it globally unique and stable for
/// the tile-reuse cache and feature-state lookups.
fn streamed_feature_id(feature: &Feature, tile: TileId, local_index: usize) -> String {
    intrinsic_feature_id(feature).unwrap_or_else(|| format!("{tile}:{local_index}"))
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
    pub(crate) properties: HashMap<String, PropertyValue>,
    pub(crate) provenance: Option<FeatureProvenance>,
}

#[derive(Debug, Clone)]
pub(crate) struct TileQueryPayload {
    pub(crate) tile: TileId,
    pub(crate) fingerprint: u64,
    pub(crate) features: Vec<TileQueryFeature>,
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
    use crate::camera_projection::CameraProjection;
    use crate::geometry::{Feature, Geometry, Point};
    use crate::symbols::{
        SymbolAnchor, SymbolCollisionBox, SymbolIconTextFit, SymbolPlacement, SymbolWritingMode,
    };
    use crate::tile_source::{TileData, VectorTileData};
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
        let payloads = vec![
            TileQueryPayload {
                tile: tile_a,
                fingerprint: 1,
                features: vec![TileQueryFeature {
                    feature_id: "a".to_owned(),
                    feature_index: 0,
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(51.5, -0.12),
                    }),
                    properties: HashMap::from([(
                        "name".to_owned(),
                        PropertyValue::String("Alpha".to_owned()),
                    )]),
                    provenance: Some(FeatureProvenance {
                        source_layer: Some("poi".to_owned()),
                        source_tile: Some(tile_a),
                    }),
                }],
            },
            TileQueryPayload {
                tile: tile_b,
                fingerprint: 2,
                features: vec![TileQueryFeature {
                    feature_id: "b".to_owned(),
                    feature_index: 1,
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(51.5005, -0.11),
                    }),
                    properties: HashMap::from([(
                        "name".to_owned(),
                        PropertyValue::String("Beta".to_owned()),
                    )]),
                    provenance: Some(FeatureProvenance {
                        source_layer: Some("poi".to_owned()),
                        source_tile: Some(tile_b),
                    }),
                }],
            },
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
