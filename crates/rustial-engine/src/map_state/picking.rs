use super::*;

impl MapState {
    /// Execute a pick operation against the current map state.
    pub fn pick(&self, query: PickQuery, options: PickOptions) -> PickResult {
        let (query_coord, _ray) = self.resolve_pick_query(&query);
        let mut result = PickResult {
            hits: Vec::new(),
            query_coord,
            projection: Some(self.camera.projection()),
        };
        if options.include_terrain_surface {
            if let Some(coord) = &query_coord {
                let elevation = self.terrain.elevation_at(coord);
                result
                    .hits
                    .push(PickHit::terrain_surface(*coord, elevation));
            }
        }
        if let Some(coord) = &query_coord {
            let tolerance_meters = if options.tolerance_meters > 0.0 {
                options.tolerance_meters
            } else {
                self.camera.meters_per_pixel() * 8.0
            };
            self.pick_features_at_geo(coord, &options, tolerance_meters, &mut result.hits);
        }
        result.hits.sort_by(|a, b| {
            b.layer_priority
                .cmp(&a.layer_priority)
                .then_with(|| a.distance_meters.total_cmp(&b.distance_meters))
        });
        if options.limit > 0 && result.hits.len() > options.limit {
            result.hits.truncate(options.limit);
        }
        result
    }

    /// Pick using logical screen-space coordinates relative to the viewport.
    ///
    /// This is a convenience wrapper around [`Self::pick`] for the common
    /// cursor-driven interaction path used by hover and click handling.
    #[inline]
    pub fn pick_at_screen(&self, x: f64, y: f64, options: PickOptions) -> PickResult {
        self.pick(PickQuery::screen(x, y), options)
    }

    /// Pick using a geographic coordinate.
    ///
    /// This is a convenience wrapper around [`Self::pick`] for workflows that
    /// already resolved the target point in geospatial coordinates.
    #[inline]
    pub fn pick_at_geo(&self, coord: GeoCoord, options: PickOptions) -> PickResult {
        self.pick(PickQuery::geo(coord), options)
    }

    /// Pick along a world-space ray in the active scene projection.
    ///
    /// This is a convenience wrapper around [`Self::pick`] for renderers or
    /// host integrations that already computed a world-space interaction ray.
    #[inline]
    pub fn pick_along_ray(
        &self,
        origin: glam::DVec3,
        direction: glam::DVec3,
        options: PickOptions,
    ) -> PickResult {
        self.pick(PickQuery::ray(origin, direction), options)
    }

    /// Query rendered vector features near the given query position.
    pub fn query_rendered_features(
        &self,
        query: PickQuery,
        options: QueryOptions,
    ) -> Vec<QueriedFeature> {
        let (query_coord, _ray) = self.resolve_pick_query(&query);
        let Some(coord) = query_coord else {
            return Vec::new();
        };

        let tolerance_meters = if options.tolerance_meters > 0.0 {
            options.tolerance_meters
        } else {
            self.camera.meters_per_pixel() * 8.0
        };

        self.query_vector_features_at_geo(&coord, &options, tolerance_meters)
    }

    /// Query rendered features at a logical screen-space coordinate.
    ///
    /// This is the convenience wrapper for cursor-driven workflows that already
    /// operate in viewport pixel coordinates.
    #[inline]
    pub fn query_rendered_features_at_screen(
        &self,
        x: f64,
        y: f64,
        options: QueryOptions,
    ) -> Vec<QueriedFeature> {
        self.query_rendered_features(PickQuery::screen(x, y), options)
    }

    /// Query rendered features at a geographic coordinate.
    ///
    /// This is the convenience wrapper for callers that already resolved the
    /// interaction point in geospatial coordinates.
    #[inline]
    pub fn query_rendered_features_at_geo(
        &self,
        coord: GeoCoord,
        options: QueryOptions,
    ) -> Vec<QueriedFeature> {
        self.query_rendered_features(PickQuery::geo(coord), options)
    }

    /// Query rendered features along a world-space ray.
    ///
    /// This is the convenience wrapper for renderer integrations that already
    /// computed a world-space interaction ray and want the standard rendered
    /// feature query behavior.
    #[inline]
    pub fn query_rendered_features_along_ray(
        &self,
        origin: glam::DVec3,
        direction: glam::DVec3,
        options: QueryOptions,
    ) -> Vec<QueriedFeature> {
        self.query_rendered_features(PickQuery::ray(origin, direction), options)
    }

    /// Query rendered vector features whose geometry intersects a screen-space
    /// rectangle defined by two corner points.
    ///
    /// The two corners are resolved to geographic coordinates via the current
    /// camera projection and then all visible features whose geometry overlaps
    /// the resulting bounding box are returned.
    ///
    /// This is the Rustial equivalent of the Mapbox / MapLibre
    /// `queryRenderedFeatures([sw, ne])` overload that accepts a bounding box
    /// instead of a single point.
    ///
    /// # Arguments
    ///
    /// - `x1`, `y1` -- first corner in logical viewport pixels.
    /// - `x2`, `y2` -- second corner in logical viewport pixels.
    /// - `options` -- layer/source filtering and tolerance controls.
    ///
    /// # Sorting
    ///
    /// Results are sorted by layer-stack order (top-most layer first) and
    /// de-duplicated so the same feature is not returned twice from
    /// overlapping streamed tiles.
    pub fn query_rendered_features_in_box(
        &self,
        x1: f64,
        y1: f64,
        x2: f64,
        y2: f64,
        options: QueryOptions,
    ) -> Vec<QueriedFeature> {
        // Resolve both screen corners to geo coordinates.
        let geo1 = self.camera.screen_to_geo(x1, y1);
        let geo2 = self.camera.screen_to_geo(x2, y2);
        let (Some(a), Some(b)) = (geo1, geo2) else {
            return Vec::new();
        };
        let lon_span_hint = self
            .camera
            .screen_to_world_on_ground(x1, y1)
            .zip(self.camera.screen_to_world_on_ground(x2, y2))
            .map(|(wa, wb)| {
                // Use world-space X span to preserve the viewport's intended
                // longitude sweep at low zoom, where wrapped geo endpoints
                // alone can collapse a wide box into its complement.
                ((wb.position.x - wa.position.x) / rustial_math::EARTH_RADIUS_M).to_degrees()
            });
        self.query_vector_features_in_bbox(&a, &b, lon_span_hint, &options)
    }

    /// Query currently loaded features for a style source.
    pub fn query_source_features(
        &self,
        source_id: &str,
        source_layer: Option<&str>,
    ) -> Vec<QueriedFeature> {
        use crate::layer::LayerKind;
        use crate::layers::VectorLayer;

        let mut out = Vec::new();
        let mut seen = HashSet::new();

        for layer in self.layers.iter() {
            // Source queries describe loaded source data. Layer visibility
            // affects rendered queries, but must not hide source features.
            if layer.kind() != LayerKind::Vector {
                continue;
            }

            let Some(vector_layer) = layer.as_any().downcast_ref::<VectorLayer>() else {
                continue;
            };

            let layer_source_id = vector_layer
                .query_source_id
                .as_deref()
                .unwrap_or(layer.name());
            if layer_source_id != source_id {
                continue;
            }

            let layer_id = vector_layer
                .query_layer_id
                .as_deref()
                .unwrap_or(layer.name());

            let streamed_payloads = self.streamed_payload_view_for(layer_id);
            if !streamed_payloads.is_empty() {
                for entry in streamed_payloads.iter() {
                    let feature_source_layer =
                        entry.source_layer(vector_layer.query_source_layer.as_deref());
                    if let Some(requested_source_layer) = source_layer {
                        if feature_source_layer != Some(requested_source_layer) {
                            continue;
                        }
                    }

                    let seen_key = (
                        feature_source_layer.map(str::to_owned),
                        entry.feature.feature_id.clone(),
                    );
                    if !seen.insert(seen_key) {
                        continue;
                    }

                    out.push(QueriedFeature {
                        layer_id: None,
                        source_id: Some(source_id.to_owned()),
                        source_layer: feature_source_layer.map(str::to_owned),
                        source_tile: entry.source_tile(),
                        feature_id: entry.feature.feature_id.clone(),
                        feature_index: entry.feature.feature_index,
                        geometry: entry.feature.geometry.clone(),
                        properties: entry.feature.properties.clone(),
                        state: self
                            .feature_state
                            .get(&FeatureStateId::new(source_id, &entry.feature.feature_id))
                            .cloned()
                            .unwrap_or_default(),
                        distance_meters: 0.0,
                        from_symbol: false,
                    });
                }
                continue;
            }

            for (idx, feature) in vector_layer.features.features.iter().enumerate() {
                let provenance = vector_layer
                    .feature_provenance
                    .get(idx)
                    .and_then(|entry| entry.as_ref());
                let feature_source_layer = provenance
                    .and_then(|entry| entry.source_layer.as_deref())
                    .or(vector_layer.query_source_layer.as_deref());
                if let Some(requested_source_layer) = source_layer {
                    if feature_source_layer != Some(requested_source_layer) {
                        continue;
                    }
                }

                let feature_id = feature_id_for_feature(feature, idx);
                let seen_key = (feature_source_layer.map(str::to_owned), feature_id.clone());
                if !seen.insert(seen_key) {
                    continue;
                }

                out.push(QueriedFeature {
                    layer_id: None,
                    source_id: Some(source_id.to_owned()),
                    source_layer: feature_source_layer.map(str::to_owned),
                    source_tile: provenance.and_then(|entry| entry.source_tile),
                    feature_id: feature_id.clone(),
                    feature_index: idx,
                    geometry: feature.geometry.clone(),
                    properties: feature.properties.clone(),
                    state: self
                        .feature_state
                        .get(&FeatureStateId::new(source_id, &feature_id))
                        .cloned()
                        .unwrap_or_default(),
                    distance_meters: 0.0,
                    from_symbol: false,
                });
            }
        }

        out
    }

    /// Resolve a PickQuery into a geographic coordinate and optional ray.
    fn resolve_pick_query(
        &self,
        query: &PickQuery,
    ) -> (Option<GeoCoord>, Option<(glam::DVec3, glam::DVec3)>) {
        match query {
            PickQuery::Screen { x, y } => {
                let coord = self.screen_to_geo(*x, *y);
                let ray = Some(self.camera.screen_to_ray(*x, *y));
                (coord, ray)
            }
            PickQuery::Geo { coord } => (Some(*coord), None),
            PickQuery::Ray { origin, direction } => {
                let coord = self.ray_to_geo(*origin, *direction);
                (coord, Some((*origin, *direction)))
            }
        }
    }

    fn query_vector_features_at_geo(
        &self,
        coord: &GeoCoord,
        options: &QueryOptions,
        tolerance_meters: f64,
    ) -> Vec<QueriedFeature> {
        use crate::layer::LayerKind;
        use crate::layers::VectorLayer;

        let filter_layers: Option<HashSet<&str>> = if options.layers.is_empty() {
            None
        } else {
            Some(options.layers.iter().map(String::as_str).collect())
        };
        let filter_sources: Option<HashSet<&str>> = if options.sources.is_empty() {
            None
        } else {
            Some(options.sources.iter().map(String::as_str).collect())
        };

        let mut out = Vec::new();
        let mut seen_streamed = HashSet::new();

        for layer in self.layers.iter() {
            if !layer.visible() || layer.kind() != LayerKind::Vector {
                continue;
            }

            let layer_name = layer.name();
            let Some(vector_layer) = layer.as_any().downcast_ref::<VectorLayer>() else {
                continue;
            };

            let query_layer_id = vector_layer.query_layer_id.as_deref().unwrap_or(layer_name);
            if let Some(ref filtered_layers) = filter_layers {
                if !filtered_layers.contains(query_layer_id)
                    && !filtered_layers.contains(layer_name)
                {
                    continue;
                }
            }

            let source_id = vector_layer
                .query_source_id
                .as_deref()
                .unwrap_or(layer_name);
            if let Some(ref filtered_sources) = filter_sources {
                if !filtered_sources.contains(source_id) {
                    continue;
                }
            }

            if options.include_symbols
                && vector_layer.style().render_mode == crate::layers::VectorRenderMode::Symbol
            {
                if let Some(symbol_payloads) =
                    self.streamed_symbol_query_payloads.get(query_layer_id)
                {
                    let mut seen_symbols = HashSet::new();
                    for payload in symbol_payloads {
                        for symbol in &payload.symbols {
                            if let Some(distance_meters) =
                                symbol_hit_distance_at_geo(symbol, coord, self.camera.projection())
                            {
                                let seen_key = (
                                    source_id.to_owned(),
                                    symbol.source_layer.clone(),
                                    symbol.feature_id.clone(),
                                );
                                if !seen_symbols.insert(seen_key) {
                                    continue;
                                }

                                out.push(QueriedFeature {
                                    layer_id: Some(query_layer_id.to_owned()),
                                    source_id: Some(source_id.to_owned()),
                                    source_layer: symbol
                                        .source_layer
                                        .clone()
                                        .or_else(|| vector_layer.query_source_layer.clone()),
                                    source_tile: payload.tile.or(symbol.source_tile),
                                    feature_id: symbol.feature_id.clone(),
                                    feature_index: symbol.feature_index,
                                    geometry: crate::geometry::Geometry::Point(
                                        crate::geometry::Point {
                                            coord: symbol.anchor,
                                        },
                                    ),
                                    properties: HashMap::new(),
                                    state: self
                                        .feature_state
                                        .get(&FeatureStateId::new(source_id, &symbol.feature_id))
                                        .cloned()
                                        .unwrap_or_default(),
                                    distance_meters,
                                    from_symbol: true,
                                });
                            }
                        }
                    }
                    continue;
                }
            }

            if !options.include_symbols
                && vector_layer.style().render_mode == crate::layers::VectorRenderMode::Symbol
            {
                continue;
            }

            let candidate_bounds =
                rustial_math::GeoBounds::from_center_radius(*coord, tolerance_meters);
            let candidate_bbox = crate::interaction::query::GeoBBox::from_geo_coords(
                &candidate_bounds.sw(),
                &candidate_bounds.ne(),
            );
            let streamed_payloads = self.streamed_payload_view_for(query_layer_id);
            if !streamed_payloads.is_empty() {
                // Streamed payloads keep per-tile and per-feature broad-phase
                // bounds so point queries can avoid scanning every retained
                // streamed feature before exact distance checks.
                for entry in streamed_payloads.candidate_features_in_bbox(&candidate_bbox) {
                    let feature_source_layer = entry
                        .source_layer(vector_layer.query_source_layer.as_deref())
                        .map(str::to_owned);
                    if let Some(distance_meters) =
                        geometry_hit_distance(&entry.feature.geometry, coord, tolerance_meters)
                    {
                        let seen_key = (
                            source_id.to_owned(),
                            feature_source_layer.clone(),
                            entry.feature.feature_id.clone(),
                        );
                        if !seen_streamed.insert(seen_key) {
                            continue;
                        }

                        out.push(QueriedFeature {
                            layer_id: Some(query_layer_id.to_owned()),
                            source_id: Some(source_id.to_owned()),
                            source_layer: feature_source_layer,
                            source_tile: entry.source_tile(),
                            feature_id: entry.feature.feature_id.clone(),
                            feature_index: entry.feature.feature_index,
                            geometry: entry.feature.geometry.clone(),
                            properties: entry.feature.properties.clone(),
                            state: self
                                .feature_state
                                .get(&FeatureStateId::new(source_id, &entry.feature.feature_id))
                                .cloned()
                                .unwrap_or_default(),
                            distance_meters,
                            from_symbol: false,
                        });
                    }
                }
                continue;
            }

            for idx in vector_layer.feature_candidates(candidate_bounds) {
                let feature = &vector_layer.features.features[idx];
                if let Some(distance_meters) =
                    geometry_hit_distance(&feature.geometry, coord, tolerance_meters)
                {
                    let feature_id = feature_id_for_feature(feature, idx);
                    let provenance = vector_layer
                        .feature_provenance
                        .get(idx)
                        .and_then(|entry| entry.as_ref());
                    out.push(QueriedFeature {
                        layer_id: Some(query_layer_id.to_owned()),
                        source_id: Some(source_id.to_owned()),
                        source_layer: provenance
                            .and_then(|entry| entry.source_layer.clone())
                            .or_else(|| vector_layer.query_source_layer.clone()),
                        source_tile: provenance.and_then(|entry| entry.source_tile),
                        feature_id: feature_id.clone(),
                        feature_index: idx,
                        geometry: feature.geometry.clone(),
                        properties: feature.properties.clone(),
                        state: self
                            .feature_state
                            .get(&FeatureStateId::new(source_id, &feature_id))
                            .cloned()
                            .unwrap_or_default(),
                        distance_meters,
                        from_symbol: false,
                    });
                }
            }
        }

        out.sort_by(|a, b| a.distance_meters.total_cmp(&b.distance_meters));
        out
    }

    /// Internal: query features whose geometry intersects a geographic
    /// bounding box. This is the workhorse behind
    /// [`query_rendered_features_in_box`](Self::query_rendered_features_in_box).
    fn query_vector_features_in_bbox(
        &self,
        a: &GeoCoord,
        b: &GeoCoord,
        lon_span_hint_degrees: Option<f64>,
        options: &QueryOptions,
    ) -> Vec<QueriedFeature> {
        use crate::interaction::query::{geometry_intersects_bbox, GeoBBox};
        use crate::layer::LayerKind;
        use crate::layers::VectorLayer;

        let bbox = GeoBBox::from_geo_coords_with_lon_span_hint(a, b, lon_span_hint_degrees);

        let filter_layers: Option<HashSet<&str>> = if options.layers.is_empty() {
            None
        } else {
            Some(options.layers.iter().map(String::as_str).collect())
        };
        let filter_sources: Option<HashSet<&str>> = if options.sources.is_empty() {
            None
        } else {
            Some(options.sources.iter().map(String::as_str).collect())
        };

        let mut out = Vec::new();
        let mut seen_streamed = HashSet::new();

        for layer in self.layers.iter() {
            if !layer.visible() || layer.kind() != LayerKind::Vector {
                continue;
            }

            let layer_name = layer.name();
            let Some(vector_layer) = layer.as_any().downcast_ref::<VectorLayer>() else {
                continue;
            };

            let query_layer_id = vector_layer.query_layer_id.as_deref().unwrap_or(layer_name);
            if let Some(ref filtered_layers) = filter_layers {
                if !filtered_layers.contains(query_layer_id)
                    && !filtered_layers.contains(layer_name)
                {
                    continue;
                }
            }

            let source_id = vector_layer
                .query_source_id
                .as_deref()
                .unwrap_or(layer_name);
            if let Some(ref filtered_sources) = filter_sources {
                if !filtered_sources.contains(source_id) {
                    continue;
                }
            }

            // Symbol layers participate only when include_symbols is set.
            if !options.include_symbols
                && vector_layer.style().render_mode == crate::layers::VectorRenderMode::Symbol
            {
                continue;
            }

            // Streamed vector payloads.
            let streamed_payloads = self.streamed_payload_view_for(query_layer_id);
            if !streamed_payloads.is_empty() {
                // Streamed payload bounds provide a cheap shortlist before
                // running exact geometry-vs-box predicates.
                for entry in streamed_payloads.candidate_features_in_bbox(&bbox) {
                    if geometry_intersects_bbox(&entry.feature.geometry, &bbox) {
                        let feature_source_layer = entry
                            .source_layer(vector_layer.query_source_layer.as_deref())
                            .map(str::to_owned);
                        let seen_key = (
                            source_id.to_owned(),
                            feature_source_layer.clone(),
                            entry.feature.feature_id.clone(),
                        );
                        if !seen_streamed.insert(seen_key) {
                            continue;
                        }

                        out.push(QueriedFeature {
                            layer_id: Some(query_layer_id.to_owned()),
                            source_id: Some(source_id.to_owned()),
                            source_layer: feature_source_layer,
                            source_tile: entry.source_tile(),
                            feature_id: entry.feature.feature_id.clone(),
                            feature_index: entry.feature.feature_index,
                            geometry: entry.feature.geometry.clone(),
                            properties: entry.feature.properties.clone(),
                            state: self
                                .feature_state
                                .get(&FeatureStateId::new(source_id, &entry.feature.feature_id))
                                .cloned()
                                .unwrap_or_default(),
                            distance_meters: 0.0,
                            from_symbol: false,
                        });
                    }
                }
                continue;
            }

            // Local features on the runtime layer.
            let (west, east) = if bbox.crosses_antimeridian {
                (bbox.max_lon, bbox.min_lon)
            } else {
                (bbox.min_lon, bbox.max_lon)
            };
            let candidate_bounds =
                rustial_math::GeoBounds::from_coords(west, bbox.min_lat, east, bbox.max_lat);
            for idx in vector_layer.feature_candidates(candidate_bounds) {
                let feature = &vector_layer.features.features[idx];
                if geometry_intersects_bbox(&feature.geometry, &bbox) {
                    let feature_id = feature_id_for_feature(feature, idx);
                    let provenance = vector_layer
                        .feature_provenance
                        .get(idx)
                        .and_then(|entry| entry.as_ref());
                    out.push(QueriedFeature {
                        layer_id: Some(query_layer_id.to_owned()),
                        source_id: Some(source_id.to_owned()),
                        source_layer: provenance
                            .and_then(|entry| entry.source_layer.clone())
                            .or_else(|| vector_layer.query_source_layer.clone()),
                        source_tile: provenance.and_then(|entry| entry.source_tile),
                        feature_id: feature_id.clone(),
                        feature_index: idx,
                        geometry: feature.geometry.clone(),
                        properties: feature.properties.clone(),
                        state: self
                            .feature_state
                            .get(&FeatureStateId::new(source_id, &feature_id))
                            .cloned()
                            .unwrap_or_default(),
                        distance_meters: 0.0,
                        from_symbol: false,
                    });
                }
            }
        }

        out
    }

    /// Look up a vector feature inside the layer stack by layer id and feature index.
    /// Pick features at a geographic coordinate across all visible layers.
    fn pick_features_at_geo(
        &self,
        coord: &GeoCoord,
        options: &PickOptions,
        tolerance_meters: f64,
        hits: &mut Vec<PickHit>,
    ) {
        use crate::layer::LayerKind;
        use crate::layers::{ModelLayer, PickGeometryLayer, VectorLayer};

        let filter_layers: Option<HashSet<&str>> = if options.layers.is_empty() {
            None
        } else {
            Some(options.layers.iter().map(String::as_str).collect())
        };
        let filter_sources: Option<HashSet<&str>> = if options.sources.is_empty() {
            None
        } else {
            Some(options.sources.iter().map(String::as_str).collect())
        };

        let mut priority: usize = 0;

        for layer in self.layers.iter() {
            if !layer.visible() {
                continue;
            }

            let layer_name = layer.name().to_owned();

            match layer.kind() {
                LayerKind::Model => {
                    if !pick_layer_matches(filter_layers.as_ref(), &layer_name, None) {
                        continue;
                    }
                    if let Some(model_layer) = layer.as_any().downcast_ref::<ModelLayer>() {
                        for placement in &model_layer.placements {
                            if let Some(dist) =
                                model_hit_distance(placement, coord, tolerance_meters)
                            {
                                hits.push(PickHit {
                                    category: HitCategory::Model,
                                    provenance: HitProvenance::GeometricApproximation,
                                    layer_id: Some(layer_name.clone()),
                                    source_id: None,
                                    source_layer: None,
                                    source_tile: None,
                                    feature_id: None,
                                    feature_index: None,
                                    geometry: None,
                                    properties: Default::default(),
                                    state: Default::default(),
                                    distance_meters: dist,
                                    hit_coord: Some(placement.position),
                                    layer_priority: priority as u32,
                                    from_symbol: false,
                                });
                            }
                        }
                    }
                }
                LayerKind::PickGeometry => {
                    if !pick_layer_matches(filter_layers.as_ref(), &layer_name, None) {
                        continue;
                    }
                    if let Some(pick_layer) = layer.as_any().downcast_ref::<PickGeometryLayer>() {
                        let source_id =
                            pick_layer.query_source_id.as_deref().unwrap_or(&layer_name);

                        if let Some(ref fs) = filter_sources {
                            if !fs.contains(source_id) {
                                continue;
                            }
                        }

                        for (idx, feature) in pick_layer.features.features.iter().enumerate() {
                            if let Some(dist) =
                                geometry_hit_distance(&feature.geometry, coord, tolerance_meters)
                            {
                                let fid = feature_id_for_feature(feature, idx);
                                let state = self
                                    .feature_state
                                    .get(&FeatureStateId::new(source_id, &fid))
                                    .cloned()
                                    .unwrap_or_default();

                                hits.push(PickHit {
                                    category: HitCategory::Feature,
                                    provenance: HitProvenance::GeometricApproximation,
                                    layer_id: Some(layer_name.clone()),
                                    source_id: Some(source_id.to_owned()),
                                    source_layer: pick_layer.query_source_layer.clone(),
                                    source_tile: None,
                                    feature_id: Some(fid),
                                    feature_index: Some(idx),
                                    geometry: Some(feature.geometry.clone()),
                                    properties: feature.properties.clone(),
                                    state,
                                    distance_meters: dist,
                                    hit_coord: Some(*coord),
                                    layer_priority: priority as u32,
                                    from_symbol: false,
                                });
                            }
                        }
                    }
                }
                LayerKind::Vector => {
                    if let Some(vector_layer) = layer.as_any().downcast_ref::<VectorLayer>() {
                        let source_id = vector_layer
                            .query_source_id
                            .as_deref()
                            .unwrap_or(&layer_name);

                        if let Some(ref fs) = filter_sources {
                            if !fs.contains(source_id) {
                                continue;
                            }
                        }

                        let category =
                            vector_render_mode_to_hit_category(&vector_layer.style().render_mode);

                        let layer_id = vector_layer
                            .query_layer_id
                            .as_deref()
                            .unwrap_or(&layer_name);

                        if !pick_layer_matches(filter_layers.as_ref(), &layer_name, Some(layer_id))
                        {
                            continue;
                        }

                        if options.include_symbols
                            && vector_layer.style().render_mode
                                == crate::layers::VectorRenderMode::Symbol
                        {
                            let symbol_payloads = self.streamed_symbol_query_payloads_for(layer_id);
                            if !symbol_payloads.is_empty() {
                                let mut seen_symbols = HashSet::new();
                                for payload in symbol_payloads {
                                    for symbol in &payload.symbols {
                                        if let Some(dist) = symbol_hit_distance_at_geo(
                                            symbol,
                                            coord,
                                            self.camera.projection(),
                                        ) {
                                            let seen_key = (
                                                source_id.to_owned(),
                                                symbol.source_layer.clone(),
                                                symbol.feature_id.clone(),
                                            );
                                            if !seen_symbols.insert(seen_key) {
                                                continue;
                                            }

                                            let state = self
                                                .feature_state
                                                .get(&FeatureStateId::new(
                                                    source_id,
                                                    &symbol.feature_id,
                                                ))
                                                .cloned()
                                                .unwrap_or_default();

                                            hits.push(PickHit {
                                                category: HitCategory::Symbol,
                                                provenance: HitProvenance::GeometricApproximation,
                                                layer_id: Some(layer_id.to_owned()),
                                                source_id: Some(source_id.to_owned()),
                                                source_layer: symbol.source_layer.clone().or_else(
                                                    || vector_layer.query_source_layer.clone(),
                                                ),
                                                source_tile: payload.tile.or(symbol.source_tile),
                                                feature_id: Some(symbol.feature_id.clone()),
                                                feature_index: Some(symbol.feature_index),
                                                geometry: Some(crate::geometry::Geometry::Point(
                                                    crate::geometry::Point {
                                                        coord: symbol.anchor,
                                                    },
                                                )),
                                                properties: HashMap::new(),
                                                state,
                                                distance_meters: dist,
                                                hit_coord: Some(*coord),
                                                layer_priority: priority as u32,
                                                from_symbol: true,
                                            });
                                        }
                                    }
                                }
                                priority += 1;
                                continue;
                            }
                        }

                        if !options.include_symbols
                            && vector_layer.style().render_mode
                                == crate::layers::VectorRenderMode::Symbol
                        {
                            priority += 1;
                            continue;
                        }

                        let streamed_payloads = self.streamed_payload_view_for(layer_id);
                        if !streamed_payloads.is_empty() {
                            for entry in streamed_payloads.iter() {
                                if let Some(dist) = geometry_hit_distance(
                                    &entry.feature.geometry,
                                    coord,
                                    tolerance_meters,
                                ) {
                                    let state = self
                                        .feature_state
                                        .get(&FeatureStateId::new(
                                            source_id,
                                            &entry.feature.feature_id,
                                        ))
                                        .cloned()
                                        .unwrap_or_default();

                                    hits.push(PickHit {
                                        category,
                                        provenance: HitProvenance::GeometricApproximation,
                                        layer_id: Some(layer_id.to_owned()),
                                        source_id: Some(source_id.to_owned()),
                                        source_layer: entry
                                            .source_layer(
                                                vector_layer.query_source_layer.as_deref(),
                                            )
                                            .map(str::to_owned),
                                        source_tile: entry.source_tile(),
                                        feature_id: Some(entry.feature.feature_id.clone()),
                                        feature_index: Some(entry.feature.feature_index),
                                        geometry: Some(entry.feature.geometry.clone()),
                                        properties: entry.feature.properties.clone(),
                                        state,
                                        distance_meters: dist,
                                        hit_coord: Some(*coord),
                                        layer_priority: priority as u32,
                                        from_symbol: false,
                                    });
                                }
                            }
                            priority += 1;
                            continue;
                        }

                        for (idx, feature) in vector_layer.features.features.iter().enumerate() {
                            if let Some(dist) =
                                geometry_hit_distance(&feature.geometry, coord, tolerance_meters)
                            {
                                let fid = feature_id_for_feature(feature, idx);
                                let state = self
                                    .feature_state
                                    .get(&FeatureStateId::new(source_id, &fid))
                                    .cloned()
                                    .unwrap_or_default();
                                let provenance = vector_layer
                                    .feature_provenance
                                    .get(idx)
                                    .and_then(|entry| entry.as_ref());

                                hits.push(PickHit {
                                    category,
                                    provenance: HitProvenance::GeometricApproximation,
                                    layer_id: Some(layer_id.to_owned()),
                                    source_id: Some(source_id.to_owned()),
                                    source_layer: provenance
                                        .and_then(|entry| entry.source_layer.clone())
                                        .or_else(|| vector_layer.query_source_layer.clone()),
                                    source_tile: provenance.and_then(|entry| entry.source_tile),
                                    feature_id: Some(fid),
                                    feature_index: Some(idx),
                                    geometry: Some(feature.geometry.clone()),
                                    properties: feature.properties.clone(),
                                    state,
                                    distance_meters: dist,
                                    hit_coord: Some(*coord),
                                    layer_priority: priority as u32,
                                    from_symbol: false,
                                });
                            }
                        }
                    }
                }
                LayerKind::Visualization => {
                    if !pick_layer_matches(filter_layers.as_ref(), &layer_name, None) {
                        continue;
                    }
                    self.pick_visualization_layer(
                        layer.as_any(),
                        &layer_name,
                        filter_sources.as_ref(),
                        coord,
                        tolerance_meters,
                        priority as u32,
                        hits,
                    )
                }
                _ => {}
            }

            priority += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pick_visualization_layer(
        &self,
        layer: &dyn std::any::Any,
        layer_name: &str,
        filter_sources: Option<&HashSet<&str>>,
        coord: &GeoCoord,
        tolerance_meters: f64,
        layer_priority: u32,
        hits: &mut Vec<PickHit>,
    ) {
        if let Some(grid_layer) = layer.downcast_ref::<crate::visualization::GridScalarLayer>() {
            if let Some((row, col)) = grid_layer.grid.cell_at_geo(coord) {
                if let Some(value) = grid_layer.field.sample(row, col) {
                    let cell_coord = grid_layer.grid.cell_center(row, col).unwrap_or(*coord);
                    let mut props = HashMap::new();
                    props.insert("value".to_owned(), PropertyValue::Number(value as f64));
                    props.insert("row".to_owned(), PropertyValue::Number(row as f64));
                    props.insert("col".to_owned(), PropertyValue::Number(col as f64));
                    hits.push(PickHit {
                        category: HitCategory::Feature,
                        provenance: HitProvenance::GeometricApproximation,
                        layer_id: Some(layer_name.to_owned()),
                        source_id: None,
                        source_layer: None,
                        source_tile: None,
                        feature_id: Some(format!("{row}:{col}")),
                        feature_index: Some(row * grid_layer.grid.cols + col),
                        geometry: None,
                        properties: props,
                        state: Default::default(),
                        distance_meters: 0.0,
                        hit_coord: Some(cell_coord),
                        layer_priority,
                        from_symbol: false,
                    });
                }
            }
            return;
        }

        if let Some(grid_layer) = layer.downcast_ref::<crate::visualization::GridExtrusionLayer>() {
            if let Some((row, col)) = grid_layer.grid.cell_at_geo(coord) {
                if let Some(value) = grid_layer.field.sample(row, col) {
                    let cell_coord = grid_layer.grid.cell_center(row, col).unwrap_or(*coord);
                    let mut props = HashMap::new();
                    props.insert("value".to_owned(), PropertyValue::Number(value as f64));
                    props.insert("row".to_owned(), PropertyValue::Number(row as f64));
                    props.insert("col".to_owned(), PropertyValue::Number(col as f64));
                    props.insert(
                        "height".to_owned(),
                        PropertyValue::Number(value as f64 * grid_layer.params.height_scale),
                    );
                    hits.push(PickHit {
                        category: HitCategory::Feature,
                        provenance: HitProvenance::GeometricApproximation,
                        layer_id: Some(layer_name.to_owned()),
                        source_id: None,
                        source_layer: None,
                        source_tile: None,
                        feature_id: Some(format!("{row}:{col}")),
                        feature_index: Some(row * grid_layer.grid.cols + col),
                        geometry: None,
                        properties: props,
                        state: Default::default(),
                        distance_meters: 0.0,
                        hit_coord: Some(cell_coord),
                        layer_priority,
                        from_symbol: false,
                    });
                }
            }
            return;
        }

        if let Some(col_layer) = layer.downcast_ref::<crate::visualization::InstancedColumnLayer>()
        {
            for (idx, column) in col_layer.columns.columns.iter().enumerate() {
                let dist = geo_distance_meters(coord, &column.position);
                let radius = column.width * 0.5 + tolerance_meters;
                if dist <= radius {
                    let mut props = HashMap::new();
                    props.insert(
                        "pick_id".to_owned(),
                        PropertyValue::Number(column.pick_id as f64),
                    );
                    props.insert("height".to_owned(), PropertyValue::Number(column.height));
                    props.insert("width".to_owned(), PropertyValue::Number(column.width));
                    hits.push(PickHit {
                        category: HitCategory::Feature,
                        provenance: HitProvenance::GeometricApproximation,
                        layer_id: Some(layer_name.to_owned()),
                        source_id: None,
                        source_layer: None,
                        source_tile: None,
                        feature_id: Some(format!("col:{}", column.pick_id)),
                        feature_index: Some(idx),
                        geometry: None,
                        properties: props,
                        state: Default::default(),
                        distance_meters: dist,
                        hit_coord: Some(column.position),
                        layer_priority,
                        from_symbol: false,
                    });
                }
            }
            return;
        }

        if let Some(point_layer) = layer.downcast_ref::<crate::visualization::PointCloudLayer>() {
            for (idx, point) in point_layer.points.points.iter().enumerate() {
                let dist = geo_distance_meters(coord, &point.position);
                let radius = point.radius + tolerance_meters;
                if dist <= radius {
                    let mut props = HashMap::new();
                    props.insert(
                        "pick_id".to_owned(),
                        PropertyValue::Number(point.pick_id as f64),
                    );
                    props.insert("radius".to_owned(), PropertyValue::Number(point.radius));
                    props.insert(
                        "intensity".to_owned(),
                        PropertyValue::Number(point.intensity as f64),
                    );
                    hits.push(PickHit {
                        category: HitCategory::Feature,
                        provenance: HitProvenance::GeometricApproximation,
                        layer_id: Some(layer_name.to_owned()),
                        source_id: None,
                        source_layer: None,
                        source_tile: None,
                        feature_id: Some(format!("pt:{}", point.pick_id)),
                        feature_index: Some(idx),
                        geometry: None,
                        properties: props,
                        state: Default::default(),
                        distance_meters: dist,
                        hit_coord: Some(point.position),
                        layer_priority,
                        from_symbol: false,
                    });
                }
            }
            return;
        }

        if let Some(marker_layer) = layer.downcast_ref::<crate::visualization::MapMarkerLayer>() {
            for (idx, marker) in marker_layer.markers.markers.iter().enumerate() {
                let source_id = marker.resolved_source_id(layer_name);
                if let Some(fs) = filter_sources {
                    if !fs.contains(source_id.as_str()) {
                        continue;
                    }
                }
                let dist = geo_distance_meters(coord, &marker.position);
                let radius = marker_pick_radius_meters(marker, self.camera.meters_per_pixel())
                    + tolerance_meters;
                if dist <= radius {
                    let feature_id = marker.resolved_feature_id();
                    let state = feature_id
                        .as_ref()
                        .and_then(|feature_id| {
                            self.feature_state
                                .get(&FeatureStateId::new(&source_id, feature_id))
                        })
                        .cloned()
                        .unwrap_or_default();
                    let mut props = marker.properties.clone();
                    props.insert(
                        "pick_id".to_owned(),
                        PropertyValue::Number(marker.pick_id as f64),
                    );
                    props.insert("radius".to_owned(), PropertyValue::Number(radius));
                    hits.push(PickHit {
                        category: HitCategory::Feature,
                        provenance: HitProvenance::GeometricApproximation,
                        layer_id: Some(layer_name.to_owned()),
                        source_id: Some(source_id),
                        source_layer: None,
                        source_tile: None,
                        feature_id,
                        feature_index: Some(idx),
                        geometry: None,
                        properties: props,
                        state,
                        distance_meters: dist,
                        hit_coord: Some(marker.position),
                        layer_priority,
                        from_symbol: false,
                    });
                }
            }
            return;
        }

        if let Some(agent_layer) = layer.downcast_ref::<crate::visualization::AgentInstanceLayer>()
        {
            // Agent layers can hold up to ~1M instances. A full haversine
            // (multiple trig calls) per instance would put a single pick
            // query at tens of milliseconds. Reject far-away candidates
            // with a cheap degree-space bounding box (subtraction plus one
            // `cos`) before paying for the precise haversine distance on
            // the much smaller set of plausible candidates.
            const METERS_PER_DEGREE_LAT: f64 = 111_320.0;
            let cos_lat = coord.lat.to_radians().cos().max(1.0e-6);
            for (idx, agent) in agent_layer.agents.agents.iter().enumerate() {
                let radius = agent_pick_radius_meters(agent) + tolerance_meters;
                let max_degrees_lat = radius / METERS_PER_DEGREE_LAT;
                let max_degrees_lon = radius / (METERS_PER_DEGREE_LAT * cos_lat);
                if (coord.lat - agent.position.lat).abs() > max_degrees_lat
                    || (coord.lon - agent.position.lon).abs() > max_degrees_lon
                {
                    continue;
                }

                let dist = geo_distance_meters(coord, &agent.position);
                if dist <= radius {
                    let mut props = HashMap::new();
                    props.insert(
                        "pick_id".to_owned(),
                        PropertyValue::Number(agent.pick_id as f64),
                    );
                    props.insert("radius".to_owned(), PropertyValue::Number(radius));
                    hits.push(PickHit {
                        category: HitCategory::Feature,
                        provenance: HitProvenance::GeometricApproximation,
                        layer_id: Some(layer_name.to_owned()),
                        source_id: None,
                        source_layer: None,
                        source_tile: None,
                        feature_id: Some(format!("agent:{}", agent.pick_id)),
                        feature_index: Some(idx),
                        geometry: None,
                        properties: props,
                        state: Default::default(),
                        distance_meters: dist,
                        hit_coord: Some(agent.position),
                        layer_priority,
                        from_symbol: false,
                    });
                }
            }
        }
    }
}

fn pick_layer_matches(
    filter_layers: Option<&HashSet<&str>>,
    layer_name: &str,
    query_layer_id: Option<&str>,
) -> bool {
    match filter_layers {
        None => true,
        Some(filter_layers) => {
            filter_layers.contains(layer_name)
                || query_layer_id.is_some_and(|id| filter_layers.contains(id))
        }
    }
}

fn agent_pick_radius_meters(agent: &crate::visualization::AgentInstance) -> f64 {
    (agent.length_meters.max(agent.width_meters) as f64) * 0.5
}

fn marker_pick_radius_meters(
    marker: &crate::visualization::MapMarkerInstance,
    meters_per_pixel: f64,
) -> f64 {
    let (width, height) = match marker.size {
        crate::visualization::MarkerSizeMode::Meters { width, height } => (width, height),
        crate::visualization::MarkerSizeMode::Pixels { width, height } => (
            width as f64 * meters_per_pixel,
            height as f64 * meters_per_pixel,
        ),
        crate::visualization::MarkerSizeMode::Hybrid {
            pixels_width,
            pixels_height,
            min_width_meters,
            min_height_meters,
        } => (
            (pixels_width as f64 * meters_per_pixel).max(min_width_meters),
            (pixels_height as f64 * meters_per_pixel).max(min_height_meters),
        ),
    };
    width.max(height) * 0.5
}

fn model_hit_distance(
    placement: &crate::models::ModelPlacement,
    coord: &GeoCoord,
    tolerance: f64,
) -> Option<f64> {
    let dlat = (coord.lat - placement.position.lat).to_radians();
    let dlon = (coord.lon - placement.position.lon).to_radians();
    let a = (dlat / 2.0).sin().powi(2)
        + coord.lat.to_radians().cos()
            * placement.position.lat.to_radians().cos()
            * (dlon / 2.0).sin().powi(2);
    let c = 2.0 * a.sqrt().asin();
    let dist = 6_378_137.0 * c;
    let radius = crate::models::model_placement_horizontal_radius(placement).ok()? + tolerance;
    if dist <= radius {
        Some(dist)
    } else {
        None
    }
}

fn geo_distance_meters(a: &GeoCoord, b: &GeoCoord) -> f64 {
    let dlat = (a.lat - b.lat).to_radians();
    let dlon = (a.lon - b.lon).to_radians();
    let hav = (dlat / 2.0).sin().powi(2)
        + a.lat.to_radians().cos() * b.lat.to_radians().cos() * (dlon / 2.0).sin().powi(2);
    let c = 2.0 * hav.sqrt().asin();
    6_378_137.0 * c
}

fn symbol_hit_distance_at_geo(
    symbol: &PlacedSymbol,
    coord: &GeoCoord,
    projection: CameraProjection,
) -> Option<f64> {
    let projected = projection.project(coord);
    let x = projected.position.x;
    let y = projected.position.y;
    let within = x >= symbol.collision_box.min[0]
        && x <= symbol.collision_box.max[0]
        && y >= symbol.collision_box.min[1]
        && y <= symbol.collision_box.max[1];
    within.then(|| geo_distance_meters(&symbol.anchor, coord))
}

fn vector_render_mode_to_hit_category(mode: &crate::layers::VectorRenderMode) -> HitCategory {
    use crate::layers::VectorRenderMode;
    match mode {
        VectorRenderMode::Generic => HitCategory::Feature,
        VectorRenderMode::Fill => HitCategory::Feature,
        VectorRenderMode::Line => HitCategory::Feature,
        VectorRenderMode::Circle => HitCategory::Feature,
        VectorRenderMode::Symbol => HitCategory::Symbol,
        VectorRenderMode::Heatmap => HitCategory::Feature,
        VectorRenderMode::FillExtrusion => HitCategory::Feature,
    }
}

pub(super) fn collect_terrain_samples_from_geometry(
    geometry: &crate::geometry::Geometry,
    terrain: &TerrainManager,
    samples: &mut Vec<(GeoCoord, f64)>,
) {
    use crate::geometry::Geometry;
    match geometry {
        Geometry::Point(p) => {
            if let Some(elev) = terrain.elevation_at(&p.coord) {
                samples.push((p.coord, elev));
            }
        }
        Geometry::LineString(ls) => {
            for coord in &ls.coords {
                if let Some(elev) = terrain.elevation_at(coord) {
                    samples.push((*coord, elev));
                }
            }
        }
        Geometry::Polygon(poly) => {
            for coord in &poly.exterior {
                if let Some(elev) = terrain.elevation_at(coord) {
                    samples.push((*coord, elev));
                }
            }
            for hole in &poly.interiors {
                for coord in hole {
                    if let Some(elev) = terrain.elevation_at(coord) {
                        samples.push((*coord, elev));
                    }
                }
            }
        }
        Geometry::MultiPoint(mp) => {
            for p in &mp.points {
                if let Some(elev) = terrain.elevation_at(&p.coord) {
                    samples.push((p.coord, elev));
                }
            }
        }
        Geometry::MultiLineString(mls) => {
            for ls in &mls.lines {
                for coord in &ls.coords {
                    if let Some(elev) = terrain.elevation_at(coord) {
                        samples.push((*coord, elev));
                    }
                }
            }
        }
        Geometry::MultiPolygon(mpoly) => {
            for poly in &mpoly.polygons {
                for coord in &poly.exterior {
                    if let Some(elev) = terrain.elevation_at(coord) {
                        samples.push((*coord, elev));
                    }
                }
                for hole in &poly.interiors {
                    for coord in hole {
                        if let Some(elev) = terrain.elevation_at(coord) {
                            samples.push((*coord, elev));
                        }
                    }
                }
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                collect_terrain_samples_from_geometry(g, terrain, samples);
            }
        }
    }
}

pub(super) fn vector_elevation_context_for_features(
    features: &crate::geometry::FeatureCollection,
    terrain: &TerrainManager,
) -> (Vec<(GeoCoord, f64)>, bool, u64) {
    let fallback_to_flat = !terrain.enabled();
    let mut samples = Vec::new();
    if terrain.enabled() {
        for feature in &features.features {
            collect_terrain_samples_from_geometry(&feature.geometry, terrain, &mut samples);
        }
    }
    let fingerprint = crate::layers::elevation_samples_fingerprint(&samples, fallback_to_flat);
    (samples, fallback_to_flat, fingerprint)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::PickGeometryLayer;
    use crate::{Feature, FeatureCollection, Geometry, LineString, PropertyValue};

    #[test]
    fn pick_geometry_layer_is_pickable_without_vector_meshes() {
        let start = GeoCoord::new_checked(0.0, 0.0, 0.0).expect("valid coordinate");
        let end = GeoCoord::new_checked(0.0, 0.001, 0.0).expect("valid coordinate");
        let query = GeoCoord::new_checked(0.0, 0.0005, 0.0).expect("valid coordinate");
        let layer = PickGeometryLayer::new(
            "pick-layer",
            FeatureCollection {
                features: vec![Feature {
                    geometry: Geometry::LineString(LineString {
                        coords: vec![start, end],
                    }),
                    properties: HashMap::from([(
                        "id".to_owned(),
                        PropertyValue::String("edge-1".to_owned()),
                    )]),
                }],
            },
        )
        .with_query_metadata(Some("logical-layer".to_owned()), Some("source".to_owned()))
        .with_source_layer(Some("source-layer".to_owned()));

        let mut state = MapState::new();
        state.push_layer(Box::new(layer));
        let result = state.pick_at_geo(
            query,
            PickOptions {
                layers: vec!["pick-layer".to_owned()],
                sources: vec!["source".to_owned()],
                tolerance_meters: 0.25,
                include_symbols: false,
                include_models: false,
                include_terrain_surface: false,
                limit: 1,
            },
        );

        assert_eq!(result.hits.len(), 1);
        let hit = &result.hits[0];
        assert_eq!(hit.feature_id.as_deref(), Some("edge-1"));
        assert_eq!(hit.layer_id.as_deref(), Some("pick-layer"));
        assert_eq!(hit.source_id.as_deref(), Some("source"));
        assert_eq!(hit.source_layer.as_deref(), Some("source-layer"));

        state.update();
        assert!(state.vector_meshes().is_empty());
    }
}
