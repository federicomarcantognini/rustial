use super::*;

impl MapState {
    pub(super) fn refresh_streamed_vector_layer_features(&mut self) -> HashMap<String, bool> {
        // Pre-compute zoom once — `fractional_zoom` borrows `&self`.
        let zoom = self.fractional_zoom() as f32;
        let retain_flattened_features = self.async_pipeline.is_none() || self.terrain.enabled();

        // ---------- Phase 1: fast fingerprint scan (no tile-data cloning) ----------
        //
        // For every streamed vector layer, compute a cheap fingerprint from
        // tile IDs + collection sizes.  Identify which layers have actually
        // changed since the last call and collect only those for the
        // expensive full-rebuild phase.
        struct LayerScan {
            runtime_id: crate::layer::LayerId,
            layer_key: String,
            source_id: String,
            source_layer: Option<String>,
            filter: Option<crate::expression::BoolExpression>,
            is_changed: bool,
        }

        let mut scan: Vec<LayerScan> = Vec::new();
        let mut active_keys: HashSet<String> = HashSet::new();

        for layer in self.layers.iter() {
            let vector_layer = match layer.as_any().downcast_ref::<crate::layers::VectorLayer>() {
                Some(vl) => vl,
                None => continue,
            };
            let source_id = match vector_layer.query_source_id.as_ref() {
                Some(id) => id.clone(),
                None => continue,
            };
            let runtime = match self.streamed_vector_sources.get(&source_id) {
                Some(r) => r,
                None => continue,
            };
            let layer_key = vector_layer
                .query_layer_id
                .as_deref()
                .unwrap_or(vector_layer.name())
                .to_owned();
            active_keys.insert(layer_key.clone());

            let source_layer = vector_layer.query_source_layer.clone();
            let filter = self
                .style
                .as_ref()
                .and_then(|style| {
                    vector_layer
                        .query_layer_id
                        .as_deref()
                        .and_then(|id| style.document().layer(id))
                })
                .and_then(|style_layer| style_layer.meta().filter.clone());

            // Fingerprint from tile IDs + collection sizes — O(n_features)
            // reads but no allocations.
            let fp = fingerprint_streamed_vector_layer(
                &source_id,
                source_layer.as_deref(),
                filter.as_ref(),
                &runtime.visible_tiles().tiles,
            );

            let is_changed = self
                .streamed_vector_layer_fingerprints
                .get(&layer_key)
                .copied()
                != Some(fp);

            scan.push(LayerScan {
                runtime_id: layer.id(),
                layer_key,
                source_id,
                source_layer,
                filter,
                is_changed,
            });
        }

        // Prune stale state for layers that are no longer in the map.
        self.streamed_vector_layer_fingerprints
            .retain(|key, _| active_keys.contains(key));
        self.streamed_vector_query_payloads
            .retain(|key, _| active_keys.contains(key));
        self.streamed_vector_tile_input_fingerprints
            .retain(|key, _| active_keys.contains(key));

        // Build the result map — all layers default to unchanged.
        let mut changed: HashMap<String, bool> =
            scan.iter().map(|s| (s.layer_key.clone(), false)).collect();

        // ---------- Phase 2: full rebuild for changed layers only ----------
        //
        // Feature data is cloned only for layers whose fingerprint changed, and
        // within those, only for tiles whose per-tile input fingerprint changed
        // — the previously built payloads are moved in so unchanged tiles (the
        // vast majority during a camera tilt or pan) are reused without
        // re-cloning their geometry.
        let mut changed_specs: Vec<StreamedVectorLayerRefreshSpec> = Vec::new();
        for s in scan.iter().filter(|s| s.is_changed) {
            let visible_tiles = match self.streamed_vector_sources.get(&s.source_id) {
                Some(runtime) => runtime.visible_tiles().tiles.clone(),
                None => continue,
            };
            let prev_payloads = self
                .streamed_vector_query_payloads
                .remove(&s.layer_key)
                .map(|payloads| {
                    payloads
                        .into_iter()
                        .map(|payload| (payload.tile, payload))
                        .collect()
                })
                .unwrap_or_default();
            let prev_tile_input_fingerprints = self
                .streamed_vector_tile_input_fingerprints
                .remove(&s.layer_key)
                .unwrap_or_default();
            changed_specs.push(StreamedVectorLayerRefreshSpec {
                runtime_id: s.runtime_id,
                layer_key: s.layer_key.clone(),
                source_id: s.source_id.clone(),
                source_layer: s.source_layer.clone(),
                filter: s.filter.clone(),
                zoom,
                visible_tiles,
                prev_payloads,
                prev_tile_input_fingerprints,
            });
        }

        if changed_specs.is_empty() {
            return changed;
        }

        let resolved = resolve_streamed_vector_layer_refresh(changed_specs);

        for resolved_layer in resolved {
            self.streamed_vector_layer_fingerprints
                .insert(resolved_layer.layer_key.clone(), resolved_layer.fingerprint);
            let vec_flatten_start = web_time::Instant::now();
            let flattened_inputs =
                retain_flattened_features.then(|| resolved_layer.rebuild_feature_inputs());

            if let Some((features, provenance)) = flattened_inputs {
                if let Some(layer) = self
                    .layers
                    .iter_mut()
                    .find(|layer| layer.id() == resolved_layer.runtime_id)
                {
                    if let Some(vector_layer) = layer
                        .as_any_mut()
                        .downcast_mut::<crate::layers::VectorLayer>()
                    {
                        vector_layer.set_features_with_provenance(features, provenance);
                    }
                }
            }
            self.pending_engine_update_breakdown_ms.vec_flatten +=
                vec_flatten_start.elapsed().as_secs_f32() * 1000.0;

            self.streamed_vector_tile_input_fingerprints.insert(
                resolved_layer.layer_key.clone(),
                resolved_layer.tile_input_fingerprints,
            );
            self.streamed_vector_query_payloads.insert(
                resolved_layer.layer_key.clone(),
                resolved_layer.tile_payloads,
            );

            changed.insert(resolved_layer.layer_key, true);
        }

        changed
    }

    pub(super) fn rebuild_symbol_query_payloads(&mut self) {
        let view = VisiblePlacedSymbolView::new(&self.placed_symbols);
        self.streamed_symbol_query_payloads = view.rebuild_query_payloads();
        self.streamed_symbol_dependency_payloads = view.rebuild_dependency_payloads();
    }

    /// Look up the retained tile-owned payload view for a streamed vector layer.
    ///
    /// This keeps the optional-map lookup and empty fallback in one place so
    /// query, pick, and regeneration paths all read payloads the same way.
    pub(super) fn streamed_payload_view_for(&self, layer_id: &str) -> StreamedPayloadView<'_> {
        StreamedPayloadView::from_optional(
            self.streamed_vector_query_payloads
                .get(layer_id)
                .map(Vec::as_slice),
        )
    }

    /// Look up retained tile-owned symbol query payloads for a layer.
    ///
    /// Symbol query and pick paths both read from the same retained placement
    /// output, so this keeps the map lookup and empty-slice fallback in one
    /// place instead of repeating it at each call site.
    pub(super) fn streamed_symbol_query_payloads_for(
        &self,
        layer_id: &str,
    ) -> &[SymbolQueryPayload] {
        symbol_query_payloads_from_optional(
            self.streamed_symbol_query_payloads
                .get(layer_id)
                .map(Vec::as_slice),
        )
    }

    pub(super) fn invalidate_symbol_dependency_tiles(
        &mut self,
        matches: impl Fn(&crate::symbols::SymbolAssetDependencies) -> bool,
    ) -> usize {
        let affected: HashSet<StreamedSymbolPayloadKey> =
            collect_affected_symbol_payloads(&self.streamed_symbol_dependency_payloads, matches);

        if affected.is_empty() {
            return 0;
        }

        for (layer_id, tile) in &affected {
            if let Some(tile) = tile {
                self.dirty_streamed_symbol_tiles
                    .entry(layer_id.clone())
                    .or_default()
                    .insert(*tile);
            } else {
                self.dirty_streamed_symbol_layers.insert(layer_id.clone());
            }
        }
        self.data_update_elapsed = self.data_update_interval;

        self.placed_symbols = Arc::new(prune_affected_symbol_payloads(
            &affected,
            &self.placed_symbols,
            &mut self.streamed_symbol_query_payloads,
            &mut self.streamed_symbol_dependency_payloads,
        ));
        self.symbol_assets
            .rebuild_from_symbols(&self.placed_symbols);
        affected.len()
    }

    /// Heavy per-frame update for terrain, vectors, symbols, and models.
    ///
    /// Throttled during animation to avoid stutter from synchronous CPU
    /// work.  Tile layer updates are handled separately by
    /// [`update_tile_layers`](Self::update_tile_layers).
    pub(super) fn update_heavy_layers(&mut self, dt_seconds: f64) {
        use crate::layer::LayerKind;
        use crate::layers::{VectorLayer, VectorRenderMode};

        // Use covering-tiles with per-tile variable zoom when terrain is
        // enabled and the camera is pitched in perspective mode.
        // Terrain: when covering-tiles is active, use the tile layer's
        // visible tile targets so terrain meshes are guaranteed to have
        // matching raster textures available.  Otherwise fall back to
        // the terrain manager's own viewport-based selection.
        if let Some(terrain_tiles) = self.desired_terrain_tiles() {
            self.update_terrain_with_tiles(&terrain_tiles);
        } else {
            self.update_terrain();
        }

        // Vector layers -- uses the sync tessellation cache to skip
        // re-tessellation when neither the style, feature data, nor the
        // projection have changed since the previous frame.
        let camera_projection = self.camera.projection();
        let camera_meters_per_pixel = self.camera.meters_per_pixel();
        let mut all_vectors: Vec<VectorMeshData> = Vec::new();
        let mut symbol_candidates = Vec::new();
        let mut had_symbol_layer = false;
        let mut active_keys: HashSet<SyncVectorCacheKey> = HashSet::new();

        self.refresh_streamed_vector_layer_features();

        for layer in self.layers.iter() {
            if !layer.visible() || layer.kind() != LayerKind::Vector {
                continue;
            }
            if let Some(vector_layer) = layer.as_any().downcast_ref::<VectorLayer>() {
                let layer_id = vector_layer
                    .query_layer_id
                    .as_deref()
                    .unwrap_or(vector_layer.name());
                let is_streamed_layer = vector_layer
                    .query_source_id
                    .as_ref()
                    .is_some_and(|source_id| self.streamed_vector_sources.contains_key(source_id));
                had_symbol_layer =
                    had_symbol_layer || vector_layer.style.render_mode == VectorRenderMode::Symbol;

                let elevation_fingerprint = super::vector_elevation_context_fingerprint(
                    &self.terrain,
                    &mut self.vector_elevation_context_cache,
                    layer_id,
                    vector_layer.data_generation(),
                    &vector_layer.features,
                );
                let feature_state_fingerprint = if vector_layer.style.is_feature_state_driven() {
                    let source_id = vector_layer
                        .query_source_id
                        .as_deref()
                        .unwrap_or(vector_layer.name());
                    self.feature_state_generation_for_source(Some(source_id))
                } else {
                    0
                };

                // Build the cache key from stable layer identity, style
                // fingerprint, data generation, elevation context, and current projection.
                let cache_key = SyncVectorCacheKey {
                    layer_id: vector_layer.id(),
                    style_fingerprint: vector_layer.style.tessellation_fingerprint(),
                    data_generation: vector_layer.data_generation(),
                    feature_state_generation: feature_state_fingerprint,
                    elevation_fingerprint,
                    projection: camera_projection,
                };
                active_keys.insert(cache_key);

                // Cache hit — reuse the previously tessellated mesh.
                if let Some(entry) = self.sync_vector_cache.get(&cache_key) {
                    if !entry.mesh.is_empty() {
                        all_vectors.push(entry.mesh.clone());
                    }
                } else {
                    // Cache miss — apply elevation policy, tessellate, and store.
                    let mut mesh = tessellate_vector_layer_for_map(
                        vector_layer,
                        &self.terrain,
                        &self.feature_state,
                        camera_projection,
                        camera_meters_per_pixel,
                    );
                    // Stamp identity after tessellation so temp-layer clones
                    // still carry the live layer's generation for renderer sync.
                    mesh.layer_name = vector_layer.name().to_owned();
                    mesh.data_generation = vector_layer.data_generation();
                    mesh.batch_index = 0;
                    if !mesh.is_empty() {
                        all_vectors.push(mesh.clone());
                    }
                    self.sync_vector_cache
                        .insert(cache_key, SyncVectorCacheEntry { mesh });
                }

                if is_streamed_layer {
                    let streamed_payloads = self.streamed_payload_view_for(layer_id);
                    let (features, provenance) = streamed_payloads.rebuild_feature_inputs();
                    symbol_candidates.extend(
                        vector_layer.symbol_candidates_for_features(&features, &provenance),
                    );
                } else {
                    symbol_candidates.extend(vector_layer.symbol_candidates());
                }
            }
        }
        let hosted_label_candidates = self.hosted_label_symbol_candidates();

        fn tessellate_vector_layer_for_map(
            vector_layer: &VectorLayer,
            terrain: &crate::terrain::TerrainManager,
            feature_state: &HashMap<FeatureStateId, FeatureState>,
            camera_projection: CameraProjection,
            meters_per_pixel: f64,
        ) -> VectorMeshData {
            let mut temp_layer = VectorLayer::new(
                vector_layer.name(),
                (*vector_layer.features).clone(),
                vector_layer.style.clone(),
            )
            .with_query_metadata(
                vector_layer.query_layer_id.clone(),
                vector_layer.query_source_id.clone(),
            )
            .with_source_layer(vector_layer.query_source_layer.clone());
            temp_layer.feature_provenance = Arc::clone(&vector_layer.feature_provenance);
            temp_layer.drape_on_terrain(terrain);
            temp_layer.tessellate_with_feature_state(
                camera_projection,
                meters_per_pixel,
                feature_state,
            )
        }

        // Prune cache entries for layers that are no longer active or whose
        // key has changed (style/data/projection changed).
        self.sync_vector_cache
            .retain(|key, _| active_keys.contains(key));
        self.vector_meshes = Arc::new(all_vectors);

        // Symbol placement (main thread).
        if had_symbol_layer || !symbol_candidates.is_empty() || !hosted_label_candidates.is_empty()
        {
            let meters_per_pixel = self.camera.meters_per_pixel();
            let placed = self.symbol_placement.place_candidate_slices(
                &[
                    symbol_candidates.as_slice(),
                    hosted_label_candidates.as_slice(),
                ],
                camera_projection,
                meters_per_pixel,
                dt_seconds,
                Some(&self.scene_viewport_bounds),
            );
            self.symbol_assets.rebuild_from_symbols(&placed);
            self.placed_symbols = Arc::new(placed);
            self.rebuild_symbol_query_payloads();
        } else {
            self.placed_symbols = Arc::new(Vec::new());
            self.streamed_symbol_query_payloads.clear();
            self.streamed_symbol_dependency_payloads.clear();
            self.dirty_streamed_symbol_tiles.clear();
        }

        // Model layers.
        let mut models = Vec::new();
        for layer in self.layers.iter() {
            if !layer.visible() || layer.kind() != LayerKind::Model {
                continue;
            }
            if let Some(model_layer) = layer.as_any().downcast_ref::<crate::layers::ModelLayer>() {
                models.extend(model_layer.placements.iter().cloned());
            }
        }
        self.model_placements = Arc::new(models);

        // Visualization layers.
        self.collect_visualization_overlays();

        // Image overlay layers.
        self.collect_image_overlays();

        self.dirty_streamed_symbol_layers.clear();
        self.dirty_streamed_symbol_tiles.clear();
    }

    pub(super) fn hosted_label_symbol_candidates(&self) -> Vec<crate::symbols::SymbolCandidate> {
        self.layers
            .iter()
            .filter(|layer| layer.visible())
            .filter_map(|layer| {
                layer
                    .as_any()
                    .downcast_ref::<crate::layers::MapLabelLayer>()
            })
            .flat_map(crate::layers::MapLabelLayer::symbol_candidates)
            .collect()
    }

    pub(super) fn apply_pending_frame_overrides(&mut self) {
        if let Some(meshes) = self.pending_terrain_meshes.take() {
            self.terrain_meshes = meshes;
        }

        if let Some(meshes) = self.pending_vector_meshes.take() {
            self.vector_meshes = meshes;
        }

        if let Some(placements) = self.pending_model_placements.take() {
            self.model_placements = placements;
        }
    }

    /// Collect visualization overlays from the layer stack.
    pub(super) fn collect_visualization_overlays(&mut self) {
        use crate::visualization::{
            AgentInstanceLayer, ConstructionGridLayer, GridExtrusionLayer, GridScalarLayer,
            HaloLayer, InstancedColumnLayer, MapMarkerLayer, PointCloudLayer, VisualizationOverlay,
        };

        let mut overlays = Vec::new();
        for layer in self.layers.iter() {
            if !layer.visible() {
                continue;
            }
            if layer.kind() != crate::layer::LayerKind::Visualization {
                continue;
            }
            if let Some(grid_layer) = layer.as_any().downcast_ref::<GridScalarLayer>() {
                overlays.push(VisualizationOverlay::GridScalar {
                    layer_id: grid_layer.id(),
                    grid: grid_layer.grid.clone(),
                    field: grid_layer.field.clone(),
                    ramp: grid_layer.ramp.clone(),
                });
            } else if let Some(grid_layer) = layer.as_any().downcast_ref::<GridExtrusionLayer>() {
                overlays.push(VisualizationOverlay::GridExtrusion {
                    layer_id: grid_layer.id(),
                    grid: grid_layer.grid.clone(),
                    field: grid_layer.field.clone(),
                    ramp: grid_layer.ramp.clone(),
                    params: grid_layer.params.clone(),
                });
            } else if let Some(col_layer) = layer.as_any().downcast_ref::<InstancedColumnLayer>() {
                overlays.push(VisualizationOverlay::Columns {
                    layer_id: col_layer.id(),
                    columns: col_layer.columns.clone(),
                    ramp: col_layer.ramp.clone(),
                });
            } else if let Some(point_layer) = layer.as_any().downcast_ref::<PointCloudLayer>() {
                overlays.push(VisualizationOverlay::Points {
                    layer_id: point_layer.id(),
                    points: point_layer.points.clone(),
                    ramp: point_layer.ramp.clone(),
                });
            } else if let Some(marker_layer) = layer.as_any().downcast_ref::<MapMarkerLayer>() {
                let mut markers = marker_layer.markers.clone();
                let zoom = self.fractional_zoom() as f32;
                for marker in &mut markers.markers {
                    if marker.color_expr.is_none() && marker.size_scale_expr.is_none() {
                        continue;
                    }
                    let Some(feature_id) = marker.resolved_feature_id() else {
                        continue;
                    };
                    let source_id = marker.resolved_source_id(marker_layer.name());
                    let state = self
                        .feature_state
                        .get(&FeatureStateId::new(&source_id, &feature_id));
                    let mut ctx =
                        crate::expression::ExprEvalContext::with_feature(zoom, &marker.properties);
                    if let Some(state) = state {
                        ctx = ctx.and_state(state);
                    }
                    if let Some(expr) = &marker.color_expr {
                        marker.color = expr.evaluate_with_properties(&ctx);
                    }
                    if let Some(expr) = &marker.size_scale_expr {
                        let scale = expr.evaluate_with_properties(&ctx);
                        if scale.is_finite() && scale > 0.0 {
                            marker.size = marker.size.scaled(scale as f64);
                        }
                    }
                }
                overlays.push(VisualizationOverlay::Markers {
                    layer_id: marker_layer.id(),
                    markers,
                });
            } else if let Some(agent_layer) = layer.as_any().downcast_ref::<AgentInstanceLayer>() {
                // `AgentInstanceSet` is `Arc`-backed, so this clone is an
                // O(1) refcount bump even at one million agents.
                overlays.push(VisualizationOverlay::Agents {
                    layer_id: agent_layer.id(),
                    agents: agent_layer.agents.clone(),
                });
            } else if let Some(halo_layer) = layer.as_any().downcast_ref::<HaloLayer>() {
                overlays.push(VisualizationOverlay::Halos {
                    layer_id: halo_layer.id(),
                    halos: halo_layer.halos.clone(),
                });
            } else if let Some(grid_layer) = layer.as_any().downcast_ref::<ConstructionGridLayer>()
            {
                if let Err(error) = grid_layer.grid.validate() {
                    log::warn!(
                        "construction grid layer '{}' skipped: {error}",
                        grid_layer.name()
                    );
                    continue;
                }
                overlays.push(VisualizationOverlay::ConstructionGrid {
                    layer_id: grid_layer.id(),
                    grid: grid_layer.grid.clone(),
                    opacity: grid_layer.opacity(),
                });
            }
        }
        self.visualization_overlays = Arc::new(overlays);
    }

    /// Collect image overlays from the layer stack.
    pub(super) fn collect_image_overlays(&mut self) {
        use crate::layers::DynamicImageOverlayLayer;
        use crate::layers::ImageOverlayLayer;

        let projection = self.camera.projection();
        let mut overlays = Vec::new();
        for layer in self.layers.iter_mut() {
            if !layer.visible() {
                continue;
            }
            if let Some(img_layer) = layer.as_any().downcast_ref::<ImageOverlayLayer>() {
                overlays.push(img_layer.to_overlay_data(projection));
            } else if let Some(dyn_layer) = layer
                .as_any_mut()
                .downcast_mut::<DynamicImageOverlayLayer>()
            {
                dyn_layer.poll_frame();
                if let Some(data) = dyn_layer.to_overlay_data(projection) {
                    overlays.push(data);
                }
            }
        }
        self.image_overlays = Arc::new(overlays);
    }

    /// Rebuild the layer stack from a style document.
    pub(super) fn apply_style_document(
        &mut self,
        document: &StyleDocument,
    ) -> Result<(), StyleError> {
        let layers = document.to_runtime_layers()?;
        self.layers = LayerStack::new();
        for layer in layers {
            self.layers.push(layer);
        }
        self.streamed_vector_sources = build_streamed_vector_sources(document);
        self.streamed_vector_layer_fingerprints.clear();
        self.streamed_vector_query_payloads.clear();
        self.streamed_symbol_query_payloads.clear();
        self.streamed_symbol_dependency_payloads.clear();
        self.dirty_streamed_symbol_layers.clear();
        self.dirty_streamed_symbol_tiles.clear();
        if let Some(ref mut pipeline) = self.async_pipeline {
            pipeline.clear_vectors();
        }
        self.request_tile_reselection();
        Ok(())
    }
}

impl MapState {
    /// Return `true` if the attached style currently uses the given source id.
    pub fn style_source_is_used(&self, source_id: &str) -> bool {
        match self.style_document() {
            Some(document) => document.source_is_used(source_id),
            None => false,
        }
    }

    /// Return the ordered style layer ids that currently reference the given source id.
    pub fn style_layer_ids_using_source(&self, source_id: &str) -> Vec<&str> {
        match self.style_document() {
            Some(document) => document.layer_ids_using_source(source_id),
            None => Vec::new(),
        }
    }

    /// Replace a source in the attached style document and re-apply the style.
    pub fn reload_style_source(
        &mut self,
        source_id: impl Into<String>,
        source: crate::style::StyleSource,
    ) -> Result<bool, StyleError> {
        let Some(mut style): Option<MapStyle> = self.style.take() else {
            return Ok(false);
        };
        style.document_mut().set_source(source_id.into(), source);
        self.apply_style_document(style.document())?;
        self.style = Some(style);
        Ok(true)
    }

    /// Remove a source from the attached style document and re-apply the style.
    pub fn clear_style_source(
        &mut self,
        source_id: &str,
    ) -> Result<Option<crate::style::StyleSource>, StyleError> {
        let Some(mut style): Option<MapStyle> = self.style.take() else {
            return Ok(None);
        };
        let removed = style.document_mut().remove_source(source_id);
        self.apply_style_document(style.document())?;
        self.style = Some(style);
        Ok(removed)
    }
}

fn build_streamed_vector_sources(
    document: &StyleDocument,
) -> HashMap<String, crate::layers::TileLayer> {
    document
        .sources()
        .filter_map(|(source_id, source)| match source {
            crate::style::StyleSource::VectorTile(vector_source) => {
                vector_source.make_tile_source().map(|tile_source| {
                    (
                        source_id.to_owned(),
                        crate::layers::TileLayer::new_with_selection_config(
                            format!("__vector_source::{source_id}"),
                            tile_source,
                            vector_source.cache_capacity,
                            vector_source.selection.clone(),
                        ),
                    )
                })
            }
            _ => None,
        })
        .collect()
}

pub(super) fn wrapped_world_delta(delta: f64) -> f64 {
    let half_world = WGS84_CIRCUMFERENCE * 0.5;
    if delta > half_world {
        delta - WGS84_CIRCUMFERENCE
    } else if delta < -half_world {
        delta + WGS84_CIRCUMFERENCE
    } else {
        delta
    }
}

pub(super) fn translated_world_bounds(bounds: &WorldBounds, delta: glam::DVec2) -> WorldBounds {
    WorldBounds::new(
        WorldCoord::new(
            bounds.min.position.x + delta.x,
            bounds.min.position.y + delta.y,
            bounds.min.position.z,
        ),
        WorldCoord::new(
            bounds.max.position.x + delta.x,
            bounds.max.position.y + delta.y,
            bounds.max.position.z,
        ),
    )
}
