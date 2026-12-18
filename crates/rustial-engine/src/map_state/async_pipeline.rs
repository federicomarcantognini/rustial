use super::*;
use std::hash::{Hash, Hasher};

struct StreamedVectorBucketDispatchInput {
    layer_id: String,
    style: VectorStyle,
    query_source_id: Option<String>,
    query_source_layer: Option<String>,
    dirty_tiles: Vec<TileId>,
    terrain_samples: Vec<(GeoCoord, f64)>,
    fallback_to_flat: bool,
    elevation_fingerprint: u64,
    refresh_missing_tiles: bool,
    feature_state_generation: u64,
    tile_feature_state_generations: HashMap<TileId, u64>,
    feature_state: Option<Arc<HashMap<FeatureStateId, FeatureState>>>,
}

/// Layer id, elevation fingerprint, feature-state generation, per-tile
/// feature-state generations and visible tiles for one streamed bucket layer.
type StreamedBucketCollectSpec = (String, u64, u64, HashMap<TileId, u64>, Vec<(TileId, u64)>);

fn compute_vector_collect_signature(
    vector_cache_keys: &[VectorCacheKey],
    streamed_bucket_collect_specs: &[StreamedBucketCollectSpec],
    camera_projection: CameraProjection,
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    camera_projection.hash(&mut hasher);
    vector_cache_keys.hash(&mut hasher);
    streamed_bucket_collect_specs.len().hash(&mut hasher);
    for (
        layer_id,
        elevation_fingerprint,
        feature_state_generation,
        tile_feature_state_generations,
        visible_tiles,
    ) in streamed_bucket_collect_specs
    {
        layer_id.hash(&mut hasher);
        elevation_fingerprint.hash(&mut hasher);
        feature_state_generation.hash(&mut hasher);
        visible_tiles.hash(&mut hasher);

        let mut tile_generations: Vec<_> = tile_feature_state_generations.iter().collect();
        tile_generations.sort_unstable_by_key(|(tile, _)| **tile);
        tile_generations.len().hash(&mut hasher);
        for (tile, generation) in tile_generations {
            tile.hash(&mut hasher);
            generation.hash(&mut hasher);
        }
    }
    hasher.finish()
}

impl MapState {
    #[allow(clippy::type_complexity)]
    pub(super) fn dispatch_data_requests(&mut self, update_tile_selection: bool) {
        use crate::layer::LayerKind;
        use crate::layers::{TileLayer, VectorLayer};

        if self.async_pipeline.is_none() {
            return;
        }

        let mut dispatch_budget = {
            let pipeline = self.async_pipeline.as_ref().expect("checked above");
            AsyncDispatchBudget::new(
                self.frame_budget_config.async_limits(),
                pipeline.pending_counts(),
            )
        };

        // Begin a coordinator frame for async dispatch too.
        self.request_coordinator.begin_frame();

        // -- Tile layer dispatch (synchronous, throttled during animation) ----
        let sel_tile_start = web_time::Instant::now();
        if update_tile_selection {
            let zoom_level = self.zoom_level;
            let camera_world = self.mercator_camera_world();
            let flat_view = self.camera.flat_tile_view();
            let camera_distance = self.camera.distance();
            let viewport_bounds = self.viewport_bounds;

            let covering_params = self.covering_tile_params();
            let shared_covering_tiles = self.cached_shared_covering_tiles(covering_params.as_ref());
            let pending_async_covering =
                self.async_pipeline.is_some() && self.covering_tiles_task.is_some();
            let raster_budget = self.request_coordinator.budget_for(SourcePriority::Raster);
            let churn_rate = self.churn_rate_per_second();
            let raster_budget = if churn_rate > 32.0 && raster_budget != usize::MAX {
                (raster_budget / 2).max(1)
            } else {
                raster_budget
            };
            let mut raster_desired = std::collections::HashSet::new();
            let mut raster_requested = 0usize;
            let mut raster_pending_demand = 0usize;

            for layer in self.layers.iter_mut() {
                if !layer.visible() {
                    continue;
                }
                if layer.kind() == LayerKind::Tile {
                    if let Some(tile_layer) = layer.as_any_mut().downcast_mut::<TileLayer>() {
                        let original_selection = tile_layer.selection_config().clone();
                        let mut selection = original_selection.clone();
                        if raster_budget != usize::MAX {
                            selection.max_requests_per_frame =
                                selection.max_requests_per_frame.min(raster_budget).max(1);
                        }
                        tile_layer.set_selection_config(selection);

                        if let Some(tiles) = shared_covering_tiles.as_deref() {
                            tile_layer.update_with_preselected_covering_tiles(tiles, camera_world);
                        } else if pending_async_covering {
                            // While the background covering traversal is still
                            // running and no cached covering exists yet, avoid
                            // expensive inline covering traversal and keep
                            // raster selection safe via the view fallback.
                            tile_layer.update_with_view(
                                &viewport_bounds,
                                zoom_level,
                                camera_world,
                                camera_distance,
                                flat_view.as_ref(),
                            );
                        } else if let (Some(frustum), Some((ref cam, ref opts))) =
                            (self.frustum.as_ref(), covering_params.as_ref())
                        {
                            tile_layer.update_with_covering(frustum, cam, opts, camera_world);
                        } else {
                            tile_layer.update_with_view(
                                &viewport_bounds,
                                zoom_level,
                                camera_world,
                                camera_distance,
                                flat_view.as_ref(),
                            );
                        }
                        tile_layer.set_selection_config(original_selection);

                        let stats = tile_layer.last_selection_stats();
                        raster_requested += stats.requested_tiles;
                        raster_pending_demand +=
                            stats.fallback_visible_tiles + stats.missing_visible_tiles;
                        raster_desired.extend(
                            tile_layer
                                .visible_tiles()
                                .tiles
                                .iter()
                                .map(|tile| tile.target),
                        );
                    }
                }
            }
            self.prepare_raster_tiles();

            self.request_coordinator.report(
                SourcePriority::Raster,
                raster_desired,
                raster_requested,
                raster_pending_demand,
            );

            self.update_streamed_vector_source_layers(
                zoom_level,
                camera_world,
                camera_distance,
                &viewport_bounds,
                flat_view.as_ref(),
                shared_covering_tiles.as_deref(),
                covering_params.as_ref(),
            );
        }

        // -- Dispatch background MVT decode for RawVector tiles ----------------
        //
        // After the tile layer update, newly fetched vector tiles may arrive
        // as TileData::RawVector.  Submit them to the async pipeline for
        // background protobuf decoding.
        {
            use crate::tile_source::TileData;
            let pipeline = self.async_pipeline.as_mut().expect("checked above");
            for visible_tile in self.visible_tiles.iter() {
                if let Some(TileData::RawVector(ref raw)) = visible_tile.data {
                    let freshness = crate::tile_source::TileFreshness::default();
                    pipeline.dispatch_decode_with_budget(
                        visible_tile.actual,
                        raw,
                        freshness,
                        Some(&mut dispatch_budget),
                    );
                }
            }
        }

        self.pending_engine_update_breakdown_ms.sel_tile +=
            sel_tile_start.elapsed().as_secs_f32() * 1000.0;

        // -- Terrain dispatch (async per-tile) --------------------------------
        let sel_terrain_start = web_time::Instant::now();
        if self.terrain.enabled() {
            let terr_desired_start = web_time::Instant::now();
            let terrain_tiles = self.desired_terrain_tiles();
            self.pending_engine_update_breakdown_ms.terr_desired +=
                terr_desired_start.elapsed().as_secs_f32() * 1000.0;

            let terr_sources_start = web_time::Instant::now();
            let tile_data = if let Some(ref terrain_tiles) = terrain_tiles {
                self.terrain
                    .update_sources_with_tiles(terrain_tiles, self.zoom_level)
            } else {
                let cam_world = self.mercator_camera_world();
                self.terrain.update_sources(
                    &self.viewport_bounds,
                    self.zoom_level,
                    cam_world,
                    self.camera.distance(),
                    self.camera.ground_pitch(),
                )
            };
            self.pending_engine_update_breakdown_ms.terr_sources +=
                terr_sources_start.elapsed().as_secs_f32() * 1000.0;

            let resolution = self.terrain.mesh_resolution();
            let exaggeration = self.terrain.vertical_exaggeration();

            let terr_filter_start = web_time::Instant::now();
            let mut visible_tile_ids: Vec<rustial_math::TileId> =
                Vec::with_capacity(tile_data.len());
            // Pre-filter: skip materialising a TerrainTaskInput (which clones
            // a ~256 KB elevation grid) for tiles whose result is already
            // cached or in-flight.  Single biggest engine_update win during
            // fly-through with 3D terrain enabled.
            let mut inputs: Vec<TerrainTaskInput> = Vec::new();
            let mut tiles_total: u32 = 0;
            {
                let pipeline = self.async_pipeline.as_ref().expect("checked above");
                for (tile, generation) in tile_data {
                    visible_tile_ids.push(tile);
                    tiles_total += 1;
                    let key = crate::async_data::TerrainCacheKey {
                        tile,
                        generation,
                        resolution,
                    };
                    if pipeline.terrain_known(&key) {
                        continue;
                    }
                    // Also pre-check the per-frame async-dispatch budget so
                    // we don't perform the ~256 KB elevation-grid clone for
                    // tiles whose dispatch will be deferred anyway.  Before
                    // this guard, a burst of 100+ unknown tiles in one frame
                    // produced ~25 MB of wasted cloning and dominated the
                    // `terr_filter` budget bucket (peaks of 50–60 ms).
                    if !dispatch_budget.would_admit(crate::async_data::AsyncTaskKind::Terrain) {
                        break;
                    }
                    let elevation_source_tile = self.terrain.elevation_source_tile_for(tile);
                    let elevation_region = self.terrain.elevation_region_for(tile);
                    let elevation = self.terrain.elevation_grid_for_dispatch(tile);
                    inputs.push(TerrainTaskInput {
                        tile,
                        elevation_source_tile,
                        elevation_region,
                        elevation,
                        resolution,
                        vertical_exaggeration: exaggeration,
                        generation,
                    });
                }
            }

            let tiles_dispatched = inputs.len() as u32;
            let pipeline = self.async_pipeline.as_mut().expect("checked above");
            for input in inputs {
                pipeline.dispatch_terrain_with_budget(input, Some(&mut dispatch_budget));
            }
            self.pending_engine_update_breakdown_ms.terr_filter +=
                terr_filter_start.elapsed().as_secs_f32() * 1000.0;
            self.pending_engine_update_breakdown_ms.terr_tiles_total += tiles_total;
            self.pending_engine_update_breakdown_ms
                .terr_tiles_dispatched += tiles_dispatched;

            let terr_prune_start = web_time::Instant::now();
            pipeline.prune_terrain(&visible_tile_ids);
            self.pending_engine_update_breakdown_ms.terr_prune +=
                terr_prune_start.elapsed().as_secs_f32() * 1000.0;
        }
        self.pending_engine_update_breakdown_ms.sel_terrain +=
            sel_terrain_start.elapsed().as_secs_f32() * 1000.0;

        // -- Vector layer dispatch ------------------------------------------
        let sel_vector_start = web_time::Instant::now();
        let camera_projection = self.camera.projection();
        let camera_meters_per_pixel = self.camera.meters_per_pixel();
        let mut active_layer_ids = Vec::new();
        let vec_refresh_start = web_time::Instant::now();
        let streamed_changes = self.refresh_streamed_vector_layer_features();
        self.pending_engine_update_breakdown_ms.vec_refresh +=
            vec_refresh_start.elapsed().as_secs_f32() * 1000.0;
        let vec_dispatch_start = web_time::Instant::now();
        // Pending local-layer generation updates collected during the loop below
        // and applied after (to avoid a simultaneous mut borrow of self while
        // self.layers is borrowed immutably by the iterator).
        let mut local_gen_updates: Vec<(String, u64)> = Vec::new();
        // tile_features and tile_provenance are NOT stored here — they are
        // built lazily in the dispatch loop only when features_changed or
        // dirty_tiles is non-empty.  Building them eagerly every frame was the
        // dominant cost of the vector_dispatch budget (O(n_features) deep
        // clone of all tile geometries on every static frame).
        let mut streamed_bucket_inputs = Vec::new();
        // Cache per-source feature-state snapshots for this dispatch pass.
        // Multiple layers can share one source; without this cache each layer
        // would rebuild the same filtered HashMap clone.
        let mut feature_state_snapshot_cache: HashMap<
            String,
            Arc<HashMap<FeatureStateId, FeatureState>>,
        > = HashMap::new();
        // Cache per-source generation lookups for this dispatch pass.
        let mut feature_state_generation_cache: HashMap<String, u64> = HashMap::new();

        for layer in self.layers.iter() {
            if !layer.visible() || layer.kind() != LayerKind::Vector {
                continue;
            }
            if let Some(vector_layer) = layer.as_any().downcast_ref::<VectorLayer>() {
                let layer_id = vector_layer
                    .query_layer_id
                    .as_deref()
                    .unwrap_or(vector_layer.name())
                    .to_owned();
                active_layer_ids.push(layer_id.clone());

                let features_changed = streamed_changes
                    .get(
                        vector_layer
                            .query_layer_id
                            .as_deref()
                            .unwrap_or(vector_layer.name()),
                    )
                    .copied()
                    .unwrap_or(false)
                    || self.dirty_streamed_symbol_layers.contains(
                        vector_layer
                            .query_layer_id
                            .as_deref()
                            .unwrap_or(vector_layer.name()),
                    );

                let is_streamed_layer = vector_layer
                    .query_source_id
                    .as_ref()
                    .is_some_and(|source_id| self.streamed_vector_sources.contains_key(source_id));

                if is_streamed_layer {
                    let dirty_tiles: Vec<TileId> = self
                        .dirty_streamed_symbol_tiles
                        .get(&layer_id)
                        .into_iter()
                        .flat_map(|tiles| tiles.iter().copied())
                        .collect();
                    let feature_state_driven = vector_layer.style.is_feature_state_driven();
                    let tile_feature_state_generations: HashMap<TileId, u64> = HashMap::new();
                    let feature_state_generation = if feature_state_driven {
                        feature_state_generation_for_source_cached(
                            self,
                            vector_layer.query_source_id.as_deref(),
                            &mut feature_state_generation_cache,
                        )
                    } else {
                        0
                    };
                    let base_needs_dispatch = features_changed || !dirty_tiles.is_empty();
                    let missing_output_bucket = if feature_state_driven && !base_needs_dispatch {
                        // Only feature-state-driven layers need this extra
                        // cache-miss probe when no dirty/changed signal fired.
                        // If the layer is already dirty/changed, skip the
                        // costly per-payload scan and dispatch directly.
                        let elevation_fingerprint = super::vector_elevation_context_fingerprint(
                            &self.terrain,
                            &mut self.vector_elevation_context_cache,
                            &layer_id,
                            vector_layer.data_generation(),
                            &vector_layer.features,
                        );
                        self.streamed_vector_query_payloads
                            .get(&layer_id)
                            .is_some_and(|payloads| {
                                let pipeline = self.async_pipeline.as_ref().expect("checked above");
                                payloads.iter().any(|payload| {
                                    let key = crate::async_data::VectorBucketKey {
                                        layer_id: layer_id.clone(),
                                        tile: payload.tile,
                                        data_generation: payload.fingerprint,
                                        feature_state_generation: tile_feature_state_generations
                                            .get(&payload.tile)
                                            .copied()
                                            .unwrap_or(feature_state_generation),
                                        elevation_fingerprint,
                                        projection: camera_projection,
                                    };
                                    !pipeline.vector_bucket_known(&key)
                                })
                            })
                    } else {
                        false
                    };
                    let needs_dispatch = base_needs_dispatch || missing_output_bucket;
                    if !needs_dispatch {
                        continue;
                    }
                    if !dispatch_budget.would_admit(crate::async_data::AsyncTaskKind::VectorBucket)
                    {
                        dispatch_budget.defer(crate::async_data::AsyncTaskKind::VectorBucket);
                        continue;
                    }
                    let (terrain_samples, fallback_to_flat, elevation_fingerprint) =
                        super::vector_elevation_context_owned(
                            &self.terrain,
                            &mut self.vector_elevation_context_cache,
                            &layer_id,
                            vector_layer.data_generation(),
                            &vector_layer.features,
                        );
                    let feature_state = if feature_state_driven {
                        feature_state_snapshot_for_source_cached(
                            &self.feature_state,
                            vector_layer.query_source_id.as_deref(),
                            &mut feature_state_snapshot_cache,
                        )
                    } else {
                        None
                    };
                    streamed_bucket_inputs.push(StreamedVectorBucketDispatchInput {
                        layer_id,
                        style: vector_layer.style.clone(),
                        query_source_id: vector_layer.query_source_id.clone(),
                        query_source_layer: vector_layer.query_source_layer.clone(),
                        dirty_tiles,
                        terrain_samples,
                        fallback_to_flat,
                        elevation_fingerprint,
                        refresh_missing_tiles: features_changed || missing_output_bucket,
                        feature_state_generation,
                        tile_feature_state_generations,
                        feature_state,
                    });
                    continue;
                }

                let vl_gen = vector_layer.data_generation();
                let local_features_changed = {
                    let last_gen = self
                        .local_vector_dispatch_generations
                        .get(vector_layer.name())
                        .copied()
                        .unwrap_or(u64::MAX);
                    if vl_gen != last_gen {
                        local_gen_updates.push((vector_layer.name().to_owned(), vl_gen));
                        true
                    } else {
                        features_changed
                    }
                };
                let elevation_fingerprint = super::vector_elevation_context_fingerprint(
                    &self.terrain,
                    &mut self.vector_elevation_context_cache,
                    &layer_id,
                    vl_gen,
                    &vector_layer.features,
                );
                let data_gen = self
                    .async_pipeline
                    .as_mut()
                    .expect("checked above")
                    .layer_generation(&layer_id, local_features_changed);
                let feature_state_source_id = vector_layer
                    .query_source_id
                    .as_deref()
                    .unwrap_or(vector_layer.name());
                let key = VectorCacheKey {
                    layer_id: layer_id.clone(),
                    data_generation: data_gen,
                    feature_state_generation: if vector_layer.style.is_feature_state_driven() {
                        feature_state_generation_for_source_cached(
                            self,
                            Some(feature_state_source_id),
                            &mut feature_state_generation_cache,
                        )
                    } else {
                        0
                    },
                    elevation_fingerprint,
                    projection: camera_projection,
                };
                if self
                    .async_pipeline
                    .as_ref()
                    .expect("checked above")
                    .vector_known(&key)
                {
                    continue;
                }
                if !dispatch_budget.would_admit(crate::async_data::AsyncTaskKind::Vector) {
                    dispatch_budget.defer(crate::async_data::AsyncTaskKind::Vector);
                    continue;
                }
                let (terrain_samples, fallback_to_flat, _) = super::vector_elevation_context_owned(
                    &self.terrain,
                    &mut self.vector_elevation_context_cache,
                    &layer_id,
                    vl_gen,
                    &vector_layer.features,
                );
                self.async_pipeline
                    .as_mut()
                    .expect("checked above")
                    .dispatch_vector_with_budget(
                        VectorTaskInput {
                            cache_key: key,
                            features: Arc::clone(&vector_layer.features),
                            style: vector_layer.style.clone(),
                            feature_state: if vector_layer.style.is_feature_state_driven() {
                                feature_state_snapshot_for_source_cached(
                                    &self.feature_state,
                                    Some(feature_state_source_id),
                                    &mut feature_state_snapshot_cache,
                                )
                            } else {
                                None
                            },
                            query_layer_id: Some(layer_id.clone()),
                            query_source_id: Some(feature_state_source_id.to_owned()),
                            query_source_layer: vector_layer.query_source_layer.clone(),
                            feature_provenance: Arc::clone(&vector_layer.feature_provenance),
                            projection: camera_projection,
                            meters_per_pixel: camera_meters_per_pixel,
                            terrain_samples,
                            fallback_to_flat,
                        },
                        Some(&mut dispatch_budget),
                    );
            }
        }

        // Commit local-layer generation tracking now that self.layers is no
        // longer borrowed by the iterator above.
        for (name, gen) in local_gen_updates {
            self.local_vector_dispatch_generations.insert(name, gen);
        }
        // Prune entries for layers that no longer exist; without this the map
        // grows unboundedly when layers are dynamically added and removed.
        let active_local_names: std::collections::HashSet<String> = self
            .layers
            .iter()
            .filter(|l| l.visible() && l.kind() == LayerKind::Vector)
            .filter_map(|l| l.as_any().downcast_ref::<VectorLayer>())
            .filter(|vl| {
                !vl.query_source_id
                    .as_ref()
                    .is_some_and(|sid| self.streamed_vector_sources.contains_key(sid))
            })
            .map(|vl| vl.name().to_owned())
            .collect();
        self.local_vector_dispatch_generations
            .retain(|name, _| active_local_names.contains(name));

        // -- Model layer collection (synchronous, lightweight) ---------------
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

        // -- Dispatch streamed vector buckets through the pipeline -----------
        let pipeline = self.async_pipeline.as_mut().expect("checked above");

        for StreamedVectorBucketDispatchInput {
            layer_id,
            style,
            query_source_id,
            query_source_layer,
            dirty_tiles,
            terrain_samples,
            fallback_to_flat,
            elevation_fingerprint,
            refresh_missing_tiles,
            feature_state_generation,
            tile_feature_state_generations,
            feature_state,
        } in streamed_bucket_inputs
        {
            let data_gen = pipeline.layer_generation(&layer_id, false);

            if refresh_missing_tiles {
                let payloads = self
                    .streamed_vector_query_payloads
                    .get(&layer_id)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let mut missing_tiles = HashSet::new();
                for payload in payloads {
                    let key = crate::async_data::VectorBucketKey {
                        layer_id: layer_id.clone(),
                        tile: payload.tile,
                        data_generation: payload.fingerprint,
                        feature_state_generation: tile_feature_state_generations
                            .get(&payload.tile)
                            .copied()
                            .unwrap_or(feature_state_generation),
                        elevation_fingerprint,
                        projection: camera_projection,
                    };
                    if !pipeline.vector_bucket_known(&key) {
                        missing_tiles.insert(payload.tile);
                    }
                }
                if missing_tiles.is_empty() {
                    self.dirty_streamed_symbol_layers.remove(&layer_id);
                    self.dirty_streamed_symbol_tiles.remove(&layer_id);
                    continue;
                }
                let (tile_features, tile_provenance, tile_fingerprints) =
                    StreamedPayloadView::new(payloads)
                        .rebuild_tile_buckets_for_tiles(Some(&missing_tiles));
                pipeline.evict_vector_buckets(
                    &layer_id,
                    &missing_tiles.iter().copied().collect::<Vec<_>>(),
                );
                pipeline.dispatch_vector_buckets_with_budget(
                    &layer_id,
                    data_gen,
                    camera_projection,
                    camera_meters_per_pixel,
                    &style,
                    &tile_features,
                    query_source_id.as_deref(),
                    query_source_layer.as_deref(),
                    &tile_provenance,
                    &tile_fingerprints,
                    &terrain_samples,
                    elevation_fingerprint,
                    feature_state_generation,
                    &tile_feature_state_generations,
                    feature_state,
                    fallback_to_flat,
                    Some(&mut dispatch_budget),
                );
                self.dirty_streamed_symbol_layers.remove(&layer_id);
                self.dirty_streamed_symbol_tiles.remove(&layer_id);
                continue;
            }

            if dirty_tiles.is_empty() {
                // Nothing changed, nothing dirty — skip all work for this layer.
                continue;
            }

            pipeline.evict_vector_buckets(&layer_id, &dirty_tiles);
            let dirty_tile_set: HashSet<TileId> = dirty_tiles.iter().copied().collect();
            let (dirty_tile_features, dirty_tile_provenance, dirty_tile_fingerprints) =
                StreamedPayloadView::from_optional(
                    self.streamed_vector_query_payloads
                        .get(&layer_id)
                        .map(Vec::as_slice),
                )
                .rebuild_tile_buckets_for_tiles(Some(&dirty_tile_set));
            pipeline.dispatch_vector_buckets_with_budget(
                &layer_id,
                data_gen,
                camera_projection,
                camera_meters_per_pixel,
                &style,
                &dirty_tile_features,
                query_source_id.as_deref(),
                query_source_layer.as_deref(),
                &dirty_tile_provenance,
                &dirty_tile_fingerprints,
                &terrain_samples,
                elevation_fingerprint,
                feature_state_generation,
                &tile_feature_state_generations,
                feature_state,
                fallback_to_flat,
                Some(&mut dispatch_budget),
            );
            self.dirty_streamed_symbol_tiles.remove(&layer_id);
        }

        pipeline.prune_vectors(&active_layer_ids);
        pipeline.prune_vector_buckets(&active_layer_ids);

        // Evict stale entries from the elevation-context cache for layers that
        // are no longer active so removed layers don't keep their feature data alive.
        let active_set: std::collections::HashSet<&str> =
            active_layer_ids.iter().map(String::as_str).collect();
        self.vector_elevation_context_cache
            .retain(|k, _| active_set.contains(k.as_str()));

        // Finish the coordinator frame for async dispatch.
        self.request_coordinator.finish_frame();
        self.record_async_dispatch_budget(&dispatch_budget);
        self.refresh_async_pending_budget_counts();
        self.pending_engine_update_breakdown_ms.vec_dispatch +=
            vec_dispatch_start.elapsed().as_secs_f32() * 1000.0;
        self.pending_engine_update_breakdown_ms.sel_vector +=
            sel_vector_start.elapsed().as_secs_f32() * 1000.0;
    }

    /// Poll all pending async tasks and update frame output with completed
    /// results.  Runs symbol placement on the main thread using pre-computed
    /// collision boxes from completed vector tasks.
    pub(super) fn poll_completed_results(&mut self, dt_seconds: f64) {
        use crate::layers::VectorRenderMode;

        if self.async_pipeline.is_none() {
            return;
        }

        // Step 1: Poll pending tasks.
        let poll_start = web_time::Instant::now();
        {
            let pipeline = self.async_pipeline.as_mut().expect("checked above");
            pipeline.poll_terrain();
            pipeline.poll_vector();
            pipeline.poll_vector_buckets();
            pipeline.poll_decodes();
        }
        self.refresh_async_pending_budget_counts();
        self.pending_engine_update_breakdown_ms.cache_poll +=
            poll_start.elapsed().as_secs_f32() * 1000.0;

        // Step 1a: Promote completed background MVT decodes into tile layers.
        let decode_promote_start = web_time::Instant::now();
        {
            let decoded = self
                .async_pipeline
                .as_mut()
                .expect("checked above")
                .take_decoded_tiles();
            if !decoded.is_empty() {
                use crate::layer::LayerKind;
                use crate::layers::TileLayer;
                let tile_layer_count = self
                    .layers
                    .iter()
                    .filter(|layer| layer.kind() == LayerKind::Tile)
                    .count();
                if tile_layer_count == 1 {
                    for layer in self.layers.iter_mut() {
                        if let Some(tile_layer) = layer.as_any_mut().downcast_mut::<TileLayer>() {
                            // Single tile layer: hand over decoded payloads once
                            // without cloning the full response vector.
                            tile_layer.promote_decoded(decoded);
                            break;
                        }
                    }
                } else if tile_layer_count > 1 {
                    let last = tile_layer_count - 1;
                    let mut decoded_owned = Some(decoded);
                    let mut tile_layer_position = 0usize;
                    for layer in self.layers.iter_mut() {
                        if let Some(tile_layer) = layer.as_any_mut().downcast_mut::<TileLayer>() {
                            if tile_layer_position == last {
                                // Move the original payload into the final
                                // layer to avoid one redundant full clone.
                                tile_layer.promote_decoded(
                                    decoded_owned
                                        .take()
                                        .expect("decoded payload available for final tile layer"),
                                );
                            } else {
                                tile_layer.promote_decoded(
                                    decoded_owned
                                        .as_ref()
                                        .expect("decoded payload retained for clone")
                                        .clone(),
                                );
                            }
                            tile_layer_position += 1;
                        }
                    }
                }
            }
        }
        self.pending_engine_update_breakdown_ms.cache_decode_promote +=
            decode_promote_start.elapsed().as_secs_f32() * 1000.0;

        // Step 1b: Collect terrain results from the async pipeline.
        //
        // The pipeline bumps a monotonic `terrain_cache_version` on every
        // mutation (insert, prune, retain). On stable frames the version is
        // unchanged and we keep the existing `Arc<Vec<TerrainMeshData>>`
        // instead of re-cloning ~100 meshes (~50 KB each) per frame, which
        // was a 25 ms `cache` outlier on the `bevy_flyto_terrain` capture.
        let terrain_collect_start = web_time::Instant::now();
        {
            let pipeline = self.async_pipeline.as_ref().expect("checked above");
            let version = pipeline.terrain_cache_version();
            if version != self.last_terrain_cache_version {
                let (terrain_meshes, hillshade_rasters) = pipeline.collect_all_terrain();
                // The previous Arc<Vec<…>> values may hold the sole
                // strong references to ~150 hillshade buffers (≈ 38 MB
                // total).  Dropping them on the main thread produced
                // 50–75 ms `cache.terr` outliers because Windows' free
                // path is slow for medium-sized buffers.  Hand the old
                // Arcs to a background thread to keep the hot path on
                // budget; the worker thread runs the cascade of frees.
                let old_meshes =
                    std::mem::replace(&mut self.terrain_meshes, Arc::new(terrain_meshes));
                let old_hs =
                    std::mem::replace(&mut self.hillshade_rasters, Arc::new(hillshade_rasters));
                crate::background_drop::defer_drop((old_meshes, old_hs));
                self.last_terrain_cache_version = version;
            }
        }
        self.pending_engine_update_breakdown_ms.cache_terrain +=
            terrain_collect_start.elapsed().as_secs_f32() * 1000.0;

        // Step 2: Gather vector cache keys from layers (immutable borrow of self).
        let vector_collect_start = web_time::Instant::now();
        let camera_projection = self.camera.projection();
        let mut vector_cache_keys = Vec::new();
        let mut streamed_bucket_collect_specs: Vec<StreamedBucketCollectSpec> = Vec::new();
        let mut had_symbol_layer = false;
        let mut layer_ids: Vec<(String, u64, u64)> = Vec::new();
        // Reuse per-source generation values while gathering collect specs.
        let mut feature_state_generation_cache: HashMap<String, u64> = HashMap::new();

        for layer in self.layers.iter() {
            if !layer.visible() {
                continue;
            }
            if let Some(vector_layer) = layer.as_any().downcast_ref::<crate::layers::VectorLayer>()
            {
                let layer_id = vector_layer
                    .query_layer_id
                    .as_deref()
                    .unwrap_or(vector_layer.name())
                    .to_owned();
                let is_streamed_layer = vector_layer
                    .query_source_id
                    .as_ref()
                    .is_some_and(|source_id| self.streamed_vector_sources.contains_key(source_id));
                if is_streamed_layer {
                    let elevation_fingerprint = super::vector_elevation_context_fingerprint(
                        &self.terrain,
                        &mut self.vector_elevation_context_cache,
                        &layer_id,
                        vector_layer.data_generation(),
                        &vector_layer.features,
                    );
                    let visible_tiles: Vec<(TileId, u64)> = self
                        .streamed_vector_query_payloads
                        .get(&layer_id)
                        .into_iter()
                        .flat_map(|payloads| {
                            payloads
                                .iter()
                                .map(|payload| (payload.tile, payload.fingerprint))
                        })
                        .collect();
                    let tile_feature_state_generations: HashMap<TileId, u64> = HashMap::new();
                    let feature_state_generation = if vector_layer.style.is_feature_state_driven() {
                        feature_state_generation_for_source_cached(
                            self,
                            vector_layer.query_source_id.as_deref(),
                            &mut feature_state_generation_cache,
                        )
                    } else {
                        0
                    };
                    streamed_bucket_collect_specs.push((
                        layer_id.clone(),
                        elevation_fingerprint,
                        feature_state_generation,
                        tile_feature_state_generations,
                        visible_tiles,
                    ));
                } else {
                    let elevation_fingerprint = super::vector_elevation_context_fingerprint(
                        &self.terrain,
                        &mut self.vector_elevation_context_cache,
                        &layer_id,
                        vector_layer.data_generation(),
                        &vector_layer.features,
                    );
                    layer_ids.push((
                        layer_id,
                        elevation_fingerprint,
                        if vector_layer.style.is_feature_state_driven() {
                            let source_id = vector_layer
                                .query_source_id
                                .as_deref()
                                .unwrap_or(vector_layer.name());
                            feature_state_generation_for_source_cached(
                                self,
                                Some(source_id),
                                &mut feature_state_generation_cache,
                            )
                        } else {
                            0
                        },
                    ));
                }
                had_symbol_layer =
                    had_symbol_layer || vector_layer.style.render_mode == VectorRenderMode::Symbol;
            }
        }

        // Step 3: Resolve generation keys and collect results via pipeline.
        {
            let pipeline = self.async_pipeline.as_mut().expect("checked above");
            for (layer_id, elevation_fingerprint, feature_state_generation) in &layer_ids {
                let data_gen = pipeline.layer_generation(layer_id, false);
                vector_cache_keys.push(VectorCacheKey {
                    layer_id: layer_id.clone(),
                    data_generation: data_gen,
                    feature_state_generation: *feature_state_generation,
                    elevation_fingerprint: *elevation_fingerprint,
                    projection: camera_projection,
                });
            }
        }

        let vector_collect_signature = compute_vector_collect_signature(
            &vector_cache_keys,
            &streamed_bucket_collect_specs,
            camera_projection,
        );
        let symbol_candidates = {
            let pipeline = self.async_pipeline.as_ref().expect("checked above");
            let vector_cache_version = pipeline.vector_cache_version();
            if vector_cache_version != self.last_vector_cache_version
                || vector_collect_signature != self.last_vector_collect_signature
            {
                let mut out = pipeline.collect_vectors(&vector_cache_keys);
                for (
                    layer_id,
                    elevation_fingerprint,
                    feature_state_generation,
                    tile_feature_state_generations,
                    visible_tiles,
                ) in &streamed_bucket_collect_specs
                {
                    let (meshes, candidates) = pipeline.collect_vector_buckets(
                        layer_id,
                        *elevation_fingerprint,
                        *feature_state_generation,
                        tile_feature_state_generations,
                        camera_projection,
                        visible_tiles,
                    );
                    out.0.extend(meshes);
                    out.1.extend(candidates);
                }
                self.vector_meshes = Arc::new(out.0);
                self.vector_symbol_candidates = Arc::new(out.1);
                self.last_vector_cache_version = vector_cache_version;
                self.last_vector_collect_signature = vector_collect_signature;
            }
            Arc::clone(&self.vector_symbol_candidates)
        };
        let hosted_label_candidates = self.hosted_label_symbol_candidates();
        self.pending_engine_update_breakdown_ms.cache_vector +=
            vector_collect_start.elapsed().as_secs_f32() * 1000.0;

        // Step 4: Symbol placement on the main thread.
        let symbol_start = web_time::Instant::now();
        if had_symbol_layer || !symbol_candidates.is_empty() || !hosted_label_candidates.is_empty()
        {
            let meters_per_pixel = self.camera.meters_per_pixel();
            let placed = self.symbol_placement.place_candidate_slices(
                &[
                    symbol_candidates.as_ref().as_slice(),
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
        self.pending_engine_update_breakdown_ms.cache_symbol +=
            symbol_start.elapsed().as_secs_f32() * 1000.0;
    }
}

fn feature_state_snapshot_for_source(
    feature_state: &HashMap<FeatureStateId, FeatureState>,
    source_id: Option<&str>,
) -> Option<Arc<HashMap<FeatureStateId, FeatureState>>> {
    let source_id = source_id?;
    Some(Arc::new(
        feature_state
            .iter()
            .filter(|(id, _)| id.source_id == source_id)
            .map(|(id, state)| (id.clone(), state.clone()))
            .collect(),
    ))
}

fn feature_state_snapshot_for_source_cached(
    feature_state: &HashMap<FeatureStateId, FeatureState>,
    source_id: Option<&str>,
    cache: &mut HashMap<String, Arc<HashMap<FeatureStateId, FeatureState>>>,
) -> Option<Arc<HashMap<FeatureStateId, FeatureState>>> {
    let source_id = source_id?;
    if let Some(snapshot) = cache.get(source_id) {
        return Some(Arc::clone(snapshot));
    }
    let snapshot = feature_state_snapshot_for_source(feature_state, Some(source_id))?;
    cache.insert(source_id.to_owned(), Arc::clone(&snapshot));
    Some(snapshot)
}

fn feature_state_generation_for_source_cached(
    state: &MapState,
    source_id: Option<&str>,
    cache: &mut HashMap<String, u64>,
) -> u64 {
    let Some(source_id) = source_id else {
        return 0;
    };
    if let Some(generation) = cache.get(source_id) {
        return *generation;
    }
    let generation = state.feature_state_generation_for_source(Some(source_id));
    cache.insert(source_id.to_owned(), generation);
    generation
}
