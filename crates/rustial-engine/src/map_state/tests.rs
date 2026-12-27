use super::*;

#[cfg(test)]
#[allow(clippy::module_inception)]
mod tests {
    use super::*;
    use crate::async_data::{
        CoveringTaskOutput, DataTaskPool, DataTaskResultReceiver, MvtDecodeOutput,
        TerrainTaskOutput, ThreadDataTaskPool, VectorTaskOutput,
    };
    use crate::expression::{BoolExpression, Expression};
    use crate::geometry::{Feature, FeatureCollection, Geometry, LineString, Point, PropertyValue};
    use crate::layers::{
        BackgroundLayer, MapLabel, ModelLayer, TileLayer, VectorEditBatch, VectorFeatureEdit,
        VectorLayer, VectorStyle,
    };
    use crate::models::{
        ModelAsset, ModelGeometry, ModelGeometryId, ModelMaterialId, ModelNode, ModelNodeId,
        ModelPlacement, ModelPrimitive, ModelScene, ModelSceneId, PbrMaterial,
    };
    use crate::style::{
        CircleStyleLayer, FillStyleLayer, GeoJsonSource, LightConfig, MapStyle, StyleDocument,
        StyleLayer, StyleSource, SymbolStyleLayer, VectorTileSource,
    };
    use crate::tiles::tile_manager::TileSelectionConfig;
    use crate::tiles::tile_source::{
        TileData, TileError, TileResponse, TileSource, VectorTileData,
    };
    use rustial_math::TileId;
    use std::collections::HashMap as StdHashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    fn approx_eq(a: f64, b: f64) {
        assert!((a - b).abs() <= 1e-6, "expected {a} ~= {b}");
    }

    #[test]
    fn hosted_labels_are_placed_by_sync_and_async_updates() {
        fn label() -> MapLabel {
            let mut label = MapLabel::new("pin-1", GeoCoord::from_lat_lon(51.5, -0.12), "Pinned");
            label.occluded_opacity = 0.4;
            label
        }

        let mut sync_state = MapState::new();
        sync_state.set_viewport(800, 600);
        sync_state.set_camera_target(GeoCoord::from_lat_lon(51.5, -0.12));
        sync_state.set_camera_distance(2_000.0);
        sync_state.set_labels("host-labels", vec![label()]).unwrap();
        sync_state.update_with_dt(1.0 / 60.0);
        let sync_symbol = sync_state
            .placed_symbols()
            .iter()
            .find(|symbol| symbol.feature_id == "pin-1")
            .expect("sync update should place the host label");
        assert_eq!(sync_symbol.occluded_opacity, 0.4);

        let mut async_state = MapState::new();
        async_state.set_task_pool(Arc::new(ThreadDataTaskPool::new()));
        async_state.set_viewport(800, 600);
        async_state.set_camera_target(GeoCoord::from_lat_lon(51.5, -0.12));
        async_state.set_camera_distance(2_000.0);
        async_state
            .set_labels("host-labels", vec![label()])
            .unwrap();
        for _ in 0..8 {
            async_state.update_with_dt(1.0 / 60.0);
            if async_state
                .placed_symbols()
                .iter()
                .any(|symbol| symbol.feature_id == "pin-1")
            {
                break;
            }
        }
        let async_symbol = async_state
            .placed_symbols()
            .iter()
            .find(|symbol| symbol.feature_id == "pin-1")
            .expect("async update should place the host label");
        assert_eq!(async_symbol.occluded_opacity, 0.4);
    }

    #[test]
    fn invalid_host_label_update_does_not_replace_valid_layer() {
        let anchor = GeoCoord::from_lat_lon(51.5, -0.12);
        let mut state = MapState::new();
        state
            .set_labels("host-labels", vec![MapLabel::new("pin", anchor, "Pinned")])
            .unwrap();
        let mut invalid = MapLabel::new("pin", anchor, "Invalid");
        invalid.occluded_opacity = 1.1;
        assert!(state.set_labels("host-labels", vec![invalid]).is_err());
        let layer = state
            .layers()
            .iter()
            .find_map(|layer| {
                layer
                    .as_any()
                    .downcast_ref::<crate::layers::MapLabelLayer>()
            })
            .expect("original host label layer");
        assert_eq!(layer.labels()[0].text, "Pinned");
    }

    #[test]
    fn camera_ease_keeps_omitted_center_and_distance_and_interpolates_altitude() {
        let mut map = MapState::new();
        let start = GeoCoord::new(51.0, 179.0, 20.0);
        map.set_camera_target(start);
        map.set_camera_distance(1.0);
        map.try_ease_to(crate::EaseToOptions {
            bearing: Some(1.0),
            duration: 1.0,
            ..Default::default()
        })
        .unwrap();
        map.update_with_dt(0.5);
        assert_eq!(*map.camera().target(), start);
        assert_eq!(map.camera().distance(), 1.0);
        assert!(map.camera().yaw() > 0.0);

        let end = GeoCoord::new(51.0, -179.0, 60.0);
        map.try_ease_to(crate::EaseToOptions {
            center: Some(end),
            duration: 1.0,
            easing: Some(|t| t),
            ..Default::default()
        })
        .unwrap();
        map.update_with_dt(0.5);
        assert_eq!(*map.camera().target(), GeoCoord::new(51.0, -180.0, 40.0));
        map.update_with_dt(0.5);
        assert_eq!(*map.camera().target(), end);
        assert_eq!(map.camera().distance(), 1.0);
        assert!(!map.is_animating());
        assert!(map.prefetch_route().is_none());
    }

    #[test]
    fn computed_lighting_refreshes_when_an_existing_override_changes() {
        let mut map = MapState::new();
        map.update();
        let mut lights = LightConfig::default();
        lights.directional.intensity = 0.25;
        map.set_lights(Some(lights));
        map.update();

        assert_eq!(map.computed_lighting().directional_intensity, 0.25);
        assert!((map.computed_lighting().directional_color[0] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn camera_flight_uses_the_short_dateline_path_at_altitude() {
        for projection in [CameraProjection::WebMercator, CameraProjection::Globe] {
            let mut map = MapState::new();
            map.set_camera_projection(projection);
            map.set_camera_target(GeoCoord::new(51.0, 179.0, 20.0));
            let end = GeoCoord::new(51.0, -179.0, 60.0);
            map.try_fly_to(crate::FlyToOptions {
                center: Some(end),
                duration: Some(1.0),
                easing: Some(|t| t),
                ..Default::default()
            })
            .unwrap();
            map.update_camera(0.5);
            approx_eq(map.camera().target().lon.abs(), 180.0);
            approx_eq(map.camera().target().lat, 51.0);
            approx_eq(map.camera().target().alt, 40.0);
            map.update_camera(0.5);
            assert_eq!(*map.camera().target(), end);
            assert!(map.prefetch_route().is_none());

            map.try_fly_to(crate::FlyToOptions {
                center: Some(GeoCoord { alt: 100.0, ..end }),
                easing: Some(|t| t),
                ..Default::default()
            })
            .unwrap();
            assert!(map.is_animating());
            assert!(map.prefetch_route().is_none());
            let view = map.compute_view_fingerprint();
            map.update_camera(0.25);
            approx_eq(map.camera().target().alt, 80.0);
            assert_ne!(map.compute_view_fingerprint(), view);
        }
    }

    #[test]
    fn camera_rotation_replaces_flight_and_preserves_the_displayed_orbit() {
        let mut map = MapState::new();
        map.set_camera_target(GeoCoord::new(51.0, 17.0, 70.0));
        map.set_camera_yaw(std::f64::consts::PI - 0.05);
        map.try_fly_to(crate::FlyToOptions {
            center: Some(GeoCoord::new(50.0, 18.0, 100.0)),
            duration: Some(10.0),
            ..Default::default()
        })
        .unwrap();
        map.update_camera(0.25);
        assert!(map.prefetch_route().is_some());
        let target = *map.camera().target();
        let distance = map.camera().distance();
        assert!(map.animate_rotate(f64::NAN, 1.0).is_err());
        assert!(map.animator().is_flying());
        assert!(map
            .try_jump_to(GeoCoord::new(0.0, 0.0, 0.0), 0.0, None, None)
            .is_err());
        assert_eq!(*map.camera().target(), target);
        let yaw = -std::f64::consts::PI + 0.1;
        map.animate_rotate(yaw, 10.0).unwrap();
        assert!(map.prefetch_route().is_none());
        map.update_with_dt(0.01);
        assert!(map.camera().yaw() > std::f64::consts::PI - 0.05);
        assert!(map.camera().pitch() > 0.0);
        map.update_with_dt(2.0);
        assert!(!map.is_animating());
        approx_eq(map.camera().yaw(), yaw);
        approx_eq(map.camera().pitch(), crate::camera::MAX_GROUND_PITCH);
        assert_eq!(*map.camera().target(), target);
        assert_eq!(map.camera().distance(), distance);

        map.try_ease_to(crate::EaseToOptions {
            bearing: Some(2.0),
            duration: 1.0,
            ..Default::default()
        })
        .unwrap();
        map.handle_input(InputEvent::pan(10.0, 0.0));
        assert!(!map.is_animating());
    }

    #[test]
    fn camera_zero_refresh_preserves_motion_and_stop_preserves_manual_route() {
        let mut map = MapState::new();
        let route = vec![GeoCoord::new(0.0, 0.0, 30.0), GeoCoord::new(0.0, 1.0, 60.0)];
        map.set_camera_target(route[0]);
        map.set_prefetch_route(route.clone());
        map.update_camera(0.1);
        map.try_ease_to(crate::EaseToOptions {
            bearing: Some(1.0),
            center: Some(route[1]),
            zoom: Some(8.0),
            duration: 1.0,
            ..Default::default()
        })
        .unwrap();
        map.update_camera(0.25);
        let target = *map.camera().target();
        let yaw = map.camera().yaw();
        let delta = map.camera_zoom_delta;
        let samples = map.camera_motion_samples.len();
        assert_ne!(delta, 0.0);
        map.update_camera(0.0);
        assert_eq!(map.camera_zoom_delta, delta);
        assert_eq!(map.camera_motion_samples.len(), samples);
        assert_eq!(*map.camera().target(), target);
        assert_eq!(map.camera().yaw(), yaw);
        assert!(map.is_animating());
        map.stop_camera_animation();
        map.update_camera(1.0);
        assert_eq!(*map.camera().target(), target);
        assert_eq!(map.prefetch_route(), Some(route.as_slice()));

        map.try_fly_to(crate::FlyToOptions {
            center: Some(route[1]),
            duration: Some(0.0),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(*map.camera().target(), route[1]);
        assert!(!map.is_animating());
    }

    struct StaticVectorTileSource {
        queued: Mutex<Vec<rustial_math::TileId>>,
        response: TileResponse,
    }

    struct PatternVectorTileSource {
        queued: Mutex<Vec<rustial_math::TileId>>,
    }

    #[derive(Clone, Default)]
    struct RecordingTileSource {
        requested: Arc<Mutex<Vec<rustial_math::TileId>>>,
    }

    #[derive(Default)]
    struct CountingTaskPool {
        vector_spawns: Arc<AtomicUsize>,
    }

    impl CountingTaskPool {
        fn new() -> Self {
            Self {
                vector_spawns: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn vector_spawn_count(&self) -> usize {
            self.vector_spawns.load(Ordering::SeqCst)
        }
    }

    impl RecordingTileSource {
        fn requested_ids(&self) -> Vec<rustial_math::TileId> {
            self.requested.lock().unwrap().clone()
        }
    }

    #[test]
    fn map_state_applies_atomic_vector_feature_edits() {
        let mut state = MapState::new();
        let mut properties = HashMap::new();
        properties.insert(
            "id".to_owned(),
            PropertyValue::String("feature-a".to_owned()),
        );
        state.push_layer(Box::new(VectorLayer::new(
            "editable",
            FeatureCollection {
                features: vec![Feature {
                    geometry: Geometry::Point(Point {
                        coord: rustial_math::GeoCoord::from_lat_lon(0.0, 0.0),
                    }),
                    properties,
                }],
            },
            VectorStyle::default(),
        )));

        let summary = state
            .apply_vector_feature_edits(
                "editable",
                &[VectorFeatureEdit::Remove {
                    id: "feature-a".to_owned(),
                }],
            )
            .expect("feature edit commits");
        assert_eq!(summary.removed, 1);
        assert_eq!(state.layers().get(0).expect("layer").name(), "editable");

        let failed = state.apply_vector_feature_edits(
            "editable",
            &[VectorFeatureEdit::Remove {
                id: "missing".to_owned(),
            }],
        );
        assert!(matches!(
            failed,
            Err(crate::layers::VectorFeatureEditError::NotFound { .. })
        ));
    }

    #[test]
    fn map_state_multi_layer_transaction_validates_before_commit() {
        let make_layer = |name: &str, id: &str| {
            let mut properties = HashMap::new();
            properties.insert("id".to_owned(), PropertyValue::String(id.to_owned()));
            Box::new(VectorLayer::new(
                name,
                FeatureCollection {
                    features: vec![Feature {
                        geometry: Geometry::Point(Point {
                            coord: rustial_math::GeoCoord::from_lat_lon(0.0, 0.0),
                        }),
                        properties,
                    }],
                },
                VectorStyle::default(),
            )) as Box<dyn crate::layer::Layer>
        };

        let mut state = MapState::new();
        state.push_layer(make_layer("a", "a1"));
        state.push_layer(make_layer("b", "b1"));
        let revision_before = state.layers_revision;

        let result = state.apply_vector_edits_transaction(&[
            VectorEditBatch {
                layer_name: "a".to_owned(),
                edits: vec![VectorFeatureEdit::Remove {
                    id: "a1".to_owned(),
                }],
            },
            VectorEditBatch {
                layer_name: "b".to_owned(),
                edits: vec![VectorFeatureEdit::Remove {
                    id: "missing".to_owned(),
                }],
            },
        ]);
        assert!(result.is_err());
        assert_eq!(state.layers_revision, revision_before);
        for index in 0..2 {
            let layer = state
                .layers
                .get(index)
                .and_then(|layer| layer.as_any().downcast_ref::<VectorLayer>())
                .expect("vector layer");
            assert_eq!(layer.feature_count(), 1);
        }

        let committed = state
            .apply_vector_edits_transaction(&[
                VectorEditBatch {
                    layer_name: "a".to_owned(),
                    edits: vec![VectorFeatureEdit::Remove {
                        id: "a1".to_owned(),
                    }],
                },
                VectorEditBatch {
                    layer_name: "b".to_owned(),
                    edits: vec![VectorFeatureEdit::Remove {
                        id: "b1".to_owned(),
                    }],
                },
            ])
            .expect("transaction commits");
        assert_eq!(committed.layers.len(), 2);
        assert_eq!(committed.layers_revision_after, revision_before + 1);
    }

    #[test]
    fn map_state_snapshot_restore_round_trip() {
        let mut properties = HashMap::new();
        properties.insert("id".to_owned(), PropertyValue::String("a".to_owned()));
        let mut state = MapState::new();
        state.push_layer(Box::new(VectorLayer::new(
            "editable",
            FeatureCollection {
                features: vec![Feature {
                    geometry: Geometry::Point(Point {
                        coord: rustial_math::GeoCoord::from_lat_lon(0.0, 0.0),
                    }),
                    properties,
                }],
            },
            VectorStyle::default(),
        )));

        let snapshot = state
            .snapshot_vector_layer("editable")
            .expect("snapshot layer");
        state
            .apply_vector_feature_edits(
                "editable",
                &[VectorFeatureEdit::Remove { id: "a".to_owned() }],
            )
            .expect("edit layer");
        state
            .restore_vector_layer("editable", &snapshot)
            .expect("restore layer");

        let layer = state
            .layers
            .get(0)
            .and_then(|layer| layer.as_any().downcast_ref::<VectorLayer>())
            .expect("vector layer");
        assert_eq!(layer.feature_count(), 1);
    }

    impl TileSource for RecordingTileSource {
        fn request(&self, id: rustial_math::TileId) {
            self.requested.lock().unwrap().push(id);
        }

        fn request_many(&self, ids: &[rustial_math::TileId]) {
            self.requested.lock().unwrap().extend_from_slice(ids);
        }

        fn poll(&self) -> Vec<(rustial_math::TileId, Result<TileResponse, TileError>)> {
            Vec::new()
        }
    }

    #[test]
    fn frame_budget_diagnostics_are_recorded_and_exported() {
        let mut state = MapState::new();
        let config = FrameBudgetConfig {
            target_frame_seconds: 1.0 / 30.0,
            engine_update_budget_seconds: 10.0,
            max_async_tasks_per_frame: 3,
            max_pending_terrain_tasks: 4,
            max_pending_vector_tasks: 5,
            max_pending_vector_bucket_tasks: 6,
            max_pending_decode_tasks: 7,
            ..FrameBudgetConfig::default()
        };
        state.set_frame_budget_config(config);

        state.update();

        let diagnostics = *state.frame_budget_diagnostics();
        assert_eq!(
            diagnostics.target_frame_seconds,
            config.target_frame_seconds
        );
        assert_eq!(
            diagnostics.engine_update_budget_seconds,
            config.engine_update_budget_seconds
        );
        assert!(diagnostics.engine_update_seconds >= 0.0);
        assert!(!diagnostics.engine_update_over_budget);
        assert_eq!(state.frame_output().frame_budget, diagnostics);
    }

    #[test]
    fn engine_update_warning_threshold_is_frame_target() {
        let state = MapState::new();

        approx_eq(
            state.engine_update_warn_threshold_seconds(),
            state.frame_budget_config().target_frame_seconds,
        );
    }

    #[test]
    fn minor_engine_budget_miss_stays_diagnostic_only() {
        let mut state = MapState::new();
        let config = *state.frame_budget_config();
        let elapsed = (config.engine_update_budget_seconds + config.target_frame_seconds) * 0.5;

        state.begin_frame_budget_diagnostics();
        state.finish_frame_budget_diagnostics(elapsed);

        assert!(state.frame_budget_diagnostics().engine_update_over_budget);
        assert_eq!(state.last_over_budget_log_instant, None);
        assert_eq!(state.suppressed_over_budget_frames, 0);
    }

    #[test]
    fn frame_target_miss_arms_warning_throttle() {
        let mut state = MapState::new();
        let elapsed = state.frame_budget_config().target_frame_seconds + 0.001;

        // Single isolated hitch must NOT arm the WARN throttle — only
        // sustained over-budget activity should produce a log.
        state.begin_frame_budget_diagnostics();
        state.finish_frame_budget_diagnostics(elapsed);
        assert!(state.frame_budget_diagnostics().engine_update_over_budget);
        assert_eq!(state.last_over_budget_log_instant, None);

        // Three over-budget frames within the rolling window arm the WARN.
        state.begin_frame_budget_diagnostics();
        state.finish_frame_budget_diagnostics(elapsed);
        state.begin_frame_budget_diagnostics();
        state.finish_frame_budget_diagnostics(elapsed);

        assert!(state.frame_budget_diagnostics().engine_update_over_budget);
        assert!(state.last_over_budget_log_instant.is_some());
    }

    #[test]
    fn default_engine_update_budget_matches_frame_target() {
        let config = FrameBudgetConfig::default();
        approx_eq(config.engine_update_budget_seconds, 0.016);
        approx_eq(config.target_frame_seconds, 1.0 / 60.0);
    }

    #[test]
    fn engine_update_breakdown_unaccounted_is_residual_only() {
        let breakdown = EngineUpdateBreakdownMs {
            camera: 1.0,
            selection: 2.0,
            request: 0.5,
            cache: 0.25,
            terrain: 1.5,
            vector: 0.75,
            overlays: 0.1,
            placeholders: 0.05,
            style: 0.02,
            atmosphere: 0.3,
            finalize: 0.08,
            ..EngineUpdateBreakdownMs::default()
        };
        let total_ms = breakdown.frame_accounted() + 1.25;
        approx_eq(f64::from(breakdown.unaccounted(total_ms)), 1.25);
        approx_eq(f64::from(breakdown.pipeline_accounted()), 5.0);
    }

    #[test]
    fn idle_stationary_async_update_skips_expensive_stages() {
        let source = RecordingTileSource::default();
        let mut state = MapState::new();
        state.set_task_pool(Arc::new(ThreadDataTaskPool::new()));
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(51.5, -0.12));
        state.set_camera_distance(10_000.0);
        state.push_layer(Box::new(TileLayer::new(
            "raster",
            Box::new(source.clone()),
            256,
        )));

        for _ in 0..8 {
            state.update();
        }

        for _ in 0..12 {
            state.update();
            let breakdown = state.frame_budget_diagnostics().engine_update_breakdown_ms;
            assert!(
                breakdown.sel_tile < 0.01,
                "idle frame should skip tile-layer selection (got {:.4}ms)",
                breakdown.sel_tile
            );
            assert!(
                breakdown.atmosphere < 0.01,
                "idle frame should skip atmosphere recompute (got {:.4}ms)",
                breakdown.atmosphere
            );
            assert!(
                breakdown.overlays < 0.01,
                "idle frame should skip overlay collect (got {:.4}ms)",
                breakdown.overlays
            );
            assert!(
                !state.frame_budget_diagnostics().engine_update_over_budget,
                "idle stationary frame should stay within default engine budget"
            );
        }
    }

    fn inset_bounds(bounds: WorldBounds, inset: f64) -> WorldBounds {
        WorldBounds::new(
            WorldCoord::new(
                bounds.min.position.x + inset,
                bounds.min.position.y + inset,
                0.0,
            ),
            WorldCoord::new(
                bounds.max.position.x - inset,
                bounds.max.position.y - inset,
                0.0,
            ),
        )
    }

    /// Fails every requested tile on the next poll and counts the requests.
    #[derive(Clone, Default)]
    struct FailingTileSource {
        requests: Arc<AtomicUsize>,
        queued: Arc<Mutex<Vec<TileId>>>,
    }

    impl FailingTileSource {
        fn request_count(&self) -> usize {
            self.requests.load(Ordering::SeqCst)
        }
    }

    impl TileSource for FailingTileSource {
        fn request(&self, id: TileId) {
            self.requests.fetch_add(1, Ordering::SeqCst);
            self.queued.lock().unwrap().push(id);
        }

        fn poll(&self) -> Vec<(TileId, Result<TileResponse, TileError>)> {
            std::mem::take(&mut *self.queued.lock().unwrap())
                .into_iter()
                .map(|id| (id, Err(TileError::Network("HTTP 403".into()))))
                .collect()
        }
    }

    #[test]
    fn stationary_map_retries_failed_tiles_once_backoff_elapses() {
        let source = FailingTileSource::default();
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(51.5, -0.12));
        state.set_camera_distance(10_000.0);
        state.push_layer(Box::new(TileLayer::new(
            "raster",
            Box::new(source.clone()),
            256,
        )));

        for _ in 0..8 {
            state.update();
        }
        let first_attempts = source.request_count();
        assert!(first_attempts > 0);

        // Every request failed, so nothing is in flight and the still map
        // must not re-request while the backoff runs.
        for _ in 0..4 {
            state.update();
        }
        assert_eq!(source.request_count(), first_attempts);

        std::thread::sleep(
            crate::tiles::tile_retry::BASE_RETRY_DELAY + std::time::Duration::from_millis(50),
        );
        state.update();
        assert!(
            source.request_count() > first_attempts,
            "a due retry must be issued without camera movement"
        );

        // The retry fails too and backs off again instead of storming.
        for _ in 0..6 {
            state.update();
        }
        let settled = source.request_count();
        for _ in 0..4 {
            state.update();
        }
        assert_eq!(source.request_count(), settled);
    }

    /// Records elevation requests and answers them only when told to.
    #[derive(Clone, Default)]
    struct DeferredElevationSource {
        requested: Arc<Mutex<Vec<TileId>>>,
        ready: Arc<Mutex<Vec<TileId>>>,
    }

    impl DeferredElevationSource {
        fn request_count(&self) -> usize {
            self.requested.lock().unwrap().len()
        }

        fn respond_to_requests(&self) {
            let requested = self.requested.lock().unwrap().clone();
            self.ready.lock().unwrap().extend(requested);
        }
    }

    impl crate::terrain::ElevationSource for DeferredElevationSource {
        fn request(&self, id: TileId) {
            self.requested.lock().unwrap().push(id);
        }

        fn poll(
            &self,
        ) -> Vec<(
            TileId,
            Result<rustial_math::ElevationGrid, crate::terrain::TerrainError>,
        )> {
            std::mem::take(&mut *self.ready.lock().unwrap())
                .into_iter()
                .map(|id| (id, Ok(rustial_math::ElevationGrid::flat(id, 4, 4))))
                .collect()
        }
    }

    #[test]
    fn stationary_map_builds_terrain_enabled_after_it_settled() {
        let elevation = DeferredElevationSource::default();
        let mut state = MapState::with_terrain(
            TerrainConfig {
                enabled: false,
                source: Box::new(elevation.clone()),
                ..TerrainConfig::default()
            },
            64,
        );
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(51.5, -0.12));
        state.set_camera_distance(10_000.0);
        for _ in 0..8 {
            state.update();
        }

        state.terrain_mut().set_enabled(true);
        state.update();
        assert!(
            elevation.request_count() > 0,
            "enabling terrain on a still camera must request elevation"
        );

        // The DEM answers only after the map has had time to go idle.
        for _ in 0..8 {
            state.update();
        }
        elevation.respond_to_requests();
        state.update();
        let meshes = state.terrain_meshes();
        assert!(
            !meshes.is_empty() && meshes.iter().all(|mesh| mesh.generation > 0),
            "late elevation responses must reach the terrain meshes"
        );
    }

    fn tile_center_geo(tile: TileId) -> GeoCoord {
        let bounds = rustial_math::tile_bounds_world(&tile);
        let center = WorldCoord::new(
            (bounds.min.position.x + bounds.max.position.x) * 0.5,
            (bounds.min.position.y + bounds.max.position.y) * 0.5,
            0.0,
        );
        WebMercator::unproject(&center)
    }

    fn bounds_contains(bounds: &WorldBounds, world: &WorldCoord) -> bool {
        world.position.x >= bounds.min.position.x
            && world.position.x <= bounds.max.position.x
            && world.position.y >= bounds.min.position.y
            && world.position.y <= bounds.max.position.y
    }

    impl DataTaskPool for CountingTaskPool {
        fn spawn_terrain(
            &self,
            task: Box<dyn FnOnce() -> TerrainTaskOutput + Send + 'static>,
        ) -> Box<dyn DataTaskResultReceiver<TerrainTaskOutput>> {
            ThreadDataTaskPool::new().spawn_terrain(task)
        }

        fn spawn_vector(
            &self,
            task: Box<dyn FnOnce() -> VectorTaskOutput + Send + 'static>,
        ) -> Box<dyn DataTaskResultReceiver<VectorTaskOutput>> {
            self.vector_spawns.fetch_add(1, Ordering::SeqCst);
            ThreadDataTaskPool::new().spawn_vector(task)
        }

        fn spawn_decode(
            &self,
            task: Box<dyn FnOnce() -> MvtDecodeOutput + Send + 'static>,
        ) -> Box<dyn DataTaskResultReceiver<MvtDecodeOutput>> {
            ThreadDataTaskPool::new().spawn_decode(task)
        }

        fn spawn_covering(
            &self,
            task: Box<dyn FnOnce() -> CoveringTaskOutput + Send + 'static>,
        ) -> Box<dyn DataTaskResultReceiver<CoveringTaskOutput>> {
            ThreadDataTaskPool::new().spawn_covering(task)
        }
    }

    impl StaticVectorTileSource {
        fn new(layers: StdHashMap<String, FeatureCollection>) -> Self {
            Self {
                queued: Mutex::new(Vec::new()),
                response: TileResponse::from_data(TileData::Vector(VectorTileData::new(layers))),
            }
        }
    }

    impl PatternVectorTileSource {
        fn new() -> Self {
            Self {
                queued: Mutex::new(Vec::new()),
            }
        }
    }

    #[test]
    fn viewport_bounds_cover_dense_hits_for_steep_perspective() {
        let mut state = MapState::new();
        state.set_viewport(1280, 720);
        state.set_camera_target(GeoCoord::from_lat_lon(46.4182, 7.9210));
        state.set_camera_distance(19_132.0);
        state.set_camera_pitch(68.0_f64.to_radians());
        state.set_camera_yaw(0.0_f64.to_radians());
        state.update_camera(1.0 / 60.0);

        let bounds = *state.viewport_bounds();
        let cam = state.camera();
        let mut hit_count = 0usize;

        for (sx, sy) in viewport_sample_points(1280.0, 720.0) {
            if let Some(geo) = cam.screen_to_geo(sx, sy) {
                let world = WebMercator::project_clamped(&geo);
                assert!(
                    bounds_contains(&bounds, &world),
                    "viewport bounds missed sampled hit at ({sx:.1}, {sy:.1})",
                );
                hit_count += 1;
            }
        }

        assert!(
            hit_count > 0,
            "expected steep camera to intersect the ground plane"
        );
    }

    #[test]
    fn tilted_orthographic_raster_covers_viewport_within_draw_budget() {
        const BUDGET: usize = 48;
        let target = GeoCoord::from_lat_lon(46.4182, 7.9210);
        for use_async in [false, true] {
            let mut state = MapState::new();
            if use_async {
                state.set_task_pool(Arc::new(ThreadDataTaskPool::new()));
            }
            state.set_viewport(1920, 1080);
            state.set_camera_mode(CameraMode::Orthographic);
            state.set_camera_target(target);
            state.set_camera_distance(300.0);
            state.set_camera_yaw(37.0_f64.to_radians());
            state.set_camera_pitch(85.0_f64.to_radians());
            state.push_layer(Box::new(TileLayer::new_with_selection_config(
                "raster",
                Box::new(RecordingTileSource::default()),
                256,
                TileSelectionConfig {
                    max_visible_per_frame: BUDGET,
                    source_min_zoom: 12,
                    source_max_zoom: 18,
                    ..TileSelectionConfig::default()
                },
            )));
            state.update();

            let tiles: HashSet<_> = state
                .visible_tiles()
                .iter()
                .map(|tile| tile.target)
                .collect();
            assert!(tiles.len() <= BUDGET);
            assert!(tiles.contains(&rustial_math::geo_to_tile(&target, 18).tile_id()));
            assert!(tiles.iter().any(|tile| tile.zoom < 18));
            assert!(tiles.iter().all(|tile| (12..=18).contains(&tile.zoom)));
            for (x, y) in viewport_sample_points(1920.0, 1080.0) {
                let mut tile = rustial_math::geo_to_tile(
                    &state.camera().screen_to_geo(x, y).expect("ground hit"),
                    18,
                )
                .tile_id();
                while !tiles.contains(&tile) {
                    tile = tile.parent().unwrap_or_else(|| {
                        panic!("uncovered parallel ground sample ({x}, {y}), async={use_async}")
                    });
                }
            }
        }
    }

    #[test]
    fn tilted_perspective_raster_preserves_coverage_within_each_layer_budget() {
        const WIDTH: u32 = 1920;
        const HEIGHT: u32 = 1080;
        for use_async in [false, true] {
            let mut state = MapState::new();
            state.set_coordinator_config(CoordinatorConfig {
                global_request_budget: 0,
                ..CoordinatorConfig::default()
            });
            if use_async {
                state.set_task_pool(Arc::new(ThreadDataTaskPool::new()));
            }
            state.set_viewport(WIDTH, HEIGHT);
            state.set_camera_distance(300.0);
            state.set_camera_yaw(37.0_f64.to_radians());
            state.set_camera_pitch(73.0_f64.to_radians());
            let layers = [
                ("base", 256, 48, 48, 12, 18),
                ("overlay", 48, 32, 16, 0, 15),
            ];
            for (name, cache, draw_budget, _, min_zoom, max_zoom) in layers {
                let source = StaticVectorTileSource {
                    queued: Mutex::default(),
                    response: TileResponse::from_data(
                        dummy_raster_tile_data().expect("raster tile data"),
                    ),
                };
                state.push_layer(Box::new(TileLayer::new_with_selection_config(
                    name,
                    Box::new(source),
                    cache,
                    TileSelectionConfig {
                        visible_tile_budget: 128,
                        max_visible_per_frame: draw_budget,
                        max_requests_per_frame: 128,
                        source_min_zoom: min_zoom,
                        source_max_zoom: max_zoom,
                        ..TileSelectionConfig::default()
                    },
                )));
            }

            for lon in [7.921, 8.921] {
                state.set_camera_target(GeoCoord::from_lat_lon(46.4182, lon));
                state.update();
                let vp = state.camera().absolute_view_projection_matrix();
                let samples: Vec<_> = viewport_sample_points(f64::from(WIDTH), f64::from(HEIGHT))
                    .into_iter()
                    .filter_map(|(x, y)| {
                        let hit = state.camera().screen_to_world_on_ground(x, y)?;
                        let clip = vp * hit.position.extend(1.0);
                        (clip.w > 0.0 && (0.0..=clip.w).contains(&clip.z)).then_some((
                            x,
                            y,
                            WebMercator::unproject(&hit),
                        ))
                    })
                    .collect();
                assert!(samples.len() >= 28);
                let assert_covers = |name: &str, tiles: &HashSet<TileId>, max_zoom| {
                    for &(x, y, geo) in &samples {
                        let mut tile = rustial_math::geo_to_tile(&geo, max_zoom).tile_id();
                        while !tiles.contains(&tile) {
                            tile = tile.parent().unwrap_or_else(|| {
                                panic!(
                                    "uncovered ground ({x}, {y}) in {name}, lon={lon}, async={use_async}"
                                )
                            });
                        }
                    }
                };
                for (layer, (_, _, _, budget, min_zoom, max_zoom)) in
                    state.layers.iter().zip(layers)
                {
                    let layer = layer.as_any().downcast_ref::<TileLayer>().unwrap();
                    let tiles = layer.desired_tiles();
                    assert!(
                        tiles.len() <= budget,
                        "tile budget exceeded in {}, async={use_async}: {} > {budget}",
                        layer.name(),
                        tiles.len(),
                    );
                    assert!(tiles
                        .iter()
                        .all(|tile| (min_zoom..=max_zoom).contains(&tile.zoom)));
                    assert_covers(layer.name(), tiles, max_zoom);
                    assert!(tiles.iter().any(|tile| tile.zoom == max_zoom));
                    assert!(tiles.iter().any(|tile| tile.zoom < max_zoom));
                }
                state.update();
                let drawn = state
                    .frame_output()
                    .tiles
                    .iter()
                    .filter(|tile| tile.data.as_ref().and_then(TileData::as_raster).is_some())
                    .map(|tile| tile.target)
                    .collect();
                assert_covers("composited raster", &drawn, rustial_math::MAX_ZOOM);
            }
        }
    }

    #[test]
    fn perspective_raster_cover_is_limited_to_tilted_views() {
        let mut state = MapState::new();
        state.set_viewport(640, 480);
        state.set_camera_mode(CameraMode::Perspective);
        state.set_camera_pitch(0.0);
        state.update_camera(1.0 / 60.0);
        assert!(state.raster_cover_view().is_none());

        state.set_camera_pitch(45.0_f64.to_radians());
        state.update_camera(1.0 / 60.0);
        assert!(state.raster_cover_view().is_some());
    }

    #[test]
    fn viewport_bounds_cover_dense_hits_for_pitched_orthographic() {
        let mut state = MapState::new();
        state.set_viewport(1280, 720);
        state.set_camera_mode(CameraMode::Orthographic);
        state.set_camera_target(GeoCoord::from_lat_lon(46.4182, 7.9210));
        state.set_camera_distance(19_132.0);
        state.set_camera_yaw(0.0);
        state.set_camera_pitch(60.0_f64.to_radians());
        state.update_camera(1.0 / 60.0);

        // Every ground point the pitched parallel view can see must fall inside
        // the selection bounds. The pre-refactor orthographic branch ignored
        // pitch and returned a fixed top-down box, so the near/far ground fell
        // outside the bounds and the basemap rendered as a cropped band.
        let bounds = *state.viewport_bounds();
        let cam = state.camera();
        let mut hit_count = 0usize;
        for (sx, sy) in viewport_sample_points(1280.0, 720.0) {
            if let Some(geo) = cam.screen_to_geo(sx, sy) {
                let world = WebMercator::project_clamped(&geo);
                assert!(
                    bounds_contains(&bounds, &world),
                    "orthographic viewport bounds missed sampled hit at ({sx:.1}, {sy:.1})",
                );
                hit_count += 1;
            }
        }
        assert!(
            hit_count > 0,
            "expected pitched orthographic camera to intersect the ground plane"
        );

        // Pitch must enlarge the footprint versus a top-down parallel view.
        let pitched_area = (bounds.max.position.x - bounds.min.position.x)
            * (bounds.max.position.y - bounds.min.position.y);

        state.set_camera_pitch(0.0);
        state.update_camera(1.0 / 60.0);
        let flat = *state.viewport_bounds();
        let flat_area = (flat.max.position.x - flat.min.position.x)
            * (flat.max.position.y - flat.min.position.y);

        assert!(
            pitched_area > flat_area * 1.3,
            "pitched orthographic footprint ({pitched_area:.0}) should exceed the \
             top-down footprint ({flat_area:.0})",
        );
    }

    impl TileSource for StaticVectorTileSource {
        fn request(&self, id: rustial_math::TileId) {
            self.queued.lock().expect("queued ids").push(id);
        }

        fn poll(&self) -> Vec<(rustial_math::TileId, Result<TileResponse, TileError>)> {
            let queued = std::mem::take(&mut *self.queued.lock().expect("queued ids"));
            queued
                .into_iter()
                .map(|id| (id, Ok(self.response.clone())))
                .collect()
        }
    }

    impl TileSource for PatternVectorTileSource {
        fn request(&self, id: rustial_math::TileId) {
            self.queued.lock().expect("queued ids").push(id);
        }

        fn poll(&self) -> Vec<(rustial_math::TileId, Result<TileResponse, TileError>)> {
            let queued = std::mem::take(&mut *self.queued.lock().expect("queued ids"));
            queued
                .into_iter()
                .map(|id| {
                    let label = if id.x % 2 == 0 { "Alpha" } else { "Echo" };
                    let mut properties = StdHashMap::new();
                    properties.insert(
                        "name".to_string(),
                        crate::geometry::PropertyValue::String(label.to_string()),
                    );
                    let feature = Feature {
                        geometry: Geometry::Point(Point {
                            coord: GeoCoord::from_lat_lon(51.5, -0.12),
                        }),
                        properties,
                    };
                    let mut layers = StdHashMap::new();
                    layers.insert(
                        "labels".to_string(),
                        FeatureCollection {
                            features: vec![feature],
                        },
                    );
                    (
                        id,
                        Ok(TileResponse::from_data(TileData::Vector(
                            VectorTileData::new(layers),
                        ))),
                    )
                })
                .collect()
        }
    }

    fn dummy_asset() -> ModelAsset {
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
                    texcoords: Vec::new(),
                    colors: Vec::new(),
                    indices: vec![0, 1, 2],
                    material: ModelMaterialId::new(0),
                }],
            }],
            vec![PbrMaterial::default()],
            Vec::new(),
            glam::DMat4::IDENTITY,
        )
        .expect("valid dummy model asset")
    }

    fn dummy_placement(position: GeoCoord) -> ModelPlacement {
        ModelPlacement::new(dummy_asset(), position)
    }

    fn point_feature_collection(coord: GeoCoord) -> FeatureCollection {
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point { coord }),
                properties: Default::default(),
            }],
        }
    }

    fn state_driven_line_layer() -> VectorLayer {
        let mut properties = StdHashMap::new();
        properties.insert("id".to_owned(), PropertyValue::String("edge:1".to_owned()));
        let features = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![
                        GeoCoord::from_lat_lon(51.5, -0.1201),
                        GeoCoord::from_lat_lon(51.5, -0.1199),
                    ],
                }),
                properties,
            }],
        };

        let mut style = VectorStyle::line([0.1, 0.1, 0.1, 1.0], 1.0);
        style.stroke_color_expr = Some(Expression::Case {
            branches: vec![(
                BoolExpression::GetState {
                    key: "selected".to_owned(),
                    fallback: false,
                },
                [0.2, 0.5, 1.0, 1.0],
            )],
            fallback: [0.1, 0.1, 0.1, 1.0],
        });
        VectorLayer::new("network", features, style)
            .with_query_metadata(Some("network".to_owned()), Some("network".to_owned()))
    }

    fn placed_symbol_for_tile(
        layer_id: &str,
        tile: TileId,
        feature_id: &str,
        text: Option<&str>,
        icon: Option<&str>,
    ) -> PlacedSymbol {
        let anchor = GeoCoord::from_lat_lon(0.0, 0.0);
        let world = CameraProjection::WebMercator.project(&anchor);
        PlacedSymbol {
            id: format!("sym-{feature_id}"),
            layer_id: Some(layer_id.to_owned()),
            source_id: Some("streamed".to_owned()),
            source_layer: Some("labels".to_owned()),
            source_tile: Some(tile),
            feature_id: feature_id.to_owned(),
            feature_index: 0,
            placement: crate::symbols::SymbolPlacement::Point,
            anchor,
            world_anchor: [world.position.x, world.position.y, world.position.z],
            text: text.map(ToOwned::to_owned),
            icon_image: icon.map(ToOwned::to_owned),
            font_stack: "Test Sans".to_owned(),
            cross_tile_id: feature_id.to_owned(),
            rotation_rad: 0.0,
            collision_box: crate::symbols::SymbolCollisionBox {
                min: [world.position.x - 10.0, world.position.y - 10.0],
                max: [world.position.x + 10.0, world.position.y + 10.0],
            },
            anchor_mode: crate::symbols::SymbolAnchor::Center,
            writing_mode: crate::symbols::SymbolWritingMode::Horizontal,
            offset_px: [0.0, 0.0],
            radial_offset: None,
            text_max_width: None,
            text_line_height: None,
            text_letter_spacing: None,
            icon_text_fit: crate::symbols::SymbolIconTextFit::None,
            icon_text_fit_padding: [0.0, 0.0, 0.0, 0.0],
            size_px: 16.0,
            fill_color: [1.0, 1.0, 1.0, 1.0],
            halo_color: [0.0, 0.0, 0.0, 1.0],
            occluded_opacity: 0.0,
            opacity: 1.0,
            visible: true,
            glyph_quads: Vec::new(),
        }
    }

    fn labeled_point_feature_collection(coord: GeoCoord, label: &str) -> FeatureCollection {
        let mut properties = StdHashMap::new();
        properties.insert(
            "name".to_string(),
            crate::geometry::PropertyValue::String(label.to_string()),
        );
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point { coord }),
                properties,
            }],
        }
    }

    fn point_collection(lat: f64, lon: f64) -> FeatureCollection {
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::from_lat_lon(lat, lon),
                }),
                properties: Default::default(),
            }],
        }
    }

    #[test]
    fn streamed_vector_style_source_populates_runtime_vector_layer_from_visible_tiles() {
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        let mut source_layers = StdHashMap::new();
        source_layers.insert("poi".to_string(), point_feature_collection(target));

        let mut circle = CircleStyleLayer::new("poi-circles", "streamed");
        circle.source_layer = Some("poi".to_string());

        let mut document = StyleDocument::new();
        document
            .add_source(
                "streamed",
                StyleSource::VectorTile(
                    VectorTileSource::streamed(move || {
                        Box::new(StaticVectorTileSource::new(source_layers.clone()))
                    })
                    .with_selection(TileSelectionConfig {
                        visible_tile_budget: 1,
                        ..Default::default()
                    }),
                ),
            )
            .expect("source added");
        document
            .add_layer(StyleLayer::Circle(circle))
            .expect("layer added");

        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");

        state.update();
        state.update();

        let vector_layer = state
            .layers()
            .iter()
            .find_map(|layer| layer.as_any().downcast_ref::<VectorLayer>())
            .expect("vector layer");
        assert_eq!(vector_layer.features.len(), 1);
        assert!(
            !state.vector_meshes().is_empty(),
            "streamed vector tiles should feed the vector renderer path"
        );
    }

    #[test]
    fn streamed_vector_style_source_respects_source_layer_selection() {
        let roads_coord = GeoCoord::from_lat_lon(51.5005, -0.12);
        let poi_coord = GeoCoord::from_lat_lon(51.5, -0.12);
        let mut source_layers = StdHashMap::new();
        source_layers.insert("roads".to_string(), point_feature_collection(roads_coord));
        source_layers.insert("poi".to_string(), point_feature_collection(poi_coord));

        let mut circle = CircleStyleLayer::new("poi-circles", "streamed");
        circle.source_layer = Some("poi".to_string());

        let mut document = StyleDocument::new();
        document
            .add_source(
                "streamed",
                StyleSource::VectorTile(
                    VectorTileSource::streamed(move || {
                        Box::new(StaticVectorTileSource::new(source_layers.clone()))
                    })
                    .with_selection(TileSelectionConfig {
                        visible_tile_budget: 1,
                        ..Default::default()
                    }),
                ),
            )
            .expect("source added");
        document
            .add_layer(StyleLayer::Circle(circle))
            .expect("layer added");

        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(poi_coord);
        state.set_camera_distance(1_000.0);
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");

        state.update();
        state.update();

        let vector_layer = state
            .layers()
            .iter()
            .find_map(|layer| layer.as_any().downcast_ref::<VectorLayer>())
            .expect("vector layer");
        assert_eq!(vector_layer.features.len(), 1);
        match &vector_layer.features.features[0].geometry {
            Geometry::Point(point) => {
                assert!((point.coord.lat - poi_coord.lat).abs() < 1e-9);
                assert!((point.coord.lon - poi_coord.lon).abs() < 1e-9);
            }
            other => panic!("expected point geometry, got {other:?}"),
        }
    }

    #[test]
    fn streamed_vector_pick_reports_tile_owned_provenance() {
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        let mut source_layers = StdHashMap::new();
        source_layers.insert("poi".to_string(), point_feature_collection(target));

        let mut circle = CircleStyleLayer::new("poi-circles", "streamed");
        circle.source_layer = Some("poi".to_string());

        let mut document = StyleDocument::new();
        document
            .add_source(
                "streamed",
                StyleSource::VectorTile(VectorTileSource::streamed(move || {
                    Box::new(StaticVectorTileSource::new(source_layers.clone()))
                })),
            )
            .expect("source added");
        document
            .add_layer(StyleLayer::Circle(circle))
            .expect("layer added");

        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");

        state.update();
        state.update();

        let result = state.pick(PickQuery::geo(target), PickOptions::new());
        let hit = result.first().expect("streamed vector hit");
        assert_eq!(hit.source_id.as_deref(), Some("streamed"));
        assert_eq!(hit.source_layer.as_deref(), Some("poi"));
        assert!(hit.source_tile.is_some());
    }

    #[test]
    fn streamed_vector_pick_uses_tile_owned_query_payload_when_flattened_layer_features_are_cleared(
    ) {
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        let mut source_layers = StdHashMap::new();
        source_layers.insert("poi".to_string(), point_feature_collection(target));

        let mut circle = CircleStyleLayer::new("poi-circles", "streamed");
        circle.source_layer = Some("poi".to_string());

        let mut document = StyleDocument::new();
        document
            .add_source(
                "streamed",
                StyleSource::VectorTile(VectorTileSource::streamed(move || {
                    Box::new(StaticVectorTileSource::new(source_layers.clone()))
                })),
            )
            .expect("source added");
        document
            .add_layer(StyleLayer::Circle(circle))
            .expect("layer added");

        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");

        state.update();
        state.update();

        let layer = state
            .layers
            .iter_mut()
            .find_map(|layer| layer.as_any_mut().downcast_mut::<VectorLayer>())
            .expect("vector layer");
        layer.set_features_with_provenance(FeatureCollection::default(), Vec::new());

        let result = state.pick(PickQuery::geo(target), PickOptions::new());
        let hit = result
            .first()
            .expect("streamed vector hit from tile-owned payload");
        assert_eq!(hit.source_id.as_deref(), Some("streamed"));
        assert_eq!(hit.source_layer.as_deref(), Some("poi"));
        assert!(hit.source_tile.is_some());
    }

    #[test]
    fn streamed_vector_rendered_query_uses_tile_owned_payload_when_flattened_features_are_cleared()
    {
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        let mut source_layers = StdHashMap::new();
        source_layers.insert("poi".to_string(), point_feature_collection(target));

        let mut circle = CircleStyleLayer::new("poi-circles", "streamed");
        circle.source_layer = Some("poi".to_string());

        let mut document = StyleDocument::new();
        document
            .add_source(
                "streamed",
                StyleSource::VectorTile(VectorTileSource::streamed(move || {
                    Box::new(StaticVectorTileSource::new(source_layers.clone()))
                })),
            )
            .expect("source added");
        document
            .add_layer(StyleLayer::Circle(circle))
            .expect("layer added");

        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");

        state.update();
        state.update();

        let layer = state
            .layers
            .iter_mut()
            .find_map(|layer| layer.as_any_mut().downcast_mut::<VectorLayer>())
            .expect("vector layer");
        layer.set_features_with_provenance(FeatureCollection::default(), Vec::new());

        let features = state.query_rendered_features(PickQuery::geo(target), QueryOptions::new());
        assert_eq!(features.len(), 1);
        assert_eq!(features[0].source_id.as_deref(), Some("streamed"));
        assert_eq!(features[0].source_layer.as_deref(), Some("poi"));
        assert!(features[0].source_tile.is_some());
    }

    #[test]
    fn query_source_features_returns_streamed_tile_features_with_provenance() {
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        let mut source_layers = StdHashMap::new();
        source_layers.insert("poi".to_string(), point_feature_collection(target));
        source_layers.insert(
            "roads".to_string(),
            point_feature_collection(GeoCoord::from_lat_lon(51.5005, -0.12)),
        );

        let mut circle = CircleStyleLayer::new("poi-circles", "streamed");
        circle.source_layer = Some("poi".to_string());

        let mut document = StyleDocument::new();
        document
            .add_source(
                "streamed",
                StyleSource::VectorTile(VectorTileSource::streamed(move || {
                    Box::new(StaticVectorTileSource::new(source_layers.clone()))
                })),
            )
            .expect("source added");
        document
            .add_layer(StyleLayer::Circle(circle))
            .expect("layer added");

        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");

        state.update();
        state.update();

        let features = state.query_source_features("streamed", Some("poi"));
        assert_eq!(features.len(), 1);
        assert_eq!(features[0].source_id.as_deref(), Some("streamed"));
        assert_eq!(features[0].source_layer.as_deref(), Some("poi"));
        assert!(features[0].source_tile.is_some());
    }

    #[test]
    fn streamed_symbol_pick_uses_tile_owned_symbol_payload_when_flattened_features_are_cleared() {
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        let mut source_layers = StdHashMap::new();
        source_layers.insert(
            "labels".to_string(),
            labeled_point_feature_collection(target, "Hello"),
        );

        let mut symbol = SymbolStyleLayer::new("poi-labels", "streamed");
        symbol.source_layer = Some("labels".to_string());
        symbol.text_field = Some("name".to_string().into());

        let mut document = StyleDocument::new();
        document
            .add_source(
                "streamed",
                StyleSource::VectorTile(VectorTileSource::streamed(move || {
                    Box::new(StaticVectorTileSource::new(source_layers.clone()))
                })),
            )
            .expect("source added");
        document
            .add_layer(StyleLayer::Symbol(symbol))
            .expect("layer added");

        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");

        state.update();
        state.update();

        let layer = state
            .layers
            .iter_mut()
            .find_map(|layer| layer.as_any_mut().downcast_mut::<VectorLayer>())
            .expect("vector layer");
        layer.set_features_with_provenance(FeatureCollection::default(), Vec::new());

        let result = state.pick(PickQuery::geo(target), PickOptions::new());
        let hit = result.first().expect("streamed symbol hit");
        assert_eq!(hit.category, HitCategory::Symbol);
        assert!(hit.from_symbol);
        assert_eq!(hit.source_id.as_deref(), Some("streamed"));
        assert_eq!(hit.source_layer.as_deref(), Some("labels"));
        assert!(hit.source_tile.is_some());
    }

    #[test]
    fn streamed_symbol_rendered_query_uses_tile_owned_symbol_payload() {
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        let mut source_layers = StdHashMap::new();
        source_layers.insert(
            "labels".to_string(),
            labeled_point_feature_collection(target, "Hello"),
        );

        let mut symbol = SymbolStyleLayer::new("poi-labels", "streamed");
        symbol.source_layer = Some("labels".to_string());
        symbol.text_field = Some("name".to_string().into());

        let mut document = StyleDocument::new();
        document
            .add_source(
                "streamed",
                StyleSource::VectorTile(VectorTileSource::streamed(move || {
                    Box::new(StaticVectorTileSource::new(source_layers.clone()))
                })),
            )
            .expect("source added");
        document
            .add_layer(StyleLayer::Symbol(symbol))
            .expect("layer added");

        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");

        state.update();
        state.update();

        let layer = state
            .layers
            .iter_mut()
            .find_map(|layer| layer.as_any_mut().downcast_mut::<VectorLayer>())
            .expect("vector layer");
        layer.set_features_with_provenance(FeatureCollection::default(), Vec::new());

        let features = state.query_rendered_features(PickQuery::geo(target), QueryOptions::new());
        assert_eq!(features.len(), 1);
        assert!(features[0].from_symbol);
        assert_eq!(features[0].source_id.as_deref(), Some("streamed"));
        assert_eq!(features[0].source_layer.as_deref(), Some("labels"));
        assert!(features[0].source_tile.is_some());
    }

    #[test]
    fn sync_streamed_symbol_regeneration_uses_tile_owned_payloads_after_flattened_features_are_cleared(
    ) {
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        let mut source_layers = StdHashMap::new();
        source_layers.insert(
            "labels".to_string(),
            labeled_point_feature_collection(target, "Hello"),
        );

        let mut symbol = SymbolStyleLayer::new("poi-labels", "streamed");
        symbol.source_layer = Some("labels".to_string());
        symbol.text_field = Some("name".to_string().into());
        symbol.font_stack = "Test Sans".to_string().into();
        symbol.allow_overlap = true.into();

        let mut document = StyleDocument::new();
        document
            .add_source(
                "streamed",
                StyleSource::VectorTile(VectorTileSource::streamed(move || {
                    Box::new(StaticVectorTileSource::new(source_layers.clone()))
                })),
            )
            .expect("source added");
        document
            .add_layer(StyleLayer::Symbol(symbol))
            .expect("layer added");

        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");

        state.update();
        state.update();
        assert!(
            !state.placed_symbols().is_empty(),
            "initial streamed symbols should be placed"
        );

        let layer = state
            .layers
            .iter_mut()
            .find_map(|layer| layer.as_any_mut().downcast_mut::<VectorLayer>())
            .expect("vector layer");
        layer.set_features_with_provenance(FeatureCollection::default(), Vec::new());

        let removed = state.invalidate_symbol_glyph_dependency("Test Sans", 'H');
        assert_eq!(removed, 1);

        state.update();
        assert!(
            !state.placed_symbols().is_empty(),
            "sync streamed symbols should regenerate from tile-owned payloads after flattened features are cleared"
        );
    }

    #[test]
    fn invalidate_symbol_image_dependency_prunes_only_affected_tile_payloads() {
        let tile_a = TileId::new(4, 8, 8);
        let tile_b = TileId::new(4, 9, 8);

        let mut state = MapState::new();
        state.set_placed_symbols(vec![
            placed_symbol_for_tile("poi-labels", tile_a, "a", Some("A"), Some("marker-a")),
            placed_symbol_for_tile("poi-labels", tile_b, "b", Some("B"), Some("marker-b")),
        ]);
        state.rebuild_symbol_query_payloads();

        let removed = state.invalidate_symbol_image_dependency("marker-a");
        assert_eq!(removed, 1);
        assert_eq!(state.placed_symbols().len(), 1);
        assert_eq!(state.placed_symbols()[0].source_tile, Some(tile_b));
        assert_eq!(
            state
                .streamed_symbol_query_payloads
                .get("poi-labels")
                .expect("payloads")
                .len(),
            1
        );
        assert_eq!(
            state
                .symbol_assets()
                .images()
                .referenced()
                .collect::<Vec<_>>(),
            vec!["marker-b"]
        );
    }

    #[test]
    fn invalidate_symbol_glyph_dependency_prunes_only_matching_tile_payloads() {
        let tile_a = TileId::new(4, 8, 8);
        let tile_b = TileId::new(4, 9, 8);

        let mut state = MapState::new();
        state.set_placed_symbols(vec![
            placed_symbol_for_tile("poi-labels", tile_a, "a", Some("Alpha"), None),
            placed_symbol_for_tile("poi-labels", tile_b, "b", Some("Beta"), None),
        ]);
        state.rebuild_symbol_query_payloads();

        let removed = state.invalidate_symbol_glyph_dependency("Test Sans", 'A');
        assert_eq!(removed, 1);
        assert_eq!(state.placed_symbols().len(), 1);
        assert_eq!(state.placed_symbols()[0].source_tile, Some(tile_b));
        assert!(state
            .symbol_assets()
            .glyphs()
            .requested()
            .all(|glyph| glyph.codepoint != 'A'));
    }

    #[test]
    fn async_symbol_dependency_invalidation_reuses_generation_for_tile_dirty_layer() {
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        let mut source_layers = StdHashMap::new();
        source_layers.insert(
            "labels-a".to_string(),
            labeled_point_feature_collection(target, "Alpha"),
        );
        source_layers.insert(
            "labels-e".to_string(),
            labeled_point_feature_collection(target, "Echo"),
        );

        let mut layer_a = SymbolStyleLayer::new("labels-a", "streamed");
        layer_a.source_layer = Some("labels-a".to_string());
        layer_a.text_field = Some("name".to_string().into());
        layer_a.font_stack = "Test Sans".to_string().into();
        layer_a.allow_overlap = true.into();

        let mut layer_e = SymbolStyleLayer::new("labels-e", "streamed");
        layer_e.source_layer = Some("labels-e".to_string());
        layer_e.text_field = Some("name".to_string().into());
        layer_e.font_stack = "Test Sans".to_string().into();
        layer_e.allow_overlap = true.into();

        let mut document = StyleDocument::new();
        document
            .add_source(
                "streamed",
                StyleSource::VectorTile(VectorTileSource::streamed(move || {
                    Box::new(StaticVectorTileSource::new(source_layers.clone()))
                })),
            )
            .expect("source added");
        document
            .add_layer(StyleLayer::Symbol(layer_a))
            .expect("layer added");
        document
            .add_layer(StyleLayer::Symbol(layer_e))
            .expect("layer added");

        let mut state = MapState::new();
        state.set_task_pool(Arc::new(ThreadDataTaskPool::new()));
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");

        for _ in 0..6 {
            state.update();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        assert!(
            !state.placed_symbols().is_empty(),
            "async symbol placement should complete before invalidation"
        );

        let generation_a_before = vector_layer_data_generation(&state, "labels-a");
        let generation_e_before = vector_layer_data_generation(&state, "labels-e");

        let removed = state.invalidate_symbol_glyph_dependency("Test Sans", 'A');
        assert_eq!(removed, 1);
        assert!(
            !state.dirty_streamed_symbol_layers.contains("labels-a")
                && state.dirty_streamed_symbol_tiles.contains_key("labels-a"),
            "labels-a should be marked tile-dirty after glyph 'A' invalidation"
        );
        assert!(
            !state.dirty_streamed_symbol_layers.contains("labels-e")
                && !state.dirty_streamed_symbol_tiles.contains_key("labels-e"),
            "labels-e should not be affected by glyph 'A' invalidation"
        );

        for _ in 0..6 {
            state.update();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        let generation_a_after = vector_layer_data_generation(&state, "labels-a");
        let generation_e_after = vector_layer_data_generation(&state, "labels-e");

        assert_eq!(generation_a_after, generation_a_before);
        assert_eq!(generation_e_after, generation_e_before);
        assert!(state.dirty_streamed_symbol_layers.is_empty());
        assert!(state.dirty_streamed_symbol_tiles.is_empty());
    }

    #[test]
    fn async_streamed_vector_layers_dispatch_per_tile_bucket_tasks() {
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        let mut source_layers = StdHashMap::new();
        source_layers.insert("poi".to_string(), point_feature_collection(target));

        let mut circle = CircleStyleLayer::new("poi-circles", "streamed");
        circle.source_layer = Some("poi".to_string());

        let mut document = StyleDocument::new();
        document
            .add_source(
                "streamed",
                StyleSource::VectorTile(VectorTileSource::streamed(move || {
                    Box::new(StaticVectorTileSource::new(source_layers.clone()))
                })),
            )
            .expect("source added");
        document
            .add_layer(StyleLayer::Circle(circle))
            .expect("layer added");

        let mut state = MapState::new();
        state.set_task_pool(Arc::new(ThreadDataTaskPool::new()));
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");

        for _ in 0..6 {
            state.update();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        let pipeline = state.async_pipeline.as_ref().expect("async pipeline");
        assert!(
            pipeline.bucket_cache_len() > 0,
            "streamed layers should populate per-tile async buckets"
        );
        assert!(
            !state.vector_meshes().is_empty(),
            "visible bucket meshes should be collected for rendering"
        );
    }

    #[test]
    fn async_local_vector_output_reuses_arc_on_stable_frames() {
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        let pool = Arc::new(CountingTaskPool::new());

        let mut state = MapState::new();
        state.set_task_pool(pool.clone());
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);
        state.push_layer(Box::new(VectorLayer::new(
            "points",
            point_feature_collection(target),
            VectorStyle::default(),
        )));

        for _ in 0..20 {
            state.update();
            if !state.frame_output().vectors.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        let first = state.frame_output().vectors;
        assert!(!first.is_empty(), "async vector output should be ready");
        let spawn_count = pool.vector_spawn_count();

        state.update();
        let second = state.frame_output().vectors;

        assert_eq!(pool.vector_spawn_count(), spawn_count);
        assert!(Arc::ptr_eq(&first, &second));
    }

    fn vector_layer_data_generation(state: &MapState, layer_id: &str) -> u64 {
        state
            .layers()
            .iter()
            .filter_map(|layer| layer.as_any().downcast_ref::<VectorLayer>())
            .find(|layer| layer.query_layer_id.as_deref() == Some(layer_id))
            .expect("styled vector layer")
            .data_generation()
    }

    fn route_legs(count: usize, target: GeoCoord) -> FeatureCollection {
        FeatureCollection {
            features: (0..count)
                .map(|leg| Feature {
                    geometry: Geometry::LineString(LineString {
                        coords: vec![
                            GeoCoord::from_lat_lon(target.lat, target.lon + leg as f64 * 0.001),
                            GeoCoord::from_lat_lon(
                                target.lat,
                                target.lon + (leg + 1) as f64 * 0.001,
                            ),
                        ],
                    }),
                    properties: HashMap::new(),
                })
                .collect(),
        }
    }

    fn settle_async_vectors(state: &mut MapState) -> Arc<Vec<VectorMeshData>> {
        for _ in 0..40 {
            state.update();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        state.frame_output().vectors
    }

    #[test]
    fn async_replaced_same_name_vector_layer_retessellates() {
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        let mut state = MapState::new();
        state.set_task_pool(Arc::new(ThreadDataTaskPool::new()));
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);
        let style = VectorStyle::line([1.0, 0.0, 0.0, 1.0], 2.0);
        state.push_layer(Box::new(VectorLayer::new(
            "route",
            route_legs(1, target),
            style.clone(),
        )));
        let one_leg = settle_async_vectors(&mut state)[0].positions.len();

        let index = state.layers().index_of("route").expect("route layer");
        state.layers_mut().remove(index);
        state.push_layer(Box::new(VectorLayer::new(
            "route",
            route_legs(4, target),
            style,
        )));
        let four_legs = settle_async_vectors(&mut state)[0].positions.len();
        assert_eq!(
            four_legs,
            one_leg * 4,
            "replacement layer must re-tessellate"
        );
    }

    #[test]
    fn async_style_mutation_retessellates_vector_layer() {
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        let mut state = MapState::new();
        state.set_task_pool(Arc::new(ThreadDataTaskPool::new()));
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);
        state.push_layer(Box::new(VectorLayer::new(
            "route",
            route_legs(1, target),
            VectorStyle::line([1.0, 0.0, 0.0, 1.0], 2.0),
        )));
        assert_eq!(
            settle_async_vectors(&mut state)[0].colors[0],
            [1.0, 0.0, 0.0, 1.0]
        );

        let index = state.layers().index_of("route").expect("route layer");
        state
            .layers_mut()
            .get_mut(index)
            .expect("route layer")
            .as_any_mut()
            .downcast_mut::<VectorLayer>()
            .expect("vector layer")
            .style_mut()
            .stroke_color = [0.0, 0.0, 1.0, 1.0];
        assert_eq!(
            settle_async_vectors(&mut state)[0].colors[0],
            [0.0, 0.0, 1.0, 1.0]
        );
    }

    #[test]
    fn repeated_same_feature_state_does_not_respawn_state_driven_vector() {
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        let pool = Arc::new(CountingTaskPool::new());

        let mut state = MapState::new();
        state.set_task_pool(pool.clone());
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);
        state.push_layer(Box::new(state_driven_line_layer()));

        for _ in 0..20 {
            state.update();
            if !state.frame_output().vectors.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(pool.vector_spawn_count(), 1);

        state.set_feature_state_property(
            "network",
            "edge:1",
            "selected",
            PropertyValue::Bool(true),
        );
        for _ in 0..20 {
            state.update();
            if pool.vector_spawn_count() >= 2 && !state.frame_output().vectors.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(pool.vector_spawn_count(), 2);

        state.set_feature_state_property(
            "network",
            "edge:1",
            "selected",
            PropertyValue::Bool(true),
        );
        state.update();

        assert_eq!(pool.vector_spawn_count(), 2);
    }

    #[test]
    fn async_streamed_symbol_regeneration_uses_tile_owned_payloads_after_flattened_features_are_cleared(
    ) {
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        let mut source_layers = StdHashMap::new();
        source_layers.insert(
            "labels".to_string(),
            labeled_point_feature_collection(target, "Hello"),
        );

        let mut symbol = SymbolStyleLayer::new("poi-labels", "streamed");
        symbol.source_layer = Some("labels".to_string());
        symbol.text_field = Some("name".to_string().into());
        symbol.font_stack = "Test Sans".to_string().into();
        symbol.allow_overlap = true.into();

        let mut document = StyleDocument::new();
        document
            .add_source(
                "streamed",
                StyleSource::VectorTile(VectorTileSource::streamed(move || {
                    Box::new(StaticVectorTileSource::new(source_layers.clone()))
                })),
            )
            .expect("source added");
        document
            .add_layer(StyleLayer::Symbol(symbol))
            .expect("layer added");

        let mut state = MapState::new();
        state.set_task_pool(Arc::new(ThreadDataTaskPool::new()));
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");

        for _ in 0..200 {
            state.update();
            std::thread::sleep(std::time::Duration::from_millis(5));
            if state
                .async_pipeline
                .as_ref()
                .is_some_and(|pipeline| !pipeline.has_pending_tasks())
                && !state.placed_symbols().is_empty()
            {
                break;
            }
        }

        assert!(
            !state.placed_symbols().is_empty(),
            "initial async streamed symbols should be placed"
        );

        let layer = state
            .layers
            .iter_mut()
            .find_map(|layer| layer.as_any_mut().downcast_mut::<VectorLayer>())
            .expect("vector layer");
        layer.set_features_with_provenance(FeatureCollection::default(), Vec::new());

        let removed = state.invalidate_symbol_glyph_dependency("Test Sans", 'H');
        assert_eq!(removed, 1);

        for _ in 0..200 {
            state.update();
            std::thread::sleep(std::time::Duration::from_millis(5));
            if state
                .async_pipeline
                .as_ref()
                .is_some_and(|pipeline| !pipeline.has_pending_tasks())
                && !state.placed_symbols().is_empty()
            {
                break;
            }
        }

        assert!(!state.placed_symbols().is_empty(), "async streamed symbols should regenerate from tile-owned payloads after flattened features are cleared");
    }

    #[test]
    fn async_symbol_dependency_invalidation_reissues_only_affected_streamed_buckets() {
        let target = GeoCoord::from_lat_lon(51.5, -0.12);

        let mut symbol = SymbolStyleLayer::new("poi-labels", "streamed");
        symbol.source_layer = Some("labels".to_string());
        symbol.text_field = Some("name".to_string().into());
        symbol.font_stack = "Test Sans".to_string().into();
        symbol.allow_overlap = true.into();

        let mut document = StyleDocument::new();
        document
            .add_source(
                "streamed",
                StyleSource::VectorTile(VectorTileSource::streamed(move || {
                    Box::new(PatternVectorTileSource::new())
                })),
            )
            .expect("source added");
        document
            .add_layer(StyleLayer::Symbol(symbol))
            .expect("layer added");

        let pool = Arc::new(CountingTaskPool::new());
        let mut state = MapState::new();
        state.set_task_pool(pool.clone());
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");

        for _ in 0..200 {
            state.update();
            std::thread::sleep(std::time::Duration::from_millis(5));
            if state
                .async_pipeline
                .as_ref()
                .is_some_and(|pipeline| !pipeline.has_pending_tasks())
                && !state.streamed_symbol_dependency_payloads.is_empty()
            {
                break;
            }
        }

        let mut stable_spawn_frames = 0;
        let mut last_spawn_count = pool.vector_spawn_count();
        for _ in 0..200 {
            state.update();
            std::thread::sleep(std::time::Duration::from_millis(5));
            let current_spawn_count = pool.vector_spawn_count();
            if state
                .async_pipeline
                .as_ref()
                .is_some_and(|pipeline| !pipeline.has_pending_tasks())
                && current_spawn_count == last_spawn_count
            {
                stable_spawn_frames += 1;
                if stable_spawn_frames >= 3 {
                    break;
                }
            } else {
                stable_spawn_frames = 0;
                last_spawn_count = current_spawn_count;
            }
        }

        let affected_tiles = state
            .streamed_symbol_dependency_payloads
            .get("poi-labels")
            .expect("symbol dependency payloads")
            .iter()
            .filter(|payload| {
                payload
                    .dependencies
                    .glyphs
                    .iter()
                    .any(|glyph| glyph.font_stack == "Test Sans" && glyph.codepoint == 'A')
            })
            .count();
        assert!(affected_tiles > 0);

        let spawns_before = pool.vector_spawn_count();
        let removed = state.invalidate_symbol_glyph_dependency("Test Sans", 'A');
        assert_eq!(removed, affected_tiles);
        assert!(state.dirty_streamed_symbol_layers.is_empty());
        assert_eq!(
            state
                .dirty_streamed_symbol_tiles
                .get("poi-labels")
                .map(|tiles| tiles.len())
                .unwrap_or(0),
            affected_tiles
        );

        for _ in 0..200 {
            state.update();
            std::thread::sleep(std::time::Duration::from_millis(5));
            if state
                .async_pipeline
                .as_ref()
                .is_some_and(|pipeline| !pipeline.has_pending_tasks())
                && state.dirty_streamed_symbol_tiles.is_empty()
            {
                break;
            }
        }

        assert_eq!(pool.vector_spawn_count() - spawns_before, affected_tiles);
        assert!(state.dirty_streamed_symbol_tiles.is_empty());
    }

    #[test]
    fn map_state_reports_style_source_usage() {
        let mut document = StyleDocument::new();
        document
            .add_source(
                "places",
                StyleSource::GeoJson(GeoJsonSource::new(point_collection(0.0, 0.0))),
            )
            .expect("source added");
        document
            .add_layer(StyleLayer::Fill(FillStyleLayer::new("fill", "places")))
            .expect("layer added");

        let mut state = MapState::new();
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");

        assert!(state.style_source_is_used("places"));
        assert_eq!(state.style_layer_ids_using_source("places"), vec!["fill"]);
        assert!(!state.style_source_is_used("missing"));
    }

    #[test]
    fn map_state_can_reload_style_source() {
        let mut document = StyleDocument::new();
        document
            .add_source(
                "places",
                StyleSource::GeoJson(GeoJsonSource::new(point_collection(0.0, 0.0))),
            )
            .expect("source added");
        document
            .add_layer(StyleLayer::Fill(FillStyleLayer::new("fill", "places")))
            .expect("layer added");

        let mut state = MapState::new();
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");

        let changed = state
            .reload_style_source(
                "places",
                StyleSource::GeoJson(GeoJsonSource::new(point_collection(1.0, 2.0))),
            )
            .expect("reload style source");
        assert!(changed);
        assert!(state.style_source_is_used("places"));
    }

    #[test]
    fn resolve_feature_style_uses_feature_state() {
        use crate::geometry::PropertyValue;
        use crate::Expression;

        // Build a style document with a fill layer whose outline_width is
        // driven by feature-state("width").
        let mut document = StyleDocument::new();
        document
            .add_source(
                "places",
                StyleSource::GeoJson(GeoJsonSource::new(point_collection(0.0, 0.0))),
            )
            .expect("source added");
        let mut fill = FillStyleLayer::new("buildings", "places");
        fill.outline_width = Expression::feature_state_key("width", 1.0);
        document
            .add_layer(StyleLayer::Fill(fill))
            .expect("layer added");

        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");
        state.update();

        // Without any feature state the fallback (1.0) should be returned.
        let style = state
            .resolve_feature_style("buildings", "places", "0")
            .expect("should resolve fill layer");
        assert!((style.stroke_width - 1.0).abs() < f32::EPSILON);

        // Set feature state and verify the resolved style picks it up.
        state.set_feature_state_property("places", "0", "width", PropertyValue::Number(5.0));
        let style = state
            .resolve_feature_style("buildings", "places", "0")
            .expect("should resolve fill layer");
        assert!((style.stroke_width - 5.0).abs() < f32::EPSILON);

        // Non-existent layer returns None.
        assert!(state
            .resolve_feature_style("missing", "places", "0")
            .is_none());
    }

    #[test]
    fn feature_state_source_generation_is_source_scoped() {
        use crate::geometry::PropertyValue;

        let mut state = MapState::new();
        assert_eq!(state.feature_state_generation_for_source(Some("places")), 0);
        assert_eq!(state.feature_state_generation_for_source(Some("roads")), 0);

        state.set_feature_state_property("places", "place:1", "hover", PropertyValue::Bool(true));
        let places_generation = state.feature_state_generation_for_source(Some("places"));
        assert_eq!(places_generation, 1);
        assert_eq!(state.feature_state_generation_for_source(Some("roads")), 0);

        state.set_feature_state_property("places", "place:1", "hover", PropertyValue::Bool(true));
        assert_eq!(
            state.feature_state_generation_for_source(Some("places")),
            places_generation
        );

        state.set_feature_state_property("roads", "road:1", "selected", PropertyValue::Bool(true));
        assert_eq!(
            state.feature_state_generation_for_source(Some("places")),
            places_generation
        );
        assert_eq!(state.feature_state_generation_for_source(Some("roads")), 1);

        state.remove_feature_state("places", "place:1");
        assert_eq!(state.feature_state_generation_for_source(Some("places")), 2);
        assert_eq!(state.feature_state_generation_for_source(Some("roads")), 1);
    }

    #[test]
    fn query_rendered_features_in_box_returns_features_inside_rectangle() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        // Place camera looking at (0, 0) at a low altitude so the viewport
        // covers roughly [-0.01, -0.01] to [0.01, 0.01] in geo coords.
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(500.0);

        // Add two point features: one near the centre, one far away.
        let inside = Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::from_lat_lon(0.0, 0.0),
            }),
            properties: Default::default(),
        };
        let outside = Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::from_lat_lon(10.0, 10.0),
            }),
            properties: Default::default(),
        };
        let fc = FeatureCollection {
            features: vec![inside, outside],
        };
        let vl = VectorLayer::new("points", fc, VectorStyle::default());
        state.push_layer(Box::new(vl));
        state.update();

        // Query a box covering the centre of the viewport.
        let results =
            state.query_rendered_features_in_box(300.0, 200.0, 500.0, 400.0, QueryOptions::new());

        // The point at (0,0) should be found; the point at (10,10) should not.
        assert!(
            !results.is_empty(),
            "expected at least one feature in box query"
        );
        // All returned features should be from the "points" layer.
        for r in &results {
            assert_eq!(r.layer_id.as_deref(), Some("points"));
        }
    }

    #[test]
    fn query_rendered_features_in_box_is_independent_of_drag_direction() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(4_000_000.0);
        state.set_camera_pitch(0.0);
        state.set_camera_yaw(0.0);
        state.push_layer(Box::new(VectorLayer::new(
            "points",
            FeatureCollection {
                features: vec![Feature {
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(0.0, 0.0),
                    }),
                    properties: Default::default(),
                }],
            },
            VectorStyle::default(),
        )));

        let forward =
            state.query_rendered_features_in_box(100.0, 100.0, 700.0, 500.0, QueryOptions::new());
        let reverse =
            state.query_rendered_features_in_box(700.0, 500.0, 100.0, 100.0, QueryOptions::new());

        assert_eq!(forward.len(), 1);
        assert_eq!(reverse.len(), 1);
        assert_eq!(forward[0].feature_id, reverse[0].feature_id);
    }

    #[test]
    fn query_rendered_features_in_box_respects_layer_filter() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(500.0);

        let fc = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::from_lat_lon(0.0, 0.0),
                }),
                properties: Default::default(),
            }],
        };
        state.push_layer(Box::new(VectorLayer::new(
            "roads",
            fc.clone(),
            VectorStyle::default(),
        )));
        state.push_layer(Box::new(VectorLayer::new(
            "water",
            fc,
            VectorStyle::default(),
        )));
        state.update();

        // Query without filter should return features from both layers.
        let all =
            state.query_rendered_features_in_box(300.0, 200.0, 500.0, 400.0, QueryOptions::new());

        // Query with filter should only return "roads".
        let mut opts = QueryOptions::new();
        opts.layers = vec!["roads".to_string()];
        let filtered = state.query_rendered_features_in_box(300.0, 200.0, 500.0, 400.0, opts);

        assert!(
            all.len() >= 2,
            "expected features from both layers, got {}",
            all.len()
        );
        assert!(
            filtered
                .iter()
                .all(|f| f.layer_id.as_deref() == Some("roads")),
            "filtered results should only contain 'roads'"
        );
    }

    #[test]
    fn query_rendered_features_hits_model_layer() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);

        let mut model_layer = ModelLayer::new("models");
        model_layer.placements.push(dummy_placement(target));
        state.push_layer(Box::new(model_layer));
        state.update();

        assert_eq!(state.model_placements().len(), 1);
        assert_eq!(state.model_draws().len(), 1);
        assert_eq!(state.frame_output().models.len(), 1);
        let result = state.pick(PickQuery::geo(target), PickOptions::new());
        assert!(!result.is_empty(), "should find model hit");
    }

    #[test]
    fn query_rendered_features_along_ray_hits_vector_features() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);

        let fc = point_feature_collection(target);
        let vl = VectorLayer::new("vectors", fc, VectorStyle::default());
        state.push_layer(Box::new(vl));
        state.update();

        let result = state.pick(PickQuery::geo(target), PickOptions::new());
        assert!(!result.is_empty(), "should find vector hit");
    }

    #[test]
    fn query_rendered_features_at_screen_matches_pick_query_screen() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        let target = GeoCoord::from_lat_lon(0.0, 0.0);
        state.set_camera_target(target);
        state.set_camera_distance(500.0);

        let fc = point_feature_collection(target);
        let vl = VectorLayer::new("points", fc, VectorStyle::default());
        state.push_layer(Box::new(vl));
        state.update();

        // The convenience wrapper should preserve the same query payload and
        // ordering as the explicit `PickQuery::screen` form.
        let via_wrapper =
            state.query_rendered_features_at_screen(400.0, 300.0, QueryOptions::new());
        let via_query =
            state.query_rendered_features(PickQuery::screen(400.0, 300.0), QueryOptions::new());

        assert_eq!(via_wrapper.len(), via_query.len());
        assert_eq!(
            via_wrapper
                .first()
                .map(|feature| feature.feature_id.as_str()),
            via_query.first().map(|feature| feature.feature_id.as_str())
        );
        assert_eq!(
            via_wrapper
                .first()
                .and_then(|feature| feature.source_id.as_deref()),
            via_query
                .first()
                .and_then(|feature| feature.source_id.as_deref())
        );
    }

    #[test]
    fn query_rendered_features_at_geo_matches_pick_query_geo() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        let target = GeoCoord::from_lat_lon(0.0, 0.0);
        state.set_camera_target(target);
        state.set_camera_distance(500.0);

        let fc = point_feature_collection(target);
        let vl = VectorLayer::new("points", fc, VectorStyle::default());
        state.push_layer(Box::new(vl));
        state.update();

        let via_wrapper = state.query_rendered_features_at_geo(target, QueryOptions::new());
        let via_query = state.query_rendered_features(PickQuery::geo(target), QueryOptions::new());

        assert_eq!(via_wrapper.len(), via_query.len());
        assert_eq!(
            via_wrapper
                .first()
                .map(|feature| feature.feature_id.as_str()),
            via_query.first().map(|feature| feature.feature_id.as_str())
        );
        assert_eq!(
            via_wrapper.first().map(|feature| feature.from_symbol),
            via_query.first().map(|feature| feature.from_symbol)
        );
    }

    #[test]
    fn query_rendered_features_at_geo_handles_antimeridian_index_shortlist() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 180.0));
        state.set_camera_distance(20_000.0);

        let mut west_props = StdHashMap::new();
        west_props.insert("id".to_owned(), PropertyValue::String("west".to_owned()));
        let mut east_props = StdHashMap::new();
        east_props.insert("id".to_owned(), PropertyValue::String("east".to_owned()));
        let features = FeatureCollection {
            features: vec![
                Feature {
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(0.0, -179.95),
                    }),
                    properties: west_props,
                },
                Feature {
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::from_lat_lon(0.0, 179.95),
                    }),
                    properties: east_props,
                },
            ],
        };
        state.push_layer(Box::new(VectorLayer::new(
            "points",
            features,
            VectorStyle::default(),
        )));
        state.update();

        let mut options = QueryOptions::new();
        options.tolerance_meters = 8_000.0;
        let east_query = state
            .query_rendered_features_at_geo(GeoCoord::from_lat_lon(0.0, 179.98), options.clone());
        let west_query =
            state.query_rendered_features_at_geo(GeoCoord::from_lat_lon(0.0, -179.98), options);

        let east_ids: std::collections::BTreeSet<_> = east_query
            .iter()
            .map(|feature| feature.feature_id.clone())
            .collect();
        let west_ids: std::collections::BTreeSet<_> = west_query
            .iter()
            .map(|feature| feature.feature_id.clone())
            .collect();

        assert_eq!(
            east_ids,
            std::collections::BTreeSet::from(["east".to_owned(), "west".to_owned()])
        );
        assert_eq!(
            west_ids,
            std::collections::BTreeSet::from(["east".to_owned(), "west".to_owned()])
        );
    }

    #[test]
    fn query_rendered_features_along_ray_matches_pick_query_ray() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_mode(CameraMode::Orthographic);
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);

        let fc = point_feature_collection(target);
        let vl = VectorLayer::new("vectors", fc, VectorStyle::default());
        state.push_layer(Box::new(vl));
        state.update();

        let (origin, direction) = state.camera().screen_to_ray(400.0, 300.0);
        let via_wrapper =
            state.query_rendered_features_along_ray(origin, direction, QueryOptions::new());
        let via_query =
            state.query_rendered_features(PickQuery::ray(origin, direction), QueryOptions::new());

        assert_eq!(via_wrapper.len(), via_query.len());
        assert_eq!(
            via_wrapper
                .first()
                .map(|feature| feature.feature_id.as_str()),
            via_query.first().map(|feature| feature.feature_id.as_str())
        );
        assert_eq!(
            via_wrapper
                .first()
                .and_then(|feature| feature.source_id.as_deref()),
            via_query
                .first()
                .and_then(|feature| feature.source_id.as_deref())
        );
    }

    #[test]
    fn style_model_layers_report_style_query_metadata() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);

        let mut model_layer = ModelLayer::new("styled-model");
        model_layer.placements.push(dummy_placement(target));
        state.push_layer(Box::new(model_layer));
        state.update();

        let result = state.pick(PickQuery::geo(target), PickOptions::new());
        assert!(!result.is_empty());
        assert_eq!(result.hits[0].layer_id.as_deref(), Some("styled-model"));
    }

    #[test]
    fn pick_screen_hits_vector_feature() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        let target = GeoCoord::from_lat_lon(0.0, 0.0);
        state.set_camera_target(target);
        state.set_camera_distance(500.0);

        let fc = point_feature_collection(target);
        let vl = VectorLayer::new("points", fc, VectorStyle::default());
        state.push_layer(Box::new(vl));
        state.update();

        let result = state.pick(PickQuery::screen(400.0, 300.0), PickOptions::new());
        assert!(!result.is_empty(), "should find vector hit via screen pick");
    }

    #[test]
    fn overlapping_features_pick_the_topmost_layer_first() {
        let mut state = MapState::new();
        let target = GeoCoord::from_lat_lon(0.0, 0.0);
        state.set_viewport(800, 600);
        state.set_camera_target(target);
        state.set_camera_distance(500.0);
        for name in ["floor", "barrier"] {
            state.push_layer(Box::new(VectorLayer::new(
                name,
                point_feature_collection(target),
                VectorStyle::default(),
            )));
        }
        state.update();

        let hits = state.pick(PickQuery::screen(400.0, 300.0), PickOptions::new());
        assert_eq!(hits.hits.len(), 2);
        assert_eq!(hits.hits[0].layer_id.as_deref(), Some("barrier"));
        assert_eq!(hits.hits[1].layer_id.as_deref(), Some("floor"));
        let first_only = state.pick(
            PickQuery::screen(400.0, 300.0),
            PickOptions::new().with_limit(1),
        );
        assert_eq!(first_only.hits.len(), 1);
        assert_eq!(first_only.hits[0].layer_id.as_deref(), Some("barrier"));
    }

    #[test]
    fn pick_at_screen_matches_pick_query_screen() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        let target = GeoCoord::from_lat_lon(0.0, 0.0);
        state.set_camera_target(target);
        state.set_camera_distance(500.0);

        let fc = point_feature_collection(target);
        let vl = VectorLayer::new("points", fc, VectorStyle::default());
        state.push_layer(Box::new(vl));
        state.update();

        // The convenience wrapper should preserve the same hit ordering and
        // query metadata as the explicit `PickQuery::screen` path.
        let via_wrapper = state.pick_at_screen(400.0, 300.0, PickOptions::new());
        let via_query = state.pick(PickQuery::screen(400.0, 300.0), PickOptions::new());

        assert_eq!(via_wrapper.query_coord, via_query.query_coord);
        assert_eq!(via_wrapper.projection, via_query.projection);
        assert_eq!(via_wrapper.hits.len(), via_query.hits.len());
        assert_eq!(
            via_wrapper
                .first()
                .and_then(|hit| hit.feature_id.as_deref()),
            via_query.first().and_then(|hit| hit.feature_id.as_deref())
        );
    }

    #[test]
    fn pick_geo_hits_model() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        let target = GeoCoord::from_lat_lon(40.0, -74.0);
        state.set_camera_target(target);
        state.set_camera_distance(2_000.0);

        let mut ml = ModelLayer::new("buildings");
        ml.placements.push(dummy_placement(target));
        state.push_layer(Box::new(ml));
        state.update();

        let result = state.pick(PickQuery::geo(target), PickOptions::new());
        assert!(!result.is_empty());
        assert_eq!(result.hits[0].category, HitCategory::Model);
    }

    #[test]
    fn pick_at_geo_matches_pick_query_geo() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        let target = GeoCoord::from_lat_lon(40.0, -74.0);
        state.set_camera_target(target);
        state.set_camera_distance(2_000.0);

        let mut ml = ModelLayer::new("buildings");
        ml.placements.push(dummy_placement(target));
        state.push_layer(Box::new(ml));
        state.update();

        let via_wrapper = state.pick_at_geo(target, PickOptions::new());
        let via_query = state.pick(PickQuery::geo(target), PickOptions::new());

        assert_eq!(via_wrapper.query_coord, via_query.query_coord);
        assert_eq!(via_wrapper.projection, via_query.projection);
        assert_eq!(via_wrapper.hits.len(), via_query.hits.len());
        assert_eq!(
            via_wrapper.first().map(|hit| hit.category),
            via_query.first().map(|hit| hit.category)
        );
    }

    #[test]
    fn pick_with_terrain_surface_includes_terrain_hit() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        let target = GeoCoord::from_lat_lon(46.0, 7.0);
        state.set_camera_target(target);
        state.set_camera_distance(10_000.0);

        let result = state.pick(
            PickQuery::geo(target),
            PickOptions::new().with_terrain_surface(),
        );
        assert!(!result.is_empty());
        assert!(!result.terrain_hits().is_empty());
    }

    #[test]
    fn pick_respects_limit() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        let target = GeoCoord::from_lat_lon(0.0, 0.0);
        state.set_camera_target(target);
        state.set_camera_distance(500.0);

        let mut features = Vec::new();
        for _ in 0..5 {
            features.push(Feature {
                geometry: Geometry::Point(Point { coord: target }),
                properties: Default::default(),
            });
        }
        let fc = FeatureCollection { features };
        let vl = VectorLayer::new("multi", fc, VectorStyle::default());
        state.push_layer(Box::new(vl));
        state.update();

        let result = state.pick(PickQuery::geo(target), PickOptions::new().with_limit(2));
        assert!(result.hits.len() <= 2);
    }

    #[test]
    fn pick_ray_hits_model_in_orthographic_mode() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_mode(CameraMode::Orthographic);
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);

        let mut ml = ModelLayer::new("ortho-model");
        ml.placements.push(dummy_placement(target));
        state.push_layer(Box::new(ml));
        state.update();

        let result = state.pick(PickQuery::geo(target), PickOptions::new());
        assert!(!result.is_empty());
    }

    #[test]
    fn pick_along_ray_matches_pick_query_ray() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_mode(CameraMode::Orthographic);
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);

        let mut ml = ModelLayer::new("ortho-model");
        ml.placements.push(dummy_placement(target));
        state.push_layer(Box::new(ml));
        state.update();

        let (origin, direction) = state.camera().screen_to_ray(400.0, 300.0);
        let via_wrapper = state.pick_along_ray(origin, direction, PickOptions::new());
        let via_query = state.pick(PickQuery::ray(origin, direction), PickOptions::new());

        assert_eq!(via_wrapper.query_coord, via_query.query_coord);
        assert_eq!(via_wrapper.projection, via_query.projection);
        assert_eq!(via_wrapper.hits.len(), via_query.hits.len());
        assert_eq!(
            via_wrapper.first().map(|hit| hit.category),
            via_query.first().map(|hit| hit.category)
        );
    }

    #[test]
    fn pick_ray_hits_model_in_orthographic_web_mercator_mode() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_mode(CameraMode::Orthographic);
        state.set_camera_projection(CameraProjection::WebMercator);
        let target = GeoCoord::from_lat_lon(51.5, -0.12);
        state.set_camera_target(target);
        state.set_camera_distance(1_000.0);

        let mut ml = ModelLayer::new("ortho-merc-model");
        ml.placements.push(dummy_placement(target));
        state.push_layer(Box::new(ml));
        state.update();

        let result = state.pick(PickQuery::geo(target), PickOptions::new());
        assert!(!result.is_empty());
    }

    /// Dummy 1x1 RGBA8 raster tile data for tests that need loaded visible tiles.
    fn dummy_raster_tile_data() -> Option<TileData> {
        Some(TileData::Raster(
            crate::tiles::tile_source::DecodedImage::new(1, 1, Arc::new(vec![255, 255, 255, 255])),
        ))
    }

    fn test_tile_is_strict_descendant_of(
        tile: rustial_math::TileId,
        ancestor: rustial_math::TileId,
    ) -> bool {
        if tile.zoom <= ancestor.zoom {
            return false;
        }
        let dz = tile.zoom - ancestor.zoom;
        (tile.x >> dz) == ancestor.x && (tile.y >> dz) == ancestor.y
    }

    fn assert_no_overlapping_terrain_tiles(terrain_tiles: &HashSet<rustial_math::TileId>) {
        for tile in terrain_tiles {
            for other in terrain_tiles {
                assert!(
                    !test_tile_is_strict_descendant_of(*tile, *other),
                    "terrain tile {tile:?} must not overlap ancestor {other:?}"
                );
            }
        }
    }

    #[test]
    fn steep_pitch_terrain_retains_strict_footprint_tiles_beyond_visible_targets() {
        let mut state = MapState::with_terrain(
            TerrainConfig {
                enabled: true,
                source: Box::new(crate::terrain::FlatElevationSource::new(8, 8)),
                ..TerrainConfig::default()
            },
            256,
        );

        state.set_viewport(1280, 720);
        state.set_camera_target(GeoCoord::from_lat_lon(47.1627, 9.8155));
        state.set_camera_distance(1_839.0);
        state.set_camera_pitch(47.3_f64.to_radians());
        state.update_camera(1.0 / 60.0);

        // Simulate realistic covering-tiles output: near-field tiles at
        // the camera zoom and a coarser tile covering the broader
        // viewport so strict tiles can locate a raster ancestor.
        let near_targets = vec![
            rustial_math::TileId::new(16, 34156, 22918),
            rustial_math::TileId::new(16, 34157, 22918),
            rustial_math::TileId::new(16, 34156, 22919),
        ];
        // z=12 ancestor covers the wider viewport area.
        let coarse_target = rustial_math::TileId::new(12, 2134, 1432);
        let mut visible_tiles: Vec<VisibleTile> = near_targets
            .iter()
            .copied()
            .map(|tile| VisibleTile {
                target: tile,
                actual: tile,
                data: dummy_raster_tile_data(),
                fade_opacity: 1.0,
            })
            .collect();
        visible_tiles.push(VisibleTile {
            target: coarse_target,
            actual: coarse_target,
            data: dummy_raster_tile_data(),
            fade_opacity: 1.0,
        });
        state.set_visible_tiles(visible_tiles);

        state.update_heavy_layers(1.0 / 60.0);

        let terrain_tiles: HashSet<_> = state
            .terrain_meshes()
            .iter()
            .map(|mesh| mesh.tile)
            .collect();

        // Terrain tiles must include the near-field visible targets.
        for target in &near_targets {
            assert!(
                terrain_tiles.contains(target),
                "terrain should include visible target {target:?}"
            );
        }
        assert_no_overlapping_terrain_tiles(&terrain_tiles);
        assert!(
            terrain_tiles
                .iter()
                .filter(|tile| test_tile_is_strict_descendant_of(**tile, coarse_target))
                .any(|tile| tile.zoom < 16),
            "terrain siblings inside the refined coarse parent should keep coarse quadtree fill"
        );
        assert!(
            !terrain_tiles.contains(&coarse_target),
            "terrain meshes must not render a coarse ancestor on top of finer near-field tiles"
        );
        // No terrain tile should lack a raster ancestor among the
        // covering tiles (the fix for white untextured patches).
        let raster_actuals: HashSet<_> = near_targets
            .iter()
            .copied()
            .chain(std::iter::once(coarse_target))
            .collect();
        for tile in &terrain_tiles {
            let mut current = *tile;
            let mut found = raster_actuals.contains(&current);
            while let Some(parent) = current.parent() {
                if raster_actuals.contains(&parent) {
                    found = true;
                    break;
                }
                current = parent;
            }
            assert!(found, "terrain tile {tile:?} should have a raster ancestor");
        }
    }

    #[test]
    fn terrain_ancestor_search_reaches_zoom_zero_at_max_zoom() {
        let fine = TileId::new(rustial_math::MAX_ZOOM, 2u32.pow(22) - 1, 2u32.pow(22) - 1);
        let root = TileId::new(0, 0, 0);
        let raster_actuals = HashSet::from([root]);

        // A zoom-22 tile may have a zoom-0 ancestor, a 22-level gap that
        // is impossible for a fixed eight-level ancestor walk to cover.
        let mut current = fine;
        let mut found = raster_actuals.contains(&current);
        while let Some(parent) = current.parent() {
            if raster_actuals.contains(&parent) {
                found = true;
                break;
            }
            current = parent;
        }
        assert!(found);
    }

    #[test]
    fn steep_pitch_terrain_skips_missing_raster_targets() {
        let mut state = MapState::with_terrain(
            TerrainConfig {
                enabled: true,
                source: Box::new(crate::terrain::FlatElevationSource::new(8, 8)),
                ..TerrainConfig::default()
            },
            256,
        );

        state.set_viewport(1280, 720);
        state.set_camera_target(GeoCoord::from_lat_lon(48.8566, 2.3522));
        state.set_camera_distance(364.0);
        state.set_camera_pitch(35.8_f64.to_radians());
        state.update_camera(1.0 / 60.0);

        let missing_a = rustial_math::TileId::new(19, 265_568, 180_368);
        let missing_b = rustial_math::TileId::new(19, 265_569, 180_368);
        state.set_visible_tiles(vec![
            VisibleTile {
                target: missing_a,
                actual: missing_a,
                data: None,
                fade_opacity: 1.0,
            },
            VisibleTile {
                target: missing_b,
                actual: missing_b,
                data: None,
                fade_opacity: 1.0,
            },
        ]);

        state.update_heavy_layers(1.0 / 60.0);

        assert!(
            state.terrain_meshes().is_empty(),
            "terrain must not render placeholder meshes for missing raster tiles"
        );
    }

    #[test]
    fn steep_pitch_terrain_keeps_loaded_fallback_targets_only() {
        let mut state = MapState::with_terrain(
            TerrainConfig {
                enabled: true,
                source: Box::new(crate::terrain::FlatElevationSource::new(8, 8)),
                ..TerrainConfig::default()
            },
            256,
        );

        state.set_viewport(1280, 720);
        state.set_camera_target(GeoCoord::from_lat_lon(48.8566, 2.3522));
        state.set_camera_distance(364.0);
        state.set_camera_pitch(35.8_f64.to_radians());
        state.update_camera(1.0 / 60.0);

        let loaded_target = rustial_math::TileId::new(19, 265_568, 180_368);
        let loaded_parent = rustial_math::TileId::new(15, 16_598, 11_273);
        let missing_target = rustial_math::TileId::new(19, 265_584, 180_368);
        state.set_visible_tiles(vec![
            VisibleTile {
                target: loaded_target,
                actual: loaded_parent,
                data: dummy_raster_tile_data(),
                fade_opacity: 1.0,
            },
            VisibleTile {
                target: missing_target,
                actual: missing_target,
                data: None,
                fade_opacity: 1.0,
            },
        ]);

        state.update_heavy_layers(1.0 / 60.0);

        let terrain_tiles: HashSet<_> = state
            .terrain_meshes()
            .iter()
            .map(|mesh| mesh.tile)
            .collect();

        assert!(terrain_tiles.contains(&loaded_target));
        assert!(
            !terrain_tiles.contains(&missing_target),
            "terrain must not materialize missing raster targets"
        );
    }

    #[test]
    fn async_steep_pitch_terrain_retains_strict_footprint_tiles_beyond_visible_targets() {
        let mut state = MapState::with_terrain(
            TerrainConfig {
                enabled: true,
                source: Box::new(crate::terrain::FlatElevationSource::new(8, 8)),
                ..TerrainConfig::default()
            },
            256,
        );

        state.set_viewport(1280, 720);
        state.set_camera_target(GeoCoord::from_lat_lon(47.1627, 9.8155));
        state.set_camera_distance(1_839.0);
        state.set_camera_pitch(47.3_f64.to_radians());
        state.update_camera(1.0 / 60.0);
        state.set_task_pool(Arc::new(crate::async_data::ThreadDataTaskPool::new()));

        // Simulate realistic covering output with both near and coarse tiles.
        let near_targets = [
            rustial_math::TileId::new(16, 34156, 22918),
            rustial_math::TileId::new(16, 34157, 22918),
            rustial_math::TileId::new(16, 34156, 22919),
        ];
        let coarse_target = rustial_math::TileId::new(12, 2134, 1432);
        let mut visible_tiles: Vec<VisibleTile> = near_targets
            .iter()
            .copied()
            .map(|tile| VisibleTile {
                target: tile,
                actual: tile,
                data: dummy_raster_tile_data(),
                fade_opacity: 1.0,
            })
            .collect();
        visible_tiles.push(VisibleTile {
            target: coarse_target,
            actual: coarse_target,
            data: dummy_raster_tile_data(),
            fade_opacity: 1.0,
        });
        state.set_visible_tiles(visible_tiles);

        state.dispatch_data_requests(true);
        for _ in 0..180 {
            state.poll_completed_results(1.0 / 60.0);
            let terrain_tiles: HashSet<_> = state
                .terrain_meshes()
                .iter()
                .map(|mesh| mesh.tile)
                .collect();
            if near_targets
                .iter()
                .all(|target| terrain_tiles.contains(target))
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
            state.dispatch_data_requests(true);
        }

        let terrain_tiles: HashSet<_> = state
            .terrain_meshes()
            .iter()
            .map(|mesh| mesh.tile)
            .collect();
        for target in &near_targets {
            assert!(
                terrain_tiles.contains(target),
                "async terrain should include visible target {target:?}"
            );
        }
        assert_no_overlapping_terrain_tiles(&terrain_tiles);
        // Every terrain tile must have a raster ancestor.
        let raster_actuals: HashSet<_> = near_targets
            .iter()
            .copied()
            .chain(std::iter::once(coarse_target))
            .collect();
        for tile in &terrain_tiles {
            let mut current = *tile;
            let mut found = raster_actuals.contains(&current);
            while let Some(parent) = current.parent() {
                if raster_actuals.contains(&parent) {
                    found = true;
                    break;
                }
                current = parent;
            }
            assert!(
                found,
                "async terrain tile {tile:?} should have a raster ancestor"
            );
        }
    }

    #[test]
    fn steep_wide_view_terrain_budget_covers_large_strict_footprint() {
        let mut state = MapState::with_terrain(
            TerrainConfig {
                enabled: true,
                source: Box::new(crate::terrain::FlatElevationSource::new(8, 8)),
                ..TerrainConfig::default()
            },
            512,
        );

        state.set_viewport(1280, 720);
        state.set_camera_target(GeoCoord::from_lat_lon(46.4971, 7.5357));
        state.set_camera_distance(35_292.0);
        state.set_camera_pitch(68.0_f64.to_radians());
        state.set_camera_yaw(0.0);
        state.update_camera(1.0 / 60.0);

        // Simulate covering output: near-field at z=12, coarser at z=8
        // covering the wider pitched viewport.
        let near_targets = [
            rustial_math::TileId::new(12, 2132, 1445),
            rustial_math::TileId::new(12, 2133, 1445),
            rustial_math::TileId::new(12, 2132, 1446),
            rustial_math::TileId::new(12, 2133, 1446),
        ];
        let coarse_target = rustial_math::TileId::new(8, 133, 90);
        let mut visible_tiles: Vec<VisibleTile> = near_targets
            .iter()
            .copied()
            .map(|tile| VisibleTile {
                target: tile,
                actual: tile,
                data: dummy_raster_tile_data(),
                fade_opacity: 1.0,
            })
            .collect();
        visible_tiles.push(VisibleTile {
            target: coarse_target,
            actual: coarse_target,
            data: dummy_raster_tile_data(),
            fade_opacity: 1.0,
        });
        state.set_visible_tiles(visible_tiles);

        state.update_heavy_layers(1.0 / 60.0);

        let terrain_tiles: HashSet<_> = state
            .terrain_meshes()
            .iter()
            .map(|mesh| mesh.tile)
            .collect();
        for target in &near_targets {
            assert!(
                terrain_tiles.contains(target),
                "terrain should include visible target {target:?}"
            );
        }
        assert_no_overlapping_terrain_tiles(&terrain_tiles);
        // Every terrain tile must have a raster ancestor to prevent
        // untextured white patches.
        let raster_actuals: HashSet<_> = near_targets
            .iter()
            .copied()
            .chain(std::iter::once(coarse_target))
            .collect();
        for tile in &terrain_tiles {
            let mut current = *tile;
            let mut found = raster_actuals.contains(&current);
            while let Some(parent) = current.parent() {
                if raster_actuals.contains(&parent) {
                    found = true;
                    break;
                }
                current = parent;
            }
            assert!(found, "terrain tile {tile:?} should have a raster ancestor");
        }
    }

    #[test]
    fn steep_flyto_terrain_covers_ground_corridor_to_horizon() {
        let mut state = MapState::with_terrain(
            TerrainConfig {
                enabled: true,
                source: Box::new(crate::terrain::FlatElevationSource::new(8, 8)),
                ..TerrainConfig::default()
            },
            512,
        );

        state.set_viewport(1280, 720);
        state.set_camera_target(GeoCoord::from_lat_lon(45.9763, 7.6586));
        state.set_camera_distance(8_304.089);
        state.set_camera_pitch(68.0_f64.to_radians());
        state.set_camera_yaw(35.0_f64.to_radians());
        state.update_camera(1.0 / 60.0);

        let frustum = state.frustum.as_ref().expect("frustum should be updated");
        let covering_camera = state
            .camera()
            .covering_camera(state.fractional_zoom())
            .expect("perspective mercator camera should support covering tiles");
        let covering_tiles = rustial_math::visible_tiles_covering(
            frustum,
            &covering_camera,
            &rustial_math::CoveringTilesOptions {
                min_zoom: 0,
                max_zoom: rustial_math::MAX_ZOOM,
                round_zoom: false,
                tile_size: 256,
                max_tiles: 512,
                allow_variable_zoom: true,
                render_world_copies: true,
            },
        );

        state.set_visible_tiles(
            covering_tiles
                .iter()
                .copied()
                .map(|tile| VisibleTile {
                    target: tile,
                    actual: tile,
                    data: dummy_raster_tile_data(),
                    fade_opacity: 1.0,
                })
                .collect(),
        );
        let raster_actuals: HashSet<_> = state
            .visible_tiles()
            .iter()
            .filter(|tile| tile.data.is_some())
            .map(|tile| tile.actual)
            .collect();
        state.update_heavy_layers(1.0 / 60.0);

        for mesh in state.terrain_meshes() {
            let mut current = mesh.tile;
            let mut found = raster_actuals.contains(&current);
            while let Some(parent) = current.parent() {
                if raster_actuals.contains(&parent) {
                    found = true;
                    break;
                }
                current = parent;
            }
            assert!(
                found,
                "terrain filler tile {:?} should have a current raster ancestor",
                mesh.tile
            );
        }

        for (px, py) in [
            (320.0, 480.0),
            (640.0, 480.0),
            (960.0, 480.0),
            (320.0, 719.0),
            (640.0, 719.0),
            (960.0, 719.0),
            (640.0, 180.0),
            (640.0, 240.0),
            (640.0, 300.0),
            (640.0, 360.0),
        ] {
            let Some(geo) = state.screen_to_geo(px, py) else {
                continue;
            };
            let world = state.camera().projection().project(&geo);
            let covered = state.terrain_meshes().iter().any(|mesh| {
                let bounds = rustial_math::tile_bounds_world(&mesh.tile);
                bounds.contains_point(&world)
            });

            assert!(
                covered,
                "terrain meshes should cover ground-corridor sample ({px}, {py}) at {geo:?}"
            );
        }
    }

    #[test]
    fn steep_flyto_terrain_covers_midfield_after_lod_transition() {
        let mut state = MapState::with_terrain(
            TerrainConfig {
                enabled: true,
                source: Box::new(crate::terrain::FlatElevationSource::new(8, 8)),
                ..TerrainConfig::default()
            },
            512,
        );

        state.set_viewport(1280, 720);
        state.set_camera_target(GeoCoord::from_lat_lon(45.978430, 7.659720));
        state.set_camera_distance(11_788.984);
        state.set_camera_pitch(67.872_f64.to_radians());
        state.set_camera_yaw(29.246_f64.to_radians());
        state.update_camera(1.0 / 60.0);

        let frustum = state.frustum.as_ref().expect("frustum should be updated");
        let covering_camera = state
            .camera()
            .covering_camera(state.fractional_zoom())
            .expect("perspective mercator camera should support covering tiles");
        let covering_tiles = rustial_math::visible_tiles_covering(
            frustum,
            &covering_camera,
            &rustial_math::CoveringTilesOptions {
                min_zoom: 0,
                max_zoom: rustial_math::MAX_ZOOM,
                round_zoom: false,
                tile_size: 256,
                max_tiles: 512,
                allow_variable_zoom: true,
                render_world_copies: true,
            },
        );

        state.set_visible_tiles(
            covering_tiles
                .iter()
                .copied()
                .map(|tile| VisibleTile {
                    target: tile,
                    actual: tile,
                    data: dummy_raster_tile_data(),
                    fade_opacity: 1.0,
                })
                .collect(),
        );
        state.update_heavy_layers(1.0 / 60.0);

        let terrain_tiles: HashSet<_> = state
            .terrain_meshes()
            .iter()
            .map(|mesh| mesh.tile)
            .collect();
        assert_no_overlapping_terrain_tiles(&terrain_tiles);

        for py in [
            180.0, 240.0, 300.0, 360.0, 420.0, 480.0, 540.0, 600.0, 660.0,
        ] {
            for px in [160.0, 320.0, 480.0, 640.0, 800.0, 960.0, 1120.0] {
                let Some(geo) = state.screen_to_geo(px, py) else {
                    continue;
                };
                let world = state.camera().projection().project(&geo);
                let covered = state.terrain_meshes().iter().any(|mesh| {
                    let bounds = rustial_math::tile_bounds_world(&mesh.tile);
                    bounds.contains_point(&world)
                });

                assert!(
                    covered,
                    "terrain meshes should cover post-transition sample ({px}, {py}) at {geo:?}"
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // Sync-path tessellation cache tests
    // -----------------------------------------------------------------------

    #[test]
    fn sync_vector_cache_reuses_mesh_across_frames() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(500.0);

        let fc = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(crate::geometry::Point {
                    coord: GeoCoord::from_lat_lon(0.0, 0.0),
                }),
                properties: Default::default(),
            }],
        };
        state.push_layer(Box::new(VectorLayer::new(
            "test",
            fc,
            VectorStyle::default(),
        )));

        // First update: populates the cache.
        state.update_heavy_layers(1.0 / 60.0);
        assert!(
            !state.vector_meshes().is_empty(),
            "first update should produce meshes"
        );
        assert_eq!(
            state.sync_vector_cache.len(),
            1,
            "cache should have one entry after first update"
        );

        // Second update without any data or style change: cache hit.
        state.update_heavy_layers(1.0 / 60.0);
        assert!(
            !state.vector_meshes().is_empty(),
            "cached meshes should be returned on second update"
        );
        assert_eq!(
            state.sync_vector_cache.len(),
            1,
            "cache should still have one entry"
        );
    }

    #[test]
    fn sync_vector_cache_invalidates_on_style_change() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(500.0);

        let fc = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(crate::geometry::Point {
                    coord: GeoCoord::from_lat_lon(0.0, 0.0),
                }),
                properties: Default::default(),
            }],
        };
        state.push_layer(Box::new(VectorLayer::new(
            "test",
            fc,
            VectorStyle::default(),
        )));

        state.update_heavy_layers(1.0 / 60.0);
        let meshes_before = state.vector_meshes().len();

        // Mutate the style: change the fill colour.
        for layer in state.layers.iter_mut() {
            if let Some(vl) = layer.as_any_mut().downcast_mut::<VectorLayer>() {
                vl.style_mut().fill_color = [1.0, 0.0, 0.0, 1.0];
            }
        }

        state.update_heavy_layers(1.0 / 60.0);
        assert!(
            !state.vector_meshes().is_empty(),
            "meshes should still be present after style change"
        );
        // The old cache entry should have been pruned and a new one inserted.
        assert_eq!(
            state.sync_vector_cache.len(),
            1,
            "stale cache entry should have been pruned"
        );
        // Meshes should reflect the new style (count may stay the same,
        // but the entry is freshly tessellated).
        assert_eq!(
            state.vector_meshes().len(),
            meshes_before,
            "mesh count should be stable after style change"
        );
    }

    #[test]
    fn sync_vector_cache_invalidates_on_data_change() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(500.0);

        let fc = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(crate::geometry::Point {
                    coord: GeoCoord::from_lat_lon(0.0, 0.0),
                }),
                properties: Default::default(),
            }],
        };
        state.push_layer(Box::new(VectorLayer::new(
            "test",
            fc,
            VectorStyle::default(),
        )));

        state.update_heavy_layers(1.0 / 60.0);
        assert_eq!(state.sync_vector_cache.len(), 1);

        // Replace the feature data -- bumps data_generation.
        for layer in state.layers.iter_mut() {
            if let Some(vl) = layer.as_any_mut().downcast_mut::<VectorLayer>() {
                let new_fc = FeatureCollection {
                    features: vec![Feature {
                        geometry: Geometry::Point(crate::geometry::Point {
                            coord: GeoCoord::from_lat_lon(0.001, 0.001),
                        }),
                        properties: Default::default(),
                    }],
                };
                vl.set_features_with_provenance(new_fc, Vec::new());
            }
        }

        state.update_heavy_layers(1.0 / 60.0);
        assert_eq!(
            state.sync_vector_cache.len(),
            1,
            "old entry should be pruned and new entry should be present"
        );
    }

    #[test]
    fn camera_motion_state_stays_zero_when_camera_is_stationary() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(1_000.0);

        state.update_camera(0.5);
        state.update_camera(0.5);

        let motion = state.camera_motion_state();
        approx_eq(motion.pan_velocity_world.x, 0.0);
        approx_eq(motion.pan_velocity_world.y, 0.0);
        assert_eq!(motion.predicted_viewport_bounds, *state.viewport_bounds());
    }

    #[test]
    fn camera_motion_state_predicts_translated_viewport_from_pan_velocity() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(1_000.0);
        state.set_camera_velocity_config(CameraVelocityConfig {
            sample_window: 4,
            look_ahead_seconds: 0.5,
        });

        state.update_camera(0.5);

        let start_world = WebMercator::project(&GeoCoord::from_lat_lon(0.0, 0.0));
        let moved_target = WebMercator::unproject(&WorldCoord::new(
            start_world.position.x + 100.0,
            start_world.position.y,
            0.0,
        ));
        state.set_camera_target(moved_target);
        state.update_camera(0.5);

        let motion = state.camera_motion_state();
        approx_eq(motion.pan_velocity_world.x, 200.0);
        approx_eq(motion.pan_velocity_world.y, 0.0);
        approx_eq(
            motion.predicted_target_world.x,
            start_world.position.x + 200.0,
        );
        approx_eq(
            motion.predicted_viewport_bounds.min.position.x,
            state.viewport_bounds().min.position.x + 100.0,
        );
        approx_eq(
            motion.predicted_viewport_bounds.max.position.x,
            state.viewport_bounds().max.position.x + 100.0,
        );
    }

    #[test]
    fn camera_motion_state_uses_trimmed_sample_window() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(1_000.0);
        state.set_camera_velocity_config(CameraVelocityConfig {
            sample_window: 1,
            look_ahead_seconds: 0.5,
        });

        state.update_camera(1.0);

        let start_world = WebMercator::project(&GeoCoord::from_lat_lon(0.0, 0.0));
        let first_pan = WebMercator::unproject(&WorldCoord::new(
            start_world.position.x + 100.0,
            start_world.position.y,
            0.0,
        ));
        state.set_camera_target(first_pan);
        state.update_camera(1.0);

        let second_pan = WebMercator::unproject(&WorldCoord::new(
            start_world.position.x + 250.0,
            start_world.position.y,
            0.0,
        ));
        state.set_camera_target(second_pan);
        state.update_camera(1.0);

        let motion = state.camera_motion_state();
        approx_eq(motion.pan_velocity_world.x, 150.0);
        approx_eq(
            motion.predicted_viewport_bounds.min.position.x,
            state.viewport_bounds().min.position.x + 75.0,
        );
    }

    #[test]
    fn update_tile_layers_issues_speculative_prefetch_from_predicted_viewport() {
        let source = RecordingTileSource::default();
        let mut state = MapState::new();
        state.set_coordinator_config(CoordinatorConfig {
            global_request_budget: 0,
            ..CoordinatorConfig::default()
        });
        state.push_layer(Box::new(TileLayer::new(
            "raster",
            Box::new(source.clone()),
            32,
        )));

        let current = TileId::new(2, 1, 1);
        let predicted = TileId::new(2, 2, 1);
        let current_bounds = inset_bounds(rustial_math::tile_bounds_world(&current), 1.0);
        let predicted_bounds = inset_bounds(rustial_math::tile_bounds_world(&predicted), 1.0);
        let predicted_center = rustial_math::tile_bounds_world(&predicted);
        let predicted_center = glam::DVec2::new(
            (predicted_center.min.position.x + predicted_center.max.position.x) * 0.5,
            (predicted_center.min.position.y + predicted_center.max.position.y) * 0.5,
        );

        state.set_camera_target(tile_center_geo(current));
        state.zoom_level = 2;
        state.viewport_bounds = current_bounds;
        state.camera_motion_state = CameraMotionState {
            pan_velocity_world: glam::DVec2::new(1.0, 0.0),
            predicted_target_world: predicted_center,
            predicted_viewport_bounds: predicted_bounds,
        };

        state.update_tile_layers();

        let requested = source.requested_ids();
        assert!(!requested.is_empty());
        assert!(requested.contains(&predicted));
        assert_eq!(requested.last().copied(), Some(predicted));
    }

    #[test]
    fn async_dispatch_can_skip_tile_selection_between_throttle_ticks() {
        let source = RecordingTileSource::default();
        let mut state = MapState::new();
        state.set_task_pool(Arc::new(ThreadDataTaskPool::new()));
        state.push_layer(Box::new(TileLayer::new(
            "raster",
            Box::new(source.clone()),
            32,
        )));

        let current = TileId::new(2, 1, 1);
        let current_bounds = inset_bounds(rustial_math::tile_bounds_world(&current), 1.0);
        state.set_camera_target(tile_center_geo(current));
        state.zoom_level = 2;
        state.viewport_bounds = current_bounds;

        state.dispatch_data_requests(false);
        assert!(source.requested_ids().is_empty());

        state.dispatch_data_requests(true);
        assert!(!source.requested_ids().is_empty());
    }

    #[test]
    fn covering_tile_budget_matches_active_tile_layer_budget() {
        let mut state = MapState::new();
        state.push_layer(Box::new(TileLayer::new_with_selection_config(
            "raster",
            Box::new(RecordingTileSource::default()),
            256,
            TileSelectionConfig {
                visible_tile_budget: 64,
                max_visible_per_frame: 64,
                ..TileSelectionConfig::default()
            },
        )));

        assert_eq!(state.active_covering_tile_budget(), 64);
    }

    #[test]
    fn raster_stack_composites_identical_xyz_tiles_in_both_pipelines() {
        let tile = TileId::new(0, 0, 0);
        for use_async in [false, true] {
            let mut state = MapState::new();
            state.set_coordinator_config(CoordinatorConfig {
                global_request_budget: 0,
                ..CoordinatorConfig::default()
            });
            if use_async {
                state.set_task_pool(Arc::new(ThreadDataTaskPool::new()));
            }
            for (name, rgba, opacity) in [
                ("base", [255, 0, 0, 255], 1.0),
                ("overlay", [0, 0, 255, 128], 0.5),
            ] {
                let source =
                    StaticVectorTileSource {
                        queued: Mutex::default(),
                        response: TileResponse::from_data(TileData::Raster(
                            crate::DecodedImage::new(1, 1, Arc::new(rgba.to_vec())),
                        )),
                    };
                let mut layer = TileLayer::new(name, Box::new(source), 32);
                layer.set_opacity(opacity);
                state.push_layer(Box::new(layer));
            }
            state.zoom_level = 0;
            state.viewport_bounds = inset_bounds(rustial_math::tile_bounds_world(&tile), 1.0);
            let update = |map: &mut MapState| {
                if use_async {
                    map.dispatch_data_requests(true);
                } else {
                    map.update_tile_layers();
                }
            };
            let pixel = |map: &MapState| {
                let frame = map.frame_output();
                assert_eq!(frame.tiles.len(), 1);
                assert_eq!(frame.tiles[0].target, tile);
                frame.tiles[0]
                    .data
                    .as_ref()
                    .and_then(TileData::as_raster)
                    .unwrap()
                    .data
                    .clone()
            };
            update(&mut state);
            update(&mut state);
            let blended = pixel(&state);
            assert_eq!(blended.as_slice(), [224, 0, 137, 255]);
            update(&mut state);
            assert!(Arc::ptr_eq(&blended, &pixel(&state)));

            assert!(state.layers_mut().move_down(1));
            update(&mut state);
            assert_eq!(pixel(&state).as_slice(), [255, 0, 0, 255]);

            state.layers_mut().get_mut(1).unwrap().set_visible(false);
            update(&mut state);
            assert_eq!(pixel(&state).as_slice(), [0, 0, 255, 64]);

            state.layers_mut().get_mut(0).unwrap().set_visible(false);
            update(&mut state);
            assert!(state.frame_output().tiles.is_empty());
        }
    }

    #[test]
    fn update_tile_layers_issues_route_prefetch_along_polyline() {
        let source = RecordingTileSource::default();
        let mut state = MapState::new();
        state.set_coordinator_config(CoordinatorConfig {
            global_request_budget: 0,
            ..CoordinatorConfig::default()
        });
        state.push_layer(Box::new(TileLayer::new(
            "raster",
            Box::new(source.clone()),
            64,
        )));

        // Route from lon 0 eastward to lon 60 at the equator.
        let route = vec![
            GeoCoord::from_lat_lon(0.0, 0.0),
            GeoCoord::from_lat_lon(0.0, 30.0),
            GeoCoord::from_lat_lon(0.0, 60.0),
        ];
        state.set_prefetch_route(route);

        // Place the camera at the start of the route.
        let camera_geo = GeoCoord::from_lat_lon(0.0, 0.0);
        let camera_target = rustial_math::geo_to_tile(&camera_geo, 4).tile_id();
        let camera_bounds = inset_bounds(rustial_math::tile_bounds_world(&camera_target), 1.0);

        state.set_camera_target(camera_geo);
        state.zoom_level = 4;
        state.viewport_bounds = camera_bounds;

        state.update_tile_layers();

        let requested = source.requested_ids();
        // Route tiles east of the camera position should be prefetched.
        let route_ahead_tile =
            rustial_math::geo_to_tile(&GeoCoord::from_lat_lon(0.0, 30.0), 4).tile_id();
        assert!(
            requested.contains(&route_ahead_tile),
            "route-ahead tile {route_ahead_tile:?} should be prefetched; got {requested:?}"
        );
    }

    // -------------------------------------------------------------------
    // fit_bounds
    // -------------------------------------------------------------------

    #[test]
    fn fit_bounds_contains_rotated_pitched_bounds_with_asymmetric_padding() {
        let bounds = GeoBounds::from_coords(10.0, 40.0, 10.08, 40.02);
        for projection in [
            CameraProjection::WebMercator,
            CameraProjection::Equirectangular,
        ] {
            for mode in [CameraMode::Perspective, CameraMode::Orthographic] {
                for bearing in [
                    0.0,
                    std::f64::consts::FRAC_PI_4,
                    std::f64::consts::FRAC_PI_2,
                ] {
                    for pitch in [0.0, 0.65, 1.4] {
                        let mut state = MapState::new();
                        state.set_viewport(950, 550);
                        state.set_camera_projection(projection);
                        state.set_camera_mode(mode);
                        let options = super::FitBoundsOptions {
                            animate: false,
                            bearing: Some(bearing),
                            pitch: Some(pitch),
                            padding: super::FitBoundsPadding {
                                left: 130.0,
                                right: 35.0,
                                top: 20.0,
                                bottom: 90.0,
                            },
                            ..Default::default()
                        };
                        state.try_fit_bounds(&bounds, &options).unwrap();
                        for corner in [bounds.sw(), bounds.nw(), bounds.ne(), bounds.se()] {
                            let (x, y) = state.geo_to_screen(&corner).expect("visible corner");
                            assert!(
                                (130.0 - 1e-5..=915.0 + 1e-5).contains(&x)
                                    && (20.0 - 1e-5..=460.0 + 1e-5).contains(&y),
                                "{projection:?} {mode:?} bearing={bearing} pitch={pitch}: ({x}, {y})"
                            );
                            let clip = state.camera().view_projection_matrix()
                                * projection.project(&corner).position.extend(1.0);
                            assert!((-1e-9..=1.0 + 1e-9).contains(&(clip.z / clip.w)));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fit_bounds_cover_contains_the_padded_viewport_on_the_ground() {
        let bounds = GeoBounds::from_coords(10.0, 40.0, 10.08, 40.02);
        for projection in [
            CameraProjection::WebMercator,
            CameraProjection::Equirectangular,
        ] {
            for mode in [CameraMode::Perspective, CameraMode::Orthographic] {
                let mut state = MapState::new();
                state.set_viewport(950, 550);
                state.set_camera_projection(projection);
                state.set_camera_mode(mode);
                state
                    .try_fit_bounds(
                        &bounds,
                        &super::FitBoundsOptions {
                            animate: false,
                            mode: super::FitBoundsMode::Cover,
                            bearing: Some(0.7),
                            pitch: Some(0.45),
                            padding: super::FitBoundsPadding {
                                left: 130.0,
                                right: 35.0,
                                top: 20.0,
                                bottom: 90.0,
                            },
                            ..Default::default()
                        },
                    )
                    .unwrap();
                for (x, y) in [(130.0, 20.0), (915.0, 20.0), (915.0, 460.0), (130.0, 460.0)] {
                    let point = state.camera().screen_to_geo(x, y).expect("ground point");
                    assert!(
                        (bounds.west() - 1e-9..=bounds.east() + 1e-9).contains(&point.lon)
                            && (bounds.south() - 1e-9..=bounds.north() + 1e-9).contains(&point.lat),
                        "{projection:?} {mode:?}: {point:?}"
                    );
                    let clip = state.camera().view_projection_matrix()
                        * projection.project(&point).position.extend(1.0);
                    assert!((-1e-9..=1.0 + 1e-9).contains(&(clip.z / clip.w)));
                }
            }
        }
    }

    #[test]
    fn fit_bounds_animation_matches_jump_and_retains_current_angles() {
        let bounds = GeoBounds::from_coords(10.0, 40.0, 10.08, 40.02);
        for projection in [
            CameraProjection::WebMercator,
            CameraProjection::Equirectangular,
        ] {
            for mode in [CameraMode::Perspective, CameraMode::Orthographic] {
                for fit_mode in [super::FitBoundsMode::Contain, super::FitBoundsMode::Cover] {
                    let make_state = || {
                        let mut state = MapState::new();
                        state.set_viewport(950, 550);
                        state.set_camera_projection(projection);
                        state.set_camera_mode(mode);
                        state.set_camera_yaw(-0.4);
                        state.set_camera_pitch(0.5);
                        state
                    };
                    let mut jump = make_state();
                    let mut animated = make_state();
                    let mut options = super::FitBoundsOptions {
                        mode: fit_mode,
                        animate: false,
                        duration: Some(0.1),
                        padding: super::FitBoundsPadding {
                            left: 130.0,
                            right: 35.0,
                            top: 20.0,
                            bottom: 90.0,
                        },
                        ..Default::default()
                    };
                    jump.try_fit_bounds(&bounds, &options).unwrap();
                    options.animate = true;
                    animated.try_fit_bounds(&bounds, &options).unwrap();
                    animated.update_camera(1.0);
                    assert_eq!(jump.camera().target(), animated.camera().target());
                    assert!(
                        (jump.camera().distance() / animated.camera().distance() - 1.0).abs()
                            < 1e-12
                    );
                    assert_eq!(animated.camera().yaw(), -0.4);
                    assert_eq!(animated.camera().pitch(), 0.5);
                }
            }
        }
    }

    #[test]
    fn fit_bounds_world_animation_preserves_the_unclamped_distance() {
        let bounds = GeoBounds::from_coords(-180.0, -80.0, 180.0, 80.0);
        for animate in [false, true] {
            let mut state = MapState::new();
            state.set_viewport(100, 80);
            state
                .try_fit_bounds(
                    &bounds,
                    &super::FitBoundsOptions {
                        animate,
                        duration: Some(0.1),
                        padding: super::FitBoundsPadding::uniform(10.0),
                        ..Default::default()
                    },
                )
                .unwrap();
            state.update_camera(1.0);
            for corner in [bounds.sw(), bounds.nw(), bounds.ne(), bounds.se()] {
                let (x, y) = state.geo_to_screen(&corner).unwrap();
                assert!((10.0 - 1e-6..=90.0 + 1e-6).contains(&x), "{x}");
                assert!((10.0 - 1e-6..=70.0 + 1e-6).contains(&y), "{y}");
            }
        }
    }

    #[test]
    fn fit_bounds_max_zoom_takes_precedence_over_cover() {
        let bounds = GeoBounds::from_coords(10.0, 40.0, 10.0001, 40.0001);
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state
            .try_fit_bounds(
                &bounds,
                &super::FitBoundsOptions {
                    mode: super::FitBoundsMode::Cover,
                    animate: false,
                    max_zoom: Some(5.0),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!((state.fractional_zoom() - 5.0).abs() < 1e-10);
        assert!(state.screen_to_geo(0.0, 0.0).unwrap().lon < bounds.west());
    }

    #[test]
    fn fit_bounds_rejects_impossible_requests_without_mutating_the_camera() {
        let bounds = GeoBounds::from_coords(10.0, 40.0, 10.08, 40.02);
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        let before = state.camera().clone();
        for options in [
            super::FitBoundsOptions {
                padding: super::FitBoundsPadding::uniform(-1.0),
                ..Default::default()
            },
            super::FitBoundsOptions {
                padding: super::FitBoundsPadding::uniform(300.0),
                ..Default::default()
            },
            super::FitBoundsOptions {
                mode: super::FitBoundsMode::Cover,
                pitch: Some(1.5),
                ..Default::default()
            },
            super::FitBoundsOptions {
                mode: super::FitBoundsMode::Cover,
                // The top ray reaches the ground beyond the far clipping plane.
                pitch: Some(1.17),
                ..Default::default()
            },
        ] {
            assert!(state.try_fit_bounds(&bounds, &options).is_err());
            assert_eq!(state.camera().target(), before.target());
            assert_eq!(state.camera().distance(), before.distance());
            assert_eq!(state.camera().pitch(), before.pitch());
        }
        let point = GeoBounds::from_coords(10.0, 40.0, 10.0, 40.0);
        assert!(state
            .try_fit_bounds(
                &point,
                &super::FitBoundsOptions {
                    mode: super::FitBoundsMode::Cover,
                    ..Default::default()
                },
            )
            .is_err());
        state.set_camera_projection(CameraProjection::Globe);
        assert!(state.try_fit_bounds(&bounds, &Default::default()).is_err());
        state.set_camera_projection(CameraProjection::WebMercator);
        state.camera.set_viewport(0, 0);
        assert!(matches!(
            state.try_fit_bounds(&bounds, &Default::default()),
            Err(crate::RobustnessError::EmptyViewport)
        ));
    }

    #[test]
    fn fit_bounds_contains_degenerate_and_antimeridian_bounds() {
        for bounds in [
            GeoBounds::from_coords(10.0, 40.0, 10.0, 40.0),
            GeoBounds::from_coords(10.0, 40.0, 10.0, 40.1),
            GeoBounds::from_coords(179.9, 40.0, -179.9, 40.1),
        ] {
            let mut state = MapState::new();
            state.set_viewport(800, 600);
            state
                .try_fit_bounds(
                    &bounds,
                    &super::FitBoundsOptions {
                        animate: false,
                        padding: super::FitBoundsPadding::uniform(30.0),
                        bearing: Some(0.4),
                        ..Default::default()
                    },
                )
                .unwrap();
            for mut corner in [bounds.sw(), bounds.nw(), bounds.ne(), bounds.se()] {
                // Project the same world copy selected by the fitted camera.
                corner.lon += 360.0 * ((state.camera().target().lon - corner.lon) / 360.0).round();
                let (x, y) = state.geo_to_screen(&corner).unwrap();
                assert!((30.0 - 1e-5..=770.0 + 1e-5).contains(&x), "{x}");
                assert!((30.0 - 1e-5..=570.0 + 1e-5).contains(&y), "{y}");
            }
        }
    }

    #[test]
    fn fit_bounds_centers_on_bounds() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_distance(100_000.0);
        state.update();

        let bounds = GeoBounds::from_coords(10.0, 40.0, 20.0, 50.0);
        let opts = super::FitBoundsOptions {
            animate: false,
            ..Default::default()
        };
        state.fit_bounds(&bounds, &opts);
        state.update();

        let target = state.camera().target();
        // Center should be ~(45.0, 15.0).
        assert!(
            (target.lat - 45.0).abs() < 0.5,
            "expected lat ~45, got {}",
            target.lat
        );
        assert!(
            (target.lon - 15.0).abs() < 0.5,
            "expected lon ~15, got {}",
            target.lon
        );
    }

    #[test]
    fn fit_bounds_max_zoom_clamps() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_distance(100_000.0);
        state.update();

        // Tiny bounds → would normally produce a very high zoom.
        let bounds = GeoBounds::from_coords(10.0, 40.0, 10.001, 40.001);
        let opts = super::FitBoundsOptions {
            animate: false,
            max_zoom: Some(10.0),
            ..Default::default()
        };
        state.fit_bounds(&bounds, &opts);
        state.update();

        let zoom = state.fractional_zoom();
        assert!(zoom <= 10.0 + 1e-10, "expected zoom <= 10, got {zoom}");
    }

    #[test]
    fn fit_bounds_cover_fills_the_viewport_more_tightly_than_contain() {
        let bounds = GeoBounds::from_coords(-180.0, -85.0, 180.0, 85.0);

        let mut contain = MapState::new();
        contain.set_viewport(1_600, 600);
        contain.fit_bounds(
            &bounds,
            &super::FitBoundsOptions {
                animate: false,
                ..Default::default()
            },
        );

        let mut cover = MapState::new();
        cover.set_viewport(1_600, 600);
        cover.fit_bounds(
            &bounds,
            &super::FitBoundsOptions {
                mode: super::FitBoundsMode::Cover,
                animate: false,
                ..Default::default()
            },
        );

        assert!(
            cover.fractional_zoom() > contain.fractional_zoom(),
            "cover zoom {} should exceed contain zoom {}",
            cover.fractional_zoom(),
            contain.fractional_zoom()
        );
    }

    // -------------------------------------------------------------------
    // geo_to_screen round-trip
    // -------------------------------------------------------------------

    #[test]
    fn geo_to_screen_center_roundtrips() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(48.0, 11.0));
        state.set_camera_distance(500_000.0);
        state.update();

        let center = *state.camera().target();
        let (px, py) = state.geo_to_screen(&center).expect("center should project");
        // Center should be near the viewport center.
        assert!((px - 400.0).abs() < 2.0, "expected px ~400, got {px}");
        assert!((py - 300.0).abs() < 2.0, "expected py ~300, got {py}");
    }

    // -------------------------------------------------------------------
    // event subscription on MapState
    // -------------------------------------------------------------------

    #[test]
    fn on_off_event_subscription() {
        let mut state = MapState::new();
        let counter = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let c = counter.clone();
        let id = state.on(crate::interaction::InteractionEventKind::Click, move |_| {
            c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        });

        let event = crate::interaction::InteractionEvent::new(
            crate::interaction::InteractionEventKind::Click,
            crate::interaction::PointerKind::Mouse,
            crate::interaction::ScreenPoint::new(0.0, 0.0),
        );
        state.dispatch_events(std::slice::from_ref(&event));
        assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 1);

        state.off(id);
        state.dispatch_events(std::slice::from_ref(&event));
        assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[test]
    fn once_fires_only_once() {
        let mut state = MapState::new();
        let counter = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let c = counter.clone();
        state.once(crate::interaction::InteractionEventKind::Click, move |_| {
            c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        });

        let event = crate::interaction::InteractionEvent::new(
            crate::interaction::InteractionEventKind::Click,
            crate::interaction::PointerKind::Mouse,
            crate::interaction::ScreenPoint::new(0.0, 0.0),
        );
        state.dispatch_events(std::slice::from_ref(&event));
        state.dispatch_events(std::slice::from_ref(&event));
        assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    // -- Fog configuration tests ------------------------------------------

    #[test]
    fn computed_fog_has_zero_density_at_zero_pitch() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(5_000.0);
        state.set_camera_pitch(0.0); // top-down
        state.update();

        let fog = state.computed_fog();
        assert!(
            fog.fog_density < 0.01,
            "top-down camera should have near-zero fog density, got {}",
            fog.fog_density,
        );
    }

    #[test]
    fn computed_fog_has_positive_density_at_high_pitch() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(5_000.0);
        state.set_camera_pitch(1.2); // steep pitch near horizon
        state.update();

        let fog = state.computed_fog();
        assert!(
            fog.fog_density > 0.5,
            "steep pitch should have significant fog density, got {}",
            fog.fog_density,
        );
    }

    #[test]
    fn set_fog_overrides_density() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(5_000.0);
        state.set_camera_pitch(0.0);
        state.set_fog(Some(crate::style::FogConfig {
            density: Some(0.75),
            ..Default::default()
        }));
        state.update();

        let fog = state.computed_fog();
        assert!(
            (fog.fog_density - 0.75).abs() < 0.001,
            "fog density override should be honoured, got {}",
            fog.fog_density,
        );
    }

    #[test]
    fn set_fog_overrides_color() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(5_000.0);
        state.set_camera_pitch(0.5);
        let red = [1.0, 0.0, 0.0, 1.0];
        state.set_fog(Some(crate::style::FogConfig {
            color: Some(red),
            ..Default::default()
        }));
        state.update();

        let fog = state.computed_fog();
        assert_eq!(fog.fog_color, red, "fog colour override should be honoured");
    }

    #[test]
    fn set_fog_overrides_range() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(5_000.0);
        state.set_camera_pitch(0.5);
        state.set_fog(Some(crate::style::FogConfig {
            range: Some([0.1, 0.5]),
            ..Default::default()
        }));
        state.update();

        let fog = state.computed_fog();
        // The current pitch-adaptive horizon range is 5000 * (1.6 +
        // 12.5 * (0.5 / (PI/2))^2) ≈ 14332. With range [0.1, 0.5],
        // fog_start ≈ 1433, fog_end ≈ 7166.
        assert!(
            (1_300.0..1_600.0).contains(&fog.fog_start)
                && (7_000.0..7_300.0).contains(&fog.fog_end),
            "fog range override should produce small start/end, got start={} end={}",
            fog.fog_start,
            fog.fog_end,
        );
    }

    #[test]
    fn style_document_fog_applies_through_set_style() {
        let mut document = StyleDocument::new();
        document.set_fog(Some(crate::style::FogConfig {
            density: Some(0.42),
            ..Default::default()
        }));

        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(5_000.0);
        state.set_camera_pitch(0.0);
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");
        state.update();

        let fog = state.computed_fog();
        assert!(
            (fog.fog_density - 0.42).abs() < 0.001,
            "style document fog should be honoured, got {}",
            fog.fog_density,
        );
    }

    #[test]
    fn set_background_layer_color_preserves_existing_layers() {
        let mut state = MapState::new();
        state.push_layer(Box::new(BackgroundLayer::new(
            "sentinel",
            [0.1, 0.1, 0.1, 1.0],
        )));

        state.set_background_layer_color("map-background", [0.8, 0.8, 0.8, 1.0]);

        assert_eq!(state.layers().len(), 2);
        assert_eq!(
            state.layers().get(1).map(|layer| layer.name()),
            Some("sentinel")
        );
        assert_eq!(state.background_color(), Some([0.1, 0.1, 0.1, 1.0]));

        state.set_background_layer_color("sentinel", [0.2, 0.3, 0.4, 1.0]);

        assert_eq!(state.layers().len(), 2);
        assert_eq!(state.background_color(), Some([0.2, 0.3, 0.4, 1.0]));
    }

    #[test]
    fn direct_fog_overrides_style_document_fog() {
        let mut document = StyleDocument::new();
        document.set_fog(Some(crate::style::FogConfig {
            density: Some(0.1),
            ..Default::default()
        }));

        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(5_000.0);
        state.set_camera_pitch(0.0);
        state
            .set_style(MapStyle::from_document(document))
            .expect("style applied");

        // Direct set_fog takes priority over style document fog.
        state.set_fog(Some(crate::style::FogConfig {
            density: Some(0.88),
            ..Default::default()
        }));
        state.update();

        let fog = state.computed_fog();
        assert!(
            (fog.fog_density - 0.88).abs() < 0.001,
            "direct fog override should take priority over style document, got {}",
            fog.fog_density,
        );
    }

    #[test]
    fn clearing_fog_reverts_to_auto() {
        let mut state = MapState::new();
        state.set_viewport(800, 600);
        state.set_camera_target(GeoCoord::from_lat_lon(0.0, 0.0));
        state.set_camera_distance(5_000.0);
        state.set_camera_pitch(0.0); // zero density auto
        state.set_fog(Some(crate::style::FogConfig {
            density: Some(0.8),
            ..Default::default()
        }));
        state.update();
        assert!(state.computed_fog().fog_density > 0.7);

        state.set_fog(None);
        state.update();
        assert!(
            state.computed_fog().fog_density < 0.01,
            "clearing fog should revert to auto-computed values"
        );
    }

    #[test]
    fn frame_output_drape_disabled_without_terrain() {
        let state = MapState::new();
        let frame = state.frame_output();
        assert!(
            !frame.drape_enabled,
            "drape should be disabled when terrain is not active"
        );
    }

    #[test]
    fn frame_output_default_drape_is_false() {
        let frame = FrameOutput::default();
        assert!(
            !frame.drape_enabled,
            "default drape_enabled should be false"
        );
    }
}
