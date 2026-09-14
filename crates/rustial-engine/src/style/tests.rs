use super::layers::vector_style_from_fill_layer;
use super::transition::ease_cubic_in_out;
use super::*;
use crate::cluster::ClusterOptions;
use crate::geometry::{Feature, FeatureCollection, Geometry, Point, PropertyValue};
use crate::layers::{DynamicImageOverlayLayer, VectorLayer};
use crate::query::FeatureState;
use crate::tile_source::{TileError, TileResponse, TileSource};
use rustial_math::GeoCoord;
use std::collections::HashMap;

    struct EmptyTileSource;

    impl TileSource for EmptyTileSource {
        fn request(&self, _id: rustial_math::TileId) {}

        fn poll(&self) -> Vec<(rustial_math::TileId, Result<TileResponse, TileError>)> {
            Vec::new()
        }
    }

    fn feature_at(lat: f64, lon: f64) -> Feature {
        Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::from_lat_lon(lat, lon),
            }),
            properties: HashMap::new(),
        }
    }

    fn collection_with_point(lat: f64, lon: f64) -> FeatureCollection {
        FeatureCollection {
            features: vec![feature_at(lat, lon)],
        }
    }

    #[test]
    fn vector_tile_source_can_be_partitioned_by_source_layer() {
        let mut source_layers = HashMap::new();
        source_layers.insert("roads".to_string(), collection_with_point(1.0, 2.0));
        source_layers.insert("water".to_string(), collection_with_point(3.0, 4.0));

        let source = VectorTileSource::from_source_layers(source_layers);
        assert!(source.has_source_layers());
        assert_eq!(source.source_layer("roads").map(|fc| fc.len()), Some(1));
        assert_eq!(source.source_layer("water").map(|fc| fc.len()), Some(1));
        assert_eq!(source.data.len(), 2);
    }

    #[test]
    fn vector_style_layer_resolves_requested_source_layer() {
        let mut document = StyleDocument::new();
        let mut source_layers = HashMap::new();
        source_layers.insert("roads".to_string(), collection_with_point(10.0, 20.0));
        source_layers.insert("water".to_string(), collection_with_point(30.0, 40.0));
        document
            .add_source(
                "vector",
                StyleSource::VectorTile(VectorTileSource::from_source_layers(source_layers)),
            )
            .expect("source added");

        let mut layer = LineStyleLayer::new("roads-line", "vector");
        layer.source_layer = Some("roads".to_string());
        document
            .add_layer(StyleLayer::Line(layer))
            .expect("layer added");

        let runtime = document.to_runtime_layers().expect("runtime layers");
        let vector = runtime[0]
            .as_any()
            .downcast_ref::<VectorLayer>()
            .expect("vector runtime layer");
        assert_eq!(vector.features.len(), 1);
        match &vector.features.features[0].geometry {
            Geometry::Point(point) => {
                assert!((point.coord.lat - 10.0).abs() < 1e-9);
                assert!((point.coord.lon - 20.0).abs() < 1e-9);
            }
            other => panic!("expected point geometry, got {other:?}"),
        }
    }

    #[test]
    fn missing_source_layer_returns_style_error() {
        let mut document = StyleDocument::new();
        document
            .add_source(
                "vector",
                StyleSource::VectorTile(VectorTileSource::new(collection_with_point(0.0, 0.0))),
            )
            .expect("source added");

        let mut layer = FillStyleLayer::new("water-fill", "vector");
        layer.source_layer = Some("water".to_string());
        document
            .add_layer(StyleLayer::Fill(layer))
            .expect("layer added");

        let err = document
            .to_runtime_layers()
            .expect_err("missing source-layer should fail");
        assert!(matches!(err, StyleError::MissingSourceLayer { .. }));
    }

    #[test]
    fn streamed_vector_source_allows_runtime_layer_creation_without_resolved_features() {
        let mut document = StyleDocument::new();
        document
            .add_source(
                "vector",
                StyleSource::VectorTile(
                    VectorTileSource::streamed(|| Box::new(EmptyTileSource)).with_cache_capacity(8),
                ),
            )
            .expect("source added");

        let mut layer = CircleStyleLayer::new("labels", "vector");
        layer.source_layer = Some("poi".to_string());
        document
            .add_layer(StyleLayer::Circle(layer))
            .expect("layer added");

        let runtime = document.to_runtime_layers().expect("runtime layers");
        let vector = runtime[0]
            .as_any()
            .downcast_ref::<VectorLayer>()
            .expect("vector runtime layer");
        assert!(vector.features.is_empty());
        assert_eq!(vector.query_source_layer.as_deref(), Some("poi"));
    }

    #[test]
    fn style_document_reports_source_usage() {
        let mut document = StyleDocument::new();
        document
            .add_source(
                "places",
                StyleSource::GeoJson(GeoJsonSource::new(collection_with_point(0.0, 0.0))),
            )
            .expect("source added");
        document
            .add_source(
                "labels",
                StyleSource::VectorTile(VectorTileSource::new(collection_with_point(1.0, 1.0))),
            )
            .expect("source added");
        document.set_terrain_source(Some("labels"));

        document
            .add_layer(StyleLayer::Fill(FillStyleLayer::new("fill", "places")))
            .expect("fill layer added");
        document
            .add_layer(StyleLayer::Line(LineStyleLayer::new("line", "labels")))
            .expect("line layer added");

        assert!(document.source_is_used("places"));
        assert!(document.source_is_used("labels"));
        assert!(!document.source_is_used("missing"));

        let layer_ids = document.layer_ids_using_source("labels");
        assert_eq!(layer_ids, vec!["line"]);
    }

    // -----------------------------------------------------------------------
    // Feature-state-driven style evaluation tests
    // -----------------------------------------------------------------------

    #[test]
    fn feature_state_value_returns_fallback_with_zoom_only_context() {
        // When evaluating a FeatureState value without a full context, the
        // fallback is returned because there is no feature-state map to query.
        let value = StyleValue::<f32>::feature_state_key("opacity", 0.5);
        let result = value.evaluate_with_context(StyleEvalContext::new(10.0));
        assert!((result - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn feature_state_value_resolves_with_full_context() {
        // When the feature-state map contains the requested key, the stored
        // PropertyValue is converted to the target type (f32 in this case).
        let mut state = HashMap::new();
        state.insert("opacity".to_string(), PropertyValue::Number(0.8));

        let value = StyleValue::<f32>::feature_state_key("opacity", 0.5);
        let ctx = StyleEvalContext::new(10.0).with_feature_state(&state);
        let result = value.evaluate_with_full_context(&ctx);
        assert!((result - 0.8).abs() < f32::EPSILON);
    }

    #[test]
    fn feature_state_value_falls_back_when_key_absent() {
        // When the feature-state map does not contain the requested key,
        // the fallback value is used.
        let state: FeatureState = HashMap::new();

        let value = StyleValue::<f32>::feature_state_key("opacity", 0.5);
        let ctx = StyleEvalContext::new(10.0).with_feature_state(&state);
        let result = value.evaluate_with_full_context(&ctx);
        assert!((result - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn feature_state_bool_resolves_hover_flag() {
        // The most common Mapbox pattern: a boolean "hover" flag toggled
        // by the interaction manager.
        let mut state = HashMap::new();
        state.insert("hover".to_string(), PropertyValue::Bool(true));

        let value = StyleValue::<bool>::feature_state_key("hover", false);
        let ctx = StyleEvalContext::new(14.0).with_feature_state(&state);
        assert!(value.evaluate_with_full_context(&ctx));
    }

    #[test]
    fn feature_state_color_array_always_returns_fallback() {
        // Colour tuples ([f32; 4]) cannot be expressed in a single
        // PropertyValue today, so the fallback is always used.
        let mut state = HashMap::new();
        state.insert("color".to_string(), PropertyValue::Number(1.0));

        let fallback = [0.1, 0.2, 0.3, 1.0];
        let value = StyleValue::<[f32; 4]>::feature_state_key("color", fallback);
        let ctx = StyleEvalContext::new(14.0).with_feature_state(&state);
        assert_eq!(value.evaluate_with_full_context(&ctx), fallback);
    }

    #[test]
    fn is_feature_state_driven_flag() {
        let constant: StyleValue<f32> = StyleValue::Constant(1.0);
        assert!(!constant.is_feature_state_driven());

        let driven: StyleValue<f32> = StyleValue::feature_state_key("opacity", 1.0);
        assert!(driven.is_feature_state_driven());
    }

    #[test]
    fn constant_and_zoom_stops_unchanged_with_full_context() {
        // Existing Constant and ZoomStops variants must continue to work
        // identically when evaluated through the full-context path.
        let state: FeatureState = HashMap::new();
        let ctx = StyleEvalContext::new(5.0).with_feature_state(&state);

        let constant = StyleValue::Constant(42.0_f32);
        assert!((constant.evaluate_with_full_context(&ctx) - 42.0).abs() < f32::EPSILON);

        let stops = StyleValue::ZoomStops(vec![(0.0, 0.0_f32), (10.0, 100.0)]);
        let result = stops.evaluate_with_full_context(&ctx);
        assert!((result - 50.0).abs() < f32::EPSILON);
    }

    #[test]
    fn full_context_helpers_return_expected_values() {
        let mut state = HashMap::new();
        state.insert("hover".to_string(), PropertyValue::Bool(true));
        state.insert("width".to_string(), PropertyValue::Number(3.5));

        let ctx = StyleEvalContextFull::new(14.0, &state);
        assert!(ctx.feature_state_bool("hover"));
        assert!(!ctx.feature_state_bool("missing"));
        assert!((ctx.feature_state_f64("width", 1.0) - 3.5).abs() < f64::EPSILON);
        assert!((ctx.feature_state_f64("missing", 1.0) - 1.0).abs() < f64::EPSILON);
    }

    // -----------------------------------------------------------------------
    // Full-context style resolution and has_feature_state_driven_paint tests
    // -----------------------------------------------------------------------

    #[test]
    fn fill_layer_resolves_with_feature_state() {
        // A fill layer whose fill_color depends on feature-state("hover")
        // should resolve to the fallback when hover is false, and to the
        // state-provided value when hover triggers a numeric override.
        let mut layer = FillStyleLayer::new("buildings", "source");
        // Use a feature-state-driven outline width so we can verify resolution.
        layer.outline_width = StyleValue::feature_state_key("width", 1.0);

        // Without hover state: fallback (1.0).
        let empty_state: FeatureState = HashMap::new();
        let ctx = StyleEvalContext::new(14.0).with_feature_state(&empty_state);
        let style = fill_style_with_state(&layer, &ctx);
        assert!((style.stroke_width - 1.0).abs() < f32::EPSILON);

        // With hover state: overridden value (4.0).
        let mut hover_state = HashMap::new();
        hover_state.insert("width".to_string(), PropertyValue::Number(4.0));
        let ctx = StyleEvalContext::new(14.0).with_feature_state(&hover_state);
        let style = fill_style_with_state(&layer, &ctx);
        assert!((style.stroke_width - 4.0).abs() < f32::EPSILON);
    }

    #[test]
    fn line_layer_resolves_with_feature_state() {
        let mut layer = LineStyleLayer::new("roads", "source");
        layer.width = StyleValue::feature_state_key("highlight_width", 2.0);

        let mut state = HashMap::new();
        state.insert("highlight_width".to_string(), PropertyValue::Number(6.0));
        let ctx = StyleEvalContext::new(10.0).with_feature_state(&state);
        let style = line_style_with_state(&layer, &ctx);
        assert!((style.stroke_width - 6.0).abs() < f32::EPSILON);
    }

    #[test]
    fn circle_layer_resolves_with_feature_state() {
        let mut layer = CircleStyleLayer::new("points", "source");
        layer.radius = StyleValue::feature_state_key("size", 5.0);

        let mut state = HashMap::new();
        state.insert("size".to_string(), PropertyValue::Number(12.0));
        let ctx = StyleEvalContext::new(10.0).with_feature_state(&state);
        let style = circle_style_with_state(&layer, &ctx);
        assert!((style.point_radius - 12.0).abs() < f32::EPSILON);
    }

    #[test]
    fn has_feature_state_driven_paint_detects_driven_fields() {
        let mut fill = FillStyleLayer::new("buildings", "source");
        let fill_layer = StyleLayer::Fill(fill.clone());
        assert!(!fill_layer.has_feature_state_driven_paint());

        // Make outline_width feature-state-driven.
        fill.outline_width = StyleValue::feature_state_key("width", 1.0);
        let fill_layer = StyleLayer::Fill(fill);
        assert!(fill_layer.has_feature_state_driven_paint());
    }

    #[test]
    fn has_feature_state_driven_paint_false_for_non_vector_layers() {
        let bg = BackgroundStyleLayer::new("bg", [0.0, 0.0, 0.0, 1.0]);
        assert!(!StyleLayer::Background(bg).has_feature_state_driven_paint());
    }

    #[test]
    fn resolve_style_with_feature_state_returns_none_for_background() {
        let bg = BackgroundStyleLayer::new("bg", [0.0, 0.0, 0.0, 1.0]);
        let state: FeatureState = HashMap::new();
        let ctx = StyleEvalContext::new(10.0).with_feature_state(&state);
        assert!(StyleLayer::Background(bg)
            .resolve_style_with_feature_state(&ctx)
            .is_none());
    }

    #[test]
    fn resolve_style_with_feature_state_dispatches_fill() {
        let mut fill = FillStyleLayer::new("buildings", "source");
        fill.outline_width = StyleValue::feature_state_key("width", 1.0);

        let mut state = HashMap::new();
        state.insert("width".to_string(), PropertyValue::Number(5.0));
        let ctx = StyleEvalContext::new(14.0).with_feature_state(&state);

        let style = StyleLayer::Fill(fill)
            .resolve_style_with_feature_state(&ctx)
            .expect("fill layer should produce VectorStyle");
        assert!((style.stroke_width - 5.0).abs() < f32::EPSILON);
    }

    #[test]
    fn non_driven_fields_unchanged_through_full_context() {
        // When a fill layer has only constant paint values, the full-context
        // evaluation should produce the same results as the zoom-only path.
        let layer = FillStyleLayer::new("buildings", "source");
        let state: FeatureState = HashMap::new();
        let full_ctx = StyleEvalContext::new(14.0).with_feature_state(&state);
        let zoom_ctx = StyleEvalContext::new(14.0);

        let via_full = fill_style_with_state(&layer, &full_ctx);
        let via_zoom = vector_style_from_fill_layer(&layer, zoom_ctx);
        assert_eq!(via_full.fill_color, via_zoom.fill_color);
        assert_eq!(via_full.stroke_color, via_zoom.stroke_color);
        assert!((via_full.stroke_width - via_zoom.stroke_width).abs() < f32::EPSILON);
    }

    // -----------------------------------------------------------------------
    // GeoJSON source clustering integration tests
    // -----------------------------------------------------------------------

    #[test]
    fn geojson_source_with_clustering_returns_clustered_features_at_low_zoom() {
        // Place 10 tightly-packed points — they should cluster at low zoom.
        let features = FeatureCollection {
            features: (0..10)
                .map(|i| feature_at(48.858 + i as f64 * 0.0001, 2.294))
                .collect(),
        };
        let source = GeoJsonSource::new(features).with_clustering(ClusterOptions {
            radius: 80.0,
            max_zoom: 16,
            min_points: 2,
            ..Default::default()
        });
        assert!(source.is_clustered());

        // At zoom 2, all 10 points should merge into a single cluster.
        let clustered = source.features_at_zoom(2);
        assert!(
            clustered.len() < 10,
            "Expected fewer features at zoom 2 (got {})",
            clustered.len(),
        );

        // At zoom 20 (above max_zoom), all originals should be returned.
        let unclustered = source.features_at_zoom(20);
        assert_eq!(unclustered.len(), 10);
    }

    #[test]
    fn geojson_source_without_clustering_returns_raw_data() {
        let source = GeoJsonSource::new(FeatureCollection {
            features: vec![feature_at(51.5, -0.12), feature_at(51.51, -0.13)],
        });
        assert!(!source.is_clustered());
        let result = source.features_at_zoom(5);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn clustered_geojson_circle_layer_resolves_to_runtime_layer() {
        let features = FeatureCollection {
            features: (0..20)
                .map(|i| feature_at(48.858 + i as f64 * 0.0001, 2.294))
                .collect(),
        };
        let source = GeoJsonSource::new(features).with_clustering(Default::default());

        let mut doc = StyleDocument::new();
        doc.add_source("points", StyleSource::GeoJson(source))
            .expect("source added");
        doc.add_layer(StyleLayer::Circle(CircleStyleLayer::new("dots", "points")))
            .expect("layer added");

        // Evaluate at zoom 3 — should produce a runtime layer with clustered features.
        let ctx = StyleEvalContext::new(3.0);
        let layers = doc.to_runtime_layers_with_context(ctx).expect("layers ok");
        assert_eq!(layers.len(), 1, "expected 1 circle layer");
    }

    #[test]
    fn video_source_produces_dynamic_image_overlay_layer() {
        use crate::layers::{FrameData, FrameProvider};

        struct TestProvider;
        impl FrameProvider for TestProvider {
            fn next_frame(&mut self) -> Option<FrameData> {
                Some(FrameData {
                    width: 4,
                    height: 4,
                    data: vec![255; 64],
                })
            }
        }

        let corners = [
            GeoCoord::from_lat_lon(40.0, -74.0),
            GeoCoord::from_lat_lon(40.0, -73.0),
            GeoCoord::from_lat_lon(39.0, -73.0),
            GeoCoord::from_lat_lon(39.0, -74.0),
        ];
        let source = VideoSource::new(corners, || Box::new(TestProvider));

        let mut doc = StyleDocument::new();
        doc.add_source("video", StyleSource::Video(source))
            .expect("source added");
        doc.add_layer(StyleLayer::Raster(RasterStyleLayer::new(
            "video-layer",
            "video",
        )))
        .expect("layer added");

        let layers = doc.to_runtime_layers().expect("runtime layers");
        assert_eq!(layers.len(), 1);
        assert!(
            layers[0]
                .as_any()
                .downcast_ref::<DynamicImageOverlayLayer>()
                .is_some(),
            "video source should produce a DynamicImageOverlayLayer"
        );
    }

    #[test]
    fn canvas_source_produces_dynamic_image_overlay_layer() {
        use crate::layers::{FrameData, FrameProvider};

        struct StaticCanvas;
        impl FrameProvider for StaticCanvas {
            fn next_frame(&mut self) -> Option<FrameData> {
                Some(FrameData {
                    width: 8,
                    height: 8,
                    data: vec![128; 256],
                })
            }
            fn is_animating(&self) -> bool {
                false
            }
        }

        let corners = [
            GeoCoord::from_lat_lon(51.0, -1.0),
            GeoCoord::from_lat_lon(51.0, 0.0),
            GeoCoord::from_lat_lon(50.0, 0.0),
            GeoCoord::from_lat_lon(50.0, -1.0),
        ];
        let source = CanvasSource::new(corners, || Box::new(StaticCanvas)).with_animate(false);

        let mut doc = StyleDocument::new();
        doc.add_source("canvas", StyleSource::Canvas(source))
            .expect("source added");
        doc.add_layer(StyleLayer::Raster(RasterStyleLayer::new(
            "canvas-layer",
            "canvas",
        )))
        .expect("layer added");

        let layers = doc.to_runtime_layers().expect("runtime layers");
        assert_eq!(layers.len(), 1);
        let dyn_layer = layers[0]
            .as_any()
            .downcast_ref::<DynamicImageOverlayLayer>()
            .expect("canvas source should produce a DynamicImageOverlayLayer");
        // Canvas was set to non-animating.
        assert!(!dyn_layer.provider().is_animating());
    }

    // ---------------------------------------------------------------
    // Lighting
    // ---------------------------------------------------------------

    #[test]
    fn compute_lighting_defaults() {
        let config = LightConfig::default();
        let lit = compute_lighting(&config);
        // Default mode is enabled
        assert!((lit.lighting_enabled - 1.0).abs() < f32::EPSILON);
        // Ambient colour should be white × 0.5
        assert!((lit.ambient_color[0] - 0.5).abs() < 0.01);
        assert!((lit.ambient_color[1] - 0.5).abs() < 0.01);
        assert!((lit.ambient_color[2] - 0.5).abs() < 0.01);
        // Directional colour should be white × 0.5
        assert!((lit.directional_color[0] - 0.5).abs() < 0.01);
        assert!((lit.directional_color[1] - 0.5).abs() < 0.01);
        assert!((lit.directional_color[2] - 0.5).abs() < 0.01);
        // Directional dir should be a unit vector
        let len = (lit.directional_dir[0].powi(2)
            + lit.directional_dir[1].powi(2)
            + lit.directional_dir[2].powi(2))
        .sqrt();
        assert!((len - 1.0).abs() < 0.01);
    }

    #[test]
    fn compute_lighting_flat_mode() {
        let config = LightConfig {
            mode: LightingMode::Flat,
            ..Default::default()
        };
        let lit = compute_lighting(&config);
        assert!((lit.lighting_enabled - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn compute_lighting_custom_ambient() {
        let config = LightConfig {
            ambient: AmbientLight {
                color: [1.0, 0.0, 0.0],
                intensity: 0.8,
            },
            ..Default::default()
        };
        let lit = compute_lighting(&config);
        assert!((lit.ambient_color[0] - 0.8).abs() < 0.01);
        assert!((lit.ambient_color[1] - 0.0).abs() < 0.01);
        assert!((lit.ambient_color[2] - 0.0).abs() < 0.01);
    }

    #[test]
    fn compute_lighting_direction_north_overhead() {
        let config = LightConfig {
            directional: DirectionalLight {
                direction: [0.0, 90.0], // azimuth=north, altitude=straight up
                ..Default::default()
            },
            ..Default::default()
        };
        let lit = compute_lighting(&config);
        // Straight up → direction should be approximately (0, 0, 1)
        assert!((lit.directional_dir[2] - 1.0).abs() < 0.01);
        assert!(lit.directional_dir[0].abs() < 0.01);
        assert!(lit.directional_dir[1].abs() < 0.01);
    }

    // ---------------------------------------------------------------
    // Sky / atmosphere
    // ---------------------------------------------------------------

    #[test]
    fn compute_sky_defaults_disabled() {
        let sky = ComputedSky::default();
        assert!((sky.sky_enabled - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn compute_sky_enabled_with_config() {
        let config = SkyConfig::default();
        let fallback = [210.0, 45.0];
        let sky = compute_sky(&config, fallback);
        assert!((sky.sky_enabled - 1.0).abs() < f32::EPSILON);
        assert!((sky.sun_intensity - 10.0).abs() < 0.01);
    }

    #[test]
    fn compute_sky_inherits_sun_from_fallback() {
        let config = SkyConfig {
            sun_position: None,
            ..Default::default()
        };
        let fallback = [0.0, 90.0]; // north, overhead
        let sky = compute_sky(&config, fallback);
        // Sun should point straight up.
        assert!((sky.sun_direction[2] - 1.0).abs() < 0.01);
        assert!(sky.sun_direction[0].abs() < 0.01);
        assert!(sky.sun_direction[1].abs() < 0.01);
    }

    #[test]
    fn compute_sky_explicit_sun_position() {
        let config = SkyConfig {
            sun_position: Some([90.0, 45.0]), // east, 45° up
            ..Default::default()
        };
        let sky = compute_sky(&config, [0.0, 0.0]);
        // Azimuth 90° (east) → x should be positive.
        assert!(sky.sun_direction[0] > 0.5);
        // Altitude 45° → z should be ~0.707.
        assert!((sky.sun_direction[2] - 0.707).abs() < 0.02);
    }

    #[test]
    fn compute_sky_zero_opacity_disables() {
        let config = SkyConfig {
            opacity: 0.0,
            ..Default::default()
        };
        let sky = compute_sky(&config, [210.0, 45.0]);
        assert!((sky.sky_enabled - 0.0).abs() < f32::EPSILON);
    }

    // ---------------------------------------------------------------
    // Style transition tests
    // ---------------------------------------------------------------

    #[test]
    fn transition_spec_default_is_300ms() {
        let spec = TransitionSpec::default();
        assert!((spec.duration - 0.3).abs() < 1e-6);
        assert!((spec.delay - 0.0).abs() < 1e-6);
        assert!(spec.is_active());
    }

    #[test]
    fn transition_spec_instant_is_zero() {
        let spec = TransitionSpec::INSTANT;
        assert!((spec.duration - 0.0).abs() < 1e-6);
        assert!(!spec.is_active());
    }

    #[test]
    fn transitioning_settled_resolves_immediately() {
        let t = Transitioning::settled(0.5_f32);
        assert!((t.resolve(0.0) - 0.5).abs() < 1e-6);
        assert!((t.resolve(100.0) - 0.5).abs() < 1e-6);
        assert!(!t.is_active(0.0));
    }

    #[test]
    fn transitioning_interpolates_over_duration() {
        let spec = TransitionSpec {
            duration: 1.0,
            delay: 0.0,
        };
        let t = Transitioning::new(0.0_f32, 1.0, 0.0, &spec);

        // Before start
        assert!((t.resolve(0.0) - 0.0).abs() < 1e-6);

        // Midway (ease_cubic_in_out(0.5) = 0.5)
        let mid = t.resolve(0.5);
        assert!((mid - 0.5).abs() < 0.05);

        // After end
        assert!((t.resolve(1.0) - 1.0).abs() < 1e-6);
        assert!((t.resolve(2.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn transitioning_respects_delay() {
        let spec = TransitionSpec {
            duration: 1.0,
            delay: 0.5,
        };
        let t = Transitioning::new(0.0_f32, 1.0, 0.0, &spec);

        // During delay period — should stay at prior value
        assert!((t.resolve(0.0) - 0.0).abs() < 1e-6);
        assert!((t.resolve(0.25) - 0.0).abs() < 1e-6);
        assert!((t.resolve(0.5) - 0.0).abs() < 1e-6);

        // After delay, transition begins
        assert!(t.resolve(1.0) > 0.1);
        // After delay+duration, complete
        assert!((t.resolve(1.5) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn transitioning_retarget_starts_from_current() {
        let spec = TransitionSpec {
            duration: 1.0,
            delay: 0.0,
        };
        let mut t = Transitioning::new(0.0_f32, 1.0, 0.0, &spec);

        // At t=0.5, value is ~0.5
        let mid = t.resolve(0.5);
        assert!(mid > 0.3 && mid < 0.7);

        // Retarget to 2.0 at t=0.5
        t.retarget(2.0, 0.5, &spec);

        // The prior is now ~mid, transitioning to 2.0
        let after_retarget = t.resolve(0.5);
        assert!((after_retarget - mid).abs() < 0.05);

        // At t=1.5, should reach 2.0
        assert!((t.resolve(1.5) - 2.0).abs() < 1e-6);
    }

    #[test]
    fn transitioning_color_interpolation() {
        let spec = TransitionSpec {
            duration: 1.0,
            delay: 0.0,
        };
        let red: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
        let blue: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
        let t = Transitioning::new(red, blue, 0.0, &spec);

        let mid = t.resolve(0.5);
        // At midpoint, red channel should be ~0.5, blue ~0.5
        assert!(mid[0] > 0.3 && mid[0] < 0.7);
        assert!(mid[2] > 0.3 && mid[2] < 0.7);

        // At end, should be blue
        let end = t.resolve(1.0);
        assert!((end[0] - 0.0).abs() < 1e-6);
        assert!((end[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn layer_transition_state_detects_changes() {
        let spec = TransitionSpec {
            duration: 0.5,
            delay: 0.0,
        };
        let mut state = LayerTransitionState::from_initial(
            spec,
            1.0,
            [1.0, 0.0, 0.0, 1.0],
            [0.0; 4],
            2.0,
            0.0,
            0.0,
        );

        // No active transitions at start
        assert!(!state.has_active_transitions(0.0));

        // Change opacity at t=1.0
        state.update(1.0, 0.5, [1.0, 0.0, 0.0, 1.0], [0.0; 4], 2.0, 0.0, 0.0);
        assert!(state.has_active_transitions(1.0));

        // Resolve at midpoint
        let resolved = state.resolve(1.25);
        assert!(resolved.opacity > 0.5 && resolved.opacity < 1.0);

        // Resolve after transition ends
        let resolved = state.resolve(1.5);
        assert!((resolved.opacity - 0.5).abs() < 1e-6);
    }

    #[test]
    fn ease_cubic_in_out_boundary_values() {
        assert!((ease_cubic_in_out(0.0) - 0.0).abs() < 1e-6);
        assert!((ease_cubic_in_out(0.5) - 0.5).abs() < 1e-6);
        assert!((ease_cubic_in_out(1.0) - 1.0).abs() < 1e-6);
        // Monotonically increasing
        let v1 = ease_cubic_in_out(0.25);
        let v2 = ease_cubic_in_out(0.5);
        let v3 = ease_cubic_in_out(0.75);
        assert!(v1 < v2);
        assert!(v2 < v3);
    }

    #[test]
    fn style_document_global_transition() {
        let mut doc = StyleDocument::new();
        // Default TransitionSpec has duration=0.3, which is active.
        assert!(doc.transition().is_active());
        assert!((doc.transition().duration - 0.3).abs() < 1e-6);
        doc.set_transition(TransitionSpec {
            duration: 0.5,
            delay: 0.1,
        });
        assert!((doc.transition().duration - 0.5).abs() < 1e-6);
        assert!((doc.transition().delay - 0.1).abs() < 1e-6);
    }

    #[test]
    fn style_layer_meta_has_transition() {
        let meta = StyleLayerMeta::new("test");
        assert!((meta.transition.duration - 0.3).abs() < 1e-6);
    }

    // ---------------------------------------------------------------
    // Shadow / CSM tests
    // ---------------------------------------------------------------

    #[test]
    fn shadow_config_defaults() {
        let cfg = ShadowConfig::default();
        assert_eq!(cfg.cascade_count, 2);
        assert_eq!(cfg.map_resolution, 2048);
        assert!((cfg.intensity - 0.8).abs() < 1e-6);
        assert!((cfg.normal_offset - 3.0).abs() < 1e-6);
    }

    #[test]
    fn computed_shadow_default_is_disabled() {
        let s = ComputedShadow::default();
        assert!(!s.enabled);
        // Default keeps cascade_count=2 and resolution=2048 for
        // resource pre-allocation; only `enabled` gates actual use.
        assert_eq!(s.cascade_count, 2);
    }

    #[test]
    fn shadow_cascade_identity_vp_produces_valid_output() {
        let vp = glam::DMat4::IDENTITY;
        let light_dir = [0.0_f32, -0.707, 0.707];
        let config = ShadowConfig::default();
        let shadow = compute_shadow_cascades(&vp, light_dir, 500.0, &config);
        assert!(shadow.enabled);
        assert_eq!(shadow.cascade_count, 2);
        assert_eq!(shadow.map_resolution, 2048);
        // Matrices should be non-zero (at least some element > 0).
        let has_nonzero = shadow.light_matrices[0]
            .iter()
            .flat_map(|r| r.iter())
            .any(|v| v.abs() > 1e-10);
        assert!(has_nonzero, "cascade 0 matrix should not be all-zero");
    }

    #[test]
    fn shadow_cascade_count_clamped_to_four() {
        let vp = glam::DMat4::IDENTITY;
        let light_dir = [0.0_f32, -0.707, 0.707];
        let config = ShadowConfig {
            cascade_count: 10,
            ..Default::default()
        };
        let shadow = compute_shadow_cascades(&vp, light_dir, 500.0, &config);
        // Should be clamped to MAX_CASCADES (4).
        assert!(shadow.cascade_count <= 4);
    }

    #[test]
    fn shadow_disabled_when_light_dir_zero() {
        let vp = glam::DMat4::IDENTITY;
        let light_dir = [0.0_f32, 0.0, 0.0];
        let config = ShadowConfig::default();
        let shadow = compute_shadow_cascades(&vp, light_dir, 500.0, &config);
        assert!(!shadow.enabled);
    }

    #[test]
    fn shadows_enabled_flag_from_lighting() {
        // Default directional light has cast_shadows = false, so shadows
        // should be disabled by default.
        let config = LightConfig::default();
        let lit = compute_lighting(&config);
        assert!(!lit.shadows_enabled);

        // Explicitly enable cast_shadows → shadows on.
        let with_shadows = LightConfig {
            directional: DirectionalLight {
                cast_shadows: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let lit_on = compute_lighting(&with_shadows);
        assert!(lit_on.shadows_enabled);

        // Flat mode → lighting disabled → shadows should be off even with
        // cast_shadows = true.
        let flat = LightConfig {
            mode: LightingMode::Flat,
            directional: DirectionalLight {
                cast_shadows: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let lit_flat = compute_lighting(&flat);
        assert!(!lit_flat.shadows_enabled);
    }

    #[test]
    fn shadow_texel_size_matches_resolution() {
        let vp = glam::DMat4::IDENTITY;
        let light_dir = [0.0_f32, -0.707, 0.707];
        let config = ShadowConfig {
            map_resolution: 1024,
            ..Default::default()
        };
        let shadow = compute_shadow_cascades(&vp, light_dir, 500.0, &config);
        assert!((shadow.texel_size - 1.0 / 1024.0).abs() < 1e-6);
    }

    // -- Layer draping tests ----------------------------------------------

    #[test]
    fn fill_layer_is_draped() {
        let layer = StyleLayer::Fill(FillStyleLayer::new("test-fill", "s"));
        assert!(layer.is_draped());
    }

    #[test]
    fn line_layer_is_draped() {
        let layer = StyleLayer::Line(LineStyleLayer::new("test-line", "s"));
        assert!(layer.is_draped());
    }

    #[test]
    fn background_layer_is_draped() {
        let layer =
            StyleLayer::Background(BackgroundStyleLayer::new("test-bg", [0.0, 0.0, 0.0, 1.0]));
        assert!(layer.is_draped());
    }

    #[test]
    fn hillshade_layer_is_draped() {
        let layer = StyleLayer::Hillshade(HillshadeStyleLayer::new("test-hs"));
        assert!(layer.is_draped());
    }

    #[test]
    fn raster_layer_is_draped() {
        let layer = StyleLayer::Raster(RasterStyleLayer::new("test-raster", "s"));
        assert!(layer.is_draped());
    }

    #[test]
    fn fill_extrusion_layer_is_not_draped() {
        let layer = StyleLayer::FillExtrusion(FillExtrusionStyleLayer::new("test-ext", "s"));
        assert!(!layer.is_draped());
    }

    #[test]
    fn symbol_layer_is_not_draped() {
        let layer = StyleLayer::Symbol(SymbolStyleLayer::new("test-sym", "s"));
        assert!(!layer.is_draped());
    }

    #[test]
    fn circle_layer_is_not_draped() {
        let layer = StyleLayer::Circle(CircleStyleLayer::new("test-circle", "s"));
        assert!(!layer.is_draped());
    }

    #[test]
    fn heatmap_layer_is_not_draped() {
        let layer = StyleLayer::Heatmap(HeatmapStyleLayer::new("test-heat", "s"));
        assert!(!layer.is_draped());
    }

    #[test]
    fn model_layer_is_not_draped() {
        let layer = StyleLayer::Model(ModelStyleLayer::new("test-model", "s"));
        assert!(!layer.is_draped());
    }

    // -- Precipitation tests ----------------------------------------------

    #[test]
    fn precipitation_rain_defaults() {
        let cfg = PrecipitationConfig::rain();
        assert_eq!(cfg.kind, PrecipitationType::Rain);
        assert!(cfg.density > 0.0);
        assert!(cfg.intensity > 0.0);
    }

    #[test]
    fn precipitation_snow_defaults() {
        let cfg = PrecipitationConfig::snow();
        assert_eq!(cfg.kind, PrecipitationType::Snow);
        assert!(cfg.density > 0.0);
        assert!(cfg.intensity > 0.0);
    }

    #[test]
    fn computed_precipitation_default_disabled() {
        let cp = ComputedPrecipitation::default();
        assert!(!cp.enabled);
        assert_eq!(cp.particle_count, 0);
    }

    #[test]
    fn compute_precipitation_rain() {
        let cfg = PrecipitationConfig::rain();
        let cp = compute_precipitation(&cfg);
        assert!(cp.enabled);
        assert_eq!(cp.mode, 0);
        assert!(cp.particle_count > 0);
        assert!(cp.velocity > 0.0);
        assert!(cp.box_size > 0.0);
        // Direction should be a unit vector.
        let len =
            (cp.direction[0].powi(2) + cp.direction[1].powi(2) + cp.direction[2].powi(2)).sqrt();
        assert!((len - 1.0).abs() < 0.01);
    }

    #[test]
    fn compute_precipitation_snow() {
        let cfg = PrecipitationConfig::snow();
        let cp = compute_precipitation(&cfg);
        assert!(cp.enabled);
        assert_eq!(cp.mode, 1);
        assert!(cp.particle_count > 0);
        assert!(cp.oscillation_radius > 0.0);
    }

    #[test]
    fn precipitation_type_variants() {
        assert_ne!(PrecipitationType::Rain, PrecipitationType::Snow);
    }

    #[test]
    fn style_document_rain_snow_accessors() {
        let mut doc = StyleDocument::new();
        assert!(doc.rain().is_none());
        assert!(doc.snow().is_none());
        doc.set_rain(Some(PrecipitationConfig::rain()));
        doc.set_snow(Some(PrecipitationConfig::snow()));
        assert!(doc.rain().is_some());
        assert!(doc.snow().is_some());
        doc.set_rain(None);
        assert!(doc.rain().is_none());
    }

    // ---------------------------------------------------------------
    // Raster-particle / flow-field
    // ---------------------------------------------------------------

    #[test]
    fn raster_particle_config_default() {
        let cfg = RasterParticleConfig::default();
        assert_eq!(cfg.particle_count, 4096);
        assert!(cfg.speed_factor > 0.0);
        assert!(cfg.fade_opacity > 0.0 && cfg.fade_opacity <= 1.0);
        assert!(cfg.reset_rate > 0.0 && cfg.reset_rate < 1.0);
        assert!(cfg.particle_size > 0.0);
    }

    #[test]
    fn computed_raster_particle_default_disabled() {
        let cp = ComputedRasterParticle::default();
        assert!(!cp.enabled);
        assert_eq!(cp.particle_count, 0);
    }

    #[test]
    fn compute_raster_particle_without_flow_field() {
        let cfg = RasterParticleConfig::default();
        let cp = compute_raster_particle(&cfg, None);
        // No flow field → not enabled.
        assert!(!cp.enabled);
    }

    #[test]
    fn compute_raster_particle_with_flow_field() {
        let flow = FlowField {
            width: 8,
            height: 8,
            u_data: vec![1.0; 64],
            v_data: vec![0.5; 64],
            bounds: rustial_math::GeoBounds::from_coords(-10.0, -10.0, 10.0, 10.0),
            max_speed: 0.0,
        };
        let cfg = RasterParticleConfig::default();
        let cp = compute_raster_particle(&cfg, Some(&flow));
        assert!(cp.enabled);
        assert_eq!(cp.particle_count, 4096);
        let expected_max = flow.derived_max_speed();
        assert!((cp.max_speed - expected_max).abs() < 0.001);
    }

    #[test]
    fn flow_field_derived_max_speed() {
        let flow = FlowField {
            width: 2,
            height: 2,
            u_data: vec![3.0, 0.0, -3.0, 0.0],
            v_data: vec![0.0, 4.0, 0.0, -4.0],
            bounds: rustial_math::GeoBounds::from_coords(0.0, 0.0, 1.0, 1.0),
            max_speed: 0.0,
        };
        let max = flow.derived_max_speed();
        assert!((max - 4.0).abs() < 0.001); // max(3.0, 4.0, 3.0, 4.0) = 4.0
    }

    #[test]
    fn flow_field_explicit_max_speed() {
        let flow = FlowField {
            width: 1,
            height: 1,
            u_data: vec![1.0],
            v_data: vec![1.0],
            bounds: rustial_math::GeoBounds::from_coords(0.0, 0.0, 1.0, 1.0),
            max_speed: 10.0,
        };
        assert_eq!(flow.derived_max_speed(), 10.0);
    }

    #[test]
    fn raster_array_source_kind() {
        let flow = FlowField {
            width: 1,
            height: 1,
            u_data: vec![0.0],
            v_data: vec![0.0],
            bounds: rustial_math::GeoBounds::from_coords(0.0, 0.0, 1.0, 1.0),
            max_speed: 0.0,
        };
        let src = StyleSource::RasterArray(RasterArraySource::new(flow));
        assert_eq!(src.kind(), StyleSourceKind::RasterArray);
        assert_eq!(StyleSourceKind::RasterArray.as_str(), "raster-array");
    }

    #[test]
    fn raster_particle_style_layer_meta() {
        let layer = RasterParticleStyleLayer::new("wind", "wind-source");
        let style_layer = StyleLayer::RasterParticle(layer);
        assert_eq!(style_layer.meta().id, "wind");
        assert_eq!(style_layer.source_id(), Some("wind-source"));
        assert!(!style_layer.has_feature_state_driven_paint());
        let empty_fs = HashMap::new();
        let ctx = StyleEvalContextFull::new(10.0, &empty_fs);
        assert!(style_layer.resolve_style_with_feature_state(&ctx).is_none());
    }

    #[test]
    fn raster_particle_style_layer_with_config() {
        let cfg = RasterParticleConfig {
            particle_count: 8192,
            speed_factor: 0.5,
            ..Default::default()
        };
        let layer = RasterParticleStyleLayer::new("current", "ocean").with_config(cfg);
        assert_eq!(layer.config.particle_count, 8192);
        assert!((layer.config.speed_factor - 0.5).abs() < 0.001);
    }

    // -----------------------------------------------------------------
    // Slot-based layer ordering (Phase 8 Tier 3)
    // -----------------------------------------------------------------

    fn bg(id: &str) -> StyleLayer {
        StyleLayer::Background(BackgroundStyleLayer::new(id, [0.0, 0.0, 0.0, 1.0]))
    }

    fn bg_in_slot(id: &str, slot: LayerSlot) -> StyleLayer {
        let mut layer = bg(id);
        layer.meta_mut().slot = Some(slot);
        layer
    }

    #[test]
    fn layer_slot_rank_order() {
        assert!(LayerSlot::Bottom.rank() < LayerSlot::Middle.rank());
        assert!(LayerSlot::Middle.rank() < LayerSlot::Top.rank());
    }

    #[test]
    fn layer_slot_parses_case_insensitive() {
        assert_eq!(LayerSlot::from_str_ci("bottom"), Some(LayerSlot::Bottom));
        assert_eq!(LayerSlot::from_str_ci("MIDDLE"), Some(LayerSlot::Middle));
        assert_eq!(LayerSlot::from_str_ci("Top"), Some(LayerSlot::Top));
        assert_eq!(LayerSlot::from_str_ci("other"), None);
    }

    #[test]
    fn layer_slot_as_str_roundtrip() {
        for s in [LayerSlot::Bottom, LayerSlot::Middle, LayerSlot::Top] {
            assert_eq!(LayerSlot::from_str_ci(s.as_str()), Some(s));
        }
    }

    #[test]
    fn slotted_layers_sort_by_slot_rank() {
        let mut doc = StyleDocument::new();
        // Insert in scrambled order
        doc.add_layer(bg_in_slot("t1", LayerSlot::Top)).unwrap();
        doc.add_layer(bg_in_slot("b1", LayerSlot::Bottom)).unwrap();
        doc.add_layer(bg_in_slot("m1", LayerSlot::Middle)).unwrap();
        doc.add_layer(bg_in_slot("t2", LayerSlot::Top)).unwrap();
        doc.add_layer(bg_in_slot("b2", LayerSlot::Bottom)).unwrap();

        let order: Vec<&str> = doc.layers().iter().map(|l| l.id()).collect();
        assert_eq!(order, vec!["b1", "b2", "m1", "t1", "t2"]);
    }

    #[test]
    fn unslotted_layers_go_on_top() {
        let mut doc = StyleDocument::new();
        doc.add_layer(bg_in_slot("m1", LayerSlot::Middle)).unwrap();
        doc.add_layer(bg("unslotted")).unwrap();
        doc.add_layer(bg_in_slot("t1", LayerSlot::Top)).unwrap();
        doc.add_layer(bg_in_slot("b1", LayerSlot::Bottom)).unwrap();

        let order: Vec<&str> = doc.layers().iter().map(|l| l.id()).collect();
        assert_eq!(order, vec!["b1", "m1", "t1", "unslotted"]);
    }

    #[test]
    fn unslotted_layers_preserve_insertion_order() {
        let mut doc = StyleDocument::new();
        doc.add_layer(bg("a")).unwrap();
        doc.add_layer(bg("b")).unwrap();
        doc.add_layer(bg("c")).unwrap();
        let order: Vec<&str> = doc.layers().iter().map(|l| l.id()).collect();
        assert_eq!(order, vec!["a", "b", "c"]);
    }

    #[test]
    fn add_layer_in_slot_helper_sets_slot() {
        let mut doc = StyleDocument::new();
        doc.add_layer_in_slot(bg("x"), LayerSlot::Middle).unwrap();
        assert_eq!(doc.layer_slot("x"), Some(LayerSlot::Middle));
    }

    #[test]
    fn layer_ids_in_slot_filters_correctly() {
        let mut doc = StyleDocument::new();
        doc.add_layer(bg_in_slot("b1", LayerSlot::Bottom)).unwrap();
        doc.add_layer(bg_in_slot("m1", LayerSlot::Middle)).unwrap();
        doc.add_layer(bg_in_slot("b2", LayerSlot::Bottom)).unwrap();
        assert_eq!(doc.layer_ids_in_slot(LayerSlot::Bottom), vec!["b1", "b2"]);
        assert_eq!(doc.layer_ids_in_slot(LayerSlot::Middle), vec!["m1"]);
        assert!(doc.layer_ids_in_slot(LayerSlot::Top).is_empty());
    }

    #[test]
    fn duplicate_id_rejected_in_slot_insertion() {
        let mut doc = StyleDocument::new();
        doc.add_layer(bg_in_slot("x", LayerSlot::Bottom)).unwrap();
        assert!(doc.add_layer(bg_in_slot("x", LayerSlot::Top)).is_err());
    }
