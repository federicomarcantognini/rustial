use super::*;
use crate::geometry::{Feature, FeatureCollection, Geometry, Point};
use crate::models::{
    ModelAsset, ModelGeometry, ModelGeometryId, ModelMaterialId, ModelNode, ModelNodeId,
    ModelPlacement, ModelPrimitive, ModelScene, ModelSceneId, PbrMaterial,
};
use crate::style::{GeoJsonSource, ModelSource, VectorTileSource};
use crate::tiles::tile_source::{TileResponse, TileSource};
use rustial_math::{GeoCoord, TileId};

#[derive(Clone, Default)]
struct StubTileSource;

impl TileSource for StubTileSource {
    fn request(&self, _id: TileId) {}
    fn poll(&self) -> Vec<(TileId, Result<TileResponse, crate::TileError>)> {
        Vec::new()
    }
}

fn sample_features() -> FeatureCollection {
    FeatureCollection {
        features: vec![Feature {
            geometry: Geometry::Point(Point {
                coord: GeoCoord::from_lat_lon(51.1, 17.0),
            }),
            properties: HashMap::new(),
        }],
    }
}

fn sample_model_asset() -> ModelAsset {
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
    .expect("valid sample model")
}

fn production_ingestion_style_json() -> &'static str {
    r##"
            {
                "version": 8,
                "name": "production-style",
                "glyphs": "https://assets.example.test/fonts/{fontstack}/{range}.pbf",
                "sprite": "https://assets.example.test/sprites/basic",
                "center": [17.0, 51.1],
                "zoom": 12,
                "sources": {
                    "streets": {
                        "type": "vector",
                        "url": "https://tiles.example.test/streets.json",
                        "attribution": "Example Maps",
                        "minzoom": 0,
                        "maxzoom": 14
                    },
                    "places": {
                        "type": "geojson",
                        "data": { "type": "FeatureCollection", "features": [] }
                    }
                },
                "layers": [
                    {
                        "id": "labels",
                        "type": "symbol",
                        "source": "streets",
                        "source-layer": "poi",
                        "layout": {
                            "text-field": ["get", "name"],
                            "text-font": ["Noto Sans Regular"],
                            "icon-image": "marker"
                        }
                    },
                    {
                        "id": "places",
                        "type": "circle",
                        "source": "places"
                    }
                ]
            }
            "##
}

#[test]
fn production_ingestion_preflight_reports_missing_bindings() {
    let spec = parse_style_json(production_ingestion_style_json()).expect("parse spec");
    let report = spec.preflight_ingestion(&StyleIngestionBindings::new());

    assert!(!report.is_runnable());
    assert!(report.missing_count() >= 5);
    assert!(report.missing_requirements().any(|requirement| {
        requirement.kind == StyleIngestionRequirementKind::RuntimeSource
            && requirement.id.as_deref() == Some("streets")
    }));
    assert!(report.missing_requirements().any(|requirement| {
        requirement.kind == StyleIngestionRequirementKind::TileJson
            && requirement.id.as_deref() == Some("streets")
    }));
    assert!(report
        .missing_requirements()
        .any(|requirement| requirement.kind == StyleIngestionRequirementKind::SpriteJson));
    assert!(report
        .missing_requirements()
        .any(|requirement| requirement.kind == StyleIngestionRequirementKind::SpriteImage));
    assert!(report
        .missing_requirements()
        .any(|requirement| requirement.kind == StyleIngestionRequirementKind::CameraState));
    assert!(!report
        .missing_requirements()
        .any(|requirement| requirement.kind == StyleIngestionRequirementKind::GlyphTemplate));
}

#[test]
fn production_ingestion_resolves_when_bindings_are_complete() {
    let bindings = StyleIngestionBindings::new()
        .bind_source(
            "streets",
            StyleSource::VectorTile(VectorTileSource::new(sample_features())),
        )
        .bind_tilejson(
            "streets",
            TileJson::with_tiles(vec!["https://tiles.example.test/{z}/{x}/{y}.pbf".into()]),
        )
        .bind_source(
            "places",
            StyleSource::GeoJson(GeoJsonSource::new(sample_features())),
        )
        .bind_sprite_json()
        .bind_sprite_image()
        .bind_camera_state();

    let result =
        ingest_style_json(production_ingestion_style_json(), &bindings).expect("ingest style");

    assert!(result.report.is_runnable());
    assert_eq!(result.report.missing_count(), 0);
    assert!(result.document.is_some());
}

#[test]
fn parses_and_resolves_style_json() {
    let json = r##"
    {
      "version": 8,
      "projection": { "type": "equirectangular" },
       "terrain": { "source": "dem" },
       "sources": {
         "base": { "type": "raster" },
         "dem": { "type": "raster-dem" },
         "places": { "type": "geojson" },
         "labels": { "type": "vector" },
         "hero": { "type": "model" }
       },
       "layers": [
         { "id": "bg", "type": "background", "paint": { "background-color": "#112233" } },
         { "id": "raster", "type": "raster", "source": "base", "paint": { "raster-opacity": 0.75 } },
         { "id": "fill", "type": "fill", "source": "places", "paint": { "fill-color": "#ff0000" } },
         { "id": "symbol", "type": "symbol", "source": "labels", "layout": { "text-field": "name", "text-size": 18 }, "paint": { "text-color": "#00ff00" } },
         { "id": "model", "type": "model", "source": "hero" }
       ]
    }
    "##;

    let spec = parse_style_json(json).expect("parse spec");
    let mut registry = StyleSourceRegistry::new();
    registry.set_source(
        "base",
        StyleSource::Raster(crate::style::RasterSource::new(|| Box::new(StubTileSource))),
    );
    registry.set_source(
        "dem",
        StyleSource::Terrain(crate::style::TerrainSource::new(|| {
            Box::new(crate::terrain::FlatElevationSource::new(4, 4))
        })),
    );
    registry.set_source(
        "places",
        StyleSource::GeoJson(GeoJsonSource::new(sample_features())),
    );
    registry.set_source(
        "labels",
        StyleSource::VectorTile(VectorTileSource::new(sample_features())),
    );
    registry.set_source(
        "hero",
        StyleSource::Model(ModelSource::new(vec![ModelPlacement::new(
            sample_model_asset(),
            GeoCoord::from_lat_lon(0.0, 0.0),
        )])),
    );

    let document = spec.resolve(&registry).expect("resolve");
    assert_eq!(document.layers().len(), 5);
    assert_eq!(document.terrain_source(), Some("dem"));
    assert_eq!(document.projection(), StyleProjection::Equirectangular);
}

#[test]
fn parses_top_level_string_concat_expression() {
    let expr = string_value_from_json(
        "symbol",
        "text-field",
        &serde_json::json!([
            "concat",
            "Road ",
            ["get", "name"],
            " / ",
            ["upcase", ["get", "class"]]
        ]),
    )
    .expect("parse concat expression");

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_string(),
        crate::geometry::PropertyValue::String("A1".to_string()),
    );
    properties.insert(
        "class".to_string(),
        crate::geometry::PropertyValue::String("primary".to_string()),
    );
    let ctx = crate::expression::ExprEvalContext::with_feature(10.0, &properties);

    assert_eq!(expr.evaluate_with_properties(&ctx), "Road A1 / PRIMARY");
    assert!(expr.is_data_driven());
}

#[test]
fn parses_top_level_to_string_expression() {
    let expr = string_value_from_json(
        "symbol",
        "text-field",
        &serde_json::json!([
            "concat",
            "rank=",
            ["to-string", ["get", "rank"]],
            "; sum=",
            ["to-string", ["+", 2, 3]],
            "; visible=",
            ["to-string", ["has", "rank"]]
        ]),
    )
    .expect("parse to-string expression");

    let mut properties = HashMap::new();
    properties.insert(
        "rank".to_string(),
        crate::geometry::PropertyValue::Number(7.0),
    );
    let ctx = crate::expression::ExprEvalContext::with_feature(10.0, &properties);

    assert_eq!(
        expr.evaluate_with_properties(&ctx),
        "rank=7; sum=5; visible=true"
    );
    assert!(expr.is_data_driven());
}

#[test]
fn parses_top_level_to_number_expression() {
    let expr = f32_value_from_json(
        "circle-radius",
        "circle-radius",
        &serde_json::json!(["+", ["to-number", ["get", "radius"]], ["to-number", true]]),
    )
    .expect("parse to-number expression");

    let mut properties = HashMap::new();
    properties.insert(
        "radius".to_string(),
        crate::geometry::PropertyValue::String("4.5".to_string()),
    );
    let ctx = crate::expression::ExprEvalContext::with_feature(10.0, &properties);

    assert!((expr.evaluate_with_properties(&ctx) - 5.5).abs() < f32::EPSILON);
    assert!(expr.is_data_driven());
}

#[test]
fn parses_projection_from_json_without_layers() {
    let json = r##"
    {
      "version": 8,
      "projection": { "type": "globe" },
       "sources": {},
       "layers": []
     }
     "##;

    let spec = parse_style_json(json).expect("parse spec");
    assert!(matches!(
        spec.projection,
        Some(StyleSpecProjection {
            projection_type: StyleSpecProjectionType::Globe
        })
    ));

    let registry = StyleSourceRegistry::new();
    let document = spec.resolve(&registry).expect("resolve");
    assert_eq!(document.projection(), StyleProjection::Globe);
}

#[test]
fn parses_vertical_perspective_projection_from_json() {
    let json = r##"
    {
      "version": 8,
      "projection": { "type": "vertical-perspective" },
      "sources": {},
      "layers": []
    }
    "##;

    let spec = parse_style_json(json).expect("parse spec");
    assert!(matches!(
        spec.projection,
        Some(StyleSpecProjection {
            projection_type: StyleSpecProjectionType::VerticalPerspective
        })
    ));

    let registry = StyleSourceRegistry::new();
    let document = spec.resolve(&registry).expect("resolve");
    assert_eq!(document.projection(), StyleProjection::VerticalPerspective);
}

#[test]
fn resolves_additional_directional_lights_as_fills() {
    let lights = [
        StyleSpecLight {
            light_type: StyleSpecLightType::Directional,
            properties: StyleSpecLightProperties {
                direction: Some([210.0, 45.0]),
                ..Default::default()
            },
        },
        StyleSpecLight {
            light_type: StyleSpecLightType::Directional,
            properties: StyleSpecLightProperties {
                direction: Some([40.0, 20.0]),
                intensity: Some(0.25),
                ..Default::default()
            },
        },
    ];
    let config = resolve_lights(&lights);
    assert_eq!(config.directional.direction, [210.0, 45.0]);
    assert_eq!(config.fills.len(), 1);
    assert_eq!(config.fills[0].direction, [40.0, 20.0]);
    assert_eq!(config.fills[0].intensity, 0.25);
}

#[test]
fn parses_zoom_stop_values_from_json() {
    let json = r##"
    {
      "version": 8,
      "sources": { "places": { "type": "geojson" } },
      "layers": [
        {
          "id": "circles",
          "type": "circle",
          "source": "places",
          "paint": {
            "circle-radius": { "stops": [[5, 4], [10, 12]] },
            "circle-color": { "stops": [[5, "#000000"], [10, "#ffffff"]] }
          }
        }
      ]
    }
    "##;

    let spec = parse_style_json(json).expect("parse spec");
    let mut registry = StyleSourceRegistry::new();
    registry.set_source(
        "places",
        StyleSource::GeoJson(GeoJsonSource::new(sample_features())),
    );
    let document = spec.resolve(&registry).expect("resolve");

    match &document.layers()[0] {
        StyleLayer::Circle(layer) => {
            assert!(matches!(layer.radius, Expression::ZoomStops(_)));
            assert!(matches!(layer.color, Expression::ZoomStops(_)));
        }
        other => panic!("expected circle layer, got {other:?}"),
    }
}

#[test]
fn parses_symbol_overlap_placement_spacing_max_angle_keep_upright_writing_mode_and_offset() {
    let json = r##"
    {
      "version": 8,
      "sources": { "labels": { "type": "vector" } },
      "layers": [
        {
          "id": "symbol",
          "type": "symbol",
          "source": "labels",
          "layout": {
            "symbol-placement": "line",
            "text-allow-overlap": true,
            "icon-allow-overlap": false,
            "text-optional": true,
            "icon-optional": false,
            "text-ignore-placement": true,
            "icon-ignore-placement": false,
            "text-radial-offset": 2,
            "text-anchor": "top-right",
            "text-justify": "auto",
            "text-transform": "uppercase",
            "text-max-width": 8,
            "text-line-height": 1.5,
            "text-letter-spacing": 0.25,
            "icon-text-fit": "both",
            "icon-text-fit-padding": [1, 2, 3, 4],
            "text-variable-anchor-offset": ["top", [1, 2], "bottom", [3, 4]],
            "symbol-sort-key": 7,
            "symbol-spacing": 320,
            "text-max-angle": 90,
            "text-keep-upright": false,
            "text-field": "name",
            "text-variable-anchor": ["center", "top"],
            "text-writing-mode": "vertical",
            "text-offset": [1, 2]
          }
        }
      ]
    }
    "##;

    let spec = parse_style_json(json).expect("parse spec");
    let mut registry = StyleSourceRegistry::new();
    registry.set_source(
        "labels",
        StyleSource::VectorTile(VectorTileSource::new(sample_features())),
    );
    let document = spec.resolve(&registry).expect("resolve");

    match &document.layers()[0] {
        StyleLayer::Symbol(layer) => {
            assert_eq!(
                layer.text_allow_overlap.as_ref().map(Expression::evaluate),
                Some(true)
            );
            assert_eq!(
                layer.icon_allow_overlap.as_ref().map(Expression::evaluate),
                Some(false)
            );
            assert_eq!(
                layer.text_optional.as_ref().map(Expression::evaluate),
                Some(true)
            );
            assert_eq!(
                layer.icon_optional.as_ref().map(Expression::evaluate),
                Some(false)
            );
            assert_eq!(
                layer
                    .text_ignore_placement
                    .as_ref()
                    .map(Expression::evaluate),
                Some(true)
            );
            assert_eq!(
                layer
                    .icon_ignore_placement
                    .as_ref()
                    .map(Expression::evaluate),
                Some(false)
            );
            assert_eq!(
                layer.radial_offset.as_ref().map(Expression::evaluate),
                Some(2.0)
            );
            assert_eq!(layer.anchor, SymbolAnchor::TopRight);
            assert_eq!(layer.justify.evaluate(), SymbolTextJustify::Auto);
            assert_eq!(layer.transform.evaluate(), SymbolTextTransform::Uppercase);
            assert_eq!(
                layer.max_width.as_ref().map(Expression::evaluate),
                Some(8.0)
            );
            assert_eq!(
                layer.line_height.as_ref().map(Expression::evaluate),
                Some(1.5)
            );
            assert_eq!(
                layer.letter_spacing.as_ref().map(Expression::evaluate),
                Some(0.25)
            );
            assert_eq!(layer.icon_text_fit.evaluate(), SymbolIconTextFit::Both);
            assert_eq!(layer.icon_text_fit_padding, [1.0, 2.0, 3.0, 4.0]);
            assert_eq!(
                layer.variable_anchor_offsets,
                Some(vec![
                    (SymbolAnchor::Top, [1.0, 2.0]),
                    (SymbolAnchor::Bottom, [3.0, 4.0]),
                ])
            );
            assert_eq!(layer.sort_key.as_ref().map(Expression::evaluate), Some(7.0));
            assert_eq!(layer.placement, SymbolPlacement::Line);
            assert_eq!(layer.spacing.evaluate(), 320.0);
            assert_eq!(layer.max_angle.evaluate(), 90.0);
            assert!(!layer.keep_upright.evaluate());
            assert_eq!(
                layer.variable_anchors,
                vec![SymbolAnchor::Center, SymbolAnchor::Top]
            );
            assert_eq!(layer.writing_mode, SymbolWritingMode::Vertical);
            assert_eq!(layer.offset, [1.0, 2.0]);
        }
        other => panic!("expected symbol layer, got {other:?}"),
    }
}

#[test]
fn parses_source_layer_for_vector_style_layers() {
    let json = r##"
    {
      "version": 8,
      "sources": { "labels": { "type": "vector" } },
      "layers": [
        {
          "id": "roads",
          "type": "line",
          "source": "labels",
          "source-layer": "transport"
        }
      ]
    }
    "##;

    let spec = parse_style_json(json).expect("parse spec");
    assert_eq!(spec.layers.len(), 1);
    assert_eq!(spec.layers[0].source_layer.as_deref(), Some("transport"));

    let mut registry = StyleSourceRegistry::new();
    let mut source_layers = HashMap::new();
    source_layers.insert(
        "transport".to_string(),
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::from_lat_lon(1.0, 2.0),
                }),
                properties: HashMap::new(),
            }],
        },
    );
    registry.set_source(
        "labels",
        StyleSource::VectorTile(VectorTileSource::from_source_layers(source_layers)),
    );

    let document = spec.resolve(&registry).expect("resolve");
    match &document.layers()[0] {
        StyleLayer::Line(layer) => {
            assert_eq!(layer.source_layer.as_deref(), Some("transport"));
        }
        other => panic!("expected line layer, got {other:?}"),
    }
}

#[test]
fn parses_and_applies_style_filters_to_vector_runtime_layers() {
    let json = r##"
    {
      "version": 8,
      "sources": { "roads": { "type": "vector" } },
      "layers": [
        {
          "id": "primary-roads",
          "type": "line",
          "source": "roads",
          "filter": ["all", ["==", ["get", "class"], "primary"], [">=", ["get", "lanes"], 2]]
        }
      ]
    }
    "##;

    let spec = parse_style_json(json).expect("parse spec");
    let mut registry = StyleSourceRegistry::new();
    let mut primary = Feature {
        geometry: Geometry::Point(Point {
            coord: GeoCoord::from_lat_lon(1.0, 2.0),
        }),
        properties: HashMap::new(),
    };
    primary.properties.insert(
        "class".to_owned(),
        crate::geometry::PropertyValue::String("primary".to_owned()),
    );
    primary.properties.insert(
        "lanes".to_owned(),
        crate::geometry::PropertyValue::Number(3.0),
    );
    let mut secondary = primary.clone();
    secondary.properties.insert(
        "class".to_owned(),
        crate::geometry::PropertyValue::String("secondary".to_owned()),
    );
    registry.set_source(
        "roads",
        StyleSource::VectorTile(VectorTileSource::new(FeatureCollection {
            features: vec![primary, secondary],
        })),
    );

    let document = spec.resolve(&registry).expect("resolve");
    assert!(document.layers()[0].meta().filter.is_some());
    let runtime = document.to_runtime_layers().expect("runtime layers");
    let vector = runtime[0]
        .as_any()
        .downcast_ref::<crate::layers::VectorLayer>()
        .expect("vector layer");
    assert_eq!(vector.features.features.len(), 1);
    assert_eq!(
        vector.features.features[0].properties.get("class"),
        Some(&crate::geometry::PropertyValue::String(
            "primary".to_owned()
        ))
    );
}

#[test]
fn resolves_source_options_to_runtime_source_state() {
    let json = r##"
    {
      "version": 8,
      "sources": {
        "tiles": { "type": "vector", "minzoom": 3, "maxzoom": 12 },
        "points": { "type": "geojson", "cluster": true, "clusterMaxZoom": 10, "clusterRadius": 42 }
      },
      "layers": []
    }
    "##;

    let spec = parse_style_json(json).expect("parse spec");
    let mut registry = StyleSourceRegistry::new();
    registry.set_source(
        "tiles",
        StyleSource::VectorTile(VectorTileSource::new(sample_features())),
    );
    registry.set_source(
        "points",
        StyleSource::GeoJson(GeoJsonSource::new(sample_features())),
    );

    let document = spec.resolve(&registry).expect("resolve");
    match document.source("tiles") {
        Some(StyleSource::VectorTile(source)) => {
            assert_eq!(source.selection.source_min_zoom, 3);
            assert_eq!(source.selection.source_max_zoom, 12);
        }
        other => panic!("expected vector source, got {other:?}"),
    }
    match document.source("points") {
        Some(StyleSource::GeoJson(source)) => assert!(source.is_clustered()),
        other => panic!("expected geojson source, got {other:?}"),
    }
}

// -----------------------------------------------------------------------
// Expression JSON parsing tests
// -----------------------------------------------------------------------

#[test]
fn f32_expression_interpolate_on_zoom() {
    let json = r##"
    {
      "version": 8,
      "sources": { "s": { "type": "vector" } },
      "layers": [
        {
          "id": "l",
          "type": "line",
          "source": "s",
          "paint": {
            "line-width": ["interpolate", ["linear"], ["zoom"], 0, 1, 20, 10]
          }
        }
      ]
    }
    "##;
    let spec = parse_style_json(json).expect("parse");
    let mut registry = StyleSourceRegistry::new();
    registry.set_source(
        "s",
        StyleSource::VectorTile(VectorTileSource::new(sample_features())),
    );
    let doc = spec.resolve(&registry).expect("resolve");
    match &doc.layers()[0] {
        StyleLayer::Line(layer) => {
            let ctx = crate::style::StyleEvalContext::new(10.0);
            let width = layer.width.evaluate_with_context(ctx);
            assert!((width - 5.5).abs() < 0.1, "expected ~5.5, got {width}");
        }
        other => panic!("expected line, got {other:?}"),
    }
}

#[test]
fn f32_expression_step_on_zoom() {
    let json = r##"
    {
      "version": 8,
      "sources": { "s": { "type": "vector" } },
      "layers": [
        {
          "id": "l",
          "type": "circle",
          "source": "s",
          "paint": {
            "circle-radius": ["step", ["zoom"], 2, 5, 4, 10, 8]
          }
        }
      ]
    }
    "##;
    let spec = parse_style_json(json).expect("parse");
    let mut registry = StyleSourceRegistry::new();
    registry.set_source(
        "s",
        StyleSource::VectorTile(VectorTileSource::new(sample_features())),
    );
    let doc = spec.resolve(&registry).expect("resolve");
    match &doc.layers()[0] {
        StyleLayer::Circle(layer) => {
            use crate::expression::ExprEvalContext;
            // Below first stop
            assert!(
                (layer.radius.eval_full(&ExprEvalContext::zoom_only(3.0)) - 2.0).abs()
                    < f32::EPSILON
            );
            // At first stop
            assert!(
                (layer.radius.eval_full(&ExprEvalContext::zoom_only(5.0)) - 4.0).abs()
                    < f32::EPSILON
            );
            // Between stops
            assert!(
                (layer.radius.eval_full(&ExprEvalContext::zoom_only(7.0)) - 4.0).abs()
                    < f32::EPSILON
            );
            // At second stop
            assert!(
                (layer.radius.eval_full(&ExprEvalContext::zoom_only(10.0)) - 8.0).abs()
                    < f32::EPSILON
            );
            // Above all stops
            assert!(
                (layer.radius.eval_full(&ExprEvalContext::zoom_only(15.0)) - 8.0).abs()
                    < f32::EPSILON
            );
        }
        other => panic!("expected circle, got {other:?}"),
    }
}

#[test]
fn color_expression_match_on_property() {
    let json = r##"
    {
      "version": 8,
      "sources": { "s": { "type": "vector" } },
      "layers": [
        {
          "id": "l",
          "type": "fill",
          "source": "s",
          "paint": {
            "fill-color": ["match", ["get", "type"], "residential", "#0000ff", "commercial", "#ff0000", "#888888"]
          }
        }
      ]
    }
    "##;
    let spec = parse_style_json(json).expect("parse");
    let mut registry = StyleSourceRegistry::new();
    registry.set_source(
        "s",
        StyleSource::VectorTile(VectorTileSource::new(sample_features())),
    );
    let doc = spec.resolve(&registry).expect("resolve");
    match &doc.layers()[0] {
        StyleLayer::Fill(layer) => {
            use crate::expression::ExprEvalContext;
            use crate::geometry::PropertyValue;

            let mut props = std::collections::HashMap::new();
            props.insert(
                "type".to_string(),
                PropertyValue::String("residential".to_string()),
            );
            let ctx = ExprEvalContext::with_feature(10.0, &props);
            let color = layer.fill_color.eval_full(&ctx);
            assert!((color[0] - 0.0).abs() < 0.01);
            assert!((color[2] - 1.0).abs() < 0.01);

            props.insert(
                "type".to_string(),
                PropertyValue::String("commercial".to_string()),
            );
            let ctx = ExprEvalContext::with_feature(10.0, &props);
            let color = layer.fill_color.eval_full(&ctx);
            assert!((color[0] - 1.0).abs() < 0.01);
            assert!((color[2] - 0.0).abs() < 0.01);

            // fallback
            props.insert(
                "type".to_string(),
                PropertyValue::String("industrial".to_string()),
            );
            let ctx = ExprEvalContext::with_feature(10.0, &props);
            let color = layer.fill_color.eval_full(&ctx);
            assert!((color[0] - 0.533).abs() < 0.01);
        }
        other => panic!("expected fill, got {other:?}"),
    }
}

#[test]
fn f32_expression_get_property() {
    let json = r##"
    {
      "version": 8,
      "sources": { "s": { "type": "vector" } },
      "layers": [
        {
          "id": "l",
          "type": "fill-extrusion",
          "source": "s",
          "paint": {
            "fill-extrusion-height": ["get", "height"],
            "fill-extrusion-base": ["get", "base"]
          }
        }
      ]
    }
    "##;
    let spec = parse_style_json(json).expect("parse");
    let mut registry = StyleSourceRegistry::new();
    registry.set_source(
        "s",
        StyleSource::VectorTile(VectorTileSource::new(sample_features())),
    );
    let doc = spec.resolve(&registry).expect("resolve");
    match &doc.layers()[0] {
        StyleLayer::FillExtrusion(layer) => {
            use crate::expression::ExprEvalContext;
            use crate::geometry::PropertyValue;
            let mut props = std::collections::HashMap::new();
            props.insert("height".to_string(), PropertyValue::Number(50.0));
            props.insert("base".to_string(), PropertyValue::Number(10.0));
            let ctx = ExprEvalContext::with_feature(14.0, &props);
            assert!((layer.height.eval_full(&ctx) - 50.0).abs() < f32::EPSILON);
            assert!((layer.base.eval_full(&ctx) - 10.0).abs() < f32::EPSILON);
        }
        other => panic!("expected fill-extrusion, got {other:?}"),
    }
}

#[test]
fn f32_expression_case_with_comparison() {
    let json = r##"
    {
      "version": 8,
      "sources": { "s": { "type": "vector" } },
      "layers": [
        {
          "id": "l",
          "type": "line",
          "source": "s",
          "paint": {
            "line-width": ["case", [">", ["get", "lanes"], 2], 8, 2]
          }
        }
      ]
    }
    "##;
    let spec = parse_style_json(json).expect("parse");
    let mut registry = StyleSourceRegistry::new();
    registry.set_source(
        "s",
        StyleSource::VectorTile(VectorTileSource::new(sample_features())),
    );
    let doc = spec.resolve(&registry).expect("resolve");
    match &doc.layers()[0] {
        StyleLayer::Line(layer) => {
            use crate::expression::ExprEvalContext;
            use crate::geometry::PropertyValue;

            // lanes = 4 > 2, so width = 8
            let mut props = std::collections::HashMap::new();
            props.insert("lanes".to_string(), PropertyValue::Number(4.0));
            let ctx = ExprEvalContext::with_feature(14.0, &props);
            assert!((layer.width.eval_full(&ctx) - 8.0).abs() < f32::EPSILON);

            // lanes = 1, not > 2, so width = 2 (fallback)
            props.insert("lanes".to_string(), PropertyValue::Number(1.0));
            let ctx = ExprEvalContext::with_feature(14.0, &props);
            assert!((layer.width.eval_full(&ctx) - 2.0).abs() < f32::EPSILON);
        }
        other => panic!("expected line, got {other:?}"),
    }
}

#[test]
fn style_compatibility_matrix_doc_is_current() {
    let docs = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/reference/style-spec-compatibility.md"
    ));
    assert_eq!(
        docs.replace("\r\n", "\n"),
        style_spec_compatibility_matrix_markdown()
    );
}

#[test]
fn audits_real_mapbox_style_fixture_without_rejections() {
    // Vendored inline Mapbox-format render-test style (modeled on the
    // upstream `zoom-visibility/in-range` fixture). Kept self-contained
    // rather than reading the gitignored `resources/mapbox-gl-js` checkout,
    // so the audit contract builds and runs without any external fixture.
    let json = r##"
            {
                "version": 8,
                "name": "zoom-visibility-in-range",
                "metadata": { "test": "render/zoom-visibility/in-range" },
                "sprite": "https://example.test/sprite",
                "glyphs": "https://example.test/fonts/{fontstack}/{range}.pbf",
                "sources": {
                    "geojson": {
                        "type": "geojson",
                        "data": { "type": "FeatureCollection", "features": [] }
                    }
                },
                "layers": [
                    {
                        "id": "background",
                        "type": "background",
                        "paint": { "background-color": "#101418" }
                    },
                    {
                        "id": "water",
                        "type": "fill",
                        "source": "geojson",
                        "paint": {
                            "fill-color": "#1b3a5b",
                            "fill-opacity": 0.8
                        }
                    }
                ]
            }
            "##;

    let report = audit_style_json_compatibility(json).expect("audit fixture");
    assert!(report.has_status(StyleCompatibilityStatus::Supported));
    assert!(report.has_status(StyleCompatibilityStatus::IgnoredWithWarning));
    assert!(!report.has_status(StyleCompatibilityStatus::Rejected));
}

#[test]
fn audits_maplibre_mapbox_degradation_contract() {
    let json = r##"
            {
                "version": 8,
                "name": "compatibility-fixture",
                "sprite": "https://example.test/sprite",
                "glyphs": "https://example.test/fonts/{fontstack}/{range}.pbf",
                "imports": [{ "id": "basemap", "url": "mapbox://styles/mapbox/standard" }],
                "sources": {
                    "roads": {
                        "type": "vector",
                        "url": "mapbox://mapbox.mapbox-streets-v8"
                    }
                },
                "layers": [
                    {
                        "id": "road-casing",
                        "type": "line",
                        "source": "roads",
                        "source-layer": "road",
                        "filter": ["==", ["get", "class"], "primary"],
                        "layout": {
                            "line-cap": "round"
                        },
                        "paint": {
                            "line-color": ["interpolate", ["linear"], ["zoom"], 5, "#888888", 14, "#ffffff"],
                            "line-width": ["unsupported-op", ["zoom"]]
                        }
                    }
                ]
            }
            "##;

    let report = audit_style_json_compatibility(json).expect("audit fixture");
    assert!(report.has_status(StyleCompatibilityStatus::Supported));
    assert!(report.has_status(StyleCompatibilityStatus::IgnoredWithWarning));
    assert!(report.has_status(StyleCompatibilityStatus::Planned));
    assert!(report.has_status(StyleCompatibilityStatus::Rejected));
    assert!(report
        .findings
        .iter()
        .any(|finding| finding.item == "filter"
            && finding.status == StyleCompatibilityStatus::Supported));
    assert!(report.findings.iter().any(|finding| {
        finding.item == "unsupported-op" && finding.status == StyleCompatibilityStatus::Rejected
    }));
}
