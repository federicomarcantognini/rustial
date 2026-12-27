use super::*;

#[test]
fn symbol_candidates_point_placement_skips_lines() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Road".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(two_point_line()),
                properties,
            }],
        },
        style,
    );

    assert!(layer.symbol_candidates().is_empty());
}

#[test]
fn symbol_candidates_text_only_use_text_overlap_flag() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_text_allow_overlap = true;
    style.symbol_icon_allow_overlap = false;

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Label".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(origin_point()),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert_eq!(candidates.len(), 1);
    assert!(candidates[0].allow_overlap);
}

#[test]
fn symbol_candidates_use_fixed_text_anchor_when_variable_anchors_absent() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_text_anchor = SymbolAnchor::TopRight;
    style.symbol_anchors = vec![SymbolAnchor::TopRight];

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Label".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(origin_point()),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].anchors, vec![SymbolAnchor::TopRight]);
}

#[test]
fn symbol_candidates_propagate_text_radial_offset() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_text_anchor = SymbolAnchor::Top;
    style.symbol_anchors = vec![SymbolAnchor::Top];
    style.symbol_text_radial_offset = Some(2.0);

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Label".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(origin_point()),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].radial_offset, Some(2.0));
}

#[test]
fn symbol_candidates_propagate_text_max_width() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_text_max_width = Some(6.0);

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Long label".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(origin_point()),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].text_max_width, Some(6.0));
}

#[test]
fn symbol_candidates_propagate_text_line_height() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_text_line_height = Some(1.5);

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Long label".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(origin_point()),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].text_line_height, Some(1.5));
}

#[test]
fn symbol_candidates_propagate_text_letter_spacing() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_text_letter_spacing = Some(0.25);

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Long label".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(origin_point()),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].text_letter_spacing, Some(0.25));
}

#[test]
fn symbol_candidates_apply_uppercase_text_transform() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_text_transform = SymbolTextTransform::Uppercase;

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Main Street".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(origin_point()),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].text.as_deref(), Some("MAIN STREET"));
}

#[test]
fn symbol_candidates_apply_lowercase_text_transform() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_text_transform = SymbolTextTransform::Lowercase;

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Main Street".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(origin_point()),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].text.as_deref(), Some("main street"));
}

#[test]
fn symbol_candidates_keep_variable_anchor_priority_over_fixed_anchor() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_text_anchor = SymbolAnchor::BottomLeft;
    style.symbol_anchors = vec![SymbolAnchor::Center, SymbolAnchor::Top];

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Label".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(origin_point()),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert_eq!(candidates.len(), 1);
    assert_eq!(
        candidates[0].anchors,
        vec![SymbolAnchor::Center, SymbolAnchor::Top]
    );
}

#[test]
fn symbol_candidates_use_variable_anchor_offset_order_when_present() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_text_anchor = SymbolAnchor::BottomLeft;
    style.symbol_anchors = vec![SymbolAnchor::Center];
    style.symbol_variable_anchor_offsets = Some(vec![
        (SymbolAnchor::Top, [1.0, 2.0]),
        (SymbolAnchor::Right, [3.0, 4.0]),
    ]);

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Label".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(origin_point()),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert_eq!(candidates.len(), 1);
    assert_eq!(
        candidates[0].anchors,
        vec![SymbolAnchor::Top, SymbolAnchor::Right]
    );
    assert_eq!(
        candidates[0].variable_anchor_offsets,
        Some(vec![
            (SymbolAnchor::Top, [1.0, 2.0]),
            (SymbolAnchor::Right, [3.0, 4.0]),
        ])
    );
}

#[test]
fn symbol_candidates_text_and_icon_require_both_overlap_flags() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_icon_image = Some("marker".to_owned());
    style.symbol_text_allow_overlap = true;
    style.symbol_icon_allow_overlap = false;

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Label".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(origin_point()),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert_eq!(candidates.len(), 1);
    assert!(!candidates[0].allow_overlap);
}

#[test]
fn symbol_candidates_text_only_use_text_ignore_placement_flag() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_text_ignore_placement = true;
    style.symbol_icon_ignore_placement = false;

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Label".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(origin_point()),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert_eq!(candidates.len(), 1);
    assert!(candidates[0].ignore_placement);
}

#[test]
fn symbol_candidates_text_and_icon_require_both_ignore_flags() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_icon_image = Some("marker".to_owned());
    style.symbol_text_ignore_placement = true;
    style.symbol_icon_ignore_placement = false;

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Label".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(origin_point()),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert_eq!(candidates.len(), 1);
    assert!(!candidates[0].ignore_placement);
}

#[test]
fn symbol_candidates_emit_icon_fallback_when_text_is_optional() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_icon_image = Some("marker".to_owned());
    style.symbol_text_optional = true;

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Label".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(origin_point()),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert_eq!(candidates.len(), 2);
    assert_eq!(candidates[0].text.as_deref(), Some("Label"));
    assert_eq!(candidates[0].icon_image.as_deref(), Some("marker"));
    assert!(candidates[1].text.is_none());
    assert_eq!(candidates[1].icon_image.as_deref(), Some("marker"));
    assert_eq!(candidates[0].cross_tile_id, candidates[1].cross_tile_id);
    assert_eq!(
        candidates[0].placement_group_id,
        candidates[1].placement_group_id
    );
}

#[test]
fn symbol_candidates_emit_text_fallback_when_icon_is_optional() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_icon_image = Some("marker".to_owned());
    style.symbol_icon_optional = true;

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Label".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(origin_point()),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert_eq!(candidates.len(), 2);
    assert_eq!(candidates[0].text.as_deref(), Some("Label"));
    assert_eq!(candidates[0].icon_image.as_deref(), Some("marker"));
    assert_eq!(candidates[1].text.as_deref(), Some("Label"));
    assert!(candidates[1].icon_image.is_none());
    assert_eq!(candidates[0].cross_tile_id, candidates[1].cross_tile_id);
    assert_eq!(
        candidates[0].placement_group_id,
        candidates[1].placement_group_id
    );
}

#[test]
fn symbol_candidates_line_placement_repeats_anchors_with_spacing() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_placement = SymbolPlacement::Line;
    style.symbol_spacing = 1000.0;

    let start = GeoCoord::from_lat_lon(0.0, 0.0);
    let end = GeoCoord::from_lat_lon(0.0, 0.05);
    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Road".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![start, end],
                }),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert!(
        candidates.len() > 1,
        "longer lines should produce repeated anchors"
    );
    assert!(candidates
        .iter()
        .all(|candidate| (candidate.anchor.lat - 0.0).abs() < 1e-9));
    assert!(candidates
        .windows(2)
        .all(|pair| pair[0].anchor.lon < pair[1].anchor.lon));
    assert!(candidates
        .iter()
        .all(|candidate| candidate.rotation_rad.abs() < 1e-6));
    assert_eq!(candidates[0].text.as_deref(), Some("Road"));
}

#[test]
fn line_label_metrics_lru_refreshes_hits_before_eviction() {
    let mut cache = LineLabelMetricsCacheShard::with_capacity(2);
    let key_a = LineLabelTextRunKey {
        text: "Alpha".to_owned(),
        font_stack: "Test".to_owned(),
        size_px_bits: 12.0_f32.to_bits(),
        line_height_bits: 1.2_f32.to_bits(),
        letter_spacing_bits: 0.0_f32.to_bits(),
        writing_mode: SymbolWritingMode::Horizontal,
    };
    let key_b = LineLabelTextRunKey {
        text: "Beta".to_owned(),
        ..key_a.clone()
    };
    let key_c = LineLabelTextRunKey {
        text: "Gamma".to_owned(),
        ..key_a.clone()
    };
    let metrics = LineLabelTextRunMetrics {
        width_px: 10.0,
        height_px: 12.0,
    };

    cache.insert(key_a.clone(), metrics);
    cache.insert(key_b.clone(), metrics);
    assert_eq!(cache.get(&key_a), Some(metrics));
    cache.insert(key_c.clone(), metrics);

    assert!(cache.get(&key_a).is_some());
    assert!(cache.get(&key_b).is_none());
    assert!(cache.get(&key_c).is_some());
}

#[test]
fn line_label_length_cache_reuses_same_text_font_style_run() {
    let _lock = line_label_metrics_test_lock()
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    clear_line_label_metrics_cache_for_tests();
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 12.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_placement = SymbolPlacement::Line;

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Main Street".to_owned()),
    );
    let feature = Feature {
        geometry: Geometry::LineString(LineString {
            coords: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 0.01),
            ],
        }),
        properties,
    };
    let first = estimated_line_label_length_meters(&feature, &style);
    let second = estimated_line_label_length_meters(&feature, &style);
    assert!(first > 0.0);
    assert_eq!(first, second);
    assert!(
        !line_label_metrics_cache_keys_for_tests().is_empty(),
        "expected at least one cached text run"
    );
}

#[test]
fn line_label_length_uses_transformed_text_in_cached_run_key() {
    let _lock = line_label_metrics_test_lock()
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    clear_line_label_metrics_cache_for_tests();
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 10.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_placement = SymbolPlacement::Line;
    style.symbol_text_transform = SymbolTextTransform::Uppercase;

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("main".to_owned()),
    );
    let feature = Feature {
        geometry: Geometry::LineString(LineString {
            coords: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 0.01),
            ],
        }),
        properties,
    };
    let _ = estimated_line_label_length_meters(&feature, &style);
    let keys = line_label_metrics_cache_keys_for_tests();
    assert!(
        keys.iter().any(|key| key.text == "MAIN"),
        "line label metrics cache should include transformed text"
    );
}

#[test]
fn symbol_candidates_line_placement_rotates_vertical_lines() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_placement = SymbolPlacement::Line;

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("North".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![
                        GeoCoord::from_lat_lon(0.0, 0.0),
                        GeoCoord::from_lat_lon(1.0, 0.0),
                    ],
                }),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert!(!candidates.is_empty());
    assert!(candidates.iter().all(|candidate| {
        (candidate.rotation_rad.abs() - std::f32::consts::FRAC_PI_2).abs() < 0.05
    }));
}

#[test]
fn symbol_candidates_line_placement_keeps_reversed_lines_upright() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_placement = SymbolPlacement::Line;
    style.symbol_keep_upright = true;

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("West".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![
                        GeoCoord::from_lat_lon(0.0, 1.0),
                        GeoCoord::from_lat_lon(0.0, 0.0),
                    ],
                }),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert!(!candidates.is_empty());
    assert!(candidates
        .iter()
        .all(|candidate| candidate.rotation_rad.abs() < 0.05));
}

#[test]
fn symbol_candidates_line_placement_can_disable_keep_upright() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_placement = SymbolPlacement::Line;
    style.symbol_keep_upright = false;

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("West".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![
                        GeoCoord::from_lat_lon(0.0, 1.0),
                        GeoCoord::from_lat_lon(0.0, 0.0),
                    ],
                }),
                properties,
            }],
        },
        style,
    );

    let candidates = layer.symbol_candidates();
    assert!(!candidates.is_empty());
    assert!(candidates
        .iter()
        .all(|candidate| { (candidate.rotation_rad.abs() - std::f32::consts::PI).abs() < 0.05 }));
}

#[test]
fn symbol_candidates_line_placement_cross_tile_id_stays_stable_across_small_anchor_shifts() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_placement = SymbolPlacement::Line;
    style.symbol_spacing = 1000.0;

    let mut properties = HashMap::new();
    properties.insert(
        "id".to_owned(),
        crate::geometry::PropertyValue::String("road-1".to_owned()),
    );
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Main".to_owned()),
    );

    let base = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![
                        GeoCoord::from_lat_lon(0.0, 0.0),
                        GeoCoord::from_lat_lon(0.0, 0.05),
                    ],
                }),
                properties: properties.clone(),
            }],
        },
        style.clone(),
    );
    let shifted = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![
                        GeoCoord::from_lat_lon(0.0, 0.0),
                        GeoCoord::from_lat_lon(0.0002, 0.0502),
                    ],
                }),
                properties,
            }],
        },
        style,
    );

    let base_ids = base
        .symbol_candidates()
        .into_iter()
        .map(|candidate| candidate.cross_tile_id)
        .collect::<Vec<_>>();
    let shifted_ids = shifted
        .symbol_candidates()
        .into_iter()
        .map(|candidate| candidate.cross_tile_id)
        .collect::<Vec<_>>();

    assert_eq!(base_ids, shifted_ids);
}

#[test]
fn symbol_candidates_line_placement_cross_tile_id_changes_for_shifted_line_windows() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_placement = SymbolPlacement::Line;
    style.symbol_spacing = 1000.0;

    let mut properties = HashMap::new();
    properties.insert(
        "id".to_owned(),
        crate::geometry::PropertyValue::String("road-2".to_owned()),
    );
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Main".to_owned()),
    );

    let base = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![
                        GeoCoord::from_lat_lon(0.0, 0.0),
                        GeoCoord::from_lat_lon(0.0, 0.05),
                    ],
                }),
                properties: properties.clone(),
            }],
        },
        style.clone(),
    );
    let shifted_window = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![
                        GeoCoord::from_lat_lon(0.0, 0.01),
                        GeoCoord::from_lat_lon(0.0, 0.06),
                    ],
                }),
                properties,
            }],
        },
        style,
    );

    let base_ids = base
        .symbol_candidates()
        .into_iter()
        .map(|candidate| candidate.cross_tile_id)
        .collect::<Vec<_>>();
    let shifted_ids = shifted_window
        .symbol_candidates()
        .into_iter()
        .map(|candidate| candidate.cross_tile_id)
        .collect::<Vec<_>>();

    assert_ne!(base_ids.first(), shifted_ids.first());
    assert!(base_ids.iter().any(|id| shifted_ids.contains(id)));
}

#[test]
fn symbol_candidates_line_placement_filters_sharp_turns_with_max_angle() {
    let mut style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
    style.symbol_text_field = Some("name".to_owned());
    style.symbol_placement = SymbolPlacement::Line;
    style.symbol_spacing = 10_000.0;
    style.symbol_max_angle = 10.0;

    let mut properties = HashMap::new();
    properties.insert(
        "name".to_owned(),
        crate::geometry::PropertyValue::String("Turn".to_owned()),
    );
    let layer = VectorLayer::new(
        "symbol",
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![
                        GeoCoord::from_lat_lon(0.0, 0.0),
                        GeoCoord::from_lat_lon(0.0, 0.03),
                        GeoCoord::from_lat_lon(0.03, 0.03),
                    ],
                }),
                properties,
            }],
        },
        style,
    );

    assert!(layer.symbol_candidates().is_empty());
}
