//! Symbol candidate generation and line-label placement.

use super::*;

#[derive(Clone, Copy)]
struct LinePlacementAnchor {
    coord: GeoCoord,
    rotation_rad: f32,
    distance: f64,
}

/// Apply style-driven text transformation before measurement and placement.
///
/// Mapbox and MapLibre transform text before shaping, so rendered glyphs and
/// measured footprint use the same transformed content.
fn transform_symbol_text(text: String, transform: SymbolTextTransform) -> String {
    match transform {
        SymbolTextTransform::None => text,
        SymbolTextTransform::Uppercase => text.to_uppercase(),
        SymbolTextTransform::Lowercase => text.to_lowercase(),
    }
}

fn transformed_symbol_text_for_feature(feature: &Feature, style: &VectorStyle) -> Option<String> {
    style
        .symbol_text_field
        .as_deref()
        .and_then(|field| feature.property(field))
        .and_then(symbol_text_from_property)
        .map(|text| transform_symbol_text(text, style.symbol_text_transform))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn collect_symbol_candidates_from_geometry(
    layer_id: LayerId,
    query_layer_id: Option<&str>,
    query_source_id: Option<&str>,
    provenance: Option<&FeatureProvenance>,
    feature_index: usize,
    point_index: usize,
    feature: &Feature,
    geometry: &Geometry,
    style: &VectorStyle,
    out: &mut Vec<SymbolCandidate>,
) -> usize {
    if style.symbol_placement == SymbolPlacement::Line {
        return collect_line_symbol_candidates_from_geometry(
            layer_id,
            query_layer_id,
            query_source_id,
            provenance,
            feature_index,
            point_index,
            feature,
            geometry,
            style,
            out,
        );
    }

    match geometry {
        Geometry::Point(point) => {
            let candidates = symbol_candidates_for_point(
                layer_id,
                query_layer_id,
                query_source_id,
                provenance,
                feature_index,
                point_index,
                feature,
                point.coord,
                style,
            );
            out.extend(candidates);
            point_index + 1
        }
        Geometry::MultiPoint(points) => {
            let mut next = point_index;
            for point in &points.points {
                next = collect_symbol_candidates_from_geometry(
                    layer_id,
                    query_layer_id,
                    query_source_id,
                    provenance,
                    feature_index,
                    next,
                    feature,
                    &Geometry::Point(point.clone()),
                    style,
                    out,
                );
            }
            next
        }
        Geometry::GeometryCollection(geometries) => {
            let mut next = point_index;
            for geometry in geometries {
                next = collect_symbol_candidates_from_geometry(
                    layer_id,
                    query_layer_id,
                    query_source_id,
                    provenance,
                    feature_index,
                    next,
                    feature,
                    geometry,
                    style,
                    out,
                );
            }
            next
        }
        _ => point_index,
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_line_symbol_candidates_from_geometry(
    layer_id: LayerId,
    query_layer_id: Option<&str>,
    query_source_id: Option<&str>,
    provenance: Option<&FeatureProvenance>,
    feature_index: usize,
    point_index: usize,
    feature: &Feature,
    geometry: &Geometry,
    style: &VectorStyle,
    out: &mut Vec<SymbolCandidate>,
) -> usize {
    match geometry {
        Geometry::LineString(line) => {
            let mut next = point_index;
            let label_length = estimated_line_label_length_meters(feature, style);
            for (slot_index, anchor) in line_placement_anchors(line, style, label_length)
                .into_iter()
                .enumerate()
            {
                let candidates = symbol_candidates_at_anchor(
                    layer_id,
                    query_layer_id,
                    query_source_id,
                    provenance,
                    feature_index,
                    next,
                    feature,
                    anchor.coord,
                    style,
                    anchor.rotation_rad,
                    Some(slot_index),
                );
                next += candidates.len();
                out.extend(candidates);
            }
            next
        }
        Geometry::MultiLineString(lines) => {
            let mut next = point_index;
            for line in &lines.lines {
                next = collect_line_symbol_candidates_from_geometry(
                    layer_id,
                    query_layer_id,
                    query_source_id,
                    provenance,
                    feature_index,
                    next,
                    feature,
                    &Geometry::LineString(line.clone()),
                    style,
                    out,
                );
            }
            next
        }
        Geometry::GeometryCollection(geometries) => {
            let mut next = point_index;
            for geometry in geometries {
                next = collect_line_symbol_candidates_from_geometry(
                    layer_id,
                    query_layer_id,
                    query_source_id,
                    provenance,
                    feature_index,
                    next,
                    feature,
                    geometry,
                    style,
                    out,
                );
            }
            next
        }
        _ => point_index,
    }
}

#[allow(clippy::too_many_arguments)]
fn symbol_candidates_for_point(
    layer_id: LayerId,
    query_layer_id: Option<&str>,
    query_source_id: Option<&str>,
    provenance: Option<&FeatureProvenance>,
    feature_index: usize,
    point_index: usize,
    feature: &Feature,
    anchor: GeoCoord,
    style: &VectorStyle,
) -> Vec<SymbolCandidate> {
    symbol_candidates_at_anchor(
        layer_id,
        query_layer_id,
        query_source_id,
        provenance,
        feature_index,
        point_index,
        feature,
        anchor,
        style,
        0.0,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn symbol_candidates_at_anchor(
    layer_id: LayerId,
    query_layer_id: Option<&str>,
    query_source_id: Option<&str>,
    provenance: Option<&FeatureProvenance>,
    feature_index: usize,
    point_index: usize,
    feature: &Feature,
    anchor: GeoCoord,
    style: &VectorStyle,
    rotation_rad: f32,
    line_slot_index: Option<usize>,
) -> Vec<SymbolCandidate> {
    let feature_id = feature_id_for_feature(feature, feature_index);
    let text = transformed_symbol_text_for_feature(feature, style);
    let icon_image = style.symbol_icon_image.clone();

    if text.is_none() && icon_image.is_none() {
        return Vec::new();
    }

    let cross_tile_id = symbol_cross_tile_id(
        query_layer_id,
        query_source_id,
        &feature_id,
        text.as_deref(),
        icon_image.as_deref(),
        anchor,
        style.symbol_placement,
        line_slot_index,
        style,
    );

    let base_id = format!("{}:{feature_index}:{point_index}", layer_id.as_u64());
    let text_present = text.is_some();
    let icon_present = icon_image.is_some();
    let text_optional = style.symbol_text_optional;
    let icon_optional = style.symbol_icon_optional;

    let mut variants = Vec::new();
    let base_candidate = make_symbol_candidate(
        &base_id,
        &base_id,
        query_layer_id,
        query_source_id,
        provenance,
        &feature_id,
        feature_index,
        style.symbol_placement,
        anchor,
        text.clone(),
        icon_image.clone(),
        style,
        cross_tile_id.clone(),
        rotation_rad,
    );
    variants.push(base_candidate);

    // The engine still renders text and icon together by default, but optional
    // flags need a way to keep one part visible when the full pair does not fit.
    // Emit fallback candidates with the same cross-tile identity so placement
    // can try the full pair first and then fall back to the optional subset.
    if text_present && icon_present {
        if text_optional {
            variants.push(make_symbol_candidate(
                &format!("{base_id}:icon-only"),
                &base_id,
                query_layer_id,
                query_source_id,
                provenance,
                &feature_id,
                feature_index,
                style.symbol_placement,
                anchor,
                None,
                icon_image.clone(),
                style,
                cross_tile_id.clone(),
                rotation_rad,
            ));
        }
        if icon_optional {
            variants.push(make_symbol_candidate(
                &format!("{base_id}:text-only"),
                &base_id,
                query_layer_id,
                query_source_id,
                provenance,
                &feature_id,
                feature_index,
                style.symbol_placement,
                anchor,
                text,
                None,
                style,
                cross_tile_id,
                rotation_rad,
            ));
        }
    }

    variants
}

#[allow(clippy::too_many_arguments)]
fn make_symbol_candidate(
    id: &str,
    placement_group_id: &str,
    query_layer_id: Option<&str>,
    query_source_id: Option<&str>,
    provenance: Option<&FeatureProvenance>,
    feature_id: &str,
    feature_index: usize,
    placement: SymbolPlacement,
    anchor: GeoCoord,
    text: Option<String>,
    icon_image: Option<String>,
    style: &VectorStyle,
    cross_tile_id: String,
    rotation_rad: f32,
) -> SymbolCandidate {
    let has_text = text.is_some();
    let has_icon = icon_image.is_some();

    SymbolCandidate {
        ui_bounds_px: None,
        id: id.to_owned(),
        layer_id: query_layer_id.map(ToOwned::to_owned),
        source_id: query_source_id.map(ToOwned::to_owned),
        source_layer: provenance.and_then(|p| p.source_layer.clone()),
        source_tile: provenance.and_then(|p| p.source_tile),
        feature_id: feature_id.to_owned(),
        feature_index,
        placement_group_id: placement_group_id.to_owned(),
        placement,
        anchor,
        text,
        icon_image,
        font_stack: style.symbol_font_stack.clone(),
        cross_tile_id,
        rotation_rad,
        size_px: style.symbol_size,
        padding_px: style.symbol_padding,
        allow_overlap: effective_symbol_overlap(style, has_text, has_icon),
        ignore_placement: effective_symbol_ignore_placement(style, has_text, has_icon),
        sort_key: style.symbol_sort_key,
        placement_z_index: None,
        placement_priority: None,
        radial_offset: style.symbol_text_radial_offset,
        variable_anchor_offsets: style.symbol_variable_anchor_offsets.clone(),
        text_max_width: style.symbol_text_max_width,
        text_line_height: style.symbol_text_line_height,
        text_letter_spacing: style.symbol_text_letter_spacing,
        icon_text_fit: style.symbol_icon_text_fit,
        icon_text_fit_padding: style.symbol_icon_text_fit_padding,
        anchors: if style.symbol_variable_anchor_offsets.is_some() {
            style
                .symbol_variable_anchor_offsets
                .as_ref()
                .map(|offsets| offsets.iter().map(|(anchor, _)| *anchor).collect())
                .unwrap_or_default()
        } else {
            style.symbol_anchors.clone()
        },
        writing_mode: style.symbol_writing_mode,
        offset_px: style.symbol_offset,
        fill_color: style.fill_color,
        halo_color: style.symbol_halo_color,
        occluded_opacity: 0.0,
    }
}

/// Resolve the simplified engine ignore-placement decision for a combined symbol.
///
/// Mapbox and MapLibre apply ignore-placement separately to text and icon
/// collision geometry. The engine still places a combined symbol candidate, so
/// it uses the same presence-based reduction as overlap handling: text-only and
/// icon-only fallbacks use their own flags, while a paired text+icon symbol
/// only skips blocking later symbols when both parts are configured to ignore
/// placement.
fn effective_symbol_ignore_placement(style: &VectorStyle, has_text: bool, has_icon: bool) -> bool {
    match (has_text, has_icon) {
        (true, true) => style.symbol_text_ignore_placement && style.symbol_icon_ignore_placement,
        (true, false) => style.symbol_text_ignore_placement,
        (false, true) => style.symbol_icon_ignore_placement,
        (false, false) => false,
    }
}

/// Resolve the simplified engine overlap decision for a combined text/icon symbol.
///
/// Mapbox and MapLibre place text and icon collision data separately. The
/// engine still places them as one combined symbol candidate, so it uses the
/// narrowest overlap rule that is consistent with the parts that are actually
/// present: text-only symbols follow the text flag, icon-only symbols follow
/// the icon flag, and paired text+icon symbols may overlap only when both
/// parts are configured to allow overlap.
fn effective_symbol_overlap(style: &VectorStyle, has_text: bool, has_icon: bool) -> bool {
    match (has_text, has_icon) {
        (true, true) => style.symbol_text_allow_overlap && style.symbol_icon_allow_overlap,
        (true, false) => style.symbol_text_allow_overlap,
        (false, true) => style.symbol_icon_allow_overlap,
        (false, false) => style.symbol_allow_overlap,
    }
}

/// Build a placement identity that survives the kinds of updates expected for
/// the current symbol mode.
///
/// Point labels still use coordinate-based identities because their visual
/// anchor is the point itself. Line labels are different: repeated anchors can
/// move slightly when geometry or clipping changes, and neighboring tiles may
/// expose overlapping slices of the same underlying feature. To reduce visible
/// churn, line labels use a quantized world-anchor bucket keyed by feature id
/// and source/layer identity instead of a raw local slot index. That keeps
/// nearby anchors stable across small shifts while still distinguishing labels
/// that land in meaningfully different positions along the line.
#[allow(clippy::too_many_arguments)]
fn symbol_cross_tile_id(
    query_layer_id: Option<&str>,
    query_source_id: Option<&str>,
    feature_id: &str,
    text: Option<&str>,
    icon_image: Option<&str>,
    anchor: GeoCoord,
    placement: SymbolPlacement,
    line_slot_index: Option<usize>,
    style: &VectorStyle,
) -> String {
    match placement {
        SymbolPlacement::Point => format!(
            "{}|{}|{:.6}|{:.6}",
            text.unwrap_or(""),
            icon_image.unwrap_or(""),
            anchor.lat,
            anchor.lon,
        ),
        SymbolPlacement::Line => {
            let slot = line_slot_index.unwrap_or(0);
            let world = CameraProjection::WebMercator.project(&anchor);
            // Use a coarse positional bucket alongside the slot index so that
            // genuinely different line windows produce different IDs while
            // small geometry shifts stay in the same bucket.  The bucket is
            // twice the spacing to absorb interpolation jitter from small
            // anchor shifts (~22m) while still distinguishing window shifts
            // on the order of a full spacing interval (~1113m).
            let coarse_bucket = ((style.symbol_spacing.max(style.symbol_size).max(1.0) as f64)
                * METERS_PER_PIXEL_APPROX
                * 2.0)
                .max(1.0);
            let bucket_x = (world.position.x / coarse_bucket).round() as i64;
            let bucket_y = (world.position.y / coarse_bucket).round() as i64;
            format!(
                "line|{}|{}|{}|{}|{}|{}|{}|{}",
                query_source_id.unwrap_or(""),
                query_layer_id.unwrap_or(""),
                feature_id,
                slot,
                bucket_x,
                bucket_y,
                text.unwrap_or(""),
                icon_image.unwrap_or(""),
            )
        }
    }
}

/// Choose repeated anchors for a line-placed label.
///
/// This is still a simplified version of Mapbox and MapLibre line placement:
/// we generate stable anchors along the path at approximately the requested
/// spacing and filter out anchors on sharp bends using a simplified
/// readability check. The retained anchor list is enough to move from one
/// midpoint label toward repeated line labels with stable ordering while full
/// path-shaped glyph layout remains future work.
fn line_placement_anchors(
    line: &crate::geometry::LineString,
    style: &VectorStyle,
    label_length: f64,
) -> Vec<LinePlacementAnchor> {
    if line.coords.len() < 2 {
        return Vec::new();
    }

    let projected: Vec<_> = line
        .coords
        .iter()
        .map(|coord| CameraProjection::WebMercator.project(coord))
        .collect();
    let total_length: f64 = projected
        .windows(2)
        .map(|segment| {
            let a = segment[0].position;
            let b = segment[1].position;
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let dz = b.z - a.z;
            (dx * dx + dy * dy + dz * dz).sqrt()
        })
        .sum();
    if total_length <= f64::EPSILON {
        return line
            .coords
            .first()
            .copied()
            .map(|coord| LinePlacementAnchor {
                coord,
                rotation_rad: 0.0,
                distance: total_length * 0.5,
            })
            .into_iter()
            .collect();
    }

    // Full style-spec parity would derive spacing in tile units after symbol
    // shaping. Until that layout stage exists in the engine, use the same
    // approximate pixel-to-world conversion already used elsewhere in the
    // vector layer so repeated line anchors stay stable and configurable.
    let spacing =
        (style.symbol_spacing.max(style.symbol_size).max(1.0) as f64) * METERS_PER_PIXEL_APPROX;
    if spacing <= f64::EPSILON || total_length <= spacing {
        return interpolate_line_anchor_at_distance(
            line,
            &projected,
            total_length * 0.5,
            style.symbol_keep_upright,
        )
        .filter(|anchor| {
            line_anchor_passes_max_angle(&projected, anchor.distance, label_length, style)
        })
        .into_iter()
        .collect();
    }

    let mut anchors = Vec::new();
    let mut target = spacing * 0.5;
    while target < total_length {
        if let Some(anchor) =
            interpolate_line_anchor_at_distance(line, &projected, target, style.symbol_keep_upright)
        {
            if line_anchor_passes_max_angle(&projected, anchor.distance, label_length, style) {
                anchors.push(anchor);
            }
        }
        target += spacing;
    }

    if anchors.is_empty() {
        interpolate_line_anchor_at_distance(
            line,
            &projected,
            total_length * 0.5,
            style.symbol_keep_upright,
        )
        .filter(|anchor| {
            line_anchor_passes_max_angle(&projected, anchor.distance, label_length, style)
        })
        .into_iter()
        .collect()
    } else {
        anchors
    }
}

/// Estimate the on-line footprint of a label in world meters.
///
/// This path caches text-run metrics by transformed text + font + style inputs.
/// With `text-shaping`, it first tries shaped metrics from the shaping engine;
/// otherwise it falls back to the engine's deterministic placeholder estimate.
pub(super) fn estimated_line_label_length_meters(feature: &Feature, style: &VectorStyle) -> f64 {
    let text = transformed_symbol_text_for_feature(feature, style);
    let has_icon = style.symbol_icon_image.is_some();
    let size_px = style.symbol_size.max(1.0) as f64;
    let text_metrics = text
        .as_deref()
        .map(|value| line_label_text_run_metrics(style, value))
        .unwrap_or(LineLabelTextRunMetrics {
            width_px: 0.0,
            height_px: 0.0,
        });
    let icon_width_px = if has_icon { size_px * 1.2 } else { 0.0 };
    let base_width_px = match style.symbol_writing_mode {
        SymbolWritingMode::Horizontal => text_metrics.width_px,
        SymbolWritingMode::Vertical => text_metrics.height_px.max(size_px),
    };
    (base_width_px.max(size_px) + icon_width_px + style.symbol_padding.max(0.0) as f64 * 2.0)
        * METERS_PER_PIXEL_APPROX
}

fn line_label_text_run_metrics(style: &VectorStyle, text: &str) -> LineLabelTextRunMetrics {
    let key = LineLabelTextRunKey {
        text: text.to_owned(),
        font_stack: style.symbol_font_stack.clone(),
        size_px_bits: style.symbol_size.to_bits(),
        line_height_bits: style.symbol_text_line_height.unwrap_or(1.2).to_bits(),
        letter_spacing_bits: style.symbol_text_letter_spacing.unwrap_or(0.0).to_bits(),
        writing_mode: style.symbol_writing_mode,
    };
    if let Some(cached) = line_label_metrics_cache_get(&key) {
        return cached;
    }

    let measured = measure_line_label_text_run(style, text);
    if measured.cacheable {
        if let Some(cached) = line_label_metrics_cache_get(&key) {
            return cached;
        }
        line_label_metrics_cache_insert(key, measured.metrics);
    }
    measured.metrics
}

struct LineLabelMeasurement {
    metrics: LineLabelTextRunMetrics,
    cacheable: bool,
}

fn measure_line_label_text_run(style: &VectorStyle, text: &str) -> LineLabelMeasurement {
    #[cfg(feature = "text-shaping")]
    if let Some(shaped) = shape_line_label_text_run(style, text) {
        return LineLabelMeasurement {
            metrics: shaped,
            cacheable: true,
        };
    }
    LineLabelMeasurement {
        metrics: fallback_line_label_text_run(style, text),
        // Cache fallback measurements as well so repeated candidate-generation
        // calls do not keep re-measuring the same text runs when shaping is
        // unavailable for a given font stack.
        cacheable: true,
    }
}

fn fallback_line_label_text_run(style: &VectorStyle, text: &str) -> LineLabelTextRunMetrics {
    let size_px = style.symbol_size.max(1.0) as f64;
    let line_height_px = size_px * style.symbol_text_line_height.unwrap_or(1.2).max(0.1) as f64;
    let letter_spacing_px =
        style.symbol_text_letter_spacing.unwrap_or(0.0).max(0.0) as f64 * size_px;
    let mut max_line_width_px = 0.0_f64;
    let mut line_count = 0_usize;

    for line in text.split('\n') {
        line_count += 1;
        let glyph_count = line.chars().count() as f64;
        let glyph_width = glyph_count * size_px * 0.6;
        let spacing_width = (glyph_count - 1.0).max(0.0) * letter_spacing_px;
        max_line_width_px = max_line_width_px.max(glyph_width + spacing_width);
    }

    LineLabelTextRunMetrics {
        width_px: max_line_width_px,
        height_px: (line_count.max(1) as f64) * line_height_px,
    }
}

#[cfg(feature = "text-shaping")]
fn shape_line_label_text_run(style: &VectorStyle, text: &str) -> Option<LineLabelTextRunMetrics> {
    let options = ShapeTextOptions {
        font_stack: style.symbol_font_stack.clone(),
        max_width: None,
        line_height: style.symbol_text_line_height.unwrap_or(1.2),
        letter_spacing: style.symbol_text_letter_spacing.unwrap_or(0.0),
        justify: TextJustify::Center,
        anchor: TextAnchor::Center,
        writing_mode: style.symbol_writing_mode,
        text_transform: SymbolTextTransform::None,
    };
    let shaped = shape_text_with_global_registry(text, &options)?;
    let px_per_layout = style.symbol_size.max(1.0) / ONE_EM;
    Some(LineLabelTextRunMetrics {
        width_px: f64::from(shaped.width()) * f64::from(px_per_layout),
        height_px: f64::from(shaped.height()) * f64::from(px_per_layout),
    })
}

/// Reject line anchors whose surrounding path bends too sharply.
///
/// Mapbox and MapLibre use a sliding angle window tied to shaped label length.
/// The engine keeps this simpler for now by summing turn angles across the
/// retained label span around each anchor. That still removes the least
/// readable anchors while keeping the implementation small and predictable.
fn line_anchor_passes_max_angle(
    projected: &[WorldCoord],
    anchor_distance: f64,
    label_length: f64,
    style: &VectorStyle,
) -> bool {
    if projected.len() < 3 {
        return true;
    }
    let half_label = label_length * 0.5;
    if anchor_distance - half_label < 0.0
        || anchor_distance + half_label > line_total_length(projected)
    {
        return false;
    }

    let max_angle = style.symbol_max_angle.max(0.0) as f64 * std::f64::consts::PI / 180.0;
    if max_angle >= std::f64::consts::PI {
        return true;
    }

    let start = anchor_distance - half_label;
    let end = anchor_distance + half_label;
    let mut distance = 0.0;
    let mut accumulated_turn = 0.0;

    for index in 1..projected.len() - 1 {
        let prev = projected[index - 1].position;
        let current = projected[index].position;
        let next = projected[index + 1].position;
        let segment_dx = current.x - prev.x;
        let segment_dy = current.y - prev.y;
        let segment_dz = current.z - prev.z;
        distance +=
            (segment_dx * segment_dx + segment_dy * segment_dy + segment_dz * segment_dz).sqrt();
        if distance < start || distance > end {
            continue;
        }

        let prev_angle = (current.y - prev.y).atan2(current.x - prev.x);
        let next_angle = (next.y - current.y).atan2(next.x - current.x);
        accumulated_turn += normalize_angle_delta(next_angle - prev_angle).abs();
        if accumulated_turn > max_angle {
            return false;
        }
    }

    true
}

fn normalize_angle_delta(angle: f64) -> f64 {
    ((angle + std::f64::consts::PI * 3.0) % (std::f64::consts::PI * 2.0)) - std::f64::consts::PI
}

fn line_total_length(projected: &[WorldCoord]) -> f64 {
    projected
        .windows(2)
        .map(|segment| {
            let a = segment[0].position;
            let b = segment[1].position;
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let dz = b.z - a.z;
            (dx * dx + dy * dy + dz * dz).sqrt()
        })
        .sum()
}

fn interpolate_line_anchor_at_distance(
    line: &crate::geometry::LineString,
    projected: &[WorldCoord],
    target: f64,
    keep_upright: bool,
) -> Option<LinePlacementAnchor> {
    let mut traversed = 0.0;
    for (coords, segment) in line.coords.windows(2).zip(projected.windows(2)) {
        let a = segment[0].position;
        let b = segment[1].position;
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let dz = b.z - a.z;
        let segment_length = (dx * dx + dy * dy + dz * dz).sqrt();
        if segment_length <= f64::EPSILON {
            continue;
        }
        if traversed + segment_length >= target {
            let t = ((target - traversed) / segment_length).clamp(0.0, 1.0);
            let start = coords[0];
            let end = coords[1];
            let coord = GeoCoord::new(
                start.lat + (end.lat - start.lat) * t,
                start.lon + (end.lon - start.lon) * t,
                start.alt + (end.alt - start.alt) * t,
            );
            // Use the projected segment direction so placeholder symbol quads
            // rotate with the rendered path in the active working projection.
            let rotation_rad =
                normalize_line_label_rotation((b.y - a.y).atan2(b.x - a.x) as f32, keep_upright);
            return Some(LinePlacementAnchor {
                coord,
                rotation_rad,
                distance: target,
            });
        }
        traversed += segment_length;
    }

    line.coords
        .last()
        .copied()
        .map(|coord| LinePlacementAnchor {
            coord,
            rotation_rad: 0.0,
            distance: target,
        })
}

/// Normalize a line-label rotation into an upright range.
///
/// With `text-keep-upright`, Mapbox and MapLibre avoid rendering line labels
/// upside down by flipping them 180 degrees when the local line direction
/// would otherwise exceed the readable range. The engine mirrors that intent
/// with a small normalization step over the already-computed line angle.
fn normalize_line_label_rotation(rotation_rad: f32, keep_upright: bool) -> f32 {
    if !keep_upright {
        return rotation_rad;
    }

    let mut normalized = rotation_rad;
    while normalized > std::f32::consts::PI {
        normalized -= std::f32::consts::TAU;
    }
    while normalized < -std::f32::consts::PI {
        normalized += std::f32::consts::TAU;
    }
    if normalized > std::f32::consts::FRAC_PI_2 {
        normalized -= std::f32::consts::PI;
    } else if normalized < -std::f32::consts::FRAC_PI_2 {
        normalized += std::f32::consts::PI;
    }
    normalized
}

fn symbol_text_from_property(value: &crate::geometry::PropertyValue) -> Option<String> {
    match value {
        crate::geometry::PropertyValue::Null => None,
        crate::geometry::PropertyValue::Bool(value) => Some(value.to_string()),
        crate::geometry::PropertyValue::Number(value) => Some(value.to_string()),
        crate::geometry::PropertyValue::String(value) => Some(value.clone()),
    }
}
