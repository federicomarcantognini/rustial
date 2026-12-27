//! MapLibre/Mapbox style-spec compatibility matrix and audit.

use super::*;

/// Compatibility status for a MapLibre/Mapbox style-spec surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum StyleCompatibilityStatus {
    /// Fully parsed and resolved into runtime style state.
    Supported,
    /// Accepted by the loader but intentionally ignored with an audit warning.
    IgnoredWithWarning,
    /// Rejected by parsing or resolution because rendering would be misleading.
    Rejected,
    /// Recognized as a style-spec feature Rustial does not yet implement.
    Planned,
}

impl StyleCompatibilityStatus {
    /// Stable status label used by docs and audit output.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Supported => "supported",
            Self::IgnoredWithWarning => "ignored-with-warning",
            Self::Rejected => "rejected",
            Self::Planned => "planned",
        }
    }
}

/// One row in the committed style-spec compatibility matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StyleCompatibilityEntry {
    /// Matrix area, such as `top-level`, `sources`, `layers`, or `expressions`.
    pub area: &'static str,
    /// Style-spec item covered by the row.
    pub item: &'static str,
    /// Rustial's compatibility status for this item.
    pub status: StyleCompatibilityStatus,
    /// Short explanation of how the item is handled.
    pub notes: &'static str,
}

/// One finding emitted while auditing a concrete style JSON document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StyleCompatibilityFinding {
    /// JSON path or compatibility area where the finding was discovered.
    pub path: String,
    /// Style-spec item at that path.
    pub item: String,
    /// Compatibility status for the item.
    pub status: StyleCompatibilityStatus,
    /// Human-readable handling note.
    pub notes: String,
}

/// Compatibility audit for one concrete style JSON document.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StyleCompatibilityReport {
    /// Findings discovered in document order.
    pub findings: Vec<StyleCompatibilityFinding>,
}

impl StyleCompatibilityReport {
    /// Returns true when the audit emitted at least one finding with `status`.
    pub fn has_status(&self, status: StyleCompatibilityStatus) -> bool {
        self.findings.iter().any(|finding| finding.status == status)
    }

    /// Count findings by status.
    pub fn count_status(&self, status: StyleCompatibilityStatus) -> usize {
        self.findings
            .iter()
            .filter(|finding| finding.status == status)
            .count()
    }

    fn push(
        &mut self,
        path: impl Into<String>,
        item: impl Into<String>,
        status: StyleCompatibilityStatus,
        notes: impl Into<String>,
    ) {
        self.findings.push(StyleCompatibilityFinding {
            path: path.into(),
            item: item.into(),
            status,
            notes: notes.into(),
        });
    }
}

const STYLE_COMPATIBILITY_MATRIX: &[StyleCompatibilityEntry] = &[
    StyleCompatibilityEntry {
        area: "top-level",
        item: "version, name, sources, layers",
        status: StyleCompatibilityStatus::Supported,
        notes: "Parsed as the core declarative style document.",
    },
    StyleCompatibilityEntry {
        area: "top-level",
        item: "projection, terrain, lights, sky, rain, snow, transition",
        status: StyleCompatibilityStatus::Supported,
        notes: "Resolved into runtime camera, terrain, lighting, weather, and transition state.",
    },
    StyleCompatibilityEntry {
        area: "top-level",
        item: "glyphs, sprite, metadata, center, zoom, bearing, pitch",
        status: StyleCompatibilityStatus::Supported,
        notes: "Parsed and included in ingestion preflight; sprite image loading is host-provided. Bevy and WGPU draw registered sprite icons.",
    },
    StyleCompatibilityEntry {
        area: "top-level",
        item: "imports, config, featuresets, models",
        status: StyleCompatibilityStatus::Planned,
        notes: "Recognized Mapbox v3 surfaces that need dedicated runtime support before they can be rendered faithfully.",
    },
    StyleCompatibilityEntry {
        area: "sources",
        item: "raster, raster-dem, geojson, vector, image, video, canvas, model, raster-array",
        status: StyleCompatibilityStatus::Supported,
        notes: "Source declarations parse to Rustial source kinds; resolve still requires host-provided runtime bindings.",
    },
    StyleCompatibilityEntry {
        area: "sources",
        item: "url, tiles, data, attribution, tileSize, minzoom, maxzoom, bounds, scheme",
        status: StyleCompatibilityStatus::Supported,
        notes: "Parsed into source metadata; tile min/max zoom is applied to runtime tile selection. `StyleSpecSource::tilejson_metadata` resolves explicit style overrides over host-fetched TileJSON and retains attribution for tile configuration/UI. See [provider guidance](../guides/attribution-and-tile-sources.md) for the integer source-zoom contract and host responsibilities.",
    },
    StyleCompatibilityEntry {
        area: "sources",
        item: "cluster, clusterMaxZoom, clusterRadius, clusterMinPoints, promoteId, generateId, lineMetrics, buffer, tolerance, volatile",
        status: StyleCompatibilityStatus::Supported,
        notes: "GeoJSON cluster options are applied to runtime sources; remaining source options are parsed and audited for ingestion/source factories.",
    },
    StyleCompatibilityEntry {
        area: "layers",
        item: "background, hillshade, raster, fill, line, circle, heatmap, fill-extrusion, symbol, model, raster-particle",
        status: StyleCompatibilityStatus::Supported,
        notes: "Mapped into runtime style-layer variants.",
    },
    StyleCompatibilityEntry {
        area: "layers",
        item: "source, source-layer, minzoom, maxzoom, slot, layout.visibility",
        status: StyleCompatibilityStatus::Supported,
        notes: "Mapped into layer metadata and source-layer selection.",
    },
    StyleCompatibilityEntry {
        area: "paint/layout",
        item: "background, raster opacity, hillshade colors, fill, line, circle, heatmap, fill-extrusion, raster-particle paint",
        status: StyleCompatibilityStatus::Supported,
        notes: "Parsed as constants, zoom stops, or supported expressions where the runtime layer exposes equivalent state.",
    },
    StyleCompatibilityEntry {
        area: "paint/layout",
        item: "symbol text/icon fields, placement, spacing, overlap, anchors, writing mode, fit, offset, opacity",
        status: StyleCompatibilityStatus::Supported,
        notes: "Mapped into symbol layout and collision placement. Bevy and WGPU draw icons registered through their host-owned SymbolIconProvider APIs.",
    },
    StyleCompatibilityEntry {
        area: "paint/layout",
        item: "filter",
        status: StyleCompatibilityStatus::Supported,
        notes: "Parsed as executable boolean predicates and evaluated before vector rendering, tile query payload construction, and source-layer refresh.",
    },
    StyleCompatibilityEntry {
        area: "paint/layout",
        item: "unsupported paint/layout properties",
        status: StyleCompatibilityStatus::Planned,
        notes: "Detected by the audit so styles can degrade predictably instead of silently claiming full support.",
    },
    StyleCompatibilityEntry {
        area: "expressions",
        item: "literal, get, has, feature-state, zoom, pitch, interpolate, step, match, case, coalesce, numeric/string/bool conversion and arithmetic",
        status: StyleCompatibilityStatus::Supported,
        notes: "Parsed for the value types implemented by the current style runtime.",
    },
    StyleCompatibilityEntry {
        area: "expressions",
        item: "unsupported expression operators in parsed properties",
        status: StyleCompatibilityStatus::Rejected,
        notes: "Rejected with StyleSpecError instead of being rendered incorrectly.",
    },
    StyleCompatibilityEntry {
        area: "unknown spec items",
        item: "unknown source types and layer types",
        status: StyleCompatibilityStatus::Rejected,
        notes: "Rejected by the audit because Rustial cannot infer their render semantics.",
    },
];

const SUPPORTED_TOP_LEVEL_KEYS: &[&str] = &[
    "version",
    "name",
    "sources",
    "layers",
    "terrain",
    "projection",
    "lights",
    "sky",
    "rain",
    "snow",
    "transition",
];
const IGNORED_TOP_LEVEL_KEYS: &[&str] = &[
    "glyphs", "sprite", "metadata", "center", "zoom", "bearing", "pitch",
];
const PLANNED_TOP_LEVEL_KEYS: &[&str] = &["imports", "config", "featuresets", "models"];
const SUPPORTED_SOURCE_TYPES: &[&str] = &[
    "raster",
    "raster-dem",
    "geojson",
    "vector",
    "image",
    "video",
    "canvas",
    "model",
    "raster-array",
];
const SUPPORTED_SOURCE_FIELDS: &[&str] = &[
    "url",
    "tiles",
    "data",
    "attribution",
    "tileSize",
    "minzoom",
    "maxzoom",
    "bounds",
    "scheme",
    "volatile",
    "promoteId",
    "cluster",
    "clusterMaxZoom",
    "clusterRadius",
    "lineMetrics",
    "buffer",
    "tolerance",
    "generateId",
];
const IGNORED_SOURCE_FIELDS: &[&str] = &["metadata"];
const SUPPORTED_LAYER_TYPES: &[&str] = &[
    "background",
    "hillshade",
    "raster",
    "vector",
    "fill",
    "line",
    "circle",
    "heatmap",
    "fill-extrusion",
    "symbol",
    "model",
    "raster-particle",
];
const SUPPORTED_LAYER_FIELDS: &[&str] = &[
    "id",
    "type",
    "source",
    "source-layer",
    "minzoom",
    "maxzoom",
    "slot",
    "layout",
    "paint",
];
const SUPPORTED_PAINT_PROPERTIES: &[&str] = &[
    "background-color",
    "background-opacity",
    "hillshade-highlight-color",
    "hillshade-shadow-color",
    "hillshade-accent-color",
    "hillshade-illumination-direction",
    "hillshade-illumination-altitude",
    "hillshade-exaggeration",
    "hillshade-opacity",
    "raster-opacity",
    "opacity",
    "fill-color",
    "fill-outline-color",
    "fill-outline-width",
    "fill-opacity",
    "line-color",
    "line-width",
    "line-opacity",
    "circle-color",
    "circle-radius",
    "circle-stroke-color",
    "circle-stroke-width",
    "circle-opacity",
    "heatmap-color",
    "heatmap-radius",
    "heatmap-intensity",
    "heatmap-opacity",
    "fill-extrusion-color",
    "fill-extrusion-base",
    "fill-extrusion-height",
    "fill-extrusion-opacity",
    "text-color",
    "icon-color",
    "text-halo-color",
    "text-opacity",
    "icon-opacity",
    "model-opacity",
    "raster-particle-count",
    "raster-particle-speed-factor",
    "raster-particle-fade-opacity-factor",
    "raster-particle-reset-rate-factor",
    "raster-particle-max-speed",
    "raster-particle-color",
];
const SUPPORTED_LAYOUT_PROPERTIES: &[&str] = &[
    "visibility",
    "text-size",
    "icon-size",
    "text-field",
    "icon-image",
    "text-font",
    "text-padding",
    "text-allow-overlap",
    "icon-allow-overlap",
    "text-optional",
    "icon-optional",
    "text-ignore-placement",
    "icon-ignore-placement",
    "text-radial-offset",
    "text-variable-anchor-offset",
    "text-anchor",
    "text-justify",
    "text-transform",
    "text-max-width",
    "text-line-height",
    "text-letter-spacing",
    "icon-text-fit",
    "icon-text-fit-padding",
    "symbol-sort-key",
    "symbol-placement",
    "symbol-spacing",
    "text-max-angle",
    "text-keep-upright",
    "text-variable-anchor",
    "text-writing-mode",
    "text-offset",
];

/// Return the committed MapLibre/Mapbox style-spec compatibility matrix.
pub fn style_spec_compatibility_matrix() -> &'static [StyleCompatibilityEntry] {
    STYLE_COMPATIBILITY_MATRIX
}

/// Render the compatibility matrix as the committed Markdown document.
pub fn style_spec_compatibility_matrix_markdown() -> String {
    let mut output = String::from(
        "# Style Spec Compatibility Matrix\n\n\
Generated from `rustial_engine::style_json::style_spec_compatibility_matrix()`.\n\n\
| Area | Item | Status | Notes |\n\
| --- | --- | --- | --- |\n",
    );
    for entry in style_spec_compatibility_matrix() {
        output.push_str(&format!(
            "| {} | {} | {} | {} |\n",
            entry.area,
            entry.item,
            entry.status.as_str(),
            entry.notes
        ));
    }
    output.push('\n');
    output.push_str(
        "## Contract\n\n\
- `supported` means Rustial parses the field and resolves it into runtime style state.\n\
- `ignored-with-warning` means Rustial accepts the field for compatibility audits and reports that a host/runtime integration must handle it explicitly.\n\
- `rejected` means Rustial refuses the style surface because rendering it would be misleading.\n\
- `planned` means the audit recognizes the style-spec surface but the runtime does not yet implement it.\n\n\
The CI style-compatibility contract checks this document against the Rust matrix and runs fixture audits for representative MapLibre/Mapbox style JSON.\n",
    );
    output
}

/// Audit a concrete MapLibre/Mapbox style JSON document against Rustial's
/// compatibility matrix.
pub fn audit_style_json_compatibility(
    json: &str,
) -> Result<StyleCompatibilityReport, StyleSpecError> {
    let value: Value = serde_json::from_str(json)?;
    let mut report = StyleCompatibilityReport::default();
    let Some(root) = value.as_object() else {
        report.push(
            "$",
            "style document",
            StyleCompatibilityStatus::Rejected,
            "style root must be a JSON object",
        );
        return Ok(report);
    };

    for key in root.keys() {
        let (status, notes) = classify_top_level_key(key);
        report.push(format!("$.{key}"), key, status, notes);
    }

    if let Some(sources) = root.get("sources").and_then(Value::as_object) {
        audit_sources(sources, &mut report);
    }

    if let Some(layers) = root.get("layers").and_then(Value::as_array) {
        audit_layers(layers, &mut report);
    }

    Ok(report)
}

fn classify_top_level_key(key: &str) -> (StyleCompatibilityStatus, &'static str) {
    if SUPPORTED_TOP_LEVEL_KEYS.contains(&key) {
        (StyleCompatibilityStatus::Supported, "parsed or resolved")
    } else if IGNORED_TOP_LEVEL_KEYS.contains(&key) {
        (
            StyleCompatibilityStatus::IgnoredWithWarning,
            "accepted by audit; host/runtime integration must handle this explicitly",
        )
    } else if PLANNED_TOP_LEVEL_KEYS.contains(&key) {
        (
            StyleCompatibilityStatus::Planned,
            "recognized but not implemented",
        )
    } else {
        (
            StyleCompatibilityStatus::Planned,
            "unknown top-level style-spec item",
        )
    }
}

fn audit_sources(sources: &Map<String, Value>, report: &mut StyleCompatibilityReport) {
    for (source_id, source_value) in sources {
        let path = format!("$.sources.{source_id}");
        let Some(source) = source_value.as_object() else {
            report.push(
                path,
                source_id,
                StyleCompatibilityStatus::Rejected,
                "source definition must be an object",
            );
            continue;
        };

        match source.get("type").and_then(Value::as_str) {
            Some(source_type) if SUPPORTED_SOURCE_TYPES.contains(&source_type) => report.push(
                format!("{path}.type"),
                source_type,
                StyleCompatibilityStatus::Supported,
                "source type maps to a Rustial runtime source kind",
            ),
            Some(source_type) => report.push(
                format!("{path}.type"),
                source_type,
                StyleCompatibilityStatus::Rejected,
                "unknown source type",
            ),
            None => report.push(
                format!("{path}.type"),
                "type",
                StyleCompatibilityStatus::Rejected,
                "source type is required",
            ),
        }

        for (field, value) in source {
            if field == "type" {
                continue;
            }
            if SUPPORTED_SOURCE_FIELDS.contains(&field.as_str()) {
                report.push(
                    format!("{path}.{field}"),
                    field,
                    StyleCompatibilityStatus::Supported,
                    "parsed and available to runtime source resolution or host source factories",
                );
            } else if IGNORED_SOURCE_FIELDS.contains(&field.as_str()) {
                report.push(
                    format!("{path}.{field}"),
                    field,
                    StyleCompatibilityStatus::IgnoredWithWarning,
                    "accepted for audit; runtime source binding is still required",
                );
            } else {
                report.push(
                    format!("{path}.{field}"),
                    field,
                    StyleCompatibilityStatus::Planned,
                    "source field is recognized as compatibility surface but has no runtime binding yet",
                );
            }
            audit_value_expressions(&format!("{path}.{field}"), value, report);
        }
    }
}

fn audit_layers(layers: &[Value], report: &mut StyleCompatibilityReport) {
    for (index, layer_value) in layers.iter().enumerate() {
        let path = format!("$.layers[{index}]");
        let Some(layer) = layer_value.as_object() else {
            report.push(
                path,
                "layer",
                StyleCompatibilityStatus::Rejected,
                "layer entry must be an object",
            );
            continue;
        };

        let layer_id = layer
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("<missing-id>");
        match layer.get("type").and_then(Value::as_str) {
            Some(layer_type) if SUPPORTED_LAYER_TYPES.contains(&layer_type) => report.push(
                format!("{path}.type"),
                layer_type,
                StyleCompatibilityStatus::Supported,
                "layer type maps to a Rustial runtime style layer",
            ),
            Some(layer_type) => report.push(
                format!("{path}.type"),
                layer_type,
                StyleCompatibilityStatus::Rejected,
                "unknown layer type",
            ),
            None => report.push(
                format!("{path}.type"),
                layer_id,
                StyleCompatibilityStatus::Rejected,
                "layer type is required",
            ),
        }

        for (field, value) in layer {
            match field.as_str() {
                field if SUPPORTED_LAYER_FIELDS.contains(&field) => report.push(
                    format!("{path}.{field}"),
                    field,
                    StyleCompatibilityStatus::Supported,
                    "layer field is parsed",
                ),
                "filter" => match parse_style_filter(layer_id, value) {
                    Ok(_) => report.push(
                        format!("{path}.filter"),
                        "filter",
                        StyleCompatibilityStatus::Supported,
                        "style filter parses to an executable runtime predicate",
                    ),
                    Err(_) => report.push(
                        format!("{path}.filter"),
                        "filter",
                        StyleCompatibilityStatus::Rejected,
                        "filter expression is not supported by the runtime predicate parser",
                    ),
                },
                "metadata" => report.push(
                    format!("{path}.metadata"),
                    "metadata",
                    StyleCompatibilityStatus::IgnoredWithWarning,
                    "accepted for audit only",
                ),
                other => report.push(
                    format!("{path}.{other}"),
                    other,
                    StyleCompatibilityStatus::Planned,
                    "layer field is not mapped into runtime style state yet",
                ),
            }

            match field.as_str() {
                "paint" => audit_property_map(
                    &format!("{path}.paint"),
                    value,
                    SUPPORTED_PAINT_PROPERTIES,
                    report,
                ),
                "layout" => audit_property_map(
                    &format!("{path}.layout"),
                    value,
                    SUPPORTED_LAYOUT_PROPERTIES,
                    report,
                ),
                _ => audit_value_expressions(&format!("{path}.{field}"), value, report),
            }
        }
    }
}

fn audit_property_map(
    path: &str,
    value: &Value,
    supported_properties: &[&str],
    report: &mut StyleCompatibilityReport,
) {
    let Some(properties) = value.as_object() else {
        report.push(
            path,
            "properties",
            StyleCompatibilityStatus::Rejected,
            "paint/layout must be an object",
        );
        return;
    };

    for (property, property_value) in properties {
        let property_path = format!("{path}.{property}");
        if supported_properties.contains(&property.as_str()) {
            report.push(
                &property_path,
                property,
                StyleCompatibilityStatus::Supported,
                "property is mapped by the style-json resolver",
            );
        } else {
            report.push(
                &property_path,
                property,
                StyleCompatibilityStatus::Planned,
                "property is detected but not mapped into runtime style state yet",
            );
        }
        audit_value_expressions(&property_path, property_value, report);
    }
}

fn audit_value_expressions(path: &str, value: &Value, report: &mut StyleCompatibilityReport) {
    match value {
        Value::Array(array) if !array.is_empty() => {
            if let Some(op) = array[0].as_str() {
                if is_expression_array(array) {
                    report.push(
                        format!("{path}.expression"),
                        op,
                        StyleCompatibilityStatus::Supported,
                        "expression operator is recognized by the parser",
                    );
                } else {
                    report.push(
                        format!("{path}.expression"),
                        op,
                        StyleCompatibilityStatus::Rejected,
                        "expression operator is not supported",
                    );
                }
            }
            for (index, item) in array.iter().enumerate() {
                audit_value_expressions(&format!("{path}[{index}]"), item, report);
            }
        }
        Value::Object(object) => {
            for (key, child) in object {
                audit_value_expressions(&format!("{path}.{key}"), child, report);
            }
        }
        _ => {}
    }
}
