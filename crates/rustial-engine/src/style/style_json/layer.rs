//! Style-spec layer entries and runtime layer conversion.

use super::*;

/// Layer kinds accepted by the JSON style spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StyleSpecLayerType {
    #[serde(rename = "background")]
    /// Background style layer entry.
    Background,
    #[serde(rename = "hillshade")]
    /// Hillshade style layer entry.
    Hillshade,
    #[serde(rename = "raster")]
    /// Raster style layer entry.
    Raster,
    #[serde(rename = "vector")]
    /// Generic vector style layer entry.
    Vector,
    #[serde(rename = "fill")]
    /// Fill style layer entry.
    Fill,
    #[serde(rename = "line")]
    /// Line style layer entry.
    Line,
    #[serde(rename = "circle")]
    /// Circle style layer entry.
    Circle,
    #[serde(rename = "heatmap")]
    /// Heatmap style layer entry.
    Heatmap,
    #[serde(rename = "fill-extrusion")]
    /// Fill-extrusion style layer entry.
    FillExtrusion,
    #[serde(rename = "symbol")]
    /// Symbol style layer entry.
    Symbol,
    #[serde(rename = "model")]
    /// Model style layer entry.
    Model,
    #[serde(rename = "raster-particle")]
    /// Raster-particle flow visualization layer.
    RasterParticle,
}

/// Declarative layer entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StyleSpecLayer {
    /// Style layer id.
    pub id: String,
    /// Layer type.
    #[serde(rename = "type")]
    pub layer_type: StyleSpecLayerType,
    /// Optional source id.
    #[serde(default)]
    pub source: Option<StyleSourceId>,
    /// Optional source-layer id for vector-tile-like sources.
    #[serde(default, rename = "source-layer")]
    pub source_layer: Option<String>,
    /// Optional minimum zoom.
    #[serde(default)]
    pub minzoom: Option<f32>,
    /// Optional maximum zoom.
    #[serde(default)]
    pub maxzoom: Option<f32>,
    /// Optional slot name (`bottom` / `middle` / `top`) for Standard-style composability.
    #[serde(default)]
    pub slot: Option<String>,
    /// Layout properties.
    #[serde(default)]
    pub layout: Map<String, Value>,
    /// Paint properties.
    #[serde(default)]
    pub paint: Map<String, Value>,
    /// Optional MapLibre/Mapbox feature filter.
    #[serde(default)]
    pub filter: Option<Value>,
}

impl StyleSpecLayer {
    pub(super) fn to_runtime_layer(&self) -> Result<StyleLayer, StyleSpecError> {
        let meta = self.meta()?;
        let layer = match self.layer_type {
            StyleSpecLayerType::Background => {
                let mut layer = BackgroundStyleLayer::new(
                    self.id.clone(),
                    paint_color(&self.paint, "background-color")?
                        .unwrap_or_else(|| [0.0, 0.0, 0.0, 1.0].into()),
                );
                layer.meta = meta;
                StyleLayer::Background(layer)
            }
            StyleSpecLayerType::Hillshade => {
                let mut layer = HillshadeStyleLayer::new(self.id.clone());
                layer.meta = meta;
                if let Some(value) = paint_color(&self.paint, "hillshade-highlight-color")? {
                    layer.highlight_color = value;
                }
                if let Some(value) = paint_color(&self.paint, "hillshade-shadow-color")? {
                    layer.shadow_color = value;
                }
                if let Some(value) = paint_color(&self.paint, "hillshade-accent-color")? {
                    layer.accent_color = value;
                }
                if let Some(value) = paint_f32(&self.paint, "hillshade-illumination-direction")? {
                    layer.illumination_direction_deg = value;
                }
                if let Some(value) = paint_f32(&self.paint, "hillshade-illumination-altitude")? {
                    layer.illumination_altitude_deg = value;
                }
                if let Some(value) = paint_f32(&self.paint, "hillshade-exaggeration")? {
                    layer.exaggeration = value;
                }
                StyleLayer::Hillshade(layer)
            }
            StyleSpecLayerType::Raster => {
                let source = self.required_source()?;
                let mut layer = RasterStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                StyleLayer::Raster(layer)
            }
            StyleSpecLayerType::Vector => {
                let source = self.required_source()?;
                let mut layer = VectorStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                layer.source_layer = self.source_layer.clone();
                if let Some(value) = paint_color(&self.paint, "fill-color")? {
                    layer.fill_color = value;
                }
                if let Some(value) = paint_color(&self.paint, "line-color")? {
                    layer.stroke_color = value;
                }
                if let Some(value) = paint_f32(&self.paint, "line-width")? {
                    layer.stroke_width = value;
                }
                StyleLayer::Vector(layer)
            }
            StyleSpecLayerType::Fill => {
                let source = self.required_source()?;
                let mut layer = FillStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                layer.source_layer = self.source_layer.clone();
                if let Some(value) = paint_color(&self.paint, "fill-color")? {
                    layer.fill_color = value;
                }
                if let Some(value) = paint_color(&self.paint, "fill-outline-color")? {
                    layer.outline_color = value;
                }
                if let Some(value) = paint_f32(&self.paint, "fill-outline-width")? {
                    layer.outline_width = value;
                }
                StyleLayer::Fill(layer)
            }
            StyleSpecLayerType::Line => {
                let source = self.required_source()?;
                let mut layer = LineStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                layer.source_layer = self.source_layer.clone();
                if let Some(value) = paint_color(&self.paint, "line-color")? {
                    layer.color = value;
                }
                if let Some(value) = paint_f32(&self.paint, "line-width")? {
                    layer.width = value;
                }
                StyleLayer::Line(layer)
            }
            StyleSpecLayerType::Circle => {
                let source = self.required_source()?;
                let mut layer = CircleStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                layer.source_layer = self.source_layer.clone();
                if let Some(value) = paint_color(&self.paint, "circle-color")? {
                    layer.color = value;
                }
                if let Some(value) = paint_f32(&self.paint, "circle-radius")? {
                    layer.radius = value;
                }
                if let Some(value) = paint_color(&self.paint, "circle-stroke-color")? {
                    layer.stroke_color = value;
                }
                if let Some(value) = paint_f32(&self.paint, "circle-stroke-width")? {
                    layer.stroke_width = value;
                }
                StyleLayer::Circle(layer)
            }
            StyleSpecLayerType::Heatmap => {
                let source = self.required_source()?;
                let mut layer = HeatmapStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                layer.source_layer = self.source_layer.clone();
                if let Some(value) = paint_color(&self.paint, "heatmap-color")? {
                    layer.color = value;
                }
                if let Some(value) = paint_f32(&self.paint, "heatmap-radius")? {
                    layer.radius = value;
                }
                if let Some(value) = paint_f32(&self.paint, "heatmap-intensity")? {
                    layer.intensity = value;
                }
                StyleLayer::Heatmap(layer)
            }
            StyleSpecLayerType::FillExtrusion => {
                let source = self.required_source()?;
                let mut layer = FillExtrusionStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                layer.source_layer = self.source_layer.clone();
                if let Some(value) = paint_color(&self.paint, "fill-extrusion-color")? {
                    layer.color = value;
                }
                if let Some(value) = paint_f32(&self.paint, "fill-extrusion-base")? {
                    layer.base = value;
                }
                if let Some(value) = paint_f32(&self.paint, "fill-extrusion-height")? {
                    layer.height = value;
                }
                StyleLayer::FillExtrusion(layer)
            }
            StyleSpecLayerType::Symbol => {
                let source = self.required_source()?;
                let mut layer = SymbolStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                layer.source_layer = self.source_layer.clone();
                if let Some(value) = paint_color(&self.paint, "text-color")?
                    .or_else(|| paint_color(&self.paint, "icon-color").ok().flatten())
                {
                    layer.color = value;
                }
                if let Some(value) = paint_color(&self.paint, "text-halo-color")? {
                    layer.halo_color = value;
                }
                if let Some(value) = paint_f32(&self.layout, "text-size")?
                    .or_else(|| paint_f32(&self.layout, "icon-size").ok().flatten())
                {
                    layer.size = value;
                }
                if let Some(value) = string_value(self.layout.get("text-field"))? {
                    layer.text_field = Some(value);
                }
                if let Some(value) = string_value(self.layout.get("icon-image"))? {
                    layer.icon_image = Some(value);
                }
                if let Some(value) = string_value(self.layout.get("text-font"))
                    .or_else(|_| first_string_from_array(self.layout.get("text-font")))?
                {
                    layer.font_stack = value;
                }
                if let Some(value) = paint_f32(&self.layout, "text-padding")? {
                    layer.padding = value;
                }
                if let Some(value) = bool_value(self.layout.get("text-allow-overlap"))? {
                    layer.text_allow_overlap = Some(value);
                }
                if let Some(value) = bool_value(self.layout.get("icon-allow-overlap"))? {
                    layer.icon_allow_overlap = Some(value);
                }
                if let Some(value) = bool_value(self.layout.get("text-optional"))? {
                    layer.text_optional = Some(value);
                }
                if let Some(value) = bool_value(self.layout.get("icon-optional"))? {
                    layer.icon_optional = Some(value);
                }
                if let Some(value) = bool_value(self.layout.get("text-ignore-placement"))? {
                    layer.text_ignore_placement = Some(value);
                }
                if let Some(value) = bool_value(self.layout.get("icon-ignore-placement"))? {
                    layer.icon_ignore_placement = Some(value);
                }
                if let Some(value) = paint_f32(&self.layout, "text-radial-offset")? {
                    layer.radial_offset = Some(value);
                }
                if let Some(value) =
                    symbol_anchor_offset_array(self.layout.get("text-variable-anchor-offset"))?
                {
                    layer.variable_anchor_offsets = Some(value);
                }
                if let Some(value) = symbol_anchor(self.layout.get("text-anchor"))? {
                    layer.anchor = value;
                }
                if let Some(value) = symbol_text_justify(self.layout.get("text-justify"))? {
                    layer.justify = value;
                }
                if let Some(value) = symbol_text_transform(self.layout.get("text-transform"))? {
                    layer.transform = value;
                }
                if let Some(value) = paint_f32(&self.layout, "text-max-width")? {
                    layer.max_width = Some(value);
                }
                if let Some(value) = paint_f32(&self.layout, "text-line-height")? {
                    layer.line_height = Some(value);
                }
                if let Some(value) = paint_f32(&self.layout, "text-letter-spacing")? {
                    layer.letter_spacing = Some(value);
                }
                if let Some(value) = symbol_icon_text_fit(self.layout.get("icon-text-fit"))? {
                    layer.icon_text_fit = value;
                }
                if let Some(value) = vec4_value(
                    self.layout.get("icon-text-fit-padding"),
                    "icon-text-fit-padding",
                )? {
                    layer.icon_text_fit_padding = value;
                }
                if let Some(value) = paint_f32(&self.layout, "symbol-sort-key")? {
                    layer.sort_key = Some(value);
                }
                if let Some(value) = symbol_placement(self.layout.get("symbol-placement"))? {
                    layer.placement = value;
                }
                if let Some(value) = paint_f32(&self.layout, "symbol-spacing")? {
                    layer.spacing = value;
                }
                if let Some(value) = paint_f32(&self.layout, "text-max-angle")? {
                    layer.max_angle = value;
                }
                if let Some(value) = bool_value(self.layout.get("text-keep-upright"))? {
                    layer.keep_upright = value;
                }
                if let Some(value) = symbol_anchor_array(self.layout.get("text-variable-anchor"))? {
                    layer.variable_anchors = value;
                }
                if let Some(value) = symbol_writing_mode(self.layout.get("text-writing-mode"))? {
                    layer.writing_mode = value;
                }
                if let Some(value) = vec2_value(self.layout.get("text-offset"))? {
                    layer.offset = value;
                }
                StyleLayer::Symbol(layer)
            }
            StyleSpecLayerType::Model => {
                let source = self.required_source()?;
                let mut layer = ModelStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                StyleLayer::Model(layer)
            }
            StyleSpecLayerType::RasterParticle => {
                let source = self.required_source()?;
                let mut layer = RasterParticleStyleLayer::new(self.id.clone(), source);
                layer.meta = meta;
                let eval_ctx = crate::style::StyleEvalContext::new(0.0);
                if let Some(count) = paint_f32(&self.paint, "raster-particle-count")? {
                    layer.config.particle_count = count.evaluate_with_context(eval_ctx) as u32;
                }
                if let Some(speed) = paint_f32(&self.paint, "raster-particle-speed-factor")? {
                    layer.config.speed_factor = speed.evaluate_with_context(eval_ctx);
                }
                if let Some(fade) = paint_f32(&self.paint, "raster-particle-fade-opacity-factor")? {
                    layer.config.fade_opacity = fade.evaluate_with_context(eval_ctx);
                }
                if let Some(reset) = paint_f32(&self.paint, "raster-particle-reset-rate-factor")? {
                    layer.config.reset_rate = reset.evaluate_with_context(eval_ctx);
                }
                if let Some(max_speed) = paint_f32(&self.paint, "raster-particle-max-speed")? {
                    layer.config.max_speed = max_speed.evaluate_with_context(eval_ctx);
                }
                if let Some(color) = paint_color(&self.paint, "raster-particle-color")? {
                    layer.config.color = color.evaluate_with_context(eval_ctx);
                }
                StyleLayer::RasterParticle(layer)
            }
        };
        Ok(layer)
    }

    fn meta(&self) -> Result<StyleLayerMeta, StyleSpecError> {
        let mut meta = StyleLayerMeta::new(self.id.clone());
        meta.min_zoom = self.minzoom;
        meta.max_zoom = self.maxzoom;
        if let Some(filter) = &self.filter {
            meta.filter = Some(parse_style_filter(&self.id, filter)?);
        }
        if let Some(slot_str) = self.slot.as_deref() {
            meta.slot = match crate::style::LayerSlot::from_str_ci(slot_str) {
                Some(s) => Some(s),
                None => {
                    return Err(StyleSpecError::InvalidField {
                        id: self.id.clone(),
                        field: "slot",
                        expected: "`bottom`, `middle`, or `top`",
                    });
                }
            };
        }

        if let Some(value) = self.opacity_value()? {
            meta.opacity = value;
        }

        if let Some(visibility) = self.layout.get("visibility") {
            let visible = match visibility.as_str() {
                Some("visible") | None => true,
                Some("none") => false,
                Some(_) => {
                    return Err(StyleSpecError::InvalidField {
                        id: self.id.clone(),
                        field: "layout.visibility",
                        expected: "`visible` or `none`",
                    })
                }
            };
            meta.visible = visible.into();
        }

        Ok(meta)
    }

    fn opacity_value(&self) -> Result<Option<Expression<f32>>, StyleSpecError> {
        let keys = match self.layer_type {
            StyleSpecLayerType::Background => &["background-opacity"][..],
            StyleSpecLayerType::Hillshade => &["hillshade-opacity"],
            StyleSpecLayerType::Raster => &["raster-opacity"],
            StyleSpecLayerType::Vector => &["opacity"],
            StyleSpecLayerType::Fill => &["fill-opacity"],
            StyleSpecLayerType::Line => &["line-opacity"],
            StyleSpecLayerType::Circle => &["circle-opacity"],
            StyleSpecLayerType::Heatmap => &["heatmap-opacity"],
            StyleSpecLayerType::FillExtrusion => &["fill-extrusion-opacity"],
            StyleSpecLayerType::Symbol => &["text-opacity", "icon-opacity"],
            StyleSpecLayerType::Model => &["model-opacity"],
            StyleSpecLayerType::RasterParticle => &["raster-particle-fade-opacity-factor"],
        };

        for key in keys {
            if let Some(value) = self.paint.get(*key) {
                return Ok(Some(f32_value_from_json(&self.id, key, value)?));
            }
        }
        Ok(None)
    }

    fn required_source(&self) -> Result<String, StyleSpecError> {
        self.source
            .clone()
            .ok_or_else(|| StyleSpecError::MissingLayerSource(self.id.clone()))
    }
}

impl StyleSpecDocument {
    pub(super) fn requires_glyphs(&self) -> bool {
        self.layers.iter().any(|layer| {
            layer.layer_type == StyleSpecLayerType::Symbol
                && (layer.layout.contains_key("text-field")
                    || layer.layout.contains_key("text-font"))
        })
    }

    pub(super) fn requires_sprites(&self) -> bool {
        self.layers.iter().any(|layer| {
            layer.layer_type == StyleSpecLayerType::Symbol
                && layer.layout.contains_key("icon-image")
        })
    }

    pub(super) fn has_camera_state(&self) -> bool {
        self.center.is_some()
            || self.zoom.is_some()
            || self.bearing.is_some()
            || self.pitch.is_some()
    }
}
