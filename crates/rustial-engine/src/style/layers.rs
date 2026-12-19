//! Style layer taxonomy and metadata.

use super::error::{StyleError, StyleLayerId, StyleSourceId};
use super::eval::{StyleEvalContext, StyleEvalContextFull};
use super::sources::{ModelSource, RasterSourceFactory, StyleSource};
use super::transition::TransitionSpec;
use super::value::StyleValue;
use super::weather::RasterParticleConfig;
use crate::expression::{BoolExpression, ExprEvalContext};
use crate::geometry::FeatureCollection;
use crate::layer::Layer;
use crate::layers::{
    BackgroundLayer, DynamicImageOverlayLayer, HillshadeLayer, LineCap, LineJoin, ModelLayer,
    TileLayer, VectorLayer, VectorRenderMode, VectorStyle,
};
use crate::symbols::{
    SymbolAnchor, SymbolIconTextFit, SymbolPlacement, SymbolTextJustify, SymbolTextTransform,
    SymbolWritingMode,
};
use crate::tile_manager::TileSelectionConfig;
use crate::visualization::OverlayDepthPolicy;
use std::borrow::Cow;
use std::collections::HashMap;

/// Named insertion slot for composable style layers.
///
/// Matches Mapbox Standard-style *slot* semantics: layers declare
/// which slot they belong to (`bottom`, `middle`, `top`) and the
/// style document keeps them sorted in slot order regardless of
/// insertion order. Layers without a slot are treated as belonging
/// above the `Top` slot and preserve their relative insertion order.
///
/// # Ordering
///
/// Render order (back-to-front):
/// `Bottom` → `Middle` → `Top` → *no slot*.
///
/// Within a slot, insertion order is preserved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerSlot {
    /// Bottom slot — drawn first (under middle/top content).
    Bottom,
    /// Middle slot — drawn after bottom, before top.
    Middle,
    /// Top slot — drawn after middle, before any un-slotted layers.
    Top,
}

impl LayerSlot {
    /// Numeric rank used to order slots. Lower = rendered first.
    ///
    /// Layers without a slot are ranked as `3` (rendered last, on top
    /// of every slotted layer).
    #[inline]
    pub fn rank(self) -> u8 {
        match self {
            LayerSlot::Bottom => 0,
            LayerSlot::Middle => 1,
            LayerSlot::Top => 2,
        }
    }

    /// Lowercase string form (`"bottom"`, `"middle"`, `"top"`).
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            LayerSlot::Bottom => "bottom",
            LayerSlot::Middle => "middle",
            LayerSlot::Top => "top",
        }
    }

    /// Parse from a case-insensitive string.
    pub fn from_str_ci(s: &str) -> Option<LayerSlot> {
        match s.to_ascii_lowercase().as_str() {
            "bottom" => Some(LayerSlot::Bottom),
            "middle" => Some(LayerSlot::Middle),
            "top" => Some(LayerSlot::Top),
            _ => None,
        }
    }
}

/// Slot rank including `None` (un-slotted = 3, on top).
#[inline]
pub(crate) fn slot_rank(slot: Option<LayerSlot>) -> u8 {
    match slot {
        Some(s) => s.rank(),
        None => 3,
    }
}

/// Shared style-layer metadata.
#[derive(Debug, Clone)]
pub struct StyleLayerMeta {
    /// Stable style-layer id.
    pub id: StyleLayerId,
    /// Human-readable layer name.
    pub name: String,
    /// Whether the layer is visible.
    pub visible: StyleValue<bool>,
    /// Layer opacity in `[0, 1]`.
    pub opacity: StyleValue<f32>,
    /// Optional minimum zoom for visibility.
    pub min_zoom: Option<f32>,
    /// Optional maximum zoom for visibility.
    pub max_zoom: Option<f32>,
    /// Optional MapLibre/Mapbox feature filter evaluated before runtime
    /// tessellation, symbol placement, and query-payload construction.
    pub filter: Option<BoolExpression>,
    /// Default transition timing for all paint properties in this layer.
    pub transition: TransitionSpec,
    /// Optional named insertion slot for composable ordering.
    ///
    /// When set, [`StyleDocument::add_layer`](crate::StyleDocument::add_layer) places the layer in slot
    /// order (`Bottom` < `Middle` < `Top` < no-slot). Layers without
    /// a slot are always placed on top in insertion order.
    pub slot: Option<LayerSlot>,
}

impl StyleLayerMeta {
    /// Create metadata with defaults.
    pub fn new(id: impl Into<String>) -> Self {
        let id = id.into();
        Self {
            name: id.clone(),
            id,
            visible: StyleValue::Constant(true),
            opacity: StyleValue::Constant(1.0),
            min_zoom: None,
            max_zoom: None,
            filter: None,
            transition: TransitionSpec::default(),
            slot: None,
        }
    }

    fn visible_in_context(&self, ctx: StyleEvalContext) -> bool {
        if let Some(min_zoom) = self.min_zoom {
            if ctx.zoom < min_zoom {
                return false;
            }
        }
        if let Some(max_zoom) = self.max_zoom {
            if ctx.zoom > max_zoom {
                return false;
            }
        }
        self.visible.evaluate_with_context(ctx)
    }
}

/// Background layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct BackgroundStyleLayer {
    pub meta: StyleLayerMeta,
    pub color: StyleValue<[f32; 4]>,
}

impl BackgroundStyleLayer {
    /// Create a background style layer with the given id and fill colour.
    pub fn new(id: impl Into<String>, color: impl Into<StyleValue<[f32; 4]>>) -> Self {
        Self {
            meta: StyleLayerMeta::new(id),
            color: color.into(),
        }
    }
}

/// Hillshade layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct HillshadeStyleLayer {
    pub meta: StyleLayerMeta,
    pub highlight_color: StyleValue<[f32; 4]>,
    pub shadow_color: StyleValue<[f32; 4]>,
    pub accent_color: StyleValue<[f32; 4]>,
    pub illumination_direction_deg: StyleValue<f32>,
    pub illumination_altitude_deg: StyleValue<f32>,
    pub exaggeration: StyleValue<f32>,
}

impl HillshadeStyleLayer {
    /// Create a hillshade style layer with default hillshade parameters.
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            meta: StyleLayerMeta::new(id),
            highlight_color: [1.0, 1.0, 1.0, 1.0].into(),
            shadow_color: [0.0, 0.0, 0.0, 1.0].into(),
            accent_color: [0.42, 0.48, 0.42, 1.0].into(),
            illumination_direction_deg: 335.0.into(),
            illumination_altitude_deg: 45.0.into(),
            exaggeration: 1.0.into(),
        }
    }
}

/// Raster/tile layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct RasterStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
}

impl RasterStyleLayer {
    /// Create a raster style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
        }
    }
}

/// Generic vector style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct VectorStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
    /// Optional source-layer name for vector-tile-like sources.
    pub source_layer: Option<String>,
    pub fill_color: StyleValue<[f32; 4]>,
    pub stroke_color: StyleValue<[f32; 4]>,
    pub stroke_width: StyleValue<f32>,
}

impl VectorStyleLayer {
    /// Create a generic vector style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
            source_layer: None,
            fill_color: VectorStyle::default().fill_color.into(),
            stroke_color: VectorStyle::default().stroke_color.into(),
            stroke_width: VectorStyle::default().stroke_width.into(),
        }
    }
}

/// Fill layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct FillStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
    /// Optional source-layer name for vector-tile-like sources.
    pub source_layer: Option<String>,
    pub fill_color: StyleValue<[f32; 4]>,
    pub outline_color: StyleValue<[f32; 4]>,
    pub outline_width: StyleValue<f32>,
    /// Optional repeating pattern image for fill-pattern rendering.
    ///
    /// When set, the fill is textured with the given pattern instead
    /// of a solid colour.  Matches MapLibre / Mapbox `fill-pattern`.
    pub fill_pattern: Option<std::sync::Arc<crate::PatternImage>>,
}

impl FillStyleLayer {
    /// Create a fill style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        let style = VectorStyle::default();
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
            source_layer: None,
            fill_color: style.fill_color.into(),
            outline_color: style.stroke_color.into(),
            outline_width: style.stroke_width.into(),
            fill_pattern: None,
        }
    }
}

/// Line layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct LineStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
    /// Optional source-layer name for vector-tile-like sources.
    pub source_layer: Option<String>,
    pub color: StyleValue<[f32; 4]>,
    pub width: StyleValue<f32>,
    /// Line cap style (default: butt).
    pub line_cap: LineCap,
    /// Line join style (default: miter).
    pub line_join: LineJoin,
    /// Miter limit ratio (default: 2.0).
    pub miter_limit: f32,
    /// Optional dash pattern `[dash, gap, …]` in pixels.
    pub dash_array: Option<Vec<f32>>,
    /// Optional outer casing color; rendered behind the primary line stroke.
    pub casing_color: Option<[f32; 4]>,
    /// Additional casing half-width in screen pixels.
    pub casing_width: f32,
    /// Repeated direction-arrow spacing in logical screen pixels; zero disables arrows.
    pub direction_arrow_spacing: f32,
    /// Direction-arrow length in logical screen pixels; zero disables arrows.
    pub direction_arrow_size: f32,
    /// Face direction arrowheads toward the screen instead of the ground plane.
    pub direction_arrow_billboard: bool,
    /// Depth behavior for this line layer.
    pub depth_policy: OverlayDepthPolicy,
    /// Optional colour ramp evaluated along the line's length.
    ///
    /// When set, per-vertex colours are overridden by the gradient
    /// evaluated at each vertex's normalized distance `[0, 1]` along the
    /// polyline.  Replaces `line-color` (matching MapLibre / Mapbox
    /// `line-gradient` semantics).
    pub line_gradient: Option<crate::visualization::ColorRamp>,
    /// Optional repeating pattern image for textured line rendering.
    ///
    /// When set, the line is rendered with a repeating pattern texture
    /// instead of a solid colour, matching MapLibre / Mapbox
    /// `line-pattern` semantics.
    pub line_pattern: Option<std::sync::Arc<crate::PatternImage>>,
}

impl LineStyleLayer {
    /// Create a line style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        let style = VectorStyle::default();
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
            source_layer: None,
            color: style.stroke_color.into(),
            width: style.stroke_width.into(),
            line_cap: LineCap::default(),
            line_join: LineJoin::default(),
            miter_limit: 2.0,
            dash_array: None,
            casing_color: None,
            casing_width: 0.0,
            direction_arrow_spacing: 0.0,
            direction_arrow_size: 0.0,
            direction_arrow_billboard: false,
            depth_policy: OverlayDepthPolicy::DepthTest,
            line_gradient: None,
            line_pattern: None,
        }
    }

    /// Add repeated direction arrowheads using logical screen-pixel spacing
    /// and length. Arrowheads face the ground plane unless billboarded below.
    pub fn with_direction_arrows(mut self, spacing_pixels: f32, size_pixels: f32) -> Self {
        self.direction_arrow_spacing = spacing_pixels.max(0.0);
        self.direction_arrow_size = size_pixels.max(0.0);
        self
    }

    /// Make this layer's direction arrowheads face the screen.
    pub fn with_screen_facing_direction_arrows(mut self) -> Self {
        self.direction_arrow_billboard = true;
        self
    }
}

/// Circle layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct CircleStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
    /// Optional source-layer name for vector-tile-like sources.
    pub source_layer: Option<String>,
    pub color: StyleValue<[f32; 4]>,
    pub radius: StyleValue<f32>,
    pub stroke_color: StyleValue<[f32; 4]>,
    pub stroke_width: StyleValue<f32>,
}

impl CircleStyleLayer {
    /// Create a circle style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        let style = VectorStyle::default();
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
            source_layer: None,
            color: style.fill_color.into(),
            radius: style.point_radius.into(),
            stroke_color: style.stroke_color.into(),
            stroke_width: style.stroke_width.into(),
        }
    }
}

/// Heatmap layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct HeatmapStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
    /// Optional source-layer name for vector-tile-like sources.
    pub source_layer: Option<String>,
    pub color: StyleValue<[f32; 4]>,
    pub radius: StyleValue<f32>,
    pub intensity: StyleValue<f32>,
}

impl HeatmapStyleLayer {
    /// Create a heatmap style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        let style = VectorStyle::default();
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
            source_layer: None,
            color: style.fill_color.into(),
            radius: style.heatmap_radius.into(),
            intensity: style.heatmap_intensity.into(),
        }
    }
}

/// Fill extrusion layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct FillExtrusionStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
    /// Optional source-layer name for vector-tile-like sources.
    pub source_layer: Option<String>,
    pub color: StyleValue<[f32; 4]>,
    pub base: StyleValue<f32>,
    pub height: StyleValue<f32>,
}

impl FillExtrusionStyleLayer {
    /// Create a fill-extrusion style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        let style = VectorStyle::default();
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
            source_layer: None,
            color: style.fill_color.into(),
            base: style.extrusion_base.into(),
            height: style.extrusion_height.into(),
        }
    }
}

/// Symbol layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct SymbolStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
    /// Optional source-layer name for vector-tile-like sources.
    pub source_layer: Option<String>,
    pub color: StyleValue<[f32; 4]>,
    pub halo_color: StyleValue<[f32; 4]>,
    pub size: StyleValue<f32>,
    pub text_field: Option<StyleValue<String>>,
    pub icon_image: Option<StyleValue<String>>,
    pub font_stack: StyleValue<String>,
    pub padding: StyleValue<f32>,
    /// Shared overlap fallback for simplified callers.
    pub allow_overlap: StyleValue<bool>,
    /// Explicit text overlap control from the style specification.
    pub text_allow_overlap: Option<StyleValue<bool>>,
    /// Explicit icon overlap control from the style specification.
    pub icon_allow_overlap: Option<StyleValue<bool>>,
    /// Whether text may be dropped while keeping the icon.
    pub text_optional: Option<StyleValue<bool>>,
    /// Whether the icon may be dropped while keeping the text.
    pub icon_optional: Option<StyleValue<bool>>,
    /// Whether text may be placed without blocking later symbols.
    pub text_ignore_placement: Option<StyleValue<bool>>,
    /// Whether the icon may be placed without blocking later symbols.
    pub icon_ignore_placement: Option<StyleValue<bool>>,
    /// Radial text offset measured in text-size units.
    pub radial_offset: Option<StyleValue<f32>>,
    /// Explicit per-anchor offsets for variable anchor placement.
    pub variable_anchor_offsets: Option<Vec<(SymbolAnchor, [f32; 2])>>,
    /// Default anchor when variable anchors are not in use.
    pub anchor: SymbolAnchor,
    /// Requested text justification.
    pub justify: StyleValue<SymbolTextJustify>,
    /// Text transformation applied before shaping and measurement.
    pub transform: StyleValue<SymbolTextTransform>,
    /// Maximum point-label width before wrapping.
    pub max_width: Option<StyleValue<f32>>,
    /// Preferred wrapped text line height.
    pub line_height: Option<StyleValue<f32>>,
    /// Extra spacing between adjacent glyphs.
    pub letter_spacing: Option<StyleValue<f32>>,
    /// Icon sizing mode relative to text.
    pub icon_text_fit: StyleValue<SymbolIconTextFit>,
    /// Padding applied when fitting an icon around text.
    pub icon_text_fit_padding: [f32; 4],
    /// Placement priority for symbol ordering.
    pub sort_key: Option<StyleValue<f32>>,
    /// Whether symbols are placed at points or anchored along lines.
    pub placement: SymbolPlacement,
    /// Preferred spacing for repeated line-placed symbols.
    pub spacing: StyleValue<f32>,
    /// Maximum cumulative turn angle tolerated for a line-placed label.
    pub max_angle: StyleValue<f32>,
    /// Whether line-placed text should be flipped to remain upright.
    pub keep_upright: StyleValue<bool>,
    pub variable_anchors: Vec<SymbolAnchor>,
    pub writing_mode: SymbolWritingMode,
    pub offset: [f32; 2],
}

impl SymbolStyleLayer {
    /// Create a symbol style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        let style = VectorStyle::default();
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
            source_layer: None,
            color: style.fill_color.into(),
            halo_color: style.symbol_halo_color.into(),
            size: style.symbol_size.into(),
            text_field: None,
            icon_image: None,
            font_stack: style.symbol_font_stack.into(),
            padding: style.symbol_padding.into(),
            allow_overlap: style.symbol_allow_overlap.into(),
            text_allow_overlap: None,
            icon_allow_overlap: None,
            text_optional: None,
            icon_optional: None,
            text_ignore_placement: None,
            icon_ignore_placement: None,
            radial_offset: None,
            variable_anchor_offsets: None,
            anchor: style.symbol_text_anchor,
            justify: style.symbol_text_justify.into(),
            transform: style.symbol_text_transform.into(),
            max_width: None,
            line_height: None,
            letter_spacing: None,
            icon_text_fit: style.symbol_icon_text_fit.into(),
            icon_text_fit_padding: style.symbol_icon_text_fit_padding,
            sort_key: None,
            placement: style.symbol_placement,
            spacing: style.symbol_spacing.into(),
            max_angle: style.symbol_max_angle.into(),
            keep_upright: style.symbol_keep_upright.into(),
            variable_anchors: style.symbol_anchors.clone(),
            writing_mode: style.symbol_writing_mode,
            offset: style.symbol_offset,
        }
    }
}

/// Model layer style spec.
#[allow(missing_docs)]
#[derive(Debug, Clone)]
pub struct ModelStyleLayer {
    pub meta: StyleLayerMeta,
    pub source: StyleSourceId,
}

impl ModelStyleLayer {
    /// Create a model style layer bound to the given style source id.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
        }
    }
}

/// Raster-particle flow visualization layer.
///
/// Visualises a [`FlowField`](crate::FlowField) (from a `RasterArray` source) as animated
/// particles that follow the velocity vectors.
#[derive(Debug, Clone)]
pub struct RasterParticleStyleLayer {
    /// Layer metadata (id, visibility, opacity, min/max zoom).
    pub meta: StyleLayerMeta,
    /// The source id of the `RasterArray` source.
    pub source: StyleSourceId,
    /// Particle configuration.
    pub config: RasterParticleConfig,
}

impl RasterParticleStyleLayer {
    /// Create a raster-particle layer bound to the given source.
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            meta: StyleLayerMeta::new(id),
            source: source.into(),
            config: RasterParticleConfig::default(),
        }
    }

    /// Builder: set the particle configuration.
    pub fn with_config(mut self, config: RasterParticleConfig) -> Self {
        self.config = config;
        self
    }
}

/// Supported style-layer variants.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum StyleLayer {
    /// Solid background style layer.
    Background(BackgroundStyleLayer),
    /// Terrain hillshade style layer.
    Hillshade(HillshadeStyleLayer),
    /// Raster imagery style layer.
    Raster(RasterStyleLayer),
    /// Generic vector style layer.
    Vector(VectorStyleLayer),
    /// Polygon fill style layer.
    Fill(FillStyleLayer),
    /// Polyline stroke style layer.
    Line(LineStyleLayer),
    /// Point circle style layer.
    Circle(CircleStyleLayer),
    /// Heatmap style layer.
    Heatmap(HeatmapStyleLayer),
    /// Extruded polygon fill style layer.
    FillExtrusion(FillExtrusionStyleLayer),
    /// Text and icon symbol style layer.
    Symbol(SymbolStyleLayer),
    /// 3D model placement style layer.
    Model(ModelStyleLayer),
    /// Raster-particle flow visualization layer.
    RasterParticle(RasterParticleStyleLayer),
}

impl StyleLayer {
    /// Layer id.
    pub fn id(&self) -> &str {
        self.meta().id.as_str()
    }

    /// Shared metadata.
    pub fn meta(&self) -> &StyleLayerMeta {
        match self {
            StyleLayer::Background(layer) => &layer.meta,
            StyleLayer::Hillshade(layer) => &layer.meta,
            StyleLayer::Raster(layer) => &layer.meta,
            StyleLayer::Vector(layer) => &layer.meta,
            StyleLayer::Fill(layer) => &layer.meta,
            StyleLayer::Line(layer) => &layer.meta,
            StyleLayer::Circle(layer) => &layer.meta,
            StyleLayer::Heatmap(layer) => &layer.meta,
            StyleLayer::FillExtrusion(layer) => &layer.meta,
            StyleLayer::Symbol(layer) => &layer.meta,
            StyleLayer::Model(layer) => &layer.meta,
            StyleLayer::RasterParticle(layer) => &layer.meta,
        }
    }

    /// Mutable access to shared metadata.
    pub fn meta_mut(&mut self) -> &mut StyleLayerMeta {
        match self {
            StyleLayer::Background(layer) => &mut layer.meta,
            StyleLayer::Hillshade(layer) => &mut layer.meta,
            StyleLayer::Raster(layer) => &mut layer.meta,
            StyleLayer::Vector(layer) => &mut layer.meta,
            StyleLayer::Fill(layer) => &mut layer.meta,
            StyleLayer::Line(layer) => &mut layer.meta,
            StyleLayer::Circle(layer) => &mut layer.meta,
            StyleLayer::Heatmap(layer) => &mut layer.meta,
            StyleLayer::FillExtrusion(layer) => &mut layer.meta,
            StyleLayer::Symbol(layer) => &mut layer.meta,
            StyleLayer::Model(layer) => &mut layer.meta,
            StyleLayer::RasterParticle(layer) => &mut layer.meta,
        }
    }

    /// Convert this style layer into a concrete runtime [`Layer`] with a context.
    pub fn to_runtime_layer_with_context(
        &self,
        sources: &HashMap<StyleSourceId, StyleSource>,
        ctx: StyleEvalContext,
    ) -> Result<Box<dyn Layer>, StyleError> {
        match self {
            StyleLayer::Background(layer) => Ok(Box::new(evaluate_background_layer(layer, ctx))),
            StyleLayer::Hillshade(layer) => Ok(Box::new(evaluate_hillshade_layer(layer, ctx))),
            StyleLayer::Raster(layer) => evaluate_raster_layer(layer, sources, ctx),
            StyleLayer::Vector(layer) => evaluate_vector_layer(layer, sources, ctx),
            StyleLayer::Fill(layer) => evaluate_fill_layer(layer, sources, ctx),
            StyleLayer::Line(layer) => evaluate_line_layer(layer, sources, ctx),
            StyleLayer::Circle(layer) => evaluate_circle_layer(layer, sources, ctx),
            StyleLayer::Heatmap(layer) => evaluate_heatmap_layer(layer, sources, ctx),
            StyleLayer::FillExtrusion(layer) => evaluate_fill_extrusion_layer(layer, sources, ctx),
            StyleLayer::Symbol(layer) => evaluate_symbol_layer(layer, sources, ctx),
            StyleLayer::Model(layer) => evaluate_model_layer(layer, sources, ctx),
            StyleLayer::RasterParticle(_) => {
                // Raster-particle layers are rendered directly by the
                // flow-field pipeline — no runtime layer conversion needed.
                Err(StyleError::UnsupportedLayerType("raster-particle".into()))
            }
        }
    }

    /// Apply style updates onto an existing runtime layer.
    pub fn apply_to_runtime_layer_with_context(
        &self,
        runtime: &mut dyn Layer,
        sources: &HashMap<StyleSourceId, StyleSource>,
        ctx: StyleEvalContext,
    ) -> Result<(), StyleError> {
        match self {
            StyleLayer::Background(layer) => apply_background_to_runtime(layer, runtime, ctx),
            StyleLayer::Hillshade(layer) => apply_hillshade_to_runtime(layer, runtime, ctx),
            StyleLayer::Raster(layer) => apply_raster_to_runtime(layer, runtime, sources, ctx),
            StyleLayer::Vector(layer) => apply_vector_to_runtime(layer, runtime, sources, ctx),
            StyleLayer::Fill(layer) => apply_fill_to_runtime(layer, runtime, sources, ctx),
            StyleLayer::Line(layer) => apply_line_to_runtime(layer, runtime, sources, ctx),
            StyleLayer::Circle(layer) => apply_circle_to_runtime(layer, runtime, sources, ctx),
            StyleLayer::Heatmap(layer) => apply_heatmap_to_runtime(layer, runtime, sources, ctx),
            StyleLayer::FillExtrusion(layer) => {
                apply_fill_extrusion_to_runtime(layer, runtime, sources, ctx)
            }
            StyleLayer::Symbol(layer) => apply_symbol_to_runtime(layer, runtime, sources, ctx),
            StyleLayer::Model(layer) => apply_model_to_runtime(layer, runtime, sources, ctx),
            StyleLayer::RasterParticle(_) => Ok(()),
        }
    }

    /// Return the source id, if this layer is source-backed.
    pub fn source_id(&self) -> Option<&str> {
        match self {
            StyleLayer::Background(_) | StyleLayer::Hillshade(_) => None,
            StyleLayer::Raster(layer) => Some(layer.source.as_str()),
            StyleLayer::Vector(layer) => Some(layer.source.as_str()),
            StyleLayer::Fill(layer) => Some(layer.source.as_str()),
            StyleLayer::Line(layer) => Some(layer.source.as_str()),
            StyleLayer::Circle(layer) => Some(layer.source.as_str()),
            StyleLayer::Heatmap(layer) => Some(layer.source.as_str()),
            StyleLayer::FillExtrusion(layer) => Some(layer.source.as_str()),
            StyleLayer::Symbol(layer) => Some(layer.source.as_str()),
            StyleLayer::Model(layer) => Some(layer.source.as_str()),
            StyleLayer::RasterParticle(layer) => Some(layer.source.as_str()),
        }
    }

    /// Return the source-layer name, if this layer targets a
    /// named source layer within a vector-tile-like source.
    pub fn source_layer(&self) -> Option<&str> {
        match self {
            StyleLayer::Vector(layer) => layer.source_layer.as_deref(),
            StyleLayer::Fill(layer) => layer.source_layer.as_deref(),
            StyleLayer::Line(layer) => layer.source_layer.as_deref(),
            StyleLayer::Circle(layer) => layer.source_layer.as_deref(),
            StyleLayer::Heatmap(layer) => layer.source_layer.as_deref(),
            StyleLayer::FillExtrusion(layer) => layer.source_layer.as_deref(),
            StyleLayer::Symbol(layer) => layer.source_layer.as_deref(),
            _ => None,
        }
    }

    /// Return `true` if this layer references the given source id.
    pub fn uses_source(&self, source_id: &str) -> bool {
        self.source_id() == Some(source_id)
    }

    /// Whether any paint property on this layer uses a `FeatureState` value.
    ///
    /// This lets callers skip per-feature re-evaluation for layers that only
    /// use constant or zoom-keyed paint properties.
    pub fn has_feature_state_driven_paint(&self) -> bool {
        match self {
            StyleLayer::Fill(l) => {
                l.fill_color.is_feature_state_driven()
                    || l.outline_color.is_feature_state_driven()
                    || l.outline_width.is_feature_state_driven()
            }
            StyleLayer::Line(l) => {
                l.color.is_feature_state_driven() || l.width.is_feature_state_driven()
            }
            StyleLayer::Circle(l) => {
                l.color.is_feature_state_driven()
                    || l.radius.is_feature_state_driven()
                    || l.stroke_color.is_feature_state_driven()
                    || l.stroke_width.is_feature_state_driven()
            }
            StyleLayer::Heatmap(l) => {
                l.color.is_feature_state_driven()
                    || l.radius.is_feature_state_driven()
                    || l.intensity.is_feature_state_driven()
            }
            StyleLayer::FillExtrusion(l) => {
                l.color.is_feature_state_driven()
                    || l.base.is_feature_state_driven()
                    || l.height.is_feature_state_driven()
            }
            StyleLayer::Symbol(l) => {
                l.color.is_feature_state_driven()
                    || l.halo_color.is_feature_state_driven()
                    || l.size.is_feature_state_driven()
            }
            StyleLayer::Vector(l) => {
                l.fill_color.is_feature_state_driven()
                    || l.stroke_color.is_feature_state_driven()
                    || l.stroke_width.is_feature_state_driven()
            }
            // Non-vector layers do not support feature-state-driven paint.
            StyleLayer::Background(_)
            | StyleLayer::Hillshade(_)
            | StyleLayer::Raster(_)
            | StyleLayer::Model(_)
            | StyleLayer::RasterParticle(_) => false,
        }
    }

    /// Resolve paint properties against a full evaluation context
    /// that includes per-feature mutable state.
    ///
    /// Returns `Some(VectorStyle)` for vector-backed layer families, or `None`
    /// for layer types that do not produce a `VectorStyle` (background,
    /// hillshade, raster, model).
    ///
    /// This is the primary entry point for hover/selection-driven restyling:
    /// the caller builds a [`StyleEvalContextFull`] with the target feature's
    /// current state, then receives a resolved `VectorStyle` that can be
    /// compared or applied to the feature's visual representation.
    pub fn resolve_style_with_feature_state(
        &self,
        ctx: &StyleEvalContextFull<'_>,
    ) -> Option<VectorStyle> {
        match self {
            StyleLayer::Fill(l) => Some(fill_style_with_state(l, ctx)),
            StyleLayer::Line(l) => Some(line_style_with_state(l, ctx)),
            StyleLayer::Circle(l) => Some(circle_style_with_state(l, ctx)),
            StyleLayer::Heatmap(l) => Some(heatmap_style_with_state(l, ctx)),
            StyleLayer::FillExtrusion(l) => Some(fill_extrusion_style_with_state(l, ctx)),
            StyleLayer::Symbol(l) => Some(symbol_style_with_state(l, ctx)),
            StyleLayer::Vector(l) => Some(vector_style_with_state(l, ctx)),
            // Non-vector layers do not produce a VectorStyle.
            StyleLayer::Background(_)
            | StyleLayer::Hillshade(_)
            | StyleLayer::Raster(_)
            | StyleLayer::Model(_)
            | StyleLayer::RasterParticle(_) => None,
        }
    }

    /// Whether this layer should be projected onto terrain via
    /// render-to-texture when terrain is active.
    ///
    /// Draped layers are rendered into per-tile off-screen textures and
    /// then sampled by the terrain mesh shader.  Layers that produce 3-D
    /// geometry (fill-extrusion, model) or that require screen-space
    /// evaluation (symbol, circle, heatmap) are **not** draped — they
    /// render directly into the 3-D scene.
    ///
    /// This matches the Mapbox GL JS `isDraped()` semantics:
    /// fill, line, background, hillshade, and raster are draped.
    pub fn is_draped(&self) -> bool {
        matches!(
            self,
            StyleLayer::Fill(_)
                | StyleLayer::Line(_)
                | StyleLayer::Background(_)
                | StyleLayer::Hillshade(_)
                | StyleLayer::Raster(_)
        )
    }
}

fn evaluate_background_layer(
    layer: &BackgroundStyleLayer,
    ctx: StyleEvalContext,
) -> BackgroundLayer {
    let mut runtime = BackgroundLayer::new(
        layer.meta.name.clone(),
        layer.color.evaluate_with_context(ctx),
    );
    apply_shared_meta(&mut runtime, &layer.meta, ctx);
    runtime
}

fn evaluate_hillshade_layer(layer: &HillshadeStyleLayer, ctx: StyleEvalContext) -> HillshadeLayer {
    let mut runtime = HillshadeLayer::new(layer.meta.name.clone());
    apply_shared_meta(&mut runtime, &layer.meta, ctx);
    runtime.set_highlight_color(layer.highlight_color.evaluate_with_context(ctx));
    runtime.set_shadow_color(layer.shadow_color.evaluate_with_context(ctx));
    runtime.set_accent_color(layer.accent_color.evaluate_with_context(ctx));
    runtime.set_illumination_direction_deg(
        layer.illumination_direction_deg.evaluate_with_context(ctx),
    );
    runtime
        .set_illumination_altitude_deg(layer.illumination_altitude_deg.evaluate_with_context(ctx));
    runtime.set_exaggeration(layer.exaggeration.evaluate_with_context(ctx));
    runtime
}

fn evaluate_raster_layer(
    layer: &RasterStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    // Video/canvas sources produce a DynamicImageOverlayLayer instead of
    // a raster tile layer.
    if let Some(result) =
        try_dynamic_overlay_from_source(&layer.meta.name, &layer.source, sources, ctx)
    {
        return result.map(|mut runtime| {
            apply_shared_meta(runtime.as_mut(), &layer.meta, ctx);
            runtime
        });
    }

    let (factory, cache_capacity, selection) =
        require_raster_source(&layer.meta.id, &layer.source, sources)?;
    let mut runtime = TileLayer::new_with_selection_config(
        layer.meta.name.clone(),
        (factory)(),
        cache_capacity,
        selection.clone(),
    );
    apply_shared_meta(&mut runtime, &layer.meta, ctx);
    Ok(Box::new(runtime))
}

fn evaluate_vector_runtime_layer(
    meta: &StyleLayerMeta,
    source_id: &str,
    source_layer: Option<&str>,
    layer_id: &str,
    style: VectorStyle,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    let features = match sources.get(source_id) {
        Some(StyleSource::VectorTile(source)) if source.is_streamed() => {
            FeatureCollection::default()
        }
        _ => filtered_vector_source(meta, layer_id, source_id, source_layer, sources, ctx)?
            .into_owned(),
    };
    let mut runtime = VectorLayer::new(meta.name.clone(), features, style)
        .with_query_metadata(Some(layer_id.to_owned()), Some(source_id.to_owned()))
        .with_source_layer(source_layer.map(str::to_owned));
    apply_shared_meta(&mut runtime, meta, ctx);
    Ok(Box::new(runtime))
}

fn evaluate_vector_layer(
    layer: &VectorStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    evaluate_vector_runtime_layer(
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_vector_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn evaluate_fill_layer(
    layer: &FillStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    evaluate_vector_runtime_layer(
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_fill_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn evaluate_line_layer(
    layer: &LineStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    evaluate_vector_runtime_layer(
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_line_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn evaluate_circle_layer(
    layer: &CircleStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    evaluate_vector_runtime_layer(
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_circle_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn evaluate_heatmap_layer(
    layer: &HeatmapStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    evaluate_vector_runtime_layer(
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_heatmap_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn evaluate_fill_extrusion_layer(
    layer: &FillExtrusionStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    evaluate_vector_runtime_layer(
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_fill_extrusion_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn evaluate_symbol_layer(
    layer: &SymbolStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    evaluate_vector_runtime_layer(
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_symbol_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn evaluate_model_layer(
    layer: &ModelStyleLayer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<Box<dyn Layer>, StyleError> {
    let model = require_model_source(&layer.meta.id, &layer.source, sources)?;
    let mut runtime = ModelLayer::new(layer.meta.name.clone())
        .with_query_metadata(Some(layer.meta.id.clone()), Some(layer.source.clone()));
    apply_shared_meta(&mut runtime, &layer.meta, ctx);
    runtime.placements.extend(model.placements.iter().cloned());
    Ok(Box::new(runtime))
}

fn apply_background_to_runtime(
    layer: &BackgroundStyleLayer,
    runtime: &mut dyn Layer,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    let background = runtime
        .as_any_mut()
        .downcast_mut::<BackgroundLayer>()
        .expect("style/runtime layer mismatch: expected BackgroundLayer");
    apply_shared_meta(background, &layer.meta, ctx);
    background.set_color(layer.color.evaluate_with_context(ctx));
    Ok(())
}

fn apply_hillshade_to_runtime(
    layer: &HillshadeStyleLayer,
    runtime: &mut dyn Layer,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    let hillshade = runtime
        .as_any_mut()
        .downcast_mut::<HillshadeLayer>()
        .expect("style/runtime layer mismatch: expected HillshadeLayer");
    apply_shared_meta(hillshade, &layer.meta, ctx);
    hillshade.set_highlight_color(layer.highlight_color.evaluate_with_context(ctx));
    hillshade.set_shadow_color(layer.shadow_color.evaluate_with_context(ctx));
    hillshade.set_accent_color(layer.accent_color.evaluate_with_context(ctx));
    hillshade.set_illumination_direction_deg(
        layer.illumination_direction_deg.evaluate_with_context(ctx),
    );
    hillshade
        .set_illumination_altitude_deg(layer.illumination_altitude_deg.evaluate_with_context(ctx));
    hillshade.set_exaggeration(layer.exaggeration.evaluate_with_context(ctx));
    Ok(())
}

fn apply_raster_to_runtime(
    layer: &RasterStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    let _ = require_raster_source(&layer.meta.id, &layer.source, sources)?;
    let tile = runtime
        .as_any_mut()
        .downcast_mut::<TileLayer>()
        .expect("style/runtime layer mismatch: expected TileLayer");
    apply_shared_meta(tile, &layer.meta, ctx);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_vector_style_to_runtime(
    runtime: &mut dyn Layer,
    meta: &StyleLayerMeta,
    source_id: &str,
    source_layer: Option<&str>,
    layer_id: &str,
    style: VectorStyle,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    let vector = filtered_vector_source(meta, layer_id, source_id, source_layer, sources, ctx)?;
    let layer = runtime
        .as_any_mut()
        .downcast_mut::<VectorLayer>()
        .expect("style/runtime layer mismatch: expected VectorLayer");
    apply_shared_meta(layer, meta, ctx);
    layer.set_style(style);
    layer.set_query_metadata(Some(layer_id.to_owned()), Some(source_id.to_owned()));
    layer.set_features_with_provenance(vector.into_owned(), Vec::new());
    Ok(())
}

fn filtered_vector_source<'a>(
    meta: &StyleLayerMeta,
    layer_id: &str,
    source_id: &str,
    source_layer: Option<&str>,
    sources: &'a HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<std::borrow::Cow<'a, FeatureCollection>, StyleError> {
    let features =
        require_vector_source(layer_id, source_id, source_layer, sources, ctx.zoom as u8)?;
    let Some(filter) = meta.filter.as_ref() else {
        return Ok(features);
    };

    let filtered = features
        .features
        .iter()
        .filter(|feature| feature_matches_filter(feature, filter, ctx))
        .cloned()
        .collect();
    Ok(std::borrow::Cow::Owned(FeatureCollection {
        features: filtered,
    }))
}

/// Return whether a feature passes a style-layer filter expression at `ctx`.
pub fn feature_matches_filter(
    feature: &crate::geometry::Feature,
    filter: &BoolExpression,
    ctx: StyleEvalContext,
) -> bool {
    let expr_ctx = ExprEvalContext::with_feature(ctx.zoom, &feature.properties)
        .and_geometry(&feature.geometry);
    filter.eval(&expr_ctx)
}

fn apply_vector_to_runtime(
    layer: &VectorStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    apply_vector_style_to_runtime(
        runtime,
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_vector_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn apply_fill_to_runtime(
    layer: &FillStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    apply_vector_style_to_runtime(
        runtime,
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_fill_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn apply_line_to_runtime(
    layer: &LineStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    apply_vector_style_to_runtime(
        runtime,
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_line_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn apply_circle_to_runtime(
    layer: &CircleStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    apply_vector_style_to_runtime(
        runtime,
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_circle_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn apply_heatmap_to_runtime(
    layer: &HeatmapStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    apply_vector_style_to_runtime(
        runtime,
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_heatmap_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn apply_fill_extrusion_to_runtime(
    layer: &FillExtrusionStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    apply_vector_style_to_runtime(
        runtime,
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_fill_extrusion_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn apply_symbol_to_runtime(
    layer: &SymbolStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    apply_vector_style_to_runtime(
        runtime,
        &layer.meta,
        &layer.source,
        layer.source_layer.as_deref(),
        &layer.meta.id,
        vector_style_from_symbol_layer(layer, ctx),
        sources,
        ctx,
    )
}

fn apply_model_to_runtime(
    layer: &ModelStyleLayer,
    runtime: &mut dyn Layer,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Result<(), StyleError> {
    let model = require_model_source(&layer.meta.id, &layer.source, sources)?;
    let runtime = runtime
        .as_any_mut()
        .downcast_mut::<ModelLayer>()
        .expect("style/runtime layer mismatch: expected ModelLayer");
    apply_shared_meta(runtime, &layer.meta, ctx);
    runtime.set_query_metadata(Some(layer.meta.id.clone()), Some(layer.source.clone()));
    runtime.placements.clear();
    runtime.placements.extend(model.placements.iter().cloned());
    Ok(())
}

pub(crate) fn vector_style_from_vector_layer(
    layer: &VectorStyleLayer,
    ctx: StyleEvalContext,
) -> VectorStyle {
    let mut style = VectorStyle {
        render_mode: VectorRenderMode::Generic,
        fill_color: layer.fill_color.evaluate_with_context(ctx),
        stroke_color: layer.stroke_color.evaluate_with_context(ctx),
        stroke_width: layer.stroke_width.evaluate_with_context(ctx),
        ..VectorStyle::default()
    };
    if layer.fill_color.is_data_driven() || layer.fill_color.is_feature_state_driven() {
        style.fill_color_expr = Some(layer.fill_color.clone());
    }
    if layer.stroke_color.is_data_driven() || layer.stroke_color.is_feature_state_driven() {
        style.stroke_color_expr = Some(layer.stroke_color.clone());
    }
    if layer.stroke_width.is_data_driven() || layer.stroke_width.is_feature_state_driven() {
        style.width_expr = Some(layer.stroke_width.clone());
    }
    style.eval_zoom = ctx.zoom;
    style
}

pub(crate) fn vector_style_from_fill_layer(
    layer: &FillStyleLayer,
    ctx: StyleEvalContext,
) -> VectorStyle {
    let mut style = VectorStyle::fill(
        layer.fill_color.evaluate_with_context(ctx),
        layer.outline_color.evaluate_with_context(ctx),
        layer.outline_width.evaluate_with_context(ctx),
    );
    if layer.fill_color.is_data_driven() || layer.fill_color.is_feature_state_driven() {
        style.fill_color_expr = Some(layer.fill_color.clone());
    }
    if layer.outline_color.is_data_driven() || layer.outline_color.is_feature_state_driven() {
        style.stroke_color_expr = Some(layer.outline_color.clone());
    }
    if layer.outline_width.is_data_driven() || layer.outline_width.is_feature_state_driven() {
        style.width_expr = Some(layer.outline_width.clone());
    }
    style.eval_zoom = ctx.zoom;
    style.fill_pattern = layer.fill_pattern.clone();
    style
}

pub(crate) fn vector_style_from_line_layer(
    layer: &LineStyleLayer,
    ctx: StyleEvalContext,
) -> VectorStyle {
    let mut style = VectorStyle::line_styled(
        layer.color.evaluate_with_context(ctx),
        layer.width.evaluate_with_context(ctx),
        layer.line_cap,
        layer.line_join,
        layer.miter_limit,
        layer.dash_array.clone(),
    );
    // Carry the original expressions so tessellation can evaluate per feature.
    if layer.width.is_data_driven() || layer.width.is_feature_state_driven() {
        style.width_expr = Some(layer.width.clone());
    }
    if layer.color.is_data_driven() || layer.color.is_feature_state_driven() {
        style.stroke_color_expr = Some(layer.color.clone());
    }
    style.eval_zoom = ctx.zoom;
    style.line_gradient = layer.line_gradient.clone();
    style.line_pattern = layer.line_pattern.clone();
    style.line_casing_color = layer.casing_color;
    style.line_casing_width = layer.casing_width;
    style.line_arrow_spacing = layer.direction_arrow_spacing;
    style.line_arrow_size = layer.direction_arrow_size;
    style.line_arrow_billboard = layer.direction_arrow_billboard;
    style.line_depth_policy = layer.depth_policy;
    style
}

pub(crate) fn vector_style_from_circle_layer(
    layer: &CircleStyleLayer,
    ctx: StyleEvalContext,
) -> VectorStyle {
    let mut style = VectorStyle::circle(
        layer.color.evaluate_with_context(ctx),
        layer.radius.evaluate_with_context(ctx),
        layer.stroke_color.evaluate_with_context(ctx),
        layer.stroke_width.evaluate_with_context(ctx),
    );
    if layer.color.is_data_driven() || layer.color.is_feature_state_driven() {
        style.fill_color_expr = Some(layer.color.clone());
    }
    if layer.radius.is_data_driven() || layer.radius.is_feature_state_driven() {
        style.point_radius_expr = Some(layer.radius.clone());
    }
    if layer.stroke_color.is_data_driven() || layer.stroke_color.is_feature_state_driven() {
        style.stroke_color_expr = Some(layer.stroke_color.clone());
    }
    if layer.stroke_width.is_data_driven() || layer.stroke_width.is_feature_state_driven() {
        style.width_expr = Some(layer.stroke_width.clone());
    }
    style.eval_zoom = ctx.zoom;
    style
}

pub(crate) fn vector_style_from_heatmap_layer(
    layer: &HeatmapStyleLayer,
    ctx: StyleEvalContext,
) -> VectorStyle {
    VectorStyle::heatmap(
        layer.color.evaluate_with_context(ctx),
        layer.radius.evaluate_with_context(ctx),
        layer.intensity.evaluate_with_context(ctx),
    )
}

pub(crate) fn vector_style_from_fill_extrusion_layer(
    layer: &FillExtrusionStyleLayer,
    ctx: StyleEvalContext,
) -> VectorStyle {
    VectorStyle::fill_extrusion(
        layer.color.evaluate_with_context(ctx),
        layer.base.evaluate_with_context(ctx),
        layer.height.evaluate_with_context(ctx),
    )
}

pub(crate) fn vector_style_from_symbol_layer(
    layer: &SymbolStyleLayer,
    ctx: StyleEvalContext,
) -> VectorStyle {
    let mut style = VectorStyle::symbol(
        layer.color.evaluate_with_context(ctx),
        layer.halo_color.evaluate_with_context(ctx),
        layer.size.evaluate_with_context(ctx),
    );
    style.symbol_text_field = layer
        .text_field
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx));
    style.symbol_icon_image = layer
        .icon_image
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx));
    style.symbol_font_stack = layer.font_stack.evaluate_with_context(ctx);
    style.symbol_padding = layer.padding.evaluate_with_context(ctx);
    let shared_overlap = layer.allow_overlap.evaluate_with_context(ctx);
    style.symbol_allow_overlap = shared_overlap;
    style.symbol_text_allow_overlap = layer
        .text_allow_overlap
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx))
        .unwrap_or(shared_overlap);
    style.symbol_icon_allow_overlap = layer
        .icon_allow_overlap
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx))
        .unwrap_or(shared_overlap);
    style.symbol_text_optional = layer
        .text_optional
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx))
        .unwrap_or(false);
    style.symbol_icon_optional = layer
        .icon_optional
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx))
        .unwrap_or(false);
    style.symbol_text_ignore_placement = layer
        .text_ignore_placement
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx))
        .unwrap_or(false);
    style.symbol_icon_ignore_placement = layer
        .icon_ignore_placement
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx))
        .unwrap_or(false);
    style.symbol_text_radial_offset = layer
        .radial_offset
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx));
    style.symbol_variable_anchor_offsets = layer.variable_anchor_offsets.clone();
    style.symbol_text_anchor = layer.anchor;
    style.symbol_text_justify =
        effective_symbol_text_justify(layer.justify.evaluate_with_context(ctx), layer.anchor);
    style.symbol_text_transform = layer.transform.evaluate_with_context(ctx);
    style.symbol_text_max_width = layer
        .max_width
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx));
    style.symbol_text_line_height = layer
        .line_height
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx));
    style.symbol_text_letter_spacing = layer
        .letter_spacing
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx));
    style.symbol_icon_text_fit = layer.icon_text_fit.evaluate_with_context(ctx);
    style.symbol_icon_text_fit_padding = layer.icon_text_fit_padding;
    style.symbol_sort_key = layer
        .sort_key
        .as_ref()
        .map(|value| value.evaluate_with_context(ctx));
    style.symbol_placement = layer.placement;
    style.symbol_spacing = layer.spacing.evaluate_with_context(ctx);
    style.symbol_max_angle = layer.max_angle.evaluate_with_context(ctx);
    style.symbol_keep_upright = layer.keep_upright.evaluate_with_context(ctx);
    style.symbol_anchors = effective_symbol_anchor_order(
        layer.anchor,
        &layer.variable_anchors,
        layer.variable_anchor_offsets.as_deref(),
    );
    style.symbol_writing_mode = layer.writing_mode;
    style.symbol_offset = layer.offset;
    style
}

fn effective_symbol_anchor_order(
    anchor: SymbolAnchor,
    variable_anchors: &[SymbolAnchor],
    variable_anchor_offsets: Option<&[(SymbolAnchor, [f32; 2])]>,
) -> Vec<SymbolAnchor> {
    if let Some(anchor_offsets) = variable_anchor_offsets {
        return anchor_offsets.iter().map(|(anchor, _)| *anchor).collect();
    }
    if variable_anchors.is_empty() {
        vec![anchor]
    } else {
        variable_anchors.to_vec()
    }
}

// -------------------------------------------------------------------------
// Full-context variants for feature-state-driven paint resolution.
//
// Each function mirrors its `vector_style_from_*` counterpart but accepts a
// `StyleEvalContextFull` and calls `evaluate_with_full_context` so that
// `StyleValue::FeatureState` variants resolve against the per-feature state
// map instead of always returning the fallback.
//
// These are used by the public `resolve_style_with_feature_state` entry
// point when the engine needs to re-evaluate a layer's paint properties for
// a single feature whose state changed (e.g. hover on / hover off).
// -------------------------------------------------------------------------

/// Resolve a [`FillStyleLayer`]'s paint properties with per-feature state.
pub fn fill_style_with_state(
    layer: &FillStyleLayer,
    ctx: &StyleEvalContextFull<'_>,
) -> VectorStyle {
    let mut style = VectorStyle::fill(
        layer.fill_color.evaluate_with_full_context(ctx),
        layer.outline_color.evaluate_with_full_context(ctx),
        layer.outline_width.evaluate_with_full_context(ctx),
    );
    style.fill_pattern = layer.fill_pattern.clone();
    style
}

/// Resolve a [`LineStyleLayer`]'s paint properties with per-feature state.
pub fn line_style_with_state(
    layer: &LineStyleLayer,
    ctx: &StyleEvalContextFull<'_>,
) -> VectorStyle {
    let mut style = VectorStyle::line_styled(
        layer.color.evaluate_with_full_context(ctx),
        layer.width.evaluate_with_full_context(ctx),
        layer.line_cap,
        layer.line_join,
        layer.miter_limit,
        layer.dash_array.clone(),
    );
    style.line_gradient = layer.line_gradient.clone();
    style.line_pattern = layer.line_pattern.clone();
    style.line_casing_color = layer.casing_color;
    style.line_casing_width = layer.casing_width;
    style.line_arrow_spacing = layer.direction_arrow_spacing;
    style.line_arrow_size = layer.direction_arrow_size;
    style.line_arrow_billboard = layer.direction_arrow_billboard;
    style.line_depth_policy = layer.depth_policy;
    style
}

/// Resolve a [`CircleStyleLayer`]'s paint properties with per-feature state.
pub fn circle_style_with_state(
    layer: &CircleStyleLayer,
    ctx: &StyleEvalContextFull<'_>,
) -> VectorStyle {
    VectorStyle::circle(
        layer.color.evaluate_with_full_context(ctx),
        layer.radius.evaluate_with_full_context(ctx),
        layer.stroke_color.evaluate_with_full_context(ctx),
        layer.stroke_width.evaluate_with_full_context(ctx),
    )
}

/// Resolve a [`HeatmapStyleLayer`]'s paint properties with per-feature state.
pub fn heatmap_style_with_state(
    layer: &HeatmapStyleLayer,
    ctx: &StyleEvalContextFull<'_>,
) -> VectorStyle {
    VectorStyle::heatmap(
        layer.color.evaluate_with_full_context(ctx),
        layer.radius.evaluate_with_full_context(ctx),
        layer.intensity.evaluate_with_full_context(ctx),
    )
}

/// Resolve a [`FillExtrusionStyleLayer`]'s paint properties with per-feature state.
pub fn fill_extrusion_style_with_state(
    layer: &FillExtrusionStyleLayer,
    ctx: &StyleEvalContextFull<'_>,
) -> VectorStyle {
    VectorStyle::fill_extrusion(
        layer.color.evaluate_with_full_context(ctx),
        layer.base.evaluate_with_full_context(ctx),
        layer.height.evaluate_with_full_context(ctx),
    )
}

/// Resolve a [`VectorStyleLayer`]'s paint properties with per-feature state.
pub fn vector_style_with_state(
    layer: &VectorStyleLayer,
    ctx: &StyleEvalContextFull<'_>,
) -> VectorStyle {
    VectorStyle {
        render_mode: VectorRenderMode::Generic,
        fill_color: layer.fill_color.evaluate_with_full_context(ctx),
        stroke_color: layer.stroke_color.evaluate_with_full_context(ctx),
        stroke_width: layer.stroke_width.evaluate_with_full_context(ctx),
        ..VectorStyle::default()
    }
}

/// Resolve a [`SymbolStyleLayer`]'s paint properties with per-feature state.
///
/// Layout properties that do not have `FeatureState` variants (anchors,
/// placement mode, writing mode, etc.) resolve identically to the zoom-only
/// path and are included for completeness.
pub fn symbol_style_with_state(
    layer: &SymbolStyleLayer,
    ctx: &StyleEvalContextFull<'_>,
) -> VectorStyle {
    let base = ctx.to_base();
    let mut style = VectorStyle::symbol(
        layer.color.evaluate_with_full_context(ctx),
        layer.halo_color.evaluate_with_full_context(ctx),
        layer.size.evaluate_with_full_context(ctx),
    );
    // Text / icon fields -- use full context so feature-state can toggle
    // text-field or icon-image dynamically if desired.
    style.symbol_text_field = layer
        .text_field
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx));
    style.symbol_icon_image = layer
        .icon_image
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx));
    style.symbol_font_stack = layer.font_stack.evaluate_with_full_context(ctx);
    style.symbol_padding = layer.padding.evaluate_with_full_context(ctx);
    let shared_overlap = layer.allow_overlap.evaluate_with_full_context(ctx);
    style.symbol_allow_overlap = shared_overlap;
    style.symbol_text_allow_overlap = layer
        .text_allow_overlap
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx))
        .unwrap_or(shared_overlap);
    style.symbol_icon_allow_overlap = layer
        .icon_allow_overlap
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx))
        .unwrap_or(shared_overlap);
    style.symbol_text_optional = layer
        .text_optional
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx))
        .unwrap_or(false);
    style.symbol_icon_optional = layer
        .icon_optional
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx))
        .unwrap_or(false);
    style.symbol_text_ignore_placement = layer
        .text_ignore_placement
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx))
        .unwrap_or(false);
    style.symbol_icon_ignore_placement = layer
        .icon_ignore_placement
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx))
        .unwrap_or(false);
    style.symbol_text_radial_offset = layer
        .radial_offset
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx));
    style.symbol_variable_anchor_offsets = layer.variable_anchor_offsets.clone();
    style.symbol_text_anchor = layer.anchor;
    style.symbol_text_justify =
        effective_symbol_text_justify(layer.justify.evaluate_with_context(base), layer.anchor);
    style.symbol_text_transform = layer.transform.evaluate_with_full_context(ctx);
    style.symbol_text_max_width = layer
        .max_width
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx));
    style.symbol_text_line_height = layer
        .line_height
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx));
    style.symbol_text_letter_spacing = layer
        .letter_spacing
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx));
    style.symbol_icon_text_fit = layer.icon_text_fit.evaluate_with_full_context(ctx);
    style.symbol_icon_text_fit_padding = layer.icon_text_fit_padding;
    style.symbol_sort_key = layer
        .sort_key
        .as_ref()
        .map(|v| v.evaluate_with_full_context(ctx));
    style.symbol_placement = layer.placement;
    style.symbol_spacing = layer.spacing.evaluate_with_full_context(ctx);
    style.symbol_max_angle = layer.max_angle.evaluate_with_full_context(ctx);
    style.symbol_keep_upright = layer.keep_upright.evaluate_with_full_context(ctx);
    style.symbol_anchors = effective_symbol_anchor_order(
        layer.anchor,
        &layer.variable_anchors,
        layer.variable_anchor_offsets.as_deref(),
    );
    style.symbol_writing_mode = layer.writing_mode;
    style.symbol_offset = layer.offset;
    style
}

// MapLibre treats `text-justify: auto` as "match the effective anchor" for
// point labels. The engine does not yet run full text shaping, but deriving the
// effective justification here preserves the requested style state for future
// shaping work and keeps it consistent with the chosen anchor defaults.
fn effective_symbol_text_justify(
    justify: SymbolTextJustify,
    anchor: SymbolAnchor,
) -> SymbolTextJustify {
    match justify {
        SymbolTextJustify::Auto => anchor_justification(anchor),
        explicit => explicit,
    }
}

fn anchor_justification(anchor: SymbolAnchor) -> SymbolTextJustify {
    match anchor {
        SymbolAnchor::Left | SymbolAnchor::TopLeft | SymbolAnchor::BottomLeft => {
            SymbolTextJustify::Left
        }
        SymbolAnchor::Right | SymbolAnchor::TopRight | SymbolAnchor::BottomRight => {
            SymbolTextJustify::Right
        }
        _ => SymbolTextJustify::Center,
    }
}

pub(crate) fn apply_shared_meta(
    layer: &mut dyn Layer,
    meta: &StyleLayerMeta,
    ctx: StyleEvalContext,
) {
    layer.set_visible(meta.visible_in_context(ctx));
    layer.set_opacity(meta.opacity.evaluate_with_context(ctx));
}

fn require_raster_source<'a>(
    layer_id: &str,
    source_id: &str,
    sources: &'a HashMap<StyleSourceId, StyleSource>,
) -> Result<(&'a RasterSourceFactory, usize, &'a TileSelectionConfig), StyleError> {
    let Some(source) = sources.get(source_id) else {
        return Err(StyleError::MissingSource(source_id.to_owned()));
    };
    match source {
        StyleSource::Raster(raster) => {
            Ok((&raster.factory, raster.cache_capacity, &raster.selection))
        }
        StyleSource::Image(image) => Ok((&image.factory, image.cache_capacity, &image.selection)),
        other => Err(StyleError::SourceKindMismatch {
            layer_id: layer_id.to_owned(),
            source_id: source_id.to_owned(),
            expected: "raster|image",
            actual: other.kind_name(),
        }),
    }
}

/// Try to resolve a video or canvas source for a raster-type style layer.
///
/// Returns `Some(DynamicImageOverlayLayer)` if the referenced source is a
/// `Video` or `Canvas` variant.  Returns `None` if the source is a normal
/// raster/image source (caller should fall through to `require_raster_source`).
pub(crate) fn try_dynamic_overlay_from_source(
    layer_name: &str,
    source_id: &str,
    sources: &HashMap<StyleSourceId, StyleSource>,
    ctx: StyleEvalContext,
) -> Option<Result<Box<dyn Layer>, StyleError>> {
    let source = sources.get(source_id)?;
    match source {
        StyleSource::Video(video) => {
            let provider = (video.factory)();
            let mut layer =
                DynamicImageOverlayLayer::new(layer_name.to_owned(), video.coordinates, provider);
            layer.set_opacity(ctx.zoom.fract()); // placeholder; real opacity comes from apply_shared_meta
            Some(Ok(Box::new(layer)))
        }
        StyleSource::Canvas(canvas) => {
            let provider = (canvas.factory)();
            let mut layer =
                DynamicImageOverlayLayer::new(layer_name.to_owned(), canvas.coordinates, provider);
            layer.set_opacity(ctx.zoom.fract());
            Some(Ok(Box::new(layer)))
        }
        _ => None,
    }
}

fn require_vector_source<'a>(
    layer_id: &str,
    source_id: &str,
    source_layer: Option<&str>,
    sources: &'a HashMap<StyleSourceId, StyleSource>,
    zoom: u8,
) -> Result<Cow<'a, FeatureCollection>, StyleError> {
    let Some(source) = sources.get(source_id) else {
        return Err(StyleError::MissingSource(source_id.to_owned()));
    };
    match source {
        StyleSource::GeoJson(source) => Ok(source.features_at_zoom(zoom)),
        StyleSource::VectorTile(source) => {
            if let Some(source_layer) = source_layer {
                source
                    .source_layer(source_layer)
                    .map(Cow::Borrowed)
                    .ok_or_else(|| StyleError::MissingSourceLayer {
                        layer_id: layer_id.to_owned(),
                        source_id: source_id.to_owned(),
                        source_layer: source_layer.to_owned(),
                    })
            } else {
                Ok(Cow::Borrowed(&source.data))
            }
        }
        other => Err(StyleError::SourceKindMismatch {
            layer_id: layer_id.to_owned(),
            source_id: source_id.to_owned(),
            expected: "geojson|vector",
            actual: other.kind_name(),
        }),
    }
}

fn require_model_source<'a>(
    layer_id: &str,
    source_id: &str,
    sources: &'a HashMap<StyleSourceId, StyleSource>,
) -> Result<&'a ModelSource, StyleError> {
    let Some(source) = sources.get(source_id) else {
        return Err(StyleError::MissingSource(source_id.to_owned()));
    };
    match source {
        StyleSource::Model(model) => Ok(model),
        other => Err(StyleError::SourceKindMismatch {
            layer_id: layer_id.to_owned(),
            source_id: source_id.to_owned(),
            expected: "model",
            actual: other.kind_name(),
        }),
    }
}
