//! Vector render style, paint aliases, and per-feature style evaluation.

use super::*;

// ---------------------------------------------------------------------------
// Pattern image
// ---------------------------------------------------------------------------

/// An RGBA8 pattern image used for fill-pattern and line-pattern rendering.
///
/// The image is stored as a flat `Vec<u8>` in row-major RGBA order
/// (`width × height × 4` bytes).  Typically shared via `Arc<PatternImage>`
/// so the same image can be referenced by the style, the engine mesh
/// data, and the renderer without cloning pixel data.
#[derive(Debug, Clone)]
pub struct PatternImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Pixel data in RGBA8 format (`width * height * 4` bytes).
    pub data: Vec<u8>,
}

impl PatternImage {
    /// Create a new pattern image from raw RGBA8 pixel data.
    ///
    /// # Panics
    ///
    /// Panics if `data.len() != width * height * 4`.
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Self {
        assert_eq!(
            data.len(),
            (width * height * 4) as usize,
            "RGBA8 data length must be width × height × 4"
        );
        Self {
            width,
            height,
            data,
        }
    }
}

/// High-level vector rendering family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VectorRenderMode {
    /// Generic tessellation that renders polygons, lines, and points.
    #[default]
    Generic,
    /// Polygon fills.
    Fill,
    /// Line-only rendering.
    Line,
    /// Point circles.
    Circle,
    /// Point heatmap blobs.
    Heatmap,
    /// Polygon extrusion into simple 3D prisms.
    FillExtrusion,
    /// Basic point symbols rendered as simple haloed markers.
    Symbol,
}

impl VectorRenderMode {
    /// Whether this render mode should be draped onto terrain via
    /// render-to-texture when terrain is active.
    ///
    /// Fill and line layers are draped; 3-D and screen-space layers
    /// (fill-extrusion, circle, heatmap, symbol) render directly into the
    /// scene.
    pub fn is_draped(self) -> bool {
        matches!(self, Self::Fill | Self::Line | Self::Generic)
    }
}

/// How vector feature Z values interact with terrain during draping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VectorElevationMode {
    /// Set each coordinate altitude to the sampled terrain elevation.
    #[default]
    Ground,
    /// Preserve source coordinate altitudes exactly.
    Source,
    /// Add the source coordinate altitude as an offset above sampled terrain.
    RelativeToGround,
}

impl VectorElevationMode {
    pub(super) fn from_property_value(value: &PropertyValue) -> Option<Self> {
        match value {
            PropertyValue::String(value) => Self::from_property_str(value),
            _ => None,
        }
    }

    fn from_property_str(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "ground" | "terrain" | "clamp" | "clamped" | "drape" | "draped" | "flat" => {
                Some(Self::Ground)
            }
            "source" | "absolute" | "preserve" | "preserved" | "none" => Some(Self::Source),
            "relative_to_ground" | "relative-to-ground" | "relative" | "ground_relative"
            | "terrain_relative" | "offset" => Some(Self::RelativeToGround),
            _ => None,
        }
    }
}

/// Line cap style — how the endpoints of a line are drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LineCap {
    /// Flat cut at the endpoint (default).
    #[default]
    Butt,
    /// Semicircular cap extending half-width beyond the endpoint.
    Round,
    /// Square cap extending half-width beyond the endpoint.
    Square,
}

/// Line join style — how adjacent segments of a line are connected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LineJoin {
    /// Sharp corner extended along the bisector, falling back to bevel
    /// when the miter ratio exceeds [`VectorStyle::miter_limit`].
    #[default]
    Miter,
    /// Flat diagonal cut at the outer bend.
    Bevel,
    /// Rounded arc at the outer bend.
    Round,
}

/// Unit used to interpret [`VectorStyle::stroke_width`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LineWidthUnit {
    /// Width uses the camera's logical-pixel scale at the view center.
    #[default]
    Pixels,
    /// Width is measured in ground metres in the line's local tangent plane.
    Metres,
}

/// Maximum number of alternating dash/gap lengths in one GPU line pattern.
pub const MAX_LINE_DASH_ENTRIES: usize = 8;

/// Validation error for a GPU line dash pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum LineDashError {
    /// A pattern needs 2, 4, 6 or 8 alternating lengths.
    #[error("line dash pattern must have an even length between 2 and 8")]
    InvalidLength,
    /// Pattern entries must be finite and strictly positive.
    #[error("line dash lengths must be finite and positive")]
    InvalidLengthValue,
}

pub(super) fn validate_line_dash(pattern: &[f32]) -> Result<(), LineDashError> {
    if !(2..=MAX_LINE_DASH_ENTRIES).contains(&pattern.len()) || !pattern.len().is_multiple_of(2) {
        return Err(LineDashError::InvalidLength);
    }
    if pattern
        .iter()
        .any(|length| !length.is_finite() || *length <= 0.0)
    {
        return Err(LineDashError::InvalidLengthValue);
    }
    Ok(())
}

/// Feature paint expression that evaluates to linear RGBA.
pub type Paint = Expression<[f32; 4]>;
/// Feature paint expression that evaluates to line width.
pub type Width = Expression<f32>;
/// Feature paint expression that evaluates to opacity in `[0, 1]`.
pub type Opacity = Expression<f32>;

/// Tile-owned provenance for a vector feature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatureProvenance {
    /// Source-layer name, when known.
    pub source_layer: Option<String>,
    /// Actual tile that supplied this feature.
    pub source_tile: Option<TileId>,
}

/// Style parameters for rendering a vector layer.
#[derive(Debug, Clone)]
pub struct VectorStyle {
    /// Active render family.
    pub render_mode: VectorRenderMode,
    /// Default feature elevation behavior when draping onto terrain.
    pub elevation_mode: VectorElevationMode,
    /// Extra vertical offset in meters for ground-relative vector geometry.
    ///
    /// This is applied to [`VectorElevationMode::Ground`] and
    /// [`VectorElevationMode::RelativeToGround`] after terrain or flat-map
    /// clamping. Use a small positive value to keep draped lines/fills above
    /// basemap tiles or terrain in pitched 3D views.
    pub elevation_offset: f32,
    /// Optional feature property name used to override [`elevation_mode`](Self::elevation_mode).
    ///
    /// When present on a feature, string values such as `ground`, `source`,
    /// and `relative_to_ground` select the per-feature mode. Missing or
    /// unrecognized properties are ignored and the layer default is used.
    pub elevation_mode_property: Option<String>,
    /// Fill colour in linear RGBA (each component in `0..=1`).
    pub fill_color: [f32; 4],
    /// Stroke (outline) colour in linear RGBA (each component in `0..=1`).
    pub stroke_color: [f32; 4],
    /// Stroke width, interpreted by [`line_width_unit`](Self::line_width_unit).
    pub stroke_width: f32,
    /// Unit for stroke widths. Pixel widths are view-invariant; metre widths
    /// are projected from ground units during tessellation.
    pub line_width_unit: LineWidthUnit,
    /// Point/circle radius in pixels.
    pub point_radius: f32,
    /// Line cap style.
    pub line_cap: LineCap,
    /// Line join style.
    pub line_join: LineJoin,
    /// Miter limit ratio — when the miter length exceeds `miter_limit *
    /// stroke_width`, a miter join falls back to bevel.  Default 2.0
    /// (matching MapLibre / Mapbox).
    pub miter_limit: f32,
    /// Optional even-length dash pattern `[dash, gap, …]` in screen pixels.
    /// Up to eight positive lengths are supported and the sequence repeats.
    /// With [`LineCap::Round`], short dash lengths produce dots.
    pub dash_array: Option<Vec<f32>>,
    /// Optional outer line casing colour in linear RGBA. The casing is
    /// tessellated behind the main stroke using the same cap, join, and dash
    /// settings.
    pub line_casing_color: Option<[f32; 4]>,
    /// Additional casing half-width in pixels, beyond the main stroke.
    pub line_casing_width: f32,
    /// Spacing between direction arrowheads in logical pixels; zero disables them.
    pub line_arrow_spacing: f32,
    /// Direction arrowhead length in logical pixels; zero disables them.
    pub line_arrow_size: f32,
    /// Render direction arrowheads as screen-facing triangles rather than
    /// ground-plane geometry.
    pub line_arrow_billboard: bool,
    /// Depth behavior for line geometry in renderer integrations.
    pub line_depth_policy: OverlayDepthPolicy,
    /// Signed line-flow speed in projected metres per second. Positive values
    /// move dashes in the line's forward direction; zero disables animation.
    pub line_flow_speed_mps: f32,
    /// Heatmap radius in pixels.
    pub heatmap_radius: f32,
    /// Heatmap intensity multiplier.
    pub heatmap_intensity: f32,
    /// Extrusion base height in meters.
    pub extrusion_base: f32,
    /// Extrusion height in meters.
    pub extrusion_height: f32,
    /// Symbol size in pixels.
    pub symbol_size: f32,
    /// Symbol halo colour in linear RGBA.
    pub symbol_halo_color: [f32; 4],
    /// Feature property used for text labels.
    pub symbol_text_field: Option<String>,
    /// Optional icon image id for point symbols.
    pub symbol_icon_image: Option<String>,
    /// Font stack used for glyph dependency requests.
    pub symbol_font_stack: String,
    /// Collision padding in pixels.
    pub symbol_padding: f32,
    /// Shared overlap fallback for simplified callers.
    ///
    /// Mapbox and MapLibre distinguish text and icon overlap flags. The engine
    /// keeps this field as a shared default for existing call sites, while the
    /// more specific text/icon flags below let symbol candidates apply closer
    /// spec behavior.
    pub symbol_allow_overlap: bool,
    /// Whether text is allowed to overlap other placed symbols.
    pub symbol_text_allow_overlap: bool,
    /// Whether icons are allowed to overlap other placed symbols.
    pub symbol_icon_allow_overlap: bool,
    /// Whether text may be dropped while keeping the icon.
    pub symbol_text_optional: bool,
    /// Whether the icon may be dropped while keeping the text.
    pub symbol_icon_optional: bool,
    /// Whether text may be placed without blocking later symbols.
    pub symbol_text_ignore_placement: bool,
    /// Whether icons may be placed without blocking later symbols.
    pub symbol_icon_ignore_placement: bool,
    /// Default anchor when variable anchors are not in use.
    pub symbol_text_anchor: SymbolAnchor,
    /// Effective horizontal justification for the current label.
    pub symbol_text_justify: SymbolTextJustify,
    /// Text transformation applied before measurement and placement.
    pub symbol_text_transform: SymbolTextTransform,
    /// Maximum point-label width in symbol-size units before wrapping.
    ///
    /// This is the engine's simplified `text-max-width` representation. It is
    /// currently used to estimate wrapped placeholder text boxes for point
    /// labels, which improves collision and sizing behavior before full glyph
    /// shaping is in place.
    pub symbol_text_max_width: Option<f32>,
    /// Preferred line height for wrapped text in text-size units.
    ///
    /// The engine uses this in its simplified wrapped text-box estimate so
    /// placeholder label height follows the style more closely even before full
    /// glyph shaping is implemented.
    pub symbol_text_line_height: Option<f32>,
    /// Extra spacing between adjacent glyphs in text-size units.
    ///
    /// The engine applies this to its placeholder text width estimate so label
    /// collisions and wrapping react to `text-letter-spacing` before full glyph
    /// shaping exists.
    pub symbol_text_letter_spacing: Option<f32>,
    /// Icon sizing mode relative to label text.
    pub symbol_icon_text_fit: SymbolIconTextFit,
    /// Padding applied when fitting the icon around text.
    pub symbol_icon_text_fit_padding: [f32; 4],
    /// Placement priority for symbol ordering.
    ///
    /// Lower sort keys are placed first, matching Mapbox and MapLibre's
    /// `symbol-sort-key` semantics. `None` preserves source order when the
    /// style does not request explicit symbol ordering.
    pub symbol_sort_key: Option<f32>,
    /// Preferred variable anchors in priority order.
    pub symbol_anchors: Vec<SymbolAnchor>,
    /// Whether symbols are anchored on points or along lines.
    pub symbol_placement: SymbolPlacement,
    /// Preferred spacing between repeated line-placed symbols in pixels.
    ///
    /// Mapbox and MapLibre interpret this during tile-space symbol layout.
    /// The engine currently uses it as an approximate world-space spacing for
    /// repeated line anchors until full line-shaped symbol layout is in place.
    pub symbol_spacing: f32,
    /// Maximum cumulative turn angle tolerated for a line-placed label.
    ///
    /// The current implementation applies this as a simplified readability
    /// check over the retained line window around each anchor. It is not yet a
    /// full reproduction of Mapbox or MapLibre's sliding-window angle logic,
    /// but it prevents labels from being emitted on the sharpest bends.
    pub symbol_max_angle: f32,
    /// Whether line-placed text should be flipped to remain upright.
    ///
    /// Mapbox and MapLibre use this to avoid upside-down line labels. The
    /// engine currently applies it by normalizing line-anchor rotation into an
    /// upright range before placement.
    pub symbol_keep_upright: bool,
    /// Radial text offset measured in symbol-size units.
    ///
    /// The full style spec defines this in EM-like text units. The engine uses
    /// the current symbol size as the scale factor so anchored labels can move
    /// outward in the requested direction without waiting for full glyph
    /// shaping metrics.
    pub symbol_text_radial_offset: Option<f32>,
    /// Explicit per-anchor offsets for variable anchor placement.
    ///
    /// This is the engine's simplified representation of
    /// `text-variable-anchor-offset`. Values are stored in symbol-size units and
    /// resolved for the selected anchor during placement.
    pub symbol_variable_anchor_offsets: Option<Vec<(SymbolAnchor, [f32; 2])>>,
    /// Writing mode for symbol text.
    pub symbol_writing_mode: SymbolWritingMode,
    /// Pixel-space symbol offset.
    pub symbol_offset: [f32; 2],
    /// Fill-layer pixel translate offset `[tx, ty]`.
    pub fill_translate: [f32; 2],
    /// Fill-layer opacity (separate from vertex alpha).
    pub fill_opacity: f32,
    /// Whether fill edges should be antialiased.
    pub fill_antialias: bool,
    /// Optional distinct outline color in linear RGBA.
    /// When `None`, outline uses `stroke_color`.
    pub fill_outline_color: Option<[f32; 4]>,

    /// Optional fill pattern image.
    ///
    /// When set, the fill is rendered with a repeating pattern texture
    /// instead of a solid colour.  The pattern repeats in world space
    /// with one pattern pixel mapping to approximately one meter,
    /// matching MapLibre / Mapbox `fill-pattern` semantics.
    pub fill_pattern: Option<Arc<PatternImage>>,

    /// Optional line pattern image.
    ///
    /// When set, the line is rendered with a repeating pattern texture
    /// instead of a solid colour.  The pattern maps along the line
    /// centreline (U axis, distance / pattern width) and across the line
    /// width (V axis, 0 at left edge → 1 at right edge), matching
    /// MapLibre / Mapbox `line-pattern` semantics.
    pub line_pattern: Option<Arc<PatternImage>>,

    // -- Data-driven expression overrides ---------------------------------
    /// Optional data-driven width expression.
    ///
    /// When present and [`Expression::is_data_driven`] returns `true`,
    /// [`VectorLayer::tessellate`] evaluates the expression per feature
    /// instead of using the single `stroke_width` value for every feature.
    pub width_expr: Option<Expression<f32>>,
    /// Optional data-driven fill-color expression.
    pub fill_color_expr: Option<Expression<[f32; 4]>>,
    /// Optional data-driven stroke-color expression.
    ///
    /// Same semantics as `width_expr`: when data-driven, colour is resolved
    /// per feature during tessellation.
    pub stroke_color_expr: Option<Expression<[f32; 4]>>,
    /// Optional data-driven point/circle-radius expression.
    pub point_radius_expr: Option<Expression<f32>>,
    /// Optional per-feature opacity multiplier for vector paint.
    ///
    /// Values are clamped to `[0, 1]`; invalid non-finite values resolve to
    /// zero opacity. Feature opacity multiplies the alpha of fill, stroke,
    /// casing, and symbol colours.
    pub opacity_expr: Option<Expression<f32>>,
    /// Zoom level captured at style-evaluation time.
    ///
    /// Needed to build a per-feature [`ExprEvalContext`] during tessellation
    /// so that zoom-dependent stops still resolve correctly.
    pub eval_zoom: f32,

    // -- Line gradient -------------------------------------------------------
    /// Optional colour ramp evaluated along the polyline centreline.
    ///
    /// When set, the tessellator overrides per-vertex colours with the
    /// gradient evaluated at each vertex's normalized distance `[0, 1]`
    /// along the feature.  This replicates MapLibre / Mapbox's
    /// `line-gradient` property.
    pub line_gradient: Option<ColorRamp>,
}

impl Default for VectorStyle {
    fn default() -> Self {
        Self {
            render_mode: VectorRenderMode::Generic,
            elevation_mode: VectorElevationMode::Ground,
            elevation_offset: 0.0,
            elevation_mode_property: Some("elevation_mode".into()),
            fill_color: [0.2, 0.5, 0.8, 0.5],
            stroke_color: [0.0, 0.0, 0.0, 1.0],
            stroke_width: 2.0,
            line_width_unit: LineWidthUnit::Pixels,
            point_radius: 6.0,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Miter,
            miter_limit: 2.0,
            dash_array: None,
            line_casing_color: None,
            line_casing_width: 0.0,
            line_arrow_spacing: 0.0,
            line_arrow_size: 0.0,
            line_arrow_billboard: false,
            line_depth_policy: OverlayDepthPolicy::DepthTest,
            line_flow_speed_mps: 0.0,
            heatmap_radius: 18.0,
            heatmap_intensity: 1.0,
            extrusion_base: 0.0,
            extrusion_height: 30.0,
            symbol_size: 10.0,
            symbol_halo_color: [1.0, 1.0, 1.0, 0.85],
            symbol_text_field: None,
            symbol_icon_image: None,
            symbol_font_stack: "Noto Sans Regular".into(),
            symbol_padding: 2.0,
            symbol_allow_overlap: false,
            symbol_text_allow_overlap: false,
            symbol_icon_allow_overlap: false,
            symbol_text_optional: false,
            symbol_icon_optional: false,
            symbol_text_ignore_placement: false,
            symbol_icon_ignore_placement: false,
            symbol_text_anchor: SymbolAnchor::Center,
            symbol_text_justify: SymbolTextJustify::Auto,
            symbol_text_transform: SymbolTextTransform::None,
            symbol_text_max_width: None,
            symbol_text_line_height: None,
            symbol_text_letter_spacing: None,
            symbol_icon_text_fit: SymbolIconTextFit::None,
            symbol_icon_text_fit_padding: [0.0, 0.0, 0.0, 0.0],
            symbol_sort_key: None,
            symbol_anchors: vec![SymbolAnchor::Center],
            symbol_placement: SymbolPlacement::Point,
            symbol_spacing: 250.0,
            symbol_max_angle: 45.0,
            symbol_keep_upright: true,
            symbol_text_radial_offset: None,
            symbol_variable_anchor_offsets: None,
            symbol_writing_mode: SymbolWritingMode::Horizontal,
            symbol_offset: [0.0, 0.0],
            fill_translate: [0.0, 0.0],
            fill_opacity: 1.0,
            fill_antialias: true,
            fill_outline_color: None,
            fill_pattern: None,
            line_pattern: None,
            width_expr: None,
            fill_color_expr: None,
            stroke_color_expr: None,
            point_radius_expr: None,
            opacity_expr: None,
            eval_zoom: 0.0,
            line_gradient: None,
        }
    }
}

impl VectorStyle {
    /// Use a validated repeating dash/gap sequence in logical screen pixels.
    pub fn with_dash(mut self, pattern: &[f32]) -> Result<Self, LineDashError> {
        validate_line_dash(pattern)?;
        self.dash_array = Some(pattern.to_vec());
        Ok(self)
    }

    /// Interpret the stroke width as ground metres rather than pixels.
    pub fn with_line_width_metres(mut self, width_metres: f32) -> Self {
        self.stroke_width = width_metres;
        self.line_width_unit = LineWidthUnit::Metres;
        self
    }

    /// Animate the dash sequence at a signed speed in projected metres/second.
    pub fn with_flow_speed(mut self, speed_metres_per_second: f32) -> Self {
        self.line_flow_speed_mps = if speed_metres_per_second.is_finite() {
            speed_metres_per_second
        } else {
            log::warn!("non-finite vector line flow speed; disabling animation");
            0.0
        };
        self
    }

    /// Set the feature-driven stroke paint expression.
    pub fn with_stroke_paint(mut self, paint: Paint) -> Self {
        self.stroke_color_expr = Some(paint);
        self
    }

    /// Set the feature-driven line width expression.
    pub fn with_width(mut self, width: Width) -> Self {
        self.width_expr = Some(width);
        self
    }

    /// Set a feature-driven opacity expression.
    pub fn with_opacity(mut self, opacity: Opacity) -> Self {
        self.opacity_expr = Some(opacity);
        self
    }

    /// Return a copy with an outer casing drawn behind the line stroke.
    ///
    /// `additional_width_pixels` is added on each side of the main stroke.
    pub fn with_line_casing(
        mut self,
        color: impl Into<LinearRgba>,
        additional_width_pixels: f32,
    ) -> Self {
        self.line_casing_color = Some(color.into().to_array());
        self.line_casing_width = additional_width_pixels.max(0.0);
        self
    }

    /// Return a copy with repeated arrowheads following line direction.
    ///
    /// Both spacing and size are logical screen pixels and are converted using the
    /// active view's metres-per-pixel value during engine tessellation.
    pub fn with_direction_arrows(mut self, spacing_pixels: f32, size_pixels: f32) -> Self {
        self.line_arrow_spacing = spacing_pixels.max(0.0);
        self.line_arrow_size = size_pixels.max(0.0);
        self
    }

    /// Render direction arrows as screen-facing triangles. Ground-plane
    /// arrows remain the default.
    pub fn with_screen_facing_direction_arrows(mut self) -> Self {
        self.line_arrow_billboard = true;
        self
    }

    /// Set how this line layer interacts with scene depth.
    pub fn with_depth_policy(mut self, policy: OverlayDepthPolicy) -> Self {
        self.line_depth_policy = policy;
        self
    }

    /// Return a copy of this style with a ground-relative elevation offset in meters.
    pub fn with_elevation_offset(mut self, offset_meters: f32) -> Self {
        self.elevation_offset = offset_meters;
        self
    }

    /// Convenience constructor for fill rendering.
    pub fn fill(
        fill_color: impl Into<LinearRgba>,
        outline_color: impl Into<LinearRgba>,
        outline_width: f32,
    ) -> Self {
        Self {
            render_mode: VectorRenderMode::Fill,
            fill_color: fill_color.into().to_array(),
            stroke_color: outline_color.into().to_array(),
            stroke_width: outline_width,
            ..Self::default()
        }
    }

    /// Fill rendering with a repeating pattern texture.
    ///
    /// The pattern overrides `fill_color` — the fragment shader samples
    /// the pattern image instead of using a solid colour.
    pub fn fill_pattern(pattern: Arc<PatternImage>) -> Self {
        Self {
            render_mode: VectorRenderMode::Fill,
            fill_pattern: Some(pattern),
            ..Self::default()
        }
    }

    /// Line rendering with a repeating pattern texture.
    ///
    /// The pattern maps along the line centreline and across its width.
    /// The fragment shader samples the pattern image instead of using a
    /// solid colour, matching MapLibre / Mapbox `line-pattern` semantics.
    pub fn line_pattern(width: f32, pattern: Arc<PatternImage>) -> Self {
        Self {
            render_mode: VectorRenderMode::Line,
            stroke_width: width,
            line_pattern: Some(pattern),
            ..Self::default()
        }
    }

    /// Convenience constructor for line rendering.
    pub fn line(color: impl Into<LinearRgba>, width: f32) -> Self {
        Self {
            render_mode: VectorRenderMode::Line,
            stroke_color: color.into().to_array(),
            stroke_width: width,
            ..Self::default()
        }
    }

    /// Line rendering with explicit cap, join, and miter limit.
    pub fn line_styled(
        color: impl Into<LinearRgba>,
        width: f32,
        cap: LineCap,
        join: LineJoin,
        miter_limit: f32,
        dash_array: Option<Vec<f32>>,
    ) -> Self {
        Self {
            render_mode: VectorRenderMode::Line,
            stroke_color: color.into().to_array(),
            stroke_width: width,
            line_cap: cap,
            line_join: join,
            miter_limit,
            dash_array,
            ..Self::default()
        }
    }

    /// Line rendering with a colour gradient along the polyline.
    ///
    /// The gradient overrides `color` — per-vertex colours are computed
    /// from the `ColorRamp` at each vertex's normalised distance along
    /// the line.
    pub fn line_gradient(width: f32, ramp: ColorRamp) -> Self {
        Self {
            render_mode: VectorRenderMode::Line,
            stroke_color: [1.0, 1.0, 1.0, 1.0],
            stroke_width: width,
            line_gradient: Some(ramp),
            ..Self::default()
        }
    }

    /// Convenience constructor for point circles.
    pub fn circle(
        color: impl Into<LinearRgba>,
        radius: f32,
        stroke_color: impl Into<LinearRgba>,
        stroke_width: f32,
    ) -> Self {
        Self {
            render_mode: VectorRenderMode::Circle,
            fill_color: color.into().to_array(),
            point_radius: radius,
            stroke_color: stroke_color.into().to_array(),
            stroke_width,
            ..Self::default()
        }
    }

    /// Convenience constructor for heatmap blobs.
    pub fn heatmap(color: impl Into<LinearRgba>, radius: f32, intensity: f32) -> Self {
        Self {
            render_mode: VectorRenderMode::Heatmap,
            fill_color: color.into().to_array(),
            heatmap_radius: radius,
            heatmap_intensity: intensity,
            ..Self::default()
        }
    }

    /// Convenience constructor for polygon extrusion.
    pub fn fill_extrusion(color: impl Into<LinearRgba>, base: f32, height: f32) -> Self {
        Self {
            render_mode: VectorRenderMode::FillExtrusion,
            fill_color: color.into().to_array(),
            extrusion_base: base,
            extrusion_height: height,
            ..Self::default()
        }
    }

    /// Convenience constructor for basic symbol markers.
    ///
    /// A basic symbol (no `symbol_text_field`, no `symbol_icon_image`) is
    /// tessellated into a square `color` marker over a 1.35x `halo_color`
    /// square. Setting text or an icon turns the layer into a label layer
    /// rendered only through placed symbols, where `color`/`halo_color`
    /// become the text and halo colours.
    pub fn symbol(
        color: impl Into<LinearRgba>,
        halo_color: impl Into<LinearRgba>,
        size: f32,
    ) -> Self {
        Self {
            render_mode: VectorRenderMode::Symbol,
            fill_color: color.into().to_array(),
            symbol_halo_color: halo_color.into().to_array(),
            symbol_size: size,
            ..Self::default()
        }
    }

    /// Whether line width is data-driven (varies per feature).
    #[inline]
    pub fn is_width_data_driven(&self) -> bool {
        self.width_expr
            .as_ref()
            .is_some_and(|e| e.is_data_driven() || e.is_feature_state_driven())
    }

    /// Whether fill color varies per feature or per feature state.
    #[inline]
    pub fn is_fill_color_data_driven(&self) -> bool {
        self.fill_color_expr
            .as_ref()
            .is_some_and(|e| e.is_data_driven() || e.is_feature_state_driven())
    }

    /// Whether stroke color is data-driven (varies per feature).
    #[inline]
    pub fn is_stroke_color_data_driven(&self) -> bool {
        self.stroke_color_expr
            .as_ref()
            .is_some_and(|e| e.is_data_driven() || e.is_feature_state_driven())
    }

    /// Whether point radius varies per feature or per feature state.
    #[inline]
    pub fn is_point_radius_data_driven(&self) -> bool {
        self.point_radius_expr
            .as_ref()
            .is_some_and(|e| e.is_data_driven() || e.is_feature_state_driven())
    }

    /// Whether paint opacity varies per feature or feature state.
    #[inline]
    pub fn is_opacity_data_driven(&self) -> bool {
        self.opacity_expr
            .as_ref()
            .is_some_and(|e| e.is_data_driven() || e.is_feature_state_driven())
    }

    /// Whether any tessellated paint property depends on mutable feature state.
    #[inline]
    pub fn is_feature_state_driven(&self) -> bool {
        self.width_expr
            .as_ref()
            .is_some_and(Expression::is_feature_state_driven)
            || self
                .fill_color_expr
                .as_ref()
                .is_some_and(Expression::is_feature_state_driven)
            || self
                .stroke_color_expr
                .as_ref()
                .is_some_and(Expression::is_feature_state_driven)
            || self
                .point_radius_expr
                .as_ref()
                .is_some_and(Expression::is_feature_state_driven)
            || self
                .opacity_expr
                .as_ref()
                .is_some_and(Expression::is_feature_state_driven)
    }

    /// Evaluate stroke width for a specific feature's properties.
    ///
    /// Returns `self.stroke_width` when no data-driven expression is set.
    pub fn evaluate_width(&self, feature: &Feature, state: Option<&FeatureState>) -> f32 {
        match &self.width_expr {
            Some(expr) if expr.is_data_driven() || expr.is_feature_state_driven() => {
                let ctx = feature_style_context(self.eval_zoom, feature, state);
                expr.evaluate_with_properties(&ctx)
            }
            _ => self.stroke_width,
        }
    }

    /// Evaluate fill color for a specific feature and state.
    pub fn evaluate_fill_color(&self, feature: &Feature, state: Option<&FeatureState>) -> [f32; 4] {
        match &self.fill_color_expr {
            Some(expr) if expr.is_data_driven() || expr.is_feature_state_driven() => {
                let ctx = feature_style_context(self.eval_zoom, feature, state);
                expr.evaluate_with_properties(&ctx)
            }
            _ => self.fill_color,
        }
    }

    /// Evaluate stroke color for a specific feature's properties.
    ///
    /// Returns `self.stroke_color` when no data-driven expression is set.
    pub fn evaluate_stroke_color(
        &self,
        feature: &Feature,
        state: Option<&FeatureState>,
    ) -> [f32; 4] {
        match &self.stroke_color_expr {
            Some(expr) if expr.is_data_driven() || expr.is_feature_state_driven() => {
                let ctx = feature_style_context(self.eval_zoom, feature, state);
                expr.evaluate_with_properties(&ctx)
            }
            _ => self.stroke_color,
        }
    }

    /// Evaluate point radius for a specific feature and state.
    pub fn evaluate_point_radius(&self, feature: &Feature, state: Option<&FeatureState>) -> f32 {
        match &self.point_radius_expr {
            Some(expr) if expr.is_data_driven() || expr.is_feature_state_driven() => {
                let ctx = feature_style_context(self.eval_zoom, feature, state);
                expr.evaluate_with_properties(&ctx)
            }
            _ => self.point_radius,
        }
    }

    /// Evaluate feature opacity, clamped to `[0, 1]`.
    pub fn evaluate_opacity(&self, feature: &Feature, state: Option<&FeatureState>) -> f32 {
        match &self.opacity_expr {
            Some(expr) if expr.is_data_driven() || expr.is_feature_state_driven() => {
                let ctx = feature_style_context(self.eval_zoom, feature, state);
                let opacity = expr.evaluate_with_properties(&ctx);
                if opacity.is_finite() {
                    opacity.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }
            _ => 1.0,
        }
    }
}

fn feature_style_context<'a>(
    zoom: f32,
    feature: &'a Feature,
    state: Option<&'a FeatureState>,
) -> ExprEvalContext<'a> {
    let ctx =
        ExprEvalContext::with_feature(zoom, &feature.properties).and_geometry(&feature.geometry);
    if let Some(state) = state {
        ctx.and_state(state)
    } else {
        ctx
    }
}

pub(super) fn feature_state_for<'a>(
    states: Option<&'a HashMap<FeatureStateId, FeatureState>>,
    source_id: Option<&str>,
    feature: &Feature,
    feature_index: usize,
) -> Option<&'a FeatureState> {
    let states = states?;
    let source_id = source_id?;
    let feature_id = feature_id_for_feature(feature, feature_index);
    states.get(&FeatureStateId::new(source_id, feature_id))
}
