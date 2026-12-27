//! Vector data layer -- geographic feature tessellation and terrain draping.
//!
//! [`VectorLayer`] holds a [`FeatureCollection`] and a [`VectorStyle`],
//! and provides two core operations consumed by the per-frame engine
//! update loop in [`MapState::update_layers`](crate::MapState):
//!
//! 1. **Terrain draping** ([`drape_on_terrain`](VectorLayer::drape_on_terrain))
//!    -- walk every vertex in the feature collection and set its altitude
//!    according to the style elevation mode. Ground-mode features clamp to
//!    terrain when available, or to the flat map plane when terrain is disabled.
//!
//! 2. **Tessellation** ([`tessellate`](VectorLayer::tessellate)) -- convert
//!    the geographic features into GPU-ready triangle meshes stored in
//!    [`VectorMeshData`].
//!
//! Rustial's style/runtime layer families such as `fill`, `line`, `circle`,
//! `heatmap`, `symbol`, and `fill-extrusion` are all currently lowered onto
//! this shared engine primitive via [`VectorRenderMode`].

use crate::camera::camera_projection::CameraProjection;
use crate::expression::{ExprEvalContext, Expression};
use crate::geometry::tessellator;
use crate::geometry::{Feature, FeatureCollection, Geometry, PropertyValue};
use crate::interaction::query::{
    feature_id_for_feature, intrinsic_feature_id, FeatureState, FeatureStateId,
};
use crate::layer::{Layer, LayerId};
use crate::style::LinearRgba;
#[cfg(feature = "text-shaping")]
use crate::symbols::text_shaper::{
    shape_text_with_global_registry, ShapeTextOptions, TextAnchor, TextJustify, ONE_EM,
};
use crate::symbols::{
    SymbolAnchor, SymbolCandidate, SymbolIconTextFit, SymbolPlacement, SymbolTextJustify,
    SymbolTextTransform, SymbolWritingMode,
};
use crate::terrain::TerrainManager;
use crate::visualization::{ColorRamp, OverlayDepthPolicy};
use rustial_math::{GeoBounds, GeoCoord, TileId, WorldCoord};
use std::any::Any;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Approximate meters per degree of latitude at the equator.
///
/// Used to convert pixel-space stroke widths into a geographic offset
/// for the stroke tessellator, and to size point-marker quads.  This
/// is a rough approximation; proper screen-to-world conversion
/// requires the camera's meters-per-pixel, which is not available at
const METERS_PER_DEGREE: f64 = 111_319.49;
/// Approximate metres-per-pixel used for zoom-independent symbol-spacing
/// calculations (roughly zoom level 17).  Not used for stroke tessellation,
/// which receives the actual `meters_per_pixel` from the camera.
const METERS_PER_PIXEL_APPROX: f64 = METERS_PER_DEGREE * 0.00001;
const DEFAULT_CIRCLE_SEGMENTS: usize = 20;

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
    fn from_property_value(value: &PropertyValue) -> Option<Self> {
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

fn validate_line_dash(pattern: &[f32]) -> Result<(), LineDashError> {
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

fn feature_state_for<'a>(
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

#[derive(Clone, Copy)]
struct LinePlacementAnchor {
    coord: GeoCoord,
    rotation_rad: f32,
    distance: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct LineLabelTextRunKey {
    text: String,
    font_stack: String,
    size_px_bits: u32,
    line_height_bits: u32,
    letter_spacing_bits: u32,
    writing_mode: SymbolWritingMode,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct LineLabelTextRunMetrics {
    width_px: f64,
    height_px: f64,
}

/// Runtime diagnostics for the shared line-label metrics cache.
///
/// These counters are intended for performance analysis and benchmarks so
/// maintainers can quantify cache behavior under representative workloads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LineLabelMetricsCacheDiagnostics {
    /// Number of cache hits observed by lookups.
    pub hits: u64,
    /// Number of cache misses observed by lookups.
    pub misses: u64,
    /// Number of new cache insertions.
    pub inserts: u64,
    /// Number of entries evicted by capacity pressure.
    pub evictions: u64,
    /// Number of entries currently resident across all shards.
    pub resident_entries: usize,
}

struct LineLabelMetricsCacheShard {
    text_runs: HashMap<LineLabelTextRunKey, LineLabelTextRunMetrics>,
    lru_order: VecDeque<LineLabelTextRunKey>,
    capacity: usize,
}

impl LineLabelMetricsCacheShard {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            text_runs: HashMap::new(),
            lru_order: VecDeque::new(),
            capacity: capacity.max(1),
        }
    }

    fn get(&mut self, key: &LineLabelTextRunKey) -> Option<LineLabelTextRunMetrics> {
        let metrics = self.text_runs.get(key).copied();
        if metrics.is_some() {
            // Refresh recency on hits so eviction is true LRU rather than
            // insertion-order FIFO within this cache shard.
            if let Some(position) = self.lru_order.iter().position(|entry| entry == key) {
                let key = self.lru_order.remove(position).expect("position exists");
                self.lru_order.push_back(key);
            }
        }
        metrics
    }

    fn insert(
        &mut self,
        key: LineLabelTextRunKey,
        metrics: LineLabelTextRunMetrics,
    ) -> (bool, bool) {
        if let std::collections::hash_map::Entry::Occupied(mut entry) =
            self.text_runs.entry(key.clone())
        {
            entry.insert(metrics);
            if let Some(position) = self.lru_order.iter().position(|entry| entry == &key) {
                let key = self.lru_order.remove(position).expect("position exists");
                self.lru_order.push_back(key);
            }
            return (false, false);
        }
        self.text_runs.insert(key.clone(), metrics);
        self.lru_order.push_back(key);
        let mut evicted = false;
        while self.text_runs.len() > self.capacity {
            if let Some(evict_key) = self.lru_order.pop_front() {
                self.text_runs.remove(&evict_key);
                evicted = true;
            }
        }
        (true, evicted)
    }
}

const LINE_LABEL_METRICS_CACHE_SHARDS: usize = 16;

const LINE_LABEL_METRICS_CACHE_CAPACITY: usize = 4096;
static LINE_LABEL_METRICS_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static LINE_LABEL_METRICS_CACHE_MISSES: AtomicU64 = AtomicU64::new(0);
static LINE_LABEL_METRICS_CACHE_INSERTS: AtomicU64 = AtomicU64::new(0);
static LINE_LABEL_METRICS_CACHE_EVICTIONS: AtomicU64 = AtomicU64::new(0);

/// The cache is sharded because label candidate generation may run across
/// multiple threads. Each shard has an independent read/write lock and its
/// own bounded LRU; misses measure outside the cache, and hit updates remain
/// isolated to the selected shard.
fn global_line_label_metrics_shards(
) -> &'static [RwLock<LineLabelMetricsCacheShard>; LINE_LABEL_METRICS_CACHE_SHARDS] {
    static CACHE: OnceLock<[RwLock<LineLabelMetricsCacheShard>; LINE_LABEL_METRICS_CACHE_SHARDS]> =
        OnceLock::new();
    CACHE.get_or_init(|| {
        let shard_capacity =
            LINE_LABEL_METRICS_CACHE_CAPACITY.div_ceil(LINE_LABEL_METRICS_CACHE_SHARDS);
        std::array::from_fn(|_| {
            RwLock::new(LineLabelMetricsCacheShard::with_capacity(shard_capacity))
        })
    })
}

fn line_label_metrics_shard_index(key: &LineLabelTextRunKey) -> usize {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut hasher);
    (hasher.finish() as usize) & (LINE_LABEL_METRICS_CACHE_SHARDS - 1)
}

fn line_label_metrics_cache_get(key: &LineLabelTextRunKey) -> Option<LineLabelTextRunMetrics> {
    let shard_index = line_label_metrics_shard_index(key);
    let metrics = global_line_label_metrics_shards()[shard_index]
        .write()
        .unwrap_or_else(|err| err.into_inner())
        .get(key);
    if metrics.is_some() {
        LINE_LABEL_METRICS_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
    } else {
        LINE_LABEL_METRICS_CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
    }
    metrics
}

fn line_label_metrics_cache_insert(key: LineLabelTextRunKey, metrics: LineLabelTextRunMetrics) {
    let shard_index = line_label_metrics_shard_index(&key);
    let mut shard = global_line_label_metrics_shards()[shard_index]
        .write()
        .unwrap_or_else(|err| err.into_inner());
    let (inserted_new, evicted) = shard.insert(key, metrics);
    if inserted_new {
        LINE_LABEL_METRICS_CACHE_INSERTS.fetch_add(1, Ordering::Relaxed);
    }
    if evicted {
        LINE_LABEL_METRICS_CACHE_EVICTIONS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Returns aggregate counters for the global line-label metrics cache.
pub fn line_label_metrics_cache_diagnostics() -> LineLabelMetricsCacheDiagnostics {
    let resident_entries = global_line_label_metrics_shards()
        .iter()
        .map(|shard| {
            shard
                .read()
                .unwrap_or_else(|err| err.into_inner())
                .text_runs
                .len()
        })
        .sum();
    LineLabelMetricsCacheDiagnostics {
        hits: LINE_LABEL_METRICS_CACHE_HITS.load(Ordering::Relaxed),
        misses: LINE_LABEL_METRICS_CACHE_MISSES.load(Ordering::Relaxed),
        inserts: LINE_LABEL_METRICS_CACHE_INSERTS.load(Ordering::Relaxed),
        evictions: LINE_LABEL_METRICS_CACHE_EVICTIONS.load(Ordering::Relaxed),
        resident_entries,
    }
}

/// Resets aggregate line-label metrics cache counters.
pub fn reset_line_label_metrics_cache_diagnostics() {
    LINE_LABEL_METRICS_CACHE_HITS.store(0, Ordering::Relaxed);
    LINE_LABEL_METRICS_CACHE_MISSES.store(0, Ordering::Relaxed);
    LINE_LABEL_METRICS_CACHE_INSERTS.store(0, Ordering::Relaxed);
    LINE_LABEL_METRICS_CACHE_EVICTIONS.store(0, Ordering::Relaxed);
}

#[cfg(test)]
fn clear_line_label_metrics_cache_for_tests() {
    for shard in global_line_label_metrics_shards() {
        let mut cache = shard.write().unwrap_or_else(|err| err.into_inner());
        cache.text_runs.clear();
        cache.lru_order.clear();
    }
}

#[cfg(test)]
fn line_label_metrics_cache_keys_for_tests() -> Vec<LineLabelTextRunKey> {
    let mut keys = Vec::new();
    for shard in global_line_label_metrics_shards() {
        let cache = shard.read().unwrap_or_else(|err| err.into_inner());
        keys.extend(cache.text_runs.keys().cloned());
    }
    keys
}

// ---------------------------------------------------------------------------
// VectorMeshData
// ---------------------------------------------------------------------------

/// Per-instance data for SDF circle rendering.
///
/// Each circle is rendered as a screen-aligned quad by the GPU.  The
/// fragment shader evaluates an SDF to produce anti-aliased circles with
/// optional stroke.
#[derive(Debug, Clone, Copy, Default)]
pub struct CircleInstanceData {
    /// Circle centre in world space `[x, y, z]` (f64 for precision).
    pub center: [f64; 3],
    /// Circle radius in world-space meters.
    pub radius: f32,
    /// Fill colour `[r, g, b, a]`.
    pub color: [f32; 4],
    /// Stroke colour `[r, g, b, a]`.
    pub stroke_color: [f32; 4],
    /// Stroke width in world-space meters.
    pub stroke_width: f32,
    /// Blur amount (0 = hard edge, 1 = fully soft).
    pub blur: f32,
}

/// CPU-side mesh data for vector rendering, ready for GPU upload.
///
/// Produced by [`VectorLayer::tessellate`] and consumed by renderers.
/// One instance per visible vector layer per frame.
///
/// All positions are in **Web Mercator world space** (f64 for precision).
/// The renderer converts them to camera-relative f32 before uploading.
///
#[derive(Debug, Clone)]
pub struct VectorMeshData {
    /// Stable host layer name this mesh was tessellated from.
    pub layer_name: String,
    /// [`VectorLayer::data_generation`] at tessellation time.
    pub data_generation: u64,
    /// Index of this batch within the layer (0 when the layer emits one mesh).
    pub batch_index: u32,
    /// Precomputed content fingerprint used by renderers for cache invalidation.
    ///
    /// This hash is computed when tessellation/building finishes so renderers
    /// can avoid re-hashing full mesh payloads on every frame.
    pub cache_fingerprint: u64,
    /// Vertex positions in world space `[x, y, z]` (f64 for precision).
    pub positions: Vec<[f64; 3]>,
    /// Per-vertex colour `[r, g, b, a]` (0--1 range, linear).
    pub colors: Vec<[f32; 4]>,
    /// Per-vertex surface normals `[nx, ny, nz]`.
    ///
    /// Empty for flat geometry (fills, lines, circles).  Populated for
    /// 3-D geometry such as fill-extrusions where per-face normals are
    /// needed for proper lighting.  When non-empty, the length **must**
    /// equal `positions.len()`.
    pub normals: Vec<[f32; 3]>,
    /// Triangle indices into `positions` / `colors` / `normals`.
    pub indices: Vec<u32>,
    /// High-level render family that produced this mesh.
    ///
    /// Renderers use this to select the appropriate GPU pipeline
    /// (e.g. lit fill-extrusion vs. flat fill).
    pub render_mode: VectorRenderMode,

    // -- Line-specific data -----------------------------------------------
    /// Per-vertex distance along the polyline centreline (meters in world
    /// space).  Non-empty only for `VectorRenderMode::Line`.  The GPU line
    /// shader uses this for dash-pattern evaluation.
    pub line_distances: Vec<f32>,
    /// Per-vertex extrusion normal `[nx, ny]` (unit-length direction
    /// perpendicular to the line centreline), or route tangent XY for
    /// billboard arrowhead vertices. Non-empty only for `VectorRenderMode::Line`.
    pub line_normals: Vec<[f32; 2]>,
    /// Per-vertex cap/join flag.  `1.0` for round cap/join fan vertices,
    /// `0.0` for ribbon body and non-round cap/join vertices.  The GPU
    /// line shader uses this to switch between linear edge AA and
    /// SDF circle-based AA.  Non-empty only for `VectorRenderMode::Line`.
    pub line_cap_joins: Vec<f32>,
    /// Per-vertex Z component of a billboard arrow's projected route tangent.
    /// Zero for ordinary line geometry and ground-plane arrows.
    pub line_arrow_direction_z: Vec<f32>,
    /// Billboard arrowhead size in logical pixels; zero when disabled.
    pub line_arrow_size: f32,
    /// Whether arrowheads in this mesh face the screen.
    pub line_arrow_billboard: bool,
    /// Line style parameters `[first_dash_m, first_gap_m, cap_round, 0]`.
    /// Uniform across all vertices in a single mesh.
    pub line_params: [f32; 4],
    /// Repeating dash lengths in projected metres, alternating dash/gap.
    /// Unused entries are zero; `line_dash_count` identifies active entries.
    pub line_dash_pattern: [f32; MAX_LINE_DASH_ENTRIES],
    /// Number of active lengths in `line_dash_pattern`.
    pub line_dash_count: u32,
    /// Signed flow speed in projected metres per second.
    pub line_flow_speed_mps: f32,
    /// Depth policy copied from the owning line style for renderers.
    pub line_depth_policy: OverlayDepthPolicy,

    // -- Circle-specific data ---------------------------------------------
    /// Per-instance circle data: `[center_x, center_y, center_z, radius]`
    /// in world space (f64 centre, f32 radius).
    pub circle_instances: Vec<CircleInstanceData>,

    // -- Heatmap-specific data --------------------------------------------
    /// Per-point heatmap data: `[x, y, weight, radius]` in world space.
    pub heatmap_points: Vec<[f64; 4]>,
    /// Heatmap intensity multiplier.
    pub heatmap_intensity: f32,

    // -- Fill-specific data -----------------------------------------------
    /// Fill-layer pixel translate offset `[tx, ty]`.
    pub fill_translate: [f32; 2],
    /// Fill-layer opacity (separate from vertex alpha).
    pub fill_opacity: f32,
    /// Whether fill edges should be antialiased.
    pub fill_antialias: bool,
    /// Outline colour override for fill outlines.
    /// When `[0,0,0,0]`, the outline uses the fill colour.
    pub fill_outline_color: [f32; 4],
    /// Optional pattern image for fill-pattern rendering.
    ///
    /// When present, the renderer creates a repeating texture and
    /// uses `fill_pattern_uvs` to sample it.  Non-empty only for
    /// `VectorRenderMode::Fill` with a pattern set.
    pub fill_pattern: Option<Arc<PatternImage>>,
    /// Per-vertex pattern UV coordinates `[u, v]`.
    ///
    /// Populated only when `fill_pattern` is `Some`.  The coordinates
    /// are in pattern-tile units: `(0,0)` is the pattern origin,
    /// `(1,1)` is one full pattern repetition.  Values outside `[0,1]`
    /// repeat via the GPU's `Repeat` address mode.
    pub fill_pattern_uvs: Vec<[f32; 2]>,

    // -- Line-pattern data ------------------------------------------------
    /// Optional pattern image for line-pattern rendering.
    ///
    /// When present, the renderer creates a repeating texture and
    /// uses `line_pattern_uvs` to sample it.  Non-empty only for
    /// `VectorRenderMode::Line` with a pattern set.
    pub line_pattern: Option<Arc<PatternImage>>,
    /// Per-vertex pattern UV coordinates `[u, v]` for line-pattern rendering.
    ///
    /// U maps along the line centreline (`distance / pattern_width`),
    /// V maps across the line width (`0.0` = left edge, `1.0` = right edge).
    /// Values outside `[0,1]` on the U axis repeat via the GPU's `Repeat`
    /// address mode.
    pub line_pattern_uvs: Vec<[f32; 2]>,
}

impl VectorMeshData {
    /// Whether the mesh contains no geometry.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Number of vertices.
    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Number of triangle indices (always a multiple of 3 in valid meshes).
    #[inline]
    pub fn index_count(&self) -> usize {
        self.indices.len()
    }

    /// Number of triangles.
    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Whether this mesh carries per-vertex normals for lighting.
    #[inline]
    pub fn has_normals(&self) -> bool {
        !self.normals.is_empty()
    }

    /// Append another mesh into this one, adjusting indices.
    pub fn merge(&mut self, other: &VectorMeshData) {
        let base = self.positions.len() as u32;
        self.positions.extend_from_slice(&other.positions);
        self.colors.extend_from_slice(&other.colors);
        self.normals.extend_from_slice(&other.normals);
        self.line_distances.extend_from_slice(&other.line_distances);
        self.line_normals.extend_from_slice(&other.line_normals);
        self.line_cap_joins.extend_from_slice(&other.line_cap_joins);
        self.line_arrow_direction_z
            .extend_from_slice(&other.line_arrow_direction_z);
        self.fill_pattern_uvs
            .extend_from_slice(&other.fill_pattern_uvs);
        self.line_pattern_uvs
            .extend_from_slice(&other.line_pattern_uvs);
        self.indices.extend(other.indices.iter().map(|i| base + i));
        self.circle_instances
            .extend_from_slice(&other.circle_instances);
        self.heatmap_points.extend_from_slice(&other.heatmap_points);
        // Keep cache metadata coherent for callers that merge meshes.
        self.refresh_cache_fingerprint();
    }

    /// Remove all vertices and indices.
    pub fn clear(&mut self) {
        self.positions.clear();
        self.colors.clear();
        self.normals.clear();
        self.line_distances.clear();
        self.line_normals.clear();
        self.line_cap_joins.clear();
        self.line_arrow_direction_z.clear();
        self.line_arrow_size = 0.0;
        self.line_arrow_billboard = false;
        self.indices.clear();
        self.circle_instances.clear();
        self.heatmap_points.clear();
        self.fill_translate = [0.0, 0.0];
        self.fill_opacity = 1.0;
        self.fill_antialias = true;
        self.fill_outline_color = [0.0, 0.0, 0.0, 0.0];
        self.fill_pattern = None;
        self.fill_pattern_uvs.clear();
        self.line_pattern = None;
        self.line_pattern_uvs.clear();
        self.line_depth_policy = OverlayDepthPolicy::DepthTest;
        self.refresh_cache_fingerprint();
    }

    /// Recompute the mesh content fingerprint after in-place edits.
    pub fn refresh_cache_fingerprint(&mut self) {
        self.cache_fingerprint = self.compute_cache_fingerprint();
    }

    /// Compute a stable content fingerprint from mesh fields that influence
    /// GPU buffer contents and draw semantics.
    pub fn compute_cache_fingerprint(&self) -> u64 {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        vector_render_mode_tag(self.render_mode).hash(&mut hasher);
        hash_f64_vec3_slice(&self.positions, &mut hasher);
        hash_f32_array_slice(&self.colors, &mut hasher);
        hash_f32_array_slice(&self.normals, &mut hasher);
        self.indices.hash(&mut hasher);
        hash_f32_slice(&self.line_distances, &mut hasher);
        hash_f32_array_slice(&self.line_normals, &mut hasher);
        hash_f32_slice(&self.line_cap_joins, &mut hasher);
        hash_f32_slice(&self.line_arrow_direction_z, &mut hasher);
        self.line_arrow_size.to_bits().hash(&mut hasher);
        self.line_arrow_billboard.hash(&mut hasher);
        self.line_params.map(f32::to_bits).hash(&mut hasher);
        self.line_dash_pattern.map(f32::to_bits).hash(&mut hasher);
        self.line_dash_count.hash(&mut hasher);
        self.line_flow_speed_mps.to_bits().hash(&mut hasher);
        (self.line_depth_policy as u8).hash(&mut hasher);
        self.circle_instances.len().hash(&mut hasher);
        for circle in &self.circle_instances {
            circle.center.map(f64::to_bits).hash(&mut hasher);
            circle.radius.to_bits().hash(&mut hasher);
            circle.color.map(f32::to_bits).hash(&mut hasher);
            circle.stroke_color.map(f32::to_bits).hash(&mut hasher);
            circle.stroke_width.to_bits().hash(&mut hasher);
            circle.blur.to_bits().hash(&mut hasher);
        }
        hash_f64_array4_slice(&self.heatmap_points, &mut hasher);
        self.heatmap_intensity.to_bits().hash(&mut hasher);
        self.fill_translate.map(f32::to_bits).hash(&mut hasher);
        self.fill_opacity.to_bits().hash(&mut hasher);
        self.fill_antialias.hash(&mut hasher);
        self.fill_outline_color.map(f32::to_bits).hash(&mut hasher);
        hash_pattern_image(self.fill_pattern.as_deref(), &mut hasher);
        hash_f32_array_slice(&self.fill_pattern_uvs, &mut hasher);
        hash_pattern_image(self.line_pattern.as_deref(), &mut hasher);
        hash_f32_array_slice(&self.line_pattern_uvs, &mut hasher);
        hasher.finish()
    }
}

impl Default for VectorMeshData {
    fn default() -> Self {
        Self {
            layer_name: String::new(),
            data_generation: 0,
            batch_index: 0,
            cache_fingerprint: 0,
            positions: Vec::new(),
            colors: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
            render_mode: VectorRenderMode::Generic,
            line_distances: Vec::new(),
            line_normals: Vec::new(),
            line_cap_joins: Vec::new(),
            line_arrow_direction_z: Vec::new(),
            line_arrow_size: 0.0,
            line_arrow_billboard: false,
            line_params: [0.0; 4],
            line_dash_pattern: [0.0; MAX_LINE_DASH_ENTRIES],
            line_dash_count: 0,
            line_flow_speed_mps: 0.0,
            line_depth_policy: OverlayDepthPolicy::DepthTest,
            circle_instances: Vec::new(),
            heatmap_points: Vec::new(),
            heatmap_intensity: 0.0,
            fill_translate: [0.0, 0.0],
            fill_opacity: 1.0,
            fill_antialias: true,
            fill_outline_color: [0.0, 0.0, 0.0, 0.0],
            fill_pattern: None,
            fill_pattern_uvs: Vec::new(),
            line_pattern: None,
            line_pattern_uvs: Vec::new(),
        }
    }
}

fn vector_render_mode_tag(mode: VectorRenderMode) -> u8 {
    match mode {
        VectorRenderMode::Generic => 0,
        VectorRenderMode::Fill => 1,
        VectorRenderMode::Line => 2,
        VectorRenderMode::Circle => 3,
        VectorRenderMode::Heatmap => 4,
        VectorRenderMode::FillExtrusion => 5,
        VectorRenderMode::Symbol => 6,
    }
}

fn hash_pattern_image(
    image: Option<&PatternImage>,
    hasher: &mut std::collections::hash_map::DefaultHasher,
) {
    if let Some(image) = image {
        true.hash(hasher);
        image.width.hash(hasher);
        image.height.hash(hasher);
        image.data.hash(hasher);
    } else {
        false.hash(hasher);
    }
}

fn hash_f32_array_slice<const N: usize>(
    values: &[[f32; N]],
    hasher: &mut std::collections::hash_map::DefaultHasher,
) {
    values.len().hash(hasher);
    for item in values {
        for value in item {
            value.to_bits().hash(hasher);
        }
    }
}

fn hash_f64_array4_slice(
    values: &[[f64; 4]],
    hasher: &mut std::collections::hash_map::DefaultHasher,
) {
    values.len().hash(hasher);
    for item in values {
        for value in item {
            value.to_bits().hash(hasher);
        }
    }
}

fn hash_f32_slice(values: &[f32], hasher: &mut std::collections::hash_map::DefaultHasher) {
    values.len().hash(hasher);
    for value in values {
        value.to_bits().hash(hasher);
    }
}

fn hash_f64_vec3_slice(
    values: &[[f64; 3]],
    hasher: &mut std::collections::hash_map::DefaultHasher,
) {
    values.len().hash(hasher);
    for item in values {
        for value in item {
            value.to_bits().hash(hasher);
        }
    }
}

// ---------------------------------------------------------------------------
// VectorLayer
// ---------------------------------------------------------------------------

/// A single atomic edit to a vector layer's authoritative feature collection.
#[derive(Debug, Clone)]
pub enum VectorFeatureEdit {
    /// Insert a new feature with the supplied stable id.
    Insert {
        /// Stable feature id written to the feature's `id` property.
        id: String,
        /// Feature geometry and properties.
        feature: crate::geometry::Feature,
    },
    /// Replace an existing feature while preserving its stable id.
    Update {
        /// Stable id of the feature to replace.
        id: String,
        /// Replacement geometry and properties.
        feature: crate::geometry::Feature,
    },
    /// Remove an existing feature by stable id.
    Remove {
        /// Stable id of the feature to remove.
        id: String,
    },
}

/// Failure returned when an atomic vector feature edit cannot be committed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum VectorFeatureEditError {
    /// An edit supplied an empty stable id.
    #[error("feature id must not be empty")]
    EmptyId,
    /// A feature in the existing collection has no intrinsic stable id.
    #[error("feature at index {index} has no intrinsic `id` or `feature_id` property")]
    MissingId {
        /// Index of the feature without an intrinsic id.
        index: usize,
    },
    /// Two features would have the same stable id after the edit.
    #[error("feature id `{id}` is duplicated")]
    DuplicateId {
        /// Duplicated stable id.
        id: String,
    },
    /// An update or remove targeted an unknown feature.
    #[error("feature id `{id}` was not found")]
    NotFound {
        /// Requested stable id.
        id: String,
    },
    /// The inserted or replacement geometry violates the validation contract.
    #[error("feature geometry is invalid: {source}")]
    InvalidGeometry {
        /// Validation failure from the geometry contract.
        #[source]
        source: crate::geometry::geometry_validation::GeometryValidationError,
    },
    /// A requested layer does not exist.
    #[error("vector layer `{layer_name}` was not found")]
    LayerNotFound {
        /// Requested layer name.
        layer_name: String,
    },
    /// A requested layer exists but is not a vector layer.
    #[error("layer `{layer_name}` is not a vector layer")]
    LayerTypeMismatch {
        /// Requested layer name.
        layer_name: String,
    },
    /// A transaction names the same layer more than once.
    #[error("vector layer `{layer_name}` appears more than once in a transaction")]
    DuplicateLayer {
        /// Duplicated layer name.
        layer_name: String,
    },
}

/// Summary returned after an atomic edit batch commits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorFeatureEditSummary {
    /// Number of inserted features.
    pub inserted: usize,
    /// Number of updated features.
    pub updated: usize,
    /// Number of removed features.
    pub removed: usize,
    /// New feature-data generation after the commit.
    pub data_generation: u64,
}

/// A batch of edits targeting one named vector layer.
#[derive(Debug, Clone)]
pub struct VectorEditBatch {
    /// Name of the target vector layer.
    pub layer_name: String,
    /// Edits applied to the target layer.
    pub edits: Vec<VectorFeatureEdit>,
}

/// Result for one layer in a committed multi-layer transaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorEditBatchResult {
    /// Target layer name.
    pub layer_name: String,
    /// Edit counts and post-commit layer generation.
    pub summary: VectorFeatureEditSummary,
}

/// Result of a committed multi-layer vector edit transaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorEditTransactionResult {
    /// Per-layer commit summaries in transaction order.
    pub layers: Vec<VectorEditBatchResult>,
    /// MapState layer revision after the transaction commit.
    pub layers_revision_after: u64,
}

/// Immutable snapshot of a vector layer's authoritative feature payload.
///
/// The snapshot is bound to the originating layer id and contains feature
/// geometry, properties, and tile provenance. Style, query metadata, and
/// feature-state styling remain owned by the live layer and are not restored.
#[derive(Debug, Clone)]
pub struct VectorLayerSnapshot {
    layer_id: LayerId,
    features: Arc<FeatureCollection>,
    feature_provenance: Arc<Vec<Option<FeatureProvenance>>>,
}

impl VectorLayerSnapshot {
    /// Stable id of the layer that created this snapshot.
    pub fn layer_id(&self) -> LayerId {
        self.layer_id
    }

    /// Authoritative feature payload in this snapshot.
    pub fn features(&self) -> &FeatureCollection {
        &self.features
    }

    /// Source-tile provenance aligned with [`Self::features`].
    pub fn feature_provenance(&self) -> &[Option<FeatureProvenance>] {
        &self.feature_provenance
    }
}

/// Failure returned when restoring a vector layer snapshot.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum VectorLayerSnapshotError {
    /// The requested vector layer does not exist.
    #[error("vector layer `{layer_name}` was not found")]
    LayerNotFound {
        /// Requested layer name.
        layer_name: String,
    },
    /// The requested layer exists but is not a vector layer.
    #[error("layer `{layer_name}` is not a vector layer")]
    LayerTypeMismatch {
        /// Requested layer name.
        layer_name: String,
    },
    /// The snapshot belongs to another vector layer.
    #[error("snapshot belongs to layer {snapshot_layer}, not layer {target_layer}")]
    LayerMismatch {
        /// Snapshot's originating layer id.
        snapshot_layer: LayerId,
        /// Target layer id.
        target_layer: LayerId,
    },
    /// Snapshot geometry violates the geometry validation contract.
    #[error("snapshot geometry is invalid: {source}")]
    InvalidGeometry {
        /// Validation failure.
        #[source]
        source: crate::geometry::geometry_validation::GeometryValidationError,
    },
}

pub(crate) struct PreparedVectorFeatureEdit {
    features: FeatureCollection,
    provenance: Vec<Option<FeatureProvenance>>,
    inserted: usize,
    updated: usize,
    removed: usize,
}

#[derive(Debug, Default)]
struct FeatureSpatialGrid {
    cells: HashMap<(i32, i32), Vec<usize>>,
}

impl FeatureSpatialGrid {
    const LON_CELLS: i32 = 72;
    const LAT_CELLS: i32 = 36;

    fn rebuild(features: &FeatureCollection) -> Self {
        let mut grid = Self::default();
        for (index, feature) in features.features.iter().enumerate() {
            let Some(bounds) = crate::geometry::geometry_ops::geometry_bbox(&feature.geometry)
            else {
                continue;
            };
            grid.insert_feature(index, bounds);
        }
        grid
    }

    fn insert_feature(&mut self, index: usize, bounds: GeoBounds) {
        let south = bounds.south().clamp(-90.0, 90.0);
        let north = bounds.north().clamp(-90.0, 90.0);

        let lat_start = ((south + 90.0) / 180.0 * f64::from(Self::LAT_CELLS)).floor() as i32;
        let lat_end = ((north + 90.0) / 180.0 * f64::from(Self::LAT_CELLS)).ceil() as i32;
        let lat_start = lat_start.clamp(0, Self::LAT_CELLS - 1);
        let lat_end = lat_end.clamp(0, Self::LAT_CELLS - 1);

        for (range_west, range_east) in Self::longitude_ranges(bounds.west(), bounds.east()) {
            let lon_start =
                ((range_west + 180.0) / 360.0 * f64::from(Self::LON_CELLS)).floor() as i32;
            let lon_end = ((range_east + 180.0) / 360.0 * f64::from(Self::LON_CELLS)).ceil() as i32;
            let lon_start = lon_start.clamp(0, Self::LON_CELLS - 1);
            let lon_end = lon_end.clamp(0, Self::LON_CELLS - 1);
            for lat in lat_start..=lat_end {
                for lon in lon_start..=lon_end {
                    self.cells.entry((lon, lat)).or_default().push(index);
                }
            }
        }
    }

    fn candidates(&self, bounds: GeoBounds) -> Vec<usize> {
        let mut result = HashSet::new();
        let south = bounds.south().clamp(-90.0, 90.0);
        let north = bounds.north().clamp(-90.0, 90.0);
        let lat_start = ((south + 90.0) / 180.0 * f64::from(Self::LAT_CELLS)).floor() as i32;
        let lat_end = ((north + 90.0) / 180.0 * f64::from(Self::LAT_CELLS)).ceil() as i32;
        let lat_start = lat_start.clamp(0, Self::LAT_CELLS - 1);
        let lat_end = lat_end.clamp(0, Self::LAT_CELLS - 1);

        for (range_west, range_east) in Self::longitude_ranges(bounds.west(), bounds.east()) {
            let lon_start =
                ((range_west + 180.0) / 360.0 * f64::from(Self::LON_CELLS)).floor() as i32;
            let lon_end = ((range_east + 180.0) / 360.0 * f64::from(Self::LON_CELLS)).ceil() as i32;
            let lon_start = lon_start.clamp(0, Self::LON_CELLS - 1);
            let lon_end = lon_end.clamp(0, Self::LON_CELLS - 1);
            for lat in lat_start..=lat_end {
                for lon in lon_start..=lon_end {
                    if let Some(indices) = self.cells.get(&(lon, lat)) {
                        result.extend(indices.iter().copied());
                    }
                }
            }
        }
        let mut result: Vec<_> = result.into_iter().collect();
        result.sort_unstable();
        result
    }

    fn longitude_ranges(west: f64, east: f64) -> Vec<(f64, f64)> {
        if !(west.is_finite() && east.is_finite()) {
            return Vec::new();
        }
        // Explicit antimeridian form (`west > east`) maps to two contiguous
        // ranges so both longitude halves are searched.
        if west > east {
            return vec![
                (wrap_longitude(west), 180.0),
                (-180.0, wrap_longitude(east)),
            ];
        }

        let width = east - west;
        if width >= 360.0 {
            return vec![(-180.0, 180.0)];
        }

        // Preserve the original width after wrapping so bounds such as
        // [179, 181] still split across the antimeridian.
        let wrapped_west = wrap_longitude(west);
        let wrapped_east = wrapped_west + width;
        if wrapped_east <= 180.0 {
            vec![(wrapped_west, wrapped_east)]
        } else {
            vec![(wrapped_west, 180.0), (-180.0, wrapped_east - 360.0)]
        }
    }
}

fn wrap_longitude(lon: f64) -> f64 {
    ((lon + 180.0).rem_euclid(360.0)) - 180.0
}

static NEXT_VECTOR_REVISION: AtomicU64 = AtomicU64::new(1);

/// Allocate a process-unique vector revision.
///
/// Renderer caches key retained geometry by layer name plus revision, so a
/// replacement layer with a reused name must never repeat a prior revision.
fn next_vector_revision() -> u64 {
    NEXT_VECTOR_REVISION.fetch_add(1, Ordering::Relaxed)
}

/// A vector layer holding parsed geographic features with a render style.
///
/// See the module-level documentation for the tessellation
/// pipeline and coordinate flow.
pub struct VectorLayer {
    id: LayerId,
    name: String,
    visible: bool,
    opacity: f32,
    /// Optional originating style layer id for query APIs.
    pub query_layer_id: Option<String>,
    /// Optional originating style source id for query APIs.
    pub query_source_id: Option<String>,
    /// Optional originating style source-layer id for streamed vector sources.
    pub query_source_layer: Option<String>,
    /// The feature data.
    pub(crate) features: Arc<FeatureCollection>,
    /// Per-feature tile/source-layer provenance.
    pub feature_provenance: Arc<Vec<Option<FeatureProvenance>>>,
    /// Render style. Mutate through [`set_style`](VectorLayer::set_style) or
    /// [`style_mut`](VectorLayer::style_mut) so tessellation caches invalidate.
    style: VectorStyle,
    /// Per-feature geographic grid used to shortlist query candidates.
    spatial_grid: FeatureSpatialGrid,
    /// Process-unique revision of the feature data.
    data_generation: u64,
    /// Process-unique revision of the render style.
    style_revision: u64,
}

impl std::fmt::Debug for VectorLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VectorLayer")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("visible", &self.visible)
            .field("opacity", &self.opacity)
            .field("feature_count", &self.features.len())
            .field("style", &self.style)
            .finish()
    }
}

impl VectorLayer {
    /// Return feature indices whose geographic bounding boxes overlap `bounds`.
    pub(crate) fn feature_candidates(&self, bounds: GeoBounds) -> Vec<usize> {
        self.spatial_grid.candidates(bounds)
    }

    /// Create a new vector layer.
    pub fn new(
        name: impl Into<String>,
        features: impl Into<Arc<FeatureCollection>>,
        style: VectorStyle,
    ) -> Self {
        let features = features.into();
        Self {
            id: LayerId::next(),
            name: name.into(),
            visible: true,
            opacity: 1.0,
            query_layer_id: None,
            query_source_id: None,
            query_source_layer: None,
            feature_provenance: Arc::new(vec![None; features.len()]),
            spatial_grid: FeatureSpatialGrid::rebuild(&features),
            features,
            style,
            data_generation: next_vector_revision(),
            style_revision: next_vector_revision(),
        }
    }

    /// Render style.
    #[inline]
    pub fn style(&self) -> &VectorStyle {
        &self.style
    }

    /// Human-readable name used by [`LayerStack`](crate::layers::LayerStack)
    /// and renderer diagnostics.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Replace the render style and invalidate cached tessellation.
    pub fn set_style(&mut self, style: VectorStyle) {
        self.style = style;
        self.style_revision = next_vector_revision();
    }

    /// Mutable access to the render style.
    ///
    /// Taking mutable access invalidates cached tessellation for this layer,
    /// so in-place edits of colours, widths, and paint expressions redraw.
    pub fn style_mut(&mut self) -> &mut VectorStyle {
        self.style_revision = next_vector_revision();
        &mut self.style
    }

    /// Process-unique revision of the render style.
    ///
    /// Changes whenever the style is replaced or mutably borrowed.
    #[inline]
    pub fn style_revision(&self) -> u64 {
        self.style_revision
    }

    /// Attach style/runtime query metadata to this layer.
    pub fn with_query_metadata(
        mut self,
        layer_id: impl Into<Option<String>>,
        source_id: impl Into<Option<String>>,
    ) -> Self {
        self.query_layer_id = layer_id.into();
        self.query_source_id = source_id.into();
        self
    }

    /// Attach the originating source-layer id used by style/runtime evaluation.
    pub fn with_source_layer(mut self, source_layer: Option<String>) -> Self {
        self.query_source_layer = source_layer;
        self
    }

    /// Capture the authoritative feature payload for undo/redo or checkpointing.
    pub fn snapshot(&self) -> VectorLayerSnapshot {
        VectorLayerSnapshot {
            layer_id: self.id,
            features: Arc::clone(&self.features),
            feature_provenance: Arc::clone(&self.feature_provenance),
        }
    }

    /// Restore a snapshot created by this layer.
    ///
    /// Geometry is validated before replacement. A successful restore bumps
    /// the layer generation exactly once, invalidating renderer caches while
    /// preserving style, query metadata, and feature-state namespaces.
    pub fn restore_snapshot(
        &mut self,
        snapshot: &VectorLayerSnapshot,
    ) -> Result<(), VectorLayerSnapshotError> {
        if snapshot.layer_id != self.id {
            return Err(VectorLayerSnapshotError::LayerMismatch {
                snapshot_layer: snapshot.layer_id,
                target_layer: self.id,
            });
        }
        for feature in &snapshot.features.features {
            crate::geometry::geometry_validation::validate_feature(feature)
                .map_err(|source| VectorLayerSnapshotError::InvalidGeometry { source })?;
        }
        self.set_shared_features_with_provenance(
            Arc::clone(&snapshot.features),
            Arc::clone(&snapshot.feature_provenance),
        );
        Ok(())
    }

    /// Replace the feature set together with per-feature provenance.
    pub fn set_features_with_provenance(
        &mut self,
        features: FeatureCollection,
        mut provenance: Vec<Option<FeatureProvenance>>,
    ) {
        if provenance.len() < features.len() {
            provenance.resize(features.len(), None);
        } else if provenance.len() > features.len() {
            provenance.truncate(features.len());
        }
        self.spatial_grid = FeatureSpatialGrid::rebuild(&features);
        self.features = Arc::new(features);
        self.feature_provenance = Arc::new(provenance);
        self.data_generation = next_vector_revision();
    }

    /// Apply feature edits as one atomic collection transaction.
    ///
    /// Edits are validated against a cloned collection first. If any edit
    /// fails, the layer and its generation remain unchanged. A successful
    /// batch commits once and invalidates renderer tessellation caches once.
    pub fn apply_feature_edits(
        &mut self,
        edits: &[VectorFeatureEdit],
    ) -> Result<VectorFeatureEditSummary, VectorFeatureEditError> {
        let prepared = self.prepare_feature_edits(edits)?;
        Ok(self.commit_prepared_feature_edits(prepared))
    }

    pub(crate) fn prepare_feature_edits(
        &self,
        edits: &[VectorFeatureEdit],
    ) -> Result<PreparedVectorFeatureEdit, VectorFeatureEditError> {
        let mut features = (*self.features).clone();
        let mut provenance = (*self.feature_provenance).clone();
        let mut inserted = 0;
        let mut updated = 0;
        let mut removed = 0;

        if edits.is_empty() {
            return Ok(PreparedVectorFeatureEdit {
                features,
                provenance,
                inserted,
                updated,
                removed,
            });
        }

        let mut existing_ids = std::collections::HashSet::with_capacity(features.len());
        for (index, feature) in features.features.iter().enumerate() {
            let Some(id) = intrinsic_feature_id(feature) else {
                return Err(VectorFeatureEditError::MissingId { index });
            };
            if !existing_ids.insert(id.clone()) {
                return Err(VectorFeatureEditError::DuplicateId { id });
            }
        }

        for edit in edits {
            match edit {
                VectorFeatureEdit::Insert { id, feature } => {
                    validate_id(id)?;
                    crate::geometry::geometry_validation::validate_feature(feature)
                        .map_err(|source| VectorFeatureEditError::InvalidGeometry { source })?;
                    if features
                        .features
                        .iter()
                        .any(|f| intrinsic_feature_id(f).as_deref() == Some(id))
                    {
                        return Err(VectorFeatureEditError::DuplicateId { id: id.clone() });
                    }
                    let mut feature = feature.clone();
                    set_feature_id(&mut feature, id);
                    features.features.push(feature);
                    provenance.push(None);
                    inserted += 1;
                }
                VectorFeatureEdit::Update { id, feature } => {
                    validate_id(id)?;
                    crate::geometry::geometry_validation::validate_feature(feature)
                        .map_err(|source| VectorFeatureEditError::InvalidGeometry { source })?;
                    let index = feature_index(&features, id)?;
                    let mut feature = feature.clone();
                    set_feature_id(&mut feature, id);
                    features.features[index] = feature;
                    updated += 1;
                }
                VectorFeatureEdit::Remove { id } => {
                    validate_id(id)?;
                    let index = feature_index(&features, id)?;
                    features.features.remove(index);
                    provenance.remove(index);
                    removed += 1;
                }
            }
        }

        Ok(PreparedVectorFeatureEdit {
            features,
            provenance,
            inserted,
            updated,
            removed,
        })
    }

    pub(crate) fn commit_prepared_feature_edits(
        &mut self,
        prepared: PreparedVectorFeatureEdit,
    ) -> VectorFeatureEditSummary {
        if prepared.inserted == 0 && prepared.updated == 0 && prepared.removed == 0 {
            return VectorFeatureEditSummary {
                inserted: 0,
                updated: 0,
                removed: 0,
                data_generation: self.data_generation,
            };
        }
        self.set_features_with_provenance(prepared.features, prepared.provenance);
        VectorFeatureEditSummary {
            inserted: prepared.inserted,
            updated: prepared.updated,
            removed: prepared.removed,
            data_generation: self.data_generation,
        }
    }

    /// Replace the feature set with already shared storage.
    pub(crate) fn set_shared_features_with_provenance(
        &mut self,
        features: Arc<FeatureCollection>,
        mut provenance: Arc<Vec<Option<FeatureProvenance>>>,
    ) {
        if provenance.len() != features.len() {
            let mut owned = (*provenance).clone();
            if owned.len() < features.len() {
                owned.resize(features.len(), None);
            } else {
                owned.truncate(features.len());
            }
            provenance = Arc::new(owned);
        }
        self.spatial_grid = FeatureSpatialGrid::rebuild(&features);
        self.features = features;
        self.feature_provenance = provenance;
        self.data_generation = next_vector_revision();
    }

    /// Process-unique revision of the feature data.
    ///
    /// Changes whenever features are replaced or edited. A newly created
    /// layer never reuses another layer's revision, so caches keyed by layer
    /// name cannot alias a removed layer with the same name.
    #[inline]
    pub fn data_generation(&self) -> u64 {
        self.data_generation
    }

    /// Attach style/runtime query metadata to this layer in place.
    pub fn set_query_metadata(&mut self, layer_id: Option<String>, source_id: Option<String>) {
        self.query_layer_id = layer_id;
        self.query_source_id = source_id;
    }

    // -- Queries ----------------------------------------------------------

    /// Number of features in this layer.
    #[inline]
    pub fn feature_count(&self) -> usize {
        self.features.len()
    }

    /// Immutable feature payload.
    #[inline]
    pub fn features(&self) -> &FeatureCollection {
        &self.features
    }

    /// Total number of coordinate vertices across all features.
    #[inline]
    pub fn total_coords(&self) -> usize {
        self.features.total_coords()
    }

    // -- Terrain draping --------------------------------------------------

    /// Drape vector features onto terrain according to their elevation mode.
    ///
    /// The layer's [`VectorStyle::elevation_mode`] is used by default. If
    /// [`VectorStyle::elevation_mode_property`] names a feature property and
    /// that property contains a recognized string mode, the feature uses that
    /// mode instead. Missing or unrecognized properties are ignored.
    ///
    /// If terrain is disabled, ground-mode features clamp to the flat map
    /// plane. If elevation data is unavailable while terrain is enabled, that
    /// coordinate retains its original altitude.
    pub fn drape_on_terrain(&mut self, terrain: &TerrainManager) {
        let default_mode = self.style.elevation_mode;
        let elevation_offset = self.style.elevation_offset as f64;
        let mode_property = self.style.elevation_mode_property.clone();
        for feature in &mut Arc::make_mut(&mut self.features).features {
            let mode = feature_elevation_mode(feature, default_mode, mode_property.as_deref());
            drape_geometry(&mut feature.geometry, terrain, mode, elevation_offset);
        }
    }

    /// Apply sampled terrain elevations before tessellation.
    ///
    /// When `fallback_to_flat` is true, ground-mode coordinates without a
    /// sample are clamped to the flat background map plane.
    pub(crate) fn apply_elevation_samples(
        &mut self,
        samples: &[(GeoCoord, f64)],
        fallback_to_flat: bool,
    ) {
        let lookup: HashMap<(i64, i64), f64> = samples
            .iter()
            .map(|(coord, elev)| (terrain_sample_key(coord), *elev))
            .collect();

        let default_mode = self.style.elevation_mode;
        let elevation_offset = self.style.elevation_offset as f64;
        let mode_property = self.style.elevation_mode_property.clone();
        for feature in &mut Arc::make_mut(&mut self.features).features {
            let mode = feature_elevation_mode(feature, default_mode, mode_property.as_deref());
            apply_elevation_samples_to_geometry(
                &mut feature.geometry,
                &lookup,
                mode,
                elevation_offset,
                fallback_to_flat,
            );
        }
    }

    /// Clamp ground-mode vector features to the flat background map plane.
    pub fn drape_on_flat_map(&mut self) {
        self.apply_elevation_samples(&[], true);
    }

    // -- Tessellation -----------------------------------------------------

    /// Tessellate all features into GPU-ready mesh data.
    ///
    /// - **Polygons** are fan-triangulated (exterior ring only; holes
    ///   are not yet subtracted).
    /// - **Line strings** are stroke-expanded into ribbon quads with
    ///   the configured [`stroke_width`](VectorStyle::stroke_width).
    /// - **Points** are rendered as small axis-aligned quads.
    /// - **Multi\*** and **GeometryCollection** types recurse into
    ///   their children.
    ///
    /// When the style carries data-driven expressions for width or colour,
    /// those are evaluated per feature against each feature's properties.
    ///
    /// All output positions are in the active planar world-space meters.
    ///
    /// `meters_per_pixel` is the current camera resolution (world-space metres
    /// per screen pixel).  It is used to convert pixel-unit style properties
    /// (stroke width, point radius, …) into world-space degree widths so they
    /// render at the intended on-screen size.  Pass `Camera::meters_per_pixel()`
    /// or `Camera::near_meters_per_pixel()` for the calling view.
    pub fn tessellate(
        &self,
        projection: CameraProjection,
        meters_per_pixel: f64,
    ) -> VectorMeshData {
        self.tessellate_impl(projection, meters_per_pixel, None)
    }

    /// Tessellate all features while resolving feature-state-driven styles.
    pub fn tessellate_with_feature_state(
        &self,
        projection: CameraProjection,
        meters_per_pixel: f64,
        feature_state: &HashMap<FeatureStateId, FeatureState>,
    ) -> VectorMeshData {
        self.tessellate_impl(projection, meters_per_pixel, Some(feature_state))
    }

    fn tessellate_impl(
        &self,
        projection: CameraProjection,
        meters_per_pixel: f64,
        feature_state: Option<&HashMap<FeatureStateId, FeatureState>>,
    ) -> VectorMeshData {
        let mut mesh = VectorMeshData {
            layer_name: self.name.clone(),
            data_generation: self.data_generation,
            batch_index: 0,
            render_mode: self.style.render_mode,
            line_depth_policy: self.style.line_depth_policy,
            ..VectorMeshData::default()
        };

        // Convert the caller-supplied resolution to degrees/pixel so that
        // pixel-unit style sizes are correctly scaled in geographic space.
        let degrees_per_pixel = meters_per_pixel / METERS_PER_DEGREE;

        let dd_width = self.style.is_width_data_driven();
        let dd_fill = self.style.is_fill_color_data_driven();
        let dd_color = self.style.is_stroke_color_data_driven();
        let dd_radius = self.style.is_point_radius_data_driven();
        let dd_opacity = self.style.is_opacity_data_driven();
        let default_half_width = match self.style.line_width_unit {
            LineWidthUnit::Pixels => self.style.stroke_width as f64 * degrees_per_pixel,
            LineWidthUnit::Metres => 0.0,
        };

        if dd_width || dd_fill || dd_color || dd_radius || dd_opacity {
            // Data/state-driven path: evaluate style per feature.
            let feature_state_source_id = self.query_source_id.as_deref().unwrap_or(&self.name);
            for (feature_index, feature) in self.features.features.iter().enumerate() {
                let state = feature_state_for(
                    feature_state,
                    Some(feature_state_source_id),
                    feature,
                    feature_index,
                );
                let half_width = if dd_width && self.style.line_width_unit == LineWidthUnit::Pixels
                {
                    self.style.evaluate_width(feature, state) as f64 * degrees_per_pixel
                } else {
                    default_half_width
                };
                if dd_fill || dd_color || dd_radius || dd_width || dd_opacity {
                    let mut feature_style = self.style.clone();
                    if dd_width {
                        feature_style.stroke_width = self.style.evaluate_width(feature, state);
                    }
                    if dd_fill {
                        feature_style.fill_color = self.style.evaluate_fill_color(feature, state);
                    }
                    if dd_color {
                        feature_style.stroke_color =
                            self.style.evaluate_stroke_color(feature, state);
                    }
                    if dd_radius {
                        feature_style.point_radius =
                            self.style.evaluate_point_radius(feature, state);
                    }
                    if dd_opacity {
                        let opacity = self.style.evaluate_opacity(feature, state);
                        feature_style.fill_color[3] *= opacity;
                        feature_style.stroke_color[3] *= opacity;
                        feature_style.symbol_halo_color[3] *= opacity;
                        if let Some(color) = feature_style.line_casing_color.as_mut() {
                            color[3] *= opacity;
                        }
                        if let Some(color) = feature_style.fill_outline_color.as_mut() {
                            color[3] *= opacity;
                        }
                    }
                    tessellate_geometry(
                        &feature.geometry,
                        &feature_style,
                        projection,
                        half_width,
                        meters_per_pixel,
                        &mut mesh,
                    );
                }
            }
        } else {
            // Fast path: uniform width and color for all features.
            for feature in &self.features.features {
                tessellate_geometry(
                    &feature.geometry,
                    &self.style,
                    projection,
                    default_half_width,
                    meters_per_pixel,
                    &mut mesh,
                );
            }
        }

        // Propagate fill-specific style parameters to the mesh data so the
        // renderer has access without needing the full VectorStyle.
        if self.style.render_mode == VectorRenderMode::Fill {
            mesh.fill_translate = self.style.fill_translate;
            mesh.fill_opacity = self.style.fill_opacity;
            mesh.fill_antialias = self.style.fill_antialias;
            mesh.fill_outline_color = self
                .style
                .fill_outline_color
                .unwrap_or(self.style.stroke_color);
        }

        // Propagate line-specific style parameters so the GPU line shader
        // can evaluate dash patterns and cap styles without the full style.
        if self.style.render_mode == VectorRenderMode::Line {
            mesh.line_arrow_size = self.style.line_arrow_size;
            mesh.line_arrow_billboard = self.style.line_arrow_billboard
                && self.style.line_arrow_spacing > 0.0
                && self.style.line_arrow_size > 0.0;
            let valid_pattern = self
                .style
                .dash_array
                .as_ref()
                .filter(|pattern| validate_line_dash(pattern).is_ok());
            if self.style.dash_array.is_some() && valid_pattern.is_none() {
                log::warn!(
                    "vector layer `{}` has an invalid dash pattern; rendering it solid",
                    self.name
                );
            }
            if let Some(pattern) = valid_pattern {
                let scale = meters_per_pixel as f32;
                for (destination, source) in mesh.line_dash_pattern.iter_mut().zip(pattern) {
                    *destination = *source * scale;
                }
                let lengths = &mesh.line_dash_pattern[..pattern.len()];
                if lengths.iter().all(|length| *length > 0.0)
                    && lengths.iter().sum::<f32>().is_finite()
                {
                    mesh.line_dash_count = pattern.len() as u32;
                } else {
                    log::warn!("vector layer `{}` dash lengths are not representable at this view scale; rendering it solid", self.name);
                    mesh.line_dash_pattern.fill(0.0);
                }
            }
            let cap_round = match self.style.line_cap {
                LineCap::Round => 1.0,
                _ => 0.0,
            };
            mesh.line_params = [
                mesh.line_dash_pattern[0],
                mesh.line_dash_pattern[1],
                cap_round,
                0.0,
            ];
            mesh.line_flow_speed_mps = self.style.line_flow_speed_mps;
        }

        // Compute once at build time so renderers can reuse this compact key.
        mesh.refresh_cache_fingerprint();
        mesh
    }

    /// Build symbol-placement candidates for this layer.
    pub fn symbol_candidates(&self) -> Vec<SymbolCandidate> {
        self.symbol_candidates_for_features(&self.features, &self.feature_provenance)
    }

    /// Build symbol-placement candidates from an explicit feature/provenance set.
    pub fn symbol_candidates_for_features(
        &self,
        features: &FeatureCollection,
        feature_provenance: &[Option<FeatureProvenance>],
    ) -> Vec<SymbolCandidate> {
        if self.style.render_mode != VectorRenderMode::Symbol {
            return Vec::new();
        }

        let mut out = Vec::new();
        for (feature_index, feature) in features.features.iter().enumerate() {
            collect_symbol_candidates_from_geometry(
                self.id,
                self.query_layer_id.as_deref(),
                self.query_source_id.as_deref(),
                feature_provenance
                    .get(feature_index)
                    .and_then(|p| p.as_ref()),
                feature_index,
                0,
                feature,
                &feature.geometry,
                &self.style,
                &mut out,
            );
        }
        out
    }
}

fn validate_id(id: &str) -> Result<(), VectorFeatureEditError> {
    if id.trim().is_empty() {
        Err(VectorFeatureEditError::EmptyId)
    } else {
        Ok(())
    }
}

fn feature_index(
    features: &crate::geometry::FeatureCollection,
    id: &str,
) -> Result<usize, VectorFeatureEditError> {
    features
        .features
        .iter()
        .position(|feature| intrinsic_feature_id(feature).as_deref() == Some(id))
        .ok_or_else(|| VectorFeatureEditError::NotFound { id: id.to_owned() })
}

fn set_feature_id(feature: &mut crate::geometry::Feature, id: &str) {
    feature.properties.insert(
        "id".to_owned(),
        crate::geometry::PropertyValue::String(id.to_owned()),
    );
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
fn collect_symbol_candidates_from_geometry(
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
fn estimated_line_label_length_meters(feature: &Feature, style: &VectorStyle) -> f64 {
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

// ---------------------------------------------------------------------------
// Tessellation (module-private)
// ---------------------------------------------------------------------------

/// Recursively tessellate a geometry into `mesh`.
///
/// Multi\* and GeometryCollection variants delegate to their children
/// **by reference** to avoid cloning geometry data.
fn tessellate_geometry(
    geometry: &Geometry,
    style: &VectorStyle,
    projection: CameraProjection,
    half_width: f64,
    meters_per_pixel: f64,
    mesh: &mut VectorMeshData,
) {
    match style.render_mode {
        VectorRenderMode::Generic => {
            tessellate_generic_geometry(geometry, style, projection, half_width, mesh)
        }
        VectorRenderMode::Fill => {
            tessellate_fill_geometry(geometry, style, projection, meters_per_pixel, mesh)
        }
        VectorRenderMode::Line => tessellate_line_geometry(
            geometry,
            style,
            projection,
            half_width,
            meters_per_pixel,
            mesh,
        ),
        VectorRenderMode::Circle => {
            tessellate_circle_geometry(geometry, style, projection, meters_per_pixel, mesh)
        }
        VectorRenderMode::Heatmap => {
            tessellate_heatmap_geometry(geometry, style, projection, meters_per_pixel, mesh)
        }
        VectorRenderMode::FillExtrusion => {
            tessellate_fill_extrusion_geometry(geometry, style, projection, mesh)
        }
        // Symbol layers with text or an icon are drawn exclusively by the
        // placed-symbol pipeline (collision-aware glyph/icon quads). Only a
        // *basic* symbol (no text, no icon -- see `VectorStyle::symbol`)
        // tessellates its square halo+fill marker, so every renderer draws
        // the same thing and labels never get a stray box behind them.
        VectorRenderMode::Symbol
            if style.symbol_text_field.is_none() && style.symbol_icon_image.is_none() =>
        {
            tessellate_symbol_geometry(geometry, style, projection, meters_per_pixel, mesh)
        }
        VectorRenderMode::Symbol => {}
    }
}

fn tessellate_generic_geometry(
    geometry: &Geometry,
    style: &VectorStyle,
    projection: CameraProjection,
    half_width: f64,
    mesh: &mut VectorMeshData,
) {
    match geometry {
        Geometry::Point(p) => append_square_marker(
            mesh,
            &p.coord,
            projection,
            half_width * METERS_PER_DEGREE,
            style.fill_color,
        ),
        Geometry::LineString(ls) => append_stroked_line(
            mesh,
            &ls.coords,
            projection,
            half_width,
            style.stroke_color,
            style,
        ),
        Geometry::Polygon(poly) => {
            append_polygon_fill(mesh, &poly.exterior, projection, style.fill_color, None);
            if style.stroke_width > 0.0 {
                append_stroked_line(
                    mesh,
                    &poly.exterior,
                    projection,
                    half_width,
                    style.stroke_color,
                    style,
                );
                for hole in &poly.interiors {
                    append_stroked_line(
                        mesh,
                        hole,
                        projection,
                        half_width,
                        style.stroke_color,
                        style,
                    );
                }
            }
        }
        Geometry::MultiPoint(mp) => {
            for p in &mp.points {
                tessellate_generic_geometry(
                    &Geometry::Point(p.clone()),
                    style,
                    projection,
                    half_width,
                    mesh,
                );
            }
        }
        Geometry::MultiLineString(mls) => {
            for ls in &mls.lines {
                tessellate_generic_geometry(
                    &Geometry::LineString(ls.clone()),
                    style,
                    projection,
                    half_width,
                    mesh,
                );
            }
        }
        Geometry::MultiPolygon(mpoly) => {
            for poly in &mpoly.polygons {
                tessellate_generic_geometry(
                    &Geometry::Polygon(poly.clone()),
                    style,
                    projection,
                    half_width,
                    mesh,
                );
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                tessellate_generic_geometry(g, style, projection, half_width, mesh);
            }
        }
    }
}

fn tessellate_fill_geometry(
    geometry: &Geometry,
    style: &VectorStyle,
    projection: CameraProjection,
    meters_per_pixel: f64,
    mesh: &mut VectorMeshData,
) {
    // Carry the pattern image to the mesh so the renderer can access it.
    if style.fill_pattern.is_some() && mesh.fill_pattern.is_none() {
        mesh.fill_pattern = style.fill_pattern.clone();
    }

    let degrees_per_pixel = meters_per_pixel / METERS_PER_DEGREE;

    match geometry {
        Geometry::Polygon(poly) => {
            append_polygon_fill(
                mesh,
                &poly.exterior,
                projection,
                style.fill_color,
                style.fill_pattern.as_deref(),
            );
            if style.stroke_width > 0.0 {
                let half_width = style.stroke_width as f64 * degrees_per_pixel;
                append_stroked_line(
                    mesh,
                    &poly.exterior,
                    projection,
                    half_width,
                    style.stroke_color,
                    style,
                );
                for hole in &poly.interiors {
                    append_stroked_line(
                        mesh,
                        hole,
                        projection,
                        half_width,
                        style.stroke_color,
                        style,
                    );
                }
            }
        }
        Geometry::MultiPolygon(mpoly) => {
            for poly in &mpoly.polygons {
                tessellate_fill_geometry(
                    &Geometry::Polygon(poly.clone()),
                    style,
                    projection,
                    meters_per_pixel,
                    mesh,
                );
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                tessellate_fill_geometry(g, style, projection, meters_per_pixel, mesh);
            }
        }
        _ => {}
    }
}

fn tessellate_line_geometry(
    geometry: &Geometry,
    style: &VectorStyle,
    projection: CameraProjection,
    half_width: f64,
    meters_per_pixel: f64,
    mesh: &mut VectorMeshData,
) {
    // Carry the pattern image to the mesh so the renderer can access it.
    if style.line_pattern.is_some() && mesh.line_pattern.is_none() {
        mesh.line_pattern = style.line_pattern.clone();
    }

    match geometry {
        Geometry::LineString(ls) => {
            let width = resolve_line_half_width(style, half_width);
            append_styled_line(mesh, &ls.coords, projection, width, meters_per_pixel, style);
        }
        Geometry::Polygon(poly) => {
            let exterior_width = resolve_line_half_width(style, half_width);
            append_styled_line(
                mesh,
                &poly.exterior,
                projection,
                exterior_width,
                meters_per_pixel,
                style,
            );
            for hole in &poly.interiors {
                let hole_width = resolve_line_half_width(style, half_width);
                append_styled_line(mesh, hole, projection, hole_width, meters_per_pixel, style);
            }
        }
        Geometry::MultiLineString(mls) => {
            for ls in &mls.lines {
                tessellate_line_geometry(
                    &Geometry::LineString(ls.clone()),
                    style,
                    projection,
                    half_width,
                    meters_per_pixel,
                    mesh,
                );
            }
        }
        Geometry::MultiPolygon(mpoly) => {
            for poly in &mpoly.polygons {
                tessellate_line_geometry(
                    &Geometry::Polygon(poly.clone()),
                    style,
                    projection,
                    half_width,
                    meters_per_pixel,
                    mesh,
                );
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                tessellate_line_geometry(g, style, projection, half_width, meters_per_pixel, mesh);
            }
        }
        _ => {}
    }
}

fn resolve_line_half_width(style: &VectorStyle, pixel_half_width: f64) -> f64 {
    if style.line_width_unit == LineWidthUnit::Pixels {
        return pixel_half_width * METERS_PER_DEGREE;
    }
    style.stroke_width as f64 * 0.5
}

fn tessellate_circle_geometry(
    geometry: &Geometry,
    style: &VectorStyle,
    projection: CameraProjection,
    meters_per_pixel: f64,
    mesh: &mut VectorMeshData,
) {
    match geometry {
        Geometry::Point(p) => {
            let radius = style.point_radius as f64 * meters_per_pixel;
            let stroke_w = style.stroke_width.max(0.0) as f64 * meters_per_pixel;
            append_circle(
                mesh,
                &p.coord,
                projection,
                radius,
                style.fill_color,
                Some((style.stroke_color, stroke_w)),
            );

            // Also populate the instanced circle data used by the WGPU
            // SDF circle pipeline (screen-aligned quads evaluated by the
            // fragment shader).
            let w = projection.project(&p.coord);
            mesh.circle_instances.push(CircleInstanceData {
                center: [w.position.x, w.position.y, w.position.z],
                radius: radius as f32,
                color: style.fill_color,
                stroke_color: style.stroke_color,
                stroke_width: stroke_w as f32,
                blur: 0.0,
            });
        }
        Geometry::MultiPoint(mp) => {
            for p in &mp.points {
                tessellate_circle_geometry(
                    &Geometry::Point(p.clone()),
                    style,
                    projection,
                    meters_per_pixel,
                    mesh,
                );
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                tessellate_circle_geometry(g, style, projection, meters_per_pixel, mesh);
            }
        }
        _ => {}
    }
}

fn tessellate_heatmap_geometry(
    geometry: &Geometry,
    style: &VectorStyle,
    projection: CameraProjection,
    meters_per_pixel: f64,
    mesh: &mut VectorMeshData,
) {
    match geometry {
        Geometry::Point(p) => {
            let radius = style.heatmap_radius.max(0.0) as f64 * meters_per_pixel;
            append_heat_blob(
                mesh,
                &p.coord,
                projection,
                radius,
                style.fill_color,
                style.heatmap_intensity.max(0.0),
            );

            // Also populate the instanced heatmap data used by the WGPU
            // two-pass heatmap pipeline (accumulation + colormap).
            let w = projection.project(&p.coord);
            let weight = style.heatmap_intensity.max(0.0) as f64;
            mesh.heatmap_points
                .push([w.position.x, w.position.y, weight, radius]);
        }
        Geometry::MultiPoint(mp) => {
            for p in &mp.points {
                tessellate_heatmap_geometry(
                    &Geometry::Point(p.clone()),
                    style,
                    projection,
                    meters_per_pixel,
                    mesh,
                );
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                tessellate_heatmap_geometry(g, style, projection, meters_per_pixel, mesh);
            }
        }
        _ => {}
    }
}

fn tessellate_fill_extrusion_geometry(
    geometry: &Geometry,
    style: &VectorStyle,
    projection: CameraProjection,
    mesh: &mut VectorMeshData,
) {
    match geometry {
        Geometry::Polygon(poly) => append_extruded_polygon(mesh, &poly.exterior, projection, style),
        Geometry::MultiPolygon(mpoly) => {
            for poly in &mpoly.polygons {
                append_extruded_polygon(mesh, &poly.exterior, projection, style);
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                tessellate_fill_extrusion_geometry(g, style, projection, mesh);
            }
        }
        _ => {}
    }
}

fn tessellate_symbol_geometry(
    geometry: &Geometry,
    style: &VectorStyle,
    projection: CameraProjection,
    meters_per_pixel: f64,
    mesh: &mut VectorMeshData,
) {
    match geometry {
        Geometry::Point(p) => {
            let size = style.symbol_size.max(0.0) as f64 * meters_per_pixel;
            append_square_marker(
                mesh,
                &p.coord,
                projection,
                size * 1.35,
                style.symbol_halo_color,
            );
            append_square_marker(mesh, &p.coord, projection, size, style.fill_color);
        }
        Geometry::MultiPoint(mp) => {
            for p in &mp.points {
                tessellate_symbol_geometry(
                    &Geometry::Point(p.clone()),
                    style,
                    projection,
                    meters_per_pixel,
                    mesh,
                );
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                tessellate_symbol_geometry(g, style, projection, meters_per_pixel, mesh);
            }
        }
        _ => {}
    }
}

fn append_polygon_fill(
    mesh: &mut VectorMeshData,
    coords: &[GeoCoord],
    projection: CameraProjection,
    color: [f32; 4],
    pattern: Option<&PatternImage>,
) {
    let ring = normalized_ring(coords);
    if ring.len() < 3 {
        return;
    }
    let indices = tessellator::triangulate_polygon(&ring);
    let base = mesh.positions.len() as u32;
    for coord in &ring {
        let w = projection.project(coord);
        mesh.positions
            .push([w.position.x, w.position.y, w.position.z]);
        mesh.colors.push(color);

        // Generate pattern UVs when a fill-pattern is present.
        // One pattern repetition = pattern dimensions in meters.
        // World-space position is already in meters, so UV = pos / size.
        if let Some(pat) = pattern {
            let u = w.position.x as f32 / pat.width.max(1) as f32;
            let v = w.position.y as f32 / pat.height.max(1) as f32;
            mesh.fill_pattern_uvs.push([u, v]);
        }
    }
    for idx in indices {
        mesh.indices.push(base + idx);
    }
}

fn append_stroked_line(
    mesh: &mut VectorMeshData,
    coords: &[GeoCoord],
    projection: CameraProjection,
    half_width: f64,
    color: [f32; 4],
    style: &VectorStyle,
) {
    let metric_origin = if style.render_mode == VectorRenderMode::Line {
        coords.first().copied()
    } else {
        None
    };
    let metric_cos_lat =
        metric_origin.map_or(1.0, |origin| origin.lat.to_radians().cos().abs().max(1e-6));
    let result = if let Some(origin) = metric_origin {
        tessellator::stroke_line_in_plane(
            coords.len(),
            |i| {
                let coord = coords[i];
                [
                    (coord.lon - origin.lon) * METERS_PER_DEGREE * metric_cos_lat,
                    (coord.lat - origin.lat) * METERS_PER_DEGREE,
                ]
            },
            half_width,
            style.line_cap,
            style.line_join,
            style.miter_limit,
        )
    } else {
        tessellator::stroke_line_styled(
            coords,
            half_width,
            style.line_cap,
            style.line_join,
            style.miter_limit,
        )
    };
    if result.positions.is_empty() {
        return;
    }

    // Pre-compute normalized distances for gradient evaluation.
    let gradient_max_dist = if style.line_gradient.is_some() {
        result
            .distances
            .iter()
            .cloned()
            .fold(0.0_f64, f64::max)
            .max(f64::EPSILON)
    } else {
        1.0
    };

    // Track left/right side alternation for line-pattern V coordinate.
    // Body vertices (cap_join = 0) are always pushed in left-right pairs
    // by the tessellator: left = 0.0, right = 1.0.
    // Cap/join fan vertices (cap_join = 1) get V = 0.5.
    let has_pattern = style.line_pattern.is_some();
    let pat_width = style
        .line_pattern
        .as_ref()
        .map_or(1.0_f32, |p| p.width.max(1) as f32);
    let mut body_side = false; // false = left (V=0), true = right (V=1)
    let mut projected_distances = Vec::new();
    if metric_origin.is_some() {
        projected_distances.reserve(coords.len());
        let mut previous: Option<glam::DVec3> = None;
        let mut length = 0.0;
        for coord in coords {
            let p = projection
                .project(&GeoCoord::from_lat_lon(coord.lat, coord.lon))
                .position;
            if let Some(previous) = previous {
                length += p.distance(previous);
            }
            projected_distances.push(length);
            previous = Some(p);
        }
    }

    let base = mesh.positions.len() as u32;
    for (i, pos) in result.positions.iter().enumerate() {
        let distance = result.distances[i];
        let centerline = &result.centerline_distances;
        let end = centerline
            .partition_point(|&d| d < distance)
            .min(coords.len() - 1);
        let start = end.saturating_sub(1);
        let span = centerline[end] - centerline[start];
        let fraction = if span > 0.0 {
            ((distance - centerline[start]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let altitude = coords[start].alt + (coords[end].alt - coords[start].alt) * fraction;
        let coord = if let Some(origin) = metric_origin {
            GeoCoord::new(
                origin.lat + pos[1] / METERS_PER_DEGREE,
                origin.lon + pos[0] / (METERS_PER_DEGREE * metric_cos_lat),
                altitude,
            )
        } else {
            GeoCoord::new(pos[1], pos[0], altitude)
        };
        let w = projection.project(&coord);
        mesh.positions
            .push([w.position.x, w.position.y, w.position.z]);

        // When a gradient is present, override the vertex colour with
        // the ramp evaluated at the normalised distance along the line.
        let vertex_color = if let Some(ref ramp) = style.line_gradient {
            let t = (result.distances[i] / gradient_max_dist) as f32;
            let mut gradient = ramp.evaluate(t);
            gradient[3] *= color[3];
            gradient
        } else {
            color
        };
        mesh.colors.push(vertex_color);

        mesh.line_normals
            .push([result.normals[i][0] as f32, result.normals[i][1] as f32]);
        mesh.line_arrow_direction_z.push(0.0);
        let dist_meters = if metric_origin.is_some() {
            let a = projected_distances[start];
            (a + (projected_distances[end] - a) * fraction) as f32
        } else {
            (result.distances[i] * METERS_PER_DEGREE) as f32
        };
        mesh.line_distances.push(dist_meters);
        mesh.line_cap_joins.push(result.cap_join[i]);

        // Generate line-pattern UVs when a pattern is present.
        // U = distance_meters / pattern_width (repeats via GPU sampler).
        // V = perpendicular position across line width [0 = left, 1 = right].
        if has_pattern {
            let u = dist_meters / pat_width;
            let v = if result.cap_join[i] > 0.5 {
                // Cap/join fan vertex — map to centre.
                0.5
            } else {
                // Body vertex — alternate left (0) / right (1).
                let v = if body_side { 1.0 } else { 0.0 };
                body_side = !body_side;
                v
            };
            mesh.line_pattern_uvs.push([u, v]);
        }
    }
    for idx in &result.indices {
        mesh.indices.push(base + idx);
    }
}

fn append_styled_line(
    mesh: &mut VectorMeshData,
    coords: &[GeoCoord],
    projection: CameraProjection,
    stroke_width: f64,
    meters_per_pixel: f64,
    style: &VectorStyle,
) {
    let pixel_to_local = if style.render_mode == VectorRenderMode::Line
        && projection == CameraProjection::WebMercator
    {
        coords
            .first()
            .map_or(1.0, |coord| coord.lat.to_radians().cos().abs().max(1e-6))
    } else {
        1.0
    };
    let stroke_width = if style.line_width_unit == LineWidthUnit::Pixels {
        stroke_width * pixel_to_local
    } else {
        stroke_width
    };
    if let Some(casing_color) = style.line_casing_color {
        let casing_width = style.line_casing_width;
        if casing_width.is_finite() && casing_width > 0.0 {
            let mut casing_style = style.clone();
            casing_style.line_gradient = None;
            let casing_half_width = if style.render_mode == VectorRenderMode::Line {
                casing_width as f64 * meters_per_pixel * pixel_to_local
            } else {
                casing_width as f64 * meters_per_pixel / METERS_PER_DEGREE
            };
            append_stroked_line(
                mesh,
                coords,
                projection,
                stroke_width + casing_half_width,
                casing_color,
                &casing_style,
            );
        }
    }

    append_stroked_line(
        mesh,
        coords,
        projection,
        stroke_width,
        style.stroke_color,
        style,
    );
    append_direction_arrowheads(mesh, coords, projection, meters_per_pixel, style);
}

/// Append pixel-spaced, line-following arrow triangles to the shared line
/// mesh. This keeps placement in the engine and uses the same world-space
/// projection as the line stroke.
fn append_direction_arrowheads(
    mesh: &mut VectorMeshData,
    coords: &[GeoCoord],
    projection: CameraProjection,
    meters_per_pixel: f64,
    style: &VectorStyle,
) {
    let spacing = style.line_arrow_spacing as f64 * meters_per_pixel;
    let size = style.line_arrow_size as f64 * meters_per_pixel;
    if !spacing.is_finite()
        || !size.is_finite()
        || spacing <= 0.0
        || size <= 0.0
        || coords.len() < 2
        || !meters_per_pixel.is_finite()
        || meters_per_pixel <= 0.0
    {
        return;
    }

    let projected: Vec<_> = coords
        .iter()
        .map(|coord| {
            let point = projection.project(coord);
            [point.position.x, point.position.y, point.position.z]
        })
        .collect();
    let segment_lengths: Vec<f64> = projected
        .windows(2)
        .map(|pair| {
            let dx = pair[1][0] - pair[0][0];
            let dy = pair[1][1] - pair[0][1];
            (dx * dx + dy * dy).sqrt()
        })
        .collect();
    let total_length: f64 = segment_lengths.iter().sum();
    if !total_length.is_finite() || total_length <= size {
        return;
    }

    let pattern_width = style
        .line_pattern
        .as_ref()
        .map_or(1.0, |pattern| pattern.width.max(1) as f32);
    let mut distance = spacing * 0.5;
    while distance < total_length {
        let mut segment_start = 0.0;
        let mut located = None;
        for (index, segment_length) in segment_lengths.iter().copied().enumerate() {
            if segment_length > 0.0 && distance <= segment_start + segment_length {
                let t = (distance - segment_start) / segment_length;
                let start = projected[index];
                let end = projected[index + 1];
                let tangent = [
                    (end[0] - start[0]) / segment_length,
                    (end[1] - start[1]) / segment_length,
                    (end[2] - start[2]) / segment_length,
                ];
                located = Some((
                    [
                        start[0] + (end[0] - start[0]) * t,
                        start[1] + (end[1] - start[1]) * t,
                        start[2] + (end[2] - start[2]) * t,
                    ],
                    tangent,
                ));
                break;
            }
            segment_start += segment_length;
        }

        if let Some((tip, tangent)) = located {
            let base_center = [tip[0] - tangent[0] * size, tip[1] - tangent[1] * size];
            let half_width = size * 0.55;
            let normal = [-tangent[1], tangent[0]];
            let base = mesh.positions.len() as u32;
            let vertices = if style.line_arrow_billboard {
                [tip, tip, tip]
            } else {
                [
                    tip,
                    [
                        base_center[0] + normal[0] * half_width,
                        base_center[1] + normal[1] * half_width,
                        tip[2],
                    ],
                    [
                        base_center[0] - normal[0] * half_width,
                        base_center[1] - normal[1] * half_width,
                        tip[2],
                    ],
                ]
            };
            let gradient_color = style
                .line_gradient
                .as_ref()
                .map_or(style.stroke_color, |ramp| {
                    let mut gradient = ramp.evaluate((distance / total_length) as f32);
                    gradient[3] *= style.stroke_color[3];
                    gradient
                });
            for (vertex_index, position) in vertices.into_iter().enumerate() {
                mesh.positions.push(position);
                mesh.colors.push(gradient_color);
                mesh.line_normals.push(if style.line_arrow_billboard {
                    [tangent[0] as f32, tangent[1] as f32]
                } else {
                    [0.0, 0.0]
                });
                mesh.line_arrow_direction_z
                    .push(if style.line_arrow_billboard {
                        tangent[2] as f32
                    } else {
                        0.0
                    });
                // 2.0 marks arrow triangles so line shaders can keep them
                // solid even when the route stroke uses a dash pattern.
                mesh.line_distances.push(vertex_index as f32);
                mesh.line_cap_joins.push(2.0);
                if style.line_pattern.is_some() {
                    mesh.line_pattern_uvs
                        .push([distance as f32 / pattern_width, 0.5]);
                }
            }
            mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
        }

        distance += spacing;
    }
}

fn append_square_marker(
    mesh: &mut VectorMeshData,
    coord: &GeoCoord,
    projection: CameraProjection,
    half_size: f64,
    color: [f32; 4],
) {
    let w = projection.project(coord);
    let base = mesh.positions.len() as u32;
    mesh.positions.push([
        w.position.x - half_size,
        w.position.y - half_size,
        w.position.z,
    ]);
    mesh.positions.push([
        w.position.x + half_size,
        w.position.y - half_size,
        w.position.z,
    ]);
    mesh.positions.push([
        w.position.x + half_size,
        w.position.y + half_size,
        w.position.z,
    ]);
    mesh.positions.push([
        w.position.x - half_size,
        w.position.y + half_size,
        w.position.z,
    ]);
    for _ in 0..4 {
        mesh.colors.push(color);
    }
    mesh.indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn append_circle(
    mesh: &mut VectorMeshData,
    coord: &GeoCoord,
    projection: CameraProjection,
    radius: f64,
    fill_color: [f32; 4],
    outline: Option<([f32; 4], f64)>,
) {
    append_radial_fan(mesh, coord, projection, radius, fill_color, fill_color);
    if let Some((outline_color, outline_width)) = outline {
        if outline_width > 0.0 {
            let outer = radius + outline_width;
            append_ring(mesh, coord, projection, radius, outer, outline_color);
        }
    }
}

fn append_heat_blob(
    mesh: &mut VectorMeshData,
    coord: &GeoCoord,
    projection: CameraProjection,
    radius: f64,
    color: [f32; 4],
    intensity: f32,
) {
    let mut center_color = color;
    center_color[3] = (center_color[3] * intensity).clamp(0.0, 1.0);
    let mut edge_color = color;
    edge_color[3] = 0.0;
    append_radial_fan(mesh, coord, projection, radius, center_color, edge_color);
}

fn append_radial_fan(
    mesh: &mut VectorMeshData,
    coord: &GeoCoord,
    projection: CameraProjection,
    radius: f64,
    center_color: [f32; 4],
    edge_color: [f32; 4],
) {
    let center = projection.project(coord);
    let base = mesh.positions.len() as u32;
    mesh.positions
        .push([center.position.x, center.position.y, center.position.z]);
    mesh.colors.push(center_color);
    for i in 0..=DEFAULT_CIRCLE_SEGMENTS {
        let t = i as f64 / DEFAULT_CIRCLE_SEGMENTS as f64;
        let angle = std::f64::consts::TAU * t;
        mesh.positions.push([
            center.position.x + radius * angle.cos(),
            center.position.y + radius * angle.sin(),
            center.position.z,
        ]);
        mesh.colors.push(edge_color);
    }
    for i in 1..=DEFAULT_CIRCLE_SEGMENTS as u32 {
        mesh.indices
            .extend_from_slice(&[base, base + i, base + i + 1]);
    }
}

fn append_ring(
    mesh: &mut VectorMeshData,
    coord: &GeoCoord,
    projection: CameraProjection,
    inner_radius: f64,
    outer_radius: f64,
    color: [f32; 4],
) {
    if outer_radius <= inner_radius {
        return;
    }
    let center = projection.project(coord);
    let base = mesh.positions.len() as u32;
    for i in 0..=DEFAULT_CIRCLE_SEGMENTS {
        let t = i as f64 / DEFAULT_CIRCLE_SEGMENTS as f64;
        let angle = std::f64::consts::TAU * t;
        let (sin, cos) = angle.sin_cos();
        mesh.positions.push([
            center.position.x + inner_radius * cos,
            center.position.y + inner_radius * sin,
            center.position.z,
        ]);
        mesh.colors.push(color);
        mesh.positions.push([
            center.position.x + outer_radius * cos,
            center.position.y + outer_radius * sin,
            center.position.z,
        ]);
        mesh.colors.push(color);
    }
    for i in 0..DEFAULT_CIRCLE_SEGMENTS as u32 {
        let a = base + i * 2;
        mesh.indices
            .extend_from_slice(&[a, a + 1, a + 2, a + 1, a + 3, a + 2]);
    }
}

fn append_extruded_polygon(
    mesh: &mut VectorMeshData,
    coords: &[GeoCoord],
    projection: CameraProjection,
    style: &VectorStyle,
) {
    let ring = normalized_ring(coords);
    if ring.len() < 3 {
        return;
    }

    // --- Top surface ---
    let top_base = mesh.positions.len() as u32;
    for coord in &ring {
        let w = projection.project(coord);
        mesh.positions.push([
            w.position.x,
            w.position.y,
            coord.alt + style.extrusion_base as f64 + style.extrusion_height as f64,
        ]);
        mesh.colors.push(style.fill_color);
        mesh.normals.push([0.0, 0.0, 1.0]); // top face points up
    }
    for idx in tessellator::triangulate_polygon(&ring) {
        mesh.indices.push(top_base + idx);
    }

    // --- Side faces ---
    let side_color = [
        style.fill_color[0] * 0.75,
        style.fill_color[1] * 0.75,
        style.fill_color[2] * 0.75,
        style.fill_color[3],
    ];

    for i in 0..ring.len() {
        let a = &ring[i];
        let b = &ring[(i + 1) % ring.len()];
        let wa = projection.project(a);
        let wb = projection.project(b);
        let base_z_a = a.alt + style.extrusion_base as f64;
        let base_z_b = b.alt + style.extrusion_base as f64;
        let top_z_a = base_z_a + style.extrusion_height as f64;
        let top_z_b = base_z_b + style.extrusion_height as f64;

        // Outward-facing normal for this wall quad.
        // Edge direction: a→b in the XY plane.  Normal = perpendicular in XY, no Z.
        let dx = (wb.position.x - wa.position.x) as f32;
        let dy = (wb.position.y - wa.position.y) as f32;
        let len = (dx * dx + dy * dy).sqrt().max(1e-12);
        let normal = [dy / len, -dx / len, 0.0];

        let base = mesh.positions.len() as u32;
        mesh.positions
            .push([wa.position.x, wa.position.y, base_z_a]);
        mesh.positions
            .push([wb.position.x, wb.position.y, base_z_b]);
        mesh.positions.push([wb.position.x, wb.position.y, top_z_b]);
        mesh.positions.push([wa.position.x, wa.position.y, top_z_a]);
        for _ in 0..4 {
            mesh.colors.push(side_color);
            mesh.normals.push(normal);
        }
        mesh.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn normalized_ring(coords: &[GeoCoord]) -> Vec<GeoCoord> {
    if coords.len() > 1 {
        let first = coords.first().expect("ring first");
        let last = coords.last().expect("ring last");
        if (first.lat - last.lat).abs() < 1e-12
            && (first.lon - last.lon).abs() < 1e-12
            && (first.alt - last.alt).abs() < 1e-6
        {
            return coords[..coords.len() - 1].to_vec();
        }
    }
    coords.to_vec()
}

// ---------------------------------------------------------------------------
// Terrain draping (module-private)
// ---------------------------------------------------------------------------

/// Recursively drape all coordinates in a geometry onto terrain.
fn drape_geometry(
    geometry: &mut Geometry,
    terrain: &TerrainManager,
    mode: VectorElevationMode,
    elevation_offset: f64,
) {
    if mode == VectorElevationMode::Source {
        return;
    }

    match geometry {
        Geometry::Point(p) => {
            drape_coord(&mut p.coord, terrain, mode, elevation_offset);
        }
        Geometry::LineString(ls) => {
            drape_coords(&mut ls.coords, terrain, mode, elevation_offset);
        }
        Geometry::Polygon(poly) => {
            drape_coords(&mut poly.exterior, terrain, mode, elevation_offset);
            for hole in &mut poly.interiors {
                drape_coords(hole, terrain, mode, elevation_offset);
            }
        }
        Geometry::MultiPoint(mp) => {
            for p in &mut mp.points {
                drape_coord(&mut p.coord, terrain, mode, elevation_offset);
            }
        }
        Geometry::MultiLineString(mls) => {
            for ls in &mut mls.lines {
                drape_coords(&mut ls.coords, terrain, mode, elevation_offset);
            }
        }
        Geometry::MultiPolygon(mpoly) => {
            for poly in &mut mpoly.polygons {
                drape_coords(&mut poly.exterior, terrain, mode, elevation_offset);
                for hole in &mut poly.interiors {
                    drape_coords(hole, terrain, mode, elevation_offset);
                }
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                drape_geometry(g, terrain, mode, elevation_offset);
            }
        }
    }
}

/// Drape a coordinate slice onto terrain.
fn drape_coords(
    coords: &mut [GeoCoord],
    terrain: &TerrainManager,
    mode: VectorElevationMode,
    elevation_offset: f64,
) {
    for coord in coords.iter_mut() {
        drape_coord(coord, terrain, mode, elevation_offset);
    }
}

fn drape_coord(
    coord: &mut GeoCoord,
    terrain: &TerrainManager,
    mode: VectorElevationMode,
    elevation_offset: f64,
) {
    if !terrain.enabled() {
        match mode {
            VectorElevationMode::Ground => coord.alt = elevation_offset,
            VectorElevationMode::Source => {}
            VectorElevationMode::RelativeToGround => coord.alt += elevation_offset,
        }
        return;
    }

    if let Some(elev) = terrain.elevation_at(coord) {
        match mode {
            VectorElevationMode::Ground => coord.alt = elev + elevation_offset,
            VectorElevationMode::Source => {}
            VectorElevationMode::RelativeToGround => coord.alt += elev + elevation_offset,
        }
    }
}

fn apply_elevation_samples_to_geometry(
    geometry: &mut Geometry,
    lookup: &HashMap<(i64, i64), f64>,
    mode: VectorElevationMode,
    elevation_offset: f64,
    fallback_to_flat: bool,
) {
    if mode == VectorElevationMode::Source {
        return;
    }

    match geometry {
        Geometry::Point(p) => {
            apply_elevation_samples_to_coord(
                &mut p.coord,
                lookup,
                mode,
                elevation_offset,
                fallback_to_flat,
            );
        }
        Geometry::LineString(ls) => {
            apply_elevation_samples_to_coords(
                &mut ls.coords,
                lookup,
                mode,
                elevation_offset,
                fallback_to_flat,
            );
        }
        Geometry::Polygon(poly) => {
            apply_elevation_samples_to_coords(
                &mut poly.exterior,
                lookup,
                mode,
                elevation_offset,
                fallback_to_flat,
            );
            for hole in &mut poly.interiors {
                apply_elevation_samples_to_coords(
                    hole,
                    lookup,
                    mode,
                    elevation_offset,
                    fallback_to_flat,
                );
            }
        }
        Geometry::MultiPoint(mp) => {
            for p in &mut mp.points {
                apply_elevation_samples_to_coord(
                    &mut p.coord,
                    lookup,
                    mode,
                    elevation_offset,
                    fallback_to_flat,
                );
            }
        }
        Geometry::MultiLineString(mls) => {
            for ls in &mut mls.lines {
                apply_elevation_samples_to_coords(
                    &mut ls.coords,
                    lookup,
                    mode,
                    elevation_offset,
                    fallback_to_flat,
                );
            }
        }
        Geometry::MultiPolygon(mpoly) => {
            for poly in &mut mpoly.polygons {
                apply_elevation_samples_to_coords(
                    &mut poly.exterior,
                    lookup,
                    mode,
                    elevation_offset,
                    fallback_to_flat,
                );
                for hole in &mut poly.interiors {
                    apply_elevation_samples_to_coords(
                        hole,
                        lookup,
                        mode,
                        elevation_offset,
                        fallback_to_flat,
                    );
                }
            }
        }
        Geometry::GeometryCollection(geoms) => {
            for g in geoms {
                apply_elevation_samples_to_geometry(
                    g,
                    lookup,
                    mode,
                    elevation_offset,
                    fallback_to_flat,
                );
            }
        }
    }
}

fn apply_elevation_samples_to_coords(
    coords: &mut [GeoCoord],
    lookup: &HashMap<(i64, i64), f64>,
    mode: VectorElevationMode,
    elevation_offset: f64,
    fallback_to_flat: bool,
) {
    for coord in coords.iter_mut() {
        apply_elevation_samples_to_coord(coord, lookup, mode, elevation_offset, fallback_to_flat);
    }
}

fn apply_elevation_samples_to_coord(
    coord: &mut GeoCoord,
    lookup: &HashMap<(i64, i64), f64>,
    mode: VectorElevationMode,
    elevation_offset: f64,
    fallback_to_flat: bool,
) {
    if let Some(elev) = lookup.get(&terrain_sample_key(coord)) {
        match mode {
            VectorElevationMode::Ground => coord.alt = *elev + elevation_offset,
            VectorElevationMode::Source => {}
            VectorElevationMode::RelativeToGround => coord.alt += *elev + elevation_offset,
        }
    } else if fallback_to_flat {
        match mode {
            VectorElevationMode::Ground => coord.alt = elevation_offset,
            VectorElevationMode::Source => {}
            VectorElevationMode::RelativeToGround => coord.alt += elevation_offset,
        }
    }
}

fn terrain_sample_key(coord: &GeoCoord) -> (i64, i64) {
    (
        (coord.lat * 100_000.0).round() as i64,
        (coord.lon * 100_000.0).round() as i64,
    )
}

pub(crate) fn elevation_samples_fingerprint(
    samples: &[(GeoCoord, f64)],
    fallback_to_flat: bool,
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    fallback_to_flat.hash(&mut hasher);
    samples.len().hash(&mut hasher);
    for (coord, elev) in samples {
        terrain_sample_key(coord).hash(&mut hasher);
        elev.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}

fn feature_elevation_mode(
    feature: &Feature,
    default_mode: VectorElevationMode,
    property_name: Option<&str>,
) -> VectorElevationMode {
    property_name
        .and_then(|property_name| feature.properties.get(property_name))
        .and_then(VectorElevationMode::from_property_value)
        .unwrap_or(default_mode)
}

// ---------------------------------------------------------------------------
// Layer trait implementation
// ---------------------------------------------------------------------------

impl Layer for VectorLayer {
    fn id(&self) -> LayerId {
        self.id
    }

    fn kind(&self) -> crate::layer::LayerKind {
        crate::layer::LayerKind::Vector
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn visible(&self) -> bool {
        self.visible
    }

    fn set_visible(&mut self, visible: bool) {
        self.visible = visible;
    }

    fn opacity(&self) -> f32 {
        self.opacity
    }

    fn set_opacity(&mut self, opacity: f32) {
        self.opacity = opacity.clamp(0.0, 1.0);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::camera_projection::CameraProjection;
    use crate::geometry::{
        Feature, LineString, MultiLineString, MultiPoint, MultiPolygon, Point, Polygon,
        PropertyValue,
    };
    use crate::layer::Layer;
    use crate::terrain::{
        ElevationSource, FlatElevationSource, TerrainConfig, TerrainError, TerrainManager,
    };
    use crate::BoolExpression;
    use rustial_math::{ElevationGrid, TileId, WebMercator, WorldBounds, WorldCoord};
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    // =====================================================================
    // Helpers
    // =====================================================================

    fn make_layer(geometry: Geometry) -> VectorLayer {
        let features = FeatureCollection {
            features: vec![Feature {
                geometry,
                properties: HashMap::new(),
            }],
        };
        VectorLayer::new("test", features, VectorStyle::default())
    }

    fn line_label_metrics_test_lock() -> &'static Mutex<()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
    }

    fn identified_feature(id: &str, geometry: Geometry) -> Feature {
        let mut properties = HashMap::new();
        properties.insert("id".to_owned(), PropertyValue::String(id.to_owned()));
        Feature {
            geometry,
            properties,
        }
    }

    #[test]
    fn spatial_grid_candidates_cover_wrapped_query_bounds() {
        let layer = VectorLayer::new(
            "grid",
            FeatureCollection {
                features: vec![
                    identified_feature(
                        "west",
                        Geometry::Point(Point {
                            coord: GeoCoord::from_lat_lon(0.0, -179.95),
                        }),
                    ),
                    identified_feature(
                        "east",
                        Geometry::Point(Point {
                            coord: GeoCoord::from_lat_lon(0.0, 179.95),
                        }),
                    ),
                ],
            },
            VectorStyle::default(),
        );

        let east_wrapped =
            GeoBounds::from_center_radius(GeoCoord::from_lat_lon(0.0, 179.98), 6_000.0);
        let west_wrapped =
            GeoBounds::from_center_radius(GeoCoord::from_lat_lon(0.0, -179.98), 6_000.0);

        let east_candidates = layer.feature_candidates(east_wrapped);
        let west_candidates = layer.feature_candidates(west_wrapped);

        assert_eq!(east_candidates, vec![0, 1]);
        assert_eq!(west_candidates, vec![0, 1]);
    }

    #[test]
    fn atomic_feature_edits_commit_once_and_preserve_ids() {
        let mut layer = VectorLayer::new(
            "test",
            FeatureCollection {
                features: vec![identified_feature("a", Geometry::Point(origin_point()))],
            },
            VectorStyle::default(),
        );
        let generation = layer.data_generation();
        let summary = layer
            .apply_feature_edits(&[
                VectorFeatureEdit::Update {
                    id: "a".to_owned(),
                    feature: identified_feature(
                        "ignored",
                        Geometry::Point(Point {
                            coord: GeoCoord::from_lat_lon(1.0, 1.0),
                        }),
                    ),
                },
                VectorFeatureEdit::Insert {
                    id: "b".to_owned(),
                    feature: identified_feature("b", Geometry::Point(origin_point())),
                },
            ])
            .expect("edit batch commits");

        assert_eq!(summary.updated, 1);
        assert_eq!(summary.inserted, 1);
        assert_eq!(summary.removed, 0);
        assert_ne!(layer.data_generation(), generation);
        assert_eq!(layer.feature_count(), 2);
        assert_eq!(feature_id_for_feature(&layer.features.features[0], 0), "a");
        assert_eq!(feature_id_for_feature(&layer.features.features[1], 1), "b");
    }

    #[test]
    fn atomic_feature_edits_remove_and_reject_invalid_batch_without_mutation() {
        let mut layer = VectorLayer::new(
            "test",
            FeatureCollection {
                features: vec![identified_feature("a", Geometry::Point(origin_point()))],
            },
            VectorStyle::default(),
        );
        let generation = layer.data_generation();
        let result = layer.apply_feature_edits(&[
            VectorFeatureEdit::Remove { id: "a".to_owned() },
            VectorFeatureEdit::Update {
                id: "missing".to_owned(),
                feature: identified_feature("missing", Geometry::Point(origin_point())),
            },
        ]);

        assert_eq!(
            result,
            Err(VectorFeatureEditError::NotFound {
                id: "missing".to_owned()
            })
        );
        assert_eq!(layer.data_generation(), generation);
        assert_eq!(layer.feature_count(), 1);

        let invalid = layer.apply_feature_edits(&[VectorFeatureEdit::Update {
            id: "a".to_owned(),
            feature: identified_feature(
                "a",
                Geometry::LineString(LineString {
                    coords: vec![origin_point().coord],
                }),
            ),
        }]);
        assert!(matches!(
            invalid,
            Err(VectorFeatureEditError::InvalidGeometry { .. })
        ));
        assert_eq!(layer.data_generation(), generation);
        assert_eq!(layer.feature_count(), 1);

        let summary = layer
            .apply_feature_edits(&[VectorFeatureEdit::Remove { id: "a".to_owned() }])
            .expect("remove commits");
        assert_eq!(summary.removed, 1);
        assert_eq!(layer.feature_count(), 0);
    }

    #[test]
    fn snapshot_restore_round_trip_preserves_payload_and_bumps_generation() {
        let mut layer = VectorLayer::new(
            "test",
            FeatureCollection {
                features: vec![identified_feature("a", Geometry::Point(origin_point()))],
            },
            VectorStyle::default(),
        );
        let snapshot = layer.snapshot();
        let initial_generation = layer.data_generation();

        layer
            .apply_feature_edits(&[VectorFeatureEdit::Remove { id: "a".to_owned() }])
            .expect("edit commits");
        let edited_generation = layer.data_generation();
        layer
            .restore_snapshot(&snapshot)
            .expect("snapshot restores");

        assert_eq!(layer.feature_count(), 1);
        assert_eq!(feature_id_for_feature(&layer.features.features[0], 0), "a");
        assert!(layer.data_generation() > edited_generation);
        assert!(layer.data_generation() > initial_generation);
    }

    #[test]
    fn snapshot_restore_rejects_snapshot_from_another_layer() {
        let source = make_layer(Geometry::Point(origin_point()));
        let snapshot = source.snapshot();
        let mut target = make_layer(Geometry::Point(origin_point()));

        assert!(matches!(
            target.restore_snapshot(&snapshot),
            Err(VectorLayerSnapshotError::LayerMismatch { .. })
        ));
    }

    fn square_polygon() -> Polygon {
        Polygon {
            exterior: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 1.0),
                GeoCoord::from_lat_lon(1.0, 1.0),
                GeoCoord::from_lat_lon(1.0, 0.0),
            ],
            interiors: vec![],
        }
    }

    fn two_point_line() -> LineString {
        LineString {
            coords: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 1.0),
            ],
        }
    }

    fn origin_point() -> Point {
        Point {
            coord: GeoCoord::from_lat_lon(0.0, 0.0),
        }
    }

    fn flat_terrain_manager() -> TerrainManager {
        let config = TerrainConfig {
            enabled: true,
            mesh_resolution: 4,
            source: Box::new(FlatElevationSource::new(4, 4)),
            ..TerrainConfig::default()
        };
        let mut mgr = TerrainManager::new(config, 100);
        let extent = WebMercator::max_extent();
        let bounds = WorldBounds::new(
            WorldCoord::new(-extent, -extent, 0.0),
            WorldCoord::new(extent, extent, 0.0),
        );
        // Two updates: first requests, second loads.
        mgr.update(
            &bounds,
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );
        mgr.update(
            &bounds,
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );
        mgr
    }

    struct ConstantElevationSource {
        elevation: f32,
        width: u32,
        height: u32,
        pending: Mutex<Vec<TileId>>,
    }

    impl ConstantElevationSource {
        fn new(elevation: f32, width: u32, height: u32) -> Self {
            Self {
                elevation,
                width,
                height,
                pending: Mutex::new(Vec::new()),
            }
        }
    }

    impl ElevationSource for ConstantElevationSource {
        fn request(&self, id: TileId) {
            self.pending.lock().unwrap().push(id);
        }

        fn poll(&self) -> Vec<(TileId, Result<ElevationGrid, TerrainError>)> {
            let tiles = std::mem::take(&mut *self.pending.lock().unwrap());
            tiles
                .into_iter()
                .map(|id| {
                    let data = vec![self.elevation; (self.width * self.height) as usize];
                    let grid = ElevationGrid::from_data(id, self.width, self.height, data).unwrap();
                    (id, Ok(grid))
                })
                .collect()
        }
    }

    fn constant_terrain_manager(elevation: f32) -> TerrainManager {
        let config = TerrainConfig {
            enabled: true,
            mesh_resolution: 4,
            source: Box::new(ConstantElevationSource::new(elevation, 4, 4)),
            ..TerrainConfig::default()
        };
        let mut mgr = TerrainManager::new(config, 100);
        let extent = WebMercator::max_extent();
        let bounds = WorldBounds::new(
            WorldCoord::new(-extent, -extent, 0.0),
            WorldCoord::new(extent, extent, 0.0),
        );
        mgr.update(
            &bounds,
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );
        mgr.update(
            &bounds,
            0,
            (0.0, 0.0),
            CameraProjection::WebMercator,
            10_000_000.0,
            0.0,
        );
        mgr
    }

    // =====================================================================
    // Construction and queries
    // =====================================================================

    #[test]
    fn new_layer_defaults() {
        let layer = make_layer(Geometry::Point(origin_point()));
        assert_eq!(layer.name(), "test");
        assert!(layer.visible());
        assert!((layer.opacity() - 1.0).abs() < f32::EPSILON);
        assert_eq!(layer.feature_count(), 1);
        assert_eq!(layer.total_coords(), 1);
    }

    #[test]
    fn layer_trait_visibility() {
        let mut layer = make_layer(Geometry::Point(origin_point()));
        layer.set_visible(false);
        assert!(!layer.visible());
        layer.set_visible(true);
        assert!(layer.visible());
    }

    #[test]
    fn layer_trait_opacity_clamped() {
        let mut layer = make_layer(Geometry::Point(origin_point()));
        layer.set_opacity(1.5);
        assert!((layer.opacity() - 1.0).abs() < f32::EPSILON);
        layer.set_opacity(-0.5);
        assert!((layer.opacity() - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn debug_impl() {
        let layer = make_layer(Geometry::Point(origin_point()));
        let dbg = format!("{layer:?}");
        assert!(dbg.contains("VectorLayer"));
        assert!(dbg.contains("test"));
    }

    // =====================================================================
    // Tessellation: Polygon
    // =====================================================================

    #[test]
    fn tessellate_polygon() {
        let layer = make_layer(Geometry::Polygon(square_polygon()));
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert_eq!(mesh.vertex_count(), 12);
        assert_eq!(mesh.index_count(), 24); // fill + stroked outline
        assert_eq!(mesh.triangle_count(), 8);
        assert_eq!(mesh.colors.len(), 12);
        assert!(!mesh.is_empty());
    }

    // =====================================================================
    // Tessellation: LineString
    // =====================================================================

    #[test]
    fn tessellate_linestring() {
        let layer = make_layer(Geometry::LineString(two_point_line()));
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert_eq!(mesh.vertex_count(), 4); // Ribbon quad
        assert_eq!(mesh.index_count(), 6);
    }

    // =====================================================================
    // Tessellation: Point
    // =====================================================================

    #[test]
    fn tessellate_point() {
        let layer = make_layer(Geometry::Point(origin_point()));
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert_eq!(mesh.vertex_count(), 4); // Quad
        assert_eq!(mesh.index_count(), 6); // 2 triangles
                                           // Fill colour should be used for points.
        assert_eq!(mesh.colors[0], VectorStyle::default().fill_color);
    }

    // =====================================================================
    // Tessellation: Multi* types
    // =====================================================================

    #[test]
    fn tessellate_multi_point() {
        let mp = Geometry::MultiPoint(MultiPoint {
            points: vec![origin_point(), origin_point()],
        });
        let layer = make_layer(mp);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        // Two points = 2 quads = 8 vertices, 12 indices.
        assert_eq!(mesh.vertex_count(), 8);
        assert_eq!(mesh.index_count(), 12);
    }

    #[test]
    fn tessellate_multi_linestring() {
        let mls = Geometry::MultiLineString(MultiLineString {
            lines: vec![two_point_line(), two_point_line()],
        });
        let layer = make_layer(mls);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert_eq!(mesh.vertex_count(), 8); // 2 ribbons x 4 verts
        assert_eq!(mesh.index_count(), 12);
    }

    #[test]
    fn tessellate_multi_polygon() {
        let mpoly = Geometry::MultiPolygon(MultiPolygon {
            polygons: vec![square_polygon(), square_polygon()],
        });
        let layer = make_layer(mpoly);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert_eq!(mesh.vertex_count(), 24); // 2 polygons, each fill + outline
        assert_eq!(mesh.index_count(), 48);
    }

    #[test]
    fn tessellate_geometry_collection() {
        let gc = Geometry::GeometryCollection(vec![
            Geometry::Point(origin_point()),
            Geometry::Polygon(square_polygon()),
        ]);
        let layer = make_layer(gc);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        // Point: 4 verts + 6 indices, polygon: fill + stroked outline.
        assert_eq!(mesh.vertex_count(), 16);
        assert_eq!(mesh.index_count(), 30);
    }

    // =====================================================================
    // Tessellation: empty / degenerate
    // =====================================================================

    #[test]
    fn tessellate_empty_collection() {
        let features = FeatureCollection { features: vec![] };
        let layer = VectorLayer::new("empty", features, VectorStyle::default());
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert!(mesh.is_empty());
        assert_eq!(mesh.vertex_count(), 0);
    }

    // =====================================================================
    // VectorMeshData helpers
    // =====================================================================

    #[test]
    fn mesh_data_merge() {
        let mut a = VectorMeshData {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            colors: vec![[1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]],
            indices: vec![0, 1, 0],
            ..Default::default()
        };
        let b = VectorMeshData {
            positions: vec![[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            colors: vec![[0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]],
            indices: vec![0, 1, 0],
            ..Default::default()
        };
        a.merge(&b);
        assert_eq!(a.vertex_count(), 4);
        assert_eq!(a.index_count(), 6);
        // Merged indices should be offset by base=2.
        assert_eq!(a.indices, vec![0, 1, 0, 2, 3, 2]);
    }

    #[test]
    fn mesh_data_clear() {
        let mut mesh = VectorMeshData {
            positions: vec![[0.0, 0.0, 0.0]],
            colors: vec![[1.0, 0.0, 0.0, 1.0]],
            indices: vec![0],
            ..Default::default()
        };
        mesh.clear();
        assert!(mesh.is_empty());
        assert_eq!(mesh.vertex_count(), 0);
    }

    #[test]
    fn tessellate_sets_non_zero_cache_fingerprint() {
        let layer = make_layer(Geometry::Polygon(square_polygon()));
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert_ne!(mesh.cache_fingerprint, 0);
    }

    #[test]
    fn cache_fingerprint_changes_when_same_size_content_changes() {
        let mut mesh = VectorMeshData {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            colors: vec![[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]],
            indices: vec![0, 1, 0],
            ..Default::default()
        };
        mesh.refresh_cache_fingerprint();
        let before = mesh.cache_fingerprint;

        // Keep lengths unchanged to guard stale-cache scenarios that only
        // modify payload values.
        mesh.positions[0][0] = 2.0;
        mesh.refresh_cache_fingerprint();

        assert_ne!(before, mesh.cache_fingerprint);
    }

    // =====================================================================
    // Terrain draping
    // =====================================================================

    #[test]
    fn drape_sets_altitude() {
        let mgr = flat_terrain_manager();

        let features = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::new(10.0, 20.0, 999.0),
                }),
                properties: HashMap::new(),
            }],
        };

        let mut layer = VectorLayer::new("test", features, VectorStyle::default());
        layer.drape_on_terrain(&mgr);

        // Flat terrain -> altitude should be 0.
        match &layer.features.features[0].geometry {
            Geometry::Point(p) => assert!((p.coord.alt - 0.0).abs() < 1e-3),
            _ => panic!("expected Point"),
        }
    }

    #[test]
    fn drape_ground_clamps_to_flat_plane_when_terrain_disabled() {
        let config = TerrainConfig::default(); // enabled = false
        let mgr = TerrainManager::new(config, 100);

        let features = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::new(10.0, 20.0, 999.0),
                }),
                properties: HashMap::new(),
            }],
        };

        let mut layer = VectorLayer::new("test", features, VectorStyle::default());
        layer.drape_on_terrain(&mgr);

        match &layer.features.features[0].geometry {
            Geometry::Point(p) => assert!(p.coord.alt.abs() < 1e-3),
            _ => panic!("expected Point"),
        }
    }

    #[test]
    fn drape_ground_applies_elevation_offset_when_terrain_disabled() {
        let config = TerrainConfig::default(); // enabled = false
        let mgr = TerrainManager::new(config, 100);

        let features = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::new(10.0, 20.0, 999.0),
                }),
                properties: HashMap::new(),
            }],
        };

        let style = VectorStyle::default().with_elevation_offset(5.0);
        let mut layer = VectorLayer::new("test", features, style);
        layer.drape_on_terrain(&mgr);

        match &layer.features.features[0].geometry {
            Geometry::Point(p) => assert!((p.coord.alt - 5.0).abs() < 1e-3),
            _ => panic!("expected Point"),
        }
    }

    #[test]
    fn drape_ground_applies_elevation_offset_on_terrain() {
        let mgr = constant_terrain_manager(100.0);
        let features = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::new(10.0, 20.0, 999.0),
                }),
                properties: HashMap::new(),
            }],
        };

        let style = VectorStyle::default().with_elevation_offset(5.0);
        let mut layer = VectorLayer::new("test", features, style);
        layer.drape_on_terrain(&mgr);

        match &layer.features.features[0].geometry {
            Geometry::Point(p) => assert!((p.coord.alt - 105.0).abs() < 1e-3),
            _ => panic!("expected Point"),
        }
    }

    #[test]
    fn drape_source_mode_ignores_elevation_offset() {
        let mgr = constant_terrain_manager(100.0);
        let features = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::new(10.0, 20.0, 999.0),
                }),
                properties: HashMap::new(),
            }],
        };

        let mut style = VectorStyle::default().with_elevation_offset(5.0);
        style.elevation_mode = VectorElevationMode::Source;
        let mut layer = VectorLayer::new("test", features, style);
        layer.drape_on_terrain(&mgr);

        match &layer.features.features[0].geometry {
            Geometry::Point(p) => assert!((p.coord.alt - 999.0).abs() < 1e-3),
            _ => panic!("expected Point"),
        }
    }

    #[test]
    fn drape_sampled_ground_applies_elevation_offset() {
        let coord = GeoCoord::new(10.0, 20.0, 999.0);
        let features = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point { coord }),
                properties: HashMap::new(),
            }],
        };

        let style = VectorStyle::default().with_elevation_offset(5.0);
        let mut layer = VectorLayer::new("test", features, style);
        layer.apply_elevation_samples(&[(coord, 100.0)], false);

        match &layer.features.features[0].geometry {
            Geometry::Point(p) => assert!((p.coord.alt - 105.0).abs() < 1e-3),
            _ => panic!("expected Point"),
        }

        layer.apply_elevation_samples(&[(coord, 100.0)], false);
    }

    #[test]
    fn drape_source_override_preserves_altitude_when_terrain_disabled() {
        let config = TerrainConfig::default(); // enabled = false
        let mgr = TerrainManager::new(config, 100);

        let mut source_props = HashMap::new();
        source_props.insert(
            "elevation_mode".to_owned(),
            PropertyValue::String("source".to_owned()),
        );

        let features = FeatureCollection {
            features: vec![
                Feature {
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::new(10.0, 20.0, 999.0),
                    }),
                    properties: source_props,
                },
                Feature {
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::new(10.0, 20.0, 888.0),
                    }),
                    properties: HashMap::new(),
                },
            ],
        };

        let mut layer = VectorLayer::new("test", features, VectorStyle::default());
        layer.drape_on_terrain(&mgr);

        match &layer.features.features[0].geometry {
            Geometry::Point(p) => assert!((p.coord.alt - 999.0).abs() < 1e-3),
            _ => panic!("expected Point"),
        }
        match &layer.features.features[1].geometry {
            Geometry::Point(p) => assert!(p.coord.alt.abs() < 1e-3),
            _ => panic!("expected Point"),
        }
    }

    #[test]
    fn drape_linestring_coords() {
        let mgr = flat_terrain_manager();

        let features = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![
                        GeoCoord::new(10.0, 20.0, 500.0),
                        GeoCoord::new(11.0, 21.0, 600.0),
                    ],
                }),
                properties: HashMap::new(),
            }],
        };

        let mut layer = VectorLayer::new("test", features, VectorStyle::default());
        layer.drape_on_terrain(&mgr);

        match &layer.features.features[0].geometry {
            Geometry::LineString(ls) => {
                for coord in &ls.coords {
                    assert!(
                        coord.alt.abs() < 1e-3,
                        "expected flat terrain, got alt={}",
                        coord.alt
                    );
                }
            }
            _ => panic!("expected LineString"),
        }
    }

    #[test]
    fn drape_preserves_source_altitude_for_source_mode() {
        let mgr = flat_terrain_manager();
        let features = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::new(10.0, 20.0, 999.0),
                }),
                properties: HashMap::new(),
            }],
        };

        let style = VectorStyle {
            elevation_mode: VectorElevationMode::Source,
            ..Default::default()
        };
        let mut layer = VectorLayer::new("test", features, style);
        layer.drape_on_terrain(&mgr);

        match &layer.features.features[0].geometry {
            Geometry::Point(p) => assert!((p.coord.alt - 999.0).abs() < 1e-3),
            _ => panic!("expected Point"),
        }
    }

    #[test]
    fn drape_adds_source_altitude_for_relative_to_ground_mode() {
        let mgr = constant_terrain_manager(100.0);
        let features = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point {
                    coord: GeoCoord::new(10.0, 20.0, 25.0),
                }),
                properties: HashMap::new(),
            }],
        };

        let style = VectorStyle {
            elevation_mode: VectorElevationMode::RelativeToGround,
            ..Default::default()
        };
        let mut layer = VectorLayer::new("test", features, style);
        layer.drape_on_terrain(&mgr);

        match &layer.features.features[0].geometry {
            Geometry::Point(p) => assert!((p.coord.alt - 125.0).abs() < 1e-3),
            _ => panic!("expected Point"),
        }
    }

    #[test]
    fn drape_uses_feature_elevation_mode_override_when_present() {
        let mgr = constant_terrain_manager(10.0);

        let mut source_props = HashMap::new();
        source_props.insert(
            "elevation_mode".to_owned(),
            PropertyValue::String("source".to_owned()),
        );
        let mut relative_props = HashMap::new();
        relative_props.insert(
            "elevation_mode".to_owned(),
            PropertyValue::String("relative_to_ground".to_owned()),
        );

        let features = FeatureCollection {
            features: vec![
                Feature {
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::new(10.0, 20.0, 5.0),
                    }),
                    properties: source_props,
                },
                Feature {
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::new(10.0, 20.0, 7.0),
                    }),
                    properties: relative_props,
                },
                Feature {
                    geometry: Geometry::Point(Point {
                        coord: GeoCoord::new(10.0, 20.0, 9.0),
                    }),
                    properties: HashMap::new(),
                },
            ],
        };

        let mut layer = VectorLayer::new("test", features, VectorStyle::default());
        layer.drape_on_terrain(&mgr);

        match &layer.features.features[0].geometry {
            Geometry::Point(p) => assert!((p.coord.alt - 5.0).abs() < 1e-3),
            _ => panic!("expected Point"),
        }
        match &layer.features.features[1].geometry {
            Geometry::Point(p) => assert!((p.coord.alt - 17.0).abs() < 1e-3),
            _ => panic!("expected Point"),
        }
        match &layer.features.features[2].geometry {
            Geometry::Point(p) => assert!((p.coord.alt - 10.0).abs() < 1e-3),
            _ => panic!("expected Point"),
        }
    }

    #[cfg(feature = "geojson")]
    #[test]
    fn graph_geojson_line_mesh_clamps_to_terrain() {
        let features = crate::formats::geojson::parse_geojson(include_str!(
            "../../../../assets/graph.geojson"
        ))
        .unwrap();
        assert!(!features.is_empty());
        assert!(features.total_coords() > 0);

        let terrain_elevation = 123.0_f64;
        let mgr = constant_terrain_manager(terrain_elevation as f32);
        let terrain_diagnostics = mgr.diagnostics();
        assert_eq!(terrain_diagnostics.cache_entries, 1);
        let mut layer = VectorLayer::new(
            "graph",
            features,
            VectorStyle::line([1.0, 0.55, 0.10, 0.95], 26.0),
        );

        let mut missing_elevation = 0usize;
        let mut missing_elevation_by_type: HashMap<&'static str, usize> = HashMap::new();
        for feature in &layer.features.features {
            if geometry_has_missing_elevation(&feature.geometry, &mgr) {
                missing_elevation += 1;
                *missing_elevation_by_type
                    .entry(feature.geometry.type_name())
                    .or_default() += 1;
            }
        }
        assert_eq!(
            missing_elevation, 0,
            "expected terrain to cover all graph features before drape, got {missing_elevation} misses by type: {missing_elevation_by_type:?}, diagnostics: {terrain_diagnostics:?}"
        );

        layer.drape_on_terrain(&mgr);

        let mut source_unclamped = 0usize;
        let mut source_unclamped_by_type: HashMap<&'static str, usize> = HashMap::new();
        for feature in &layer.features.features {
            if geometry_has_altitude_mismatch(&feature.geometry, terrain_elevation) {
                source_unclamped += 1;
                *source_unclamped_by_type
                    .entry(feature.geometry.type_name())
                    .or_default() += 1;
            }
        }
        assert_eq!(
            source_unclamped, 0,
            "expected all source graph features clamped before tessellation within {TERRAIN_CLAMP_EPSILON}m, got {source_unclamped} mismatches by type: {source_unclamped_by_type:?}"
        );

        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert!(!mesh.positions.is_empty());
        let mut min_z = f64::INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        let mut unclamped = 0usize;
        for position in &mesh.positions {
            min_z = min_z.min(position[2]);
            max_z = max_z.max(position[2]);
            if (position[2] - terrain_elevation).abs() >= TERRAIN_CLAMP_EPSILON {
                unclamped += 1;
            }
        }
        assert_eq!(
            unclamped, 0,
            "expected all graph mesh vertices clamped to {terrain_elevation}m within {TERRAIN_CLAMP_EPSILON}m, got {unclamped}/{} outside range, z=[{min_z},{max_z}]",
            mesh.positions.len()
        );
    }

    #[cfg(feature = "geojson")]
    const TERRAIN_CLAMP_EPSILON: f64 = 1.0e-3;

    #[cfg(feature = "geojson")]
    fn geometry_has_altitude_mismatch(geometry: &Geometry, expected: f64) -> bool {
        match geometry {
            Geometry::Point(point) => (point.coord.alt - expected).abs() >= TERRAIN_CLAMP_EPSILON,
            Geometry::LineString(line) => line
                .coords
                .iter()
                .any(|coord| (coord.alt - expected).abs() >= TERRAIN_CLAMP_EPSILON),
            Geometry::Polygon(poly) => {
                poly.exterior
                    .iter()
                    .any(|coord| (coord.alt - expected).abs() >= TERRAIN_CLAMP_EPSILON)
                    || poly.interiors.iter().any(|ring| {
                        ring.iter()
                            .any(|coord| (coord.alt - expected).abs() >= TERRAIN_CLAMP_EPSILON)
                    })
            }
            Geometry::MultiPoint(points) => points
                .points
                .iter()
                .any(|point| (point.coord.alt - expected).abs() >= TERRAIN_CLAMP_EPSILON),
            Geometry::MultiLineString(lines) => lines.lines.iter().any(|line| {
                line.coords
                    .iter()
                    .any(|coord| (coord.alt - expected).abs() >= TERRAIN_CLAMP_EPSILON)
            }),
            Geometry::MultiPolygon(polygons) => polygons.polygons.iter().any(|poly| {
                geometry_has_altitude_mismatch(&Geometry::Polygon(poly.clone()), expected)
            }),
            Geometry::GeometryCollection(geometries) => geometries
                .iter()
                .any(|geometry| geometry_has_altitude_mismatch(geometry, expected)),
        }
    }

    #[cfg(feature = "geojson")]
    fn geometry_has_missing_elevation(geometry: &Geometry, terrain: &TerrainManager) -> bool {
        match geometry {
            Geometry::Point(point) => terrain.elevation_at(&point.coord).is_none(),
            Geometry::LineString(line) => line
                .coords
                .iter()
                .any(|coord| terrain.elevation_at(coord).is_none()),
            Geometry::Polygon(poly) => {
                poly.exterior
                    .iter()
                    .any(|coord| terrain.elevation_at(coord).is_none())
                    || poly.interiors.iter().any(|ring| {
                        ring.iter()
                            .any(|coord| terrain.elevation_at(coord).is_none())
                    })
            }
            Geometry::MultiPoint(points) => points
                .points
                .iter()
                .any(|point| terrain.elevation_at(&point.coord).is_none()),
            Geometry::MultiLineString(lines) => lines.lines.iter().any(|line| {
                line.coords
                    .iter()
                    .any(|coord| terrain.elevation_at(coord).is_none())
            }),
            Geometry::MultiPolygon(polygons) => polygons.polygons.iter().any(|poly| {
                geometry_has_missing_elevation(&Geometry::Polygon(poly.clone()), terrain)
            }),
            Geometry::GeometryCollection(geometries) => geometries
                .iter()
                .any(|geometry| geometry_has_missing_elevation(geometry, terrain)),
        }
    }

    #[test]
    fn tessellate_circle_mode() {
        let style = VectorStyle {
            render_mode: VectorRenderMode::Circle,
            ..VectorStyle::default()
        };
        let layer = make_layer(Geometry::Point(origin_point()));
        let layer = VectorLayer::new("circle", layer.features, style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert!(mesh.vertex_count() > 8);
        assert!(mesh.index_count() >= DEFAULT_CIRCLE_SEGMENTS * 3);
    }

    #[test]
    fn tessellate_heatmap_mode_has_faded_edges() {
        let mut style = VectorStyle::heatmap([1.0, 0.0, 0.0, 0.5], 24.0, 1.0);
        style.render_mode = VectorRenderMode::Heatmap;
        let layer = make_layer(Geometry::Point(origin_point()));
        let layer = VectorLayer::new("heatmap", layer.features, style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert_eq!(mesh.colors.first().map(|c| c[3]), Some(0.5));
        assert_eq!(mesh.colors.last().map(|c| c[3]), Some(0.0));
    }

    #[test]
    fn tessellate_fill_extrusion_mode_produces_vertical_geometry() {
        let style = VectorStyle::fill_extrusion([0.5, 0.5, 0.8, 1.0], 0.0, 50.0);
        let layer = make_layer(Geometry::Polygon(square_polygon()));
        let layer = VectorLayer::new("extrusion", layer.features, style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        let min_z = mesh
            .positions
            .iter()
            .map(|p| p[2])
            .fold(f64::INFINITY, f64::min);
        let max_z = mesh
            .positions
            .iter()
            .map(|p| p[2])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(max_z > min_z);
    }

    #[test]
    fn fill_extrusion_tessellation_produces_normals() {
        let style = VectorStyle::fill_extrusion([0.5, 0.5, 0.8, 1.0], 0.0, 50.0);
        let layer = make_layer(Geometry::Polygon(square_polygon()));
        let layer = VectorLayer::new("extrusion", layer.features, style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

        assert!(mesh.has_normals());
        assert_eq!(mesh.normals.len(), mesh.positions.len());
        assert_eq!(mesh.render_mode, VectorRenderMode::FillExtrusion);
    }

    #[test]
    fn fill_extrusion_top_normals_point_up() {
        let style = VectorStyle::fill_extrusion([1.0, 0.0, 0.0, 1.0], 0.0, 100.0);
        let layer = make_layer(Geometry::Polygon(square_polygon()));
        let layer = VectorLayer::new("extrusion", layer.features, style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

        // The top surface vertices are the first `ring.len()` vertices.
        // Their normals should all point straight up: [0, 0, 1].
        let ring_len = 4; // square has 4 unique vertices
        for i in 0..ring_len {
            let n = mesh.normals[i];
            assert!(
                (n[0]).abs() < 1e-6,
                "top normal x should be 0, got {}",
                n[0]
            );
            assert!(
                (n[1]).abs() < 1e-6,
                "top normal y should be 0, got {}",
                n[1]
            );
            assert!(
                (n[2] - 1.0).abs() < 1e-6,
                "top normal z should be 1, got {}",
                n[2]
            );
        }
    }

    #[test]
    fn fill_extrusion_side_normals_are_horizontal() {
        let style = VectorStyle::fill_extrusion([1.0, 0.0, 0.0, 1.0], 0.0, 100.0);
        let layer = make_layer(Geometry::Polygon(square_polygon()));
        let layer = VectorLayer::new("extrusion", layer.features, style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

        // Side faces start after the top ring vertices.
        let ring_len = 4;
        for i in ring_len..mesh.normals.len() {
            let n = mesh.normals[i];
            // Side normals have Z = 0 (horizontal).
            assert!(
                (n[2]).abs() < 1e-6,
                "side normal z should be 0, got {} at vertex {}",
                n[2],
                i
            );
            // And should be unit length in XY.
            let len = (n[0] * n[0] + n[1] * n[1]).sqrt();
            assert!(
                (len - 1.0).abs() < 0.01,
                "side normal length should be ~1, got {} at vertex {}",
                len,
                i
            );
        }
    }

    #[test]
    fn flat_fill_tessellation_has_no_normals() {
        let style = VectorStyle {
            render_mode: VectorRenderMode::Fill,
            fill_color: [0.0, 1.0, 0.0, 1.0],
            ..VectorStyle::default()
        };
        let layer = make_layer(Geometry::Polygon(square_polygon()));
        let layer = VectorLayer::new("fill", layer.features, style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

        assert!(!mesh.has_normals());
        assert!(mesh.normals.is_empty());
        assert_eq!(mesh.render_mode, VectorRenderMode::Fill);
    }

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
        assert!(candidates.iter().all(|candidate| {
            (candidate.rotation_rad.abs() - std::f32::consts::PI).abs() < 0.05
        }));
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

    #[test]
    fn tessellate_symbol_mode_stacks_halo_and_fill() {
        let style = VectorStyle::symbol([0.1, 0.2, 0.9, 1.0], [1.0, 1.0, 1.0, 1.0], 8.0);
        let layer = make_layer(Geometry::Point(origin_point()));
        let layer = VectorLayer::new("symbol", layer.features, style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert_eq!(mesh.vertex_count(), 8);
        assert_eq!(mesh.index_count(), 12);
    }

    #[test]
    fn tessellate_equirectangular_changes_xy_positions() {
        let layer = make_layer(Geometry::Polygon(square_polygon()));
        let merc = layer.tessellate(CameraProjection::WebMercator, 1.0);
        let eq = layer.tessellate(CameraProjection::Equirectangular, 1.0);

        assert_eq!(merc.positions.len(), eq.positions.len());
        assert!(merc
            .positions
            .iter()
            .zip(eq.positions.iter())
            .any(|(a, b)| (a[0] - b[0]).abs() > 1.0 || (a[1] - b[1]).abs() > 1.0));
    }

    // =====================================================================
    // Line-mode tessellation: cap/join/dash pipeline
    // =====================================================================

    #[test]
    fn tessellate_line_mode_populates_normals_and_distances() {
        let style = VectorStyle::line([1.0, 0.0, 0.0, 1.0], 4.0);
        let layer = VectorLayer::new(
            "line",
            make_layer(Geometry::LineString(two_point_line())).features,
            style,
        );
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert!(!mesh.is_empty());
        assert_eq!(
            mesh.line_normals.len(),
            mesh.positions.len(),
            "line_normals must have one entry per vertex"
        );
        assert_eq!(
            mesh.line_distances.len(),
            mesh.positions.len(),
            "line_distances must have one entry per vertex"
        );
        // At least one distance should be > 0 (the endpoint).
        assert!(
            mesh.line_distances.iter().any(|&d| d > 0.0),
            "at least one distance should be positive"
        );
    }

    #[test]
    fn line_paint_expressions_resolve_colour_width_and_opacity_per_feature() {
        let feature = |latitude: f64, colour: &str, width: f64, opacity: f64| {
            let mut properties = HashMap::new();
            properties.insert(
                "colour".to_owned(),
                PropertyValue::String(colour.to_owned()),
            );
            properties.insert("width".to_owned(), PropertyValue::Number(width));
            properties.insert("opacity".to_owned(), PropertyValue::Number(opacity));
            Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![
                        GeoCoord::from_lat_lon(latitude, 0.0),
                        GeoCoord::from_lat_lon(latitude, 0.01),
                    ],
                }),
                properties,
            }
        };
        let style = VectorStyle::line([1.0; 4], 1.0)
            .with_stroke_paint(Paint::property("colour", [1.0; 4]))
            .with_width(Width::property("width", 1.0))
            .with_opacity(Opacity::property("opacity", 1.0));
        let layer = VectorLayer::new(
            "painted",
            FeatureCollection {
                features: vec![
                    feature(0.0, "#ff0000", 2.0, 0.5),
                    feature(0.1, "#0080ff", 6.0, 0.25),
                ],
            },
            style,
        );
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        let red = [1.0, 0.0, 0.0, 0.5];
        let blue = [
            0.0,
            ((128.0_f32 / 255.0 + 0.055) / 1.055).powf(2.4),
            1.0,
            0.25,
        ];
        let positions_for = |colour: [f32; 4]| {
            mesh.colors
                .iter()
                .zip(&mesh.positions)
                .filter_map(|(vertex_colour, position)| {
                    (*vertex_colour == colour).then_some(*position)
                })
                .collect::<Vec<_>>()
        };
        let red_positions = positions_for(red);
        let blue_positions = positions_for(blue);
        assert_eq!(red_positions.len(), 4);
        assert_eq!(blue_positions.len(), 4);

        let y_span = |positions: &[[f64; 3]]| {
            let min = positions
                .iter()
                .map(|position| position[1])
                .fold(f64::INFINITY, f64::min);
            let max = positions
                .iter()
                .map(|position| position[1])
                .fold(f64::NEG_INFINITY, f64::max);
            max - min
        };
        assert!(
            y_span(&blue_positions) > y_span(&red_positions) * 2.9,
            "feature width should control its own stroke geometry"
        );
    }

    #[test]
    fn tessellate_line_mode_propagates_dash_params() {
        let style = VectorStyle::line_styled(
            [1.0, 0.0, 0.0, 1.0],
            4.0,
            LineCap::Round,
            LineJoin::Bevel,
            2.0,
            Some(vec![10.0, 5.0]),
        );
        let layer = VectorLayer::new(
            "dashed",
            make_layer(Geometry::LineString(two_point_line())).features,
            style,
        );
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert_eq!(mesh.line_params[0], 10.0, "dash_length");
        assert_eq!(mesh.line_params[1], 5.0, "gap_length");
        assert_eq!(mesh.line_params[2], 1.0, "cap_round flag");
    }

    #[test]
    fn line_casing_arrows_and_depth_policy_share_engine_tessellation() {
        let features = make_layer(Geometry::LineString(two_point_line())).features;
        let base = VectorLayer::new(
            "base",
            features.clone(),
            VectorStyle::line([0.1, 0.2, 0.3, 1.0], 4.0),
        )
        .tessellate(CameraProjection::WebMercator, 1.0);
        let casing = VectorLayer::new(
            "casing",
            features.clone(),
            VectorStyle::line([0.1, 0.2, 0.3, 1.0], 4.0)
                .with_line_casing([0.0, 0.0, 0.0, 1.0], 3.0),
        )
        .tessellate(CameraProjection::WebMercator, 1.0);
        let mut arrow_style = VectorStyle::line([0.1, 0.2, 0.3, 1.0], 4.0)
            .with_direction_arrows(40.0, 8.0)
            .with_depth_policy(OverlayDepthPolicy::AlwaysOnTop);
        arrow_style.dash_array = Some(vec![10.0, 5.0]);
        let arrows = VectorLayer::new("arrows", features, arrow_style)
            .tessellate(CameraProjection::WebMercator, 1.0);

        assert!(casing.positions.len() > base.positions.len());
        assert!(casing.colors.contains(&[0.0, 0.0, 0.0, 1.0]));
        let arrow_vertices = arrows.positions.len() - base.positions.len();
        assert!(arrow_vertices > 0);
        assert_eq!(arrow_vertices % 3, 0, "arrows are independent triangles");
        assert!(arrows.line_params[0] > 0.0, "the route stroke is dashed");
        assert!(
            arrows.line_cap_joins[arrows.line_cap_joins.len() - arrow_vertices..]
                .iter()
                .all(|flag| *flag == 2.0),
            "arrows carry the solid-marker flag through line upload"
        );
        assert_eq!(arrows.line_depth_policy, OverlayDepthPolicy::AlwaysOnTop);
        assert!(arrows
            .indices
            .iter()
            .all(|index| *index < arrows.positions.len() as u32));
    }

    #[test]
    fn screen_facing_arrows_keep_anchor_and_route_tangent_metadata() {
        let features = make_layer(Geometry::LineString(two_point_line())).features;
        let default_mesh = VectorLayer::new(
            "ground_arrows",
            features.clone(),
            VectorStyle::line([1.0, 0.4, 0.0, 1.0], 4.0).with_direction_arrows(40.0, 8.0),
        )
        .tessellate(CameraProjection::WebMercator, 1.0);
        assert!(!default_mesh.line_arrow_billboard);

        let billboard_mesh = VectorLayer::new(
            "billboard_arrows",
            features,
            VectorStyle::line([1.0, 0.4, 0.0, 1.0], 4.0)
                .with_direction_arrows(40.0, 8.0)
                .with_screen_facing_direction_arrows(),
        )
        .tessellate(CameraProjection::WebMercator, 1.0);
        assert!(billboard_mesh.line_arrow_billboard);
        assert_eq!(billboard_mesh.line_arrow_size, 8.0);

        let first_arrow = billboard_mesh
            .line_cap_joins
            .iter()
            .position(|flag| *flag == 2.0)
            .expect("arrowhead vertices");
        let anchors = &billboard_mesh.positions[first_arrow..first_arrow + 3];
        assert!(anchors.iter().all(|position| *position == anchors[0]));
        assert!(billboard_mesh.line_normals[first_arrow][0].abs() > 0.5);
        assert_eq!(
            &billboard_mesh.line_distances[first_arrow..first_arrow + 3],
            &[0.0, 1.0, 2.0]
        );
        let built = crate::gpu_vertex::build_line_vertices(&billboard_mesh, glam::DVec3::ZERO)
            .expect("shared line vertex build");
        assert_eq!(built.vertices[first_arrow].line_distance, 0.0);
        assert_eq!(built.vertices[first_arrow + 1].line_distance, 1.0);
        assert!(built.vertices[first_arrow].line_normal[0].abs() > 0.5);
    }

    #[test]
    fn tessellate_line_mode_resolves_feature_state_paint() {
        let mut properties = HashMap::new();
        properties.insert("id".to_owned(), PropertyValue::String("edge:1".to_owned()));
        let features = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(two_point_line()),
                properties,
            }],
        };
        let selected_color = [0.2, 0.5, 1.0, 0.9];
        let mut style = VectorStyle::line([0.0, 0.0, 0.0, 0.0], 0.0);
        style.stroke_color_expr = Some(Expression::Case {
            branches: vec![(
                BoolExpression::GetState {
                    key: "selected".to_owned(),
                    fallback: false,
                },
                selected_color,
            )],
            fallback: [0.0, 0.0, 0.0, 0.0],
        });
        style.width_expr = Some(Expression::Case {
            branches: vec![(
                BoolExpression::GetState {
                    key: "selected".to_owned(),
                    fallback: false,
                },
                4.0,
            )],
            fallback: 0.0,
        });

        let layer = VectorLayer::new("line", features, style)
            .with_query_metadata(Some("line".to_owned()), Some("network".to_owned()));
        let transparent = layer.tessellate_with_feature_state(
            CameraProjection::WebMercator,
            1.0,
            &HashMap::new(),
        );
        assert!(transparent.colors.iter().all(|color| color[3] == 0.0));

        let mut selected = HashMap::new();
        selected.insert("selected".to_owned(), PropertyValue::Bool(true));
        let states = HashMap::from([(FeatureStateId::new("network", "edge:1"), selected)]);
        let highlighted =
            layer.tessellate_with_feature_state(CameraProjection::WebMercator, 1.0, &states);
        assert!(highlighted.colors.contains(&selected_color));
    }

    #[test]
    fn tessellate_line_mode_round_join_adds_vertices() {
        let line = crate::geometry::LineString {
            coords: vec![
                GeoCoord::from_lat_lon(0.0, 0.0),
                GeoCoord::from_lat_lon(0.0, 1.0),
                GeoCoord::from_lat_lon(1.0, 1.0),
            ],
        };
        let miter_style = VectorStyle::line_styled(
            [1.0, 0.0, 0.0, 1.0],
            4.0,
            LineCap::Butt,
            LineJoin::Miter,
            10.0,
            None,
        );
        let round_style = VectorStyle::line_styled(
            [1.0, 0.0, 0.0, 1.0],
            4.0,
            LineCap::Butt,
            LineJoin::Round,
            2.0,
            None,
        );
        let miter_layer = VectorLayer::new(
            "m",
            make_layer(Geometry::LineString(line.clone())).features,
            miter_style,
        );
        let round_layer = VectorLayer::new(
            "r",
            make_layer(Geometry::LineString(line)).features,
            round_style,
        );
        let miter_mesh = miter_layer.tessellate(CameraProjection::WebMercator, 1.0);
        let round_mesh = round_layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert!(
            round_mesh.vertex_count() > miter_mesh.vertex_count(),
            "round join should produce more vertices than miter: {} vs {}",
            round_mesh.vertex_count(),
            miter_mesh.vertex_count(),
        );
    }

    // =====================================================================
    // Data-driven per-feature line width and colour
    // =====================================================================

    /// Build a two-feature line layer where each feature has a `"width"`
    /// property (narrow = 2.0, wide = 10.0) sharing a single VectorStyle
    /// with a data-driven width expression.
    fn two_feature_dd_width_layer() -> VectorLayer {
        use crate::geometry::PropertyValue;

        let narrow_feature = Feature {
            geometry: Geometry::LineString(two_point_line()),
            properties: {
                let mut p = HashMap::new();
                p.insert("width".into(), PropertyValue::Number(2.0));
                p
            },
        };
        let wide_feature = Feature {
            geometry: Geometry::LineString(two_point_line()),
            properties: {
                let mut p = HashMap::new();
                p.insert("width".into(), PropertyValue::Number(10.0));
                p
            },
        };
        let features = FeatureCollection {
            features: vec![narrow_feature, wide_feature],
        };

        let mut style = VectorStyle::line([1.0, 0.0, 0.0, 1.0], 2.0);
        style.width_expr = Some(Expression::GetProperty {
            key: "width".into(),
            fallback: 2.0,
        });
        style.eval_zoom = 10.0;

        VectorLayer::new("dd_width", features, style)
    }

    #[test]
    fn metre_line_width_has_ground_scale_at_high_latitudes() {
        let line = |coords| {
            let features = FeatureCollection {
                features: vec![Feature {
                    geometry: Geometry::LineString(LineString { coords }),
                    properties: HashMap::new(),
                }],
            };
            VectorLayer::new(
                "metre-width",
                features,
                VectorStyle::line([1.0, 0.0, 0.0, 1.0], 4.0).with_line_width_metres(4.0),
            )
            .tessellate(CameraProjection::WebMercator, 1.0)
        };

        let north_south = line(vec![
            GeoCoord::from_lat_lon(60.0, 0.0),
            GeoCoord::from_lat_lon(60.01, 0.0),
        ]);
        let east_west = line(vec![
            GeoCoord::from_lat_lon(60.0, 0.0),
            GeoCoord::from_lat_lon(60.0, 0.01),
        ]);
        let ground_width = |mesh: &VectorMeshData, axis: usize| {
            let min = mesh
                .positions
                .iter()
                .map(|position| position[axis])
                .fold(f64::INFINITY, f64::min);
            let max = mesh
                .positions
                .iter()
                .map(|position| position[axis])
                .fold(f64::NEG_INFINITY, f64::max);
            (max - min) * 60.0_f64.to_radians().cos()
        };

        assert!((ground_width(&north_south, 0) - 4.0).abs() < 0.05);
        assert!((ground_width(&east_west, 1) - 4.0).abs() < 0.05);
        let east_west_length = east_west
            .line_distances
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        assert!((east_west_length - 1_113.2).abs() < 0.1);
    }

    #[test]
    fn data_driven_width_produces_different_ribbon_widths() {
        let layer = two_feature_dd_width_layer();
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

        // Both features should be tessellated (non-empty).
        assert!(!mesh.is_empty());

        // Now tessellate each feature individually to compare widths.
        let narrow_style = VectorStyle::line([1.0, 0.0, 0.0, 1.0], 2.0);
        let wide_style = VectorStyle::line([1.0, 0.0, 0.0, 1.0], 10.0);

        let narrow_layer = VectorLayer::new(
            "narrow",
            FeatureCollection {
                features: vec![layer.features.features[0].clone()],
            },
            narrow_style,
        );
        let wide_layer = VectorLayer::new(
            "wide",
            FeatureCollection {
                features: vec![layer.features.features[1].clone()],
            },
            wide_style,
        );

        let narrow_mesh = narrow_layer.tessellate(CameraProjection::WebMercator, 1.0);
        let wide_mesh = wide_layer.tessellate(CameraProjection::WebMercator, 1.0);

        // Narrow ribbon should have smaller span than wide ribbon.
        let narrow_span = position_y_span(&narrow_mesh);
        let wide_span = position_y_span(&wide_mesh);
        assert!(
            wide_span > narrow_span,
            "wide ribbon span ({wide_span}) must exceed narrow ribbon span ({narrow_span})",
        );

        // The combined data-driven mesh should have vertices spanning at
        // least as wide as the widest individual ribbon.
        let combined_span = position_y_span(&mesh);
        assert!(
            combined_span >= wide_span * 0.99,
            "combined mesh span ({combined_span}) should be >= wide span ({wide_span})",
        );
    }

    #[test]
    fn data_driven_color_assigns_per_feature_colors() {
        use crate::geometry::PropertyValue;

        let red_feature = Feature {
            geometry: Geometry::LineString(two_point_line()),
            properties: {
                let mut p = HashMap::new();
                p.insert("kind".into(), PropertyValue::String("highway".into()));
                p
            },
        };
        let blue_feature = Feature {
            geometry: Geometry::LineString(two_point_line()),
            properties: {
                let mut p = HashMap::new();
                p.insert("kind".into(), PropertyValue::String("local".into()));
                p
            },
        };
        let features = FeatureCollection {
            features: vec![red_feature, blue_feature],
        };

        let mut style = VectorStyle::line([1.0, 0.0, 0.0, 1.0], 4.0);
        style.stroke_color_expr = Some(Expression::Match {
            input: Box::new(crate::expression::StringExpression::GetProperty {
                key: "kind".into(),
                fallback: String::new(),
            }),
            cases: vec![
                ("highway".into(), [1.0, 0.0, 0.0, 1.0]),
                ("local".into(), [0.0, 0.0, 1.0, 1.0]),
            ],
            fallback: [0.5, 0.5, 0.5, 1.0],
        });
        style.eval_zoom = 10.0;

        let layer = VectorLayer::new("dd_color", features, style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

        assert!(!mesh.is_empty());

        // Vertices should contain both red and blue colors.
        let has_red = mesh
            .colors
            .iter()
            .any(|c| c[0] > 0.9 && c[1] < 0.1 && c[2] < 0.1);
        let has_blue = mesh
            .colors
            .iter()
            .any(|c| c[0] < 0.1 && c[1] < 0.1 && c[2] > 0.9);
        assert!(
            has_red,
            "mesh should contain red vertices from highway feature"
        );
        assert!(
            has_blue,
            "mesh should contain blue vertices from local feature"
        );
    }

    #[test]
    fn non_data_driven_width_expr_uses_uniform_value() {
        // A constant expression is NOT data-driven; the fast path should
        // apply the uniform stroke_width to all features.
        let features = FeatureCollection {
            features: vec![
                Feature {
                    geometry: Geometry::LineString(two_point_line()),
                    properties: HashMap::new(),
                },
                Feature {
                    geometry: Geometry::LineString(two_point_line()),
                    properties: HashMap::new(),
                },
            ],
        };
        let mut style = VectorStyle::line([1.0, 0.0, 0.0, 1.0], 4.0);
        style.width_expr = Some(Expression::Constant(4.0));
        style.eval_zoom = 10.0;

        let layer = VectorLayer::new("uniform", features, style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert!(!mesh.is_empty());

        // All vertices should have the same color (uniform path).
        let first_color = mesh.colors[0];
        assert!(mesh.colors.iter().all(|c| *c == first_color));
    }

    /// Compute the Y-axis extent of all positions in a mesh.
    fn position_y_span(mesh: &VectorMeshData) -> f64 {
        let ys: Vec<f64> = mesh.positions.iter().map(|p| p[1]).collect();
        let min = ys.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        max - min
    }

    // =====================================================================
    // Line gradient tests
    // =====================================================================

    fn blue_to_red_ramp() -> crate::visualization::ColorRamp {
        use crate::visualization::{ColorRamp, ColorStop};
        ColorRamp::new(vec![
            ColorStop {
                value: 0.0,
                color: [0.0, 0.0, 1.0, 1.0],
            },
            ColorStop {
                value: 1.0,
                color: [1.0, 0.0, 0.0, 1.0],
            },
        ])
    }

    #[test]
    fn line_gradient_overrides_vertex_colors() {
        let ramp = blue_to_red_ramp();
        let style = VectorStyle::line_gradient(4.0, ramp);
        let layer = VectorLayer::new(
            "grad",
            FeatureCollection {
                features: vec![Feature {
                    geometry: Geometry::LineString(LineString {
                        coords: vec![
                            GeoCoord::from_lat_lon(0.0, 0.0),
                            GeoCoord::from_lat_lon(0.0, 1.0),
                        ],
                    }),
                    properties: HashMap::new(),
                }],
            },
            style,
        );
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert!(!mesh.colors.is_empty());
        // Start vertices should be blueish (distance ~0 → t ≈ 0).
        // End vertices should be reddish (distance ~max → t ≈ 1).
        let has_blue = mesh.colors.iter().any(|c| c[2] > 0.8 && c[0] < 0.2);
        let has_red = mesh.colors.iter().any(|c| c[0] > 0.8 && c[2] < 0.2);
        assert!(has_blue, "expected some blue-ish vertices near start");
        assert!(has_red, "expected some red-ish vertices near end");
    }

    #[test]
    fn line_gradient_without_ramp_uses_solid_color() {
        let solid = [0.5, 0.5, 0.5, 1.0];
        let style = VectorStyle::line(solid, 4.0);
        let layer = VectorLayer::new(
            "solid",
            FeatureCollection {
                features: vec![Feature {
                    geometry: Geometry::LineString(LineString {
                        coords: vec![
                            GeoCoord::from_lat_lon(0.0, 0.0),
                            GeoCoord::from_lat_lon(0.0, 1.0),
                        ],
                    }),
                    properties: HashMap::new(),
                }],
            },
            style,
        );
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert!(!mesh.colors.is_empty());
        for c in &mesh.colors {
            assert_eq!(*c, solid, "all vertices should share the solid colour");
        }
    }

    #[test]
    fn line_gradient_midpoint_is_interpolated() {
        use crate::visualization::{ColorRamp, ColorStop};
        let ramp = ColorRamp::new(vec![
            ColorStop {
                value: 0.0,
                color: [0.0, 0.0, 0.0, 1.0],
            },
            ColorStop {
                value: 1.0,
                color: [1.0, 1.0, 1.0, 1.0],
            },
        ]);
        let style = VectorStyle::line_gradient(2.0, ramp);
        let layer = VectorLayer::new(
            "mid",
            FeatureCollection {
                features: vec![Feature {
                    geometry: Geometry::LineString(LineString {
                        coords: vec![
                            GeoCoord::from_lat_lon(0.0, 0.0),
                            GeoCoord::from_lat_lon(0.0, 0.5),
                            GeoCoord::from_lat_lon(0.0, 1.0),
                        ],
                    }),
                    properties: HashMap::new(),
                }],
            },
            style,
        );
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        // With three input coords, the midpoint vertices should have
        // colours around 0.5.  Find any vertex with R/G/B in (0.3, 0.7).
        let has_mid = mesh.colors.iter().any(|c| c[0] > 0.3 && c[0] < 0.7);
        assert!(
            has_mid,
            "expected midpoint vertices with interpolated colour"
        );
    }

    #[test]
    fn line_gradient_style_roundtrips_through_line_style_layer() {
        use crate::style::{line_style_with_state, LineStyleLayer, StyleEvalContextFull};
        let ramp = blue_to_red_ramp();
        let mut layer = LineStyleLayer::new("grad", "src");
        layer.line_gradient = Some(ramp.clone());
        let state = HashMap::new();
        let ctx = StyleEvalContextFull::new(5.0, &state);
        let vs = line_style_with_state(&layer, &ctx);
        assert!(vs.line_gradient.is_some());
    }

    // -- Fill-pattern tests -----------------------------------------------

    /// Helper: create a tiny 2×2 checkerboard pattern image.
    fn checkerboard_2x2() -> Arc<PatternImage> {
        // RGBA: black, white, white, black
        #[rustfmt::skip]
        let data = vec![
            0, 0, 0, 255,   255, 255, 255, 255,
            255, 255, 255, 255,   0, 0, 0, 255,
        ];
        Arc::new(PatternImage::new(2, 2, data))
    }

    #[test]
    fn pattern_image_validates_data_length() {
        // 2×2 RGBA needs exactly 16 bytes.
        let img = PatternImage::new(2, 2, vec![0u8; 16]);
        assert_eq!(img.width, 2);
        assert_eq!(img.height, 2);
    }

    #[test]
    #[should_panic(expected = "RGBA8 data length")]
    fn pattern_image_rejects_wrong_data_length() {
        let _img = PatternImage::new(2, 2, vec![0u8; 10]);
    }

    #[test]
    fn fill_pattern_generates_uvs() {
        let pattern = checkerboard_2x2();
        let style = VectorStyle::fill_pattern(pattern);

        let geom = Geometry::Polygon(square_polygon());
        let features = FeatureCollection {
            features: vec![Feature {
                geometry: geom,
                properties: HashMap::new(),
            }],
        };
        let layer = VectorLayer::new("pat", features, style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

        // Pattern is present → UVs must be generated.
        assert!(mesh.fill_pattern.is_some());
        assert!(
            !mesh.fill_pattern_uvs.is_empty(),
            "expected fill_pattern_uvs to be non-empty"
        );
        // Fill UVs are generated for fill polygon vertices only (not outline
        // stroke vertices), so the count may be less than positions.len()
        // when the style includes an outline.
        assert!(
            mesh.fill_pattern_uvs.len() <= mesh.positions.len(),
            "fill_pattern_uvs should not exceed positions count"
        );
    }

    #[test]
    fn solid_fill_has_no_pattern_uvs() {
        let style = VectorStyle::fill([0.5, 0.5, 0.5, 1.0], [0.0, 0.0, 0.0, 1.0], 1.0);

        let geom = Geometry::Polygon(square_polygon());
        let features = FeatureCollection {
            features: vec![Feature {
                geometry: geom,
                properties: HashMap::new(),
            }],
        };
        let layer = VectorLayer::new("solid", features, style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

        assert!(mesh.fill_pattern.is_none());
        assert!(
            mesh.fill_pattern_uvs.is_empty(),
            "solid fills should not generate pattern UVs"
        );
    }

    #[test]
    fn fill_pattern_style_roundtrips_through_fill_style_layer() {
        use crate::style::{fill_style_with_state, FillStyleLayer, StyleEvalContextFull};
        let pattern = checkerboard_2x2();
        let mut layer = FillStyleLayer::new("fp", "src");
        layer.fill_pattern = Some(pattern.clone());
        let state = HashMap::new();
        let ctx = StyleEvalContextFull::new(5.0, &state);
        let vs = fill_style_with_state(&layer, &ctx);
        assert!(vs.fill_pattern.is_some());
        assert_eq!(vs.fill_pattern.as_ref().unwrap().width, 2);
    }

    // -----------------------------------------------------------------------
    // Line-pattern tests
    // -----------------------------------------------------------------------

    fn line_feature() -> FeatureCollection {
        FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![
                        GeoCoord::from_lat_lon(0.0, 0.0),
                        GeoCoord::from_lat_lon(0.0, 1.0),
                    ],
                }),
                properties: HashMap::new(),
            }],
        }
    }

    #[test]
    fn line_pattern_generates_uvs() {
        let pattern = checkerboard_2x2();
        let style = VectorStyle::line_pattern(4.0, pattern);
        let layer = VectorLayer::new("lp", line_feature(), style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

        assert!(
            mesh.line_pattern.is_some(),
            "pattern image should be carried to mesh"
        );
        assert!(
            !mesh.line_pattern_uvs.is_empty(),
            "expected line_pattern_uvs to be non-empty"
        );
        assert_eq!(
            mesh.line_pattern_uvs.len(),
            mesh.positions.len(),
            "each position should have a corresponding pattern UV"
        );
    }

    #[test]
    fn line_pattern_uvs_have_correct_v_range() {
        let pattern = checkerboard_2x2();
        let style = VectorStyle::line_pattern(4.0, pattern);
        let layer = VectorLayer::new("lp", line_feature(), style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

        // Body vertices should have V = 0.0 or V = 1.0 (left/right edges).
        // Cap/join vertices should have V = 0.5.
        let has_left = mesh
            .line_pattern_uvs
            .iter()
            .any(|uv| (uv[1] - 0.0).abs() < 0.01);
        let has_right = mesh
            .line_pattern_uvs
            .iter()
            .any(|uv| (uv[1] - 1.0).abs() < 0.01);
        assert!(has_left, "expected some V=0.0 vertices (left edge)");
        assert!(has_right, "expected some V=1.0 vertices (right edge)");

        // All V values should be in [0, 1].
        for uv in &mesh.line_pattern_uvs {
            assert!(
                uv[1] >= -0.01 && uv[1] <= 1.01,
                "V coordinate {:.3} outside [0, 1]",
                uv[1]
            );
        }
    }

    #[test]
    fn solid_line_has_no_pattern_uvs() {
        let style = VectorStyle::line([1.0, 0.0, 0.0, 1.0], 4.0);
        let layer = VectorLayer::new("solid", line_feature(), style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

        assert!(mesh.line_pattern.is_none());
        assert!(
            mesh.line_pattern_uvs.is_empty(),
            "solid lines should not generate pattern UVs"
        );
    }

    #[test]
    fn line_pattern_style_constructor() {
        let pattern = checkerboard_2x2();
        let style = VectorStyle::line_pattern(6.0, pattern.clone());
        assert_eq!(style.render_mode, VectorRenderMode::Line);
        assert_eq!(style.stroke_width, 6.0);
        assert!(style.line_pattern.is_some());
        assert_eq!(style.line_pattern.as_ref().unwrap().width, 2);
    }

    #[test]
    fn line_pattern_style_roundtrips_through_line_style_layer() {
        use crate::style::{line_style_with_state, LineStyleLayer, StyleEvalContextFull};
        let pattern = checkerboard_2x2();
        let mut layer = LineStyleLayer::new("lp", "src");
        layer.line_pattern = Some(pattern.clone());
        let state = HashMap::new();
        let ctx = StyleEvalContextFull::new(5.0, &state);
        let vs = line_style_with_state(&layer, &ctx);
        assert!(vs.line_pattern.is_some());
        assert_eq!(vs.line_pattern.as_ref().unwrap().width, 2);
    }

    #[test]
    fn line_pattern_u_increases_along_line() {
        let pattern = checkerboard_2x2();
        let style = VectorStyle::line_pattern(4.0, pattern);

        // Longer line to get more meaningful distance variation.
        let features = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::LineString(LineString {
                    coords: vec![
                        GeoCoord::from_lat_lon(0.0, 0.0),
                        GeoCoord::from_lat_lon(0.0, 5.0),
                    ],
                }),
                properties: HashMap::new(),
            }],
        };
        let layer = VectorLayer::new("lp", features, style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);

        // Body vertices (V=0 or V=1) should have increasing U along the line.
        let body_us: Vec<f32> = mesh
            .line_pattern_uvs
            .iter()
            .filter(|uv| (uv[1] - 0.0).abs() < 0.01 || (uv[1] - 1.0).abs() < 0.01)
            .map(|uv| uv[0])
            .collect();
        assert!(
            !body_us.is_empty(),
            "should have body vertices with pattern UVs"
        );
        // The max U should be greater than 0 (line has non-zero length).
        let max_u = body_us.iter().cloned().fold(0.0_f32, f32::max);
        assert!(max_u > 0.0, "max U along line should be > 0, got {max_u}");
    }

    #[test]
    fn heatmap_tessellation_populates_heatmap_points() {
        let gc = |lat: f64, lon: f64| rustial_math::GeoCoord::from_lat_lon(lat, lon);
        let features = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point {
                    coord: gc(0.0, 0.0),
                }),
                properties: HashMap::new(),
            }],
        };
        let style = VectorStyle::heatmap([1.0, 0.0, 0.0, 1.0], 20.0, 1.0);
        let layer = VectorLayer::new("hm", features, style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert!(
            !mesh.heatmap_points.is_empty(),
            "heatmap tessellation should populate heatmap_points"
        );
        let pt = &mesh.heatmap_points[0];
        assert!(pt[3] > 0.0, "heatmap radius should be positive: {}", pt[3]);
    }

    #[test]
    fn circle_tessellation_populates_circle_instances() {
        let gc = |lat: f64, lon: f64| rustial_math::GeoCoord::from_lat_lon(lat, lon);
        let features = FeatureCollection {
            features: vec![Feature {
                geometry: Geometry::Point(Point {
                    coord: gc(0.0, 0.0),
                }),
                properties: HashMap::new(),
            }],
        };
        let style = VectorStyle::circle([0.0, 1.0, 0.0, 1.0], 10.0, [0.0, 0.0, 0.0, 1.0], 2.0);
        let layer = VectorLayer::new("cc", features, style);
        let mesh = layer.tessellate(CameraProjection::WebMercator, 1.0);
        assert!(
            !mesh.circle_instances.is_empty(),
            "circle tessellation should populate circle_instances"
        );
        assert!(
            mesh.circle_instances[0].radius > 0.0,
            "circle radius should be positive"
        );
    }

    #[test]
    fn vector_render_mode_draped_variants() {
        assert!(VectorRenderMode::Fill.is_draped());
        assert!(VectorRenderMode::Line.is_draped());
        assert!(VectorRenderMode::Generic.is_draped());
    }

    #[test]
    fn vector_render_mode_non_draped_variants() {
        assert!(!VectorRenderMode::Circle.is_draped());
        assert!(!VectorRenderMode::Heatmap.is_draped());
        assert!(!VectorRenderMode::FillExtrusion.is_draped());
        assert!(!VectorRenderMode::Symbol.is_draped());
    }
}
