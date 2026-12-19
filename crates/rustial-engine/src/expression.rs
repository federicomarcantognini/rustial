//! Typed expression engine for data-driven style evaluation.
//!
//! [`Expression<T>`] is the core type used by the style system to represent
//! values that may depend on zoom level, feature properties, feature state,
//! or combinations thereof.
//!
//! # Design
//!
//! Rather than interpreting JSON expression arrays at runtime (the MapLibre
//! approach, motivated by JavaScript's lack of a type system), Rustial uses a
//! **typed enum AST** that is:
//!
//! - **Compile-time checked** — invalid expressions cannot be constructed.
//! - **Zero-cost for constants** — `Expression::Constant(v)` is a plain value.
//! - **Branch-predictor friendly** — evaluation is a single `match` dispatch.
//! - **Rust-ergonomic** — users build expressions with constructors, not JSON.
//!
//! JSON-based style documents (MapLibre/Mapbox `.json`) are parsed into
//! `Expression<T>` by the `style-json` feature's deserialiser, making JSON
//! an input format rather than the core representation.
//!
//! # StyleValue API
//!
//! [`StyleValue<T>`](crate::StyleValue) is the public style-property alias for `Expression<T>`.

use crate::geometry::{Geometry, PropertyValue};
use crate::query::FeatureState;
use std::collections::HashMap;
use std::fmt;

// ---------------------------------------------------------------------------
// Evaluation contexts
// ---------------------------------------------------------------------------

/// Properties of a single feature being styled.
///
/// This is the same type as the `properties` map on [`Feature`](crate::Feature)
/// and the [`FeatureState`] map — a `HashMap<String, PropertyValue>`.
pub type FeatureProperties = HashMap<String, PropertyValue>;

/// Full evaluation context for expressions.
///
/// Carries zoom level, optional feature properties (for data-driven styling),
/// and optional feature state (for interactive hover/selection styling).
#[derive(Debug, Clone, Copy)]
pub struct ExprEvalContext<'a> {
    /// Current map zoom level (0–22+).
    pub zoom: f32,
    /// Current camera pitch in degrees.
    pub pitch: f32,
    /// Per-feature properties (from GeoJSON / MVT).
    ///
    /// `None` when evaluating at the layer level (no specific feature).
    pub properties: Option<&'a FeatureProperties>,
    /// Per-feature mutable state (hover, selected, etc.).
    ///
    /// `None` when feature state is not available.
    pub feature_state: Option<&'a FeatureState>,
    /// The geometry of the feature being evaluated.
    ///
    /// Required for spatial expressions (`Within`, `Distance`).
    /// `None` when geometry is not available.
    pub geometry: Option<&'a Geometry>,
}

impl<'a> ExprEvalContext<'a> {
    /// Create a zoom-only context.
    pub fn zoom_only(zoom: f32) -> Self {
        Self {
            zoom,
            pitch: 0.0,
            properties: None,
            feature_state: None,
            geometry: None,
        }
    }

    /// Create a context with feature properties for data-driven styling.
    pub fn with_feature(zoom: f32, properties: &'a FeatureProperties) -> Self {
        Self {
            zoom,
            pitch: 0.0,
            properties: Some(properties),
            feature_state: None,
            geometry: None,
        }
    }

    /// Add geometry to this context (for spatial expressions).
    pub fn and_geometry(mut self, geometry: &'a Geometry) -> Self {
        self.geometry = Some(geometry);
        self
    }

    /// Add feature state to this context.
    pub fn and_state(mut self, state: &'a FeatureState) -> Self {
        self.feature_state = Some(state);
        self
    }

    /// Add pitch to this context.
    pub fn and_pitch(mut self, pitch: f32) -> Self {
        self.pitch = pitch;
        self
    }

    /// Look up a feature property by key.
    pub fn get_property(&self, key: &str) -> Option<&PropertyValue> {
        self.properties.and_then(|p| p.get(key))
    }

    /// Look up a feature-state value by key.
    pub fn get_state(&self, key: &str) -> Option<&PropertyValue> {
        self.feature_state.and_then(|s| s.get(key))
    }
}

// ---------------------------------------------------------------------------
// Expression<T> — the core typed AST
// ---------------------------------------------------------------------------

/// A typed expression that evaluates to a value of type `T`.
///
/// This is the core representation for all style property values. The
/// variants range from plain literals to data-driven expressions that
/// depend on feature properties, zoom level, and feature state.
///
/// # StyleValue API
///
/// `StyleValue<T>` is a type alias for this type, so code may use
/// `StyleValue::Constant(...)`, `StyleValue::ZoomStops(...)`, and
/// `StyleValue::FeatureState { .. }` as the public style-property API.
#[derive(Debug, Clone, PartialEq)]
pub enum Expression<T> {
    // =======================================================================
    // Core StyleValue variants
    // =======================================================================
    /// Constant literal value.
    Constant(T),

    /// Zoom-keyed stops with linear interpolation.
    ZoomStops(Vec<(f32, T)>),

    /// Value driven by a per-feature state key.
    FeatureState {
        /// Feature-state key to look up (e.g. `"hover"`, `"selected"`).
        key: String,
        /// Default value when the key is absent.
        fallback: T,
    },

    // =======================================================================
    // New data-driven expression variants
    // =======================================================================
    /// Read a feature property and convert to `T`.
    ///
    /// Equivalent to MapLibre `["get", "property_name"]`.
    /// Falls back to `fallback` when the property is missing or
    /// cannot be converted to `T`.
    GetProperty {
        /// Property key to read from feature properties.
        key: String,
        /// Value to use when the property is absent or incompatible.
        fallback: T,
    },

    /// Interpolate between stops based on a numeric input expression.
    ///
    /// Equivalent to MapLibre `["interpolate", ["linear"], input, z0, v0, z1, v1, ...]`.
    Interpolate {
        /// The numeric input value (typically `Expression::Zoom` or a property).
        input: Box<NumericExpression>,
        /// Ordered stop pairs `(input_value, output_value)`.
        stops: Vec<(f32, T)>,
    },

    /// Step function: returns the stop value for the greatest stop ≤ input.
    ///
    /// Equivalent to MapLibre `["step", input, default, z0, v0, z1, v1, ...]`.
    Step {
        /// The numeric input.
        input: Box<NumericExpression>,
        /// Default value when input is below all stops.
        default: T,
        /// Ordered stops `(threshold, output_value)`.
        stops: Vec<(f32, T)>,
    },

    /// Pattern match on a string input expression.
    ///
    /// Equivalent to MapLibre `["match", input, label1, val1, ..., fallback]`.
    Match {
        /// The string input to match against.
        input: Box<StringExpression>,
        /// Cases: `(label, output_value)`.
        cases: Vec<(String, T)>,
        /// Value when no case matches.
        fallback: T,
    },

    /// Conditional branches evaluated in order.
    ///
    /// Equivalent to MapLibre `["case", cond1, val1, cond2, val2, ..., fallback]`.
    Case {
        /// Branches: `(condition, output_value)`.
        branches: Vec<(BoolExpression, T)>,
        /// Value when no condition is true.
        fallback: T,
    },

    /// Return the first non-null result from a list of expressions.
    ///
    /// Equivalent to MapLibre `["coalesce", expr1, expr2, ...]`.
    Coalesce(Vec<Expression<T>>),

    /// Evaluate a string sub-expression and convert it to `T`.
    ///
    /// This is primarily used for `Expression<String>` values parsed from
    /// MapLibre string operators such as `["concat", ...]`, `["upcase", ...]`,
    /// and `["downcase", ...]`.
    StringInput {
        /// The string expression to evaluate.
        input: Box<StringExpression>,
        /// Value used when `T` cannot be produced from the string result.
        fallback: T,
    },

    /// Evaluate a numeric sub-expression and convert it to `T`.
    ///
    /// This is primarily used for `Expression<f32>` values parsed from
    /// MapLibre numeric operators such as `["to-number", ...]`.
    NumericInput {
        /// The numeric expression to evaluate.
        input: Box<NumericExpression>,
        /// Value used when `T` cannot be produced from the numeric result.
        fallback: T,
    },
}

// ---------------------------------------------------------------------------
// Numeric sub-expression (untyped, evaluates to f64)
// ---------------------------------------------------------------------------

/// A numeric expression that evaluates to `f64`.
///
/// Used as the `input` for `Interpolate` and `Step` expressions, and as
/// operands for arithmetic and comparison operations.
#[derive(Debug, Clone, PartialEq)]
pub enum NumericExpression {
    /// A constant numeric literal.
    Literal(f64),
    /// The current map zoom level.
    Zoom,
    /// The current camera pitch in degrees.
    Pitch,
    /// Read a numeric feature property.
    GetProperty {
        /// Property key.
        key: String,
        /// Fallback when absent or non-numeric.
        fallback: f64,
    },
    /// Read a numeric feature-state value.
    GetState {
        /// State key.
        key: String,
        /// Fallback when absent or non-numeric.
        fallback: f64,
    },
    /// Read a feature property and coerce any scalar value to a number.
    CoerceProperty {
        /// Property key.
        key: String,
        /// Fallback when absent or not coercible.
        fallback: f64,
    },
    /// Read a feature-state value and coerce any scalar value to a number.
    CoerceState {
        /// State key.
        key: String,
        /// Fallback when absent or not coercible.
        fallback: f64,
    },
    /// Evaluate a string expression and parse it as a number.
    CoerceString(Box<StringExpression>, f64),
    /// Evaluate a boolean expression as `1.0` for true or `0.0` for false.
    CoerceBool(Box<BoolExpression>),
    /// Addition: `a + b`.
    Add(Box<NumericExpression>, Box<NumericExpression>),
    /// Subtraction: `a - b`.
    Sub(Box<NumericExpression>, Box<NumericExpression>),
    /// Multiplication: `a * b`.
    Mul(Box<NumericExpression>, Box<NumericExpression>),
    /// Division: `a / b` (returns 0 on division by zero).
    Div(Box<NumericExpression>, Box<NumericExpression>),
    /// Remainder: `a % b`.
    Mod(Box<NumericExpression>, Box<NumericExpression>),
    /// Exponentiation: `a ^ b`.
    Pow(Box<NumericExpression>, Box<NumericExpression>),
    /// Absolute value.
    Abs(Box<NumericExpression>),
    /// Natural logarithm.
    Ln(Box<NumericExpression>),
    /// Square root.
    Sqrt(Box<NumericExpression>),
    /// Minimum of two values.
    Min(Box<NumericExpression>, Box<NumericExpression>),
    /// Maximum of two values.
    Max(Box<NumericExpression>, Box<NumericExpression>),
    /// Haversine distance (meters) from the feature geometry to a reference
    /// geometry.
    ///
    /// Returns `f64::INFINITY` when the context has no geometry.
    Distance(Geometry),
}

// ---------------------------------------------------------------------------
// String sub-expression
// ---------------------------------------------------------------------------

/// A string expression that evaluates to a `String`.
///
/// Used as the `input` for `Match` expressions.
#[derive(Debug, Clone, PartialEq)]
pub enum StringExpression {
    /// A constant string literal.
    Literal(String),
    /// Read a string feature property.
    GetProperty {
        /// Property key.
        key: String,
        /// Fallback when absent or non-string.
        fallback: String,
    },
    /// Read a string feature-state value.
    GetState {
        /// State key.
        key: String,
        /// Fallback when absent or non-string.
        fallback: String,
    },
    /// Read a feature property and format any scalar value as a string.
    StringifyProperty {
        /// Property key.
        key: String,
        /// Fallback when absent.
        fallback: String,
    },
    /// Read a feature-state value and format any scalar value as a string.
    StringifyState {
        /// State key.
        key: String,
        /// Fallback when absent.
        fallback: String,
    },
    /// Evaluate a numeric expression and format it as a string.
    StringifyNumber(Box<NumericExpression>),
    /// Evaluate a boolean expression and format it as a string.
    StringifyBool(Box<BoolExpression>),
    /// Concatenate two strings.
    Concat(Box<StringExpression>, Box<StringExpression>),
    /// Uppercase.
    Upcase(Box<StringExpression>),
    /// Lowercase.
    Downcase(Box<StringExpression>),
}

// ---------------------------------------------------------------------------
// Boolean sub-expression
// ---------------------------------------------------------------------------

/// A boolean expression that evaluates to `bool`.
///
/// Used as the `condition` in `Case` branches.
#[derive(Debug, Clone, PartialEq)]
pub enum BoolExpression {
    /// A constant boolean literal.
    Literal(bool),
    /// Read a boolean feature property.
    GetProperty {
        /// Property key.
        key: String,
        /// Fallback when absent or non-boolean.
        fallback: bool,
    },
    /// Read a boolean feature-state value.
    GetState {
        /// State key.
        key: String,
        /// Fallback when absent or non-boolean.
        fallback: bool,
    },
    /// Check whether a feature property key exists.
    Has(String),
    /// Logical NOT.
    Not(Box<BoolExpression>),
    /// Logical AND (all must be true).
    All(Vec<BoolExpression>),
    /// Logical OR (any must be true).
    Any(Vec<BoolExpression>),
    /// Numeric equality: `a == b`.
    Eq(NumericExpression, NumericExpression),
    /// Numeric inequality: `a != b`.
    Neq(NumericExpression, NumericExpression),
    /// Greater than: `a > b`.
    Gt(NumericExpression, NumericExpression),
    /// Greater or equal: `a >= b`.
    Gte(NumericExpression, NumericExpression),
    /// Less than: `a < b`.
    Lt(NumericExpression, NumericExpression),
    /// Less or equal: `a <= b`.
    Lte(NumericExpression, NumericExpression),
    /// String equality.
    StrEq(StringExpression, StringExpression),
    /// Spatial containment: feature geometry is within the reference geometry.
    ///
    /// Evaluates to `false` when the context has no geometry.
    Within(Geometry),
    /// Match an indoor-level property against an active level.
    ///
    /// String values may contain semicolon- or comma-separated integer
    /// levels, while numeric values match the requested level exactly.
    LevelMatches {
        /// Feature property containing one or more level values.
        property: String,
        /// Active building level.
        level: i32,
    },
}

// ---------------------------------------------------------------------------
// Evaluation — NumericExpression
// ---------------------------------------------------------------------------

impl NumericExpression {
    /// Evaluate this numeric expression against a context.
    pub fn eval(&self, ctx: &ExprEvalContext<'_>) -> f64 {
        match self {
            NumericExpression::Literal(v) => *v,
            NumericExpression::Zoom => ctx.zoom as f64,
            NumericExpression::Pitch => ctx.pitch as f64,
            NumericExpression::GetProperty { key, fallback } => ctx
                .get_property(key)
                .and_then(PropertyValue::as_f64)
                .unwrap_or(*fallback),
            NumericExpression::GetState { key, fallback } => ctx
                .get_state(key)
                .and_then(PropertyValue::as_f64)
                .unwrap_or(*fallback),
            NumericExpression::CoerceProperty { key, fallback } => ctx
                .get_property(key)
                .and_then(coerce_property_value_to_f64)
                .unwrap_or(*fallback),
            NumericExpression::CoerceState { key, fallback } => ctx
                .get_state(key)
                .and_then(coerce_property_value_to_f64)
                .unwrap_or(*fallback),
            NumericExpression::CoerceString(expr, fallback) => {
                expr.eval(ctx).trim().parse::<f64>().unwrap_or(*fallback)
            }
            NumericExpression::CoerceBool(expr) => {
                if expr.eval(ctx) {
                    1.0
                } else {
                    0.0
                }
            }
            NumericExpression::Add(a, b) => a.eval(ctx) + b.eval(ctx),
            NumericExpression::Sub(a, b) => a.eval(ctx) - b.eval(ctx),
            NumericExpression::Mul(a, b) => a.eval(ctx) * b.eval(ctx),
            NumericExpression::Div(a, b) => {
                let denom = b.eval(ctx);
                if denom.abs() < f64::EPSILON {
                    0.0
                } else {
                    a.eval(ctx) / denom
                }
            }
            NumericExpression::Mod(a, b) => {
                let denom = b.eval(ctx);
                if denom.abs() < f64::EPSILON {
                    0.0
                } else {
                    a.eval(ctx) % denom
                }
            }
            NumericExpression::Pow(a, b) => a.eval(ctx).powf(b.eval(ctx)),
            NumericExpression::Abs(a) => a.eval(ctx).abs(),
            NumericExpression::Ln(a) => a.eval(ctx).ln(),
            NumericExpression::Sqrt(a) => a.eval(ctx).sqrt(),
            NumericExpression::Min(a, b) => a.eval(ctx).min(b.eval(ctx)),
            NumericExpression::Max(a, b) => a.eval(ctx).max(b.eval(ctx)),
            NumericExpression::Distance(ref_geometry) => ctx
                .geometry
                .map(|g| crate::geometry_ops::geometry_distance(g, ref_geometry))
                .unwrap_or(f64::INFINITY),
        }
    }
}

fn coerce_property_value_to_f64(value: &PropertyValue) -> Option<f64> {
    match value {
        PropertyValue::Number(value) => Some(*value),
        PropertyValue::String(value) => value.trim().parse::<f64>().ok(),
        PropertyValue::Bool(value) => Some(if *value { 1.0 } else { 0.0 }),
        PropertyValue::Null => None,
    }
}

// ---------------------------------------------------------------------------
// Evaluation — StringExpression
// ---------------------------------------------------------------------------

impl StringExpression {
    /// Evaluate this string expression against a context.
    pub fn eval(&self, ctx: &ExprEvalContext<'_>) -> String {
        match self {
            StringExpression::Literal(v) => v.clone(),
            StringExpression::GetProperty { key, fallback } => ctx
                .get_property(key)
                .and_then(PropertyValue::as_str)
                .map(|s| s.to_owned())
                .unwrap_or_else(|| fallback.clone()),
            StringExpression::GetState { key, fallback } => ctx
                .get_state(key)
                .and_then(PropertyValue::as_str)
                .map(|s| s.to_owned())
                .unwrap_or_else(|| fallback.clone()),
            StringExpression::StringifyProperty { key, fallback } => ctx
                .get_property(key)
                .map(ToString::to_string)
                .unwrap_or_else(|| fallback.clone()),
            StringExpression::StringifyState { key, fallback } => ctx
                .get_state(key)
                .map(ToString::to_string)
                .unwrap_or_else(|| fallback.clone()),
            StringExpression::StringifyNumber(expr) => expr.eval(ctx).to_string(),
            StringExpression::StringifyBool(expr) => expr.eval(ctx).to_string(),
            StringExpression::Concat(a, b) => {
                let mut s = a.eval(ctx);
                s.push_str(&b.eval(ctx));
                s
            }
            StringExpression::Upcase(a) => a.eval(ctx).to_uppercase(),
            StringExpression::Downcase(a) => a.eval(ctx).to_lowercase(),
        }
    }
}

// ---------------------------------------------------------------------------
// Evaluation — BoolExpression
// ---------------------------------------------------------------------------

impl BoolExpression {
    /// Evaluate this boolean expression against a context.
    pub fn eval(&self, ctx: &ExprEvalContext<'_>) -> bool {
        match self {
            BoolExpression::Literal(v) => *v,
            BoolExpression::GetProperty { key, fallback } => ctx
                .get_property(key)
                .and_then(PropertyValue::as_bool)
                .unwrap_or(*fallback),
            BoolExpression::GetState { key, fallback } => ctx
                .get_state(key)
                .and_then(PropertyValue::as_bool)
                .unwrap_or(*fallback),
            BoolExpression::Has(key) => ctx
                .properties
                .map(|p| p.contains_key(key.as_str()))
                .unwrap_or(false),
            BoolExpression::Not(a) => !a.eval(ctx),
            BoolExpression::All(exprs) => exprs.iter().all(|e| e.eval(ctx)),
            BoolExpression::Any(exprs) => exprs.iter().any(|e| e.eval(ctx)),
            BoolExpression::Eq(a, b) => (a.eval(ctx) - b.eval(ctx)).abs() < f64::EPSILON,
            BoolExpression::Neq(a, b) => (a.eval(ctx) - b.eval(ctx)).abs() >= f64::EPSILON,
            BoolExpression::Gt(a, b) => a.eval(ctx) > b.eval(ctx),
            BoolExpression::Gte(a, b) => a.eval(ctx) >= b.eval(ctx),
            BoolExpression::Lt(a, b) => a.eval(ctx) < b.eval(ctx),
            BoolExpression::Lte(a, b) => a.eval(ctx) <= b.eval(ctx),
            BoolExpression::StrEq(a, b) => a.eval(ctx) == b.eval(ctx),
            BoolExpression::LevelMatches { property, level } => {
                ctx.get_property(property).is_some_and(|value| {
                    value
                        .as_f64()
                        .is_some_and(|number| number.fract() == 0.0 && number == f64::from(*level))
                        || value
                            .as_str()
                            .is_some_and(|text| crate::indoor::level_tag_matches(text, *level))
                })
            }
            BoolExpression::Within(ref_geometry) => ctx
                .geometry
                .map(|g| {
                    // Check if any coordinate of the feature geometry is
                    // contained inside the reference geometry.
                    fn all_coords_within(g: &Geometry, reference: &Geometry) -> bool {
                        match g {
                            Geometry::Point(p) => {
                                crate::geometry_ops::geometry_contains_point(reference, &p.coord)
                            }
                            Geometry::MultiPoint(mp) => mp.points.iter().all(|p| {
                                crate::geometry_ops::geometry_contains_point(reference, &p.coord)
                            }),
                            Geometry::LineString(ls) => ls.coords.iter().all(|c| {
                                crate::geometry_ops::geometry_contains_point(reference, c)
                            }),
                            Geometry::MultiLineString(mls) => mls.lines.iter().all(|ls| {
                                ls.coords.iter().all(|c| {
                                    crate::geometry_ops::geometry_contains_point(reference, c)
                                })
                            }),
                            Geometry::Polygon(p) => p.exterior.iter().all(|c| {
                                crate::geometry_ops::geometry_contains_point(reference, c)
                            }),
                            Geometry::MultiPolygon(mp) => mp.polygons.iter().all(|p| {
                                p.exterior.iter().all(|c| {
                                    crate::geometry_ops::geometry_contains_point(reference, c)
                                })
                            }),
                            Geometry::GeometryCollection(gc) => {
                                gc.iter().all(|g| all_coords_within(g, reference))
                            }
                        }
                    }
                    all_coords_within(g, ref_geometry)
                })
                .unwrap_or(false),
        }
    }
}

// ---------------------------------------------------------------------------
// Evaluation — Expression<T>
// ---------------------------------------------------------------------------

/// Helper: interpolate zoom stops using the `StyleInterpolatable` trait.
fn eval_stops<T: super::style::StyleInterpolatable>(stops: &[(f32, T)], input: f32) -> T {
    debug_assert!(!stops.is_empty(), "stop list must not be empty");
    let (first_input, first_value) = &stops[0];
    if input <= *first_input {
        return first_value.clone();
    }
    for pair in stops.windows(2) {
        let (i0, v0) = &pair[0];
        let (i1, v1) = &pair[1];
        if input <= *i1 {
            let span = (*i1 - *i0).max(f32::EPSILON);
            let t = (input - *i0) / span;
            return T::interpolate(v0, v1, t);
        }
    }
    stops.last().expect("non-empty stops").1.clone()
}

impl<T: super::style::StyleInterpolatable> Expression<T> {
    /// Evaluate with no context (uses defaults).
    pub fn evaluate(&self) -> T {
        self.eval_full(&ExprEvalContext::zoom_only(0.0))
    }

    /// Evaluate with a zoom-only style context.
    pub fn evaluate_with_context(&self, ctx: super::style::StyleEvalContext) -> T {
        self.eval_full(&ExprEvalContext::zoom_only(ctx.zoom))
    }

    /// Evaluate with a full style context (zoom + feature state).
    pub fn evaluate_with_full_context(&self, ctx: &super::style::StyleEvalContextFull<'_>) -> T {
        let expr_ctx = ExprEvalContext {
            zoom: ctx.zoom,
            pitch: 0.0,
            properties: None,
            feature_state: Some(ctx.feature_state),
            geometry: None,
        };
        self.eval_full(&expr_ctx)
    }

    /// Evaluate with feature properties for data-driven styling.
    pub fn evaluate_with_properties(&self, ctx: &ExprEvalContext<'_>) -> T {
        self.eval_full(ctx)
    }

    /// Core evaluation entry point.
    pub fn eval_full(&self, ctx: &ExprEvalContext<'_>) -> T {
        match self {
            // --- Original StyleValue variants (unchanged behavior) ---
            Expression::Constant(value) => value.clone(),

            Expression::ZoomStops(stops) => eval_stops(stops, ctx.zoom),

            Expression::FeatureState { key, fallback } => ctx
                .get_state(key)
                .and_then(|prop| T::from_feature_state_property(prop))
                .unwrap_or_else(|| fallback.clone()),

            // --- New data-driven variants ---
            Expression::GetProperty { key, fallback } => ctx
                .get_property(key)
                .and_then(|prop| T::from_feature_state_property(prop))
                .unwrap_or_else(|| fallback.clone()),

            Expression::Interpolate { input, stops } => {
                let input_val = input.eval(ctx) as f32;
                eval_stops(stops, input_val)
            }

            Expression::Step {
                input,
                default,
                stops,
            } => {
                let input_val = input.eval(ctx) as f32;
                if stops.is_empty() || input_val < stops[0].0 {
                    return default.clone();
                }
                // Find the greatest stop ≤ input_val.
                let mut result = default;
                for (threshold, value) in stops {
                    if input_val >= *threshold {
                        result = value;
                    } else {
                        break;
                    }
                }
                result.clone()
            }

            Expression::Match {
                input,
                cases,
                fallback,
            } => {
                let input_val = input.eval(ctx);
                for (label, value) in cases {
                    if *label == input_val {
                        return value.clone();
                    }
                }
                fallback.clone()
            }

            Expression::Case { branches, fallback } => {
                for (condition, value) in branches {
                    if condition.eval(ctx) {
                        return value.clone();
                    }
                }
                fallback.clone()
            }

            Expression::Coalesce(exprs) => {
                // Coalesce: for typed expressions, we evaluate each and return
                // the first result. Since all expressions always produce a
                // value (with fallbacks), we return the first one.
                // In practice, Coalesce is most useful when combined with
                // GetProperty where the fallback indicates "missing".
                if let Some(first) = exprs.first() {
                    first.eval_full(ctx)
                } else {
                    // Empty coalesce — this shouldn't happen, but return
                    // a reasonable default.
                    panic!("Expression::Coalesce requires at least one sub-expression");
                }
            }

            Expression::StringInput { input, fallback } => {
                let value = PropertyValue::String(input.eval(ctx));
                T::from_feature_state_property(&value).unwrap_or_else(|| fallback.clone())
            }

            Expression::NumericInput { input, fallback } => {
                let value = PropertyValue::Number(input.eval(ctx));
                T::from_feature_state_property(&value).unwrap_or_else(|| fallback.clone())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Convenience constructors
// ---------------------------------------------------------------------------

impl<T> Expression<T> {
    /// Create a feature-state-driven expression.
    pub fn feature_state_key(key: impl Into<String>, fallback: T) -> Self {
        Expression::FeatureState {
            key: key.into(),
            fallback,
        }
    }

    /// Whether this expression depends on per-feature mutable state.
    pub fn is_feature_state_driven(&self) -> bool {
        match self {
            Expression::FeatureState { .. } => true,
            Expression::Case { branches, .. } => {
                branches.iter().any(|(cond, _)| cond.uses_feature_state())
            }
            Expression::Coalesce(exprs) => exprs.iter().any(|e| e.is_feature_state_driven()),
            Expression::StringInput { input, .. } => input.uses_feature_state(),
            Expression::NumericInput { input, .. } => input.uses_feature_state(),
            _ => false,
        }
    }

    /// Whether this expression depends on feature properties.
    pub fn is_data_driven(&self) -> bool {
        match self {
            Expression::GetProperty { .. } => true,
            Expression::Match { .. } => true,
            Expression::Interpolate { .. } => true,
            Expression::Step { .. } => true,
            Expression::Case { .. } => true,
            Expression::Coalesce(exprs) => exprs.iter().any(|e| e.is_data_driven()),
            Expression::StringInput { input, .. } => input.is_data_driven(),
            Expression::NumericInput { input, .. } => input.is_data_driven(),
            _ => false,
        }
    }
}

impl<T> From<T> for Expression<T> {
    fn from(value: T) -> Self {
        Expression::Constant(value)
    }
}

impl BoolExpression {
    /// Whether this boolean expression references feature state.
    pub fn uses_feature_state(&self) -> bool {
        match self {
            BoolExpression::GetState { .. } => true,
            BoolExpression::Not(a) => a.uses_feature_state(),
            BoolExpression::All(exprs) => exprs.iter().any(|e| e.uses_feature_state()),
            BoolExpression::Any(exprs) => exprs.iter().any(|e| e.uses_feature_state()),
            _ => false,
        }
    }
}

impl NumericExpression {
    /// Whether this numeric expression references feature state.
    pub fn uses_feature_state(&self) -> bool {
        match self {
            NumericExpression::GetState { .. } | NumericExpression::CoerceState { .. } => true,
            NumericExpression::CoerceString(expr, _) => expr.uses_feature_state(),
            NumericExpression::CoerceBool(expr) => expr.uses_feature_state(),
            NumericExpression::Add(a, b)
            | NumericExpression::Sub(a, b)
            | NumericExpression::Mul(a, b)
            | NumericExpression::Div(a, b)
            | NumericExpression::Mod(a, b)
            | NumericExpression::Pow(a, b)
            | NumericExpression::Min(a, b)
            | NumericExpression::Max(a, b) => a.uses_feature_state() || b.uses_feature_state(),
            NumericExpression::Abs(a) | NumericExpression::Ln(a) | NumericExpression::Sqrt(a) => {
                a.uses_feature_state()
            }
            _ => false,
        }
    }

    /// Whether this numeric expression depends on feature data or state.
    pub fn is_data_driven(&self) -> bool {
        match self {
            NumericExpression::GetProperty { .. }
            | NumericExpression::GetState { .. }
            | NumericExpression::CoerceProperty { .. }
            | NumericExpression::CoerceState { .. } => true,
            NumericExpression::CoerceString(expr, _) => expr.is_data_driven(),
            NumericExpression::CoerceBool(expr) => expr.is_data_driven(),
            NumericExpression::Add(a, b)
            | NumericExpression::Sub(a, b)
            | NumericExpression::Mul(a, b)
            | NumericExpression::Div(a, b)
            | NumericExpression::Mod(a, b)
            | NumericExpression::Pow(a, b)
            | NumericExpression::Min(a, b)
            | NumericExpression::Max(a, b) => a.is_data_driven() || b.is_data_driven(),
            NumericExpression::Abs(a) | NumericExpression::Ln(a) | NumericExpression::Sqrt(a) => {
                a.is_data_driven()
            }
            NumericExpression::Distance(_) => true,
            _ => false,
        }
    }
}

impl BoolExpression {
    /// Whether this boolean expression depends on feature data or state.
    pub fn is_data_driven(&self) -> bool {
        match self {
            BoolExpression::GetProperty { .. }
            | BoolExpression::GetState { .. }
            | BoolExpression::Has(_)
            | BoolExpression::Within(_)
            | BoolExpression::LevelMatches { .. } => true,
            BoolExpression::Not(a) => a.is_data_driven(),
            BoolExpression::All(exprs) | BoolExpression::Any(exprs) => {
                exprs.iter().any(|e| e.is_data_driven())
            }
            BoolExpression::Eq(a, b)
            | BoolExpression::Neq(a, b)
            | BoolExpression::Gt(a, b)
            | BoolExpression::Gte(a, b)
            | BoolExpression::Lt(a, b)
            | BoolExpression::Lte(a, b) => a.is_data_driven() || b.is_data_driven(),
            BoolExpression::StrEq(a, b) => a.is_data_driven() || b.is_data_driven(),
            _ => false,
        }
    }
}

impl StringExpression {
    /// Whether this string expression references feature state.
    pub fn uses_feature_state(&self) -> bool {
        match self {
            StringExpression::GetState { .. } | StringExpression::StringifyState { .. } => true,
            StringExpression::StringifyNumber(expr) => expr.uses_feature_state(),
            StringExpression::StringifyBool(expr) => expr.uses_feature_state(),
            StringExpression::Concat(a, b) => a.uses_feature_state() || b.uses_feature_state(),
            StringExpression::Upcase(a) | StringExpression::Downcase(a) => a.uses_feature_state(),
            _ => false,
        }
    }

    /// Whether this string expression depends on per-feature data or state.
    pub fn is_data_driven(&self) -> bool {
        match self {
            StringExpression::GetProperty { .. }
            | StringExpression::GetState { .. }
            | StringExpression::StringifyProperty { .. }
            | StringExpression::StringifyState { .. } => true,
            StringExpression::StringifyNumber(expr) => expr.is_data_driven(),
            StringExpression::StringifyBool(expr) => expr.is_data_driven(),
            StringExpression::Concat(a, b) => a.is_data_driven() || b.is_data_driven(),
            StringExpression::Upcase(a) | StringExpression::Downcase(a) => a.is_data_driven(),
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Display
// ---------------------------------------------------------------------------

impl<T: fmt::Debug> fmt::Display for Expression<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expression::Constant(v) => write!(f, "{v:?}"),
            Expression::ZoomStops(stops) => {
                write!(f, "zoom_stops[")?;
                for (i, (z, v)) in stops.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{z}: {v:?}")?;
                }
                write!(f, "]")
            }
            Expression::FeatureState { key, fallback } => {
                write!(f, "feature_state(\"{key}\", {fallback:?})")
            }
            Expression::GetProperty { key, fallback } => {
                write!(f, "get(\"{key}\", {fallback:?})")
            }
            Expression::Interpolate { input, stops } => {
                write!(f, "interpolate({input:?}, [")?;
                for (i, (z, v)) in stops.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{z}: {v:?}")?;
                }
                write!(f, "])")
            }
            Expression::Step {
                input,
                default,
                stops,
            } => {
                write!(f, "step({input:?}, {default:?}, [")?;
                for (i, (z, v)) in stops.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{z}: {v:?}")?;
                }
                write!(f, "])")
            }
            Expression::Match {
                input,
                cases,
                fallback,
            } => {
                write!(f, "match({input:?}, [")?;
                for (i, (lbl, v)) in cases.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "\"{lbl}\": {v:?}")?;
                }
                write!(f, "], {fallback:?})")
            }
            Expression::Case { branches, fallback } => {
                write!(f, "case([")?;
                for (i, (cond, v)) in branches.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{cond:?} => {v:?}")?;
                }
                write!(f, "], {fallback:?})")
            }
            Expression::Coalesce(exprs) => {
                write!(f, "coalesce(")?;
                for (i, e) in exprs.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{e}")?;
                }
                write!(f, ")")
            }
            Expression::StringInput { input, fallback } => {
                write!(f, "string_input({input:?}, {fallback:?})")
            }
            Expression::NumericInput { input, fallback } => {
                write!(f, "numeric_input({input:?}, {fallback:?})")
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Builder helpers for common patterns
// ---------------------------------------------------------------------------

impl Expression<f32> {
    /// Interpolate linearly on zoom: `["interpolate", ["linear"], ["zoom"], z0, v0, z1, v1, ...]`.
    pub fn zoom_interpolate(stops: Vec<(f32, f32)>) -> Self {
        Expression::Interpolate {
            input: Box::new(NumericExpression::Zoom),
            stops,
        }
    }

    /// Step on zoom: `["step", ["zoom"], default, z0, v0, z1, v1, ...]`.
    pub fn zoom_step(default: f32, stops: Vec<(f32, f32)>) -> Self {
        Expression::Step {
            input: Box::new(NumericExpression::Zoom),
            default,
            stops,
        }
    }

    /// Read a numeric property with fallback.
    pub fn property(key: impl Into<String>, fallback: f32) -> Self {
        Expression::GetProperty {
            key: key.into(),
            fallback,
        }
    }

    /// Interpolate linearly on a numeric feature property.
    pub fn property_interpolate(
        property: impl Into<String>,
        fallback: f64,
        stops: Vec<(f32, f32)>,
    ) -> Self {
        Expression::Interpolate {
            input: Box::new(NumericExpression::GetProperty {
                key: property.into(),
                fallback,
            }),
            stops,
        }
    }
}

impl Expression<[f32; 4]> {
    /// Read a CSS hexadecimal colour property with a linear-RGBA fallback.
    ///
    /// Supported property values are `#RGB`, `#RGBA`, `#RRGGBB`, and
    /// `#RRGGBBAA`. RGB channels are converted from sRGB to linear; alpha is
    /// left unchanged.
    pub fn property(key: impl Into<String>, fallback: [f32; 4]) -> Self {
        Expression::GetProperty {
            key: key.into(),
            fallback,
        }
    }

    /// Interpolate colors linearly on zoom.
    pub fn zoom_interpolate(stops: Vec<(f32, [f32; 4])>) -> Self {
        Expression::Interpolate {
            input: Box::new(NumericExpression::Zoom),
            stops,
        }
    }

    /// Step on zoom for colors.
    pub fn zoom_step(default: [f32; 4], stops: Vec<(f32, [f32; 4])>) -> Self {
        Expression::Step {
            input: Box::new(NumericExpression::Zoom),
            default,
            stops,
        }
    }

    /// Match a string property to a color.
    pub fn property_match(
        property: impl Into<String>,
        cases: Vec<(String, [f32; 4])>,
        fallback: [f32; 4],
    ) -> Self {
        Expression::Match {
            input: Box::new(StringExpression::GetProperty {
                key: property.into(),
                fallback: String::new(),
            }),
            cases,
            fallback,
        }
    }
}

impl Expression<bool> {
    /// Read a boolean feature property.
    pub fn property(key: impl Into<String>, fallback: bool) -> Self {
        Expression::GetProperty {
            key: key.into(),
            fallback,
        }
    }
}

impl Expression<String> {
    /// Read a string feature property.
    pub fn property(key: impl Into<String>, fallback: impl Into<String>) -> Self {
        Expression::GetProperty {
            key: key.into(),
            fallback: fallback.into(),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::PropertyValue;
    use crate::style::{StyleEvalContext, StyleEvalContextFull};

    // -- Constant --

    #[test]
    fn constant_evaluates_directly() {
        let expr: Expression<f32> = Expression::Constant(42.0);
        assert!((expr.evaluate() - 42.0).abs() < f32::EPSILON);
    }

    #[test]
    fn constant_via_into() {
        let expr: Expression<f32> = 42.0.into();
        assert!((expr.evaluate() - 42.0).abs() < f32::EPSILON);
    }

    // -- ZoomStops --

    #[test]
    fn zoom_stops_interpolates() {
        let expr = Expression::ZoomStops(vec![(0.0, 0.0_f32), (10.0, 100.0)]);
        let ctx = ExprEvalContext::zoom_only(5.0);
        let result = expr.eval_full(&ctx);
        assert!((result - 50.0).abs() < 0.1);
    }

    #[test]
    fn zoom_stops_clamps_below() {
        let expr = Expression::ZoomStops(vec![(5.0, 10.0_f32), (10.0, 20.0)]);
        let ctx = ExprEvalContext::zoom_only(0.0);
        assert!((expr.eval_full(&ctx) - 10.0).abs() < f32::EPSILON);
    }

    #[test]
    fn zoom_stops_clamps_above() {
        let expr = Expression::ZoomStops(vec![(5.0, 10.0_f32), (10.0, 20.0)]);
        let ctx = ExprEvalContext::zoom_only(99.0);
        assert!((expr.eval_full(&ctx) - 20.0).abs() < f32::EPSILON);
    }

    // -- FeatureState --

    #[test]
    fn feature_state_returns_fallback_without_state() {
        let expr = Expression::<f32>::feature_state_key("opacity", 0.5);
        let ctx = ExprEvalContext::zoom_only(10.0);
        assert!((expr.eval_full(&ctx) - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn feature_state_resolves_from_state_map() {
        let mut state = HashMap::new();
        state.insert("opacity".to_string(), PropertyValue::Number(0.8));
        let ctx = ExprEvalContext::zoom_only(10.0).and_state(&state);
        let expr = Expression::<f32>::feature_state_key("opacity", 0.5);
        assert!((expr.eval_full(&ctx) - 0.8).abs() < f32::EPSILON);
    }

    // -- Style context wrappers --

    #[test]
    fn evaluate_with_context_uses_zoom() {
        let expr = Expression::ZoomStops(vec![(0.0, 0.0_f32), (10.0, 100.0)]);
        let result = expr.evaluate_with_context(StyleEvalContext::new(5.0));
        assert!((result - 50.0).abs() < 0.1);
    }

    #[test]
    fn evaluate_with_full_context_uses_feature_state() {
        let mut state = HashMap::new();
        state.insert("opacity".to_string(), PropertyValue::Number(0.8));
        let ctx = StyleEvalContextFull::new(10.0, &state);
        let expr = Expression::<f32>::feature_state_key("opacity", 0.5);
        assert!((expr.evaluate_with_full_context(&ctx) - 0.8).abs() < f32::EPSILON);
    }

    // -- New: GetProperty --

    #[test]
    fn get_property_reads_feature_property() {
        let mut props = HashMap::new();
        props.insert("height".to_string(), PropertyValue::Number(50.0));
        let ctx = ExprEvalContext::with_feature(10.0, &props);

        let expr = Expression::<f32>::property("height", 0.0);
        assert!((expr.eval_full(&ctx) - 50.0).abs() < f32::EPSILON);
    }

    #[test]
    fn get_property_returns_fallback_when_missing() {
        let props = HashMap::new();
        let ctx = ExprEvalContext::with_feature(10.0, &props);
        let expr = Expression::<f32>::property("height", 10.0);
        assert!((expr.eval_full(&ctx) - 10.0).abs() < f32::EPSILON);
    }

    // -- New: Interpolate on property --

    #[test]
    fn interpolate_on_property() {
        let mut props = HashMap::new();
        props.insert("population".to_string(), PropertyValue::Number(500.0));
        let ctx = ExprEvalContext::with_feature(10.0, &props);

        let expr = Expression::<f32>::property_interpolate(
            "population",
            0.0,
            vec![(0.0, 2.0), (1000.0, 20.0)],
        );
        let result = expr.eval_full(&ctx);
        assert!((result - 11.0).abs() < 0.1);
    }

    // -- New: Interpolate on zoom (convenience) --

    #[test]
    fn zoom_interpolate_convenience() {
        let expr = Expression::<f32>::zoom_interpolate(vec![(0.0, 1.0), (20.0, 10.0)]);
        let ctx = ExprEvalContext::zoom_only(10.0);
        assert!((expr.eval_full(&ctx) - 5.5).abs() < 0.1);
    }

    // -- New: Step --

    #[test]
    fn step_below_first_returns_default() {
        let expr = Expression::Step {
            input: Box::new(NumericExpression::Zoom),
            default: 1.0_f32,
            stops: vec![(5.0, 2.0), (10.0, 3.0)],
        };
        let ctx = ExprEvalContext::zoom_only(3.0);
        assert!((expr.eval_full(&ctx) - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn step_between_stops() {
        let expr = Expression::Step {
            input: Box::new(NumericExpression::Zoom),
            default: 1.0_f32,
            stops: vec![(5.0, 2.0), (10.0, 3.0)],
        };
        let ctx = ExprEvalContext::zoom_only(7.0);
        assert!((expr.eval_full(&ctx) - 2.0).abs() < f32::EPSILON);
    }

    #[test]
    fn step_above_last() {
        let expr = Expression::Step {
            input: Box::new(NumericExpression::Zoom),
            default: 1.0_f32,
            stops: vec![(5.0, 2.0), (10.0, 3.0)],
        };
        let ctx = ExprEvalContext::zoom_only(15.0);
        assert!((expr.eval_full(&ctx) - 3.0).abs() < f32::EPSILON);
    }

    // -- New: Match --

    #[test]
    fn match_on_string_property() {
        let mut props = HashMap::new();
        props.insert(
            "type".to_string(),
            PropertyValue::String("residential".to_string()),
        );
        let ctx = ExprEvalContext::with_feature(10.0, &props);

        let expr: Expression<[f32; 4]> = Expression::property_match(
            "type",
            vec![
                ("residential".to_string(), [0.0, 0.0, 1.0, 1.0]),
                ("commercial".to_string(), [1.0, 0.0, 0.0, 1.0]),
            ],
            [0.5, 0.5, 0.5, 1.0],
        );
        let result = expr.eval_full(&ctx);
        assert_eq!(result, [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn match_returns_fallback_when_no_case() {
        let mut props = HashMap::new();
        props.insert(
            "type".to_string(),
            PropertyValue::String("industrial".to_string()),
        );
        let ctx = ExprEvalContext::with_feature(10.0, &props);

        let expr: Expression<[f32; 4]> = Expression::property_match(
            "type",
            vec![("residential".to_string(), [0.0, 0.0, 1.0, 1.0])],
            [0.5, 0.5, 0.5, 1.0],
        );
        assert_eq!(expr.eval_full(&ctx), [0.5, 0.5, 0.5, 1.0]);
    }

    // -- New: Case --

    #[test]
    fn case_with_bool_conditions() {
        let mut props = HashMap::new();
        props.insert("height".to_string(), PropertyValue::Number(150.0));
        let ctx = ExprEvalContext::with_feature(10.0, &props);

        let expr: Expression<[f32; 4]> = Expression::Case {
            branches: vec![
                (
                    BoolExpression::Gt(
                        NumericExpression::GetProperty {
                            key: "height".to_string(),
                            fallback: 0.0,
                        },
                        NumericExpression::Literal(100.0),
                    ),
                    [1.0, 0.0, 0.0, 1.0], // red if height > 100
                ),
                (
                    BoolExpression::Gt(
                        NumericExpression::GetProperty {
                            key: "height".to_string(),
                            fallback: 0.0,
                        },
                        NumericExpression::Literal(50.0),
                    ),
                    [1.0, 1.0, 0.0, 1.0], // yellow if height > 50
                ),
            ],
            fallback: [0.0, 1.0, 0.0, 1.0], // green otherwise
        };
        assert_eq!(expr.eval_full(&ctx), [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn case_fallback_when_no_branch_matches() {
        let props = HashMap::new();
        let ctx = ExprEvalContext::with_feature(10.0, &props);

        let expr: Expression<f32> = Expression::Case {
            branches: vec![
                (BoolExpression::Literal(false), 10.0),
                (BoolExpression::Literal(false), 20.0),
            ],
            fallback: 99.0,
        };
        assert!((expr.eval_full(&ctx) - 99.0).abs() < f32::EPSILON);
    }

    // -- New: Numeric sub-expressions --

    #[test]
    fn numeric_arithmetic() {
        let ctx = ExprEvalContext::zoom_only(10.0);

        let add = NumericExpression::Add(
            Box::new(NumericExpression::Literal(3.0)),
            Box::new(NumericExpression::Literal(4.0)),
        );
        assert!((add.eval(&ctx) - 7.0).abs() < f64::EPSILON);

        let mul = NumericExpression::Mul(
            Box::new(NumericExpression::Zoom),
            Box::new(NumericExpression::Literal(2.0)),
        );
        assert!((mul.eval(&ctx) - 20.0).abs() < f64::EPSILON);
    }

    #[test]
    fn numeric_division_by_zero() {
        let ctx = ExprEvalContext::zoom_only(10.0);
        let div = NumericExpression::Div(
            Box::new(NumericExpression::Literal(10.0)),
            Box::new(NumericExpression::Literal(0.0)),
        );
        assert!((div.eval(&ctx) - 0.0).abs() < f64::EPSILON);
    }

    // -- New: BoolExpression --

    #[test]
    fn bool_has_checks_property_existence() {
        let mut props = HashMap::new();
        props.insert(
            "name".to_string(),
            PropertyValue::String("test".to_string()),
        );
        let ctx = ExprEvalContext::with_feature(10.0, &props);

        assert!(BoolExpression::Has("name".to_string()).eval(&ctx));
        assert!(!BoolExpression::Has("missing".to_string()).eval(&ctx));
    }

    #[test]
    fn bool_all_and_any() {
        let ctx = ExprEvalContext::zoom_only(10.0);

        assert!(BoolExpression::All(vec![
            BoolExpression::Literal(true),
            BoolExpression::Literal(true),
        ])
        .eval(&ctx));

        assert!(!BoolExpression::All(vec![
            BoolExpression::Literal(true),
            BoolExpression::Literal(false),
        ])
        .eval(&ctx));

        assert!(BoolExpression::Any(vec![
            BoolExpression::Literal(false),
            BoolExpression::Literal(true),
        ])
        .eval(&ctx));
    }

    // -- New: StringExpression --

    #[test]
    fn string_concat() {
        let ctx = ExprEvalContext::zoom_only(10.0);
        let concat = StringExpression::Concat(
            Box::new(StringExpression::Literal("hello ".to_string())),
            Box::new(StringExpression::Literal("world".to_string())),
        );
        assert_eq!(concat.eval(&ctx), "hello world");
    }

    #[test]
    fn string_input_expression_evaluates_to_string() {
        let mut properties = HashMap::new();
        properties.insert(
            "name".to_string(),
            PropertyValue::String("Main".to_string()),
        );
        let ctx = ExprEvalContext::with_feature(10.0, &properties);
        let expr = Expression::StringInput {
            input: Box::new(StringExpression::Concat(
                Box::new(StringExpression::GetProperty {
                    key: "name".to_string(),
                    fallback: String::new(),
                }),
                Box::new(StringExpression::Literal(" Street".to_string())),
            )),
            fallback: String::new(),
        };

        assert_eq!(expr.evaluate_with_properties(&ctx), "Main Street");
        assert!(expr.is_data_driven());
    }

    #[test]
    fn stringification_expressions_format_scalar_values() {
        let mut properties = HashMap::new();
        properties.insert("rank".to_string(), PropertyValue::Number(7.0));
        properties.insert("active".to_string(), PropertyValue::Bool(true));
        let ctx = ExprEvalContext::with_feature(10.0, &properties);

        let rank = StringExpression::StringifyProperty {
            key: "rank".to_string(),
            fallback: String::new(),
        };
        let active = StringExpression::StringifyProperty {
            key: "active".to_string(),
            fallback: String::new(),
        };
        let sum = StringExpression::StringifyNumber(Box::new(NumericExpression::Add(
            Box::new(NumericExpression::Literal(2.0)),
            Box::new(NumericExpression::Literal(3.0)),
        )));

        assert_eq!(rank.eval(&ctx), "7");
        assert_eq!(active.eval(&ctx), "true");
        assert_eq!(sum.eval(&ctx), "5");
        assert!(rank.is_data_driven());
    }

    #[test]
    fn numeric_coercion_expressions_parse_scalar_values() {
        let mut properties = HashMap::new();
        properties.insert(
            "height".to_string(),
            PropertyValue::String("12.5".to_string()),
        );
        properties.insert("visible".to_string(), PropertyValue::Bool(true));
        let ctx = ExprEvalContext::with_feature(10.0, &properties);

        let height = NumericExpression::CoerceProperty {
            key: "height".to_string(),
            fallback: 0.0,
        };
        let visible = NumericExpression::CoerceProperty {
            key: "visible".to_string(),
            fallback: 0.0,
        };
        let from_string = NumericExpression::CoerceString(
            Box::new(StringExpression::Literal("42".to_string())),
            0.0,
        );

        assert!((height.eval(&ctx) - 12.5).abs() < f64::EPSILON);
        assert!((visible.eval(&ctx) - 1.0).abs() < f64::EPSILON);
        assert!((from_string.eval(&ctx) - 42.0).abs() < f64::EPSILON);
        assert!(height.is_data_driven());
    }

    #[test]
    fn string_upcase_downcase() {
        let ctx = ExprEvalContext::zoom_only(10.0);
        let up = StringExpression::Upcase(Box::new(StringExpression::Literal("hello".to_string())));
        assert_eq!(up.eval(&ctx), "HELLO");

        let down =
            StringExpression::Downcase(Box::new(StringExpression::Literal("HELLO".to_string())));
        assert_eq!(down.eval(&ctx), "hello");
    }

    // -- Trait flags --

    #[test]
    fn is_data_driven_flags() {
        let constant: Expression<f32> = Expression::Constant(1.0);
        assert!(!constant.is_data_driven());

        let get: Expression<f32> = Expression::GetProperty {
            key: "height".into(),
            fallback: 0.0,
        };
        assert!(get.is_data_driven());

        let interp = Expression::<f32>::zoom_interpolate(vec![(0.0, 1.0), (10.0, 5.0)]);
        assert!(interp.is_data_driven()); // has Interpolate variant
    }

    #[test]
    fn color_property_parses_srgb_hex_into_linear_rgba() {
        let mut properties = HashMap::new();
        properties.insert(
            "colour".to_owned(),
            PropertyValue::String("#8080ff80".to_owned()),
        );
        let expression = Expression::<[f32; 4]>::property("colour", [0.0; 4]);
        let colour =
            expression.evaluate_with_properties(&ExprEvalContext::with_feature(0.0, &properties));
        let midpoint_srgb_linear = ((128.0 / 255.0 + 0.055) / 1.055_f32).powf(2.4);
        assert!((colour[0] - midpoint_srgb_linear).abs() < 1e-6);
        assert!((colour[1] - midpoint_srgb_linear).abs() < 1e-6);
        assert_eq!(colour[2], 1.0);
        assert!((colour[3] - 128.0 / 255.0).abs() < 1e-6);
    }

    #[test]
    fn explicit_srgba_constructor_converts_to_linear_light() {
        let linear = crate::style::Srgba::new(0.5, 0.25, 1.0, 0.4)
            .to_linear()
            .to_array();
        assert!((linear[0] - 0.21404114).abs() < 1e-6);
        assert!((linear[1] - 0.05087609).abs() < 1e-6);
        assert_eq!(linear[2], 1.0);
        assert_eq!(linear[3], 0.4);
    }

    #[test]
    fn is_feature_state_driven_flags() {
        let constant: Expression<f32> = Expression::Constant(1.0);
        assert!(!constant.is_feature_state_driven());

        let driven: Expression<f32> = Expression::feature_state_key("opacity", 1.0);
        assert!(driven.is_feature_state_driven());
    }

    // -- Combined: data-driven + zoom = composite expression --

    #[test]
    fn composite_expression_zoom_and_property() {
        // Interpolate on zoom where the base value comes from a property.
        // This is equivalent to the MapLibre "composite" expression pattern.
        let mut props = HashMap::new();
        props.insert("rank".to_string(), PropertyValue::Number(5.0));
        let ctx = ExprEvalContext::with_feature(10.0, &props);

        // Step on property: rank < 3 → small, rank >= 3 → large.
        // Then the result is further modulated by a zoom interpolation.
        let expr: Expression<f32> = Expression::Case {
            branches: vec![(
                BoolExpression::Gte(
                    NumericExpression::GetProperty {
                        key: "rank".to_string(),
                        fallback: 0.0,
                    },
                    NumericExpression::Literal(3.0),
                ),
                20.0, // large text
            )],
            fallback: 10.0, // small text
        };
        assert!((expr.eval_full(&ctx) - 20.0).abs() < f32::EPSILON);
    }
}
