//! Style property values and interpolation traits.

use crate::geometry::PropertyValue;
use crate::symbols::{SymbolIconTextFit, SymbolTextJustify, SymbolTextTransform};

/// Linear-light RGBA colour used by Rustial vector paints.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearRgba([f32; 4]);

impl LinearRgba {
    /// Create a colour from linear-light RGBA components in `0..=1`.
    pub const fn new(red: f32, green: f32, blue: f32, alpha: f32) -> Self {
        Self([red, green, blue, alpha])
    }

    /// Construct from a linear-light RGBA array.
    pub const fn from_array(rgba: [f32; 4]) -> Self {
        Self(rgba)
    }

    /// Return the linear-light RGBA components.
    pub const fn to_array(self) -> [f32; 4] {
        self.0
    }
}

impl From<[f32; 4]> for LinearRgba {
    fn from(value: [f32; 4]) -> Self {
        Self(value)
    }
}

impl From<LinearRgba> for [f32; 4] {
    fn from(value: LinearRgba) -> Self {
        value.0
    }
}

/// Standard sRGB colour, converted explicitly before use as Rustial paint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Srgba([f32; 4]);

impl Srgba {
    /// Create a colour from sRGB RGBA components in `0..=1`.
    pub const fn new(red: f32, green: f32, blue: f32, alpha: f32) -> Self {
        Self([red, green, blue, alpha])
    }

    /// Convert sRGB channels to linear light while preserving alpha.
    pub fn to_linear(self) -> LinearRgba {
        let convert = |channel: f32| {
            if channel <= 0.04045 {
                channel / 12.92
            } else {
                ((channel + 0.055) / 1.055).powf(2.4)
            }
        };
        LinearRgba([
            convert(self.0[0]),
            convert(self.0[1]),
            convert(self.0[2]),
            self.0[3],
        ])
    }
}

impl From<Srgba> for LinearRgba {
    fn from(value: Srgba) -> Self {
        value.to_linear()
    }
}

/// Public style-property value alias.
///
/// [`StyleValue<T>`] is the renderer-facing name for [`Expression<T>`](crate::Expression),
/// the typed expression engine. It supports `StyleValue::Constant(...)`,
/// `StyleValue::ZoomStops(...)`, `StyleValue::FeatureState { .. }`, and
/// the richer expression variants (`GetProperty`, `Interpolate`, `Step`,
/// `Match`, `Case`, etc.) for data-driven styling.
///
pub type StyleValue<T> = crate::expression::Expression<T>;

/// Conversion from a [`PropertyValue`] stored in feature-state to a concrete
/// style value type.
///
/// Types that have a natural representation in `PropertyValue` (f32 from
/// Number, bool from Bool, String from String) implement this directly.
/// Types without a mapping (e.g. `[f32; 4]` colour tuples, enum variants)
/// return `None` so the fallback value is used instead.
///
/// This trait is intentionally sealed to [`StyleInterpolatable`] implementors
/// and does not need to be implemented by downstream code.
pub trait FromFeatureStateProperty: Sized {
    /// Attempt to convert a property value. Returns `None` when the
    /// `PropertyValue` variant does not map to `Self`.
    fn from_feature_state_property(prop: &PropertyValue) -> Option<Self>;
}

impl FromFeatureStateProperty for f32 {
    fn from_feature_state_property(prop: &PropertyValue) -> Option<Self> {
        prop.as_f64().map(|v| v as f32)
    }
}

impl FromFeatureStateProperty for [f32; 4] {
    /// String properties accept CSS hex colours and are converted from sRGB
    /// into Rustial's linear-RGBA paint representation.
    fn from_feature_state_property(prop: &PropertyValue) -> Option<Self> {
        let PropertyValue::String(value) = prop else {
            return None;
        };
        let value = value.strip_prefix('#')?;
        let channels = match value.len() {
            3 | 4 => {
                let mut channels = Vec::with_capacity(value.len());
                for byte in value.bytes() {
                    let nibble = (byte as char).to_digit(16)? as u8;
                    channels.push(nibble * 17);
                }
                channels
            }
            6 | 8 => {
                let mut channels = Vec::with_capacity(value.len() / 2);
                for pair in value.as_bytes().chunks_exact(2) {
                    let pair = std::str::from_utf8(pair).ok()?;
                    channels.push(u8::from_str_radix(pair, 16).ok()?);
                }
                channels
            }
            _ => return None,
        };
        let alpha = if channels.len() == 4 {
            f32::from(channels[3]) / 255.0
        } else {
            1.0
        };
        Some(
            Srgba::new(
                f32::from(channels[0]) / 255.0,
                f32::from(channels[1]) / 255.0,
                f32::from(channels[2]) / 255.0,
                alpha,
            )
            .to_linear()
            .to_array(),
        )
    }
}

impl FromFeatureStateProperty for bool {
    fn from_feature_state_property(prop: &PropertyValue) -> Option<Self> {
        prop.as_bool()
    }
}

impl FromFeatureStateProperty for String {
    fn from_feature_state_property(prop: &PropertyValue) -> Option<Self> {
        prop.as_str().map(|s| s.to_owned())
    }
}

impl FromFeatureStateProperty for SymbolTextJustify {
    fn from_feature_state_property(_prop: &PropertyValue) -> Option<Self> {
        None
    }
}

impl FromFeatureStateProperty for SymbolTextTransform {
    fn from_feature_state_property(_prop: &PropertyValue) -> Option<Self> {
        None
    }
}

impl FromFeatureStateProperty for SymbolIconTextFit {
    fn from_feature_state_property(_prop: &PropertyValue) -> Option<Self> {
        None
    }
}

/// Interpolation behaviour for style values.
///
/// Implementors must also provide [`FromFeatureStateProperty`] so that
/// feature-state-driven [`StyleValue::FeatureState`] variants can attempt
/// conversion from [`PropertyValue`] during evaluation.
pub trait StyleInterpolatable: Clone + FromFeatureStateProperty {
    /// Sample between two stop values.
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self;
}

impl StyleInterpolatable for f32 {
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        *a + (*b - *a) * t.clamp(0.0, 1.0)
    }
}

impl StyleInterpolatable for [f32; 4] {
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            a[3] + (b[3] - a[3]) * t,
        ]
    }
}

impl StyleInterpolatable for bool {
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        if t < 1.0 {
            *a
        } else {
            *b
        }
    }
}

impl StyleInterpolatable for String {
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        if t < 1.0 {
            a.clone()
        } else {
            b.clone()
        }
    }
}

impl StyleInterpolatable for SymbolTextJustify {
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        if t < 1.0 {
            *a
        } else {
            *b
        }
    }
}

impl StyleInterpolatable for SymbolTextTransform {
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        if t < 1.0 {
            *a
        } else {
            *b
        }
    }
}

impl StyleInterpolatable for SymbolIconTextFit {
    fn interpolate(a: &Self, b: &Self, t: f32) -> Self {
        if t < 1.0 {
            *a
        } else {
            *b
        }
    }
}
