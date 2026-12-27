//! JSON value helpers: constants, zoom stops, colors, and symbol enums.

use super::*;

pub(super) fn paint_color(
    map: &Map<String, Value>,
    key: &'static str,
) -> Result<Option<Expression<[f32; 4]>>, StyleSpecError> {
    map.get(key)
        .map(|value| color_value_from_json(key, key, value))
        .transpose()
}

pub(super) fn paint_f32(
    map: &Map<String, Value>,
    key: &'static str,
) -> Result<Option<Expression<f32>>, StyleSpecError> {
    map.get(key)
        .map(|value| f32_value_from_json(key, key, value))
        .transpose()
}

pub(super) fn string_value(
    value: Option<&Value>,
) -> Result<Option<Expression<String>>, StyleSpecError> {
    value
        .map(|value| string_value_from_json("symbol", "text-field", value))
        .transpose()
}

pub(super) fn bool_value(
    value: Option<&Value>,
) -> Result<Option<Expression<bool>>, StyleSpecError> {
    value
        .map(|value| bool_value_from_json("symbol", "allow-overlap", value))
        .transpose()
}

pub(super) fn first_string_from_array(
    value: Option<&Value>,
) -> Result<Option<Expression<String>>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(array) = value.as_array() else {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-font",
            expected: "string or string array",
        });
    };
    let Some(first) = array.first() else {
        return Ok(None);
    };
    Ok(Some(string_value_from_json("symbol", "text-font", first)?))
}

pub(super) fn vec2_value(value: Option<&Value>) -> Result<Option<[f32; 2]>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(array) = value.as_array() else {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-offset",
            expected: "two-element numeric array",
        });
    };
    if array.len() != 2 {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-offset",
            expected: "two-element numeric array",
        });
    }
    Ok(Some([
        array[0]
            .as_f64()
            .ok_or_else(|| StyleSpecError::InvalidField {
                id: "symbol".into(),
                field: "text-offset",
                expected: "two-element numeric array",
            })? as f32,
        array[1]
            .as_f64()
            .ok_or_else(|| StyleSpecError::InvalidField {
                id: "symbol".into(),
                field: "text-offset",
                expected: "two-element numeric array",
            })? as f32,
    ]))
}

pub(super) fn symbol_anchor_array(
    value: Option<&Value>,
) -> Result<Option<Vec<SymbolAnchor>>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(array) = value.as_array() else {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-variable-anchor",
            expected: "string array",
        });
    };
    let mut anchors = Vec::with_capacity(array.len());
    for value in array {
        let Some(text) = value.as_str() else {
            return Err(StyleSpecError::InvalidField {
                id: "symbol".into(),
                field: "text-variable-anchor",
                expected: "string array",
            });
        };
        anchors.push(parse_symbol_anchor(text)?);
    }
    Ok(Some(anchors))
}

#[allow(clippy::type_complexity)]
pub(super) fn symbol_anchor_offset_array(
    value: Option<&Value>,
) -> Result<Option<Vec<(SymbolAnchor, [f32; 2])>>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(array) = value.as_array() else {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-variable-anchor-offset",
            expected: "alternating anchor / [x, y] array",
        });
    };
    if array.len() % 2 != 0 {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-variable-anchor-offset",
            expected: "alternating anchor / [x, y] array",
        });
    }

    let mut parsed = Vec::with_capacity(array.len() / 2);
    for pair in array.chunks_exact(2) {
        let anchor_text = pair[0]
            .as_str()
            .ok_or_else(|| StyleSpecError::InvalidField {
                id: "symbol".into(),
                field: "text-variable-anchor-offset",
                expected: "anchor string in alternating anchor / [x, y] array",
            })?;
        let anchor = parse_symbol_anchor(anchor_text)?;
        let offset = parse_vec2_array(
            "symbol",
            "text-variable-anchor-offset",
            pair[1]
                .as_array()
                .ok_or_else(|| StyleSpecError::InvalidField {
                    id: "symbol".into(),
                    field: "text-variable-anchor-offset",
                    expected: "[x, y] offset array in alternating anchor / [x, y] array",
                })?,
        )?;
        parsed.push((anchor, offset));
    }

    Ok(Some(parsed))
}

pub(super) fn symbol_writing_mode(
    value: Option<&Value>,
) -> Result<Option<SymbolWritingMode>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(text) = value.as_str() else {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-writing-mode",
            expected: "string value",
        });
    };
    Ok(Some(parse_symbol_writing_mode(text)?))
}

pub(super) fn symbol_placement(
    value: Option<&Value>,
) -> Result<Option<SymbolPlacement>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(text) = value.as_str() else {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "symbol-placement",
            expected: "string value",
        });
    };
    Ok(Some(parse_symbol_placement(text)?))
}

pub(super) fn symbol_anchor(value: Option<&Value>) -> Result<Option<SymbolAnchor>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(text) = value.as_str() else {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-anchor",
            expected: "string value",
        });
    };
    Ok(Some(parse_symbol_anchor(text)?))
}

pub(super) fn symbol_text_justify(
    value: Option<&Value>,
) -> Result<Option<Expression<SymbolTextJustify>>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    Ok(Some(match value {
        Value::String(text) => Expression::Constant(parse_symbol_text_justify(text)?),
        Value::Object(object) => {
            parse_zoom_stops("symbol", "text-justify", object, |id, field, value| {
                let text = value.as_str().ok_or_else(|| StyleSpecError::InvalidField {
                    id: id.to_owned(),
                    field,
                    expected: "string value",
                })?;
                parse_symbol_text_justify(text)
            })?
        }

        _ => {
            return Err(StyleSpecError::InvalidField {
                id: "symbol".into(),
                field: "text-justify",
                expected: "string value or `{ stops: ... }`",
            })
        }
    }))
}

pub(super) fn symbol_icon_text_fit(
    value: Option<&Value>,
) -> Result<Option<Expression<SymbolIconTextFit>>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    Ok(Some(match value {
        Value::String(text) => Expression::Constant(parse_symbol_icon_text_fit(text)?),
        Value::Object(object) => {
            parse_zoom_stops("symbol", "icon-text-fit", object, |id, field, value| {
                let text = value.as_str().ok_or_else(|| StyleSpecError::InvalidField {
                    id: id.to_owned(),
                    field,
                    expected: "string value",
                })?;
                parse_symbol_icon_text_fit(text)
            })?
        }
        _ => {
            return Err(StyleSpecError::InvalidField {
                id: "symbol".into(),
                field: "icon-text-fit",
                expected: "string value or `{ stops: ... }`",
            })
        }
    }))
}

pub(super) fn symbol_text_transform(
    value: Option<&Value>,
) -> Result<Option<Expression<SymbolTextTransform>>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    Ok(Some(match value {
        Value::String(text) => Expression::Constant(parse_symbol_text_transform(text)?),
        Value::Object(object) => {
            parse_zoom_stops("symbol", "text-transform", object, |id, field, value| {
                let text = value.as_str().ok_or_else(|| StyleSpecError::InvalidField {
                    id: id.to_owned(),
                    field,
                    expected: "string value",
                })?;
                parse_symbol_text_transform(text)
            })?
        }
        _ => {
            return Err(StyleSpecError::InvalidField {
                id: "symbol".into(),
                field: "text-transform",
                expected: "string value or `{ stops: ... }`",
            })
        }
    }))
}

fn parse_symbol_anchor(text: &str) -> Result<SymbolAnchor, StyleSpecError> {
    match text {
        "center" => Ok(SymbolAnchor::Center),
        "top" => Ok(SymbolAnchor::Top),
        "bottom" => Ok(SymbolAnchor::Bottom),
        "left" => Ok(SymbolAnchor::Left),
        "right" => Ok(SymbolAnchor::Right),
        "top-left" => Ok(SymbolAnchor::TopLeft),
        "top-right" => Ok(SymbolAnchor::TopRight),
        "bottom-left" => Ok(SymbolAnchor::BottomLeft),
        "bottom-right" => Ok(SymbolAnchor::BottomRight),
        _ => Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-variable-anchor",
            expected: "known symbol-anchor string",
        }),
    }
}

fn parse_symbol_icon_text_fit(text: &str) -> Result<SymbolIconTextFit, StyleSpecError> {
    match text {
        "none" => Ok(SymbolIconTextFit::None),
        "width" => Ok(SymbolIconTextFit::Width),
        "height" => Ok(SymbolIconTextFit::Height),
        "both" => Ok(SymbolIconTextFit::Both),
        _ => Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "icon-text-fit",
            expected: "`none`, `width`, `height`, or `both`",
        }),
    }
}

fn parse_symbol_text_transform(text: &str) -> Result<SymbolTextTransform, StyleSpecError> {
    match text {
        "none" => Ok(SymbolTextTransform::None),
        "uppercase" => Ok(SymbolTextTransform::Uppercase),
        "lowercase" => Ok(SymbolTextTransform::Lowercase),
        _ => Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-transform",
            expected: "`none`, `uppercase`, or `lowercase`",
        }),
    }
}

fn parse_symbol_text_justify(text: &str) -> Result<SymbolTextJustify, StyleSpecError> {
    match text {
        "auto" => Ok(SymbolTextJustify::Auto),
        "left" => Ok(SymbolTextJustify::Left),
        "center" => Ok(SymbolTextJustify::Center),
        "right" => Ok(SymbolTextJustify::Right),
        _ => Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-justify",
            expected: "`auto`, `left`, `center`, or `right`",
        }),
    }
}

fn parse_symbol_placement(text: &str) -> Result<SymbolPlacement, StyleSpecError> {
    match text {
        "point" => Ok(SymbolPlacement::Point),
        "line" => Ok(SymbolPlacement::Line),
        _ => Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "symbol-placement",
            expected: "`point` or `line`",
        }),
    }
}

fn parse_symbol_writing_mode(text: &str) -> Result<SymbolWritingMode, StyleSpecError> {
    match text {
        "horizontal" => Ok(SymbolWritingMode::Horizontal),
        "vertical" => Ok(SymbolWritingMode::Vertical),
        _ => Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field: "text-writing-mode",
            expected: "`horizontal` or `vertical`",
        }),
    }
}

fn bool_value_from_json(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<Expression<bool>, StyleSpecError> {
    match value {
        Value::Bool(value) => Ok(Expression::Constant(*value)),
        Value::Object(object) => parse_zoom_stops(id, field, object, parse_bool_constant),
        Value::Array(arr) if is_expression_array(arr) => parse_expression_bool(id, field, arr),
        _ => Err(StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "boolean value, `{ stops: ... }`, or expression array",
        }),
    }
}

pub(super) fn f32_value_from_json(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<Expression<f32>, StyleSpecError> {
    match value {
        Value::Number(number) => {
            Ok(Expression::Constant(
                number
                    .as_f64()
                    .ok_or_else(|| StyleSpecError::InvalidField {
                        id: id.to_owned(),
                        field,
                        expected: "numeric value",
                    })? as f32,
            ))
        }
        Value::Object(object) => parse_zoom_stops(id, field, object, parse_f32_constant),
        Value::Array(arr) if is_expression_array(arr) => parse_expression_f32(id, field, arr),
        _ => Err(StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "numeric value, `{ stops: ... }`, or expression array",
        }),
    }
}

pub(super) fn string_value_from_json(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<Expression<String>, StyleSpecError> {
    match value {
        Value::String(text) => Ok(Expression::Constant(text.clone())),
        Value::Object(object) => parse_zoom_stops(id, field, object, parse_string_constant),
        Value::Array(arr) if is_expression_array(arr) => parse_expression_string(id, field, arr),
        _ => Err(StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "string value, `{ stops: ... }`, or expression array",
        }),
    }
}

fn color_value_from_json(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<Expression<[f32; 4]>, StyleSpecError> {
    match value {
        Value::String(text) => Ok(Expression::Constant(parse_color_string(id, field, text)?)),
        Value::Array(array) if is_expression_array(array) => {
            parse_expression_color(id, field, array)
        }
        Value::Array(array) => Ok(Expression::Constant(parse_color_array(id, field, array)?)),
        Value::Object(object) => {
            parse_zoom_stops(id, field, object, |id, field, value| match value {
                Value::String(text) => parse_color_string(id, field, text),
                Value::Array(array) => parse_color_array(id, field, array),
                _ => Err(StyleSpecError::InvalidField {
                    id: id.to_owned(),
                    field,
                    expected: "color string or RGBA array",
                }),
            })
        }
        _ => Err(StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "color string, RGBA array, or `{ stops: ... }`",
        }),
    }
}

fn parse_zoom_stops<T>(
    id: &str,
    field: &'static str,
    object: &Map<String, Value>,
    parse_value: impl Fn(&str, &'static str, &Value) -> Result<T, StyleSpecError>,
) -> Result<Expression<T>, StyleSpecError> {
    let Some(stops) = object.get("stops").and_then(Value::as_array) else {
        return Err(StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "object with `stops` array",
        });
    };

    let mut parsed = Vec::with_capacity(stops.len());
    for stop in stops {
        let pair = stop
            .as_array()
            .ok_or_else(|| StyleSpecError::InvalidField {
                id: id.to_owned(),
                field,
                expected: "stop tuple `[zoom, value]`",
            })?;
        if pair.len() != 2 {
            return Err(StyleSpecError::InvalidField {
                id: id.to_owned(),
                field,
                expected: "stop tuple `[zoom, value]`",
            });
        }
        let zoom = pair[0]
            .as_f64()
            .ok_or_else(|| StyleSpecError::InvalidField {
                id: id.to_owned(),
                field,
                expected: "numeric stop zoom",
            })? as f32;
        let value = parse_value(id, field, &pair[1])?;
        parsed.push((zoom, value));
    }
    Ok(Expression::ZoomStops(parsed))
}

fn parse_f32_constant(id: &str, field: &'static str, value: &Value) -> Result<f32, StyleSpecError> {
    value
        .as_f64()
        .map(|v| v as f32)
        .ok_or_else(|| StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "numeric value",
        })
}

fn parse_string_constant(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<String, StyleSpecError> {
    value
        .as_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "string value",
        })
}

fn parse_bool_constant(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<bool, StyleSpecError> {
    value.as_bool().ok_or_else(|| StyleSpecError::InvalidField {
        id: id.to_owned(),
        field,
        expected: "boolean value",
    })
}

pub(super) fn vec4_value(
    value: Option<&Value>,
    field: &'static str,
) -> Result<Option<[f32; 4]>, StyleSpecError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let arr = value
        .as_array()
        .ok_or_else(|| StyleSpecError::InvalidField {
            id: "symbol".into(),
            field,
            expected: "array of 4 numbers",
        })?;
    if arr.len() != 4 {
        return Err(StyleSpecError::InvalidField {
            id: "symbol".into(),
            field,
            expected: "array of 4 numbers",
        });
    }
    let mut out = [0.0f32; 4];
    for (i, v) in arr.iter().enumerate() {
        out[i] = v.as_f64().ok_or_else(|| StyleSpecError::InvalidField {
            id: "symbol".into(),
            field,
            expected: "numeric array element",
        })? as f32;
    }
    Ok(Some(out))
}

fn parse_vec2_array(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<[f32; 2], StyleSpecError> {
    if arr.len() != 2 {
        return Err(StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "[x, y] array of 2 numbers",
        });
    }
    let x = arr[0]
        .as_f64()
        .ok_or_else(|| StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "numeric value in [x, y] array",
        })? as f32;
    let y = arr[1]
        .as_f64()
        .ok_or_else(|| StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "numeric value in [x, y] array",
        })? as f32;
    Ok([x, y])
}

pub(super) fn parse_color_array(
    id: &str,
    field: &'static str,
    array: &[Value],
) -> Result<[f32; 4], StyleSpecError> {
    if !(array.len() == 3 || array.len() == 4) {
        return Err(StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "RGB or RGBA array",
        });
    }
    let mut rgba = [0.0, 0.0, 0.0, 1.0];
    for (i, value) in array.iter().enumerate() {
        rgba[i] = value.as_f64().ok_or_else(|| StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "numeric RGB/RGBA components",
        })? as f32;
    }
    Ok(rgba)
}

pub(super) fn parse_color_string(
    id: &str,
    field: &'static str,
    text: &str,
) -> Result<[f32; 4], StyleSpecError> {
    let hex = text
        .strip_prefix('#')
        .ok_or_else(|| StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "hex color string like `#RRGGBB` or `#RRGGBBAA`",
        })?;

    let rgba = match hex.len() {
        3 => {
            let r = u8::from_str_radix(&hex[0..1].repeat(2), 16).ok();
            let g = u8::from_str_radix(&hex[1..2].repeat(2), 16).ok();
            let b = u8::from_str_radix(&hex[2..3].repeat(2), 16).ok();
            [r, g, b, Some(255)]
        }
        4 => {
            let r = u8::from_str_radix(&hex[0..1].repeat(2), 16).ok();
            let g = u8::from_str_radix(&hex[1..2].repeat(2), 16).ok();
            let b = u8::from_str_radix(&hex[2..3].repeat(2), 16).ok();
            let a = u8::from_str_radix(&hex[3..4].repeat(2), 16).ok();
            [r, g, b, a]
        }
        6 => {
            let r = u8::from_str_radix(&hex[0..2], 16).ok();
            let g = u8::from_str_radix(&hex[2..4], 16).ok();
            let b = u8::from_str_radix(&hex[4..6], 16).ok();
            [r, g, b, Some(255)]
        }
        8 => {
            let r = u8::from_str_radix(&hex[0..2], 16).ok();
            let g = u8::from_str_radix(&hex[2..4], 16).ok();
            let b = u8::from_str_radix(&hex[4..6], 16).ok();
            let a = u8::from_str_radix(&hex[6..8], 16).ok();
            [r, g, b, a]
        }
        _ => [None, None, None, None],
    };

    match rgba {
        [Some(r), Some(g), Some(b), Some(a)] => Ok([
            r as f32 / 255.0,
            g as f32 / 255.0,
            b as f32 / 255.0,
            a as f32 / 255.0,
        ]),
        _ => Err(StyleSpecError::InvalidField {
            id: id.to_owned(),
            field,
            expected: "hex color string like `#RRGGBB` or `#RRGGBBAA`",
        }),
    }
}
