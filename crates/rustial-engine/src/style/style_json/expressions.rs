//! MapLibre expression and filter JSON parsing.

use super::*;

// ---------------------------------------------------------------------------
// MapLibre expression JSON parsing
// ---------------------------------------------------------------------------
//
// MapLibre expressions are JSON arrays where the first element is a string
// operator name. This parser converts them into the typed `Expression<T>`
// AST. For example:
//
//   ["get", "height"]          → Expression::GetProperty { key: "height", fallback }
//   ["interpolate", ["linear"], ["zoom"], 0, 1, 20, 10]
//                              → Expression::Interpolate { input: Zoom, stops }
//   ["match", ["get", "type"], "residential", "#00f", "commercial", "#f00", "#888"]
//                              → Expression::Match { input, cases, fallback }
//   ["step", ["zoom"], 1, 5, 2, 10, 3]
//                              → Expression::Step { input: Zoom, default, stops }
//   ["case", cond1, val1, ..., fallback]
//                              → Expression::Case { branches, fallback }

/// Check whether a JSON array looks like a MapLibre expression (starts with a string operator).
pub(super) fn is_expression_array(arr: &[Value]) -> bool {
    arr.first()
        .and_then(Value::as_str)
        .map(|op| {
            matches!(
                op,
                "get"
                    | "has"
                    | "!"
                    | "all"
                    | "any"
                    | "none"
                    | "=="
                    | "!="
                    | ">"
                    | ">="
                    | "<"
                    | "<="
                    | "+"
                    | "-"
                    | "*"
                    | "/"
                    | "%"
                    | "^"
                    | "abs"
                    | "ln"
                    | "sqrt"
                    | "min"
                    | "max"
                    | "interpolate"
                    | "step"
                    | "match"
                    | "case"
                    | "coalesce"
                    | "zoom"
                    | "pitch"
                    | "concat"
                    | "upcase"
                    | "downcase"
                    | "feature-state"
                    | "to-number"
                    | "to-string"
                    | "to-boolean"
                    | "in"
                    | "!in"
                    | "literal"
            )
        })
        .unwrap_or(false)
}

/// Parse a MapLibre expression array into an `Expression<f32>`.
pub(super) fn parse_expression_f32(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<f32>, StyleSpecError> {
    let op = arr[0].as_str().unwrap_or("");
    match op {
        "literal" if arr.len() == 2 => {
            let v = arr[1]
                .as_f64()
                .ok_or_else(|| expr_err(id, field, "literal number"))? as f32;
            Ok(Expression::Constant(v))
        }
        "get" if arr.len() == 2 => {
            let key = arr[1]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "get property key"))?;
            Ok(Expression::GetProperty {
                key: key.to_owned(),
                fallback: 0.0,
            })
        }
        "feature-state" if arr.len() == 2 => {
            let key = arr[1]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "feature-state key"))?;
            Ok(Expression::FeatureState {
                key: key.to_owned(),
                fallback: 0.0,
            })
        }
        "interpolate" => parse_interpolate_f32(id, field, arr),
        "step" => parse_step_f32(id, field, arr),
        "case" => parse_case_f32(id, field, arr),
        "zoom" | "pitch" | "to-number" | "+" | "-" | "*" | "/" | "%" | "^" | "abs" | "ln"
        | "sqrt" | "min" | "max" => Ok(Expression::NumericInput {
            input: Box::new(parse_numeric_input(id, field, &Value::Array(arr.to_vec()))?),
            fallback: 0.0,
        }),
        "coalesce" => {
            let exprs: Result<Vec<_>, _> = arr[1..]
                .iter()
                .map(|v| match v {
                    Value::Number(n) => Ok(Expression::Constant(n.as_f64().unwrap_or(0.0) as f32)),
                    Value::Array(a) if is_expression_array(a) => parse_expression_f32(id, field, a),
                    _ => Err(expr_err(id, field, "coalesce sub-expression")),
                })
                .collect();
            Ok(Expression::Coalesce(exprs?))
        }
        _ => Err(expr_err(
            id,
            field,
            &format!("f32 expression (unsupported operator `{op}`)"),
        )),
    }
}

/// Parse a MapLibre expression array into an `Expression<[f32; 4]>` (color).
pub(super) fn parse_expression_color(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<[f32; 4]>, StyleSpecError> {
    let op = arr[0].as_str().unwrap_or("");
    match op {
        "literal" if arr.len() == 2 => {
            if let Some(a) = arr[1].as_array() {
                let c = parse_color_array(id, field, a)?;
                Ok(Expression::Constant(c))
            } else {
                Err(expr_err(id, field, "literal color array"))
            }
        }
        "interpolate" => parse_interpolate_color(id, field, arr),
        "step" => parse_step_color(id, field, arr),
        "match" => parse_match_color(id, field, arr),
        "case" => parse_case_color(id, field, arr),
        _ => Err(expr_err(
            id,
            field,
            &format!("color expression (unsupported operator `{op}`)"),
        )),
    }
}

/// Parse a MapLibre expression array into an `Expression<String>`.
pub(super) fn parse_expression_string(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<String>, StyleSpecError> {
    let op = arr[0].as_str().unwrap_or("");
    match op {
        "literal" if arr.len() == 2 => {
            let s = arr[1]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "literal string"))?;
            Ok(Expression::Constant(s.to_owned()))
        }
        "get" if arr.len() == 2 => {
            let key = arr[1]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "get property key"))?;
            Ok(Expression::GetProperty {
                key: key.to_owned(),
                fallback: String::new(),
            })
        }
        "feature-state" if arr.len() == 2 => {
            let key = arr[1]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "feature-state key"))?;
            Ok(Expression::FeatureState {
                key: key.to_owned(),
                fallback: String::new(),
            })
        }
        "concat" | "upcase" | "downcase" | "to-string" => {
            let input = parse_string_input(id, field, &Value::Array(arr.to_vec()))?;
            Ok(Expression::StringInput {
                input: Box::new(input),
                fallback: String::new(),
            })
        }
        _ => Err(expr_err(
            id,
            field,
            &format!("string expression (unsupported operator `{op}`)"),
        )),
    }
}

/// Parse a MapLibre expression array into an `Expression<bool>`.
pub(super) fn parse_expression_bool(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<bool>, StyleSpecError> {
    let op = arr[0].as_str().unwrap_or("");
    match op {
        "literal" if arr.len() == 2 => {
            let b = arr[1]
                .as_bool()
                .ok_or_else(|| expr_err(id, field, "literal boolean"))?;
            Ok(Expression::Constant(b))
        }
        "get" if arr.len() == 2 => {
            let key = arr[1]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "get property key"))?;
            Ok(Expression::GetProperty {
                key: key.to_owned(),
                fallback: false,
            })
        }
        "feature-state" if arr.len() == 2 => {
            let key = arr[1]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "feature-state key"))?;
            Ok(Expression::FeatureState {
                key: key.to_owned(),
                fallback: false,
            })
        }
        "has" if arr.len() == 2 => {
            let key = arr[1]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "has property key"))?;
            Ok(Expression::Case {
                branches: vec![(BoolExpression::Has(key.to_owned()), true)],
                fallback: false,
            })
        }
        _ => Err(expr_err(
            id,
            field,
            &format!("boolean expression (unsupported operator `{op}`)"),
        )),
    }
}

// ---------------------------------------------------------------------------
// Expression sub-parsers
// ---------------------------------------------------------------------------

/// Parse a numeric sub-expression (used as input to interpolate/step).
fn parse_numeric_input(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<NumericExpression, StyleSpecError> {
    match value {
        Value::Number(n) => Ok(NumericExpression::Literal(n.as_f64().unwrap_or(0.0))),
        Value::Array(arr) if !arr.is_empty() => {
            let op = arr[0].as_str().unwrap_or("");
            match op {
                "zoom" => Ok(NumericExpression::Zoom),
                "pitch" => Ok(NumericExpression::Pitch),
                "get" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "get key"))?;
                    Ok(NumericExpression::GetProperty {
                        key: key.to_owned(),
                        fallback: 0.0,
                    })
                }
                "feature-state" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "feature-state key"))?;
                    Ok(NumericExpression::GetState {
                        key: key.to_owned(),
                        fallback: 0.0,
                    })
                }
                "to-number" if arr.len() == 2 => parse_to_number_input(id, field, &arr[1]),
                "+" if arr.len() == 3 => Ok(NumericExpression::Add(
                    Box::new(parse_numeric_input(id, field, &arr[1])?),
                    Box::new(parse_numeric_input(id, field, &arr[2])?),
                )),
                "-" if arr.len() == 3 => Ok(NumericExpression::Sub(
                    Box::new(parse_numeric_input(id, field, &arr[1])?),
                    Box::new(parse_numeric_input(id, field, &arr[2])?),
                )),
                "*" if arr.len() == 3 => Ok(NumericExpression::Mul(
                    Box::new(parse_numeric_input(id, field, &arr[1])?),
                    Box::new(parse_numeric_input(id, field, &arr[2])?),
                )),
                "/" if arr.len() == 3 => Ok(NumericExpression::Div(
                    Box::new(parse_numeric_input(id, field, &arr[1])?),
                    Box::new(parse_numeric_input(id, field, &arr[2])?),
                )),
                "%" if arr.len() == 3 => Ok(NumericExpression::Mod(
                    Box::new(parse_numeric_input(id, field, &arr[1])?),
                    Box::new(parse_numeric_input(id, field, &arr[2])?),
                )),
                "^" if arr.len() == 3 => Ok(NumericExpression::Pow(
                    Box::new(parse_numeric_input(id, field, &arr[1])?),
                    Box::new(parse_numeric_input(id, field, &arr[2])?),
                )),
                "abs" if arr.len() == 2 => Ok(NumericExpression::Abs(Box::new(
                    parse_numeric_input(id, field, &arr[1])?,
                ))),
                "ln" if arr.len() == 2 => Ok(NumericExpression::Ln(Box::new(parse_numeric_input(
                    id, field, &arr[1],
                )?))),
                "sqrt" if arr.len() == 2 => Ok(NumericExpression::Sqrt(Box::new(
                    parse_numeric_input(id, field, &arr[1])?,
                ))),
                "min" if arr.len() == 3 => Ok(NumericExpression::Min(
                    Box::new(parse_numeric_input(id, field, &arr[1])?),
                    Box::new(parse_numeric_input(id, field, &arr[2])?),
                )),
                "max" if arr.len() == 3 => Ok(NumericExpression::Max(
                    Box::new(parse_numeric_input(id, field, &arr[1])?),
                    Box::new(parse_numeric_input(id, field, &arr[2])?),
                )),
                _ => Err(expr_err(
                    id,
                    field,
                    &format!("numeric input (unsupported `{op}`)"),
                )),
            }
        }
        _ => Err(expr_err(id, field, "numeric input")),
    }
}

fn parse_to_number_input(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<NumericExpression, StyleSpecError> {
    match value {
        Value::Number(n) => Ok(NumericExpression::Literal(n.as_f64().unwrap_or(0.0))),
        Value::String(s) => Ok(NumericExpression::Literal(
            s.trim()
                .parse::<f64>()
                .map_err(|_| expr_err(id, field, "to-number string"))?,
        )),
        Value::Bool(b) => Ok(NumericExpression::Literal(if *b { 1.0 } else { 0.0 })),
        Value::Array(arr) if !arr.is_empty() => {
            let op = arr[0].as_str().unwrap_or("");
            match op {
                "get" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "to-number get key"))?;
                    Ok(NumericExpression::CoerceProperty {
                        key: key.to_owned(),
                        fallback: 0.0,
                    })
                }
                "feature-state" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "to-number feature-state key"))?;
                    Ok(NumericExpression::CoerceState {
                        key: key.to_owned(),
                        fallback: 0.0,
                    })
                }
                _ => parse_numeric_input(id, field, value)
                    .or_else(|_| {
                        parse_string_input(id, field, value)
                            .map(|expr| NumericExpression::CoerceString(Box::new(expr), 0.0))
                    })
                    .or_else(|_| {
                        parse_bool_condition(id, field, value)
                            .map(|expr| NumericExpression::CoerceBool(Box::new(expr)))
                    }),
            }
        }
        _ => Err(expr_err(id, field, "to-number input")),
    }
}

/// Parse a string sub-expression input (used as input to match).
fn parse_string_input(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<StringExpression, StyleSpecError> {
    match value {
        Value::String(s) => Ok(StringExpression::Literal(s.clone())),
        Value::Number(n) => Ok(StringExpression::Literal(n.to_string())),
        Value::Bool(b) => Ok(StringExpression::Literal(b.to_string())),
        Value::Null => Ok(StringExpression::Literal("null".to_string())),
        Value::Array(arr) if !arr.is_empty() => {
            let op = arr[0].as_str().unwrap_or("");
            match op {
                "literal" if arr.len() == 2 => parse_string_literal(id, field, &arr[1]),
                "get" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "get key"))?;
                    Ok(StringExpression::GetProperty {
                        key: key.to_owned(),
                        fallback: String::new(),
                    })
                }
                "feature-state" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "feature-state key"))?;
                    Ok(StringExpression::GetState {
                        key: key.to_owned(),
                        fallback: String::new(),
                    })
                }
                "upcase" if arr.len() == 2 => Ok(StringExpression::Upcase(Box::new(
                    parse_string_input(id, field, &arr[1])?,
                ))),
                "downcase" if arr.len() == 2 => Ok(StringExpression::Downcase(Box::new(
                    parse_string_input(id, field, &arr[1])?,
                ))),
                "to-string" if arr.len() == 2 => parse_to_string_input(id, field, &arr[1]),
                "concat" if arr.len() >= 2 => {
                    let mut parts = arr[1..]
                        .iter()
                        .map(|value| parse_string_input(id, field, value));
                    let Some(first) = parts.next() else {
                        return Ok(StringExpression::Literal(String::new()));
                    };
                    parts.try_fold(first?, |left, right| {
                        Ok(StringExpression::Concat(Box::new(left), Box::new(right?)))
                    })
                }
                _ => Err(expr_err(
                    id,
                    field,
                    &format!("string input (unsupported `{op}`)"),
                )),
            }
        }
        _ => Err(expr_err(id, field, "string input")),
    }
}

fn parse_string_literal(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<StringExpression, StyleSpecError> {
    match value {
        Value::String(s) => Ok(StringExpression::Literal(s.clone())),
        Value::Number(n) => Ok(StringExpression::Literal(n.to_string())),
        Value::Bool(b) => Ok(StringExpression::Literal(b.to_string())),
        Value::Null => Ok(StringExpression::Literal("null".to_string())),
        _ => Err(expr_err(id, field, "literal string scalar")),
    }
}

fn parse_to_string_input(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<StringExpression, StyleSpecError> {
    match value {
        Value::String(_) | Value::Number(_) | Value::Bool(_) | Value::Null => {
            parse_string_literal(id, field, value)
        }
        Value::Array(arr) if !arr.is_empty() => {
            let op = arr[0].as_str().unwrap_or("");
            match op {
                "get" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "to-string get key"))?;
                    Ok(StringExpression::StringifyProperty {
                        key: key.to_owned(),
                        fallback: String::new(),
                    })
                }
                "feature-state" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "to-string feature-state key"))?;
                    Ok(StringExpression::StringifyState {
                        key: key.to_owned(),
                        fallback: String::new(),
                    })
                }
                _ => parse_numeric_input(id, field, value)
                    .map(|expr| StringExpression::StringifyNumber(Box::new(expr)))
                    .or_else(|_| {
                        parse_bool_condition(id, field, value)
                            .map(|expr| StringExpression::StringifyBool(Box::new(expr)))
                    })
                    .or_else(|_| parse_string_input(id, field, value)),
            }
        }
        _ => Err(expr_err(id, field, "to-string input")),
    }
}

/// Parse a boolean condition expression.
fn parse_bool_condition(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<BoolExpression, StyleSpecError> {
    match value {
        Value::Bool(b) => Ok(BoolExpression::Literal(*b)),
        Value::Array(arr) if !arr.is_empty() => {
            let op = arr[0].as_str().unwrap_or("");
            match op {
                "has" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "has key"))?;
                    Ok(BoolExpression::Has(key.to_owned()))
                }
                "get" if arr.len() == 2 => {
                    let key = arr[1]
                        .as_str()
                        .ok_or_else(|| expr_err(id, field, "get key"))?;
                    Ok(BoolExpression::GetProperty {
                        key: key.to_owned(),
                        fallback: false,
                    })
                }
                "!" if arr.len() == 2 => Ok(BoolExpression::Not(Box::new(parse_bool_condition(
                    id, field, &arr[1],
                )?))),
                "all" => {
                    let exprs: Result<Vec<_>, _> = arr[1..]
                        .iter()
                        .map(|v| parse_bool_condition(id, field, v))
                        .collect();
                    Ok(BoolExpression::All(exprs?))
                }
                "any" => {
                    let exprs: Result<Vec<_>, _> = arr[1..]
                        .iter()
                        .map(|v| parse_bool_condition(id, field, v))
                        .collect();
                    Ok(BoolExpression::Any(exprs?))
                }
                "==" if arr.len() == 3 => {
                    // Try numeric comparison first, then string.
                    if let (Ok(a), Ok(b)) = (
                        parse_numeric_input(id, field, &arr[1]),
                        parse_numeric_input(id, field, &arr[2]),
                    ) {
                        Ok(BoolExpression::Eq(a, b))
                    } else if let (Ok(a), Ok(b)) = (
                        parse_string_input(id, field, &arr[1]),
                        parse_string_input(id, field, &arr[2]),
                    ) {
                        Ok(BoolExpression::StrEq(a, b))
                    } else {
                        Err(expr_err(id, field, "== operands"))
                    }
                }
                "!=" if arr.len() == 3 => {
                    let a = parse_numeric_input(id, field, &arr[1])?;
                    let b = parse_numeric_input(id, field, &arr[2])?;
                    Ok(BoolExpression::Neq(a, b))
                }
                ">" if arr.len() == 3 => {
                    let a = parse_numeric_input(id, field, &arr[1])?;
                    let b = parse_numeric_input(id, field, &arr[2])?;
                    Ok(BoolExpression::Gt(a, b))
                }
                ">=" if arr.len() == 3 => {
                    let a = parse_numeric_input(id, field, &arr[1])?;
                    let b = parse_numeric_input(id, field, &arr[2])?;
                    Ok(BoolExpression::Gte(a, b))
                }
                "<" if arr.len() == 3 => {
                    let a = parse_numeric_input(id, field, &arr[1])?;
                    let b = parse_numeric_input(id, field, &arr[2])?;
                    Ok(BoolExpression::Lt(a, b))
                }
                "<=" if arr.len() == 3 => {
                    let a = parse_numeric_input(id, field, &arr[1])?;
                    let b = parse_numeric_input(id, field, &arr[2])?;
                    Ok(BoolExpression::Lte(a, b))
                }
                _ => Err(expr_err(
                    id,
                    field,
                    &format!("boolean condition (unsupported `{op}`)"),
                )),
            }
        }
        _ => Err(expr_err(id, field, "boolean condition")),
    }
}

pub(super) fn parse_style_filter(
    id: &str,
    value: &Value,
) -> Result<BoolExpression, StyleSpecError> {
    parse_style_filter_inner(id, "filter", value)
}

fn parse_style_filter_inner(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<BoolExpression, StyleSpecError> {
    match value {
        Value::Bool(value) => Ok(BoolExpression::Literal(*value)),
        Value::Array(arr) if !arr.is_empty() => {
            let op = arr[0].as_str().unwrap_or("");
            match op {
                "none" => Ok(BoolExpression::Not(Box::new(BoolExpression::Any(
                    parse_filter_children(id, field, &arr[1..])?,
                )))),
                "all" => Ok(BoolExpression::All(parse_filter_children(
                    id,
                    field,
                    &arr[1..],
                )?)),
                "any" => Ok(BoolExpression::Any(parse_filter_children(
                    id,
                    field,
                    &arr[1..],
                )?)),
                "!" if arr.len() == 2 => Ok(BoolExpression::Not(Box::new(
                    parse_style_filter_inner(id, field, &arr[1])?,
                ))),
                "has" if arr.len() == 2 => Ok(BoolExpression::Has(filter_key(id, field, &arr[1])?)),
                "!has" if arr.len() == 2 => Ok(BoolExpression::Not(Box::new(BoolExpression::Has(
                    filter_key(id, field, &arr[1])?,
                )))),
                "==" if arr.len() == 3 => parse_filter_equality(id, field, &arr[1], &arr[2], false),
                "!=" if arr.len() == 3 => parse_filter_equality(id, field, &arr[1], &arr[2], true),
                ">" | ">=" | "<" | "<=" if arr.len() == 3 => {
                    let left = parse_filter_numeric_operand(id, field, &arr[1], true)?;
                    let right = parse_filter_numeric_operand(id, field, &arr[2], false)?;
                    match op {
                        ">" => Ok(BoolExpression::Gt(left, right)),
                        ">=" => Ok(BoolExpression::Gte(left, right)),
                        "<" => Ok(BoolExpression::Lt(left, right)),
                        _ => Ok(BoolExpression::Lte(left, right)),
                    }
                }
                "in" if arr.len() >= 3 => parse_filter_in(id, field, &arr[1], &arr[2..], false),
                "!in" if arr.len() >= 3 => parse_filter_in(id, field, &arr[1], &arr[2..], true),
                _ => parse_bool_condition(id, field, value),
            }
        }
        _ => Err(expr_err(id, field, "style filter")),
    }
}

fn parse_filter_children(
    id: &str,
    field: &'static str,
    values: &[Value],
) -> Result<Vec<BoolExpression>, StyleSpecError> {
    values
        .iter()
        .map(|value| parse_style_filter_inner(id, field, value))
        .collect()
}

fn filter_key(id: &str, field: &'static str, value: &Value) -> Result<String, StyleSpecError> {
    value
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| expr_err(id, field, "filter property key"))
}

fn parse_filter_equality(
    id: &str,
    field: &'static str,
    left: &Value,
    right: &Value,
    negate: bool,
) -> Result<BoolExpression, StyleSpecError> {
    let expr = if let (Ok(a), Ok(b)) = (
        parse_filter_numeric_operand(id, field, left, true),
        parse_filter_numeric_operand(id, field, right, false),
    ) {
        BoolExpression::Eq(a, b)
    } else {
        BoolExpression::StrEq(
            parse_filter_string_operand(id, field, left, true)?,
            parse_filter_string_operand(id, field, right, false)?,
        )
    };
    if negate {
        Ok(BoolExpression::Not(Box::new(expr)))
    } else {
        Ok(expr)
    }
}

fn parse_filter_in(
    id: &str,
    field: &'static str,
    input: &Value,
    candidates: &[Value],
    negate: bool,
) -> Result<BoolExpression, StyleSpecError> {
    let input = parse_filter_string_operand(id, field, input, true)?;
    let comparisons: Result<Vec<_>, _> = candidates
        .iter()
        .map(|candidate| {
            Ok::<BoolExpression, StyleSpecError>(BoolExpression::StrEq(
                input.clone(),
                parse_filter_string_operand(id, field, candidate, false)?,
            ))
        })
        .collect();
    let expr = BoolExpression::Any(comparisons?);
    if negate {
        Ok(BoolExpression::Not(Box::new(expr)))
    } else {
        Ok(expr)
    }
}

fn parse_filter_numeric_operand(
    id: &str,
    field: &'static str,
    value: &Value,
    string_is_property_name: bool,
) -> Result<NumericExpression, StyleSpecError> {
    if string_is_property_name {
        if let Some(key) = value.as_str() {
            return Ok(NumericExpression::CoerceProperty {
                key: key.to_owned(),
                fallback: f64::NAN,
            });
        }
    }
    parse_to_number_input(id, field, value)
}

fn parse_filter_string_operand(
    id: &str,
    field: &'static str,
    value: &Value,
    string_is_property_name: bool,
) -> Result<StringExpression, StyleSpecError> {
    if string_is_property_name {
        if let Some(key) = value.as_str() {
            return Ok(StringExpression::StringifyProperty {
                key: key.to_owned(),
                fallback: String::new(),
            });
        }
    }
    parse_to_string_input(id, field, value)
}

// ---------------------------------------------------------------------------
// Interpolate / Step / Match / Case parsers (f32)
// ---------------------------------------------------------------------------

/// Parse `["interpolate", ["linear"], input, z0, v0, z1, v1, ...]` for f32.
fn parse_interpolate_f32(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<f32>, StyleSpecError> {
    // arr[0] = "interpolate", arr[1] = interpolation type, arr[2] = input, arr[3..] = stop pairs
    if arr.len() < 5 || !(arr.len() - 3).is_multiple_of(2) {
        return Err(expr_err(id, field, "interpolate with even stop pairs"));
    }
    let input = parse_numeric_input(id, field, &arr[2])?;
    let mut stops = Vec::with_capacity((arr.len() - 3) / 2);
    for chunk in arr[3..].chunks(2) {
        let z = chunk[0]
            .as_f64()
            .ok_or_else(|| expr_err(id, field, "interpolate stop zoom"))? as f32;
        let v = chunk[1]
            .as_f64()
            .ok_or_else(|| expr_err(id, field, "interpolate stop value"))? as f32;
        stops.push((z, v));
    }
    Ok(Expression::Interpolate {
        input: Box::new(input),
        stops,
    })
}

/// Parse `["step", input, default, z0, v0, z1, v1, ...]` for f32.
fn parse_step_f32(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<f32>, StyleSpecError> {
    if arr.len() < 3 {
        return Err(expr_err(id, field, "step expression"));
    }
    let input = parse_numeric_input(id, field, &arr[1])?;
    let default = arr[2]
        .as_f64()
        .ok_or_else(|| expr_err(id, field, "step default"))? as f32;
    let mut stops = Vec::new();
    for chunk in arr[3..].chunks(2) {
        if chunk.len() == 2 {
            let z = chunk[0]
                .as_f64()
                .ok_or_else(|| expr_err(id, field, "step threshold"))? as f32;
            let v = chunk[1]
                .as_f64()
                .ok_or_else(|| expr_err(id, field, "step value"))? as f32;
            stops.push((z, v));
        }
    }
    Ok(Expression::Step {
        input: Box::new(input),
        default,
        stops,
    })
}

/// Parse `["case", cond1, val1, ..., fallback]` for f32.
fn parse_case_f32(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<f32>, StyleSpecError> {
    // arr = ["case", cond1, val1, ..., condN, valN, fallback]
    // After "case": (arr.len()-1) interior elements = pairs + 1 fallback → must be odd, i.e. (arr.len()-1) is odd.
    if arr.len() < 4 || (arr.len() - 1).is_multiple_of(2) {
        return Err(expr_err(id, field, "case expression"));
    }
    // Last element is fallback, preceding pairs are (condition, value).
    let fallback = arr[arr.len() - 1]
        .as_f64()
        .ok_or_else(|| expr_err(id, field, "case fallback"))? as f32;
    let mut branches = Vec::new();
    for chunk in arr[1..arr.len() - 1].chunks(2) {
        let cond = parse_bool_condition(id, field, &chunk[0])?;
        let val = chunk[1]
            .as_f64()
            .ok_or_else(|| expr_err(id, field, "case value"))? as f32;
        branches.push((cond, val));
    }
    Ok(Expression::Case { branches, fallback })
}

// ---------------------------------------------------------------------------
// Interpolate / Step / Match / Case parsers (color)
// ---------------------------------------------------------------------------

/// Parse `["interpolate", ["linear"], input, z0, c0, z1, c1, ...]` for colors.
fn parse_interpolate_color(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<[f32; 4]>, StyleSpecError> {
    if arr.len() < 5 || !(arr.len() - 3).is_multiple_of(2) {
        return Err(expr_err(id, field, "interpolate with even stop pairs"));
    }
    let input = parse_numeric_input(id, field, &arr[2])?;
    let mut stops = Vec::with_capacity((arr.len() - 3) / 2);
    for chunk in arr[3..].chunks(2) {
        let z = chunk[0]
            .as_f64()
            .ok_or_else(|| expr_err(id, field, "interpolate stop zoom"))? as f32;
        let c = parse_json_color(id, field, &chunk[1])?;
        stops.push((z, c));
    }
    Ok(Expression::Interpolate {
        input: Box::new(input),
        stops,
    })
}

/// Parse `["step", input, default_color, z0, c0, z1, c1, ...]` for colors.
fn parse_step_color(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<[f32; 4]>, StyleSpecError> {
    if arr.len() < 3 {
        return Err(expr_err(id, field, "step expression"));
    }
    let input = parse_numeric_input(id, field, &arr[1])?;
    let default = parse_json_color(id, field, &arr[2])?;
    let mut stops = Vec::new();
    for chunk in arr[3..].chunks(2) {
        if chunk.len() == 2 {
            let z = chunk[0]
                .as_f64()
                .ok_or_else(|| expr_err(id, field, "step threshold"))? as f32;
            let c = parse_json_color(id, field, &chunk[1])?;
            stops.push((z, c));
        }
    }
    Ok(Expression::Step {
        input: Box::new(input),
        default,
        stops,
    })
}

/// Parse `["match", input, label1, color1, ..., fallback_color]`.
fn parse_match_color(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<[f32; 4]>, StyleSpecError> {
    if arr.len() < 4 {
        return Err(expr_err(id, field, "match expression"));
    }
    let input = parse_string_input(id, field, &arr[1])?;
    let fallback = parse_json_color(id, field, &arr[arr.len() - 1])?;
    let mut cases = Vec::new();
    // arr[2..last-1] are label/value pairs.
    let pairs = &arr[2..arr.len() - 1];
    for chunk in pairs.chunks(2) {
        if chunk.len() == 2 {
            let label = chunk[0]
                .as_str()
                .ok_or_else(|| expr_err(id, field, "match label"))?;
            let color = parse_json_color(id, field, &chunk[1])?;
            cases.push((label.to_owned(), color));
        }
    }
    Ok(Expression::Match {
        input: Box::new(input),
        cases,
        fallback,
    })
}

/// Parse `["case", cond1, color1, ..., fallback_color]`.
fn parse_case_color(
    id: &str,
    field: &'static str,
    arr: &[Value],
) -> Result<Expression<[f32; 4]>, StyleSpecError> {
    // arr = ["case", cond1, val1, ..., condN, valN, fallback] → need at least 4 elements
    if arr.len() < 4 || (arr.len() - 1).is_multiple_of(2) {
        return Err(expr_err(id, field, "case expression"));
    }
    let fallback = parse_json_color(id, field, &arr[arr.len() - 1])?;
    let mut branches = Vec::new();
    for chunk in arr[1..arr.len() - 1].chunks(2) {
        if chunk.len() == 2 {
            let cond = parse_bool_condition(id, field, &chunk[0])?;
            let color = parse_json_color(id, field, &chunk[1])?;
            branches.push((cond, color));
        }
    }
    Ok(Expression::Case { branches, fallback })
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Parse a color from a JSON value (string or array).
fn parse_json_color(
    id: &str,
    field: &'static str,
    value: &Value,
) -> Result<[f32; 4], StyleSpecError> {
    match value {
        Value::String(s) => parse_color_string(id, field, s),
        Value::Array(a) => parse_color_array(id, field, a),
        _ => Err(expr_err(id, field, "color value")),
    }
}

/// Build a standardised expression parse error.
fn expr_err(id: &str, field: &'static str, expected: &str) -> StyleSpecError {
    StyleSpecError::InvalidField {
        id: id.to_owned(),
        field,
        expected: Box::leak(format!("expression: {expected}").into_boxed_str()),
    }
}
