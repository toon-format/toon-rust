pub mod literal;
pub mod number;
pub mod string;
pub mod validation;

pub use literal::{
    is_keyword,
    is_literal_like,
    is_numeric_like,
};
pub use number::format_canonical_number;
pub use string::{
    escape_string,
    is_valid_unquoted_key,
    needs_quoting,
    quote_string,
    unescape_string,
};

use crate::{
    constants::MAX_DEPTH,
    types::{
        JsonValue as Value,
        Number,
    },
};

/// Normalize a JSON value (converts NaN/Infinity to null, -0 to 0).
pub fn normalize(mut value: Value) -> Value {
    normalize_at(&mut value, 0);
    value
}

/// Descent is bounded by [`MAX_DEPTH`]: this runs as a whole-tree pre-pass
/// before the encoder's own depth check, so without a bound a pathological
/// value would abort the process on a stack overflow instead of being
/// rejected. A subtree past the bound is returned untouched — the encoder
/// rejects the document at [`MAX_DEPTH`], so it never reaches output.
fn normalize_at(value: &mut Value, depth: usize) {
    if depth > MAX_DEPTH {
        return;
    }

    match value {
        Value::Number(n) => match *n {
            Number::Float(f) if !f.is_finite() => *value = Value::Null,
            Number::Float(f) if f == 0.0 && f.is_sign_negative() => *n = Number::PosInt(0),
            Number::NegInt(0) => *n = Number::PosInt(0),
            _ => {}
        },
        Value::Object(obj) => {
            for child in obj.values_mut() {
                normalize_at(child, depth + 1);
            }
        }
        Value::Array(arr) => {
            for child in arr {
                normalize_at(child, depth + 1);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn test_normalize_nan() {
        let value = Value::from(json!(f64::NAN));
        let normalized = normalize(value);
        assert_eq!(normalized, Value::from(json!(null)));
    }

    #[test]
    fn test_normalize_infinity() {
        let value = Value::from(json!(f64::INFINITY));
        let normalized = normalize(value);
        assert_eq!(normalized, Value::from(json!(null)));

        let value = Value::from(json!(f64::NEG_INFINITY));
        let normalized = normalize(value);
        assert_eq!(normalized, Value::from(json!(null)));
    }

    #[test]
    fn test_normalize_negative_zero() {
        let value = Value::from(json!(-0.0));
        let normalized = normalize(value);
        assert_eq!(normalized, Value::from(json!(0)));
    }

    #[test]
    fn test_normalize_nested() {
        // Go through the native number type: json!(NaN) would already be null.
        let mut value = Value::from(json!({"a": 0, "b": {"c": 0}, "d": [1, 0, 3]}));
        value["a"] = Value::Number(Number::Float(f64::NAN));
        value["b"]["c"] = Value::Number(Number::Float(f64::INFINITY));
        value["d"][1] = Value::Number(Number::Float(-0.0));

        let normalized = normalize(value);
        assert_eq!(
            normalized,
            Value::from(json!({"a": null, "b": {"c": null}, "d": [1, 0, 3]}))
        );
    }

    #[test]
    fn test_normalize_normal_values() {
        let value = Value::from(json!({
            "name": "Alice",
            "age": 30,
            "score": std::f64::consts::PI
        }));

        let normalized = normalize(value.clone());
        assert_eq!(normalized, value);
    }
}
