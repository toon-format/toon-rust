use core::f64;
use std::collections::BTreeMap;

use serde::{
    Deserialize,
    Serialize,
};
use serde_json::{
    json,
    Value,
};
use toon_format::{
    decode_default,
    encode_default,
};

#[test]
fn test_numeric_edge_cases() {
    let numbers = json!({
        "zero": 0,
        "negative": -42,
        "large": 9999999999i64,
        "small": -9999999999i64,
        "decimal": f64::consts::PI,
        "scientific": 1.23e10,
        "tiny": 0.0000001
    });

    let encoded = encode_default(&numbers).unwrap();
    let decoded: Value = decode_default(&encoded).unwrap();

    assert_eq!(decoded["zero"], json!(0));
    assert_eq!(decoded["negative"], json!(-42));
    assert_eq!(decoded["large"], json!(9999999999i64));
    assert_eq!(decoded["small"], json!(-9999999999i64));
    assert_eq!(decoded["decimal"], json!(f64::consts::PI));
    assert_eq!(decoded["tiny"], json!(0.0000001));

    // Integer-valued floats normalize to integers on the way back in.
    assert_eq!(decoded["scientific"], json!(12300000000i64));

    // Canonical form never uses exponent notation, in either direction.
    assert!(
        encoded.contains("scientific: 12300000000"),
        "large magnitudes must not use exponent form: {encoded}"
    );
    assert!(
        encoded.contains("tiny: 0.0000001"),
        "small magnitudes must not use exponent form: {encoded}"
    );
}

#[test]
fn test_integer_precision_round_trip() {
    // Integers outside the i64 domain must keep full precision instead of
    // degrading through f64.
    let cases: Vec<(Value, &str)> = vec![
        (json!(u64::MAX), "18446744073709551615"),
        (json!(9223372036854775808u64), "9223372036854775808"),
        (json!(i64::MAX), "9223372036854775807"),
        (json!(i64::MIN), "-9223372036854775808"),
    ];

    for (value, literal) in cases {
        let encoded = encode_default(&json!({ "v": value })).unwrap();
        assert_eq!(encoded, format!("v: {literal}"), "encoding {value}");

        let decoded: Value = decode_default(&encoded).unwrap();
        assert_eq!(decoded["v"], value, "round trip of {value}");
    }
}

#[test]
fn test_integral_token_outside_integer_domain() {
    // Lossless-first (§4): an integral token past i64/u64 that no f64 spells
    // canonically stays a string instead of becoming a nearby number.
    for token in [
        "-9223372036854775809",
        "18446744073709551616",
        "100000000000000000001",
    ] {
        let decoded: Value = decode_default(&format!("v: {token}")).unwrap();
        assert_eq!(decoded["v"], json!(token), "token {token}");
    }

    // The encoder writes an integral f64 past that domain as a plain integer
    // (§2 allows no exponent below 1e21); that token decodes as the same
    // float again.
    for value in [18446744073709551616.0f64, 1e20, -1e20] {
        let encoded = encode_default(&json!({ "v": value })).unwrap();
        let decoded: Value = decode_default(&encoded).unwrap();
        assert_eq!(decoded["v"], json!(value), "round trip of {encoded}");
    }
}

#[test]
fn test_integral_f64_at_i64_boundary_keeps_its_value() {
    // 2^63 is one past i64::MAX. A saturating `as i64` conversion would encode
    // it as 9223372036854775807 — a different number, silently.
    let encoded = encode_default(&json!({ "v": 9223372036854775808.0f64 })).unwrap();
    assert_eq!(encoded, "v: 9223372036854775808");

    let decoded: Value = decode_default(&encoded).unwrap();
    assert_eq!(decoded["v"].as_f64(), Some(9223372036854775808.0));

    // -2^63 is exactly i64::MIN and must stay exact as well.
    let encoded = encode_default(&json!({ "v": -9223372036854775808.0f64 })).unwrap();
    assert_eq!(encoded, "v: -9223372036854775808");
}

#[test]
fn test_exponent_form_normalizes_within_the_integer_domain() {
    // An integer-valued exponent form decodes to the same JSON number as the
    // plain integer spelling, across the whole i64/u64 domain.
    let cases: Vec<(&str, Value)> = vec![
        ("1e19", json!(10000000000000000000u64)),
        ("9.223372036854775808e18", json!(9223372036854775808u64)),
        ("-9.223372036854775808e18", json!(i64::MIN)),
    ];

    for (token, expected) in cases {
        let decoded: Value = decode_default(&format!("k: {token}")).unwrap();
        assert_eq!(decoded["k"], expected, "token {token}");
    }

    // Outside that domain the value stays a float rather than saturating:
    // 1e20 is past 2^64 and -1e19 is past i64::MIN.
    for token in ["1e20", "-1e19"] {
        let decoded: Value = decode_default(&format!("k: {token}")).unwrap();
        assert!(
            decoded["k"].is_f64(),
            "token {token} became {}",
            decoded["k"]
        );
    }

    // A non-finite token is untouched by the normalization.
    let decoded: Value = decode_default("k: 1e999").unwrap();
    assert_eq!(decoded["k"], json!("1e999"));
}

#[test]
fn test_f32_is_written_with_the_fewest_digits() {
    assert_eq!(
        encode_default(&vec![0.1f32, 0.7, -1.1, 1e-7, 0.5, 2.0]).unwrap(),
        "[6]: 0.1,0.7,-1.1,0.0000001,0.5,2"
    );

    // Whole numbers stay exact, and an `f64` keeps all of its digits.
    assert_eq!(encode_default(&123456792f32).unwrap(), "123456792");
    assert_eq!(
        encode_default(&f64::from(0.1f32)).unwrap(),
        "0.10000000149011612"
    );

    // Non-finite values are still null.
    assert_eq!(
        encode_default(&vec![f32::NAN, f32::INFINITY]).unwrap(),
        "[2]: null,null"
    );
}

#[test]
fn test_f32_that_does_not_survive_the_short_form_keeps_its_digits() {
    // The `f64` nearest to 7.038531e-26 lies halfway between two `f32` values
    // and rounds to the other one.
    for value in [7.038531e-26f32, -7.038531e-26] {
        let encoded = encode_default(&value).unwrap();
        assert_eq!(decode_default::<f32>(&encoded).unwrap(), value);
    }
}

#[test]
fn test_f32_round_trips_in_every_serde_shape() {
    #[derive(Serialize, Deserialize, Debug, PartialEq)]
    struct Meters(f32);

    #[derive(Serialize, Deserialize, Debug, PartialEq)]
    enum Shape {
        Empty,
        Circle(f32),
        Rect(f32, f32),
        Named { width: f32 },
    }

    #[derive(Serialize, Deserialize, Debug, PartialEq)]
    struct Scores {
        plain: f32,
        optional: Option<f32>,
        newtype: Meters,
        tuple: (f32, u8),
        nested: Vec<Vec<f32>>,
        shapes: Vec<Shape>,
        map: BTreeMap<String, f32>,
    }

    let scores = Scores {
        plain: 0.1,
        optional: Some(0.2),
        newtype: Meters(0.3),
        tuple: (0.4, 5),
        nested: vec![vec![0.6, 0.7]],
        shapes: vec![
            Shape::Empty,
            Shape::Circle(0.8),
            Shape::Rect(0.9, 1.1),
            Shape::Named { width: 1.2 },
        ],
        map: BTreeMap::from([("k".to_string(), 1.3)]),
    };

    let encoded = encode_default(&scores).unwrap();
    assert_eq!(
        encoded,
        "\
plain: 0.1
optional: 0.2
newtype: 0.3
tuple[2]: 0.4,5
nested[1]:
  - [2]: 0.6,0.7
shapes[4]:
  - Empty
  - Circle: 0.8
  - Rect[2]: 0.9,1.1
  - Named:
      width: 1.2
map:
  k: 1.3"
    );
    assert_eq!(decode_default::<Scores>(&encoded).unwrap(), scores);

    // Map keys go through serde_json's own key serializer.
    #[derive(Serialize, PartialEq, Eq, PartialOrd, Ord)]
    struct Key(u8);
    assert_eq!(
        encode_default(&BTreeMap::from([(Key(1), 0.1f32)])).unwrap(),
        "\"1\": 0.1"
    );
}
