//! Request fields that may be missing **or `null`**.
//!
//! `#[serde(default)]` only covers a missing field. Java clients built on
//! Jackson, such as the awesome-localstack backend, also send unset fields as
//! an explicit `null` (`"stream": null`), which serde rejects for a `bool` or a
//! `Vec`. Spring treats both the same, so these helpers do too. Use them with
//! `#[serde(default, deserialize_with = "...")]`: `default` handles the missing
//! field, the function handles `null`.

use serde::{Deserialize, Deserializer};

/// `null` becomes `T::default()`: `false`, `""`, an empty `Vec`.
///
/// # Errors
///
/// Fails like `T` itself for any other value of the wrong type.
pub fn or_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// `null` becomes `true`, for `stream`, which Ollama turns on unless told not to.
///
/// # Errors
///
/// Fails for a value that is neither a boolean nor `null`.
pub fn or_true<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<bool>::deserialize(deserializer)?.unwrap_or(true))
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    #[derive(Debug, Deserialize, PartialEq)]
    struct Request {
        #[serde(default, deserialize_with = "super::or_default")]
        tools: Vec<String>,
        #[serde(default = "yes", deserialize_with = "super::or_true")]
        stream: bool,
    }

    fn yes() -> bool {
        true
    }

    fn parse(json: &str) -> Result<Request, serde_json::Error> {
        serde_json::from_str(json)
    }

    #[test]
    fn treats_null_like_a_missing_field() {
        let expected = Request {
            tools: vec![],
            stream: true,
        };

        assert_eq!(parse("{}").unwrap(), expected);
        assert_eq!(
            parse(r#"{"tools": null, "stream": null}"#).unwrap(),
            expected
        );
    }

    #[test]
    fn keeps_real_values_and_still_rejects_wrong_types() {
        assert_eq!(
            parse(r#"{"tools": ["a"], "stream": false}"#).unwrap(),
            Request {
                tools: vec!["a".into()],
                stream: false,
            }
        );
        assert!(parse(r#"{"stream": "no"}"#).is_err());
    }

    #[derive(Debug, Deserialize, PartialEq)]
    struct Text {
        #[serde(default, deserialize_with = "super::or_default")]
        name: String,
    }

    #[test]
    fn turns_a_null_string_into_an_empty_one() {
        let parsed: Text = serde_json::from_str(r#"{"name": null}"#).unwrap();

        assert_eq!(parsed.name, "");
        assert!(serde_json::from_str::<Text>(r#"{"name": 1}"#).is_err());
    }

    #[test]
    fn rejects_numbers_for_stream() {
        assert!(parse(r#"{"stream": 1}"#).is_err());
        assert!(parse(r#"{"tools": "a"}"#).is_err());
    }
}
