//! Parses delays written the way Spring Boot accepts them: `50ms`, `1s`, `2m`.

use std::fmt;
use std::time::Duration;

/// Why a duration could not be parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseDurationError {
    /// The text was empty or only whitespace.
    Empty,
    /// The text did not start with an unsigned whole number.
    MissingNumber,
    /// The number was followed by a unit we do not know.
    UnknownUnit(String),
    /// The value does not fit in a [`Duration`].
    TooLarge,
}

impl fmt::Display for ParseDurationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "duration is empty"),
            Self::MissingNumber => write!(f, "duration must start with a whole number, like 50ms"),
            Self::UnknownUnit(unit) => {
                write!(
                    f,
                    "unknown unit {unit:?}, expected one of ns, us, ms, s, m, h, d"
                )
            }
            Self::TooLarge => write!(f, "duration is too large"),
        }
    }
}

impl std::error::Error for ParseDurationError {}

/// Parses `"<number><unit>"`, where the unit is one of `ns`, `us`, `ms`, `s`,
/// `m`, `h` or `d` (case-insensitive). A bare number means milliseconds, as in
/// Spring Boot.
///
/// ```
/// use std::time::Duration;
/// use ollama_mock_rs::duration::parse_duration;
///
/// assert_eq!(parse_duration("50ms"), Ok(Duration::from_millis(50)));
/// assert_eq!(parse_duration("1s"), Ok(Duration::from_secs(1)));
/// ```
///
/// # Errors
///
/// Returns a [`ParseDurationError`] when the text is empty, has no leading
/// number, uses an unknown unit or overflows.
pub fn parse_duration(text: &str) -> Result<Duration, ParseDurationError> {
    let text = text.trim();
    if text.is_empty() {
        return Err(ParseDurationError::Empty);
    }
    let digits = text
        .find(|ch: char| !ch.is_ascii_digit())
        .unwrap_or(text.len());
    if digits == 0 {
        return Err(ParseDurationError::MissingNumber);
    }
    let (number, unit) = text.split_at(digits);
    // Only ASCII digits are left, so the only possible failure is overflow.
    let value: u64 = number.parse().map_err(|_| ParseDurationError::TooLarge)?;

    let seconds_in = |factor: u64| {
        value
            .checked_mul(factor)
            .map(Duration::from_secs)
            .ok_or(ParseDurationError::TooLarge)
    };
    match unit.to_ascii_lowercase().as_str() {
        "ns" => Ok(Duration::from_nanos(value)),
        "us" => Ok(Duration::from_micros(value)),
        "" | "ms" => Ok(Duration::from_millis(value)),
        "s" => Ok(Duration::from_secs(value)),
        "m" => seconds_in(60),
        "h" => seconds_in(60 * 60),
        "d" => seconds_in(24 * 60 * 60),
        _ => Err(ParseDurationError::UnknownUnit(unit.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_every_supported_unit() {
        assert_eq!(parse_duration("7ns"), Ok(Duration::from_nanos(7)));
        assert_eq!(parse_duration("7us"), Ok(Duration::from_micros(7)));
        assert_eq!(parse_duration("50ms"), Ok(Duration::from_millis(50)));
        assert_eq!(parse_duration("1s"), Ok(Duration::from_secs(1)));
        assert_eq!(parse_duration("2m"), Ok(Duration::from_secs(120)));
        assert_eq!(parse_duration("1h"), Ok(Duration::from_secs(3600)));
        assert_eq!(parse_duration("1d"), Ok(Duration::from_hours(24)));
    }

    #[test]
    fn treats_a_bare_number_as_milliseconds() {
        assert_eq!(parse_duration("250"), Ok(Duration::from_millis(250)));
    }

    #[test]
    fn accepts_zero_surrounding_whitespace_and_any_case() {
        assert_eq!(parse_duration("0ms"), Ok(Duration::ZERO));
        assert_eq!(parse_duration("  1S \n"), Ok(Duration::from_secs(1)));
    }

    #[test]
    fn rejects_empty_text() {
        assert_eq!(parse_duration(""), Err(ParseDurationError::Empty));
        assert_eq!(parse_duration("   "), Err(ParseDurationError::Empty));
    }

    #[test]
    fn rejects_text_without_a_leading_whole_number() {
        for text in ["ms", "fast", "-5ms", "+5ms"] {
            assert_eq!(
                parse_duration(text),
                Err(ParseDurationError::MissingNumber),
                "input {text:?}"
            );
        }
    }

    #[test]
    fn rejects_fractions() {
        assert_eq!(
            parse_duration("1.5s"),
            Err(ParseDurationError::UnknownUnit(".5s".into()))
        );
    }

    #[test]
    fn rejects_unknown_units() {
        assert_eq!(
            parse_duration("10 parsecs"),
            Err(ParseDurationError::UnknownUnit(" parsecs".into()))
        );
    }

    #[test]
    fn rejects_values_that_overflow() {
        assert_eq!(
            parse_duration("99999999999999999999ms"),
            Err(ParseDurationError::TooLarge)
        );
        assert_eq!(
            parse_duration(&format!("{}d", u64::MAX)),
            Err(ParseDurationError::TooLarge)
        );
    }

    #[test]
    fn explains_errors_in_plain_words() {
        assert_eq!(
            ParseDurationError::UnknownUnit("x".into()).to_string(),
            r#"unknown unit "x", expected one of ns, us, ms, s, m, h, d"#
        );
    }

    #[test]
    fn accepts_zero_in_any_unit_and_the_largest_values_that_fit() {
        assert_eq!(parse_duration("0d"), Ok(Duration::ZERO));
        assert_eq!(
            parse_duration(&format!("{}ns", u64::MAX)),
            Ok(Duration::from_nanos(u64::MAX))
        );
        assert_eq!(
            parse_duration(&format!("{}s", u64::MAX)),
            Ok(Duration::from_secs(u64::MAX))
        );
    }

    #[test]
    fn rejects_a_space_between_number_and_unit() {
        assert_eq!(
            parse_duration("5 ms"),
            Err(ParseDurationError::UnknownUnit(" ms".into()))
        );
    }

    #[test]
    fn rejects_non_ascii_digits() {
        assert_eq!(
            parse_duration("５ms"),
            Err(ParseDurationError::MissingNumber)
        );
    }

    #[test]
    fn explains_the_other_errors() {
        assert_eq!(ParseDurationError::Empty.to_string(), "duration is empty");
        assert_eq!(
            ParseDurationError::TooLarge.to_string(),
            "duration is too large"
        );
    }
}
