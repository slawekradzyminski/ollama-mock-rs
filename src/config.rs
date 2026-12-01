//! Configuration read from environment variables, mirroring the Java
//! `application.properties` (`OLLAMA_MOCK_*`).

use std::env;
use std::fmt;
use std::num::ParseIntError;
use std::path::PathBuf;
use std::time::Duration;

use crate::duration::{ParseDurationError, parse_duration};
use crate::models;

pub const DEFAULT_PORT: u16 = 11434;
pub const DEFAULT_MODEL: &str = "qwen3.5:2b";
pub const DEFAULT_TOKEN_DELAY: Duration = Duration::from_millis(50);
pub const DEFAULT_TOOL_CALL_DELAY: Duration = Duration::from_secs(1);
pub const DEFAULT_SCENARIOS_DIR: &str = "scenarios";

/// Settings shared by every handler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub port: u16,
    pub version: String,
    pub default_model: String,
    /// Models accepted besides `default_model`; any other model gets a 404.
    pub models: Vec<String>,
    pub token_delay: Duration,
    pub tool_call_delay: Duration,
    pub scenarios_dir: PathBuf,
}

/// The same defaults the server uses when no environment variable is set.
impl Default for Config {
    fn default() -> Self {
        Self {
            port: DEFAULT_PORT,
            version: env!("CARGO_PKG_VERSION").to_string(),
            default_model: DEFAULT_MODEL.to_string(),
            models: models::DEFAULT_EXTRA_MODELS.map(String::from).to_vec(),
            token_delay: DEFAULT_TOKEN_DELAY,
            tool_call_delay: DEFAULT_TOOL_CALL_DELAY,
            scenarios_dir: PathBuf::from(DEFAULT_SCENARIOS_DIR),
        }
    }
}

impl Config {
    /// The model a reply is attributed to, or `None` when it is unknown.
    /// See [`models::resolve`].
    #[must_use]
    pub fn resolve_model<'a>(&'a self, requested: &'a str) -> Option<&'a str> {
        models::resolve(&self.default_model, &self.models, requested)
    }

    /// Reads the configuration from the process environment.
    ///
    /// | Variable | Default |
    /// | --- | --- |
    /// | `PORT` | `11434` |
    /// | `OLLAMA_MOCK_VERSION` | the crate version |
    /// | `OLLAMA_MOCK_MODEL` | `qwen3.5:2b` |
    /// | `OLLAMA_MOCK_MODELS` | two `hf.co/...` names, comma-separated |
    /// | `OLLAMA_MOCK_TOKEN_DELAY` | `50ms` |
    /// | `OLLAMA_MOCK_TOOL_DELAY` | `1s` |
    /// | `OLLAMA_MOCK_SCENARIOS_DIR` | `scenarios` |
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] when a variable is set to a value that cannot
    /// be parsed, instead of silently falling back to the default.
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_lookup(|name| env::var(name).ok())
    }

    /// Like [`Config::from_env`], but reads variables through `lookup`, so tests
    /// can pass their own values without touching the real environment.
    /// Empty or whitespace-only values count as unset.
    ///
    /// # Errors
    ///
    /// See [`Config::from_env`].
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Result<Self, ConfigError> {
        let var = |name: &str| lookup(name).filter(|value| !value.trim().is_empty());
        let defaults = Self::default();

        let port = match var("PORT") {
            Some(value) => value
                .trim()
                .parse()
                .map_err(|source| ConfigError::InvalidPort { value, source })?,
            None => defaults.port,
        };
        let duration = |variable: &'static str, default: Duration| match var(variable) {
            Some(value) => parse_duration(&value).map_err(|source| ConfigError::InvalidDuration {
                variable,
                value,
                source,
            }),
            None => Ok(default),
        };

        Ok(Self {
            port,
            version: var("OLLAMA_MOCK_VERSION").unwrap_or(defaults.version),
            default_model: var("OLLAMA_MOCK_MODEL").unwrap_or(defaults.default_model),
            models: var("OLLAMA_MOCK_MODELS").map_or(defaults.models, |list| {
                list.split(',')
                    .map(str::trim)
                    .filter(|model| !model.is_empty())
                    .map(String::from)
                    .collect()
            }),
            token_delay: duration("OLLAMA_MOCK_TOKEN_DELAY", defaults.token_delay)?,
            tool_call_delay: duration("OLLAMA_MOCK_TOOL_DELAY", defaults.tool_call_delay)?,
            scenarios_dir: var("OLLAMA_MOCK_SCENARIOS_DIR")
                .map_or(defaults.scenarios_dir, PathBuf::from),
        })
    }
}

/// A configuration value that is set but invalid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    InvalidPort {
        value: String,
        source: ParseIntError,
    },
    InvalidDuration {
        variable: &'static str,
        value: String,
        source: ParseDurationError,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPort { value, .. } => {
                write!(f, "PORT={value:?} is not a port number (0-65535)")
            }
            Self::InvalidDuration {
                variable, value, ..
            } => write!(f, "{variable}={value:?} is not a duration"),
        }
    }
}

impl std::error::Error for ConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidPort { source, .. } => Some(source),
            Self::InvalidDuration { source, .. } => Some(source),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::error::Error;

    use super::*;

    /// Builds a config from the given variables only.
    fn config_with(vars: &[(&str, &str)]) -> Result<Config, ConfigError> {
        let vars: HashMap<String, String> = vars
            .iter()
            .map(|&(name, value)| (name.to_string(), value.to_string()))
            .collect();
        Config::from_lookup(|name| vars.get(name).cloned())
    }

    #[test]
    fn uses_the_defaults_when_nothing_is_set() {
        let config = config_with(&[]).unwrap();

        assert_eq!(config, Config::default());
        assert_eq!(config.port, 11434);
        assert_eq!(config.default_model, "qwen3.5:2b");
        assert_eq!(config.token_delay, Duration::from_millis(50));
        assert_eq!(config.tool_call_delay, Duration::from_secs(1));
    }

    #[test]
    fn reads_every_variable() {
        let config = config_with(&[
            ("PORT", "11435"),
            ("OLLAMA_MOCK_VERSION", "9.9.9"),
            ("OLLAMA_MOCK_MODEL", "llama3"),
            ("OLLAMA_MOCK_MODELS", " mistral , ,phi3:mini"),
            ("OLLAMA_MOCK_TOKEN_DELAY", "0ms"),
            ("OLLAMA_MOCK_TOOL_DELAY", "2s"),
            ("OLLAMA_MOCK_SCENARIOS_DIR", "/scenarios"),
        ])
        .unwrap();

        assert_eq!(
            config,
            Config {
                port: 11435,
                version: "9.9.9".into(),
                default_model: "llama3".into(),
                models: vec!["mistral".into(), "phi3:mini".into()],
                token_delay: Duration::ZERO,
                tool_call_delay: Duration::from_secs(2),
                scenarios_dir: PathBuf::from("/scenarios"),
            }
        );
    }

    #[test]
    fn treats_empty_values_as_unset() {
        let config = config_with(&[("PORT", ""), ("OLLAMA_MOCK_TOKEN_DELAY", "  ")]).unwrap();

        assert_eq!(config, Config::default());
    }

    #[test]
    fn rejects_an_invalid_port_instead_of_falling_back() {
        for value in ["abc", "-1", "65536"] {
            let error = config_with(&[("PORT", value)]).unwrap_err();
            assert!(
                matches!(&error, ConfigError::InvalidPort { value: v, .. } if v == value),
                "{value}: {error:?}"
            );
        }
    }

    #[test]
    fn rejects_an_invalid_delay_and_names_the_variable() {
        let error = config_with(&[("OLLAMA_MOCK_TOOL_DELAY", "soon")]).unwrap_err();

        assert_eq!(
            error,
            ConfigError::InvalidDuration {
                variable: "OLLAMA_MOCK_TOOL_DELAY",
                value: "soon".into(),
                source: ParseDurationError::MissingNumber,
            }
        );
        assert_eq!(
            error.to_string(),
            r#"OLLAMA_MOCK_TOOL_DELAY="soon" is not a duration"#
        );
        assert_eq!(
            error.source().unwrap().to_string(),
            "duration must start with a whole number, like 50ms"
        );
    }

    #[test]
    fn trims_the_port_and_accepts_the_whole_range() {
        assert_eq!(config_with(&[("PORT", " 8080 ")]).unwrap().port, 8080);
        assert_eq!(config_with(&[("PORT", "0")]).unwrap().port, 0);
        assert_eq!(config_with(&[("PORT", "65535")]).unwrap().port, 65535);
    }

    #[test]
    fn explains_an_invalid_port() {
        let error = config_with(&[("PORT", "http")]).unwrap_err();

        assert_eq!(
            error.to_string(),
            r#"PORT="http" is not a port number (0-65535)"#
        );
        assert!(error.source().is_some());
    }

    #[test]
    fn a_models_list_of_only_commas_accepts_no_extra_model() {
        let config = config_with(&[("OLLAMA_MOCK_MODELS", ", ,,")]).unwrap();

        assert_eq!(config.models, Vec::<String>::new());
        assert_eq!(config.resolve_model(""), Some("qwen3.5:2b"));
        assert_eq!(
            config.resolve_model("hf.co/unsloth/Qwen3.5-2B-GGUF:Q4_K_M"),
            None
        );
    }

    #[test]
    fn reads_a_bare_number_delay_as_milliseconds() {
        let config = config_with(&[("OLLAMA_MOCK_TOKEN_DELAY", "25")]).unwrap();

        assert_eq!(config.token_delay, Duration::from_millis(25));
    }

    #[test]
    fn reports_the_token_delay_before_the_tool_delay() {
        let error = config_with(&[
            ("OLLAMA_MOCK_TOKEN_DELAY", "x"),
            ("OLLAMA_MOCK_TOOL_DELAY", "y"),
        ])
        .unwrap_err();

        assert!(matches!(
            error,
            ConfigError::InvalidDuration {
                variable: "OLLAMA_MOCK_TOKEN_DELAY",
                ..
            }
        ));
    }

    #[test]
    fn defaults_the_version_to_the_crate_version() {
        assert_eq!(Config::default().version, env!("CARGO_PKG_VERSION"));
        assert_eq!(Config::default().models.len(), 2);
    }
}
