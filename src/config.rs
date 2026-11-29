//! Configuration read from environment variables, mirroring the Java
//! `application.properties` (`OLLAMA_MOCK_*`).

use std::env;
use std::time::Duration;

/// Settings shared by every handler. `Clone` is cheap enough here; in lesson 3
/// you will learn why we wrap it in an `Arc` instead.
#[derive(Debug, Clone)]
pub struct Config {
    pub port: u16,
    pub version: String,
    pub default_model: String,
    pub token_delay: Duration,
    pub tool_call_delay: Duration,
}

impl Config {
    pub fn from_env() -> Self {
        Self {
            port: env::var("PORT")
                .ok()
                .and_then(|p| p.parse().ok())
                .unwrap_or(11434),
            version: env::var("OLLAMA_MOCK_VERSION")
                .unwrap_or_else(|_| env!("CARGO_PKG_VERSION").to_string()),
            default_model: env::var("OLLAMA_MOCK_MODEL").unwrap_or_else(|_| "qwen3.5:2b".into()),
            // TODO(lesson 2): parse "50ms" / "1s" like Spring does. For now, defaults only.
            token_delay: Duration::from_millis(50),
            tool_call_delay: Duration::from_secs(1),
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            port: 11434,
            version: "0.0.1-local".into(),
            default_model: "qwen3.5:2b".into(),
            token_delay: Duration::ZERO,
            tool_call_delay: Duration::ZERO,
        }
    }
}
