//! `POST /api/generate`. Compare with `GenerateService.java`.

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use chrono::{SecondsFormat, Utc};
use serde::{Deserialize, Serialize};

use crate::AppState;
use crate::error::ApiError;
use crate::scenarios::{Chunk, ScenarioSet};

const UNSUPPORTED_PROMPT: &str = "Sorry, only these prompts are supported for this endpoint:";
const NO_FINAL_RESPONSE: &str = "This scenario does not have a final response configured yet.";

/// Request body. Fields Ollama clients also send (`system`, `format`,
/// `keep_alive`, ...) are accepted and ignored.
#[derive(Debug, Deserialize)]
pub struct GenerateRequest {
    /// Missing and blank are both rejected with the same message.
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub think: bool,
    #[serde(default = "streams_by_default")]
    pub stream: bool,
    /// Sampling options such as `temperature`; a mock has nothing to tune.
    #[serde(default)]
    pub options: serde_json::Value,
}

/// Ollama streams unless the client sends `"stream": false`.
fn streams_by_default() -> bool {
    true
}

/// One response object. Every field is always present, `null` when unused,
/// like the Java mock.
#[derive(Debug, Serialize)]
pub struct GenerateResponse {
    pub model: String,
    pub created_at: String,
    pub response: Option<String>,
    pub thinking: Option<String>,
    pub done: bool,
    pub context: Option<Vec<u32>>,
    pub total_duration: Option<u64>,
}

/// Handles `POST /api/generate`.
///
/// # Errors
///
/// 400 for a malformed body or a blank `model` or `prompt`, 404 for an unknown
/// model, 415 without a JSON content type, and 501 for streaming until lesson 4.
pub async fn generate(
    State(state): State<Arc<AppState>>,
    payload: Result<Json<GenerateRequest>, JsonRejection>,
) -> Result<Json<GenerateResponse>, ApiError> {
    let Json(request) = payload?;
    if request.model.trim().is_empty() {
        return Err(ApiError::BadRequest("model is required".into()));
    }
    if request.prompt.trim().is_empty() {
        return Err(ApiError::BadRequest("prompt is required".into()));
    }
    let model = state
        .config
        .resolve_model(&request.model)
        .ok_or_else(|| ApiError::ModelNotFound(request.model.clone()))?;
    if request.stream {
        return Err(ApiError::NotImplemented("streaming (lesson 4)"));
    }

    let (response, thinking) = reply(&state.scenarios.generate, &request.prompt, request.think);
    Ok(Json(GenerateResponse {
        model: model.to_string(),
        created_at: now(),
        response: Some(response),
        thinking,
        done: true,
        context: None,
        total_duration: None,
    }))
}

/// The whole answer to `prompt`: the last response chunk, plus every thinking
/// chunk joined together when `think` is on.
///
/// Deliberately unlike the Java mock, which always answers `thinking: null`
/// here: real Ollama returns the thinking text in non-streamed replies too.
fn reply(scenarios: &ScenarioSet, prompt: &str, think: bool) -> (String, Option<String>) {
    let Some(scenario) = scenarios.find(prompt) else {
        return (unsupported_prompt(scenarios), None);
    };
    let response = scenario
        .chunks
        .iter()
        .rev()
        .find_map(|chunk| match chunk {
            Chunk::Response(text) if has_text(text) => Some(text.clone()),
            _ => None,
        })
        .unwrap_or_else(|| NO_FINAL_RESPONSE.to_string());

    let thinking: String = scenario
        .chunks
        .iter()
        .filter_map(|chunk| match chunk {
            Chunk::Thinking(text) if has_text(text) => Some(text.as_str()),
            _ => None,
        })
        .collect();
    let thinking = (think && !thinking.is_empty()).then_some(thinking);

    (response, thinking)
}

/// The message listing every supported prompt, one `- ` line each.
fn unsupported_prompt(scenarios: &ScenarioSet) -> String {
    if scenarios.is_empty() {
        return format!("{UNSUPPORTED_PROMPT} (no scenarios configured)");
    }
    let list: Vec<String> = scenarios
        .prompts()
        .map(|prompt| format!("- {prompt}"))
        .collect();
    format!("{UNSUPPORTED_PROMPT}\n{}", list.join("\n"))
}

fn has_text(text: &str) -> bool {
    !text.trim().is_empty()
}

/// UTC time with a `Z` and only as many fraction digits as needed, like Java's
/// `OffsetDateTime.now(ZoneOffset.UTC).toString()`.
pub(crate) fn now() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::AutoSi, true)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::scenarios::Scenario;

    fn scenarios() -> ScenarioSet {
        ScenarioSet::new(
            Path::new("test.json"),
            vec![
                Scenario {
                    prompt: "Plan".into(),
                    chunks: vec![
                        Chunk::Thinking("Reading. ".into()),
                        Chunk::Response("Draft".into()),
                        Chunk::Thinking("Checking.".into()),
                        Chunk::Response("Final".into()),
                        Chunk::Response("  ".into()),
                    ],
                },
                Scenario {
                    prompt: "Quote".into(),
                    chunks: vec![Chunk::Response("Ship it.".into())],
                },
            ],
        )
        .unwrap()
    }

    #[test]
    fn answers_with_the_last_non_blank_response() {
        assert_eq!(reply(&scenarios(), "plan", false), ("Final".into(), None));
    }

    #[test]
    fn joins_every_thinking_chunk_when_thinking_is_on() {
        assert_eq!(
            reply(&scenarios(), "Plan", true),
            ("Final".into(), Some("Reading. Checking.".into()))
        );
    }

    #[test]
    fn leaves_thinking_out_for_a_scenario_without_it() {
        assert_eq!(
            reply(&scenarios(), "Quote", true),
            ("Ship it.".into(), None)
        );
    }

    #[test]
    fn lists_supported_prompts_for_an_unknown_one() {
        assert_eq!(
            reply(&scenarios(), "Something else", true),
            (
                "Sorry, only these prompts are supported for this endpoint:\n- Plan\n- Quote"
                    .into(),
                None
            )
        );
    }

    #[test]
    fn says_so_when_there_are_no_scenarios() {
        assert_eq!(
            unsupported_prompt(&ScenarioSet::default()),
            "Sorry, only these prompts are supported for this endpoint: (no scenarios configured)"
        );
    }

    #[test]
    fn formats_time_in_utc_with_a_z() {
        let time = now();
        assert!(time.ends_with('Z'), "{time}");
        assert!(
            chrono::DateTime::parse_from_rfc3339(&time).is_ok(),
            "{time}"
        );
    }
}
