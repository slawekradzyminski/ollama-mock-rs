//! `POST /api/generate`. Compare with `GenerateService.java`.

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};

use crate::AppState;
use crate::error::ApiError;
use crate::scenarios::{Chunk, ScenarioSet};
use crate::stream::{
    Piece, StreamedReply, has_text, ndjson, now, scenario_pieces, supported_prompts, text_pieces,
};

const UNSUPPORTED_PROMPT: &str = "Sorry, only these prompts are supported for this endpoint:";
const NO_SCENARIOS: &str = "(no scenarios configured)";
const NO_FINAL_RESPONSE: &str = "This scenario does not have a final response configured yet.";

/// Request body. Fields Ollama clients also send (`options`, `system`,
/// `format`, `keep_alive`, ...) are accepted and ignored: serde skips unknown
/// fields unless a struct says `deny_unknown_fields`, which only the scenario
/// files do.
#[derive(Debug, Deserialize)]
pub struct GenerateRequest {
    /// Missing and blank are both rejected with the same message.
    #[serde(default, deserialize_with = "crate::nullable::or_default")]
    pub model: String,
    #[serde(default, deserialize_with = "crate::nullable::or_default")]
    pub prompt: String,
    #[serde(default, deserialize_with = "crate::nullable::or_default")]
    pub think: bool,
    #[serde(
        default = "streams_by_default",
        deserialize_with = "crate::nullable::or_true"
    )]
    pub stream: bool,
}

/// Ollama streams unless the client sends `"stream": false`.
pub(crate) fn streams_by_default() -> bool {
    true
}

/// One response object: the whole reply, or one streamed token. Every field is
/// always present, `null` when unused, like the Java mock.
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

/// Handles `POST /api/generate`: a stream of NDJSON tokens by default, or one
/// JSON object with `"stream": false`.
///
/// # Errors
///
/// 400 for a malformed body or a blank `model` or `prompt`, 404 for an unknown
/// model and 415 without a JSON content type. Errors are always plain JSON:
/// they are found before the stream starts.
pub async fn generate(
    State(state): State<Arc<AppState>>,
    payload: Result<Json<GenerateRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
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
    let scenarios = &state.scenarios.generate;

    if !request.stream {
        let (response, thinking) = reply(scenarios, &request.prompt, request.think);
        let body = GenerateResponse {
            model: model.to_string(),
            created_at: now(),
            response: Some(response),
            thinking,
            done: true,
            context: None,
            total_duration: None,
        };
        return Ok(Json(body).into_response());
    }

    let scenario = scenarios.find(&request.prompt);
    let pieces = match scenario {
        Some(scenario) => scenario_pieces(scenario, request.think),
        None => text_pieces(&unsupported_prompt(scenarios)),
    };
    // The prompt is the client's text, so `info` only gets its length and the
    // configured scenario it matched, as chat logs; the text itself is `debug`.
    tracing::info!(
        model,
        think = request.think,
        tokens = pieces.len(),
        prompt_chars = request.prompt.chars().count(),
        "[generate-stream] {:?}",
        scenario.map(|scenario| scenario.prompt.as_str())
    );
    tracing::debug!(prompt = ?request.prompt, "[generate-stream] prompt");
    // `model` borrows from `state` and `request`; the stream needs its own copy.
    let delay = state.config.token_delay;
    Ok(ndjson::<_, GenerateResponse>(
        model.to_string(),
        pieces,
        move |_| delay,
    ))
}

impl StreamedReply for GenerateResponse {
    fn token(model: &str, piece: Piece) -> Self {
        let (response, thinking) = match piece {
            Piece::Response(text) => (Some(text), None),
            Piece::Thinking(text) => (None, Some(text)),
        };
        Self {
            model: model.to_string(),
            created_at: now(),
            response,
            thinking,
            done: false,
            context: None,
            total_duration: None,
        }
    }

    fn done(model: &str) -> Self {
        Self {
            model: model.to_string(),
            created_at: now(),
            response: None,
            thinking: None,
            done: true,
            context: None,
            total_duration: None,
        }
    }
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

/// The message listing every supported prompt.
fn unsupported_prompt(scenarios: &ScenarioSet) -> String {
    supported_prompts(scenarios, UNSUPPORTED_PROMPT, NO_SCENARIOS)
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
    fn marks_only_the_final_line_as_done() {
        let token = GenerateResponse::token("m", Piece::Response("Hi".into()));
        let last = GenerateResponse::done("m");

        assert_eq!((token.response.as_deref(), token.done), (Some("Hi"), false));
        assert_eq!(
            (last.response, last.thinking, last.done),
            (None, None, true)
        );
    }

    #[test]
    fn says_so_when_there_are_no_scenarios() {
        assert_eq!(
            unsupported_prompt(&ScenarioSet::default()),
            "Sorry, only these prompts are supported for this endpoint: (no scenarios configured)"
        );
    }

    fn parse(json: &str) -> Result<GenerateRequest, serde_json::Error> {
        serde_json::from_str(json)
    }

    #[test]
    fn parses_a_request_with_ollama_defaults() {
        let request = parse(r#"{"model": "m", "prompt": "p", "options": {"seed": 1}}"#).unwrap();

        assert_eq!(
            (request.model.as_str(), request.prompt.as_str()),
            ("m", "p")
        );
        assert!(!request.think);
        assert!(request.stream);
    }

    #[test]
    fn treats_null_and_missing_fields_alike() {
        let request = parse(r#"{"model": null, "think": null, "stream": null}"#).unwrap();

        assert_eq!((request.model.as_str(), request.prompt.as_str()), ("", ""));
        assert!(!request.think);
        assert!(request.stream);
    }

    #[test]
    fn rejects_fields_of_the_wrong_type() {
        for json in [
            r#"{"prompt": 1}"#,
            r#"{"think": "yes"}"#,
            r#"{"stream": 0}"#,
        ] {
            assert!(parse(json).is_err(), "{json}");
        }
    }

    #[test]
    fn says_so_when_every_response_is_blank() {
        let set = ScenarioSet::new(
            Path::new("test.json"),
            vec![Scenario {
                prompt: "Empty".into(),
                chunks: vec![Chunk::Thinking("  ".into()), Chunk::Response(" ".into())],
            }],
        )
        .unwrap();

        assert_eq!(
            reply(&set, "Empty", true),
            (
                "This scenario does not have a final response configured yet.".into(),
                None
            )
        );
    }

    #[test]
    fn leaves_thinking_out_unless_asked() {
        assert_eq!(
            reply(&scenarios(), "  PLAN ", false),
            ("Final".into(), None)
        );
    }

    #[test]
    fn streams_thinking_tokens_in_the_thinking_field() {
        let token = GenerateResponse::token("m", Piece::Thinking("hm".into()));

        assert_eq!(
            (token.response, token.thinking.as_deref(), token.done),
            (None, Some("hm"), false)
        );
    }

    #[test]
    fn serializes_every_field_even_when_unused() {
        let value = serde_json::to_value(GenerateResponse::done("m")).unwrap();
        let mut keys: Vec<&str> = value
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();

        assert_eq!(
            keys,
            [
                "context",
                "created_at",
                "done",
                "model",
                "response",
                "thinking",
                "total_duration"
            ]
        );
        assert_eq!(value["context"], serde_json::Value::Null);
        assert_eq!(value["done"], true);
    }
}
