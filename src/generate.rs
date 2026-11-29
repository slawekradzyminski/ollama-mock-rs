//! `POST /api/generate`. Compare with `GenerateService.java`.

use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use chrono::{SecondsFormat, Utc};
use futures_util::{StreamExt, stream};
use serde::{Deserialize, Serialize};

use crate::AppState;
use crate::error::ApiError;
use crate::scenarios::{Chunk, ScenarioSet};
use crate::tokens::{printable, tokenize};

/// Content type of a streamed reply: one JSON object per line.
pub const NDJSON: &str = "application/x-ndjson";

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

    let pieces = pieces(scenarios, &request.prompt, request.think);
    tracing::info!(
        model,
        think = request.think,
        tokens = pieces.len(),
        "[generate-stream] {:?}",
        request.prompt
    );
    // The body outlives this function, so it must own everything it uses:
    // `model` borrows from `state` and `request`, hence `to_string`.
    let body = ndjson_stream(model.to_string(), pieces, state.config.token_delay);
    Ok(([(header::CONTENT_TYPE, NDJSON)], body).into_response())
}

/// One token of a streamed reply, before it becomes a JSON line.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Piece {
    Thinking(String),
    Response(String),
}

/// Every token to stream for `prompt`, in order: per chunk, its thinking
/// tokens when `think` is on, then its response tokens. An unknown prompt
/// streams the list of supported prompts.
fn pieces(scenarios: &ScenarioSet, prompt: &str, think: bool) -> Vec<Piece> {
    // Enum variants are functions too: `Piece::Response` is `fn(String) -> Piece`.
    let tokens = |text: &str, piece: fn(String) -> Piece| -> Vec<Piece> {
        tokenize(text)
            .into_iter()
            .map(str::to_owned)
            .map(piece)
            .collect()
    };

    let Some(scenario) = scenarios.find(prompt) else {
        return tokens(&unsupported_prompt(scenarios), Piece::Response);
    };
    let mut pieces = Vec::new();
    for chunk in &scenario.chunks {
        match chunk {
            Chunk::Thinking(text) if think && has_text(text) => {
                pieces.extend(tokens(text, Piece::Thinking));
            }
            Chunk::Response(text) if has_text(text) => {
                pieces.extend(tokens(text, Piece::Response));
            }
            _ => {}
        }
    }
    pieces
}

/// The streamed body: each piece as a JSON line after `delay`, then a final
/// `done: true` line without delay. If the client disconnects, axum drops the
/// stream, which also cancels the pending sleep.
fn ndjson_stream(model: String, pieces: Vec<Piece>, delay: Duration) -> Body {
    let tokens = stream::iter(pieces).then(move |piece| async move {
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
        Some(piece)
    });
    let done = stream::once(async { None });

    let lines = tokens.chain(done).map(move |piece| {
        if let Some(Piece::Thinking(text) | Piece::Response(text)) = &piece {
            tracing::debug!("[generate-stream] token {}", printable(text));
        }
        ndjson_line(&streamed(&model, piece))
    });
    Body::from_stream(lines)
}

/// The response object for one streamed piece, or the final one for `None`.
fn streamed(model: &str, piece: Option<Piece>) -> GenerateResponse {
    let done = piece.is_none();
    let (response, thinking) = match piece {
        Some(Piece::Response(text)) => (Some(text), None),
        Some(Piece::Thinking(text)) => (None, Some(text)),
        None => (None, None),
    };
    GenerateResponse {
        model: model.to_string(),
        created_at: now(),
        response,
        thinking,
        done,
        context: None,
        total_duration: None,
    }
}

/// `chunk` as JSON plus a newline. Serializing this struct cannot fail, but
/// the stream still passes a `Result` on instead of panicking.
fn ndjson_line(chunk: &GenerateResponse) -> Result<Vec<u8>, serde_json::Error> {
    let mut line = serde_json::to_vec(chunk)?;
    line.push(b'\n');
    Ok(line)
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
    fn streams_thinking_then_response_tokens_per_chunk() {
        let thinking = |text: &str| Piece::Thinking(text.into());
        let response = |text: &str| Piece::Response(text.into());

        assert_eq!(
            pieces(&scenarios(), "Plan", true),
            [
                thinking("Reading"),
                thinking("."),
                thinking(" "),
                response("Draft"),
                thinking("Checking"),
                thinking("."),
                response("Final"),
            ]
        );
    }

    #[test]
    fn skips_thinking_tokens_unless_asked() {
        assert_eq!(
            pieces(&scenarios(), "Plan", false),
            [
                Piece::Response("Draft".into()),
                Piece::Response("Final".into())
            ]
        );
    }

    #[test]
    fn streams_the_supported_prompts_for_an_unknown_one() {
        let text: String = pieces(&scenarios(), "nope", true)
            .into_iter()
            .map(|piece| match piece {
                Piece::Response(text) => text,
                Piece::Thinking(_) => panic!("no thinking for an unknown prompt"),
            })
            .collect();

        assert_eq!(text, unsupported_prompt(&scenarios()));
    }

    #[test]
    fn marks_only_the_final_object_as_done() {
        let token = streamed("m", Some(Piece::Response("Hi".into())));
        let last = streamed("m", None);

        assert_eq!((token.response.as_deref(), token.done), (Some("Hi"), false));
        assert_eq!(
            (last.response, last.thinking, last.done),
            (None, None, true)
        );
    }

    #[test]
    fn writes_one_json_object_per_line() {
        let line = String::from_utf8(ndjson_line(&streamed("m", None)).unwrap()).unwrap();

        assert!(line.ends_with("}\n"), "{line:?}");
        assert_eq!(line.lines().count(), 1);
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
