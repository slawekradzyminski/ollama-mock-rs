//! `POST /api/chat`. Compare with `ChatService.java` and
//! `ChatDialogueScenarioRepository.java`. Requests with tools are handed to
//! `tools.rs`.

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};

use crate::AppState;
use crate::error::ApiError;
use crate::generate::streams_by_default;
use crate::scenarios::{Chunk, Prompted, Scenario, ScenarioSet};
use crate::stream::{
    Piece, StreamedReply, has_text, ndjson, now, scenario_pieces, supported_prompts, text_pieces,
};
use crate::tools::{self, ToolCall};

const UNSUPPORTED_PROMPT: &str = "Sorry, only these chat prompts are supported:";
const NO_SCENARIOS: &str = "(no chat prompts configured)";
/// How a non-streamed reply joins the text of several chunks, like Java.
const SECTION_BREAK: &str = "\n\n";

/// Request body. Unlike `/api/generate`, the model is optional (blank means the
/// default model) and so are the messages. Other fields, such as `options`, are
/// ignored, as for `/api/generate`.
#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    #[serde(default, deserialize_with = "crate::nullable::or_default")]
    pub model: String,
    #[serde(default, deserialize_with = "crate::nullable::or_default")]
    pub messages: Vec<IncomingMessage>,
    /// Tool definitions; any at all switch to the tool-calling flow (lesson 6).
    #[serde(default, deserialize_with = "crate::nullable::or_default")]
    pub tools: Vec<serde_json::Value>,
    #[serde(default, deserialize_with = "crate::nullable::or_default")]
    pub think: bool,
    #[serde(
        default = "streams_by_default",
        deserialize_with = "crate::nullable::or_true"
    )]
    pub stream: bool,
}

/// One message of the conversation so far. Assistant messages that only carry
/// tool calls have no content, so every field is optional. A `tool` message
/// carries a tool result and names the tool in `tool_name`.
#[derive(Debug, Deserialize)]
pub struct IncomingMessage {
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub tool_name: Option<String>,
}

impl IncomingMessage {
    /// Whether the message has `role`, ignoring case: clients send `"user"`
    /// and `"USER"` alike, as the Java mock's `equalsIgnoreCase` accepts.
    pub(crate) fn has_role(&self, role: &str) -> bool {
        self.role
            .as_deref()
            .is_some_and(|actual| actual.eq_ignore_ascii_case(role))
    }

    /// Whether the message is a `tool` message with the result of `tool`.
    pub(crate) fn is_result_of(&self, tool: &str) -> bool {
        self.has_role("tool")
            && self
                .tool_name
                .as_deref()
                .is_some_and(|name| name.eq_ignore_ascii_case(tool))
    }
}

/// One response object: the whole reply, one streamed token, or the final
/// `done` line (which has no message).
#[derive(Debug, Serialize)]
pub struct ChatResponse {
    pub model: String,
    pub created_at: String,
    pub message: Option<ChatMessage>,
    pub done: bool,
}

/// The assistant's message, with every field Ollama sends, `null` or empty when
/// unused.
#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: &'static str,
    pub content: Option<String>,
    pub thinking: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_name: Option<String>,
}

impl ChatMessage {
    pub(crate) fn assistant(content: Option<String>, thinking: Option<String>) -> Self {
        Self {
            role: "assistant",
            content,
            thinking,
            tool_calls: Vec::new(),
            tool_name: None,
        }
    }
}

impl StreamedReply for ChatResponse {
    fn token(model: &str, piece: Piece) -> Self {
        let message = match piece {
            Piece::Response(text) => ChatMessage::assistant(Some(text), None),
            Piece::Thinking(text) => ChatMessage::assistant(None, Some(text)),
        };
        Self {
            model: model.to_string(),
            created_at: now(),
            message: Some(message),
            done: false,
        }
    }

    fn done(model: &str) -> Self {
        Self {
            model: model.to_string(),
            created_at: now(),
            message: None,
            done: true,
        }
    }
}

/// Handles `POST /api/chat`: a stream of NDJSON tokens by default, or one JSON
/// object with `"stream": false`.
///
/// # Errors
///
/// 400 for a malformed body, 404 for an unknown model and 415 without a JSON
/// content type.
pub async fn chat(
    State(state): State<Arc<AppState>>,
    payload: Result<Json<ChatRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(request) = payload?;
    if !request.tools.is_empty() {
        return tools::answer(&state, &request);
    }
    let model = state
        .config
        .resolve_model(&request.model)
        .ok_or_else(|| ApiError::ModelNotFound(request.model.clone()))?;
    let scenarios = &state.scenarios.dialog;
    let scenario = find_scenario(scenarios, &request.messages);

    if !request.stream {
        let message = match scenario {
            Some(scenario) => whole_reply(scenario, request.think),
            None => ChatMessage::assistant(Some(unsupported_prompt(scenarios)), None),
        };
        let body = ChatResponse {
            model: model.to_string(),
            created_at: now(),
            message: Some(message),
            done: true,
        };
        return Ok(Json(body).into_response());
    }

    let pieces = match scenario {
        Some(scenario) => scenario_pieces(scenario, request.think),
        None => text_pieces(&unsupported_prompt(scenarios)),
    };
    tracing::info!(
        model,
        think = request.think,
        tokens = pieces.len(),
        "[chat-stream] {:?}",
        scenario.map(|scenario| scenario.prompt.as_str())
    );
    let delay = state.config.token_delay;
    Ok(ndjson::<_, ChatResponse>(
        model.to_string(),
        pieces,
        move |_| delay,
    ))
}

/// The scenario for the newest user message that has one. Walking back through
/// the history means a follow-up like "And what else?" keeps answering the
/// last known prompt, as the Java mock does since 1.0.12. Tool chat uses the
/// same rule, so this is generic over the kind of scenario.
///
/// The result borrows from `scenarios` only, never from `messages`. With two
/// reference parameters the compiler cannot guess that, so `'a` says it.
pub(crate) fn find_scenario<'a, S: Prompted>(
    scenarios: &'a ScenarioSet<S>,
    messages: &[IncomingMessage],
) -> Option<&'a S> {
    messages
        .iter()
        .rev()
        .filter(|message| message.has_role("user"))
        .filter_map(|message| message.content.as_deref())
        .filter(|content| has_text(content))
        .find_map(|content| scenarios.find(content))
}

/// A non-streamed reply: every response chunk, and every thinking chunk when
/// `think` is on, each joined with a blank line.
fn whole_reply(scenario: &Scenario, think: bool) -> ChatMessage {
    let joined = |thinking: bool| {
        let sections: Vec<&str> = scenario
            .chunks
            .iter()
            .filter_map(|chunk| match chunk {
                Chunk::Thinking(text) if thinking => Some(text.as_str()),
                Chunk::Response(text) if !thinking => Some(text.as_str()),
                _ => None,
            })
            .filter(|text| has_text(text))
            .collect();
        (!sections.is_empty()).then(|| sections.join(SECTION_BREAK))
    };
    ChatMessage::assistant(joined(false), if think { joined(true) } else { None })
}

fn unsupported_prompt(scenarios: &ScenarioSet) -> String {
    supported_prompts(scenarios, UNSUPPORTED_PROMPT, NO_SCENARIOS)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    fn scenarios() -> ScenarioSet {
        ScenarioSet::new(
            Path::new("test.json"),
            vec![
                Scenario {
                    prompt: "Status".into(),
                    chunks: vec![
                        Chunk::Thinking("Looking.".into()),
                        Chunk::Response("All good.".into()),
                        Chunk::Thinking("More?".into()),
                        Chunk::Response("Ship it.".into()),
                    ],
                },
                Scenario {
                    prompt: "Limits".into(),
                    chunks: vec![Chunk::Response("Few.".into())],
                },
            ],
        )
        .unwrap()
    }

    fn message(role: &str, content: &str) -> IncomingMessage {
        IncomingMessage {
            role: Some(role.into()),
            content: Some(content.into()),
            tool_name: None,
        }
    }

    fn prompt_of<'a>(scenarios: &'a ScenarioSet, messages: &[IncomingMessage]) -> Option<&'a str> {
        find_scenario(scenarios, messages).map(|scenario| scenario.prompt.as_str())
    }

    #[test]
    fn answers_the_newest_user_prompt_with_a_scenario() {
        let set = scenarios();
        let history = [
            message("user", "Status"),
            message("assistant", "All good."),
            message("user", "limits"),
        ];

        assert_eq!(prompt_of(&set, &history), Some("Limits"));
    }

    #[test]
    fn keeps_answering_the_last_known_prompt_for_a_follow_up() {
        let set = scenarios();
        let history = [
            message("user", "Status"),
            message("assistant", "All good."),
            message("user", "And what else?"),
        ];

        assert_eq!(prompt_of(&set, &history), Some("Status"));
    }

    #[test]
    fn ignores_other_roles_and_empty_content() {
        let set = scenarios();
        let history = [
            message("system", "Status"),
            message("assistant", "Limits"),
            IncomingMessage {
                role: Some("user".into()),
                content: None,
                tool_name: None,
            },
            message("USER", "  "),
        ];

        assert_eq!(prompt_of(&set, &history), None);
        assert_eq!(prompt_of(&set, &[]), None);
    }

    #[test]
    fn joins_every_chunk_of_a_non_streamed_reply_with_a_blank_line() {
        let set = scenarios();
        let status = set.find("Status").unwrap();

        assert_eq!(
            whole_reply(status, true),
            ChatMessage::assistant(
                Some("All good.\n\nShip it.".into()),
                Some("Looking.\n\nMore?".into())
            )
        );
        assert_eq!(
            whole_reply(status, false),
            ChatMessage::assistant(Some("All good.\n\nShip it.".into()), None)
        );
    }

    #[test]
    fn lists_the_chat_prompts_for_an_unknown_one() {
        assert_eq!(
            unsupported_prompt(&scenarios()),
            "Sorry, only these chat prompts are supported:\n- Status\n- Limits"
        );
        assert_eq!(
            unsupported_prompt(&ScenarioSet::default()),
            "Sorry, only these chat prompts are supported: (no chat prompts configured)"
        );
    }

    fn parse(json: &str) -> ChatRequest {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn parses_an_empty_request_with_ollama_defaults() {
        let request = parse("{}");

        assert_eq!(request.model, "");
        assert!(request.messages.is_empty());
        assert_eq!(request.tools, Vec::<serde_json::Value>::new());
        assert!(!request.think);
        assert!(request.stream);
    }

    #[test]
    fn treats_null_fields_like_missing_ones() {
        let request = parse(
            r#"{"model": null, "messages": null, "tools": null, "think": null, "stream": null}"#,
        );

        assert_eq!(request.model, "");
        assert!(request.messages.is_empty() && request.tools.is_empty());
        assert!(!request.think && request.stream);
    }

    #[test]
    fn ignores_unknown_request_and_message_fields() {
        let request = parse(
            r#"{"model": "m", "stream": false, "options": {"temperature": 0},
                "messages": [{"role": "assistant", "tool_calls": [{"id": "x"}], "images": []}]}"#,
        );

        assert!(!request.stream);
        assert_eq!(request.messages.len(), 1);
        assert_eq!(request.messages[0].content, None);
    }

    #[test]
    fn rejects_fields_of_the_wrong_type() {
        for json in [
            r#"{"stream": "yes"}"#,
            r#"{"messages": {}}"#,
            r#"{"model": 1}"#,
            r#"{"messages": [{"role": 1}]}"#,
        ] {
            assert!(serde_json::from_str::<ChatRequest>(json).is_err(), "{json}");
        }
    }

    #[test]
    fn compares_roles_and_tool_names_ignoring_case() {
        let result = IncomingMessage {
            role: Some("Tool".into()),
            content: None,
            tool_name: Some("LIST_products".into()),
        };
        let no_role = IncomingMessage {
            role: None,
            content: None,
            tool_name: Some("list_products".into()),
        };

        assert!(result.has_role("tool"));
        assert!(!result.has_role("user"));
        assert!(result.is_result_of("list_products"));
        assert!(!result.is_result_of("get_product_snapshot"));
        assert!(!no_role.has_role("tool"));
        assert!(!no_role.is_result_of("list_products"));
        assert!(!message("user", "x").is_result_of("list_products"));
    }

    #[test]
    fn serializes_every_message_field_even_when_unused() {
        assert_eq!(
            serde_json::to_value(ChatMessage::assistant(Some("Hi".into()), None)).unwrap(),
            serde_json::json!({
                "role": "assistant",
                "content": "Hi",
                "thinking": null,
                "tool_calls": [],
                "tool_name": null
            })
        );
    }

    #[test]
    fn streams_thinking_and_response_tokens_in_their_own_fields() {
        let thinking = <ChatResponse as StreamedReply>::token("m", Piece::Thinking("t".into()));
        let response = <ChatResponse as StreamedReply>::token("m", Piece::Response("r".into()));
        let done = <ChatResponse as StreamedReply>::done("m");

        assert_eq!(
            thinking.message,
            Some(ChatMessage::assistant(None, Some("t".into())))
        );
        assert_eq!(
            response.message,
            Some(ChatMessage::assistant(Some("r".into()), None))
        );
        assert!(!thinking.done && !response.done);
        assert_eq!((done.message, done.done), (None, true));
        assert_eq!(
            serde_json::to_value(<ChatResponse as StreamedReply>::done("m")).unwrap()["message"],
            serde_json::Value::Null
        );
    }

    #[test]
    fn leaves_content_null_when_every_response_is_blank() {
        let scenario = Scenario {
            prompt: "Blank".into(),
            chunks: vec![Chunk::Response(" ".into()), Chunk::Thinking(String::new())],
        };

        assert_eq!(
            whole_reply(&scenario, true),
            ChatMessage::assistant(None, None)
        );
    }

    #[test]
    fn skips_user_messages_whose_content_matches_no_scenario() {
        let set = scenarios();
        let history = [
            message("user", "Status"),
            message("user", "Limits"),
            message("user", "unknown"),
            message("assistant", "Status"),
        ];

        assert_eq!(prompt_of(&set, &history), Some("Limits"));
    }
}
