//! Tool calling: `POST /api/chat/tools`, `/api/chat` with `tools`, and
//! `GET /api/chat/tools/definitions`. Compare with
//! `ChatToolsService.java` and `ToolDefinitionCatalog.java`.
//!
//! A conversation runs in stages. The user's prompt starts the scenario's
//! `user` stage, which usually calls a tool. The client runs the tool and
//! sends its result back as a `tool` message, which starts the stage for that
//! tool: call the next tool, or answer from the results.

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::AppState;
use crate::chat::{ChatMessage, ChatRequest, ChatResponse, IncomingMessage, find_scenario};
use crate::error::ApiError;
use crate::grounded::{self, LIST_PRODUCTS, PRODUCT_SNAPSHOT};
use crate::scenarios::{ScenarioSet, Stage, ToolScenario};
use crate::stream::{Piece, StreamedReply, has_text, ndjson, now, supported_prompts, text_pieces};

const UNSUPPORTED_PROMPT: &str = "Sorry, only these chat tool prompts are supported:";
const NO_SCENARIOS: &str = "(no tool prompts configured)";
const NO_MATCHING_PRODUCTS: &str = "The catalog returned no matching products.";
const NO_STAGE_RESPONSE: &str = "(no response configured for this stage)";

/// A tool call in an assistant message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ToolCall {
    pub id: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: Map<String, Value>,
}

impl ToolCall {
    /// A call with a fresh id, `toolcall-<random UUID>`. The format is part of
    /// the contract: the AI Testers API course asserts `^toolcall-[0-9a-f-]+$`.
    fn new(function: ToolCallFunction) -> Self {
        Self {
            id: format!("toolcall-{}", Uuid::new_v4()),
            function,
        }
    }
}

/// One streamed item of a tool chat: a content token, or a whole tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolPiece {
    Content(String),
    Call(ToolCall),
}

/// `ChatResponse` already streams `Piece`s for plain chat; this second
/// implementation of the same generic trait lets it stream `ToolPiece`s too.
impl StreamedReply<ToolPiece> for ChatResponse {
    fn token(model: &str, item: ToolPiece) -> Self {
        let message = match item {
            ToolPiece::Content(text) => ChatMessage::assistant(Some(text), None),
            ToolPiece::Call(call) => ChatMessage::calling(call),
        };
        Self {
            model: model.to_string(),
            created_at: now(),
            message: Some(message),
            done: false,
        }
    }

    fn done(model: &str) -> Self {
        // Both implementations end the same way; name the plain one explicitly,
        // since `ChatResponse::done` alone would be ambiguous here.
        <Self as StreamedReply<Piece>>::done(model)
    }
}

impl ChatMessage {
    /// An assistant message that only calls a tool.
    fn calling(call: ToolCall) -> Self {
        Self {
            tool_calls: vec![call],
            ..Self::assistant(None, None)
        }
    }
}

/// What to answer, decided before anything is sent.
#[derive(Debug, PartialEq)]
enum Reply {
    /// A stage of a scenario: text to say, a tool to call, or both.
    Stage {
        content: Option<String>,
        call: Option<ToolCallFunction>,
    },
    /// Plain text: no scenario matches, or this step is not configured.
    Text(String),
}

/// Handles `POST /api/chat/tools`.
///
/// # Errors
///
/// 400 for a malformed body, 404 for an unknown model and 415 without a JSON
/// content type.
pub async fn chat_tools(
    State(state): State<Arc<AppState>>,
    payload: Result<Json<ChatRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(request) = payload?;
    answer(&state, &request)
}

/// Answers a tool chat, streamed or whole. `/api/chat` calls this too when the
/// request carries tools.
pub(crate) fn answer(state: &AppState, request: &ChatRequest) -> Result<Response, ApiError> {
    let model = state
        .config
        .resolve_model(&request.model)
        .ok_or_else(|| ApiError::ModelNotFound(request.model.clone()))?;
    let reply = reply(&state.scenarios.tools, &request.messages);
    tracing::info!(model, ?reply, "[chat-tools]");

    if !request.stream {
        let message = match reply {
            Reply::Text(text) => ChatMessage::assistant(Some(text), None),
            Reply::Stage {
                call: Some(call), ..
            } => ChatMessage::calling(ToolCall::new(call)),
            Reply::Stage {
                content,
                call: None,
            } => {
                let content = content.filter(|text| has_text(text));
                ChatMessage::assistant(
                    Some(content.unwrap_or_else(|| NO_STAGE_RESPONSE.into())),
                    None,
                )
            }
        };
        let body = ChatResponse {
            model: model.to_string(),
            created_at: now(),
            message: Some(message),
            done: true,
        };
        return Ok(Json(body).into_response());
    }

    let mut items = Vec::new();
    let (content, call) = match reply {
        Reply::Text(text) => (Some(text), None),
        Reply::Stage { content, call } => (content, call),
    };
    if let Some(content) = content.filter(|text| has_text(text)) {
        items.extend(text_pieces(&content).into_iter().map(|piece| match piece {
            Piece::Response(text) | Piece::Thinking(text) => ToolPiece::Content(text),
        }));
    }
    if let Some(call) = call {
        items.push(ToolPiece::Call(ToolCall::new(call)));
    }
    let (token_delay, tool_call_delay) = (state.config.token_delay, state.config.tool_call_delay);
    Ok(ndjson::<_, ChatResponse>(
        model.to_string(),
        items,
        move |item| match item {
            ToolPiece::Content(_) => token_delay,
            ToolPiece::Call(_) => tool_call_delay,
        },
    ))
}

/// Picks the scenario, then the stage for the newest message, then plans it.
fn reply(scenarios: &ScenarioSet<ToolScenario>, messages: &[IncomingMessage]) -> Reply {
    let Some(scenario) = find_scenario(scenarios, messages) else {
        return Reply::Text(supported_prompts(
            scenarios,
            UNSUPPORTED_PROMPT,
            NO_SCENARIOS,
        ));
    };
    let Some(stage) = current_stage(scenario, messages) else {
        return Reply::Text(format!(
            "This step for prompt \"{}\" is not configured yet. Please restart the conversation.",
            scenario.prompt
        ));
    };
    plan(scenario, stage, current_turn(messages))
}

/// The stage for the newest message with a role: the `user` stage after a user
/// message, the stage for that tool after a tool result, nothing otherwise.
fn current_stage<'a>(
    scenario: &'a ToolScenario,
    messages: &[IncomingMessage],
) -> Option<&'a Stage> {
    let latest = messages
        .iter()
        .rev()
        .find(|message| message.role.as_deref().is_some_and(has_text))?;
    if latest.has_role("tool") {
        let tool_name = latest.tool_name.as_deref().filter(|name| has_text(name))?;
        scenario.tool_stage(tool_name)
    } else if latest.has_role("user") {
        scenario.user_stage()
    } else {
        None
    }
}

/// The messages after the newest user message: the tool results that answer
/// the current question. The returned slice borrows from `messages`; with one
/// reference parameter, lifetime elision works that out.
fn current_turn(messages: &[IncomingMessage]) -> &[IncomingMessage] {
    match messages
        .iter()
        .rposition(|message| message.has_role("user"))
    {
        Some(user) => &messages[user + 1..],
        None => messages,
    }
}

/// What a stage says and which tool it calls. A call that needs a product from
/// an empty `list_products` result is skipped, and the scenario's grounded
/// answer is given instead.
fn plan(scenario: &ToolScenario, stage: &Stage, turn: &[IncomingMessage]) -> Reply {
    let content = || match &stage.grounded {
        Some(grounded) => Some(grounded::compose(grounded, turn)),
        None => stage.response.clone(),
    };
    let Some(template) = &stage.tool_call else {
        return Reply::Stage {
            content: content(),
            call: None,
        };
    };
    match grounded::resolve_arguments(&template.arguments, turn) {
        Some(arguments) => Reply::Stage {
            content: content(),
            call: Some(ToolCallFunction {
                name: template.name.clone(),
                arguments,
            }),
        },
        None => Reply::Stage {
            content: Some(grounded_answer(scenario, turn)),
            call: None,
        },
    }
}

/// The scenario's last grounded answer, composed from `turn`.
fn grounded_answer(scenario: &ToolScenario, turn: &[IncomingMessage]) -> String {
    scenario
        .stages
        .iter()
        .rev()
        .find_map(|stage| stage.grounded.as_ref())
        .map_or_else(
            || NO_MATCHING_PRODUCTS.into(),
            |grounded| grounded::compose(grounded, turn),
        )
}

/// One tool the mock knows, in Ollama's `tools` format.
#[derive(Debug, Serialize)]
pub struct ToolDefinition {
    pub function: ToolFunction,
}

#[derive(Debug, Serialize)]
pub struct ToolFunction {
    pub name: &'static str,
    pub description: &'static str,
    pub parameters: ToolParameters,
}

#[derive(Debug, Serialize)]
pub struct ToolParameters {
    /// `r#type` is a raw identifier: `type` is a keyword, and `r#` lets us use
    /// it as a field name anyway, so serde writes `"type"`.
    pub r#type: &'static str,
    /// A `BTreeMap` serializes in key order, so the output never changes.
    pub properties: BTreeMap<&'static str, ToolProperty>,
    #[serde(rename = "oneOf")]
    pub one_of: Vec<Requirement>,
}

#[derive(Debug, Serialize)]
pub struct ToolProperty {
    pub r#type: &'static str,
    pub description: &'static str,
}

#[derive(Debug, Serialize)]
pub struct Requirement {
    pub required: Vec<&'static str>,
}

/// Handles `GET /api/chat/tools/definitions`.
pub async fn definitions() -> Json<Vec<ToolDefinition>> {
    Json(tool_definitions())
}

/// The tools the backend implements, so a client can offer them to a model.
#[must_use]
pub fn tool_definitions() -> Vec<ToolDefinition> {
    let property = |r#type, description| ToolProperty {
        r#type,
        description,
    };
    vec![
        ToolDefinition {
            function: ToolFunction {
                name: PRODUCT_SNAPSHOT,
                description: "Return a trusted snapshot for a product so the assistant can cite real pricing/stock.",
                parameters: ToolParameters {
                    r#type: "object",
                    properties: BTreeMap::from([
                        (
                            "productId",
                            property("integer", "Numeric product id shown in the catalog."),
                        ),
                        (
                            "name",
                            property("string", "Exact product name when the id is unknown."),
                        ),
                    ]),
                    one_of: vec![
                        Requirement {
                            required: vec!["productId"],
                        },
                        Requirement {
                            required: vec!["name"],
                        },
                    ],
                },
            },
        },
        ToolDefinition {
            function: ToolFunction {
                name: LIST_PRODUCTS,
                description: "Return a lightweight catalog slice before calling get_product_snapshot for details.",
                parameters: ToolParameters {
                    r#type: "object",
                    properties: BTreeMap::from([
                        (
                            "offset",
                            property("integer", "Zero-based offset (default 0)."),
                        ),
                        (
                            "limit",
                            property("integer", "Number of products to fetch (default 25)."),
                        ),
                        (
                            "category",
                            property(
                                "string",
                                "Case-insensitive category filter, e.g., 'electronics'.",
                            ),
                        ),
                        (
                            "inStockOnly",
                            property(
                                "boolean",
                                "If true, only return products with stockQuantity > 0.",
                            ),
                        ),
                    ]),
                    one_of: Vec::new(),
                },
            },
        },
    ]
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use serde_json::json;

    use super::*;

    const SCENARIOS: &str = r#"{"scenarios": [{"name": "phones", "prompt": "Phones?", "stages": [
        {"trigger": "user", "toolCall": {"name": "list_products", "arguments": {"limit": 5}}},
        {"trigger": "tool", "toolName": "list_products", "response": "Looking closer.",
         "toolCall": {"name": "get_product_snapshot", "arguments": {"productId": "{{firstListedProductId}}"}}},
        {"trigger": "tool", "toolName": "get_product_snapshot",
         "grounded": {"listIntro": "We have:", "emptyAnswer": "No phones."}}
    ]}]}"#;

    fn scenarios() -> ScenarioSet<ToolScenario> {
        ScenarioSet::from_json(Path::new("test.json"), SCENARIOS).unwrap()
    }

    fn message(role: &str, content: &str, tool_name: Option<&str>) -> IncomingMessage {
        IncomingMessage {
            role: Some(role.into()),
            content: Some(content.into()),
            tool_name: tool_name.map(Into::into),
        }
    }

    fn user(content: &str) -> IncomingMessage {
        message("user", content, None)
    }

    fn tool(name: &str, content: &str) -> IncomingMessage {
        message("tool", content, Some(name))
    }

    fn call(name: &str, arguments: &Value) -> ToolCallFunction {
        ToolCallFunction {
            name: name.into(),
            arguments: arguments.as_object().unwrap().clone(),
        }
    }

    const PHONES: &str = r#"{"products": [{"id": 7, "name": "iPhone 15"}]}"#;

    #[test]
    fn calls_the_first_tool_for_the_prompt() {
        assert_eq!(
            reply(&scenarios(), &[user("phones?")]),
            Reply::Stage {
                content: None,
                call: Some(call("list_products", &json!({ "limit": 5 }))),
            }
        );
    }

    #[test]
    fn follows_a_tool_result_with_the_next_call_using_the_listed_id() {
        let messages = [
            user("Phones?"),
            message("assistant", "", None),
            tool("list_products", PHONES),
        ];

        assert_eq!(
            reply(&scenarios(), &messages),
            Reply::Stage {
                content: Some("Looking closer.".into()),
                call: Some(call("get_product_snapshot", &json!({ "productId": 7 }))),
            }
        );
    }

    #[test]
    fn answers_from_the_results_of_the_current_turn() {
        let messages = [
            user("Phones?"),
            tool("list_products", PHONES),
            tool(
                "get_product_snapshot",
                r#"{"name": "iPhone 15", "price": 999, "stockQuantity": 2}"#,
            ),
        ];

        assert_eq!(
            reply(&scenarios(), &messages),
            Reply::Stage {
                content: Some(
                    "We have: iPhone 15. Snapshot for iPhone 15: priced at $999.00 with 2 unit(s) in stock."
                        .into()
                ),
                call: None,
            }
        );
    }

    #[test]
    fn skips_a_call_that_needs_a_product_from_an_empty_list() {
        let messages = [
            user("Phones?"),
            tool("list_products", r#"{"products": []}"#),
        ];

        assert_eq!(
            reply(&scenarios(), &messages),
            Reply::Stage {
                content: Some("No phones.".into()),
                call: None,
            }
        );
    }

    #[test]
    fn ignores_tool_results_from_an_earlier_question() {
        let messages = [
            user("Phones?"),
            tool("list_products", PHONES),
            user("Phones?"),
        ];

        assert_eq!(current_turn(&messages).len(), 0);
        assert_eq!(current_turn(&messages[..2]).len(), 1);
    }

    #[test]
    fn explains_unknown_prompts_and_unconfigured_steps() {
        assert_eq!(
            reply(&scenarios(), &[user("Weather?")]),
            Reply::Text("Sorry, only these chat tool prompts are supported:\n- Phones?".into())
        );
        for latest in [tool("weather", "{}"), message("assistant", "Hi", None)] {
            assert_eq!(
                reply(&scenarios(), &[user("Phones?"), latest]),
                Reply::Text(
                    "This step for prompt \"Phones?\" is not configured yet. Please restart the conversation."
                        .into()
                )
            );
        }
    }

    #[test]
    fn gives_tool_calls_unique_ids() {
        let function = call("list_products", &json!({}));
        let (first, second) = (ToolCall::new(function.clone()), ToolCall::new(function));

        let uuid = first
            .id
            .strip_prefix("toolcall-")
            .expect("toolcall- prefix");
        assert!(Uuid::parse_str(uuid).is_ok(), "{}", first.id);
        assert_ne!(first.id, second.id);
    }

    #[test]
    fn defines_the_two_backend_tools() {
        let definitions = serde_json::to_value(tool_definitions()).unwrap();

        assert_eq!(definitions[0]["function"]["name"], "get_product_snapshot");
        assert_eq!(
            definitions[0]["function"]["parameters"]["oneOf"][1],
            json!({ "required": ["name"] })
        );
        assert_eq!(definitions[1]["function"]["name"], "list_products");
        assert_eq!(
            definitions[1]["function"]["parameters"]["properties"]["inStockOnly"]["type"],
            "boolean"
        );
    }

    #[test]
    fn lists_the_prompts_when_there_is_no_user_message() {
        assert_eq!(
            reply(&scenarios(), &[]),
            Reply::Text("Sorry, only these chat tool prompts are supported:\n- Phones?".into())
        );
        assert_eq!(
            reply(&ScenarioSet::default(), &[user("Phones?")]),
            Reply::Text(
                "Sorry, only these chat tool prompts are supported: (no tool prompts configured)"
                    .into()
            )
        );
    }

    #[test]
    fn matches_the_tool_name_of_a_result_ignoring_case() {
        let messages = [user("Phones?"), tool("LIST_PRODUCTS", PHONES)];

        assert!(matches!(
            reply(&scenarios(), &messages),
            Reply::Stage { call: Some(call), .. } if call.name == "get_product_snapshot"
        ));
    }

    #[test]
    fn treats_a_tool_result_without_a_tool_name_as_unconfigured() {
        for name in [None, Some("  ")] {
            let latest = IncomingMessage {
                role: Some("tool".into()),
                content: Some(PHONES.into()),
                tool_name: name.map(Into::into),
            };
            assert!(matches!(
                reply(&scenarios(), &[user("Phones?"), latest]),
                Reply::Text(text) if text.contains("is not configured yet")
            ));
        }
    }

    #[test]
    fn skips_messages_without_a_role_when_finding_the_stage() {
        let roleless = IncomingMessage {
            role: Some(" ".into()),
            content: Some("x".into()),
            tool_name: None,
        };

        assert!(matches!(
            reply(&scenarios(), &[user("Phones?"), roleless]),
            Reply::Stage { call: Some(call), .. } if call.name == "list_products"
        ));
    }

    #[test]
    fn treats_the_whole_history_as_the_turn_without_a_user_message() {
        let messages = [tool("list_products", PHONES), tool("list_products", "{}")];

        assert_eq!(current_turn(&messages).len(), 2);
    }

    const NO_GROUNDED: &str = r#"{"scenarios": [{"name": "n", "prompt": "Pick", "stages": [
        {"trigger": "user", "response": "Let me see.", "toolCall": {"name": "list_products"}},
        {"trigger": "tool", "toolName": "list_products",
         "toolCall": {"name": "get_product_snapshot", "arguments": {"productId": "{{firstListedProductId}}"}}}
    ]}]}"#;

    #[test]
    fn says_and_calls_in_one_stage() {
        let set = ScenarioSet::from_json(Path::new("test.json"), NO_GROUNDED).unwrap();

        assert_eq!(
            reply(&set, &[user("pick")]),
            Reply::Stage {
                content: Some("Let me see.".into()),
                call: Some(call("list_products", &json!({}))),
            }
        );
    }

    #[test]
    fn falls_back_to_a_fixed_answer_without_a_grounded_stage() {
        let set = ScenarioSet::from_json(Path::new("test.json"), NO_GROUNDED).unwrap();
        let messages = [user("Pick"), tool("list_products", r#"{"products": []}"#)];

        assert_eq!(
            reply(&set, &messages),
            Reply::Stage {
                content: Some("The catalog returned no matching products.".into()),
                call: None,
            }
        );
    }

    #[test]
    fn streams_content_tokens_and_tool_calls_as_assistant_messages() {
        let content =
            <ChatResponse as StreamedReply<ToolPiece>>::token("m", ToolPiece::Content("Hi".into()));
        let called = <ChatResponse as StreamedReply<ToolPiece>>::token(
            "m",
            ToolPiece::Call(ToolCall {
                id: "toolcall-1".into(),
                function: call("list_products", &json!({ "limit": 5 })),
            }),
        );
        let done = <ChatResponse as StreamedReply<ToolPiece>>::done("m");

        assert_eq!(
            serde_json::to_value(&content).unwrap()["message"],
            json!({"role": "assistant", "content": "Hi", "thinking": null, "tool_calls": [], "tool_name": null})
        );
        assert_eq!(
            serde_json::to_value(&called).unwrap()["message"],
            json!({
                "role": "assistant",
                "content": null,
                "thinking": null,
                "tool_calls": [{"id": "toolcall-1", "function": {"name": "list_products", "arguments": {"limit": 5}}}],
                "tool_name": null
            })
        );
        assert!(!content.done && !called.done);
        assert_eq!((done.message, done.done), (None, true));
    }

    #[test]
    fn writes_tool_definition_properties_in_key_order() {
        let definitions = serde_json::to_string(&tool_definitions()).unwrap();
        let order: Vec<usize> = ["\"category\"", "\"inStockOnly\"", "\"limit\"", "\"offset\""]
            .iter()
            .map(|key| definitions.find(key).unwrap())
            .collect();

        assert!(order.is_sorted(), "{definitions}");
        let value = serde_json::to_value(tool_definitions()).unwrap();
        assert_eq!(value[1]["function"]["parameters"]["oneOf"], json!([]));
        assert_eq!(value[0]["function"]["parameters"]["type"], "object");
    }
}
