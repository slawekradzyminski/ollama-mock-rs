//! `POST /api/chat` without tools, checked against the Java mock 1.0.13.

mod common;

use std::time::Duration;

use axum::http::StatusCode;
use common::{post_json, post_ndjson, shipped_state};
use ollama_mock_rs::AppState;
use ollama_mock_rs::scenarios::Chunk;
use serde_json::{Value, json};

const STATUS: &str = "Give me a quick status update on the Ollama mock";
const TIMELINE: &str = "Narrate the full streaming timeline for this mock";
const SUPPORTED: &str = "Sorry, only these chat prompts are supported:\n\
    - Give me a quick status update on the Ollama mock\n\
    - How do I switch the backend to this mock?\n\
    - What limitations should I expect from the mock?\n\
    - Narrate the full streaming timeline for this mock";

fn fast_state() -> AppState {
    let mut state = shipped_state();
    state.config.token_delay = Duration::ZERO;
    state
}

fn ask(prompt: &str) -> Value {
    json!({ "model": "qwen3.5:2b", "messages": [{ "role": "user", "content": prompt }] })
}

fn single(mut request: Value) -> String {
    request["stream"] = json!(false);
    request.to_string()
}

/// The scenario's chunks of one kind, as `(joined directly, joined with blank lines)`.
fn scenario_text(prompt: &str, thinking: bool) -> (String, String) {
    let state = shipped_state();
    let scenario = state.scenarios.dialog.find(prompt).expect("scenario");
    let parts: Vec<&str> = scenario
        .chunks
        .iter()
        .filter_map(|chunk| match chunk {
            Chunk::Thinking(text) if thinking => Some(text.as_str()),
            Chunk::Response(text) if !thinking => Some(text.as_str()),
            _ => None,
        })
        .collect();
    (parts.concat(), parts.join("\n\n"))
}

fn joined(lines: &[Value], field: &str) -> String {
    lines
        .iter()
        .filter_map(|line| line["message"][field].as_str())
        .collect()
}

fn without_created_at(mut body: Value) -> Value {
    assert!(
        body["created_at"]
            .take()
            .as_str()
            .is_some_and(|t| t.ends_with('Z'))
    );
    body
}

#[tokio::test]
async fn answers_a_known_prompt_with_every_response_chunk() {
    let (status, body) = post_json("/api/chat", &single(ask(TIMELINE))).await;
    let (_, expected) = scenario_text(TIMELINE, false);

    assert_eq!(status, StatusCode::OK);
    assert!(expected.contains("\n\n"), "the timeline has several chunks");
    assert_eq!(
        without_created_at(body),
        json!({
            "model": "qwen3.5:2b",
            "created_at": null,
            "message": {
                "role": "assistant", "content": expected, "thinking": null,
                "tool_calls": [], "tool_name": null,
            },
            "done": true,
        })
    );
}

#[tokio::test]
async fn includes_the_thinking_only_when_asked() {
    let mut request = ask(STATUS);
    request["think"] = json!(true);

    let (_, with) = post_json("/api/chat", &single(request)).await;
    let (_, without) = post_json("/api/chat", &single(ask(STATUS))).await;

    assert_eq!(with["message"]["thinking"], scenario_text(STATUS, true).1);
    assert_eq!(without["message"]["thinking"], Value::Null);
    assert_eq!(with["message"]["content"], without["message"]["content"]);
}

#[tokio::test]
async fn uses_the_default_model_and_lists_prompts_when_nothing_matches() {
    for body in [
        json!({ "stream": false }),
        json!({ "messages": [], "stream": false }),
    ] {
        let (status, json) = post_json("/api/chat", &body.to_string()).await;

        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(json["model"], "qwen3.5:2b");
        assert_eq!(json["message"]["content"], SUPPORTED);
    }
}

#[tokio::test]
async fn answers_a_follow_up_with_the_last_known_prompt() {
    let history = json!({
        "messages": [
            { "role": "user", "content": STATUS },
            { "role": "assistant", "content": "The Ollama mock is up." },
            { "role": "user", "content": "And what else?" },
        ],
        "stream": false,
    });

    let (_, body) = post_json("/api/chat", &history.to_string()).await;

    assert_eq!(body["message"]["content"], scenario_text(STATUS, false).1);
}

#[tokio::test]
async fn answers_404_for_an_unknown_model() {
    let (status, body) = post_json("/api/chat", r#"{"model": "m", "messages": []}"#).await;

    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body, json!({ "error": "model 'm' not found" }));
}

#[tokio::test]
async fn hands_requests_with_tools_to_the_tool_flow() {
    let request = json!({
        "messages": [{ "role": "user", "content": "What Beauty products do we have available?" }],
        "tools": [{ "type": "function", "function": { "name": "list_products" } }],
        "stream": false,
    });

    let (status, body) = post_json("/api/chat", &request.to_string()).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body["message"]["tool_calls"][0]["function"]["name"],
        "list_products"
    );
}

#[tokio::test]
async fn streams_the_reply_as_assistant_messages_and_ends_with_a_bare_done_line() {
    let reply = post_ndjson(fast_state(), "/api/chat", &ask(TIMELINE).to_string()).await;

    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.content_type, "application/x-ndjson");
    let (last, tokens) = reply.lines.split_last().unwrap();
    assert!(tokens.iter().all(|line| line["done"] == false
        && line["message"]["role"] == "assistant"
        && line["message"]["tool_calls"] == json!([])));
    assert_eq!(
        without_created_at(last.clone()),
        json!({ "model": "qwen3.5:2b", "created_at": null, "message": null, "done": true })
    );
    // Streamed tokens join without the blank lines the single reply adds.
    assert_eq!(
        joined(&reply.lines, "content"),
        scenario_text(TIMELINE, false).0
    );
}

#[tokio::test]
async fn streams_thinking_before_the_answer_when_asked() {
    let mut request = ask(STATUS);
    request["think"] = json!(true);

    let reply = post_ndjson(fast_state(), "/api/chat", &request.to_string()).await;

    assert_eq!(
        joined(&reply.lines, "thinking"),
        scenario_text(STATUS, true).0
    );
    assert_eq!(
        joined(&reply.lines, "content"),
        scenario_text(STATUS, false).0
    );
    let first_answer = reply
        .lines
        .iter()
        .position(|line| line["message"]["content"].is_string())
        .unwrap();
    assert!(
        reply.lines[..first_answer]
            .iter()
            .all(|line| line["message"]["thinking"].is_string())
    );
}

#[tokio::test]
async fn streams_the_supported_prompts_for_an_unknown_one() {
    let reply = post_ndjson(fast_state(), "/api/chat", &ask("nope").to_string()).await;

    assert_eq!(joined(&reply.lines, "content"), SUPPORTED);
}

/// What the awesome-localstack backend actually sends: every unset field is `null`.
#[tokio::test]
async fn accepts_the_backends_null_fields() {
    let request = json!({
        "model": "qwen3.5:2b",
        "messages": [{ "role": "user", "content": STATUS, "thinking": null, "tool_calls": null, "tool_name": null }],
        "tools": null, "think": null, "stream": null, "options": null,
    });

    let reply = post_ndjson(fast_state(), "/api/chat", &request.to_string()).await;

    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(
        joined(&reply.lines, "content"),
        scenario_text(STATUS, false).0
    );
}
