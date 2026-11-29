//! `POST /api/generate` streaming NDJSON, the default.

mod common;

use std::time::Duration;

use axum::http::StatusCode;
use common::{Streamed, joined, json_request, post_json, post_ndjson, shipped_state};
use http_body_util::BodyExt;
use ollama_mock_rs::scenarios::Chunk;
use ollama_mock_rs::{AppState, Config, app};
use serde_json::{Value, json};
use tokio::time::Instant;
use tower::ServiceExt;

const RELEASE_PLAN: &str = "Summarize the release plan";
const DEMO: &str = "Walk me through the streaming demo for /api/generate";

/// The shipped server without token delays, so tests run instantly.
fn fast_state() -> AppState {
    let mut state = shipped_state();
    state.config.token_delay = Duration::ZERO;
    state
}

async fn stream(body: Value) -> Streamed {
    post_ndjson(fast_state(), "/api/generate", &body.to_string()).await
}

/// What the scenario's chunks of one kind say, joined in order.
fn scenario_text(prompt: &str, thinking: bool) -> String {
    let state = shipped_state();
    let scenario = state.scenarios.generate.find(prompt).expect("scenario");
    scenario
        .chunks
        .iter()
        .filter_map(|chunk| match chunk {
            Chunk::Thinking(text) if thinking => Some(text.as_str()),
            Chunk::Response(text) if !thinking => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn streams_ndjson_by_default_and_ends_with_one_done_object() {
    let reply = stream(json!({ "model": "qwen3.5:2b", "prompt": DEMO })).await;

    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.content_type, "application/x-ndjson");
    assert!(
        reply.lines.len() > 50,
        "one line per token: {}",
        reply.lines.len()
    );

    let (last, tokens) = reply.lines.split_last().unwrap();
    assert!(tokens.iter().all(|line| line["done"] == false));
    let mut last = last.clone();
    assert!(
        last["created_at"]
            .take()
            .as_str()
            .is_some_and(|t| t.ends_with('Z'))
    );
    assert_eq!(
        last,
        json!({
            "model": "qwen3.5:2b", "created_at": null, "response": null, "thinking": null,
            "done": true, "context": null, "total_duration": null,
        })
    );
}

#[tokio::test]
async fn streams_every_response_chunk_without_losing_a_character() {
    let reply = stream(json!({ "model": "qwen3.5:2b", "prompt": DEMO })).await;

    assert_eq!(joined(&reply.lines, "response"), scenario_text(DEMO, false));
    assert_eq!(joined(&reply.lines, "thinking"), "");
}

#[tokio::test]
async fn sends_realistic_tokens() {
    let reply = stream(json!({ "model": "qwen3.5:2b", "prompt": RELEASE_PLAN })).await;

    let first: Vec<&str> = reply.lines[..4]
        .iter()
        .map(|line| line["response"].as_str().unwrap())
        .collect();
    assert_eq!(first, ["Release", " plan", ":", " qwen"]);
}

#[tokio::test]
async fn streams_thinking_before_the_answer_when_asked() {
    let reply =
        stream(json!({ "model": "qwen3.5:2b", "prompt": RELEASE_PLAN, "think": true })).await;

    assert_eq!(
        joined(&reply.lines, "thinking"),
        scenario_text(RELEASE_PLAN, true)
    );
    assert_eq!(
        joined(&reply.lines, "response"),
        scenario_text(RELEASE_PLAN, false)
    );
    let first_answer = reply
        .lines
        .iter()
        .position(|line| line["response"].is_string())
        .unwrap();
    assert!(
        reply.lines[..first_answer]
            .iter()
            .all(|line| line["thinking"].is_string())
    );
    assert!(
        reply
            .lines
            .iter()
            .all(|line| line["response"].is_null() || line["thinking"].is_null()),
        "a line carries thinking or response, never both"
    );
}

#[tokio::test]
async fn streams_the_same_text_the_non_streamed_reply_has_for_an_unknown_prompt() {
    let request = json!({ "model": "qwen3.5:2b", "prompt": "nope" });
    let reply = stream(request.clone()).await;
    let mut single = request;
    single["stream"] = json!(false);

    let (_, whole) = post_json("/api/generate", &single.to_string()).await;

    assert_eq!(
        joined(&reply.lines, "response"),
        whole["response"].as_str().unwrap()
    );
}

#[tokio::test]
async fn answers_errors_as_plain_json_before_any_stream() {
    let (status, body) = post_json("/api/generate", r#"{"model": "m", "prompt": "x"}"#).await;

    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body, json!({ "error": "model 'm' not found" }));
}

/// With a paused clock, `sleep` returns as soon as nothing else can run, and
/// `Instant` moves by exactly the slept time. So this checks real timing
/// without waiting for it.
#[tokio::test(start_paused = true)]
async fn sends_each_token_after_the_token_delay_and_the_end_at_once() {
    let delay = Duration::from_millis(50);
    let state = AppState {
        config: Config {
            token_delay: delay,
            ..Config::default()
        },
        ..shipped_state()
    };
    let request = json_request(
        "/api/generate",
        &json!({ "model": "qwen3.5:2b", "prompt": RELEASE_PLAN }).to_string(),
    );
    let start = Instant::now();
    let mut body = app(state).oneshot(request).await.unwrap().into_body();

    // Read the body frame by frame, the way a client sees it arrive.
    let mut arrivals = Vec::new();
    while let Some(frame) = body.frame().await {
        let bytes = frame.unwrap().into_data().unwrap();
        let line: Value = serde_json::from_slice(&bytes).unwrap();
        arrivals.push((start.elapsed(), line["done"] == true));
    }

    let tokens = arrivals.len() - 1;
    for (index, &(elapsed, done)) in arrivals[..tokens].iter().enumerate() {
        assert_eq!(
            elapsed,
            delay * u32::try_from(index + 1).unwrap(),
            "token {index}"
        );
        assert!(!done);
    }
    let (elapsed, done) = arrivals[tokens];
    assert_eq!(
        elapsed,
        delay * u32::try_from(tokens).unwrap(),
        "no delay before done"
    );
    assert!(done);
}
