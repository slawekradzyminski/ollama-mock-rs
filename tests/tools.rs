//! Tool calling over HTTP: a whole conversation, both endpoints, both modes,
//! checked against the Java mock 1.0.13.

mod common;

use std::time::Duration;

use axum::http::StatusCode;
use common::{json_request, post_json, post_ndjson, send, shipped_state};
use http_body_util::BodyExt;
use ollama_mock_rs::{AppState, Config, app};
use serde_json::{Value, json};
use tokio::time::Instant;
use tower::ServiceExt;

const IPHONES: &str = "What iphones do we have available? Tell me the details about them";
const TWO_STEP: &str =
    "Walk me through a two-step catalog lookup where you narrate between tool calls";
const LIST: &str = r#"{"products": [{"id": 7, "name": "iPhone 15"}, {"id": 9, "name": "iPhone 15 Pro", "price": 1199.5, "stockQuantity": 3}]}"#;
const SNAPSHOT: &str = r#"{"id": 7, "name": "iPhone 15", "price": 999, "stockQuantity": 12}"#;

fn fast_state() -> AppState {
    let mut state = shipped_state();
    state.config.token_delay = Duration::ZERO;
    state.config.tool_call_delay = Duration::ZERO;
    state
}

fn user(content: &str) -> Value {
    json!({ "role": "user", "content": content })
}

fn tool(name: &str, content: &str) -> Value {
    json!({ "role": "tool", "tool_name": name, "content": content })
}

fn single(messages: &[Value]) -> String {
    json!({ "model": "qwen3.5:2b", "messages": messages, "stream": false }).to_string()
}

fn streamed(messages: &[Value]) -> String {
    json!({ "model": "qwen3.5:2b", "messages": messages }).to_string()
}

/// The message's tool call, with its random id checked and removed.
fn tool_call(message: &Value) -> Value {
    let calls = message["tool_calls"].as_array().expect("tool_calls");
    assert_eq!(calls.len(), 1, "{message}");
    let mut call = calls[0].clone();
    let id = call
        .as_object_mut()
        .unwrap()
        .remove("id")
        .unwrap_or_default();
    assert!(
        id.as_str().is_some_and(|id| id.starts_with("toolcall-")),
        "{id}"
    );
    call
}

#[tokio::test]
async fn runs_a_whole_conversation_from_prompt_to_grounded_answer() {
    // 1. The prompt asks for the catalog.
    let (status, body) = post_json("/api/chat/tools", &single(&[user(IPHONES)])).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["done"], true);
    assert_eq!(body["message"]["content"], Value::Null);
    assert_eq!(
        tool_call(&body["message"]),
        json!({ "function": { "name": "list_products",
            "arguments": { "category": "electronics", "inStockOnly": true, "limit": 25 } } })
    );

    // 2. The catalog result leads to a snapshot of its first product.
    let turn = [
        user(IPHONES),
        json!({ "role": "assistant", "content": "" }),
        tool("list_products", LIST),
    ];
    let (_, body) = post_json("/api/chat/tools", &single(&turn)).await;
    assert_eq!(
        tool_call(&body["message"]),
        json!({ "function": { "name": "get_product_snapshot", "arguments": { "productId": 7 } } })
    );

    // 3. The snapshot result is answered from both results.
    let turn = [
        user(IPHONES),
        tool("list_products", LIST),
        tool("get_product_snapshot", SNAPSHOT),
    ];
    let (_, body) = post_json("/api/chat/tools", &single(&turn)).await;
    assert_eq!(
        body["message"],
        json!({
            "role": "assistant",
            "content": "According to the catalog, these electronics are in stock: iPhone 15 and \
                iPhone 15 Pro ($1199.50, 3 in stock). Snapshot for iPhone 15: priced at $999.00 \
                with 12 unit(s) in stock.",
            "thinking": null, "tool_calls": [], "tool_name": null,
        })
    );
}

#[tokio::test]
async fn answers_at_once_when_the_catalog_is_empty() {
    let turn = [user(IPHONES), tool("list_products", r#"{"products": []}"#)];

    let (_, body) = post_json("/api/chat/tools", &single(&turn)).await;

    assert_eq!(
        body["message"]["content"],
        "The catalog has no in-stock electronics right now, so there are no iPhones to describe."
    );
    assert_eq!(body["message"]["tool_calls"], json!([]));
}

#[tokio::test]
async fn serves_the_tool_flow_only_under_api() {
    let (status, body) = post_json("/api/chat/tools", &single(&[user(IPHONES)])).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        tool_call(&body["message"])["function"]["name"],
        "list_products"
    );

    let request = json_request("/chat/tools", &single(&[user(IPHONES)]));
    let response = app(shipped_state()).oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn explains_unknown_prompts_and_unconfigured_steps() {
    let (_, unknown) = post_json("/api/chat/tools", &single(&[user("nope")])).await;
    let (_, step) = post_json(
        "/api/chat/tools",
        &single(&[user(IPHONES), tool("weather", "{}")]),
    )
    .await;

    let unknown = unknown["message"]["content"].as_str().unwrap();
    assert!(
        unknown.starts_with("Sorry, only these chat tool prompts are supported:\n- What iphones")
    );
    assert_eq!(unknown.lines().count(), 8, "{unknown}");
    assert_eq!(
        step["message"]["content"],
        format!(
            "This step for prompt \"{IPHONES}\" is not configured yet. Please restart the conversation."
        )
    );
}

#[tokio::test]
async fn answers_404_for_an_unknown_model() {
    let (status, body) = post_json("/api/chat/tools", r#"{"model": "m", "messages": []}"#).await;

    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body, json!({ "error": "model 'm' not found" }));
}

#[tokio::test]
async fn streams_the_narration_tokens_then_the_tool_call() {
    let turn = [user(TWO_STEP), tool("list_products", LIST)];

    let reply = post_ndjson(fast_state(), "/api/chat/tools", &streamed(&turn)).await;

    assert_eq!(reply.content_type, "application/x-ndjson");
    let (done, rest) = reply.lines.split_last().unwrap();
    let (call, tokens) = rest.split_last().unwrap();
    assert_eq!(done["done"], true);
    assert_eq!(done["message"], Value::Null);
    assert_eq!(
        tool_call(&call["message"])["function"],
        json!({ "name": "get_product_snapshot", "arguments": { "productId": 7 } })
    );
    let narration: String = tokens
        .iter()
        .map(|line| line["message"]["content"].as_str().unwrap())
        .collect();
    assert!(
        narration.starts_with("Got the catalog slice first."),
        "{narration}"
    );
    assert!(
        tokens
            .iter()
            .all(|line| line["message"]["tool_calls"] == json!([]))
    );
}

#[tokio::test]
async fn lists_the_tool_definitions() {
    let request = axum::http::Request::get("/api/chat/tools/definitions")
        .body(axum::body::Body::empty())
        .unwrap();

    let (status, body) = send(shipped_state(), request).await;

    assert_eq!(status, StatusCode::OK);
    let names: Vec<&str> = body
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["get_product_snapshot", "list_products"]);
}

/// Content tokens wait `token_delay`, a tool call waits `tool_call_delay`.
#[tokio::test(start_paused = true)]
async fn waits_longer_before_a_tool_call_than_before_a_token() {
    let (token, call) = (Duration::from_millis(50), Duration::from_secs(1));
    let state = AppState {
        config: Config {
            token_delay: token,
            tool_call_delay: call,
            ..Config::default()
        },
        ..shipped_state()
    };
    let request = json_request(
        "/api/chat/tools",
        &streamed(&[user(TWO_STEP), tool("list_products", LIST)]),
    );
    let start = Instant::now();
    let mut body = app(state).oneshot(request).await.unwrap().into_body();

    let mut arrivals = Vec::new();
    while let Some(frame) = body.frame().await {
        let line: Value = serde_json::from_slice(&frame.unwrap().into_data().unwrap()).unwrap();
        arrivals.push((start.elapsed(), line));
    }

    let tokens = u32::try_from(arrivals.len() - 2).unwrap();
    let (call_at, call_line) = &arrivals[arrivals.len() - 2];
    let (done_at, _) = &arrivals[arrivals.len() - 1];
    assert!(call_line["message"]["tool_calls"][0].is_object());
    assert_eq!(arrivals[0].0, token);
    assert_eq!(*call_at, token * tokens + call);
    assert_eq!(done_at, call_at, "no delay before done");
}
