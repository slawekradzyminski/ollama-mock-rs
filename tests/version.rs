//! Integration test: calls the router in memory, no network needed.

mod common;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use ollama_mock_rs::{AppState, Config};

#[tokio::test]
async fn version_returns_version_model_and_timestamp() {
    let state = AppState {
        config: Config {
            version: "0.0.1-test".into(),
            ..Config::default()
        },
        ..AppState::default()
    };

    let (status, json) = common::send(
        state,
        Request::get("/api/version").body(Body::empty()).unwrap(),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["version"], "0.0.1-test");
    assert_eq!(json["mockModel"], "qwen3.5:2b");
    assert!(json["timestamp"].as_str().is_some_and(|t| t.ends_with('Z')));
}
