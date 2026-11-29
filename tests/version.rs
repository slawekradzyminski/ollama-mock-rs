//! Integration test: calls the router in memory, no network needed.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use ollama_mock_rs::{AppState, Config, app};
use serde_json::Value;
use tower::ServiceExt; // gives Router::oneshot

#[tokio::test]
async fn version_returns_version_model_and_timestamp() {
    let state = AppState {
        config: Config {
            version: "0.0.1-test".into(),
            ..Config::default()
        },
        ..AppState::default()
    };

    let response = app(state)
        .oneshot(Request::get("/api/version").body(Body::empty()).unwrap())
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let json: Value = serde_json::from_slice(&bytes).unwrap();

    assert_eq!(json["version"], "0.0.1-test");
    assert_eq!(json["mockModel"], "qwen3.5:2b");
    assert!(json["timestamp"].as_str().is_some_and(|t| t.contains('T')));
}
