//! Helpers shared by the integration tests. Each file in `tests/` is its own
//! crate, so shared code lives in `tests/common/mod.rs`: a file directly in
//! `tests/` would be compiled as one more (empty) test crate.

#![allow(dead_code)] // each test crate uses only some of the helpers

use std::path::Path;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use ollama_mock_rs::{AppState, Config, Scenarios, app};
use serde_json::Value;
use tower::ServiceExt;

/// The server as it ships: default config and the real `scenarios/` directory.
pub fn shipped_state() -> AppState {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("scenarios");
    AppState {
        config: Config::default(),
        scenarios: Scenarios::load(&dir).expect("shipped scenarios are valid"),
    }
}

/// Sends one request to a fresh router and returns the status and JSON body.
pub async fn send(state: AppState, request: Request<Body>) -> (StatusCode, Value) {
    let response = app(state)
        .oneshot(request)
        .await
        .expect("router never fails");
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let body = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| panic!("not JSON: {}", String::from_utf8_lossy(&bytes)));
    (status, body)
}

/// `POST path` with a JSON body, against the shipped server.
pub async fn post_json(path: &str, body: &str) -> (StatusCode, Value) {
    let request = Request::post(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_owned()))
        .unwrap();
    send(shipped_state(), request).await
}
