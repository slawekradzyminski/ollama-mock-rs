//! Helpers shared by the integration tests. Each file in `tests/` is its own
//! crate, so shared code lives in `tests/common/mod.rs`: a file directly in
//! `tests/` would be compiled as one more (empty) test crate.

// `allow`, not `expect`: each test crate uses only some of the helpers, so
// the lint fires in some crates and not in others.
#![allow(dead_code)]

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

/// A `POST path` request with a JSON body.
pub fn json_request(path: &str, body: &str) -> Request<Body> {
    Request::post(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_owned()))
        .unwrap()
}

/// `POST path` with a JSON body, against the shipped server.
pub async fn post_json(path: &str, body: &str) -> (StatusCode, Value) {
    send(shipped_state(), json_request(path, body)).await
}

/// A streamed reply: status, content type and every NDJSON line parsed.
pub struct Streamed {
    pub status: StatusCode,
    pub content_type: String,
    pub lines: Vec<Value>,
}

/// `POST path` and read the whole NDJSON body.
pub async fn post_ndjson(state: AppState, path: &str, body: &str) -> Streamed {
    let response = app(state)
        .oneshot(json_request(path, body))
        .await
        .expect("router never fails");
    let status = response.status();
    let content_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .map_or_default(|value| value.to_str().unwrap().to_owned());
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).expect("UTF-8 body");
    assert!(
        text.ends_with('\n'),
        "every line ends with a newline: {text:?}"
    );
    let lines = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap_or_else(|_| panic!("not JSON: {line}")))
        .collect();
    Streamed {
        status,
        content_type,
        lines,
    }
}

/// Joins one text field (`response` or `thinking`) of every streamed line.
pub fn joined(lines: &[Value], field: &str) -> String {
    lines
        .iter()
        .filter_map(|line| line[field].as_str())
        .collect()
}
