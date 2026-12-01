//! Request validation of the chat endpoints: the error statuses and bodies a
//! client sees before any reply is produced.

mod common;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::{post_json, send, shipped_state};
use serde_json::json;

const CHAT_PATHS: [&str; 2] = ["/api/chat", "/api/chat/tools"];

#[tokio::test]
async fn answers_400_for_malformed_json_and_wrong_types() {
    for path in CHAT_PATHS {
        for body in [
            "not json",
            r#"{"messages": "hi"}"#,
            r#"{"stream": "no"}"#,
            r#"{"messages": [{"role": 1}]}"#,
        ] {
            let (status, json) = post_json(path, body).await;

            assert_eq!(status, StatusCode::BAD_REQUEST, "{path} {body}");
            assert!(json["error"].is_string(), "{json}");
        }
    }
}

#[tokio::test]
async fn answers_415_without_a_json_content_type() {
    for path in CHAT_PATHS {
        let request = Request::post(path)
            .header("content-type", "text/plain")
            .body(Body::from("{}"))
            .unwrap();

        let (status, json) = send(shipped_state(), request).await;

        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE, "{path}");
        assert!(json["error"].is_string(), "{json}");
    }
}

#[tokio::test]
async fn answers_404_for_an_unknown_model_even_with_tools() {
    let body = json!({
        "model": "gpt-4",
        "stream": false,
        "tools": [{"type": "function"}],
        "messages": [{"role": "user", "content": "hi"}]
    })
    .to_string();

    let (status, json) = post_json("/api/chat", &body).await;

    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(json, json!({ "error": "model 'gpt-4' not found" }));
}

#[tokio::test]
async fn uses_the_default_model_for_a_blank_one() {
    for path in CHAT_PATHS {
        let body = json!({ "model": "  ", "stream": false, "messages": [] }).to_string();

        let (status, json) = post_json(path, &body).await;

        assert_eq!(status, StatusCode::OK, "{path}");
        assert_eq!(json["model"], "qwen3.5:2b", "{path}");
        assert_eq!(json["done"], true, "{path}");
    }
}

#[tokio::test]
async fn generate_rejects_a_whitespace_only_prompt() {
    let (status, json) = post_json(
        "/api/generate",
        r#"{"model": "qwen3.5:2b", "prompt": " \n\t "}"#,
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json, json!({ "error": "prompt is required" }));
}
