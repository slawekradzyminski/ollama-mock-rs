//! `POST /api/generate` with `"stream": false`, checked against what the Java mock
//! 1.0.13 answers for the same requests.

mod common;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::{post_json, send, shipped_state};
use serde_json::{Value, json};

const QUOTE: &str = "Keep shipping mock services — momentum beats perfection.";

fn without_created_at(mut body: Value) -> Value {
    let created_at = body["created_at"].take();
    assert!(
        created_at.as_str().is_some_and(|time| time.ends_with('Z')),
        "created_at: {created_at}"
    );
    body
}

#[tokio::test]
async fn answers_a_known_prompt_with_its_final_response() {
    let (status, body) = post_json(
        "/api/generate",
        r#"{"model": "qwen3.5:2b", "prompt": "Provide a motivational quote", "stream": false}"#,
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        without_created_at(body),
        json!({
            "model": "qwen3.5:2b",
            "created_at": null,
            "response": QUOTE,
            "thinking": null,
            "done": true,
            "context": null,
            "total_duration": null,
        })
    );
}

#[tokio::test]
async fn matches_prompts_ignoring_case_and_whitespace() {
    let (_, body) = post_json(
        "/api/generate",
        r#"{"model": "qwen3.5:2b", "prompt": "  PROVIDE a motivational quote\n", "stream": false}"#,
    )
    .await;

    assert_eq!(body["response"], QUOTE);
}

#[tokio::test]
async fn includes_the_thinking_only_when_asked() {
    let request = |think: bool| {
        format!(
            r#"{{"model": "qwen3.5:2b", "prompt": "Summarize the release plan", "stream": false, "think": {think}}}"#
        )
    };

    let (_, with) = post_json("/api/generate", &request(true)).await;
    let (_, without) = post_json("/api/generate", &request(false)).await;

    assert!(
        with["thinking"]
            .as_str()
            .is_some_and(|t| t.starts_with("Reviewing"))
    );
    assert_eq!(without["thinking"], Value::Null);
    assert_eq!(with["response"], without["response"]);
}

#[tokio::test]
async fn lists_the_supported_prompts_for_an_unknown_one() {
    let (status, body) = post_json(
        "/api/generate",
        r#"{"model": "qwen3.5:2b", "prompt": "nope", "stream": false}"#,
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["done"], true);
    assert_eq!(
        body["response"],
        "Sorry, only these prompts are supported for this endpoint:\n\
         - Summarize the release plan\n\
         - Provide a motivational quote\n\
         - Walk me through the streaming demo for /api/generate"
    );
}

#[tokio::test]
async fn accepts_extra_models_and_echoes_the_name_as_sent() {
    for model in ["QWEN3.5:2B", "hf.co/unsloth/Qwen3.5-2B-GGUF:Q4_K_M"] {
        let body = format!(
            r#"{{"model": "{model}", "prompt": "Provide a motivational quote", "stream": false}}"#
        );

        let (status, json) = post_json("/api/generate", &body).await;

        assert_eq!(status, StatusCode::OK, "{model}");
        assert_eq!(json["model"], model);
    }
}

#[tokio::test]
async fn answers_404_for_an_unknown_model() {
    let (status, body) = post_json(
        "/api/generate",
        r#"{"model": "m", "prompt": "nope", "stream": false}"#,
    )
    .await;

    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body, json!({ "error": "model 'm' not found" }));
}

#[tokio::test]
async fn requires_a_model_and_a_prompt() {
    for (body, message) in [
        (
            r#"{"prompt": "Provide a motivational quote", "stream": false}"#,
            "model is required",
        ),
        (
            r#"{"model": " ", "prompt": "x", "stream": false}"#,
            "model is required",
        ),
        (
            r#"{"model": "qwen3.5:2b", "prompt": "  ", "stream": false}"#,
            "prompt is required",
        ),
    ] {
        let (status, json) = post_json("/api/generate", body).await;

        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(json, json!({ "error": message }), "{body}");
    }
}

#[tokio::test]
async fn answers_400_for_malformed_json_and_wrong_types() {
    for body in [
        "not json",
        r#"{"model": "m", "prompt": "x", "stream": "no"}"#,
    ] {
        let (status, json) = post_json("/api/generate", body).await;

        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(json["error"].is_string(), "{json}");
    }
}

#[tokio::test]
async fn answers_415_without_a_json_content_type() {
    let request = Request::post("/api/generate")
        .body(Body::from(r#"{"model": "qwen3.5:2b", "prompt": "x"}"#))
        .unwrap();

    let (status, json) = send(shipped_state(), request).await;

    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert!(json["error"].is_string(), "{json}");
}

#[tokio::test]
async fn answers_413_for_a_body_over_the_limit() {
    let at_limit = |extra: usize| {
        let template = r#"{"model": "qwen3.5:2b", "stream": false, "prompt": ""}"#;
        let padding = "x".repeat(ollama_mock_rs::MAX_BODY_BYTES - template.len() + extra);
        template.replace(r#""prompt": """#, &format!(r#""prompt": "{padding}""#))
    };

    let (status, _) = post_json("/api/generate", &at_limit(0)).await;
    assert_eq!(status, StatusCode::OK);

    for path in ["/api/generate", "/api/chat", "/api/chat/tools"] {
        let (status, json) = post_json(path, &at_limit(1)).await;

        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{path}");
        assert!(json["error"].is_string(), "{json}");
    }
}

#[tokio::test]
async fn ignores_fields_the_mock_does_not_use() {
    let (status, body) = post_json(
        "/api/generate",
        r#"{"model": "qwen3.5:2b", "prompt": "Provide a motivational quote", "stream": false,
            "options": {"temperature": 0.2}, "system": "Be brief.", "keep_alive": "5m"}"#,
    )
    .await;

    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["response"], QUOTE);
}

/// Jackson clients, such as the backend, send unset fields as `null`.
#[tokio::test]
async fn treats_null_fields_like_missing_ones() {
    let (status, body) = post_json(
        "/api/generate",
        r#"{"model": "qwen3.5:2b", "prompt": "Provide a motivational quote", "stream": false,
            "think": null, "options": null}"#,
    )
    .await;

    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["response"], QUOTE);
    let (status, body) = post_json(
        "/api/generate",
        r#"{"model": null, "prompt": "x", "stream": false}"#,
    )
    .await;
    assert_eq!(
        (status, body),
        (
            StatusCode::BAD_REQUEST,
            json!({ "error": "model is required" })
        )
    );
}
