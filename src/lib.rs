//! Library half of the crate: `main.rs` only starts the server, so tests can
//! build the same `Router` and call it in memory.

pub mod chat;
pub mod config;
pub mod duration;
pub mod error;
pub mod generate;
pub mod grounded;
mod handlers;
pub mod models;
pub mod nullable;
pub mod scenarios;
pub mod stream;
pub mod tokens;
pub mod tools;

use std::any::Any;
use std::sync::Arc;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use tower_http::catch_panic::CatchPanicLayer;

pub use config::Config;
pub use scenarios::Scenarios;

/// Everything the handlers share. It is read-only after startup, so an `Arc`
/// is enough: no `Mutex`, and cloning the state for each request is one
/// atomic increment.
#[derive(Debug, Default)]
pub struct AppState {
    pub config: Config,
    pub scenarios: Scenarios,
}

/// The largest request body accepted; bigger ones get 413. This is axum's own
/// default, set explicitly so the limit is visible and tested. A long tool
/// conversation is a few kilobytes.
pub const MAX_BODY_BYTES: usize = 2 * 1024 * 1024;

/// Builds the HTTP application with every route and the shared middleware.
pub fn app(state: AppState) -> Router {
    let routes = Router::new()
        .route("/api/version", get(handlers::version))
        .route("/api/generate", post(generate::generate))
        .route("/api/chat", post(chat::chat))
        .route("/api/chat/tools", post(tools::chat_tools))
        .route("/api/chat/tools/definitions", get(tools::definitions))
        .with_state(Arc::new(state));
    with_middleware(routes)
}

/// What every route gets, in a function of its own so a test can wrap a route
/// that panics. Each `layer` wraps everything above it, so `CatchPanicLayer`
/// is the outermost.
fn with_middleware(routes: Router) -> Router {
    routes
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        // The layer hands over the panic payload by value; `panic_response`
        // only reads it, so it takes a reference.
        .layer(CatchPanicLayer::custom(|panic: Box<dyn Any + Send>| {
            panic_response(panic.as_ref())
        }))
}

/// A handler panicked: log why and answer 500 with the usual error body. Without
/// this, hyper drops the connection and the client gets no response at all.
/// A panic while a stream is already being sent cannot become a 500 any more;
/// that connection still just ends.
fn panic_response(panic: &(dyn Any + Send)) -> Response {
    // `panic!("...")` carries a `&str`, `panic!("{x}")` a `String`.
    let reason = panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("unknown cause");
    tracing::error!("handler panicked: {reason}");
    error::ApiError::Internal("internal error in ollama-mock-rs".into()).into_response()
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    use super::*;

    #[tokio::test]
    async fn answers_500_with_an_error_body_when_a_handler_panics() {
        async fn broken() -> &'static str {
            panic!("broken on purpose")
        }
        let router = with_middleware(Router::new().route("/broken", get(broken)));

        let response = router
            .oneshot(Request::get("/broken").body(Body::empty()).unwrap())
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&bytes).unwrap(),
            serde_json::json!({ "error": "internal error in ollama-mock-rs" })
        );
    }
}
