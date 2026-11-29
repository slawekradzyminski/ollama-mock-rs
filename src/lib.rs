//! Library half of the crate: `main.rs` only starts the server, so tests can
//! build the same `Router` and call it in memory.

pub mod config;
mod handlers;
pub mod tokens;

use axum::{Router, routing::get};
use std::sync::Arc;

pub use config::Config;

/// Builds the HTTP application. Each lesson adds a route here.
pub fn app(config: Config) -> Router {
    let state = Arc::new(config);
    Router::new()
        .route("/api/version", get(handlers::version))
        // TODO(lesson 3): .route("/api/generate", post(handlers::generate))
        // TODO(lesson 5): .route("/api/chat", post(handlers::chat))
        // TODO(lesson 6): .route("/api/chat/tools", post(handlers::chat_tools))
        //                 .route("/api/chat/tools/definitions", get(handlers::tool_definitions))
        .with_state(state)
}
