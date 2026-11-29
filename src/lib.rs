//! Library half of the crate: `main.rs` only starts the server, so tests can
//! build the same `Router` and call it in memory.

pub mod chat;
pub mod config;
pub mod duration;
pub mod error;
pub mod generate;
mod handlers;
pub mod models;
pub mod scenarios;
pub mod stream;
pub mod tokens;

use axum::Router;
use axum::routing::{get, post};
use std::sync::Arc;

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

/// Builds the HTTP application. Each lesson adds a route here.
pub fn app(state: AppState) -> Router {
    Router::new()
        .route("/api/version", get(handlers::version))
        .route("/api/generate", post(generate::generate))
        .route("/api/chat", post(chat::chat))
        // TODO(lesson 6): .route("/api/chat/tools", post(handlers::chat_tools))
        //                 .route("/api/chat/tools/definitions", get(handlers::tool_definitions))
        .with_state(Arc::new(state))
}
