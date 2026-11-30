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

use axum::Router;
use axum::extract::DefaultBodyLimit;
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

/// The largest request body accepted; bigger ones get 413. This is axum's own
/// default, set explicitly so the limit is visible and tested. A long tool
/// conversation is a few kilobytes.
pub const MAX_BODY_BYTES: usize = 2 * 1024 * 1024;

/// Builds the HTTP application. Each lesson adds a route here.
pub fn app(state: AppState) -> Router {
    Router::new()
        .route("/api/version", get(handlers::version))
        .route("/api/generate", post(generate::generate))
        .route("/api/chat", post(chat::chat))
        .route("/api/chat/tools", post(tools::chat_tools))
        .route("/api/chat/tools/definitions", get(tools::definitions))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(Arc::new(state))
}
