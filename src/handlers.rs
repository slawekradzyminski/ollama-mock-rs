//! HTTP handlers. Compare with `OllamaMetadataController.java`.

use axum::{Json, extract::State};
use serde::Serialize;
use std::sync::Arc;

use crate::Config;

/// Response of `GET /api/version`. `rename_all` gives us `mockModel` in JSON
/// while the Rust field stays snake_case.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VersionResponse {
    version: String,
    mock_model: String,
    timestamp: String,
}

/// Worked example (lesson 0): read shared state, return JSON.
pub async fn version(State(config): State<Arc<Config>>) -> Json<VersionResponse> {
    Json(VersionResponse {
        version: config.version.clone(),
        mock_model: config.default_model.clone(),
        timestamp: chrono::Local::now().to_rfc3339(),
    })
}
