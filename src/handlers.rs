//! `GET /api/version`, the one handler without a module of its own. Compare
//! with `OllamaMetadataController.java`.

use axum::{Json, extract::State};
use serde::Serialize;
use std::sync::Arc;

use crate::AppState;

/// Response of `GET /api/version`. `rename_all` gives us `mockModel` in JSON
/// while the Rust field stays `snake_case`.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VersionResponse {
    version: String,
    mock_model: String,
    timestamp: String,
}

/// Worked example (lesson 0): read shared state, return JSON.
pub async fn version(State(state): State<Arc<AppState>>) -> Json<VersionResponse> {
    Json(VersionResponse {
        version: state.config.version.clone(),
        mock_model: state.config.default_model.clone(),
        timestamp: crate::stream::now(),
    })
}
