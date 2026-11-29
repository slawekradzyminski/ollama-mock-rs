//! Errors a handler can return, and how each one looks on the wire.

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;

/// An error answered with `{"error": "..."}`, the body real Ollama uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApiError {
    /// 400: the body is not valid JSON, has wrong types or misses a field.
    BadRequest(String),
    /// 404: the requested model is not one the mock serves.
    ModelNotFound(String),
    /// 415: the request has no `Content-Type: application/json`.
    UnsupportedMediaType(String),
    /// 501: a feature a later lesson adds.
    NotImplemented(&'static str),
}

impl ApiError {
    fn status(&self) -> StatusCode {
        match self {
            Self::BadRequest(_) => StatusCode::BAD_REQUEST,
            Self::ModelNotFound(_) => StatusCode::NOT_FOUND,
            Self::UnsupportedMediaType(_) => StatusCode::UNSUPPORTED_MEDIA_TYPE,
            Self::NotImplemented(_) => StatusCode::NOT_IMPLEMENTED,
        }
    }

    fn message(&self) -> String {
        match self {
            Self::BadRequest(message) | Self::UnsupportedMediaType(message) => message.clone(),
            Self::ModelNotFound(model) => format!("model '{model}' not found"),
            Self::NotImplemented(feature) => format!("{feature} is not implemented yet"),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status(), Json(json!({ "error": self.message() }))).into_response()
    }
}

/// Lets a handler write `let Json(body) = payload?;`. Axum answers a body with
/// wrong types with 422 by default; Ollama and the Java mock answer 400.
impl From<JsonRejection> for ApiError {
    fn from(rejection: JsonRejection) -> Self {
        match rejection {
            JsonRejection::MissingJsonContentType(_) => {
                Self::UnsupportedMediaType(rejection.body_text())
            }
            _ => Self::BadRequest(rejection.body_text()),
        }
    }
}
