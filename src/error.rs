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
    /// 413: the body is larger than [`crate::MAX_BODY_BYTES`].
    PayloadTooLarge(String),
    /// 415: the request has no `Content-Type: application/json`.
    UnsupportedMediaType(String),
    /// 500: a handler panicked, a bug in the mock.
    Internal(String),
}

impl ApiError {
    fn status(&self) -> StatusCode {
        match self {
            Self::BadRequest(_) => StatusCode::BAD_REQUEST,
            Self::ModelNotFound(_) => StatusCode::NOT_FOUND,
            Self::PayloadTooLarge(_) => StatusCode::PAYLOAD_TOO_LARGE,
            Self::UnsupportedMediaType(_) => StatusCode::UNSUPPORTED_MEDIA_TYPE,
            Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    fn message(&self) -> String {
        match self {
            Self::BadRequest(message)
            | Self::PayloadTooLarge(message)
            | Self::UnsupportedMediaType(message)
            | Self::Internal(message) => message.clone(),
            Self::ModelNotFound(model) => format!("model '{model}' not found"),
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
///
/// The status axum picked tells the cases apart. Matching on it is simpler than
/// matching the nested rejection enums: a body over the limit arrives as
/// `JsonRejection::BytesRejection(FailedToBufferBody(LengthLimitError))`.
impl From<JsonRejection> for ApiError {
    fn from(rejection: JsonRejection) -> Self {
        let message = rejection.body_text();
        match rejection.status() {
            StatusCode::UNSUPPORTED_MEDIA_TYPE => Self::UnsupportedMediaType(message),
            StatusCode::PAYLOAD_TOO_LARGE => Self::PayloadTooLarge(message),
            _ => Self::BadRequest(message),
        }
    }
}
