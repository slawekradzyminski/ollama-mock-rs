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
/// wrong types with 422 by default; Ollama answers 400, so this does too.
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

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::extract::FromRequest;
    use axum::http::{Request, header};
    use http_body_util::BodyExt;
    use serde_json::Value;

    use super::*;

    async fn wire(error: ApiError) -> (StatusCode, Value) {
        let response = error.into_response();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    #[tokio::test]
    async fn answers_each_error_with_its_status_and_an_error_body() {
        for (error, status, message) in [
            (ApiError::BadRequest("bad".into()), 400, "bad"),
            (
                ApiError::ModelNotFound("m:1".into()),
                404,
                "model 'm:1' not found",
            ),
            (ApiError::PayloadTooLarge("big".into()), 413, "big"),
            (ApiError::UnsupportedMediaType("type".into()), 415, "type"),
            (ApiError::Internal("oops".into()), 500, "oops"),
        ] {
            assert_eq!(
                wire(error).await,
                (
                    StatusCode::from_u16(status).unwrap(),
                    json!({ "error": message })
                )
            );
        }
    }

    async fn rejection(content_type: Option<&str>, body: &str) -> ApiError {
        let mut request = Request::post("/");
        if let Some(content_type) = content_type {
            request = request.header(header::CONTENT_TYPE, content_type);
        }
        let request = request.body(Body::from(body.to_owned())).unwrap();
        let rejection = Json::<serde_json::Map<String, Value>>::from_request(request, &())
            .await
            .unwrap_err();
        ApiError::from(rejection)
    }

    #[tokio::test]
    async fn maps_json_rejections_to_ollama_statuses() {
        assert!(matches!(
            rejection(None, "{}").await,
            ApiError::UnsupportedMediaType(_)
        ));
        assert!(matches!(
            rejection(Some("application/json"), "{oops").await,
            ApiError::BadRequest(_)
        ));
        // axum answers 422 for valid JSON of the wrong shape; Ollama says 400.
        assert!(matches!(
            rejection(Some("application/json"), "[1]").await,
            ApiError::BadRequest(_)
        ));
    }
}
