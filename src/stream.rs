//! What `/api/generate` and `/api/chat` share: turning a scenario into tokens
//! and streaming them as NDJSON. Only the JSON shape of a line differs between
//! the endpoints, and the [`StreamedReply`] trait captures exactly that.

use std::time::Duration;

use axum::body::Body;
use axum::http::header;
use axum::response::{IntoResponse, Response};
use chrono::{SecondsFormat, Utc};
use futures_util::{StreamExt, stream};
use serde::Serialize;

use crate::scenarios::{Chunk, Prompted, Scenario, ScenarioSet};
use crate::tokens::{printable, tokenize};

/// Content type of a streamed reply: one JSON object per line.
pub const NDJSON: &str = "application/x-ndjson";

/// One token of a streamed reply, before it becomes a JSON line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    Thinking(String),
    Response(String),
}

/// The JSON object an endpoint streams, one per line, built from `Item`s.
///
/// Both methods are associated functions (no `self`): they build a value, like
/// constructors. `Item` is a generic parameter with a default, so
/// `StreamedReply` alone means `StreamedReply<Piece>`. A type can implement
/// the trait once per item type: `ChatResponse` streams both `Piece`s (plain
/// chat) and `ToolPiece`s (tool chat).
///
/// `ndjson::<_, GenerateResponse>` and `ndjson::<_, ChatResponse>` are separate
/// functions after compilation, each calling its own type's code.
pub trait StreamedReply<Item = Piece>: Serialize {
    /// A line carrying one item, usually one token.
    fn token(model: &str, item: Item) -> Self;
    /// The final line, with `done: true`.
    fn done(model: &str) -> Self;
}

/// Every token of `scenario`, in order: per chunk, its thinking tokens when
/// `think` is on, then its response tokens.
#[must_use]
pub fn scenario_pieces(scenario: &Scenario, think: bool) -> Vec<Piece> {
    let mut pieces = Vec::new();
    for chunk in &scenario.chunks {
        match chunk {
            Chunk::Thinking(text) if think && has_text(text) => {
                pieces.extend(tokens(text, Piece::Thinking));
            }
            Chunk::Response(text) if has_text(text) => {
                pieces.extend(tokens(text, Piece::Response));
            }
            _ => {}
        }
    }
    pieces
}

/// `text` as response tokens, for answers that do not come from a scenario.
#[must_use]
pub fn text_pieces(text: &str) -> Vec<Piece> {
    tokens(text, Piece::Response)
}

/// Enum variants are functions too: `Piece::Response` is `fn(String) -> Piece`.
fn tokens(text: &str, piece: fn(String) -> Piece) -> Vec<Piece> {
    tokenize(text)
        .into_iter()
        .map(str::to_owned)
        .map(piece)
        .collect()
}

/// `"<prefix>\n- first prompt\n- second prompt"`, or `"<prefix> <when_empty>"`.
#[must_use]
pub fn supported_prompts<S: Prompted>(
    scenarios: &ScenarioSet<S>,
    prefix: &str,
    when_empty: &str,
) -> String {
    if scenarios.is_empty() {
        return format!("{prefix} {when_empty}");
    }
    let list: Vec<String> = scenarios
        .prompts()
        .map(|prompt| format!("- {prompt}"))
        .collect();
    format!("{prefix}\n{}", list.join("\n"))
}

/// Streams `items` as NDJSON: each one as an `R` line after `delay(&item)`,
/// then the final `done` line without delay. If the client disconnects, axum
/// drops the stream, which also cancels the pending sleep.
///
/// The body outlives the handler, so it must own everything it uses: `model`
/// is a `String`, not a `&str` borrowed from the request, and `delay` must be
/// `'static` (a `move` closure that owns what it captures).
#[must_use]
pub fn ndjson<I, R>(
    model: String,
    items: Vec<I>,
    delay: impl Fn(&I) -> Duration + Send + 'static,
) -> Response
where
    I: Send + 'static,
    R: StreamedReply<I> + 'static,
{
    let tokens = stream::iter(items).then(move |item| {
        let wait = delay(&item);
        async move {
            if !wait.is_zero() {
                tokio::time::sleep(wait).await;
            }
            Some(item)
        }
    });
    let done = stream::once(async { None });

    let lines = tokens.chain(done).map(move |item| {
        let line = match item {
            Some(item) => R::token(&model, item),
            None => R::done(&model),
        };
        let bytes = ndjson_line(&line);
        if let Ok(bytes) = &bytes {
            tracing::debug!(
                "[stream] {}",
                printable(String::from_utf8_lossy(bytes).trim_end())
            );
        }
        bytes
    });
    ([(header::CONTENT_TYPE, NDJSON)], Body::from_stream(lines)).into_response()
}

/// `value` as JSON plus a newline. Serializing our structs cannot fail, but
/// the stream still passes a `Result` on instead of panicking.
fn ndjson_line(value: &impl Serialize) -> Result<Vec<u8>, serde_json::Error> {
    let mut line = serde_json::to_vec(value)?;
    line.push(b'\n');
    Ok(line)
}

/// `true` unless `text` is empty or only whitespace, like Spring's `hasText`.
#[must_use]
pub fn has_text(text: &str) -> bool {
    !text.trim().is_empty()
}

/// UTC time with a `Z` and only as many fraction digits as needed, like Java's
/// `OffsetDateTime.now(ZoneOffset.UTC).toString()`.
#[must_use]
pub fn now() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::AutoSi, true)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    fn plan() -> Scenario {
        Scenario {
            prompt: "Plan".into(),
            chunks: vec![
                Chunk::Thinking("Reading. ".into()),
                Chunk::Response("Draft".into()),
                Chunk::Thinking("Checking.".into()),
                Chunk::Response("Final".into()),
                Chunk::Response("  ".into()),
            ],
        }
    }

    #[test]
    fn streams_thinking_then_response_tokens_per_chunk() {
        let thinking = |text: &str| Piece::Thinking(text.into());
        let response = |text: &str| Piece::Response(text.into());

        assert_eq!(
            scenario_pieces(&plan(), true),
            [
                thinking("Reading"),
                thinking("."),
                thinking(" "),
                response("Draft"),
                thinking("Checking"),
                thinking("."),
                response("Final"),
            ]
        );
    }

    #[test]
    fn skips_thinking_tokens_unless_asked() {
        assert_eq!(
            scenario_pieces(&plan(), false),
            [
                Piece::Response("Draft".into()),
                Piece::Response("Final".into())
            ]
        );
    }

    #[test]
    fn turns_plain_text_into_response_tokens() {
        assert_eq!(
            text_pieces("Hi there"),
            [
                Piece::Response("Hi".into()),
                Piece::Response(" there".into())
            ]
        );
    }

    #[test]
    fn lists_supported_prompts_or_says_there_are_none() {
        let set = ScenarioSet::new(Path::new("test.json"), vec![plan()]).unwrap();

        assert_eq!(supported_prompts(&set, "Only:", "(none)"), "Only:\n- Plan");
        assert_eq!(
            supported_prompts(&ScenarioSet::<Scenario>::default(), "Only:", "(none)"),
            "Only: (none)"
        );
    }

    #[test]
    fn writes_one_json_object_per_line() {
        let line =
            String::from_utf8(ndjson_line(&serde_json::json!({"a": "x\ny"})).unwrap()).unwrap();

        assert_eq!(line, "{\"a\":\"x\\ny\"}\n");
    }

    #[test]
    fn formats_time_in_utc_with_a_z() {
        let time = now();
        assert!(time.ends_with('Z'), "{time}");
        assert!(
            chrono::DateTime::parse_from_rfc3339(&time).is_ok(),
            "{time}"
        );
    }

    #[test]
    fn has_text_needs_a_non_whitespace_character() {
        assert!(!has_text(""));
        assert!(!has_text(" \t\n"));
        assert!(has_text("a"));
        assert!(has_text("  a  "));
    }

    #[test]
    fn skips_blank_thinking_even_when_asked_for_it() {
        let scenario = Scenario {
            prompt: "P".into(),
            chunks: vec![Chunk::Thinking("   ".into()), Chunk::Response("Hi".into())],
        };

        assert_eq!(
            scenario_pieces(&scenario, true),
            [Piece::Response("Hi".into())]
        );
    }

    #[test]
    fn turns_empty_text_into_no_tokens() {
        assert_eq!(text_pieces(""), Vec::<Piece>::new());
    }

    #[test]
    fn lists_prompts_in_file_order_one_per_line() {
        let set = ScenarioSet::new(
            Path::new("test.json"),
            vec![
                Scenario {
                    prompt: "B".into(),
                    chunks: vec![Chunk::Response("b".into())],
                },
                Scenario {
                    prompt: "A".into(),
                    chunks: vec![Chunk::Response("a".into())],
                },
            ],
        )
        .unwrap();

        assert_eq!(supported_prompts(&set, "P:", "-"), "P:\n- B\n- A");
    }

    /// A minimal line type, so the stream is tested without an endpoint.
    #[derive(Serialize)]
    struct Line {
        model: String,
        text: Option<&'static str>,
        done: bool,
    }

    impl StreamedReply<&'static str> for Line {
        fn token(model: &str, item: &'static str) -> Self {
            Self {
                model: model.into(),
                text: Some(item),
                done: false,
            }
        }

        fn done(model: &str) -> Self {
            Self {
                model: model.into(),
                text: None,
                done: true,
            }
        }
    }

    async fn body_text(response: Response) -> String {
        use http_body_util::BodyExt;

        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    #[tokio::test(start_paused = true)]
    async fn streams_each_item_as_a_line_then_one_done_line() {
        let response = ndjson::<_, Line>("m".into(), vec!["a", "b"], |_| Duration::ZERO);

        assert_eq!(response.headers()[header::CONTENT_TYPE], NDJSON);
        assert_eq!(
            body_text(response).await,
            "{\"model\":\"m\",\"text\":\"a\",\"done\":false}\n\
             {\"model\":\"m\",\"text\":\"b\",\"done\":false}\n\
             {\"model\":\"m\",\"text\":null,\"done\":true}\n"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn streams_only_the_done_line_without_items() {
        let response = ndjson::<_, Line>("m".into(), Vec::new(), |_| Duration::from_secs(5));

        assert_eq!(
            body_text(response).await,
            "{\"model\":\"m\",\"text\":null,\"done\":true}\n"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn waits_the_delay_of_each_item_but_not_before_the_done_line() {
        let start = tokio::time::Instant::now();
        let response = ndjson::<_, Line>("m".into(), vec!["short", "long"], |item| {
            if *item == "long" {
                Duration::from_millis(300)
            } else {
                Duration::from_millis(20)
            }
        });

        body_text(response).await;

        assert_eq!(start.elapsed(), Duration::from_millis(320));
    }
}
