# Learning Rust by porting ollama-mock

The Java original lives in `../ollama-mock`. Each lesson ports one slice of it and
ends with green tests (`cargo test`). Write the code yourself first; ask Claude to
review it and explain any compiler errors, rather than to write it for you.

Read alongside: [The Rust Book](https://doc.rust-lang.org/book/) (chapter numbers below).

| # | Port | Rust you learn | Book |
| --- | --- | --- | --- |
| 0 | `GET /api/version` (done, read it) | crates, modules, `struct`, `derive`, `async fn`, axum extractors | 1–3, 5, 7 |
| 1 | `TokenStreamUtils.tokenize` as `fn tokenize(text: &str) -> Vec<String>` with unit tests, ported from `TokenStreamUtilsTest` | `&str` vs `String`, ownership, borrowing, iterators, `char::is_whitespace`, `#[cfg(test)]` | 4, 8, 11 |
| 1b | Realistic tokens: hand-written port of Qwen's pre-tokenizer regex (space joins the next word, punctuation and digits alone, contractions, line breaks), long words split like BPE; lossless test over every scenario. Intentionally differs from the Java mock | `Vec<&str>` and lifetime elision, explicit `'a`, `enum` + `match`, `char_indices`, `split_at`, `Option` combinators, closures as `impl Fn`, doc tests, integration tests in `tests/` | 8, 10, 11, 13 |
| 2 | Load `scenarios/*.json` into typed structs at startup; parse `"50ms"`/`"1s"` delays in `Config` | `serde::Deserialize`, `Option`, `Result` and `?`, your own error `enum`, `HashMap` | 6, 9 |
| 3 | `POST /api/generate` with `"stream": false`: last response chunk, unsupported prompt message, default model | request bodies with `Json<T>`, `match`, `Option` combinators, sharing state with `Arc` | 10, 16 |
| 4 | `POST /api/generate` streaming NDJSON: thinking tokens when `think: true`, token delay, final `done: true` chunk | `Stream`, `futures_util::stream` (`iter`, `then`, `chain`), `tokio::time::sleep`, closures and `move` | 13, 17 |
| 5 | `POST /api/chat` (dialog scenarios), shared with generate through a trait | traits, generics, `impl Trait`, refactoring without breaking tests | 10, 18 |
| 6 | `/api/chat/tools`, `/api/chat/tools/definitions`, `/api/chat` with `tools` delegating | `enum` with data, `serde(rename_all)` on enums, `deny_unknown_fields`, larger state machines | 6, 18 |
| 7 | Docker image, run Java's `scripts/container-smoke.sh` against it, swap into awesome-localstack via an image variable. Distroless has no shell or curl, so `ollama-mock-rs healthcheck` is the image's `HEALTHCHECK`: one `GET /api/version` over `std::net`, exit 0 on 200 | release builds, distroless images, `std::env::args`, `ExitCode`; compare image size, RAM, startup | — |

## Deliberate differences from the Java mock

Compared with Java mock 1.0.13. Everything else must match.

| Lesson | Java mock | This port | Why |
| --- | --- | --- | --- |
| 1b | Each whitespace character is its own streamed token | Qwen-style tokens: `" plan"`, `":"`, `"3"` | Streams look like a real model's |
| 2 | A missing scenario file starts the mock with no scenarios | Startup fails with the file path | No silent "only these prompts are supported" |
| 2 | An invalid `PORT` falls back to 11434 | Startup fails | Same |
| 3 | 400/415 bodies use Spring's format (`status`, `path`, `requestId`) | `{"error": "..."}` with a reason; a body over 2 MiB gets 413 | Matches real Ollama and our 404 |
| 3 | `"stream": false, "think": true` answers `thinking: null` | `thinking` holds the joined thinking chunks | Matches real Ollama |
| 4 | The final `done` line carries the time the request arrived | It carries the time it is sent | `created_at` grows line by line, as in Ollama |
| 4 | 196 lines for the demo prompt | 129 lines, so at 50ms per token the stream ends sooner | Follows from 1b; the joined text is identical |
| 6 | Also serves `POST /chat/tools` | Only `/api/chat/tools` | Nothing calls the alias; the backend uses `/api/chat` |
| 6 | An unknown `trigger` makes a stage unreachable | Startup fails, as for any invalid scenario | Same reason as lesson 2 |
| 6 | Prices rounded half up on decimal digits; a fractional product id is truncated | `{:.2}` on the float; a fractional id counts as no product | Catalog prices and ids never hit those edges |

## Stack verification (lesson 7)

On 2026-11-29 the Rust image temporarily replaced `ollama-mock:1.0.13` in the
local `awesome-light` stack (a compose override outside the repo), then the
Java image was restored.

| Suite | Java 1.0.13 | Rust |
| --- | --- | --- |
| `scripts/container-smoke.sh` (the Java mock's contract) | passes | passes, also in CI |
| `awesome-localstack-e2e-tests`, `--grep @llm` | 27/27 (14.4s) | 27/27 (10.0s) |
| `tests-e2e`, `tests/api/ollama` | 23/24 | 23/24, the same stale expectation fails on both |
| AI Testers API l20 (`scripts/verify-course-compatibility.py`) | 190/190 | 190/190, after restoring `toolcall-<uuid>` ids |
| Container memory | 300 MiB | 5.5 MiB |

The first Rust run failed 18 tests: the backend (Jackson) sends unset fields as
`null`, which `#[serde(default)]` does not cover. `src/nullable.rs` fixes that.
l20 runs on the disposable compatibility stack instead (its login fixture
expects that stack's refresh-token format). Its first Rust run failed one test:
the course asserts tool call ids match `^toolcall-[0-9a-f-]+$`, so the
`call_N` ids from lesson 6 were a contract break, not a simplification.

## Definition of done per lesson

- `cargo fmt --all --check`, `cargo clippy --all-targets -- -D warnings` and
  `cargo test` pass, as in CI (see `AGENTS.md`).
- Behaviour matches the Java version for the same request. Diff the JSON with
  `curl` against both (`../ollama-mock` on 11434, this one with `PORT=11436`; 11435 is often taken by a real Ollama).

## Commands

```bash
cargo run                      # http://localhost:11434
PORT=11436 cargo run           # next to the Java mock
cargo test
cargo clippy --all-targets -- -D warnings
curl -s localhost:11434/api/version
```
