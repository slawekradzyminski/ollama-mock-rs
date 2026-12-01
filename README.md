# ollama-mock-rs

A scenario-driven mock of the Ollama HTTP API. It answers known prompts from
JSON scenario files with realistic streamed tokens, so tests and demos get
deterministic LLM replies without a model. It ships as a distroless container
image.

## Endpoints

| Method and path | What it does |
| --- | --- |
| `GET /api/version` | Version, default model and server time |
| `POST /api/generate` | Generate scenarios; NDJSON stream by default, one object with `"stream": false` |
| `POST /api/chat` | Dialog scenarios; requests with `tools` switch to the tool-calling flow |
| `POST /api/chat/tools` | Tool-calling conversations in stages (call a tool, read its result, answer) |
| `GET /api/chat/tools/definitions` | The tool definitions the scenarios call |

An unknown prompt is answered with the list of supported prompts. An unknown
model gets 404. Errors use Ollama's `{"error": "..."}` body; malformed JSON
gets 400, a wrong content type 415, a body over 2 MiB 413.

## Configuration

| Variable | Default |
| --- | --- |
| `PORT` | `11434` |
| `OLLAMA_MOCK_VERSION` | the crate version |
| `OLLAMA_MOCK_MODEL` | `qwen3.5:2b` |
| `OLLAMA_MOCK_MODELS` | extra accepted models, comma-separated |
| `OLLAMA_MOCK_TOKEN_DELAY` | `50ms` |
| `OLLAMA_MOCK_TOOL_DELAY` | `1s` |
| `OLLAMA_MOCK_SCENARIOS_DIR` | `scenarios` |

Delays take `ns`, `us`, `ms`, `s`, `m`, `h` or `d`; a bare number means
milliseconds. An invalid value, or a missing or invalid scenario file, stops
startup with a message naming it instead of falling back silently.

## Behaviour clients rely on

- Streams are lossless: joining the streamed tokens gives back the scenario
  text exactly. Tokens follow Qwen's pre-tokenizer (a space joins the next
  word, punctuation and digits stand alone), so streams look like a real
  model's.
- Fields sent as `null` are treated like missing ones (`src/nullable.rs`).
- Response objects always carry every field, `null` when unused.
- Tool call ids look like `toolcall-<uuid>`.
- `created_at` is the time each line is sent, in UTC with a `Z`.

## Development

```bash
cargo run                      # http://localhost:11434
cargo fmt --all --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
./scripts/container-smoke.sh http://127.0.0.1:11434   # container contract
```

`ollama-mock-rs healthcheck` is the image's `HEALTHCHECK`: one
`GET /api/version`, exit 0 on 200. See `AGENTS.md` for contributor rules.
