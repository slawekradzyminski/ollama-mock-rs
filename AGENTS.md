# ollama-mock-rs contributor guide

A scenario-driven mock of the Ollama HTTP API (see `README.md`).

## Communication language

Use English for everything in this repository: responses, plans, docs, code
comments, test names and commit messages, unless the user asks otherwise for a
specific artifact.

## Verification

Run all three checks after every code change, before reporting work as done
and before every commit. CI runs the same commands and fails on any of them.

```bash
cargo fmt --all
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
```

- Run them with the toolchain pinned in `rust-toolchain.toml`, which CI and
  the Dockerfile also use. Only rustup honours that file: Homebrew's `rust`
  formula ignores it, and an older clippy misses lints that fail CI. Check
  with `cargo clippy --version`.
- Use `cargo fmt --all` to format and `cargo fmt --all --check` to verify.
- Never silence a clippy lint with `#[allow(...)]` without a comment saying why.
- When the Dockerfile or runtime config changes, also build the image and
  smoke-test `/api/version`, as the CI workflow does.

## Behaviour contract

- Streaming must be lossless: concatenating the streamed tokens gives back the
  scenario text exactly.
- Responses are a contract for existing clients (awesome-localstack's
  llm-service, which serves the Ollama API behind the gateway, the backend's
  own Ollama endpoints, the frontend, the e2e suites, the AI Testers API course). Change a
  response shape only deliberately, and pin the new shape in a test.
- `scripts/container-smoke.sh` is the container contract CI checks; keep it
  passing.
