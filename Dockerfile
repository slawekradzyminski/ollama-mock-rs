# syntax=docker/dockerfile:1
# Keep the Rust version in step with rust-toolchain.toml, and the Debian
# release (trixie = 13) in step with the distroless runtime image below.
FROM rust:1.100-trixie AS build
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release --locked

FROM gcr.io/distroless/cc-debian13:nonroot
COPY --from=build /app/target/release/ollama-mock-rs /ollama-mock-rs
COPY scenarios /scenarios
ENV OLLAMA_MOCK_SCENARIOS_DIR=/scenarios
EXPOSE 11434
ENTRYPOINT ["/ollama-mock-rs"]
