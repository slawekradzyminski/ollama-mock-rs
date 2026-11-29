# syntax=docker/dockerfile:1
FROM rust:1-bookworm AS build
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release --locked

FROM gcr.io/distroless/cc-debian12:nonroot
COPY --from=build /app/target/release/ollama-mock-rs /ollama-mock-rs
COPY scenarios /scenarios
ENV OLLAMA_MOCK_SCENARIOS_DIR=/scenarios
EXPOSE 11434
ENTRYPOINT ["/ollama-mock-rs"]
