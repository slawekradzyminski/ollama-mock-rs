# syntax=docker/dockerfile:1
# Keep the Rust version in step with rust-toolchain.toml, and the Debian
# release (trixie = 13) in step with the distroless runtime image below.
FROM rust:1.100-trixie AS chef
# cargo-chef splits the build in two: the dependencies are compiled from a recipe
# that only changes with Cargo.toml and Cargo.lock, so a code change reuses that
# layer and recompiles only this crate.
RUN cargo install cargo-chef --locked --version 0.1.78
WORKDIR /app

FROM chef AS planner
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo chef prepare --recipe-path recipe.json

FROM chef AS build
COPY --from=planner /app/recipe.json recipe.json
RUN cargo chef cook --release --locked --recipe-path recipe.json
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release --locked

FROM gcr.io/distroless/cc-debian13:nonroot
COPY --from=build /app/target/release/ollama-mock-rs /ollama-mock-rs
COPY scenarios /scenarios
ENV OLLAMA_MOCK_SCENARIOS_DIR=/scenarios
EXPOSE 11434
# No shell in the image: the binary probes its own GET /api/version.
HEALTHCHECK --interval=10s --timeout=5s --start-period=5s --retries=6 \
    CMD ["/ollama-mock-rs", "healthcheck"]
ENTRYPOINT ["/ollama-mock-rs"]
