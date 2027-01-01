# syntax=docker/dockerfile:1
FROM rust:1.85-slim AS builder
WORKDIR /app
COPY Cargo.toml src/ crates/ tests/ ./
COPY crates ./crates
COPY src ./src
COPY tests ./tests
RUN cargo build --release --bin weightdiff --bin weightdiff-gateway

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
RUN useradd -r -u 10001 -s /usr/sbin/nologin weightdiff
COPY --from=builder /app/target/release/weightdiff /usr/local/bin/weightdiff
COPY --from=builder /app/target/release/weightdiff-gateway /usr/local/bin/weightdiff-gateway
USER weightdiff
EXPOSE 4020
ENTRYPOINT ["/usr/local/bin/weightdiff-gateway"]
CMD ["--bind", "0.0.0.0:4020"]
