## Rust operations reference

## Install

```bash
cargo build --release --bin weightdiff --bin weightdiff-gateway
```

Docker builds both binaries and runs the gateway as an unprivileged user on port 4020. A Kubernetes deployment lives in [deploy/k8s-deployment.yaml](../deploy/k8s-deployment.yaml). Release builds use LTO, a single codegen unit, stripped symbols, and `panic = abort`.

## Commands

| Command | What it does |
| --- | --- |
| `keygen` | Write an Ed25519 keypair. Prints the `wdkey_` id. |
| `scan` | Forensic pass over a checkpoint. JSON, SARIF, or a one-line summary. |
| `diff` | Tensor-by-tensor regression between a trusted baseline and a candidate. |
| `record-baseline` | Capture a temperature-zero reference from an endpoint you trust. |
| `probe` | Compare a remote endpoint to that reference. |
| `cosign` | Add another signature for an M-of-N quorum. |
| `verify` | Check digest, signature, and an optional keyring with revocations. |
| `verify-ledger` | Walk the hash chain. |
| `bench` | Throughput of the block evaluator. |

```bash
weightdiff keygen --out auditor.json
weightdiff scan ./atlas/model.safetensors \
  --sign-key auditor.json \
  --format sarif \
  --ledger audits.jsonl
weightdiff verify audits/last.json --public-key "$WD_PUB" --keyring trust.json --quorum 2
```

## Gateway

`weightdiff-gateway` exposes the same audits over HTTP for teams who want to meter them. The air-gapped binary does not require it.

| Route | Notes |
| --- | --- |
| `POST /v1/audit/scan` | 402 until a valid `X-PAYMENT` proof. Then a signed scan. |
| `POST /v1/audit/probe` | Same payment gate, for a drift probe. |
| `POST /v1/verify` | Public. Receipt verification is free. |
| `GET /health` | Liveness. |
| `GET /metrics` | Prometheus text. |

Defenses on the gate: nonce replay cache with a TTL, per-client token bucket, 2 MiB body cap, canonical path containment, security headers, graceful shutdown. The sample price is 0.01 USDC on Base. Change it before you expose the process.

## Layout

```text
crates/weightdiff-core      block forensics, drift, receipts, ledger, SARIF, keyring
crates/weightdiff-cli       the weightdiff binary
crates/weightdiff-gateway   axum + x402
console/                    offline receipt viewer, client-side WebCrypto only
deploy/                     Kubernetes
docs/                       architecture notes
tests/                      forensics integration
```

## Receipts

Schema `weightdiff.receipt.v1`. The signature covers `{schema, receipt_id, timestamp_unix_ms, kind, verdict, payload}` and stores `payload_sha256_hex` beside the Ed25519 signature. Ledger entry *n* is

```text
SHA-256( "weightdiff.ledger.v1:" ‖ le64(n) ‖ prev_sha256 ‖ JSON(receipt) )
```

The genesis previous hash is sixty-four zero bytes.

## Status

v2.0.0. Workspace CI builds the release binaries and runs `cargo test`, `clippy -D warnings`, and `rustfmt --check`.

Report vulnerabilities through [SECURITY.md](../SECURITY.md). Do not open a public issue for a key-handling bug.
