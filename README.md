# Weight–Diff

Air-gapped forensics for BF16 checkpoints, and a temperature-zero auditor for inference SLAs.

A `.safetensors` file can say `BF16` and still be a dequantized INT4, NF4, or FP8 costume. A completion endpoint can keep the model name you asked for and quietly serve something smaller. Weight-Diff measures both, then signs what it found.

```text
weightdiff scan ./model.safetensors --sign-key auditor.json --ledger audits.jsonl
weightdiff probe --endpoint https://infer.internal/v1/chat/completions --baseline atlas.json
weightdiff verify-ledger audits.jsonl --require-signatures
```

The engine is Rust. It does not phone home. Receipts are Ed25519. The ledger is a hash chain.

## What it catches

| Threat | How it shows up | What Weight-Diff does |
| --- | --- | --- |
| INT4 / NF4 written back as BF16 | 128-weight blocks with ≤ 16 patterns | `INT4_NF4_DEQUANTIZED`, exit 2, SARIF `WD001` |
| FP8 E4M3 / MXFP8 | Cardinality in (16, 64], low mantissa planes collapse | `FP8_E4M3_DEQUANTIZED`, SARIF `WD002` |
| LSB dither | Noise in the last two bits inflates a naive unique-count | `U_128_hi5` mask, `lsb_dither_evasion_detected` |
| Mixed-layer tamper | Early layers stay genuine, a deeper MLP does not | `mixed_layer_tampering`, genuine verdict refused |
| Offset smuggling | Two tensor names share a byte range | Overlap rejected before scoring |
| Silent API downgrade | Temperature 0, same prompt, different model | JSD, TVD, top-5 Kendall τ, downgrade confidence |
| Forged receipts | A stolen or retired signing key | `wdkey_` ids, M-of-N keyring, revocation list |
| Edited history | A line in the audit log changed after the fact | SHA-256 chain over sequence, previous hash, receipt |

Thresholds live in [SPEC.md](SPEC.md). The threat model lives in [SECURITY.md](SECURITY.md).

## Architecture

```mermaid
flowchart LR
  A[Checkpoint] --> B[Read-only map]
  B --> C[128-weight blocks]
  C --> D[U128 · hi5 · entropy · chi-squared · bit-planes]
  D --> E{Classify}
  E --> F[Ed25519 receipt]
  F --> G[Hash-chained ledger]
  F --> H[SARIF WD001–WD003]
  P[Temperature-zero probe] --> D2[JSD · TVD · Kendall tau]
  D2 --> F
  G --> I[x402 gateway]
```

Six rooms, in order:

1. **Ingest.** A safetensors shard, a Hugging Face `model.safetensors.index.json`, or a directory.
2. **Map.** Read-only. Matrices become 256-byte blocks. Norms and biases are skipped when a real matrix is present.
3. **Measure.** Cardinality, the upper-mantissa mask, 4-bit entropy, Pearson χ², seven bit-planes.
4. **Classify.** INT4 at ≤ 16. FP8 through 64. Genuine only above 96 with entropy ≥ 2.8. One bad matrix downgrades the file.
5. **Attest.** Ed25519 over canonical JSON. Key id is `wdkey_` plus eight bytes of SHA-256 of the public key. Cosign for a quorum.
6. **Ledger.** Append-only JSONL. CI fails on the SARIF.

The remote probe is a separate door into the same receipt: at most five prompts, under 500 tokens, `temperature = 0`.

```text
downgrade confidence = 0.50 · JSD + 0.30 · (1 − τ) / 2 + 0.20 · (1 − top-1 agreement)
```

## Install

```bash
cargo build --release --bin weightdiff --bin weightdiff-gateway
```

Docker builds both binaries and runs the gateway as an unprivileged user on port 4020. A Kubernetes deployment lives in [deploy/k8s-deployment.yaml](deploy/k8s-deployment.yaml).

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

Exit `0` is clean. Exit `2` is a quantization or drift finding. Exit `1` is a usage or I/O failure.

```bash
weightdiff keygen --out auditor.json
weightdiff scan ./atlas/model.safetensors \
  --sign-key auditor.json \
  --format sarif \
  --ledger audits.jsonl
weightdiff verify audits/last.json --public-key "$WD_PUB" --keyring trust.json --quorum 2
```

Signing keys are files you hold. Do not commit them. The repository secret scanner should stay on.

## Gateway

`weightdiff-gateway` exposes the same audits over HTTP for teams who want to meter them.

| Route | Notes |
| --- | --- |
| `POST /v1/audit/scan` | 402 until a valid `X-PAYMENT` proof. Then a signed scan. |
| `POST /v1/audit/probe` | Same payment gate, for a drift probe. |
| `POST /v1/verify` | Public. Receipt verification is free. |
| `GET /health` | Liveness. |
| `GET /metrics` | Prometheus text. |

Defenses on the gate: nonce replay cache with a TTL, per-client token bucket, 2 MiB body cap, canonical path containment, security headers, graceful shutdown. Default price in the sample config is 0.01 USDC on Base. Change it before you expose the process.

## Layout

```text
crates/weightdiff-core      block forensics, drift, receipts, ledger, SARIF, keyring
crates/weightdiff-cli       the weightdiff binary
crates/weightdiff-gateway   axum + x402
console/                    offline receipt viewer
deploy/                     Kubernetes
tests/                      forensics integration
```

## Receipts

Schema `weightdiff.receipt.v1`. The signature covers `{schema, receipt_id, timestamp_unix_ms, kind, verdict, payload}` and stores `payload_sha256_hex` beside the Ed25519 signature. Ledger entry *n* is

```text
SHA-256( "weightdiff.ledger.v1:" ‖ le64(n) ‖ prev_sha256 ‖ JSON(receipt) )
```

The genesis previous hash is sixty-four zero bytes.

## Status

v2.0.0. The workspace CI builds the release binaries, runs `cargo test`, `clippy -D warnings`, and `rustfmt --check`.
