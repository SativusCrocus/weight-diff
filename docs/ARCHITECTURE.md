# Architecture

Weight–Diff is three crates and an offline viewer. The core never opens a socket. The CLI is the operator surface. The gateway is optional and metered.

## Rooms

The audit is a fixed sequence. A later room does not begin until the previous one has either accepted the input or refused it.

| Room | Crate | Refusal |
| --- | --- | --- |
| Ingest | `weightdiff-core` | Overlapping safetensors offsets, path escape |
| Map | `weightdiff-core` | Unreadable shard, header that does not match the bytes |
| Measure | `bf16_forensics` | Block that is not 128 aligned weights |
| Classify | `bf16_forensics` | INT4, FP8, dither, or a mixed layer |
| Attest | `keyring` | Missing quorum, revoked key, clock outside the validity window |
| Ledger | `ledger` | Digest mismatch, deleted or reordered line |

The remote probe (`logprob_drift`) is parallel. It does not read weights. It joins at Attest, with the same receipt schema.

```mermaid
flowchart TB
  subgraph core [weightdiff-core]
    IN[Ingest] --> MAP[Map]
    MAP --> MEAS[Measure]
    MEAS --> CLASS[Classify]
    PROBE[Temperature-zero probe] --> ATT
    CLASS --> ATT[Attest]
    ATT --> LED[Ledger]
    ATT --> SARIF[SARIF]
  end
  CLI[weightdiff] --> core
  GW[weightdiff-gateway] --> core
  VIEW[console · WebCrypto] --> LED
```

## Receipt and chain

Signed bytes are the canonical JSON of `{schema, receipt_id, timestamp_unix_ms, kind, verdict, payload}`. The stored `payload_sha256_hex` must match before the Ed25519 signature is trusted.

Ledger entry *n*:

```text
SHA-256( "weightdiff.ledger.v1:" ‖ le64(n) ‖ prev_sha256 ‖ JSON(receipt) )
```

Genesis `prev_sha256` is 64 zero bytes. Verification walks from genesis. It does not trust the last line alone.

## Gateway boundary

`POST /v1/audit/scan` and `POST /v1/audit/probe` answer `402` until `X-PAYMENT` carries a valid Ed25519 proof. `POST /v1/verify` is free. Bodies are capped at 2 MiB. Nonces expire. Scan paths are canonicalized and must remain inside the allowed directory.

The gateway is not required to use the engine. Do not put it on a network if the deployment is meant to stay air-gapped.

## What is intentionally absent

- No telemetry.
- No phone-home license check.
- No model download.
- No default public signing key. Operators generate their own.
