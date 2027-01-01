# Weight-Diff v1.0 Formal Specification

## 1. Purpose
`weight-diff` is an air-gapped, zero-SaaS ML supply-chain forensics engine and remote inference SLA auditor written in Rust. It provides mathematically verifiable, Ed25519-signed proof of:
1. Whether a claimed `BF16` `.safetensors` checkpoint (single file, multi-shard directory, or Hugging Face `model.safetensors.index.json`) contains genuine IEEE-754 `BF16` weights or silently dequantized `INT4`/`NF4`, `FP8 E4M3`, or truncated tensors.
2. Whether a remote OpenAI-compatible inference API has silently downgraded or swapped the underlying model relative to a deterministic `temperature=0.0` baseline.

---

## 2. Offline BF16 Numerical Forensics (`bf16_forensics.rs`)

### 2.1 Block Alignment & Zero-Copy Mapping
Each `.safetensors` shard is mapped read-only via `memmap2`. Every `BF16` weight matrix is partitioned into 128-element aligned blocks (`256 bytes`, little-endian `u16`). When 2D+ weight matrices are present, 1D tensors (`LayerNorm`, `RMSNorm`, biases) are skipped by default to eliminate false positives.

### 2.2 Per-Block Forensic Invariants
For each 128-element block $B = \{v_0, \dots, v_{127}\} \subset \{0, \dots, 65535\}$:
1. **Exact Cardinality (`U_128`)**: Number of distinct `u16` bit patterns in $B$.
2. **4-Bit Low-Mantissa Shannon Entropy (`H_low4`)**: Let $c_b = |\{i : (v_i \mathbin{\&} \text{0x000F}) = b\}|$ and $p(b) = c_b / 128$:
   $$H_{\text{low4}} = -\sum_{b=0}^{15} p(b) \log_2 p(b) \in [0, 4]$$
3. **Low-Nibble Pearson Uniformity (`chi2_low4`)**:
   $$\chi^2_{\text{low4}} = \sum_{b=0}^{15} \frac{(c_b - 8)^2}{8}$$
4. **7-Bit Mantissa Bit-Plane Entropy (`bitplane_entropy[0..7]`)**: Binary Shannon entropy of each BF16 mantissa bit $k \in \{0..6\}$, exposing power-of-2 MXFP8 / E8M0 truncation where bits $0..3$ collapse to $0.0$ bits.

### 2.3 Classification Thresholds & Surgical Layer Tampering
- `U_128 <= 16` $\implies$ `INT4_NF4_DEQUANTIZED`
- `16 < U_128 <= 64` $\implies$ `FP8_E4M3_DEQUANTIZED`
- `U_128 > 96 && H_low4 >= 2.8` $\implies$ `GENUINE_BF16`
- Otherwise $\implies$ `ANOMALOUS_QUANTIZED`

If any individual 2D+ weight matrix is classified non-genuine while other matrices remain genuine, `mixed_layer_tampering = true` is set, the compromised tensor names are listed in `compromised_tensors`, and the checkpoint verdict is downgraded from `GENUINE_BF16`.

---

## 3. Remote Inference Logprob Drift (`logprob_drift.rs`)
- Strictly enforces $\le 5$ prompts at `temperature = 0.0` and $< 500$ total tokens (prompt estimate + `max_tokens`).
- **Symmetric Jensen-Shannon Divergence (JSD)** in base-2 bits over the union support $V = \text{supp}(P) \cup \text{supp}(Q)$ with floor $\epsilon = 10^{-12}$.
- **Total Variation Distance (TVD)**: $\frac{1}{2}\sum_{x \in V} |P(x) - Q(x)|$.
- **Top-5 Token-Rank Kendall-Tau ($\tau_b$)** in $[-1.0, 1.0]$.
- **Composite Downgrade Confidence**: $0.50 \cdot \text{JSD} + 0.30 \cdot \frac{1 - \tau_b}{2} + 0.20 \cdot (1 - \text{Top1Agreement})$.

---

## 4. Cryptographic Receipt (`weightdiff.receipt.v1`) & Hash-Chained Ledger
Every receipt is signed with `Ed25519` over the canonical JSON serialization of `{schema, receipt_id, timestamp_unix_ms, kind, verdict, payload}` and includes a deterministic `key_id = "wdkey_" || hex(SHA256(pubkey)[0..8])`.
Receipts can be appended to a local JSONL ledger where:
$$\text{entry\_sha256}_n = \text{SHA256}(\text{"weightdiff.ledger.v1:"} \parallel \text{le64}(n) \parallel \text{prev\_sha256} \parallel \text{JSON}(\text{receipt}_n))$$

---

## 5. `x402` HTTP 402 Pay-Per-Audit Gateway (`weightdiff-gateway`)
- `POST /v1/audit/scan` and `POST /v1/audit/probe` return `HTTP 402 Payment Required` with `X-Payment-Required` JSON (`x402Version: 1`) until a valid Ed25519-signed `X-PAYMENT` proof is supplied.
- Enforces bounded-memory TTL nonce replay protection, per-client token-bucket rate limiting, 2 MiB body limits, and canonicalized path-traversal rejection.
- Exposes `GET /health`, `GET /metrics` (Prometheus text exposition), and `POST /v1/verify` (free public receipt verification).
