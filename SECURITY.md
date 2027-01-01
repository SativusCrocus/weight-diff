# Weight-Diff v2.0 Security & Threat Model

## 1. Threat Model & Mitigations

| Attack Vector | Description | Weight-Diff v2.0 Defense |
|---|---|---|
| **Silent INT4 / NF4 Quantization** | Hosting or model vendor dequantizes 4-bit weights back to `BF16` `.safetensors` to hide quality loss. | Exact 128-element `U_128 <= 16` block cardinality detection (`INT4_NF4_DEQUANTIZED`), exit code `2`, SARIF `WD001`. |
| **Silent FP8 (E4M3 / MXFP8) Quantization** | Vendor dequantizes FP8 weights back to `BF16` using per-block float or power-of-2 E8M0 scaling. | Exact `16 < U_128 <= 64` classification + 7-bit mantissa bit-plane entropy (`bitplane_entropy[0..3]` collapses to `0.0` on MXFP8). |
| **Adversarial LSB-Dither Evasion** | Attacker injects random 2-bit noise into the lowest mantissa bits of an NF4/INT4 checkpoint to inflate `U_128` and `H_low4`. | Upper-5-mantissa cardinality `U_128_hi5` (`v & 0xFFFC`) collapses `<= 24` even under LSB dithering, flagging `lsb_dither_evasion_detected = true` and blocking `GENUINE_BF16`. |
| **Surgical Mixed-Layer Tampering** | Attacker keeps layers 0–2 in genuine `BF16` while quantizing deeper MLP/attention layers. | Per-tensor evaluation flags `mixed_layer_tampering = true`, enumerates `compromised_tensors`, and invalidates `GENUINE_BF16`. |
| **Safetensors Offset-Overlap Smuggling** | Malicious `.safetensors` header aliases two tensor names onto overlapping byte ranges to conceal tampered weights. | Interval sweep rejects any overlapping `data_offsets` ranges before evaluation. |
| **Silent Remote API Model Downgrade** | Inference provider silently routes traffic to a smaller or quantized shadow model. | Temperature-0 `<=5`-prompt (`<500` tokens) audit computing symmetric JSD, TVD, top-5 Kendall-Tau ($\tau_b$), top-1 agreement, and composite downgrade confidence. |
| **Auditor Key Compromise / Forgery** | Compromised signing key used to forge `GENUINE_BF16` receipts. | Deterministic `wdkey_*` IDs, `TrustKeyring` with `M-of-N` co-signing quorum, key validity windows (`not_before`/`not_after`), and Key Revocation List (KRL). |
| **Receipt / Ledger Tampering** | Post-hoc editing or deletion of historical audit logs. | Cross-language canonical float normalization + Ed25519 signatures + SHA-256 hash-chained JSONL ledger (`verify-ledger`). |
| **Gateway Replay, Traversal & DoS** | Replaying `X-PAYMENT` headers, `../` path traversal on `/v1/audit/scan`, or body flooding. | Bounded-memory TTL nonce replay cache, canonicalized `allowed_scan_dir` containment, 2 MiB body cap, per-IP token-bucket rate limiting (`429`), security headers, and graceful shutdown. |
