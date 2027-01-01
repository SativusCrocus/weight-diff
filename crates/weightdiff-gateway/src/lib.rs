use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use weightdiff_core::bf16_forensics::{scan_and_sign_safetensors, ScanConfig};
use weightdiff_core::keyring::TrustKeyring;
use weightdiff_core::ledger::append_ledger_entry;
use weightdiff_core::logprob_drift::{probe_remote_endpoint, DriftVerdict, ProbeBaselineFile};
use weightdiff_core::{
    compute_key_id, hex_decode, hex_encode, verify_receipt, verifying_key_from_hex, ForensicReceipt,
};

pub const X402_VERSION: u32 = 1;
const MAX_BODY_BYTES: usize = 2 * 1024 * 1024; // 2 MiB max request body
const NONCE_TTL_SECS: u64 = 3600;
const MAX_CACHED_NONCES: usize = 50_000;

#[derive(Debug, Clone)]
pub struct X402Config {
    pub pay_to: String,
    pub network: String,
    pub asset: String,
    pub amount_units: u64,
    pub allowed_scan_dir: PathBuf,
    pub ledger_path: Option<PathBuf>,
    pub rate_limit_per_min: u32,
}

impl Default for X402Config {
    fn default() -> Self {
        Self {
            pay_to: "0x000000000000000000000000000000000000dEaD".to_string(),
            network: "base".to_string(),
            asset: "USDC".to_string(),
            amount_units: 10_000, // 0.01 USDC (6 decimals)
            allowed_scan_dir: PathBuf::from("."),
            ledger_path: None,
            rate_limit_per_min: 120,
        }
    }
}

#[derive(Default)]
pub struct GatewayMetrics {
    pub requests_total: AtomicU64,
    pub challenges_402_total: AtomicU64,
    pub payments_settled_total: AtomicU64,
    pub rate_limited_429_total: AtomicU64,
    pub scans_total: AtomicU64,
    pub scans_quantization_detected: AtomicU64,
    pub probes_total: AtomicU64,
    pub probes_drift_detected: AtomicU64,
    pub verify_calls_total: AtomicU64,
}

impl GatewayMetrics {
    pub fn render_prometheus(&self) -> String {
        format!(
            "# HELP weightdiff_requests_total Total HTTP audit requests received\n\
             # TYPE weightdiff_requests_total counter\n\
             weightdiff_requests_total {}\n\
             # HELP weightdiff_x402_challenges_total Total HTTP 402 payment challenges issued\n\
             # TYPE weightdiff_x402_challenges_total counter\n\
             weightdiff_x402_challenges_total {}\n\
             # HELP weightdiff_x402_payments_settled_total Total valid x402 payment proofs settled\n\
             # TYPE weightdiff_x402_payments_settled_total counter\n\
             weightdiff_x402_payments_settled_total {}\n\
             # HELP weightdiff_rate_limited_total Total HTTP 429 rate-limited requests\n\
             # TYPE weightdiff_rate_limited_total counter\n\
             weightdiff_rate_limited_total {}\n\
             # HELP weightdiff_scans_total Total offline BF16 safetensors scans completed\n\
             # TYPE weightdiff_scans_total counter\n\
             weightdiff_scans_total {}\n\
             # HELP weightdiff_scans_quantization_detected_total Total scans detecting silent quantization\n\
             # TYPE weightdiff_scans_quantization_detected_total counter\n\
             weightdiff_scans_quantization_detected_total {}\n\
             # HELP weightdiff_probes_total Total remote inference logprob drift audits completed\n\
             # TYPE weightdiff_probes_total counter\n\
             weightdiff_probes_total {}\n\
             # HELP weightdiff_probes_drift_detected_total Total probes detecting model drift\n\
             # TYPE weightdiff_probes_drift_detected_total counter\n\
             weightdiff_probes_drift_detected_total {}\n\
             # HELP weightdiff_verify_calls_total Total public receipt verification requests\n\
             # TYPE weightdiff_verify_calls_total counter\n\
             weightdiff_verify_calls_total {}\n",
            self.requests_total.load(Ordering::Relaxed),
            self.challenges_402_total.load(Ordering::Relaxed),
            self.payments_settled_total.load(Ordering::Relaxed),
            self.rate_limited_429_total.load(Ordering::Relaxed),
            self.scans_total.load(Ordering::Relaxed),
            self.scans_quantization_detected.load(Ordering::Relaxed),
            self.probes_total.load(Ordering::Relaxed),
            self.probes_drift_detected.load(Ordering::Relaxed),
            self.verify_calls_total.load(Ordering::Relaxed),
        )
    }
}

struct RateBucket {
    tokens: f64,
    last_refill: Instant,
}

#[derive(Clone)]
pub struct GatewayState {
    pub signing_key: Arc<SigningKey>,
    pub config: Arc<X402Config>,
    pub metrics: Arc<GatewayMetrics>,
    pub spent_nonces: Arc<Mutex<HashMap<String, Instant>>>,
    rate_buckets: Arc<Mutex<HashMap<String, RateBucket>>>,
    ledger_lock: Arc<Mutex<()>>,
}

impl GatewayState {
    pub fn new(signing_key: SigningKey, config: X402Config) -> Self {
        Self {
            signing_key: Arc::new(signing_key),
            config: Arc::new(config),
            metrics: Arc::new(GatewayMetrics::default()),
            spent_nonces: Arc::new(Mutex::new(HashMap::new())),
            rate_buckets: Arc::new(Mutex::new(HashMap::new())),
            ledger_lock: Arc::new(Mutex::new(())),
        }
    }

    fn check_rate_limit(&self, client_key: &str) -> bool {
        let capacity = self.config.rate_limit_per_min as f64;
        if capacity <= 0.0 {
            return true;
        }
        let refill_per_sec = capacity / 60.0;
        let now = Instant::now();
        let Ok(mut map) = self.rate_buckets.lock() else {
            return true;
        };
        if map.len() > 10_000 {
            map.retain(|_, b| now.duration_since(b.last_refill) < Duration::from_secs(120));
        }
        let bucket = map.entry(client_key.to_string()).or_insert(RateBucket {
            tokens: capacity,
            last_refill: now,
        });
        let elapsed = now.duration_since(bucket.last_refill).as_secs_f64();
        bucket.tokens = (bucket.tokens + elapsed * refill_per_sec).min(capacity);
        bucket.last_refill = now;
        if bucket.tokens >= 1.0 {
            bucket.tokens -= 1.0;
            true
        } else {
            false
        }
    }

    fn maybe_append_ledger(&self, receipt: &ForensicReceipt) {
        if let Some(ref path) = self.config.ledger_path {
            if let Ok(_guard) = self.ledger_lock.lock() {
                let _ = append_ledger_entry(path, receipt.clone());
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct X402PaymentRequirement {
    pub scheme: String,
    pub network: String,
    #[serde(rename = "maxAmountRequired")]
    pub max_amount_required: String,
    pub asset: String,
    #[serde(rename = "payTo")]
    pub pay_to: String,
    pub resource: String,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct X402Challenge {
    #[serde(rename = "x402Version")]
    pub x402_version: u32,
    pub error: String,
    pub accepts: Vec<X402PaymentRequirement>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct X402PaymentProof {
    pub scheme: String,
    pub network: String,
    pub asset: String,
    pub amount: u64,
    pub pay_to: String,
    pub resource: String,
    pub nonce: String,
    pub payer_pubkey_hex: String,
    pub signature_hex: String,
}

impl X402PaymentProof {
    pub fn canonical_message(
        resource: &str,
        amount: u64,
        pay_to: &str,
        network: &str,
        asset: &str,
        nonce: &str,
    ) -> String {
        format!("x402:v1|{resource}|{amount}|{pay_to}|{network}|{asset}|{nonce}")
    }

    pub fn sign_new(
        payer_key: &SigningKey,
        resource: &str,
        amount: u64,
        pay_to: &str,
        network: &str,
        asset: &str,
        nonce: &str,
    ) -> Self {
        let msg = Self::canonical_message(resource, amount, pay_to, network, asset, nonce);
        let sig = payer_key.sign(msg.as_bytes());
        Self {
            scheme: "exact".to_string(),
            network: network.to_string(),
            asset: asset.to_string(),
            amount,
            pay_to: pay_to.to_string(),
            resource: resource.to_string(),
            nonce: nonce.to_string(),
            payer_pubkey_hex: hex_encode(&payer_key.verifying_key().to_bytes()),
            signature_hex: hex_encode(&sig.to_bytes()),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ProbeAuditRequest {
    pub endpoint: String,
    pub baseline: ProbeBaselineFile,
    pub api_key: Option<String>,
    pub model: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ScanAuditRequest {
    pub filename: String,
}

#[derive(Debug, Deserialize)]
pub struct VerifyReceiptRequest {
    pub receipt: ForensicReceipt,
    pub expected_public_key_hex: Option<String>,
    pub keyring: Option<TrustKeyring>,
    pub min_quorum: Option<usize>,
}

fn attach_security_headers(mut resp: Response) -> Response {
    let headers = resp.headers_mut();
    headers.insert(
        "x-content-type-options",
        HeaderValue::from_static("nosniff"),
    );
    headers.insert("x-frame-options", HeaderValue::from_static("DENY"));
    headers.insert("cache-control", HeaderValue::from_static("no-store"));
    resp
}

pub fn build_router(state: GatewayState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/ready", get(ready_handler))
        .route("/metrics", get(metrics_handler))
        .route("/v1/verify", post(verify_handler))
        .route("/v1/audit/probe", post(audit_probe_handler))
        .route("/v1/audit/scan", post(audit_scan_handler))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(state)
}

async fn health_handler(State(state): State<GatewayState>) -> Response {
    let vk = state.signing_key.verifying_key();
    attach_security_headers(
        Json(serde_json::json!({
            "status": "ok",
            "version": env!("CARGO_PKG_VERSION"),
            "x402_version": X402_VERSION,
            "gateway_key_id": compute_key_id(&vk),
            "gateway_public_key_hex": hex_encode(&vk.to_bytes()),
            "network": state.config.network,
            "asset": state.config.asset,
            "amount_units": state.config.amount_units,
            "pay_to": state.config.pay_to,
        }))
        .into_response(),
    )
}

async fn ready_handler(State(state): State<GatewayState>) -> Response {
    let scan_dir_ok = state.config.allowed_scan_dir.exists();
    let status = if scan_dir_ok {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    attach_security_headers(
        (
            status,
            Json(serde_json::json!({
                "ready": scan_dir_ok,
                "version": env!("CARGO_PKG_VERSION"),
            })),
        )
            .into_response(),
    )
}

async fn metrics_handler(State(state): State<GatewayState>) -> Response {
    let body = state.metrics.render_prometheus();
    attach_security_headers(
        (
            StatusCode::OK,
            [(
                axum::http::header::CONTENT_TYPE,
                "text/plain; version=0.0.4; charset=utf-8",
            )],
            body,
        )
            .into_response(),
    )
}

async fn verify_handler(
    State(state): State<GatewayState>,
    Json(req): Json<VerifyReceiptRequest>,
) -> Response {
    state
        .metrics
        .verify_calls_total
        .fetch_add(1, Ordering::Relaxed);

    if let Some(ref kr) = req.keyring {
        let min_q = req.min_quorum.unwrap_or(1);
        return attach_security_headers(match kr.verify_quorum(&req.receipt, min_q) {
            Ok(report) => (StatusCode::OK, Json(report)).into_response(),
            Err(err) => (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(serde_json::json!({ "verified": false, "error": err.to_string() })),
            )
                .into_response(),
        });
    }

    let expected_vk = match req.expected_public_key_hex {
        Some(ref hex_pk) => match verifying_key_from_hex(hex_pk) {
            Ok(vk) => Some(vk),
            Err(err) => {
                return attach_security_headers(
                    (
                        StatusCode::BAD_REQUEST,
                        Json(serde_json::json!({ "verified": false, "error": err.to_string() })),
                    )
                        .into_response(),
                );
            }
        },
        None => None,
    };

    attach_security_headers(match verify_receipt(&req.receipt, expected_vk.as_ref()) {
        Ok(()) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "verified": true,
                "schema": req.receipt.schema,
                "receipt_id": req.receipt.receipt_id,
                "verdict": req.receipt.verdict,
                "key_id": req.receipt.signature.as_ref().map(|s| s.key_id.as_str()),
                "co_signatures": req.receipt.co_signatures.len(),
            })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(serde_json::json!({
                "verified": false,
                "error": err.to_string(),
            })),
        )
            .into_response(),
    })
}

fn client_key_from_headers(headers: &HeaderMap) -> String {
    headers
        .get("x-forwarded-for")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(',').next())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "local".to_string())
}

fn payment_required_response(
    state: &GatewayState,
    resource: &str,
    description: &str,
    reason: &str,
) -> Response {
    state
        .metrics
        .challenges_402_total
        .fetch_add(1, Ordering::Relaxed);

    let config = &state.config;
    let challenge = X402Challenge {
        x402_version: X402_VERSION,
        error: reason.to_string(),
        accepts: vec![X402PaymentRequirement {
            scheme: "exact".to_string(),
            network: config.network.clone(),
            max_amount_required: config.amount_units.to_string(),
            asset: config.asset.clone(),
            pay_to: config.pay_to.clone(),
            resource: resource.to_string(),
            description: description.to_string(),
        }],
    };
    let mut resp = (StatusCode::PAYMENT_REQUIRED, Json(&challenge)).into_response();
    if let Ok(compact) = serde_json::to_string(&challenge) {
        if let Ok(val) = HeaderValue::from_str(&compact) {
            resp.headers_mut().insert("x-payment-required", val);
        }
    }
    attach_security_headers(resp)
}

fn verify_x402_header(
    headers: &HeaderMap,
    state: &GatewayState,
    resource: &str,
) -> Result<X402PaymentProof, String> {
    let raw = headers
        .get("x-payment")
        .ok_or_else(|| "missing X-PAYMENT header".to_string())?
        .to_str()
        .map_err(|_| "non-ASCII X-PAYMENT header".to_string())?;

    let proof: X402PaymentProof =
        serde_json::from_str(raw).map_err(|e| format!("invalid X-PAYMENT JSON: {e}"))?;

    if proof.scheme != "exact" {
        return Err(format!("unsupported x402 scheme '{}'", proof.scheme));
    }
    if proof.network != state.config.network {
        return Err(format!(
            "network mismatch: expected '{}', got '{}'",
            state.config.network, proof.network
        ));
    }
    if proof.asset != state.config.asset {
        return Err(format!(
            "asset mismatch: expected '{}', got '{}'",
            state.config.asset, proof.asset
        ));
    }
    if proof.pay_to != state.config.pay_to {
        return Err("pay_to recipient mismatch".to_string());
    }
    if proof.resource != resource {
        return Err(format!(
            "resource mismatch: expected '{resource}', got '{}'",
            proof.resource
        ));
    }
    if proof.amount < state.config.amount_units {
        return Err(format!(
            "insufficient payment amount: required {}, got {}",
            state.config.amount_units, proof.amount
        ));
    }
    if proof.nonce.trim().is_empty() || proof.nonce.len() > 128 {
        return Err("payment nonce must be 1..=128 characters".to_string());
    }

    let vk = verifying_key_from_hex(&proof.payer_pubkey_hex)
        .map_err(|e| format!("invalid payer public key: {e}"))?;
    let sig_bytes =
        hex_decode(&proof.signature_hex).map_err(|e| format!("invalid signature hex: {e}"))?;
    if sig_bytes.len() != 64 {
        return Err("signature must be 64 bytes".to_string());
    }
    let mut sig_arr = [0u8; 64];
    sig_arr.copy_from_slice(&sig_bytes);
    let sig = Signature::from_bytes(&sig_arr);

    let msg = X402PaymentProof::canonical_message(
        &proof.resource,
        proof.amount,
        &proof.pay_to,
        &proof.network,
        &proof.asset,
        &proof.nonce,
    );
    vk.verify(msg.as_bytes(), &sig)
        .map_err(|_| "invalid Ed25519 payment proof signature".to_string())?;

    let now = Instant::now();
    let ttl = Duration::from_secs(NONCE_TTL_SECS);
    let mut nonces = state
        .spent_nonces
        .lock()
        .map_err(|_| "internal nonce lock poisoned".to_string())?;
    if nonces.len() >= MAX_CACHED_NONCES {
        nonces.retain(|_, seen_at| now.duration_since(*seen_at) < ttl);
    }
    let replay_key = format!("{}:{}", proof.payer_pubkey_hex, proof.nonce);
    if nonces.contains_key(&replay_key) {
        return Err("payment nonce already redeemed (replay rejected)".to_string());
    }
    nonces.insert(replay_key, now);

    state
        .metrics
        .payments_settled_total
        .fetch_add(1, Ordering::Relaxed);
    Ok(proof)
}

async fn audit_probe_handler(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    Json(req): Json<ProbeAuditRequest>,
) -> Response {
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
    if !state.check_rate_limit(&client_key_from_headers(&headers)) {
        state
            .metrics
            .rate_limited_429_total
            .fetch_add(1, Ordering::Relaxed);
        return attach_security_headers(
            (
                StatusCode::TOO_MANY_REQUESTS,
                Json(serde_json::json!({ "error": "rate limit exceeded" })),
            )
                .into_response(),
        );
    }

    let resource = "/v1/audit/probe";
    let proof = match verify_x402_header(&headers, &state, resource) {
        Ok(p) => p,
        Err(reason) => {
            return payment_required_response(
                &state,
                resource,
                "Weight-Diff remote inference API logprob drift audit",
                &reason,
            );
        }
    };

    attach_security_headers(
        match probe_remote_endpoint(
            &req.endpoint,
            &req.baseline,
            req.api_key.as_deref(),
            req.model.as_deref(),
            Some(state.signing_key.as_ref()),
        )
        .await
        {
            Ok((report, receipt)) => {
                state.metrics.probes_total.fetch_add(1, Ordering::Relaxed);
                if report.verdict == DriftVerdict::DriftDetected {
                    state
                        .metrics
                        .probes_drift_detected
                        .fetch_add(1, Ordering::Relaxed);
                }
                state.maybe_append_ledger(&receipt);

                let mut resp = (StatusCode::OK, Json(receipt)).into_response();
                let settlement = serde_json::json!({
                    "settled": true,
                    "nonce": proof.nonce,
                    "amount": proof.amount,
                    "asset": proof.asset,
                });
                if let Ok(val) = HeaderValue::from_str(&settlement.to_string()) {
                    resp.headers_mut().insert("x-payment-response", val);
                }
                resp
            }
            Err(err) => (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": err.to_string() })),
            )
                .into_response(),
        },
    )
}

async fn audit_scan_handler(
    State(state): State<GatewayState>,
    headers: HeaderMap,
    Json(req): Json<ScanAuditRequest>,
) -> Response {
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
    if !state.check_rate_limit(&client_key_from_headers(&headers)) {
        state
            .metrics
            .rate_limited_429_total
            .fetch_add(1, Ordering::Relaxed);
        return attach_security_headers(
            (
                StatusCode::TOO_MANY_REQUESTS,
                Json(serde_json::json!({ "error": "rate limit exceeded" })),
            )
                .into_response(),
        );
    }

    let resource = "/v1/audit/scan";
    let proof = match verify_x402_header(&headers, &state, resource) {
        Ok(p) => p,
        Err(reason) => {
            return payment_required_response(
                &state,
                resource,
                "Weight-Diff offline BF16 safetensors forensic scan",
                &reason,
            );
        }
    };

    if req.filename.contains("..") || req.filename.starts_with('/') || req.filename.contains('\\') {
        return attach_security_headers(
            (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": "invalid filename: path traversal rejected" })),
            )
                .into_response(),
        );
    }

    let allowed_root = match state.config.allowed_scan_dir.canonicalize() {
        Ok(p) => p,
        Err(err) => {
            return attach_security_headers(
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({ "error": format!("scan root invalid: {err}") })),
                )
                    .into_response(),
            );
        }
    };
    let candidate = state.config.allowed_scan_dir.join(&req.filename);
    let canonical_target = match candidate.canonicalize() {
        Ok(p) if p.starts_with(&allowed_root) => p,
        _ => {
            return attach_security_headers(
                (
                    StatusCode::BAD_REQUEST,
                    Json(
                        serde_json::json!({ "error": "target not found or outside allowed scan root" }),
                    ),
                )
                    .into_response(),
            );
        }
    };

    attach_security_headers(
        match scan_and_sign_safetensors(
            &canonical_target,
            ScanConfig::default(),
            Some(state.signing_key.as_ref()),
        ) {
            Ok((report, receipt)) => {
                state.metrics.scans_total.fetch_add(1, Ordering::Relaxed);
                if !report.verdict.is_genuine() {
                    state
                        .metrics
                        .scans_quantization_detected
                        .fetch_add(1, Ordering::Relaxed);
                }
                state.maybe_append_ledger(&receipt);

                let mut resp = (StatusCode::OK, Json(receipt)).into_response();
                let settlement = serde_json::json!({
                    "settled": true,
                    "nonce": proof.nonce,
                    "amount": proof.amount,
                    "asset": proof.asset,
                });
                if let Ok(val) = HeaderValue::from_str(&settlement.to_string()) {
                    resp.headers_mut().insert("x-payment-response", val);
                }
                resp
            }
            Err(err) => (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": err.to_string() })),
            )
                .into_response(),
        },
    )
}
