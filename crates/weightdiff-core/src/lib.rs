pub mod bf16_forensics;
pub mod keyring;
pub mod ledger;
pub mod logprob_drift;
pub mod sarif;

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use rand::rngs::OsRng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub const RECEIPT_SCHEMA_V1: &str = "weightdiff.receipt.v1";

#[derive(Debug)]
pub enum CoreError {
    Io(std::io::Error),
    Json(serde_json::Error),
    Http(reqwest::Error),
    InvalidSafetensors(String),
    InvalidKey(String),
    SignatureError(String),
    BudgetExceeded(String),
    RemoteApi(String),
    LedgerError(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoreError::Io(e) => write!(f, "I/O error: {e}"),
            CoreError::Json(e) => write!(f, "JSON error: {e}"),
            CoreError::Http(e) => write!(f, "HTTP error: {e}"),
            CoreError::InvalidSafetensors(msg) => write!(f, "Invalid safetensors file: {msg}"),
            CoreError::InvalidKey(msg) => write!(f, "Invalid Ed25519 key: {msg}"),
            CoreError::SignatureError(msg) => write!(f, "Signature verification error: {msg}"),
            CoreError::BudgetExceeded(msg) => write!(f, "Probe budget exceeded: {msg}"),
            CoreError::RemoteApi(msg) => write!(f, "Remote inference API error: {msg}"),
            CoreError::LedgerError(msg) => write!(f, "Audit ledger integrity error: {msg}"),
        }
    }
}

impl std::error::Error for CoreError {}

impl From<std::io::Error> for CoreError {
    fn from(value: std::io::Error) -> Self {
        CoreError::Io(value)
    }
}

impl From<serde_json::Error> for CoreError {
    fn from(value: serde_json::Error) -> Self {
        CoreError::Json(value)
    }
}

impl From<reqwest::Error> for CoreError {
    fn from(value: reqwest::Error) -> Self {
        CoreError::Http(value)
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn hex_decode(input: &str) -> Result<Vec<u8>, CoreError> {
    let s = input.trim();
    if !s.len().is_multiple_of(2) {
        return Err(CoreError::InvalidKey("odd-length hex string".to_string()));
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for &pair in bytes.as_chunks::<2>().0 {
        let hi = decode_nibble(pair[0])?;
        let lo = decode_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn decode_nibble(b: u8) -> Result<u8, CoreError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(CoreError::InvalidKey(format!(
            "invalid hex character: {}",
            b as char
        ))),
    }
}

/// Computes a deterministic key identifier `wdkey_<16 hex chars>` from an Ed25519 public key.
pub fn compute_key_id(verifying_key: &VerifyingKey) -> String {
    let digest = Sha256::digest(verifying_key.to_bytes());
    format!("wdkey_{}", hex_encode(&digest[..8]))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ed25519KeypairFile {
    pub algorithm: String,
    pub key_id: String,
    pub private_key_hex: String,
    pub public_key_hex: String,
}

pub fn generate_keypair() -> (SigningKey, Ed25519KeypairFile) {
    let mut csprng = OsRng;
    let signing_key = SigningKey::generate(&mut csprng);
    let verifying_key = signing_key.verifying_key();
    let file = Ed25519KeypairFile {
        algorithm: "Ed25519".to_string(),
        key_id: compute_key_id(&verifying_key),
        private_key_hex: hex_encode(&signing_key.to_bytes()),
        public_key_hex: hex_encode(&verifying_key.to_bytes()),
    };
    (signing_key, file)
}

pub fn load_signing_key(path: &Path) -> Result<SigningKey, CoreError> {
    let raw = fs::read_to_string(path)?;
    let trimmed = raw.trim();
    if trimmed.starts_with('{') {
        let keyfile: Ed25519KeypairFile = serde_json::from_str(trimmed)?;
        signing_key_from_hex(&keyfile.private_key_hex)
    } else {
        signing_key_from_hex(trimmed)
    }
}

pub fn signing_key_from_hex(hex_str: &str) -> Result<SigningKey, CoreError> {
    let bytes = hex_decode(hex_str)?;
    if bytes.len() != 32 {
        return Err(CoreError::InvalidKey(format!(
            "expected 32-byte Ed25519 private key, got {} bytes",
            bytes.len()
        )));
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&bytes);
    Ok(SigningKey::from_bytes(&arr))
}

pub fn verifying_key_from_hex(hex_str: &str) -> Result<VerifyingKey, CoreError> {
    let bytes = hex_decode(hex_str)?;
    if bytes.len() != 32 {
        return Err(CoreError::InvalidKey(format!(
            "expected 32-byte Ed25519 public key, got {} bytes",
            bytes.len()
        )));
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&bytes);
    VerifyingKey::from_bytes(&arr).map_err(|e| CoreError::InvalidKey(e.to_string()))
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptKind {
    SafetensorsBf16Scan,
    RemoteLogprobProbe,
    CheckpointDiff,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReceiptSignature {
    pub algorithm: String,
    pub key_id: String,
    pub public_key_hex: String,
    pub payload_sha256_hex: String,
    pub signature_hex: String,
}

#[derive(Debug, Clone, Serialize)]
struct UnsignedReceiptBody<'a> {
    schema: &'a str,
    receipt_id: &'a str,
    timestamp_unix_ms: u64,
    kind: &'a ReceiptKind,
    verdict: &'a str,
    payload: &'a serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForensicReceipt {
    pub schema: String,
    pub receipt_id: String,
    pub timestamp_unix_ms: u64,
    pub kind: ReceiptKind,
    pub verdict: String,
    pub payload: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature: Option<ReceiptSignature>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub co_signatures: Vec<ReceiptSignature>,
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn canonicalize_json_value(v: serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                serde_json::Value::Number(n)
            } else if let Some(f) = n.as_f64() {
                let rounded = (f * 1_000_000.0).round() / 1_000_000.0;
                let clean = if rounded == 0.0 { 0.0 } else { rounded };
                serde_json::Number::from_f64(clean)
                    .map(serde_json::Value::Number)
                    .unwrap_or(serde_json::Value::Number(n))
            } else {
                serde_json::Value::Number(n)
            }
        }
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.into_iter().map(canonicalize_json_value).collect())
        }
        serde_json::Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, val) in map {
                out.insert(k, canonicalize_json_value(val));
            }
            serde_json::Value::Object(out)
        }
        other => other,
    }
}

fn sign_canonical_bytes(canonical: &[u8], sk: &SigningKey) -> ReceiptSignature {
    let payload_sha256 = Sha256::digest(canonical);
    let sig = sk.sign(canonical);
    let vk = sk.verifying_key();
    ReceiptSignature {
        algorithm: "Ed25519".to_string(),
        key_id: compute_key_id(&vk),
        public_key_hex: hex_encode(&vk.to_bytes()),
        payload_sha256_hex: hex_encode(&payload_sha256),
        signature_hex: hex_encode(&sig.to_bytes()),
    }
}

pub fn build_receipt<T: Serialize>(
    kind: ReceiptKind,
    verdict: impl Into<String>,
    payload: &T,
    signing_key: Option<&SigningKey>,
) -> Result<ForensicReceipt, CoreError> {
    let payload_value = canonicalize_json_value(serde_json::to_value(payload)?);
    let timestamp_unix_ms = now_unix_ms();
    let verdict_str = verdict.into();

    let mut id_hasher = Sha256::new();
    id_hasher.update(RECEIPT_SCHEMA_V1.as_bytes());
    id_hasher.update(timestamp_unix_ms.to_le_bytes());
    id_hasher.update(verdict_str.as_bytes());
    id_hasher.update(serde_json::to_vec(&payload_value)?);
    let id_digest = id_hasher.finalize();
    let receipt_id = format!("wd_{}", hex_encode(&id_digest[..12]));

    let mut receipt = ForensicReceipt {
        schema: RECEIPT_SCHEMA_V1.to_string(),
        receipt_id,
        timestamp_unix_ms,
        kind,
        verdict: verdict_str,
        payload: payload_value,
        signature: None,
        co_signatures: Vec::new(),
    };

    if let Some(sk) = signing_key {
        let canonical = canonical_receipt_bytes(&receipt)?;
        receipt.signature = Some(sign_canonical_bytes(&canonical, sk));
    }

    Ok(receipt)
}

/// Appends an additional Ed25519 co-signature to an existing `ForensicReceipt` for M-of-N quorum attestation.
pub fn cosign_receipt(
    receipt: &mut ForensicReceipt,
    signing_key: &SigningKey,
) -> Result<ReceiptSignature, CoreError> {
    let canonical = canonical_receipt_bytes(receipt)?;
    let sig = sign_canonical_bytes(&canonical, signing_key);
    if receipt.signature.is_none() {
        receipt.signature = Some(sig.clone());
    } else {
        let already_present = receipt
            .signature
            .as_ref()
            .is_some_and(|s| s.key_id == sig.key_id)
            || receipt.co_signatures.iter().any(|s| s.key_id == sig.key_id);
        if !already_present {
            receipt.co_signatures.push(sig.clone());
        }
    }
    Ok(sig)
}

pub fn canonical_receipt_bytes(receipt: &ForensicReceipt) -> Result<Vec<u8>, CoreError> {
    let body = UnsignedReceiptBody {
        schema: &receipt.schema,
        receipt_id: &receipt.receipt_id,
        timestamp_unix_ms: receipt.timestamp_unix_ms,
        kind: &receipt.kind,
        verdict: &receipt.verdict,
        payload: &receipt.payload,
    };
    Ok(serde_json::to_vec(&body)?)
}

pub fn verify_receipt(
    receipt: &ForensicReceipt,
    expected_public_key: Option<&VerifyingKey>,
) -> Result<(), CoreError> {
    if receipt.schema != RECEIPT_SCHEMA_V1 {
        return Err(CoreError::SignatureError(format!(
            "unsupported receipt schema: {}",
            receipt.schema
        )));
    }
    let sig_block = receipt
        .signature
        .as_ref()
        .ok_or_else(|| CoreError::SignatureError("receipt is unsigned".to_string()))?;

    if sig_block.algorithm != "Ed25519" {
        return Err(CoreError::SignatureError(format!(
            "unsupported signature algorithm: {}",
            sig_block.algorithm
        )));
    }

    let embedded_vk = verifying_key_from_hex(&sig_block.public_key_hex)?;
    let computed_kid = compute_key_id(&embedded_vk);
    if sig_block.key_id != computed_kid {
        return Err(CoreError::SignatureError(format!(
            "key_id mismatch: expected {computed_kid}, got {}",
            sig_block.key_id
        )));
    }
    if let Some(expected) = expected_public_key {
        if expected.to_bytes() != embedded_vk.to_bytes() {
            return Err(CoreError::SignatureError(
                "receipt public key does not match expected key".to_string(),
            ));
        }
    }

    let canonical = canonical_receipt_bytes(receipt)?;
    let expected_sha = hex_encode(&Sha256::digest(&canonical));
    if expected_sha != sig_block.payload_sha256_hex {
        return Err(CoreError::SignatureError(
            "canonical payload SHA-256 mismatch".to_string(),
        ));
    }

    let sig_bytes = hex_decode(&sig_block.signature_hex)?;
    if sig_bytes.len() != 64 {
        return Err(CoreError::SignatureError(format!(
            "expected 64-byte Ed25519 signature, got {} bytes",
            sig_bytes.len()
        )));
    }
    let mut sig_arr = [0u8; 64];
    sig_arr.copy_from_slice(&sig_bytes);
    let signature = Signature::from_bytes(&sig_arr);

    embedded_vk
        .verify(&canonical, &signature)
        .map_err(|e| CoreError::SignatureError(format!("Ed25519 verification failed: {e}")))
}
