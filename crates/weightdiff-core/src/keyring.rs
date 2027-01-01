use crate::{
    canonical_receipt_bytes, compute_key_id, hex_decode, hex_encode, now_unix_ms,
    verifying_key_from_hex, CoreError, ForensicReceipt, ReceiptSignature, RECEIPT_SCHEMA_V1,
};
use ed25519_dalek::{Signature, Verifier};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrustedKeyEntry {
    pub key_id: String,
    pub public_key_hex: String,
    pub role: String,
    #[serde(default)]
    pub not_before_unix_ms: Option<u64>,
    #[serde(default)]
    pub not_after_unix_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RevokedKeyEntry {
    pub key_id: String,
    pub revoked_at_unix_ms: u64,
    pub reason: String,
}

/// Enterprise Trust Keyring with Key Revocation List (KRL) and M-of-N quorum policy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrustKeyring {
    pub schema: String,
    pub trusted_keys: Vec<TrustedKeyEntry>,
    #[serde(default)]
    pub revoked_keys: Vec<RevokedKeyEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuorumVerificationReport {
    pub verified: bool,
    pub required_quorum: usize,
    pub valid_signers: Vec<String>,
    pub rejected_signers: Vec<String>,
}

impl TrustKeyring {
    pub fn load(path: &Path) -> Result<Self, CoreError> {
        let raw = fs::read_to_string(path)?;
        Ok(serde_json::from_str(&raw)?)
    }

    /// Verifies a `ForensicReceipt` against this keyring, enforcing KRL revocation checks,
    /// key validity windows, distinct-signer counting, and `min_quorum` (M-of-N).
    pub fn verify_quorum(
        &self,
        receipt: &ForensicReceipt,
        min_quorum: usize,
    ) -> Result<QuorumVerificationReport, CoreError> {
        if min_quorum == 0 {
            return Err(CoreError::SignatureError(
                "min_quorum must be at least 1".to_string(),
            ));
        }
        if receipt.schema != RECEIPT_SCHEMA_V1 {
            return Err(CoreError::SignatureError(format!(
                "unsupported receipt schema: {}",
                receipt.schema
            )));
        }

        let canonical = canonical_receipt_bytes(receipt)?;
        let expected_sha = hex_encode(&Sha256::digest(&canonical));
        let now_ms = now_unix_ms();

        let trusted_map: BTreeMap<&str, &TrustedKeyEntry> = self
            .trusted_keys
            .iter()
            .map(|k| (k.key_id.as_str(), k))
            .collect();
        let revoked_map: BTreeMap<&str, &RevokedKeyEntry> = self
            .revoked_keys
            .iter()
            .map(|r| (r.key_id.as_str(), r))
            .collect();

        let mut all_sigs: Vec<&ReceiptSignature> = Vec::new();
        if let Some(ref primary) = receipt.signature {
            all_sigs.push(primary);
        }
        for co in &receipt.co_signatures {
            all_sigs.push(co);
        }

        if all_sigs.is_empty() {
            return Err(CoreError::SignatureError("receipt has no signatures".to_string()));
        }

        let mut valid_signers = BTreeSet::new();
        let mut rejected_signers = Vec::new();

        for sig_block in all_sigs {
            if sig_block.algorithm != "Ed25519" {
                rejected_signers.push(format!("{}:unsupported_algorithm", sig_block.key_id));
                continue;
            }
            if let Some(rev) = revoked_map.get(sig_block.key_id.as_str()) {
                rejected_signers.push(format!("{}:revoked({})", sig_block.key_id, rev.reason));
                continue;
            }
            let Some(trusted) = trusted_map.get(sig_block.key_id.as_str()) else {
                rejected_signers.push(format!("{}:untrusted_key", sig_block.key_id));
                continue;
            };
            if let Some(nb) = trusted.not_before_unix_ms {
                if now_ms < nb {
                    rejected_signers.push(format!("{}:not_yet_valid", sig_block.key_id));
                    continue;
                }
            }
            if let Some(na) = trusted.not_after_unix_ms {
                if now_ms > na {
                    rejected_signers.push(format!("{}:expired", sig_block.key_id));
                    continue;
                }
            }
            if sig_block.public_key_hex != trusted.public_key_hex {
                rejected_signers.push(format!("{}:pubkey_mismatch", sig_block.key_id));
                continue;
            }
            if sig_block.payload_sha256_hex != expected_sha {
                rejected_signers.push(format!("{}:payload_sha256_mismatch", sig_block.key_id));
                continue;
            }

            let vk = match verifying_key_from_hex(&sig_block.public_key_hex) {
                Ok(v) => v,
                Err(_) => {
                    rejected_signers.push(format!("{}:invalid_pubkey", sig_block.key_id));
                    continue;
                }
            };
            if compute_key_id(&vk) != sig_block.key_id {
                rejected_signers.push(format!("{}:key_id_mismatch", sig_block.key_id));
                continue;
            }

            let sig_bytes = match hex_decode(&sig_block.signature_hex) {
                Ok(b) if b.len() == 64 => b,
                _ => {
                    rejected_signers.push(format!("{}:invalid_sig_len", sig_block.key_id));
                    continue;
                }
            };
            let mut sig_arr = [0u8; 64];
            sig_arr.copy_from_slice(&sig_bytes);
            let signature = Signature::from_bytes(&sig_arr);

            if vk.verify(&canonical, &signature).is_ok() {
                valid_signers.insert(sig_block.key_id.clone());
            } else {
                rejected_signers.push(format!("{}:bad_ed25519_sig", sig_block.key_id));
            }
        }

        if valid_signers.len() < min_quorum {
            return Err(CoreError::SignatureError(format!(
                "quorum not met: {} valid trusted signer(s) < required {} (rejected: [{}])",
                valid_signers.len(),
                min_quorum,
                rejected_signers.join(", ")
            )));
        }

        Ok(QuorumVerificationReport {
            verified: true,
            required_quorum: min_quorum,
            valid_signers: valid_signers.into_iter().collect(),
            rejected_signers,
        })
    }
}
