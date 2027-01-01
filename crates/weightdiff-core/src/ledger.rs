use crate::{hex_encode, verify_receipt, CoreError, ForensicReceipt};
use ed25519_dalek::VerifyingKey;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

pub const GENESIS_PREV_HASH: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LedgerEntry {
    pub sequence: u64,
    pub prev_entry_sha256: String,
    pub entry_sha256: String,
    pub receipt: ForensicReceipt,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LedgerVerificationSummary {
    pub entries_verified: usize,
    pub head_sequence: u64,
    pub head_sha256: String,
    pub all_receipts_signed: bool,
}

fn compute_entry_hash(
    sequence: u64,
    prev_entry_sha256: &str,
    receipt: &ForensicReceipt,
) -> Result<String, CoreError> {
    let receipt_bytes = serde_json::to_vec(receipt)?;
    let mut hasher = Sha256::new();
    hasher.update(b"weightdiff.ledger.v1:");
    hasher.update(sequence.to_le_bytes());
    hasher.update(prev_entry_sha256.as_bytes());
    hasher.update(&receipt_bytes);
    Ok(hex_encode(&hasher.finalize()))
}

/// Appends a forensic receipt to a local tamper-evident hash-chained JSONL audit ledger.
pub fn append_ledger_entry(
    ledger_path: &Path,
    receipt: ForensicReceipt,
) -> Result<LedgerEntry, CoreError> {
    let (next_seq, prev_hash) = if ledger_path.exists() {
        let content = fs::read_to_string(ledger_path)?;
        let mut last: Option<LedgerEntry> = None;
        for (idx, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let entry: LedgerEntry = serde_json::from_str(trimmed).map_err(|e| {
                CoreError::LedgerError(format!("malformed ledger line {}: {e}", idx + 1))
            })?;
            last = Some(entry);
        }
        match last {
            Some(e) => (e.sequence + 1, e.entry_sha256),
            None => (1, GENESIS_PREV_HASH.to_string()),
        }
    } else {
        (1, GENESIS_PREV_HASH.to_string())
    };

    let entry_sha256 = compute_entry_hash(next_seq, &prev_hash, &receipt)?;
    let entry = LedgerEntry {
        sequence: next_seq,
        prev_entry_sha256: prev_hash,
        entry_sha256,
        receipt,
    };

    let line = serde_json::to_string(&entry)?;
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(ledger_path)?;
    writeln!(file, "{line}")?;
    file.flush()?;
    Ok(entry)
}

/// Verifies every hash link, sequence number, and Ed25519 receipt signature in the JSONL audit ledger.
pub fn verify_ledger_file(
    ledger_path: &Path,
    expected_public_key: Option<&VerifyingKey>,
    require_signatures: bool,
) -> Result<LedgerVerificationSummary, CoreError> {
    let content = fs::read_to_string(ledger_path)?;
    let mut expected_seq = 1u64;
    let mut expected_prev = GENESIS_PREV_HASH.to_string();
    let mut count = 0usize;
    let mut all_signed = true;

    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let entry: LedgerEntry = serde_json::from_str(trimmed).map_err(|e| {
            CoreError::LedgerError(format!("line {}: invalid JSON: {e}", idx + 1))
        })?;

        if entry.sequence != expected_seq {
            return Err(CoreError::LedgerError(format!(
                "line {}: sequence discontinuity (expected {}, got {})",
                idx + 1,
                expected_seq,
                entry.sequence
            )));
        }
        if entry.prev_entry_sha256 != expected_prev {
            return Err(CoreError::LedgerError(format!(
                "line {}: broken hash chain (expected prev {}, got {})",
                idx + 1,
                expected_prev,
                entry.prev_entry_sha256
            )));
        }
        let recomputed =
            compute_entry_hash(entry.sequence, &entry.prev_entry_sha256, &entry.receipt)?;
        if recomputed != entry.entry_sha256 {
            return Err(CoreError::LedgerError(format!(
                "line {}: entry_sha256 tamper detected",
                idx + 1
            )));
        }

        if entry.receipt.signature.is_some() {
            verify_receipt(&entry.receipt, expected_public_key)?;
        } else {
            all_signed = false;
            if require_signatures {
                return Err(CoreError::LedgerError(format!(
                    "line {}: unsigned receipt rejected by policy",
                    idx + 1
                )));
            }
        }

        expected_prev = entry.entry_sha256;
        expected_seq += 1;
        count += 1;
    }

    if count == 0 {
        return Err(CoreError::LedgerError("ledger file is empty".to_string()));
    }

    Ok(LedgerVerificationSummary {
        entries_verified: count,
        head_sequence: expected_seq - 1,
        head_sha256: expected_prev,
        all_receipts_signed: all_signed,
    })
}
