use crate::{build_receipt, hex_encode, CoreError, ForensicReceipt, ReceiptKind};
use ed25519_dalek::SigningKey;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const BLOCK_ELEMENTS: usize = 128;
pub const BLOCK_BYTES: usize = BLOCK_ELEMENTS * 2; // 256 bytes per 128-element BF16 block
const MAX_HEADER_BYTES: usize = 100 * 1024 * 1024;
const FULL_HASH_LIMIT_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ForensicClassification {
    #[serde(rename = "INT4_NF4_DEQUANTIZED")]
    Int4Nf4Dequantized,
    #[serde(rename = "FP8_E4M3_DEQUANTIZED")]
    Fp8E4m3Dequantized,
    #[serde(rename = "GENUINE_BF16")]
    GenuineBf16,
    #[serde(rename = "ANOMALOUS_QUANTIZED")]
    AnomalousQuantized,
}

impl ForensicClassification {
    pub fn as_str(&self) -> &'static str {
        match self {
            ForensicClassification::Int4Nf4Dequantized => "INT4_NF4_DEQUANTIZED",
            ForensicClassification::Fp8E4m3Dequantized => "FP8_E4M3_DEQUANTIZED",
            ForensicClassification::GenuineBf16 => "GENUINE_BF16",
            ForensicClassification::AnomalousQuantized => "ANOMALOUS_QUANTIZED",
        }
    }

    pub fn is_genuine(&self) -> bool {
        matches!(self, ForensicClassification::GenuineBf16)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BlockMetrics {
    pub u_128: u16,
    /// Cardinality after masking out the lowest 2 mantissa bits (`v & 0xFFFC`).
    /// Defeats adversarial LSB-dither / noise-injection attacks over quantized codebooks.
    pub u_128_hi5: u16,
    pub h_low4: f64,
    pub chi2_low4: f64,
    pub bitplane_entropy: [f64; 7],
    pub lsb_dither_suspected: bool,
    pub classification: ForensicClassification,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorForensicReport {
    pub shard_file: String,
    pub name: String,
    pub shape: Vec<usize>,
    pub total_elements: usize,
    pub blocks_evaluated: usize,
    pub mean_u_128: f64,
    pub mean_u_128_hi5: f64,
    pub min_u_128: u16,
    pub max_u_128: u16,
    pub mean_h_low4: f64,
    pub mean_chi2_low4: f64,
    pub bitplane_entropy: [f64; 7],
    pub lsb_dither_evasion_detected: bool,
    pub int4_nf4_blocks: usize,
    pub fp8_e4m3_blocks: usize,
    pub genuine_bf16_blocks: usize,
    pub anomalous_blocks: usize,
    pub classification: ForensicClassification,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanReport {
    pub file_path: String,
    pub shards_scanned: usize,
    pub file_size_bytes: u64,
    pub file_digest_sha256: String,
    pub digest_mode: String,
    pub bf16_tensors_scanned: usize,
    pub skipped_1d_tensors: usize,
    pub total_blocks_evaluated: usize,
    pub mean_u_128: f64,
    pub mean_u_128_hi5: f64,
    pub mean_h_low4: f64,
    pub mean_chi2_low4: f64,
    pub bitplane_entropy: [f64; 7],
    pub lsb_dither_evasion_detected: bool,
    pub int4_nf4_ratio: f64,
    pub fp8_e4m3_ratio: f64,
    pub genuine_bf16_ratio: f64,
    pub anomalous_ratio: f64,
    pub mixed_layer_tampering: bool,
    pub tampered_layer_fraction: f64,
    pub compromised_tensors: Vec<String>,
    pub scan_duration_ms: f64,
    pub verdict: ForensicClassification,
    pub tensors: Vec<TensorForensicReport>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorDiffEntry {
    pub name: String,
    pub status: String,
    pub baseline_verdict: Option<String>,
    pub candidate_verdict: Option<String>,
    pub delta_u_128: Option<f64>,
    pub delta_h_low4: Option<f64>,
    pub regression: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointDiffReport {
    pub baseline_path: String,
    pub candidate_path: String,
    pub baseline_digest_sha256: String,
    pub candidate_digest_sha256: String,
    pub tensors_compared: usize,
    pub missing_tensors: Vec<String>,
    pub added_tensors: Vec<String>,
    pub regressed_tensors: Vec<String>,
    pub verdict: String,
    pub entries: Vec<TensorDiffEntry>,
}

#[derive(Debug, Clone, Copy)]
pub struct ScanConfig {
    pub max_blocks_per_tensor: usize,
    pub max_total_blocks: usize,
    pub skip_1d_norm_bias: bool,
}

impl Default for ScanConfig {
    fn default() -> Self {
        Self {
            max_blocks_per_tensor: 512,
            max_total_blocks: 8192,
            skip_1d_norm_bias: true,
        }
    }
}

#[derive(Debug, Deserialize)]
struct SafetensorsTensorMeta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: BTreeMap<String, String>,
}

/// Converts an IEEE-754 `f32` to `BF16` (`u16`) using round-to-nearest-even.
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Converts a `BF16` (`u16`) back to IEEE-754 `f32`.
#[inline]
pub fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

#[inline]
fn binary_entropy(ones: u32, total: usize) -> f64 {
    if ones == 0 || ones as usize == total {
        return 0.0;
    }
    let p1 = (ones as f64) / (total as f64);
    let p0 = 1.0 - p1;
    -(p1 * p1.log2() + p0 * p0.log2())
}

#[inline]
fn count_unique_128(mut arr: [u16; BLOCK_ELEMENTS]) -> u16 {
    arr.sort_unstable();
    let mut unique: u16 = 1;
    for i in 1..BLOCK_ELEMENTS {
        if arr[i] != arr[i - 1] {
            unique += 1;
        }
    }
    unique
}

/// Evaluates exact block cardinality `U_128`, upper-mantissa cardinality `U_128_hi5` (anti-dither),
/// 4-bit low-mantissa Shannon entropy `H_low4`, Pearson chi-squared uniformity `chi2_low4`,
/// and 7-bit mantissa bit-plane Shannon entropy over a 128-element (`256-byte`) BF16 block.
pub fn evaluate_bf16_block(block_bytes: &[u8]) -> BlockMetrics {
    debug_assert_eq!(block_bytes.len(), BLOCK_BYTES);

    let mut values = [0u16; BLOCK_ELEMENTS];
    let mut masked_hi5 = [0u16; BLOCK_ELEMENTS];
    let mut nibble_counts = [0u32; 16];
    let mut bit_ones = [0u32; 7];

    for (i, &chunk) in block_bytes.as_chunks::<2>().0.iter().enumerate() {
        let v = u16::from_le_bytes(chunk);
        values[i] = v;
        masked_hi5[i] = v & 0xFFFC;
        let low4 = (v & 0x000F) as usize;
        nibble_counts[low4] += 1;

        for (bit_idx, counter) in bit_ones.iter_mut().enumerate() {
            *counter += ((v >> bit_idx) & 1) as u32;
        }
    }

    let u_128 = count_unique_128(values);
    let u_128_hi5 = count_unique_128(masked_hi5);

    let inv_n = 1.0_f64 / (BLOCK_ELEMENTS as f64);
    let expected = (BLOCK_ELEMENTS as f64) / 16.0;
    let mut h_low4 = 0.0_f64;
    let mut chi2_low4 = 0.0_f64;
    for &count in &nibble_counts {
        let c = count as f64;
        let diff = c - expected;
        chi2_low4 += (diff * diff) / expected;
        if count > 0 {
            let p = c * inv_n;
            h_low4 -= p * p.log2();
        }
    }

    let mut bitplane_entropy = [0.0_f64; 7];
    for (idx, &ones) in bit_ones.iter().enumerate() {
        bitplane_entropy[idx] = binary_entropy(ones, BLOCK_ELEMENTS);
    }

    // Adversarial LSB-dither evasion check:
    // If an attacker adds random 2-bit noise to an INT4/NF4 codebook to inflate U_128,
    // full U_128 rises (>24) while upper-5-mantissa cardinality U_128_hi5 collapses (<=24).
    let lsb_dither_suspected = u_128 > 24 && u_128_hi5 <= 24;

    let mut classification = classify_block(u_128, h_low4);
    if lsb_dither_suspected && classification.is_genuine() {
        classification = ForensicClassification::AnomalousQuantized;
    }

    BlockMetrics {
        u_128,
        u_128_hi5,
        h_low4,
        chi2_low4,
        bitplane_entropy,
        lsb_dither_suspected,
        classification,
    }
}

/// Exact forensic block classification thresholds:
/// - `U_128 <= 16` => `INT4_NF4_DEQUANTIZED`
/// - `16 < U_128 <= 64` => `FP8_E4M3_DEQUANTIZED`
/// - `U_128 > 96 && H_low4 >= 2.8` => `GENUINE_BF16`
/// - otherwise => `ANOMALOUS_QUANTIZED`
#[inline]
pub fn classify_block(u_128: u16, h_low4: f64) -> ForensicClassification {
    if u_128 <= 16 {
        ForensicClassification::Int4Nf4Dequantized
    } else if u_128 <= 64 {
        ForensicClassification::Fp8E4m3Dequantized
    } else if u_128 > 96 && h_low4 >= 2.8 {
        ForensicClassification::GenuineBf16
    } else {
        ForensicClassification::AnomalousQuantized
    }
}

fn aggregate_classification(
    int4_blocks: usize,
    fp8_blocks: usize,
    genuine_blocks: usize,
    anomalous_blocks: usize,
    mean_u_128: f64,
    mean_h_low4: f64,
) -> ForensicClassification {
    let total = int4_blocks + fp8_blocks + genuine_blocks + anomalous_blocks;
    if total == 0 {
        return ForensicClassification::AnomalousQuantized;
    }
    let total_f = total as f64;
    let int4_ratio = (int4_blocks as f64) / total_f;
    let fp8_ratio = (fp8_blocks as f64) / total_f;
    let genuine_ratio = (genuine_blocks as f64) / total_f;

    if int4_ratio >= 0.15 && int4_blocks >= fp8_blocks {
        ForensicClassification::Int4Nf4Dequantized
    } else if fp8_ratio >= 0.15 {
        ForensicClassification::Fp8E4m3Dequantized
    } else if genuine_ratio >= 0.85 && mean_u_128 > 96.0 && mean_h_low4 >= 2.8 {
        ForensicClassification::GenuineBf16
    } else if int4_blocks > fp8_blocks && int4_blocks > anomalous_blocks {
        ForensicClassification::Int4Nf4Dequantized
    } else if fp8_blocks > anomalous_blocks {
        ForensicClassification::Fp8E4m3Dequantized
    } else {
        ForensicClassification::AnomalousQuantized
    }
}

pub fn resolve_shard_paths(path: &Path) -> Result<Vec<PathBuf>, CoreError> {
    if path.is_dir() {
        let index_path = path.join("model.safetensors.index.json");
        if index_path.is_file() {
            return resolve_shard_paths(&index_path);
        }
        let mut shards: Vec<PathBuf> = fs::read_dir(path)?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
            })
            .collect();
        shards.sort();
        if shards.is_empty() {
            return Err(CoreError::InvalidSafetensors(format!(
                "no .safetensors shards found in directory '{}'",
                path.display()
            )));
        }
        return Ok(shards);
    }

    if path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.ends_with(".index.json"))
    {
        let raw = fs::read_to_string(path)?;
        let index: SafetensorsIndex = serde_json::from_str(&raw).map_err(|e| {
            CoreError::InvalidSafetensors(format!("invalid safetensors index JSON: {e}"))
        })?;
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let mut unique = BTreeSet::new();
        for shard_rel in index.weight_map.values() {
            if shard_rel.contains("..") || shard_rel.starts_with('/') || shard_rel.starts_with('\\')
            {
                return Err(CoreError::InvalidSafetensors(format!(
                    "unsafe shard path '{shard_rel}' in index JSON"
                )));
            }
            unique.insert(parent.join(shard_rel));
        }
        if unique.is_empty() {
            return Err(CoreError::InvalidSafetensors(
                "weight_map in index JSON is empty".to_string(),
            ));
        }
        return Ok(unique.into_iter().collect());
    }

    Ok(vec![path.to_path_buf()])
}

struct ShardScanOutput {
    file_size_bytes: u64,
    shard_digest_bytes: [u8; 32],
    full_hashed: bool,
    skipped_1d_tensors: usize,
    tensors: Vec<TensorForensicReport>,
    blocks: usize,
    u_sum: f64,
    u_hi5_sum: f64,
    h_sum: f64,
    chi2_sum: f64,
    bitplane_sum: [f64; 7],
    dither_blocks: usize,
    int4: usize,
    fp8: usize,
    genuine: usize,
    anomalous: usize,
}

fn scan_single_shard(
    shard_path: &Path,
    config: ScanConfig,
    per_shard_budget: usize,
) -> Result<ShardScanOutput, CoreError> {
    let shard_name = shard_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown.safetensors")
        .to_string();

    let file = File::open(shard_path)?;
    let metadata = file.metadata()?;
    let file_size_bytes = metadata.len();

    if file_size_bytes < 8 {
        return Err(CoreError::InvalidSafetensors(format!(
            "shard '{shard_name}' smaller than 8-byte header length prefix"
        )));
    }

    // SAFETY: Read-only offline forensic mapping; file is not mutated by this process.
    let mmap = unsafe { Mmap::map(&file)? };

    let header_len_u64 = u64::from_le_bytes(mmap[0..8].try_into().map_err(|_| {
        CoreError::InvalidSafetensors("failed to read 8-byte header length".to_string())
    })?);
    let header_len = usize::try_from(header_len_u64)
        .map_err(|_| CoreError::InvalidSafetensors("header length overflow".to_string()))?;

    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(CoreError::InvalidSafetensors(format!(
            "unreasonable header length in '{shard_name}': {header_len} bytes"
        )));
    }
    let data_base = 8usize
        .checked_add(header_len)
        .ok_or_else(|| CoreError::InvalidSafetensors("header offset overflow".to_string()))?;
    if data_base > mmap.len() {
        return Err(CoreError::InvalidSafetensors(format!(
            "header in '{shard_name}' extends past EOF ({data_base} > {})",
            mmap.len()
        )));
    }

    let header_bytes = &mmap[8..data_base];
    let header_json: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(header_bytes).map_err(|e| {
            CoreError::InvalidSafetensors(format!(
                "malformed safetensors JSON header in '{shard_name}': {e}"
            ))
        })?;

    let mut all_ranges: Vec<(usize, usize, String)> = Vec::new();
    let mut all_bf16: BTreeMap<String, SafetensorsTensorMeta> = BTreeMap::new();
    for (name, val) in header_json {
        if name == "__metadata__" {
            continue;
        }
        let meta: SafetensorsTensorMeta = serde_json::from_value(val).map_err(|e| {
            CoreError::InvalidSafetensors(format!(
                "invalid tensor metadata for '{name}' in '{shard_name}': {e}"
            ))
        })?;
        let [s, e] = meta.data_offsets;
        if s > e {
            return Err(CoreError::InvalidSafetensors(format!(
                "tensor '{name}' has inverted data_offsets [{s}, {e}]"
            )));
        }
        if s < e {
            all_ranges.push((s, e, name.clone()));
        }
        if meta.dtype == "BF16" {
            all_bf16.insert(name, meta);
        }
    }

    // Offset-overlap smuggling guard: reject overlapping tensor byte ranges.
    all_ranges.sort_by_key(|(s, e, _)| (*s, *e));
    for win in all_ranges.windows(2) {
        let (_, prev_end, ref prev_name) = win[0];
        let (next_start, _, ref next_name) = win[1];
        if prev_end > next_start {
            return Err(CoreError::InvalidSafetensors(format!(
                "overlapping tensor data_offsets detected between '{prev_name}' and '{next_name}' (possible header smuggling)"
            )));
        }
    }

    let mut shard_hasher = Sha256::new();
    let full_hashed = mmap.len() <= FULL_HASH_LIMIT_BYTES;
    if full_hashed {
        shard_hasher.update(&mmap[..]);
    } else {
        shard_hasher.update(&mmap[0..data_base]);
        shard_hasher.update(file_size_bytes.to_le_bytes());
    }

    let mut skipped_1d_tensors = 0usize;
    let has_2d_or_higher = all_bf16.values().any(|m| m.shape.len() >= 2);
    let mut selected_bf16: BTreeMap<String, SafetensorsTensorMeta> = BTreeMap::new();
    for (name, meta) in all_bf16 {
        if config.skip_1d_norm_bias && has_2d_or_higher && meta.shape.len() < 2 {
            skipped_1d_tensors += 1;
            continue;
        }
        selected_bf16.insert(name, meta);
    }

    let mut tensor_reports = Vec::with_capacity(selected_bf16.len());
    let mut s_blocks = 0usize;
    let mut s_u_sum = 0.0_f64;
    let mut s_u_hi5_sum = 0.0_f64;
    let mut s_h_sum = 0.0_f64;
    let mut s_chi2_sum = 0.0_f64;
    let mut s_bitplane_sum = [0.0_f64; 7];
    let mut s_dither_blocks = 0usize;
    let mut s_int4 = 0usize;
    let mut s_fp8 = 0usize;
    let mut s_genuine = 0usize;
    let mut s_anomalous = 0usize;

    if !selected_bf16.is_empty() {
        let per_tensor_budget = (per_shard_budget / selected_bf16.len())
            .clamp(1, config.max_blocks_per_tensor);

        for (name, meta) in selected_bf16 {
            let [rel_start, rel_end] = meta.data_offsets;
            let byte_len = rel_end - rel_start;
            if !byte_len.is_multiple_of(2) {
                return Err(CoreError::InvalidSafetensors(format!(
                    "tensor '{name}' has odd byte length {byte_len} for BF16"
                )));
            }
            let abs_start = data_base.checked_add(rel_start).ok_or_else(|| {
                CoreError::InvalidSafetensors(format!("tensor '{name}' start offset overflow"))
            })?;
            let abs_end = data_base.checked_add(rel_end).ok_or_else(|| {
                CoreError::InvalidSafetensors(format!("tensor '{name}' end offset overflow"))
            })?;
            if abs_end > mmap.len() {
                return Err(CoreError::InvalidSafetensors(format!(
                    "tensor '{name}' data [{abs_start}, {abs_end}] exceeds file size {}",
                    mmap.len()
                )));
            }

            let total_elements = byte_len / 2;
            let total_aligned_blocks = total_elements / BLOCK_ELEMENTS;
            if total_aligned_blocks == 0 {
                continue;
            }

            let tensor_bytes = &mmap[abs_start..abs_end];
            let stride = if total_aligned_blocks <= per_tensor_budget {
                1
            } else {
                total_aligned_blocks / per_tensor_budget
            };

            let mut t_blocks = 0usize;
            let mut t_u_sum = 0.0_f64;
            let mut t_u_hi5_sum = 0.0_f64;
            let mut t_h_sum = 0.0_f64;
            let mut t_chi2_sum = 0.0_f64;
            let mut t_bitplane_sum = [0.0_f64; 7];
            let mut t_dither = 0usize;
            let mut t_min_u = u16::MAX;
            let mut t_max_u = 0u16;
            let mut t_int4 = 0usize;
            let mut t_fp8 = 0usize;
            let mut t_genuine = 0usize;
            let mut t_anomalous = 0usize;

            let mut block_idx = 0usize;
            while block_idx < total_aligned_blocks && t_blocks < per_tensor_budget {
                let offset = block_idx * BLOCK_BYTES;
                let block_slice = &tensor_bytes[offset..offset + BLOCK_BYTES];
                if !full_hashed {
                    shard_hasher.update(block_slice);
                }

                let metrics = evaluate_bf16_block(block_slice);
                t_blocks += 1;
                t_u_sum += metrics.u_128 as f64;
                t_u_hi5_sum += metrics.u_128_hi5 as f64;
                t_h_sum += metrics.h_low4;
                t_chi2_sum += metrics.chi2_low4;
                if metrics.lsb_dither_suspected {
                    t_dither += 1;
                }
                for (acc, &val) in t_bitplane_sum.iter_mut().zip(metrics.bitplane_entropy.iter()) {
                    *acc += val;
                }
                t_min_u = t_min_u.min(metrics.u_128);
                t_max_u = t_max_u.max(metrics.u_128);

                match metrics.classification {
                    ForensicClassification::Int4Nf4Dequantized => t_int4 += 1,
                    ForensicClassification::Fp8E4m3Dequantized => t_fp8 += 1,
                    ForensicClassification::GenuineBf16 => t_genuine += 1,
                    ForensicClassification::AnomalousQuantized => t_anomalous += 1,
                }

                block_idx += stride;
            }

            let t_blocks_f = t_blocks as f64;
            let t_mean_u = t_u_sum / t_blocks_f;
            let t_mean_u_hi5 = t_u_hi5_sum / t_blocks_f;
            let t_mean_h = t_h_sum / t_blocks_f;
            let t_mean_chi2 = t_chi2_sum / t_blocks_f;
            let t_dither_detected = (t_dither as f64) / t_blocks_f >= 0.25;
            let mut t_bitplanes = [0.0_f64; 7];
            for (dst, &src) in t_bitplanes.iter_mut().zip(t_bitplane_sum.iter()) {
                *dst = src / t_blocks_f;
            }
            let mut t_class = aggregate_classification(
                t_int4,
                t_fp8,
                t_genuine,
                t_anomalous,
                t_mean_u,
                t_mean_h,
            );
            if t_dither_detected && t_class.is_genuine() {
                t_class = ForensicClassification::AnomalousQuantized;
            }

            s_blocks += t_blocks;
            s_u_sum += t_u_sum;
            s_u_hi5_sum += t_u_hi5_sum;
            s_h_sum += t_h_sum;
            s_chi2_sum += t_chi2_sum;
            s_dither_blocks += t_dither;
            for (acc, &src) in s_bitplane_sum.iter_mut().zip(t_bitplane_sum.iter()) {
                *acc += src;
            }
            s_int4 += t_int4;
            s_fp8 += t_fp8;
            s_genuine += t_genuine;
            s_anomalous += t_anomalous;

            tensor_reports.push(TensorForensicReport {
                shard_file: shard_name.clone(),
                name,
                shape: meta.shape,
                total_elements,
                blocks_evaluated: t_blocks,
                mean_u_128: t_mean_u,
                mean_u_128_hi5: t_mean_u_hi5,
                min_u_128: t_min_u,
                max_u_128: t_max_u,
                mean_h_low4: t_mean_h,
                mean_chi2_low4: t_mean_chi2,
                bitplane_entropy: t_bitplanes,
                lsb_dither_evasion_detected: t_dither_detected,
                int4_nf4_blocks: t_int4,
                fp8_e4m3_blocks: t_fp8,
                genuine_bf16_blocks: t_genuine,
                anomalous_blocks: t_anomalous,
                classification: t_class,
            });
        }
    }

    let mut shard_digest_bytes = [0u8; 32];
    shard_digest_bytes.copy_from_slice(&shard_hasher.finalize());

    Ok(ShardScanOutput {
        file_size_bytes,
        shard_digest_bytes,
        full_hashed,
        skipped_1d_tensors,
        tensors: tensor_reports,
        blocks: s_blocks,
        u_sum: s_u_sum,
        u_hi5_sum: s_u_hi5_sum,
        h_sum: s_h_sum,
        chi2_sum: s_chi2_sum,
        bitplane_sum: s_bitplane_sum,
        dither_blocks: s_dither_blocks,
        int4: s_int4,
        fp8: s_fp8,
        genuine: s_genuine,
        anomalous: s_anomalous,
    })
}

/// Scans a `.safetensors` file, multi-shard Hugging Face index JSON, or checkpoint directory
/// offline in parallel via `memmap2` + `std::thread::scope`.
pub fn scan_safetensors_file(path: &Path, config: ScanConfig) -> Result<ScanReport, CoreError> {
    let started = Instant::now();
    let shard_paths = resolve_shard_paths(path)?;
    let shards_scanned = shard_paths.len();
    let per_shard_budget = (config.max_total_blocks / shards_scanned).max(1);

    let shard_outputs: Vec<ShardScanOutput> = if shards_scanned == 1 {
        vec![scan_single_shard(&shard_paths[0], config, per_shard_budget)?]
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = shard_paths
                .iter()
                .map(|sp| scope.spawn(move || scan_single_shard(sp, config, per_shard_budget)))
                .collect();
            let mut results = Vec::with_capacity(handles.len());
            for handle in handles {
                let res = handle
                    .join()
                    .map_err(|_| CoreError::InvalidSafetensors("worker thread panicked".into()))??;
                results.push(res);
            }
            Ok::<_, CoreError>(results)
        })?
    };

    let mut total_file_size = 0u64;
    let mut all_full_hashed = true;
    let mut skipped_1d_tensors = 0usize;
    let mut tensor_reports = Vec::new();
    let mut global_blocks = 0usize;
    let mut global_u_sum = 0.0_f64;
    let mut global_u_hi5_sum = 0.0_f64;
    let mut global_h_sum = 0.0_f64;
    let mut global_chi2_sum = 0.0_f64;
    let mut global_bitplane_sum = [0.0_f64; 7];
    let mut global_dither = 0usize;
    let mut global_int4 = 0usize;
    let mut global_fp8 = 0usize;
    let mut global_genuine = 0usize;
    let mut global_anomalous = 0usize;

    let file_digest_sha256 = if shards_scanned == 1 {
        hex_encode(&shard_outputs[0].shard_digest_bytes)
    } else {
        let mut combined = Sha256::new();
        for out in &shard_outputs {
            combined.update(out.shard_digest_bytes);
        }
        hex_encode(&combined.finalize())
    };

    for out in shard_outputs {
        total_file_size = total_file_size.saturating_add(out.file_size_bytes);
        all_full_hashed &= out.full_hashed;
        skipped_1d_tensors += out.skipped_1d_tensors;
        tensor_reports.extend(out.tensors);
        global_blocks += out.blocks;
        global_u_sum += out.u_sum;
        global_u_hi5_sum += out.u_hi5_sum;
        global_h_sum += out.h_sum;
        global_chi2_sum += out.chi2_sum;
        global_dither += out.dither_blocks;
        for (acc, &src) in global_bitplane_sum.iter_mut().zip(out.bitplane_sum.iter()) {
            *acc += src;
        }
        global_int4 += out.int4;
        global_fp8 += out.fp8;
        global_genuine += out.genuine;
        global_anomalous += out.anomalous;
    }

    if global_blocks == 0 {
        return Err(CoreError::InvalidSafetensors(
            "no BF16 tensor had at least 128 elements (one 256-byte block)".to_string(),
        ));
    }

    let total_f = global_blocks as f64;
    let mean_u_128 = global_u_sum / total_f;
    let mean_u_128_hi5 = global_u_hi5_sum / total_f;
    let mean_h_low4 = global_h_sum / total_f;
    let mean_chi2_low4 = global_chi2_sum / total_f;
    let lsb_dither_evasion_detected = (global_dither as f64) / total_f >= 0.15
        || tensor_reports.iter().any(|t| t.lsb_dither_evasion_detected);
    let mut bitplane_entropy = [0.0_f64; 7];
    for (dst, &src) in bitplane_entropy.iter_mut().zip(global_bitplane_sum.iter()) {
        *dst = src / total_f;
    }

    let compromised_tensors: Vec<String> = tensor_reports
        .iter()
        .filter(|t| !t.classification.is_genuine())
        .map(|t| t.name.clone())
        .collect();
    let genuine_tensor_count = tensor_reports.len() - compromised_tensors.len();
    let mixed_layer_tampering = !compromised_tensors.is_empty() && genuine_tensor_count > 0;
    let tampered_layer_fraction =
        (compromised_tensors.len() as f64) / (tensor_reports.len() as f64);

    let mut verdict = aggregate_classification(
        global_int4,
        global_fp8,
        global_genuine,
        global_anomalous,
        mean_u_128,
        mean_h_low4,
    );

    if verdict.is_genuine() && (!compromised_tensors.is_empty() || lsb_dither_evasion_detected) {
        let mut comp_int4 = 0usize;
        let mut comp_fp8 = 0usize;
        for t in &tensor_reports {
            match t.classification {
                ForensicClassification::Int4Nf4Dequantized => comp_int4 += 1,
                ForensicClassification::Fp8E4m3Dequantized => comp_fp8 += 1,
                _ => {}
            }
        }
        verdict = if comp_int4 >= comp_fp8 && comp_int4 > 0 {
            ForensicClassification::Int4Nf4Dequantized
        } else if comp_fp8 > 0 {
            ForensicClassification::Fp8E4m3Dequantized
        } else {
            ForensicClassification::AnomalousQuantized
        };
    }

    let digest_mode = if all_full_hashed {
        if shards_scanned == 1 {
            "full_file_sha256".to_string()
        } else {
            "multi_shard_merkle_sha256".to_string()
        }
    } else {
        "header_and_sampled_blocks_sha256".to_string()
    };

    let scan_duration_ms = started.elapsed().as_secs_f64() * 1000.0;

    Ok(ScanReport {
        file_path: path.display().to_string(),
        shards_scanned,
        file_size_bytes: total_file_size,
        file_digest_sha256,
        digest_mode,
        bf16_tensors_scanned: tensor_reports.len(),
        skipped_1d_tensors,
        total_blocks_evaluated: global_blocks,
        mean_u_128,
        mean_u_128_hi5,
        mean_h_low4,
        mean_chi2_low4,
        bitplane_entropy,
        lsb_dither_evasion_detected,
        int4_nf4_ratio: (global_int4 as f64) / total_f,
        fp8_e4m3_ratio: (global_fp8 as f64) / total_f,
        genuine_bf16_ratio: (global_genuine as f64) / total_f,
        anomalous_ratio: (global_anomalous as f64) / total_f,
        mixed_layer_tampering,
        tampered_layer_fraction,
        compromised_tensors,
        scan_duration_ms,
        verdict,
        tensors: tensor_reports,
    })
}

pub fn scan_and_sign_safetensors(
    path: &Path,
    config: ScanConfig,
    signing_key: Option<&SigningKey>,
) -> Result<(ScanReport, ForensicReceipt), CoreError> {
    let report = scan_safetensors_file(path, config)?;
    let receipt = build_receipt(
        ReceiptKind::SafetensorsBf16Scan,
        report.verdict.as_str(),
        &report,
        signing_key,
    )?;
    Ok((report, receipt))
}

/// Compares a baseline checkpoint against a candidate checkpoint tensor-by-tensor to detect
/// silent quantization regressions, missing tensors, or shape mutations.
pub fn diff_checkpoints(
    baseline_path: &Path,
    candidate_path: &Path,
    config: ScanConfig,
    signing_key: Option<&SigningKey>,
) -> Result<(CheckpointDiffReport, ForensicReceipt), CoreError> {
    let base = scan_safetensors_file(baseline_path, config)?;
    let cand = scan_safetensors_file(candidate_path, config)?;

    let base_map: BTreeMap<&str, &TensorForensicReport> =
        base.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let cand_map: BTreeMap<&str, &TensorForensicReport> =
        cand.tensors.iter().map(|t| (t.name.as_str(), t)).collect();

    let mut all_names = BTreeSet::new();
    for k in base_map.keys().chain(cand_map.keys()) {
        all_names.insert(*k);
    }

    let mut missing_tensors = Vec::new();
    let mut added_tensors = Vec::new();
    let mut regressed_tensors = Vec::new();
    let mut entries = Vec::with_capacity(all_names.len());

    for name in all_names {
        match (base_map.get(name), cand_map.get(name)) {
            (Some(b), Some(c)) => {
                let delta_u = c.mean_u_128 - b.mean_u_128;
                let delta_h = c.mean_h_low4 - b.mean_h_low4;
                let shape_changed = b.shape != c.shape;
                let verdict_regressed = b.classification.is_genuine() && !c.classification.is_genuine();
                let severe_u_drop = delta_u < -25.0;
                let regression = shape_changed || verdict_regressed || severe_u_drop;
                if regression {
                    regressed_tensors.push(name.to_string());
                }
                let status = if shape_changed {
                    "SHAPE_CHANGED"
                } else if verdict_regressed {
                    "QUANTIZATION_REGRESSION"
                } else if severe_u_drop {
                    "CARDINALITY_DROP"
                } else {
                    "UNCHANGED_PRECISION"
                };
                entries.push(TensorDiffEntry {
                    name: name.to_string(),
                    status: status.to_string(),
                    baseline_verdict: Some(b.classification.as_str().to_string()),
                    candidate_verdict: Some(c.classification.as_str().to_string()),
                    delta_u_128: Some(delta_u),
                    delta_h_low4: Some(delta_h),
                    regression,
                });
            }
            (Some(b), None) => {
                missing_tensors.push(name.to_string());
                regressed_tensors.push(name.to_string());
                entries.push(TensorDiffEntry {
                    name: name.to_string(),
                    status: "MISSING_IN_CANDIDATE".to_string(),
                    baseline_verdict: Some(b.classification.as_str().to_string()),
                    candidate_verdict: None,
                    delta_u_128: None,
                    delta_h_low4: None,
                    regression: true,
                });
            }
            (None, Some(c)) => {
                added_tensors.push(name.to_string());
                entries.push(TensorDiffEntry {
                    name: name.to_string(),
                    status: "ADDED_IN_CANDIDATE".to_string(),
                    baseline_verdict: None,
                    candidate_verdict: Some(c.classification.as_str().to_string()),
                    delta_u_128: None,
                    delta_h_low4: None,
                    regression: !c.classification.is_genuine(),
                });
            }
            (None, None) => {}
        }
    }

    let verdict = if regressed_tensors.is_empty() && missing_tensors.is_empty() {
        "DIFF_CLEAN".to_string()
    } else {
        "DIFF_REGRESSION_DETECTED".to_string()
    };

    let report = CheckpointDiffReport {
        baseline_path: baseline_path.display().to_string(),
        candidate_path: candidate_path.display().to_string(),
        baseline_digest_sha256: base.file_digest_sha256,
        candidate_digest_sha256: cand.file_digest_sha256,
        tensors_compared: entries.len(),
        missing_tensors,
        added_tensors,
        regressed_tensors,
        verdict: verdict.clone(),
        entries,
    };

    let receipt = build_receipt(ReceiptKind::CheckpointDiff, verdict, &report, signing_key)?;
    Ok((report, receipt))
}

pub fn write_bf16_safetensors(
    path: &Path,
    tensors: &[(&str, Vec<usize>, Vec<u16>)],
) -> Result<(), CoreError> {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    let mut raw_data = Vec::new();

    for (name, shape, values) in tensors {
        let expected_elems: usize = shape.iter().product();
        if expected_elems != values.len() {
            return Err(CoreError::InvalidSafetensors(format!(
                "tensor '{name}' shape product {expected_elems} != len {}",
                values.len()
            )));
        }
        let byte_len = values.len() * 2;
        let start = offset;
        let end = offset + byte_len;
        offset = end;

        for &v in values {
            raw_data.extend_from_slice(&v.to_le_bytes());
        }

        header.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }

    let header_bytes = serde_json::to_vec(&header)?;
    let header_len = header_bytes.len() as u64;

    let mut file = File::create(path)?;
    file.write_all(&header_len.to_le_bytes())?;
    file.write_all(&header_bytes)?;
    file.write_all(&raw_data)?;
    file.flush()?;
    Ok(())
}
