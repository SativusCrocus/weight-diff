use clap::{Parser, Subcommand, ValueEnum};
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;
use weightdiff_core::bf16_forensics::{
    diff_checkpoints, evaluate_bf16_block, f32_to_bf16, scan_and_sign_safetensors, ScanConfig,
    BLOCK_BYTES, BLOCK_ELEMENTS,
};
use weightdiff_core::keyring::TrustKeyring;
use weightdiff_core::ledger::{append_ledger_entry, verify_ledger_file};
use weightdiff_core::logprob_drift::{
    probe_remote_endpoint, record_baseline_from_endpoint, DriftVerdict, ProbeBaselineFile,
};
use weightdiff_core::sarif::scan_report_to_sarif;
use weightdiff_core::{
    cosign_receipt, generate_keypair, load_signing_key, verify_receipt, verifying_key_from_hex,
    ForensicReceipt,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum OutputFormat {
    Json,
    Sarif,
    Summary,
}

#[derive(Debug, Parser)]
#[command(
    name = "weightdiff",
    version,
    about = "Enterprise offline BF16 safetensors quantization forensics, M-of-N attestation & remote logprob drift auditor"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Generate a fresh Ed25519 keypair with deterministic key_id for signing weightdiff.receipt.v1 receipts
    Keygen {
        /// Optional output file path for the JSON keypair (prints to stdout if omitted)
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Scan a BF16 .safetensors file, HF model.safetensors.index.json, or checkpoint directory offline
    Scan {
        /// Path to a .safetensors file, .index.json manifest, or checkpoint directory
        model: PathBuf,
        /// Optional path to Ed25519 signing key JSON or raw 32-byte hex file
        #[arg(long)]
        sign_key: Option<PathBuf>,
        /// Output format: json (weightdiff.receipt.v1), sarif (SARIF 2.1.0), or summary
        #[arg(long, value_enum, default_value_t = OutputFormat::Json)]
        format: OutputFormat,
        /// Optional path to append the signed receipt into a hash-chained JSONL audit ledger
        #[arg(long)]
        ledger: Option<PathBuf>,
        /// Include 1D LayerNorm/RMSNorm/bias tensors even when 2D+ weight matrices are present
        #[arg(long, default_value_t = false)]
        include_1d: bool,
        /// Maximum 128-element blocks to evaluate per tensor (default: 512)
        #[arg(long, default_value_t = 512)]
        max_blocks_per_tensor: usize,
        /// Maximum total 128-element blocks to evaluate across the checkpoint (default: 8192)
        #[arg(long, default_value_t = 8192)]
        max_total_blocks: usize,
    },
    /// Diff two checkpoints tensor-by-tensor to detect silent quantization regressions or missing layers
    Diff {
        /// Trusted baseline checkpoint (.safetensors, .index.json, or directory)
        baseline: PathBuf,
        /// Candidate checkpoint to audit against baseline
        candidate: PathBuf,
        /// Optional path to Ed25519 signing key JSON or raw 32-byte hex file
        #[arg(long)]
        sign_key: Option<PathBuf>,
        /// Optional path to append the diff receipt into a hash-chained JSONL audit ledger
        #[arg(long)]
        ledger: Option<PathBuf>,
    },
    /// Audit a remote OpenAI-compatible inference API for silent model downgrades
    Probe {
        /// Remote inference completions endpoint URL
        #[arg(long)]
        endpoint: String,
        /// Path to temperature-0 baseline JSON file (<=5 prompts, <500 total tokens)
        #[arg(long)]
        baseline: PathBuf,
        /// Optional Bearer API key for the remote endpoint
        #[arg(long)]
        api_key: Option<String>,
        /// Optional model name override
        #[arg(long)]
        model: Option<String>,
        /// Optional path to Ed25519 signing key JSON or raw 32-byte hex file
        #[arg(long)]
        sign_key: Option<PathBuf>,
        /// Optional path to append the signed receipt into a hash-chained JSONL audit ledger
        #[arg(long)]
        ledger: Option<PathBuf>,
    },
    /// Capture a deterministic temperature-0 baseline JSON from a trusted reference inference endpoint
    RecordBaseline {
        /// Trusted reference inference completions endpoint URL
        #[arg(long)]
        endpoint: String,
        /// Model identifier to record
        #[arg(long)]
        model: String,
        /// Output path for the generated baseline JSON file
        #[arg(long)]
        out: PathBuf,
        /// Optional Bearer API key for the reference endpoint
        #[arg(long)]
        api_key: Option<String>,
        /// Maximum allowed mean JSD in bits before flagging drift (default: 0.05)
        #[arg(long, default_value_t = 0.05)]
        max_mean_jsd: f64,
        /// Minimum allowed mean top-5 Kendall-Tau before flagging drift (default: 0.80)
        #[arg(long, default_value_t = 0.80)]
        min_mean_kendall_tau: f64,
    },
    /// Append an additional Ed25519 co-signature to an existing receipt for M-of-N quorum attestation
    Cosign {
        /// Path to the existing receipt JSON file
        receipt: PathBuf,
        /// Path to the co-signer's Ed25519 signing key JSON or raw hex file
        #[arg(long)]
        sign_key: PathBuf,
        /// Optional output path (overwrites receipt in place if omitted)
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Verify Ed25519 signature(s), SHA-256 digest, and optional M-of-N TrustKeyring/KRL quorum
    Verify {
        /// Path to the receipt JSON file
        receipt: PathBuf,
        /// Optional expected Ed25519 public key (64 hex chars)
        #[arg(long)]
        public_key: Option<String>,
        /// Optional path to a TrustKeyring JSON file (with KRL revocations)
        #[arg(long)]
        keyring: Option<PathBuf>,
        /// Minimum required valid trusted signers when --keyring is provided (default: 1)
        #[arg(long, default_value_t = 1)]
        quorum: usize,
    },
    /// Verify hash-chain continuity and Ed25519 signatures across a JSONL audit ledger
    VerifyLedger {
        /// Path to the JSONL audit ledger file
        ledger: PathBuf,
        /// Optional expected Ed25519 public key (64 hex chars)
        #[arg(long)]
        public_key: Option<String>,
        /// Fail if any ledger entry contains an unsigned receipt
        #[arg(long, default_value_t = false)]
        require_signatures: bool,
    },
    /// Run a local hardware throughput benchmark of the BF16 block forensics engine
    Bench {
        /// Number of 128-element BF16 blocks to evaluate (default: 32768 = 8 MiB)
        #[arg(long, default_value_t = 32768)]
        blocks: usize,
    },
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();

    match run(cli).await {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(1)
        }
    }
}

async fn run(cli: Cli) -> Result<ExitCode, Box<dyn std::error::Error>> {
    match cli.command {
        Commands::Keygen { out } => {
            let (_sk, keyfile) = generate_keypair();
            let json = serde_json::to_string_pretty(&keyfile)?;
            if let Some(path) = out {
                fs::write(&path, format!("{json}\n"))?;
                eprintln!(
                    "wrote Ed25519 keypair to {} (key_id={}, public_key={})",
                    path.display(),
                    keyfile.key_id,
                    keyfile.public_key_hex
                );
            } else {
                println!("{json}");
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::Scan {
            model,
            sign_key,
            format,
            ledger,
            include_1d,
            max_blocks_per_tensor,
            max_total_blocks,
        } => {
            let sk = match sign_key {
                Some(ref p) => Some(load_signing_key(p)?),
                None => None,
            };
            let cfg = ScanConfig {
                max_blocks_per_tensor,
                max_total_blocks,
                skip_1d_norm_bias: !include_1d,
            };
            let (report, receipt) = scan_and_sign_safetensors(&model, cfg, sk.as_ref())?;

            if let Some(ref ledger_path) = ledger {
                let entry = append_ledger_entry(ledger_path, receipt.clone())?;
                eprintln!(
                    "appended ledger entry #{} (sha256={}) to {}",
                    entry.sequence,
                    entry.entry_sha256,
                    ledger_path.display()
                );
            }

            match format {
                OutputFormat::Json => {
                    println!("{}", serde_json::to_string_pretty(&receipt)?);
                }
                OutputFormat::Sarif => {
                    let sarif = scan_report_to_sarif(&report);
                    println!("{}", serde_json::to_string_pretty(&sarif)?);
                }
                OutputFormat::Summary => {
                    println!(
                        "verdict={} shards={} tensors={} blocks={} mean_u128={:.2} mean_u128_hi5={:.2} mean_h_low4={:.2} bit0_h={:.2} dither_evasion={} mixed_tamper={} duration_ms={:.2}",
                        report.verdict.as_str(),
                        report.shards_scanned,
                        report.bf16_tensors_scanned,
                        report.total_blocks_evaluated,
                        report.mean_u_128,
                        report.mean_u_128_hi5,
                        report.mean_h_low4,
                        report.bitplane_entropy[0],
                        report.lsb_dither_evasion_detected,
                        report.mixed_layer_tampering,
                        report.scan_duration_ms,
                    );
                }
            }

            if report.verdict.is_genuine() {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::from(2))
            }
        }
        Commands::Diff {
            baseline,
            candidate,
            sign_key,
            ledger,
        } => {
            let sk = match sign_key {
                Some(ref p) => Some(load_signing_key(p)?),
                None => None,
            };
            let (report, receipt) =
                diff_checkpoints(&baseline, &candidate, ScanConfig::default(), sk.as_ref())?;
            if let Some(ref ledger_path) = ledger {
                let entry = append_ledger_entry(ledger_path, receipt.clone())?;
                eprintln!(
                    "appended diff ledger entry #{} (sha256={}) to {}",
                    entry.sequence,
                    entry.entry_sha256,
                    ledger_path.display()
                );
            }
            println!("{}", serde_json::to_string_pretty(&receipt)?);
            if report.verdict == "DIFF_CLEAN" {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::from(2))
            }
        }
        Commands::Probe {
            endpoint,
            baseline,
            api_key,
            model,
            sign_key,
            ledger,
        } => {
            let baseline_raw = fs::read_to_string(&baseline)?;
            let baseline_file: ProbeBaselineFile = serde_json::from_str(&baseline_raw)?;
            let sk = match sign_key {
                Some(ref p) => Some(load_signing_key(p)?),
                None => None,
            };
            let (report, receipt) = probe_remote_endpoint(
                &endpoint,
                &baseline_file,
                api_key.as_deref(),
                model.as_deref(),
                sk.as_ref(),
            )
            .await?;

            if let Some(ref ledger_path) = ledger {
                let entry = append_ledger_entry(ledger_path, receipt.clone())?;
                eprintln!(
                    "appended ledger entry #{} (sha256={}) to {}",
                    entry.sequence,
                    entry.entry_sha256,
                    ledger_path.display()
                );
            }

            println!("{}", serde_json::to_string_pretty(&receipt)?);
            match report.verdict {
                DriftVerdict::DriftNone => Ok(ExitCode::SUCCESS),
                DriftVerdict::DriftDetected => Ok(ExitCode::from(3)),
            }
        }
        Commands::RecordBaseline {
            endpoint,
            model,
            out,
            api_key,
            max_mean_jsd,
            min_mean_kendall_tau,
        } => {
            let canonical_prompts = vec![
                (
                    "math_prime".to_string(),
                    "What is the 12th prime number? Reply with only the integer.".to_string(),
                    8usize,
                ),
                (
                    "code_complexity".to_string(),
                    "Give the worst-case time complexity of heapsort in Big-O notation only."
                        .to_string(),
                    12usize,
                ),
                (
                    "geo_capital".to_string(),
                    "Name the capital city of Switzerland in one word.".to_string(),
                    8usize,
                ),
            ];
            let baseline = record_baseline_from_endpoint(
                &endpoint,
                &model,
                api_key.as_deref(),
                &canonical_prompts,
                max_mean_jsd,
                min_mean_kendall_tau,
            )
            .await?;
            let json = serde_json::to_string_pretty(&baseline)?;
            fs::write(&out, format!("{json}\n"))?;
            eprintln!(
                "recorded {} temperature-0 probe prompts to {}",
                baseline.prompts.len(),
                out.display()
            );
            Ok(ExitCode::SUCCESS)
        }
        Commands::Cosign {
            receipt,
            sign_key,
            out,
        } => {
            let raw = fs::read_to_string(&receipt)?;
            let mut parsed: ForensicReceipt = serde_json::from_str(&raw)?;
            let sk = load_signing_key(&sign_key)?;
            let sig = cosign_receipt(&mut parsed, &sk)?;
            let dest = out.as_ref().unwrap_or(&receipt);
            let pretty = serde_json::to_string_pretty(&parsed)?;
            fs::write(dest, format!("{pretty}\n"))?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "cosigned": true,
                    "receipt_id": parsed.receipt_id,
                    "signer_key_id": sig.key_id,
                    "total_signatures": 1 + parsed.co_signatures.len(),
                    "output": dest.display().to_string(),
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        Commands::Verify {
            receipt,
            public_key,
            keyring,
            quorum,
        } => {
            let raw = fs::read_to_string(&receipt)?;
            let parsed: ForensicReceipt = serde_json::from_str(&raw)?;
            if let Some(ref kr_path) = keyring {
                let kr = TrustKeyring::load(kr_path)?;
                let report = kr.verify_quorum(&parsed, quorum)?;
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                let expected_vk = match public_key {
                    Some(ref hex_pk) => Some(verifying_key_from_hex(hex_pk)?),
                    None => None,
                };
                verify_receipt(&parsed, expected_vk.as_ref())?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "verified": true,
                        "schema": parsed.schema,
                        "receipt_id": parsed.receipt_id,
                        "verdict": parsed.verdict,
                        "key_id": parsed.signature.as_ref().map(|s| s.key_id.as_str()),
                        "co_signatures": parsed.co_signatures.len(),
                    }))?
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::VerifyLedger {
            ledger,
            public_key,
            require_signatures,
        } => {
            let expected_vk = match public_key {
                Some(ref hex_pk) => Some(verifying_key_from_hex(hex_pk)?),
                None => None,
            };
            let summary = verify_ledger_file(&ledger, expected_vk.as_ref(), require_signatures)?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
            Ok(ExitCode::SUCCESS)
        }
        Commands::Bench { blocks } => {
            let total_bytes = blocks * BLOCK_BYTES;
            let mut buf = Vec::with_capacity(total_bytes);
            for i in 0..(blocks * BLOCK_ELEMENTS) {
                let x = ((i as f32 * 0.001_37).sin()) * 0.02;
                buf.extend_from_slice(&f32_to_bf16(x).to_le_bytes());
            }
            let started = Instant::now();
            let mut u_acc = 0u64;
            for chunk in buf.as_chunks::<BLOCK_BYTES>().0 {
                let m = evaluate_bf16_block(chunk);
                u_acc += m.u_128 as u64;
            }
            let elapsed_s = started.elapsed().as_secs_f64();
            let mb_per_s = (total_bytes as f64 / (1024.0 * 1024.0)) / elapsed_s.max(1e-9);
            let blocks_per_s = (blocks as f64) / elapsed_s.max(1e-9);
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "blocks_evaluated": blocks,
                    "bytes_scanned": total_bytes,
                    "elapsed_ms": elapsed_s * 1000.0,
                    "throughput_mib_per_sec": mb_per_s,
                    "blocks_per_sec": blocks_per_s,
                    "checksum_u128_sum": u_acc,
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
    }
}
