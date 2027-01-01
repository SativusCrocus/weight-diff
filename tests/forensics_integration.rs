use axum::routing::post;
use axum::{Json, Router};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::f64::consts::PI;
use std::path::PathBuf;
use weightdiff_core::bf16_forensics::{
    bf16_to_f32, f32_to_bf16, scan_and_sign_safetensors, write_bf16_safetensors,
    ForensicClassification, ScanConfig, BLOCK_ELEMENTS,
};
use weightdiff_core::ledger::{append_ledger_entry, verify_ledger_file};
use weightdiff_core::logprob_drift::{
    jensen_shannon_divergence, kendall_tau_top5, probe_remote_endpoint,
    record_baseline_from_endpoint, total_variation_distance, validate_probe_budget, DriftVerdict,
    ProbeBaselineFile, ProbePromptBaseline, TokenLogprob, TokenPositionDistribution,
};
use weightdiff_core::sarif::scan_report_to_sarif;
use weightdiff_core::{generate_keypair, verify_receipt, ForensicReceipt};
use weightdiff_gateway::{build_router, GatewayState, X402Config, X402PaymentProof};

/// Official QLoRA 4-bit NormalFloat (NF4) 16-level quantile codebook in [-1.0, 1.0].
const NF4_CODEBOOK: [f32; 16] = [
    -1.0,
    -0.6961928,
    -0.52507305,
    -0.3949175,
    -0.28444138,
    -0.18477343,
    -0.09105004,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.33791524,
    0.44070983,
    0.562617,
    0.72295684,
    1.0,
];

fn sample_gaussian_f32(rng: &mut StdRng, count: usize, sigma: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let u1: f64 = rng.gen_range(1e-12_f64..1.0_f64);
        let u2: f64 = rng.gen_range(0.0_f64..1.0_f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        out.push((r * theta.cos()) as f32 * sigma);
        if out.len() < count {
            out.push((r * theta.sin()) as f32 * sigma);
        }
    }
    out
}

fn make_genuine_bf16(rng: &mut StdRng, count: usize) -> Vec<u16> {
    sample_gaussian_f32(rng, count, 0.02)
        .into_iter()
        .map(f32_to_bf16)
        .collect()
}

fn make_nf4_dequantized_bf16(rng: &mut StdRng, count: usize) -> Vec<u16> {
    assert_eq!(count % BLOCK_ELEMENTS, 0);
    let weights = sample_gaussian_f32(rng, count, 0.02);
    let mut out = Vec::with_capacity(count);

    for block in weights.as_chunks::<BLOCK_ELEMENTS>().0 {
        let absmax = block
            .iter()
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()))
            .max(1e-8);
        for &w in block {
            let norm = (w / absmax).clamp(-1.0, 1.0);
            let mut best = NF4_CODEBOOK[0];
            let mut best_dist = (norm - best).abs();
            for &level in &NF4_CODEBOOK[1..] {
                let d = (norm - level).abs();
                if d < best_dist {
                    best_dist = d;
                    best = level;
                }
            }
            out.push(f32_to_bf16(best * absmax));
        }
    }
    out
}

fn quantize_fp8_e4m3(val: f32) -> f32 {
    if val == 0.0 {
        return 0.0;
    }
    let sign = val.signum();
    let mag = val.abs().min(448.0);
    let min_normal = 2.0_f32.powi(-6);
    if mag < min_normal {
        let step = 2.0_f32.powi(-9);
        let q = (mag / step).round().clamp(0.0, 7.0) * step;
        return sign * q;
    }
    let exp = mag.log2().floor() as i32;
    let clamped_exp = exp.clamp(-6, 8);
    let scale = 2.0_f32.powi(clamped_exp);
    let mantissa = (mag / scale) - 1.0;
    let q_mantissa = (mantissa * 8.0).round() / 8.0;
    let q_mag = ((1.0 + q_mantissa) * scale).min(448.0);
    sign * q_mag
}

fn make_fp8_e4m3_dequantized_bf16(rng: &mut StdRng, count: usize) -> Vec<u16> {
    assert_eq!(count % BLOCK_ELEMENTS, 0);
    let weights = sample_gaussian_f32(rng, count, 0.02);
    let mut out = Vec::with_capacity(count);

    for block in weights.as_chunks::<BLOCK_ELEMENTS>().0 {
        let absmax = block
            .iter()
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()))
            .max(1e-8);
        let scale = 448.0 / absmax;
        for &w in block {
            let q = quantize_fp8_e4m3(w * scale) / scale;
            out.push(f32_to_bf16(q));
        }
    }
    out
}

fn make_mxfp8_pow2_dequantized_bf16(rng: &mut StdRng, count: usize) -> Vec<u16> {
    assert_eq!(count % BLOCK_ELEMENTS, 0);
    let weights = sample_gaussian_f32(rng, count, 0.02);
    let mut out = Vec::with_capacity(count);

    for block in weights.as_chunks::<BLOCK_ELEMENTS>().0 {
        let absmax = block
            .iter()
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()))
            .max(1e-8);
        let exp_s = (absmax / 448.0).log2().ceil() as i32;
        let scale = 2.0_f32.powi(-exp_s);
        for &w in block {
            let q = quantize_fp8_e4m3(w * scale) / scale;
            out.push(f32_to_bf16(q));
        }
    }
    out
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("weightdiff_v1_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::create_dir_all(&dir);
    dir
}

#[test]
fn test_bf16_roundtrip_and_100_percent_classification_accuracy() {
    for &x in &[0.0_f32, 1.0, -1.0, 0.015625, -0.03125, 3.5] {
        let bf = f32_to_bf16(x);
        assert!((bf16_to_f32(bf) - x).abs() <= 1e-2);
    }

    let dir = temp_test_dir("accuracy");
    let (sk, _) = generate_keypair();
    let vk = sk.verifying_key();

    let trials_per_class = 10usize;
    let elems_per_tensor = BLOCK_ELEMENTS * 64;
    let mut correct = 0usize;
    let total = trials_per_class * 3;

    for trial in 0..trials_per_class {
        let mut rng = StdRng::seed_from_u64(1000 + trial as u64);

        // 1. Genuine Gaussian BF16
        let genuine_path = dir.join(format!("genuine_{trial}.safetensors"));
        let w1 = make_genuine_bf16(&mut rng, elems_per_tensor);
        let w2 = make_genuine_bf16(&mut rng, elems_per_tensor);
        write_bf16_safetensors(
            &genuine_path,
            &[
                ("model.layers.0.self_attn.q_proj.weight", vec![64, 128], w1),
                ("model.layers.0.mlp.down_proj.weight", vec![64, 128], w2),
            ],
        )
        .expect("write genuine safetensors");

        let (report, receipt) =
            scan_and_sign_safetensors(&genuine_path, ScanConfig::default(), Some(&sk))
                .expect("scan genuine");
        assert_eq!(report.verdict, ForensicClassification::GenuineBf16);
        assert!(report.mean_u_128 > 96.0);
        assert!(report.mean_h_low4 >= 2.8);
        assert!(report.bitplane_entropy[0] > 0.90);
        assert!(!report.mixed_layer_tampering);
        assert!(report.scan_duration_ms < 150.0);
        verify_receipt(&receipt, Some(&vk)).expect("verify genuine receipt");
        correct += 1;

        // 2. NF4-dequantized fake-BF16
        let nf4_path = dir.join(format!("nf4_{trial}.safetensors"));
        let n1 = make_nf4_dequantized_bf16(&mut rng, elems_per_tensor);
        let n2 = make_nf4_dequantized_bf16(&mut rng, elems_per_tensor);
        write_bf16_safetensors(
            &nf4_path,
            &[
                ("model.layers.0.self_attn.q_proj.weight", vec![64, 128], n1),
                ("model.layers.0.mlp.down_proj.weight", vec![64, 128], n2),
            ],
        )
        .expect("write nf4 safetensors");

        let (report, receipt) =
            scan_and_sign_safetensors(&nf4_path, ScanConfig::default(), Some(&sk))
                .expect("scan nf4");
        assert_eq!(report.verdict, ForensicClassification::Int4Nf4Dequantized);
        assert!(report.mean_u_128 <= 16.0);
        assert!(report.scan_duration_ms < 150.0);
        verify_receipt(&receipt, Some(&vk)).expect("verify nf4 receipt");
        correct += 1;

        // 3. FP8-E4M3-dequantized fake-BF16
        let fp8_path = dir.join(format!("fp8_{trial}.safetensors"));
        let f1 = make_fp8_e4m3_dequantized_bf16(&mut rng, elems_per_tensor);
        let f2 = make_fp8_e4m3_dequantized_bf16(&mut rng, elems_per_tensor);
        write_bf16_safetensors(
            &fp8_path,
            &[
                ("model.layers.0.self_attn.q_proj.weight", vec![64, 128], f1),
                ("model.layers.0.mlp.down_proj.weight", vec![64, 128], f2),
            ],
        )
        .expect("write fp8 safetensors");

        let (report, mut receipt) =
            scan_and_sign_safetensors(&fp8_path, ScanConfig::default(), Some(&sk))
                .expect("scan fp8");
        assert_eq!(report.verdict, ForensicClassification::Fp8E4m3Dequantized);
        assert!(report.mean_u_128 > 16.0 && report.mean_u_128 < 75.0 && report.fp8_e4m3_ratio >= 0.35);
        assert!(report.scan_duration_ms < 150.0);
        verify_receipt(&receipt, Some(&vk)).expect("verify fp8 receipt");

        receipt.verdict = "GENUINE_BF16".to_string();
        assert!(verify_receipt(&receipt, Some(&vk)).is_err());
        correct += 1;
    }

    // Verify MXFP8 power-of-2 bit-plane entropy collapse on mantissa bits 0..3.
    let mut rng = StdRng::seed_from_u64(9999);
    let mxfp8_path = dir.join("mxfp8_pow2.safetensors");
    let mx = make_mxfp8_pow2_dequantized_bf16(&mut rng, elems_per_tensor);
    write_bf16_safetensors(&mxfp8_path, &[("weight", vec![64, 128], mx)]).unwrap();
    let (mx_report, _) =
        scan_and_sign_safetensors(&mxfp8_path, ScanConfig::default(), None).unwrap();
    assert_eq!(mx_report.verdict, ForensicClassification::Fp8E4m3Dequantized);
    assert!(
        mx_report.bitplane_entropy[0] < 0.01 && mx_report.bitplane_entropy[3] < 0.01,
        "MXFP8 pow2 scaling must collapse mantissa bits 0..3 to 0 entropy"
    );

    assert_eq!(correct, total);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_multishard_hf_index_surgical_tampering_sarif_and_ledger() {
    let dir = temp_test_dir("multishard");
    let (sk, _) = generate_keypair();
    let vk = sk.verifying_key();
    let mut rng = StdRng::seed_from_u64(777);

    let elems = BLOCK_ELEMENTS * 16;
    // Shard 1: 1D LayerNorm (constant 1.0 -> must be skipped without false positives) + 3 genuine layers
    let norm_1d = vec![f32_to_bf16(1.0); 256];
    let shard1 = dir.join("model-00001-of-00002.safetensors");
    write_bf16_safetensors(
        &shard1,
        &[
            ("model.norm.weight", vec![256], norm_1d),
            ("model.layers.0.q_proj.weight", vec![16, 128], make_genuine_bf16(&mut rng, elems)),
            ("model.layers.1.q_proj.weight", vec![16, 128], make_genuine_bf16(&mut rng, elems)),
            ("model.layers.2.q_proj.weight", vec![16, 128], make_genuine_bf16(&mut rng, elems)),
        ],
    )
    .unwrap();

    // Shard 2: 3 genuine layers + 1 surgically NF4-quantized layer
    let shard2 = dir.join("model-00002-of-00002.safetensors");
    write_bf16_safetensors(
        &shard2,
        &[
            ("model.layers.3.q_proj.weight", vec![16, 128], make_genuine_bf16(&mut rng, elems)),
            ("model.layers.4.q_proj.weight", vec![16, 128], make_genuine_bf16(&mut rng, elems)),
            ("model.layers.5.q_proj.weight", vec![16, 128], make_genuine_bf16(&mut rng, elems)),
            (
                "model.layers.6.mlp.down_proj.weight",
                vec![16, 128],
                make_nf4_dequantized_bf16(&mut rng, elems),
            ),
        ],
    )
    .unwrap();

    // Hugging Face model.safetensors.index.json
    let index_path = dir.join("model.safetensors.index.json");
    let index_json = serde_json::json!({
        "metadata": { "total_size": 0 },
        "weight_map": {
            "model.norm.weight": "model-00001-of-00002.safetensors",
            "model.layers.0.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.1.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.2.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.3.q_proj.weight": "model-00002-of-00002.safetensors",
            "model.layers.4.q_proj.weight": "model-00002-of-00002.safetensors",
            "model.layers.5.q_proj.weight": "model-00002-of-00002.safetensors",
            "model.layers.6.mlp.down_proj.weight": "model-00002-of-00002.safetensors"
        }
    });
    std::fs::write(&index_path, serde_json::to_vec_pretty(&index_json).unwrap()).unwrap();

    let (report, receipt1) =
        scan_and_sign_safetensors(&index_path, ScanConfig::default(), Some(&sk)).unwrap();
    assert_eq!(report.shards_scanned, 2);
    assert_eq!(report.skipped_1d_tensors, 1);
    assert_eq!(report.bf16_tensors_scanned, 7);
    assert!(report.mixed_layer_tampering);
    assert_eq!(
        report.compromised_tensors,
        vec!["model.layers.6.mlp.down_proj.weight".to_string()]
    );
    assert_eq!(report.verdict, ForensicClassification::Int4Nf4Dequantized);
    verify_receipt(&receipt1, Some(&vk)).unwrap();

    // Verify SARIF 2.1.0 output contains WD001 finding for the exact compromised tensor.
    let sarif = scan_report_to_sarif(&report);
    assert_eq!(sarif["version"], "2.1.0");
    let results = sarif["runs"][0]["results"].as_array().unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0]["ruleId"], "WD001");

    // Verify hash-chained JSONL audit ledger + tamper detection.
    let ledger_path = dir.join("audit.jsonl");
    let (_, receipt2) =
        scan_and_sign_safetensors(&shard1, ScanConfig::default(), Some(&sk)).unwrap();
    append_ledger_entry(&ledger_path, receipt1).unwrap();
    append_ledger_entry(&ledger_path, receipt2).unwrap();

    let summary = verify_ledger_file(&ledger_path, Some(&vk), true).unwrap();
    assert_eq!(summary.entries_verified, 2);
    assert_eq!(summary.head_sequence, 2);
    assert!(summary.all_receipts_signed);

    // Tamper with the ledger file -> verification must fail.
    let tampered = std::fs::read_to_string(&ledger_path)
        .unwrap()
        .replace("INT4_NF4_DEQUANTIZED", "GENUINE_BF16");
    std::fs::write(&ledger_path, tampered).unwrap();
    assert!(verify_ledger_file(&ledger_path, Some(&vk), true).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_logprob_drift_jsd_tvd_kendall_tau_and_budget() {
    let p = vec![
        TokenLogprob { token: "Paris".into(), logprob: -0.05 },
        TokenLogprob { token: "Lyon".into(), logprob: -3.2 },
        TokenLogprob { token: "Marseille".into(), logprob: -4.1 },
        TokenLogprob { token: "Nice".into(), logprob: -5.0 },
        TokenLogprob { token: "Bordeaux".into(), logprob: -5.8 },
    ];
    let q_shifted = vec![
        TokenLogprob { token: "Lyon".into(), logprob: -0.4 },
        TokenLogprob { token: "Paris".into(), logprob: -1.3 },
        TokenLogprob { token: "Bordeaux".into(), logprob: -2.2 },
        TokenLogprob { token: "Nice".into(), logprob: -3.1 },
        TokenLogprob { token: "Marseille".into(), logprob: -4.0 },
    ];
    let q_reversed = vec![
        TokenLogprob { token: "Bordeaux".into(), logprob: -0.1 },
        TokenLogprob { token: "Nice".into(), logprob: -1.0 },
        TokenLogprob { token: "Marseille".into(), logprob: -2.0 },
        TokenLogprob { token: "Lyon".into(), logprob: -3.0 },
        TokenLogprob { token: "Paris".into(), logprob: -4.0 },
    ];

    assert!(jensen_shannon_divergence(&p, &p).abs() < 1e-12);
    assert!(total_variation_distance(&p, &p).abs() < 1e-12);
    let jsd_pq = jensen_shannon_divergence(&p, &q_shifted);
    let jsd_qp = jensen_shannon_divergence(&q_shifted, &p);
    assert!((jsd_pq - jsd_qp).abs() < 1e-12);
    assert!(jsd_pq > 0.2 && jsd_pq <= 1.0);
    assert!(total_variation_distance(&p, &q_shifted) > 0.5);

    assert!((kendall_tau_top5(&p, &p) - 1.0).abs() < 1e-12);
    assert!((kendall_tau_top5(&p, &q_reversed) + 1.0).abs() < 1e-12);
    assert!(kendall_tau_top5(&p, &q_shifted) < 0.5);

    let too_many = ProbeBaselineFile {
        schema: "weightdiff.baseline.v1".into(),
        model: "llama-3.1-70b".into(),
        temperature: 0.0,
        max_mean_jsd: 0.05,
        min_mean_kendall_tau: 0.80,
        prompts: (0..6)
            .map(|i| ProbePromptBaseline {
                id: format!("p{i}"),
                prompt: "Capital of France?".into(),
                max_tokens: 4,
                positions: vec![TokenPositionDistribution {
                    top_logprobs: p.clone(),
                }],
            })
            .collect(),
    };
    assert!(validate_probe_budget(&too_many).is_err());

    let too_long = ProbeBaselineFile {
        schema: "weightdiff.baseline.v1".into(),
        model: "llama-3.1-70b".into(),
        temperature: 0.0,
        max_mean_jsd: 0.05,
        min_mean_kendall_tau: 0.80,
        prompts: vec![ProbePromptBaseline {
            id: "p0".into(),
            prompt: "Capital of France?".into(),
            max_tokens: 500,
            positions: vec![TokenPositionDistribution { top_logprobs: p }],
        }],
    };
    assert!(validate_probe_budget(&too_long).is_err());
}

#[tokio::test]
async fn test_remote_probe_record_baseline_and_x402_gateway_end_to_end() {
    let mock_inference = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            Json(serde_json::json!({
                "choices": [{
                    "logprobs": {
                        "content": [{
                            "top_logprobs": [
                                { "token": "Lyon", "logprob": -0.35 },
                                { "token": "Paris", "logprob": -1.40 },
                                { "token": "Nice", "logprob": -2.50 },
                                { "token": "Marseille", "logprob": -3.40 },
                                { "token": "Toulouse", "logprob": -4.20 }
                            ]
                        }]
                    }
                }]
            }))
        }),
    );

    let inf_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let inf_addr = inf_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(inf_listener, mock_inference).await;
    });
    let endpoint_url = format!("http://{inf_addr}/v1/chat/completions");

    // 1. Record baseline from endpoint -> probing same endpoint yields DRIFT_NONE.
    let recorded = record_baseline_from_endpoint(
        &endpoint_url,
        "llama-3.1-70b-instruct",
        None,
        &[("geo".into(), "Capital of France?".into(), 8)],
        0.05,
        0.80,
    )
    .await
    .unwrap();

    let (gateway_sk, _) = generate_keypair();
    let gateway_vk = gateway_sk.verifying_key();
    let (clean_report, _) =
        probe_remote_endpoint(&endpoint_url, &recorded, None, None, Some(&gateway_sk))
            .await
            .unwrap();
    assert_eq!(clean_report.verdict, DriftVerdict::DriftNone);
    assert!(clean_report.downgrade_confidence < 1e-6);

    // 2. Probing against a Paris-first golden baseline yields DRIFT_DETECTED.
    let golden_baseline = ProbeBaselineFile {
        schema: "weightdiff.baseline.v1".into(),
        model: "llama-3.1-70b-instruct".into(),
        temperature: 0.0,
        max_mean_jsd: 0.05,
        min_mean_kendall_tau: 0.80,
        prompts: vec![ProbePromptBaseline {
            id: "geo_capital".into(),
            prompt: "Name the capital of France in one word.".into(),
            max_tokens: 8,
            positions: vec![TokenPositionDistribution {
                top_logprobs: vec![
                    TokenLogprob { token: "Paris".into(), logprob: -0.02 },
                    TokenLogprob { token: "Lyon".into(), logprob: -4.10 },
                    TokenLogprob { token: "Marseille".into(), logprob: -5.20 },
                    TokenLogprob { token: "Nice".into(), logprob: -6.00 },
                    TokenLogprob { token: "Bordeaux".into(), logprob: -6.50 },
                ],
            }],
        }],
    };
    let (drift_report, drift_receipt) =
        probe_remote_endpoint(&endpoint_url, &golden_baseline, None, None, Some(&gateway_sk))
            .await
            .unwrap();
    assert_eq!(drift_report.verdict, DriftVerdict::DriftDetected);
    assert!(drift_report.downgrade_confidence > 0.40);
    assert!((drift_report.top1_agreement_rate - 0.0).abs() < 1e-12);
    verify_receipt(&drift_receipt, Some(&gateway_vk)).unwrap();

    // 3. Launch production x402 gateway with ledger & Prometheus metrics.
    let scan_dir = temp_test_dir("x402_v1");
    let ledger_path = scan_dir.join("gateway_ledger.jsonl");
    let mut rng = StdRng::seed_from_u64(4242);
    let nf4_weights = make_nf4_dequantized_bf16(&mut rng, BLOCK_ELEMENTS * 16);
    write_bf16_safetensors(
        &scan_dir.join("suspect.safetensors"),
        &[("weight", vec![16, 128], nf4_weights)],
    )
    .unwrap();

    let x402_cfg = X402Config {
        pay_to: "0x1111111111111111111111111111111111111111".into(),
        network: "base".into(),
        asset: "USDC".into(),
        amount_units: 10_000,
        allowed_scan_dir: scan_dir.clone(),
        ledger_path: Some(ledger_path.clone()),
        rate_limit_per_min: 100,
    };
    let gw_app = build_router(GatewayState::new(gateway_sk, x402_cfg.clone()));
    let gw_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gw_addr = gw_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(gw_listener, gw_app).await;
    });

    let client = reqwest::Client::new();
    let base_url = format!("http://{gw_addr}");

    // Health check exposes key_id
    let health: serde_json::Value = client
        .get(format!("{base_url}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(health["gateway_key_id"].as_str().unwrap().starts_with("wdkey_"));

    // Unpaid -> 402
    let unpaid = client
        .post(format!("{base_url}/v1/audit/scan"))
        .json(&serde_json::json!({ "filename": "suspect.safetensors" }))
        .send()
        .await
        .unwrap();
    assert_eq!(unpaid.status().as_u16(), 402);

    // Paid -> 200 + signed receipt
    let (payer_sk, _) = generate_keypair();
    let proof = X402PaymentProof::sign_new(
        &payer_sk,
        "/v1/audit/scan",
        x402_cfg.amount_units,
        &x402_cfg.pay_to,
        &x402_cfg.network,
        &x402_cfg.asset,
        "nonce-v1-0001",
    );
    let proof_header = serde_json::to_string(&proof).unwrap();
    let paid = client
        .post(format!("{base_url}/v1/audit/scan"))
        .header("X-PAYMENT", &proof_header)
        .json(&serde_json::json!({ "filename": "suspect.safetensors" }))
        .send()
        .await
        .unwrap();
    assert_eq!(paid.status().as_u16(), 200);
    let gw_receipt: ForensicReceipt = paid.json().await.unwrap();
    assert_eq!(gw_receipt.verdict, "INT4_NF4_DEQUANTIZED");

    // Public /v1/verify verifies genuine receipt (200) and rejects tampered receipt (422).
    let verify_ok = client
        .post(format!("{base_url}/v1/verify"))
        .json(&serde_json::json!({ "receipt": gw_receipt }))
        .send()
        .await
        .unwrap();
    assert_eq!(verify_ok.status().as_u16(), 200);

    let mut bad_receipt = gw_receipt.clone();
    bad_receipt.verdict = "GENUINE_BF16".to_string();
    let verify_bad = client
        .post(format!("{base_url}/v1/verify"))
        .json(&serde_json::json!({ "receipt": bad_receipt }))
        .send()
        .await
        .unwrap();
    assert_eq!(verify_bad.status().as_u16(), 422);

    // Replay -> 402
    let replay = client
        .post(format!("{base_url}/v1/audit/scan"))
        .header("X-PAYMENT", &proof_header)
        .json(&serde_json::json!({ "filename": "suspect.safetensors" }))
        .send()
        .await
        .unwrap();
    assert_eq!(replay.status().as_u16(), 402);

    // Prometheus /metrics reflects counters
    let metrics_text = client
        .get(format!("{base_url}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics_text.contains("weightdiff_x402_payments_settled_total 1"));
    assert!(metrics_text.contains("weightdiff_scans_quantization_detected_total 1"));

    // Gateway ledger contains the cryptographically valid chain
    let gw_ledger = verify_ledger_file(&ledger_path, Some(&gateway_vk), true).unwrap();
    assert_eq!(gw_ledger.entries_verified, 1);

    let _ = std::fs::remove_dir_all(&scan_dir);
}

#[test]
fn test_adversarial_lsb_dither_overlap_smuggling_diff_and_quorum_krl() {
    use weightdiff_core::bf16_forensics::{diff_checkpoints, scan_safetensors_file};
    use weightdiff_core::keyring::{RevokedKeyEntry, TrustKeyring, TrustedKeyEntry};
    use weightdiff_core::{compute_key_id, cosign_receipt, hex_encode, now_unix_ms};

    let dir = temp_test_dir("v2_adversarial");
    let mut rng = StdRng::seed_from_u64(314159);
    let elems = BLOCK_ELEMENTS * 32;

    // 1. Adversarial LSB-dither attack: take NF4 weights and XOR random 2-bit noise into LSBs.
    let nf4_raw = make_nf4_dequantized_bf16(&mut rng, elems);
    let dithered: Vec<u16> = nf4_raw
        .into_iter()
        .map(|v| (v & 0xFFFC) | rng.gen_range(0u16..4u16))
        .collect();
    let dither_path = dir.join("dithered_nf4.safetensors");
    write_bf16_safetensors(&dither_path, &[("weight", vec![32, 128], dithered)]).unwrap();
    let dither_report = scan_safetensors_file(&dither_path, ScanConfig::default()).unwrap();
    assert!(
        dither_report.lsb_dither_evasion_detected,
        "LSB-dithered NF4 must trigger lsb_dither_evasion_detected"
    );
    assert!(
        !dither_report.verdict.is_genuine(),
        "LSB-dithered NF4 must never pass as GENUINE_BF16"
    );
    assert!(dither_report.mean_u_128_hi5 <= 24.0);

    // 2. Safetensors offset-overlap smuggling attack must be rejected.
    let overlap_path = dir.join("overlap_smuggle.safetensors");
    let raw_bytes = vec![0u8; BLOCK_ELEMENTS * 2];
    let bad_header = serde_json::json!({
        "tensor_a": { "dtype": "BF16", "shape": [1, 128], "data_offsets": [0, 256] },
        "tensor_b": { "dtype": "BF16", "shape": [1, 128], "data_offsets": [128, 256] }
    });
    let hb = serde_json::to_vec(&bad_header).unwrap();
    let mut file_bytes = Vec::new();
    file_bytes.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&hb);
    file_bytes.extend_from_slice(&raw_bytes);
    std::fs::write(&overlap_path, file_bytes).unwrap();
    let overlap_err = scan_safetensors_file(&overlap_path, ScanConfig::default()).unwrap_err();
    assert!(
        overlap_err.to_string().contains("overlapping tensor data_offsets"),
        "unexpected error: {overlap_err}"
    );

    // 3. Checkpoint-to-checkpoint forensic diff (genuine baseline vs regressed candidate).
    let base_path = dir.join("base.safetensors");
    let cand_path = dir.join("cand.safetensors");
    let layer0 = make_genuine_bf16(&mut rng, elems);
    let layer1_base = make_genuine_bf16(&mut rng, elems);
    let layer1_cand = make_nf4_dequantized_bf16(&mut rng, elems);
    write_bf16_safetensors(
        &base_path,
        &[
            ("layer.0.weight", vec![32, 128], layer0.clone()),
            ("layer.1.weight", vec![32, 128], layer1_base),
        ],
    )
    .unwrap();
    write_bf16_safetensors(
        &cand_path,
        &[
            ("layer.0.weight", vec![32, 128], layer0),
            ("layer.1.weight", vec![32, 128], layer1_cand),
        ],
    )
    .unwrap();

    let (sk1, _) = generate_keypair();
    let (sk2, _) = generate_keypair();
    let (sk3, _) = generate_keypair();

    let (diff_report, mut diff_receipt) =
        diff_checkpoints(&base_path, &cand_path, ScanConfig::default(), Some(&sk1)).unwrap();
    assert_eq!(diff_report.verdict, "DIFF_REGRESSION_DETECTED");
    assert_eq!(diff_report.regressed_tensors, vec!["layer.1.weight".to_string()]);

    // 4. M-of-N Quorum & KRL Key Revocation verification.
    cosign_receipt(&mut diff_receipt, &sk2).unwrap();
    assert_eq!(diff_receipt.co_signatures.len(), 1);

    let mut keyring = TrustKeyring {
        schema: "weightdiff.keyring.v1".to_string(),
        trusted_keys: vec![
            TrustedKeyEntry {
                key_id: compute_key_id(&sk1.verifying_key()),
                public_key_hex: hex_encode(&sk1.verifying_key().to_bytes()),
                role: "provider".to_string(),
                not_before_unix_ms: None,
                not_after_unix_ms: None,
            },
            TrustedKeyEntry {
                key_id: compute_key_id(&sk2.verifying_key()),
                public_key_hex: hex_encode(&sk2.verifying_key().to_bytes()),
                role: "auditor".to_string(),
                not_before_unix_ms: None,
                not_after_unix_ms: None,
            },
            TrustedKeyEntry {
                key_id: compute_key_id(&sk3.verifying_key()),
                public_key_hex: hex_encode(&sk3.verifying_key().to_bytes()),
                role: "cluster".to_string(),
                not_before_unix_ms: None,
                not_after_unix_ms: None,
            },
        ],
        revoked_keys: Vec::new(),
    };

    // 2-of-3 quorum succeeds; 3-of-3 fails.
    let q2 = keyring.verify_quorum(&diff_receipt, 2).unwrap();
    assert_eq!(q2.valid_signers.len(), 2);
    assert!(keyring.verify_quorum(&diff_receipt, 3).is_err());

    // Revoke key #2 via KRL -> 2-of-3 quorum must now fail!
    keyring.revoked_keys.push(RevokedKeyEntry {
        key_id: compute_key_id(&sk2.verifying_key()),
        revoked_at_unix_ms: now_unix_ms(),
        reason: "auditor_key_rotated".to_string(),
    });
    let krl_err = keyring.verify_quorum(&diff_receipt, 2).unwrap_err();
    assert!(
        krl_err.to_string().contains("revoked(auditor_key_rotated)"),
        "expected KRL revocation error, got: {krl_err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
