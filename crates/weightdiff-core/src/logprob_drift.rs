use crate::{build_receipt, CoreError, ForensicReceipt, ReceiptKind};
use ed25519_dalek::SigningKey;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

pub const MAX_PROBE_PROMPTS: usize = 5;
pub const MAX_TOTAL_PROBE_TOKENS: usize = 499; // strictly < 500 tokens
const PROB_FLOOR: f64 = 1e-12;
const MAX_HTTP_RETRIES: usize = 2;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenLogprob {
    pub token: String,
    pub logprob: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenPositionDistribution {
    pub top_logprobs: Vec<TokenLogprob>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbePromptBaseline {
    pub id: String,
    pub prompt: String,
    pub max_tokens: usize,
    pub positions: Vec<TokenPositionDistribution>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeBaselineFile {
    pub schema: String,
    pub model: String,
    pub temperature: f64,
    pub max_mean_jsd: f64,
    pub min_mean_kendall_tau: f64,
    pub prompts: Vec<ProbePromptBaseline>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbePositionDrift {
    pub position_index: usize,
    pub jsd_bits: f64,
    pub tvd: f64,
    pub kendall_tau_top5: f64,
    pub top1_match: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptDriftReport {
    pub id: String,
    pub positions_compared: usize,
    pub mean_jsd_bits: f64,
    pub max_jsd_bits: f64,
    pub mean_tvd: f64,
    pub mean_kendall_tau_top5: f64,
    pub min_kendall_tau_top5: f64,
    pub top1_agreement_rate: f64,
    pub positions: Vec<ProbePositionDrift>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DriftVerdict {
    DriftNone,
    DriftDetected,
}

impl DriftVerdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            DriftVerdict::DriftNone => "DRIFT_NONE",
            DriftVerdict::DriftDetected => "DRIFT_DETECTED",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogprobDriftReport {
    pub endpoint: String,
    pub model: String,
    pub prompts_evaluated: usize,
    pub total_tokens_budgeted: usize,
    pub mean_jsd_bits: f64,
    pub max_jsd_bits: f64,
    pub mean_tvd: f64,
    pub mean_kendall_tau_top5: f64,
    pub min_kendall_tau_top5: f64,
    pub top1_agreement_rate: f64,
    pub downgrade_confidence: f64,
    pub mean_latency_ms: f64,
    pub max_latency_ms: f64,
    pub threshold_max_mean_jsd: f64,
    pub threshold_min_mean_kendall_tau: f64,
    pub verdict: DriftVerdict,
    pub prompt_reports: Vec<PromptDriftReport>,
}

/// Validates that the probe baseline obeys `<= 5` temperature-0 prompts and `< 500` total tokens.
pub fn validate_probe_budget(baseline: &ProbeBaselineFile) -> Result<usize, CoreError> {
    if baseline.prompts.is_empty() {
        return Err(CoreError::BudgetExceeded(
            "baseline must contain at least 1 probe prompt".to_string(),
        ));
    }
    if baseline.prompts.len() > MAX_PROBE_PROMPTS {
        return Err(CoreError::BudgetExceeded(format!(
            "baseline has {} prompts; maximum allowed is {MAX_PROBE_PROMPTS}",
            baseline.prompts.len()
        )));
    }
    if baseline.temperature.abs() > f64::EPSILON {
        return Err(CoreError::BudgetExceeded(format!(
            "probe temperature must be 0.0, got {}",
            baseline.temperature
        )));
    }

    let mut total_tokens = 0usize;
    for p in &baseline.prompts {
        let prompt_est = p.prompt.len().div_ceil(4).max(1);
        total_tokens += prompt_est + p.max_tokens;
    }

    if total_tokens > MAX_TOTAL_PROBE_TOKENS {
        return Err(CoreError::BudgetExceeded(format!(
            "estimated probe token budget {total_tokens} exceeds strict <500 token limit"
        )));
    }
    Ok(total_tokens)
}

fn normalized_union_probs<'a>(
    baseline: &'a [TokenLogprob],
    observed: &'a [TokenLogprob],
) -> Vec<(f64, f64)> {
    let mut p_raw: BTreeMap<&'a str, f64> = BTreeMap::new();
    let mut q_raw: BTreeMap<&'a str, f64> = BTreeMap::new();
    let mut support: BTreeSet<&'a str> = BTreeSet::new();

    for entry in baseline {
        let prob = entry.logprob.exp().max(PROB_FLOOR);
        p_raw
            .entry(entry.token.as_str())
            .and_modify(|v| *v = v.max(prob))
            .or_insert(prob);
        support.insert(entry.token.as_str());
    }
    for entry in observed {
        let prob = entry.logprob.exp().max(PROB_FLOOR);
        q_raw
            .entry(entry.token.as_str())
            .and_modify(|v| *v = v.max(prob))
            .or_insert(prob);
        support.insert(entry.token.as_str());
    }

    let p_sum: f64 = support
        .iter()
        .map(|tok| p_raw.get(tok).copied().unwrap_or(PROB_FLOOR))
        .sum();
    let q_sum: f64 = support
        .iter()
        .map(|tok| q_raw.get(tok).copied().unwrap_or(PROB_FLOOR))
        .sum();

    support
        .iter()
        .map(|tok| {
            let p = p_raw.get(tok).copied().unwrap_or(PROB_FLOOR) / p_sum;
            let q = q_raw.get(tok).copied().unwrap_or(PROB_FLOOR) / q_sum;
            (p, q)
        })
        .collect()
}

/// Computes symmetric Jensen-Shannon divergence (base-2, in `[0.0, 1.0]`) between two
/// top-k token log-probability distributions over their union support.
pub fn jensen_shannon_divergence(baseline: &[TokenLogprob], observed: &[TokenLogprob]) -> f64 {
    if baseline.is_empty() && observed.is_empty() {
        return 0.0;
    }

    let pairs = normalized_union_probs(baseline, observed);
    let mut kl_pm = 0.0_f64;
    let mut kl_qm = 0.0_f64;

    for (p, q) in pairs {
        let m = 0.5 * (p + q);
        if p > 0.0 && m > 0.0 {
            kl_pm += p * (p / m).log2();
        }
        if q > 0.0 && m > 0.0 {
            kl_qm += q * (q / m).log2();
        }
    }

    (0.5 * (kl_pm + kl_qm)).clamp(0.0, 1.0)
}

/// Computes Total Variation Distance `0.5 * sum_x |P(x) - Q(x)|` in `[0.0, 1.0]`.
pub fn total_variation_distance(baseline: &[TokenLogprob], observed: &[TokenLogprob]) -> f64 {
    if baseline.is_empty() && observed.is_empty() {
        return 0.0;
    }
    let pairs = normalized_union_probs(baseline, observed);
    let l1: f64 = pairs.into_iter().map(|(p, q)| (p - q).abs()).sum();
    (0.5 * l1).clamp(0.0, 1.0)
}

fn top1_token(dist: &[TokenLogprob]) -> Option<&str> {
    dist.iter()
        .max_by(|a, b| {
            a.logprob
                .total_cmp(&b.logprob)
                .then_with(|| b.token.cmp(&a.token))
        })
        .map(|t| t.token.as_str())
}

/// Computes top-5 token-rank Kendall-Tau ($\tau_b$) correlation in `[-1.0, 1.0]`.
pub fn kendall_tau_top5(baseline: &[TokenLogprob], observed: &[TokenLogprob]) -> f64 {
    let mut b_sorted: Vec<&TokenLogprob> = baseline.iter().collect();
    b_sorted.sort_by(|a, b| {
        b.logprob
            .total_cmp(&a.logprob)
            .then_with(|| a.token.cmp(&b.token))
    });
    b_sorted.truncate(5);

    let mut o_sorted: Vec<&TokenLogprob> = observed.iter().collect();
    o_sorted.sort_by(|a, b| {
        b.logprob
            .total_cmp(&a.logprob)
            .then_with(|| a.token.cmp(&b.token))
    });
    o_sorted.truncate(5);

    let mut b_ranks: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, item) in b_sorted.iter().enumerate() {
        b_ranks.insert(item.token.as_str(), idx);
    }
    let mut o_ranks: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, item) in o_sorted.iter().enumerate() {
        o_ranks.insert(item.token.as_str(), idx);
    }

    let mut union_tokens: Vec<&str> = Vec::new();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for item in b_sorted.iter().chain(o_sorted.iter()) {
        if seen.insert(item.token.as_str()) {
            union_tokens.push(item.token.as_str());
        }
    }

    let n = union_tokens.len();
    if n < 2 {
        return if b_ranks == o_ranks { 1.0 } else { -1.0 };
    }

    let missing_rank = 5usize;
    let mut concordant = 0i64;
    let mut discordant = 0i64;
    let mut ties_x = 0i64;
    let mut ties_y = 0i64;

    for i in 0..n {
        let ti = union_tokens[i];
        let xi = b_ranks.get(ti).copied().unwrap_or(missing_rank);
        let yi = o_ranks.get(ti).copied().unwrap_or(missing_rank);

        for tj in union_tokens.iter().skip(i + 1) {
            let xj = b_ranks.get(tj).copied().unwrap_or(missing_rank);
            let yj = o_ranks.get(tj).copied().unwrap_or(missing_rank);

            let dx = xi.cmp(&xj);
            let dy = yi.cmp(&yj);

            match (dx, dy) {
                (std::cmp::Ordering::Equal, std::cmp::Ordering::Equal) => {
                    ties_x += 1;
                    ties_y += 1;
                }
                (std::cmp::Ordering::Equal, _) => ties_x += 1,
                (_, std::cmp::Ordering::Equal) => ties_y += 1,
                (a, b) if a == b => concordant += 1,
                _ => discordant += 1,
            }
        }
    }

    let n0 = (n * (n - 1) / 2) as i64;
    let denom = (((n0 - ties_x) as f64) * ((n0 - ties_y) as f64)).sqrt();
    if denom == 0.0 {
        return if b_ranks == o_ranks { 1.0 } else { 0.0 };
    }
    ((concordant - discordant) as f64 / denom).clamp(-1.0, 1.0)
}

/// Evaluates observed per-prompt token distributions against a `ProbeBaselineFile`.
pub fn evaluate_probe_observations(
    endpoint: &str,
    model_override: Option<&str>,
    baseline: &ProbeBaselineFile,
    observed_by_prompt: &[Vec<TokenPositionDistribution>],
    latencies_ms: &[f64],
) -> Result<LogprobDriftReport, CoreError> {
    let total_tokens_budgeted = validate_probe_budget(baseline)?;
    if observed_by_prompt.len() != baseline.prompts.len() {
        return Err(CoreError::RemoteApi(format!(
            "observed prompt count {} does not match baseline prompt count {}",
            observed_by_prompt.len(),
            baseline.prompts.len()
        )));
    }

    let mut prompt_reports = Vec::with_capacity(baseline.prompts.len());
    let mut all_jsd = Vec::new();
    let mut all_tvd = Vec::new();
    let mut all_tau = Vec::new();
    let mut top1_matches = 0usize;

    for (base_prompt, obs_positions) in baseline.prompts.iter().zip(observed_by_prompt.iter()) {
        let compared = base_prompt.positions.len().min(obs_positions.len());
        if compared == 0 {
            return Err(CoreError::RemoteApi(format!(
                "prompt '{}' returned 0 comparable logprob positions",
                base_prompt.id
            )));
        }

        let mut pos_reports = Vec::with_capacity(compared);
        let mut p_jsd_sum = 0.0_f64;
        let mut p_jsd_max = 0.0_f64;
        let mut p_tvd_sum = 0.0_f64;
        let mut p_tau_sum = 0.0_f64;
        let mut p_tau_min = 1.0_f64;
        let mut p_top1 = 0usize;

        for idx in 0..compared {
            let b_dist = &base_prompt.positions[idx].top_logprobs;
            let o_dist = &obs_positions[idx].top_logprobs;

            let jsd = jensen_shannon_divergence(b_dist, o_dist);
            let tvd = total_variation_distance(b_dist, o_dist);
            let tau = kendall_tau_top5(b_dist, o_dist);
            let top1_match = top1_token(b_dist) == top1_token(o_dist);

            p_jsd_sum += jsd;
            p_jsd_max = p_jsd_max.max(jsd);
            p_tvd_sum += tvd;
            p_tau_sum += tau;
            p_tau_min = p_tau_min.min(tau);
            if top1_match {
                p_top1 += 1;
                top1_matches += 1;
            }
            all_jsd.push(jsd);
            all_tvd.push(tvd);
            all_tau.push(tau);

            pos_reports.push(ProbePositionDrift {
                position_index: idx,
                jsd_bits: jsd,
                tvd,
                kendall_tau_top5: tau,
                top1_match,
            });
        }

        let comp_f = compared as f64;
        prompt_reports.push(PromptDriftReport {
            id: base_prompt.id.clone(),
            positions_compared: compared,
            mean_jsd_bits: p_jsd_sum / comp_f,
            max_jsd_bits: p_jsd_max,
            mean_tvd: p_tvd_sum / comp_f,
            mean_kendall_tau_top5: p_tau_sum / comp_f,
            min_kendall_tau_top5: p_tau_min,
            top1_agreement_rate: (p_top1 as f64) / comp_f,
            positions: pos_reports,
        });
    }

    let n_pos = all_jsd.len() as f64;
    let mean_jsd_bits = all_jsd.iter().sum::<f64>() / n_pos;
    let max_jsd_bits = all_jsd.iter().copied().fold(0.0_f64, f64::max);
    let mean_tvd = all_tvd.iter().sum::<f64>() / n_pos;
    let mean_kendall_tau_top5 = all_tau.iter().sum::<f64>() / n_pos;
    let min_kendall_tau_top5 = all_tau.iter().copied().fold(1.0_f64, f64::min);
    let top1_agreement_rate = (top1_matches as f64) / n_pos;

    // Composite downgrade confidence score in [0.0, 1.0]:
    // combines normalized JSD divergence, rank inversion (1 - tau)/2, and top-1 disagreement.
    let rank_penalty = ((1.0 - mean_kendall_tau_top5) * 0.5).clamp(0.0, 1.0);
    let top1_penalty = (1.0 - top1_agreement_rate).clamp(0.0, 1.0);
    let downgrade_confidence =
        (0.50 * mean_jsd_bits.min(1.0) + 0.30 * rank_penalty + 0.20 * top1_penalty)
            .clamp(0.0, 1.0);

    let (mean_latency_ms, max_latency_ms) = if latencies_ms.is_empty() {
        (0.0, 0.0)
    } else {
        let sum: f64 = latencies_ms.iter().sum();
        let max = latencies_ms.iter().copied().fold(0.0_f64, f64::max);
        (sum / (latencies_ms.len() as f64), max)
    };

    let verdict = if mean_jsd_bits > baseline.max_mean_jsd
        || mean_kendall_tau_top5 < baseline.min_mean_kendall_tau
    {
        DriftVerdict::DriftDetected
    } else {
        DriftVerdict::DriftNone
    };

    Ok(LogprobDriftReport {
        endpoint: endpoint.to_string(),
        model: model_override.unwrap_or(&baseline.model).to_string(),
        prompts_evaluated: prompt_reports.len(),
        total_tokens_budgeted,
        mean_jsd_bits,
        max_jsd_bits,
        mean_tvd,
        mean_kendall_tau_top5,
        min_kendall_tau_top5,
        top1_agreement_rate,
        downgrade_confidence,
        mean_latency_ms,
        max_latency_ms,
        threshold_max_mean_jsd: baseline.max_mean_jsd,
        threshold_min_mean_kendall_tau: baseline.min_mean_kendall_tau,
        verdict,
        prompt_reports,
    })
}

#[derive(Debug, Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest<'a> {
    model: &'a str,
    messages: Vec<ChatMessage<'a>>,
    temperature: f64,
    max_tokens: usize,
    logprobs: bool,
    top_logprobs: usize,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    logprobs: Option<ChatLogprobs>,
}

#[derive(Debug, Deserialize)]
struct ChatLogprobs {
    content: Option<Vec<ChatLogprobContent>>,
}

#[derive(Debug, Deserialize)]
struct ChatLogprobContent {
    top_logprobs: Vec<TokenLogprob>,
}

async fn fetch_prompt_logprobs(
    client: &reqwest::Client,
    endpoint: &str,
    model: &str,
    prompt_id: &str,
    prompt_text: &str,
    max_tokens: usize,
    api_key: Option<&str>,
) -> Result<(Vec<TokenPositionDistribution>, f64), CoreError> {
    let req_body = ChatCompletionRequest {
        model,
        messages: vec![ChatMessage {
            role: "user",
            content: prompt_text,
        }],
        temperature: 0.0,
        max_tokens,
        logprobs: true,
        top_logprobs: 5,
    };

    let mut attempt = 0usize;
    loop {
        let started = Instant::now();
        let mut req = client.post(endpoint).json(&req_body);
        if let Some(key) = api_key {
            req = req.bearer_auth(key);
        }

        let resp = req.send().await?;
        let status = resp.status();
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

        if (status.as_u16() == 429 || status.as_u16() == 503) && attempt < MAX_HTTP_RETRIES {
            attempt += 1;
            tokio::time::sleep(Duration::from_millis(150 * (attempt as u64))).await;
            continue;
        }

        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(CoreError::RemoteApi(format!(
                "endpoint returned HTTP {status}: {body}"
            )));
        }

        let parsed: ChatCompletionResponse = resp.json().await?;
        let choice = parsed.choices.into_iter().next().ok_or_else(|| {
            CoreError::RemoteApi(format!("no choices returned for prompt '{prompt_id}'"))
        })?;
        let content = choice
            .logprobs
            .and_then(|lp| lp.content)
            .ok_or_else(|| {
                CoreError::RemoteApi(format!(
                    "endpoint did not return logprobs.content for prompt '{prompt_id}'"
                ))
            })?;

        let positions = content
            .into_iter()
            .map(|c| TokenPositionDistribution {
                top_logprobs: c.top_logprobs,
            })
            .collect();
        return Ok((positions, elapsed_ms));
    }
}

/// Captures a deterministic temperature-0 baseline JSON from a trusted reference endpoint.
pub async fn record_baseline_from_endpoint(
    endpoint: &str,
    model: &str,
    api_key: Option<&str>,
    prompts: &[(String, String, usize)],
    max_mean_jsd: f64,
    min_mean_kendall_tau: f64,
) -> Result<ProbeBaselineFile, CoreError> {
    let draft = ProbeBaselineFile {
        schema: "weightdiff.baseline.v1".to_string(),
        model: model.to_string(),
        temperature: 0.0,
        max_mean_jsd,
        min_mean_kendall_tau,
        prompts: prompts
            .iter()
            .map(|(id, text, max_toks)| ProbePromptBaseline {
                id: id.clone(),
                prompt: text.clone(),
                max_tokens: *max_toks,
                positions: Vec::new(),
            })
            .collect(),
    };
    validate_probe_budget(&draft)?;

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()?;

    let mut recorded_prompts = Vec::with_capacity(prompts.len());
    for (id, text, max_toks) in prompts {
        let (positions, _) =
            fetch_prompt_logprobs(&client, endpoint, model, id, text, *max_toks, api_key).await?;
        recorded_prompts.push(ProbePromptBaseline {
            id: id.clone(),
            prompt: text.clone(),
            max_tokens: *max_toks,
            positions,
        });
    }

    Ok(ProbeBaselineFile {
        schema: "weightdiff.baseline.v1".to_string(),
        model: model.to_string(),
        temperature: 0.0,
        max_mean_jsd,
        min_mean_kendall_tau,
        prompts: recorded_prompts,
    })
}

/// Probes an OpenAI-compatible remote inference endpoint with temperature-0 prompts,
/// computes JSD, TVD, and Kendall-Tau drift against `baseline`, and returns a signed receipt.
pub async fn probe_remote_endpoint(
    endpoint: &str,
    baseline: &ProbeBaselineFile,
    api_key: Option<&str>,
    model_override: Option<&str>,
    signing_key: Option<&SigningKey>,
) -> Result<(LogprobDriftReport, ForensicReceipt), CoreError> {
    validate_probe_budget(baseline)?;

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()?;

    let model = model_override.unwrap_or(&baseline.model);
    let mut observed_by_prompt = Vec::with_capacity(baseline.prompts.len());
    let mut latencies_ms = Vec::with_capacity(baseline.prompts.len());

    for prompt in &baseline.prompts {
        let (positions, elapsed_ms) = fetch_prompt_logprobs(
            &client,
            endpoint,
            model,
            &prompt.id,
            &prompt.prompt,
            prompt.max_tokens,
            api_key,
        )
        .await?;
        observed_by_prompt.push(positions);
        latencies_ms.push(elapsed_ms);
    }

    let report = evaluate_probe_observations(
        endpoint,
        model_override,
        baseline,
        &observed_by_prompt,
        &latencies_ms,
    )?;
    let receipt = build_receipt(
        ReceiptKind::RemoteLogprobProbe,
        report.verdict.as_str(),
        &report,
        signing_key,
    )?;

    Ok((report, receipt))
}
