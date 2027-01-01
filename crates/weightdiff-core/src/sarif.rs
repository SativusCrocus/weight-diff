use crate::bf16_forensics::{ForensicClassification, ScanReport};
use serde_json::{json, Value};

/// Renders a `ScanReport` as a SARIF 2.1.0 JSON document compatible with GitHub Code Scanning
/// and enterprise CI/CD security gates.
pub fn scan_report_to_sarif(report: &ScanReport) -> Value {
    let mut results = Vec::new();

    for tensor in &report.tensors {
        if tensor.classification.is_genuine() {
            continue;
        }
        let (rule_id, level) = match tensor.classification {
            ForensicClassification::Int4Nf4Dequantized => ("WD001", "error"),
            ForensicClassification::Fp8E4m3Dequantized => ("WD002", "error"),
            ForensicClassification::AnomalousQuantized => ("WD003", "warning"),
            ForensicClassification::GenuineBf16 => continue,
        };

        results.push(json!({
            "ruleId": rule_id,
            "level": level,
            "message": {
                "text": format!(
                    "Tensor '{}' in '{}' classified as {} (mean U_128={:.2}, mean H_low4={:.2} bits, bit0_entropy={:.2} bits, chi2_low4={:.2}).",
                    tensor.name,
                    tensor.shard_file,
                    tensor.classification.as_str(),
                    tensor.mean_u_128,
                    tensor.mean_h_low4,
                    tensor.bitplane_entropy[0],
                    tensor.mean_chi2_low4,
                )
            },
            "locations": [{
                "physicalLocation": {
                    "artifactLocation": {
                        "uri": tensor.shard_file
                    }
                },
                "logicalLocations": [{
                    "name": tensor.name,
                    "kind": "tensor"
                }]
            }]
        }));
    }

    json!({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {
                "driver": {
                    "name": "weight-diff",
                    "version": env!("CARGO_PKG_VERSION"),
                    "informationUri": "https://github.com/weight-diff/weight-diff",
                    "rules": [
                        {
                            "id": "WD001",
                            "name": "SilentInt4Nf4Quantization",
                            "shortDescription": { "text": "Silent INT4/NF4 quantization detected inside claimed BF16 tensor" },
                            "defaultConfiguration": { "level": "error" }
                        },
                        {
                            "id": "WD002",
                            "name": "SilentFp8E4m3Quantization",
                            "shortDescription": { "text": "Silent FP8 E4M3 quantization detected inside claimed BF16 tensor" },
                            "defaultConfiguration": { "level": "error" }
                        },
                        {
                            "id": "WD003",
                            "name": "AnomalousBf16MantissaEntropy",
                            "shortDescription": { "text": "Anomalous BF16 block cardinality or low-mantissa entropy detected" },
                            "defaultConfiguration": { "level": "warning" }
                        }
                    ]
                }
            },
            "properties": {
                "verdict": report.verdict.as_str(),
                "file_digest_sha256": report.file_digest_sha256,
                "scan_duration_ms": report.scan_duration_ms,
                "shards_scanned": report.shards_scanned,
                "mixed_layer_tampering": report.mixed_layer_tampering
            },
            "results": results
        }]
    })
}
