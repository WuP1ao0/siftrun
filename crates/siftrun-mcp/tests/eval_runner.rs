use std::collections::BTreeSet;
use std::error::Error;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use siftrun_core::{
    ArtifactRef, CompressionStats, ExperimentId, LogAndMetricsData, LogLineView, LogProcessor,
    LogQueryMode, LogStream, MAX_ENVELOPE_BYTES, MetricPointView, MetricSpecialValue, RequestId,
    ResponseEnvelope,
};
use siftrun_log::DeterministicLogProcessor;

const ENV_GROUND_TRUTH_PATH: &str = "SIFTRUN_EVAL_GROUND_TRUTH";
const ENV_REPORT_OUT_PATH: &str = "SIFTRUN_EVAL_REPORT_OUT";

#[derive(Debug, Deserialize)]
struct GroundTruthFile {
    eval_schema_version: u32,
    float_tolerance: f64,
    cases: Vec<GroundTruthCase>,
}

#[derive(Debug, Deserialize)]
struct GroundTruthCase {
    case_id: String,
    log_file: String,
    #[serde(default)]
    required_preserved_substrings: Vec<String>,
    #[serde(default)]
    expected_metrics: Vec<ExpectedMetric>,
}

#[derive(Debug, Deserialize)]
struct ExpectedMetric {
    name: String,
    step: Option<i64>,
    epoch: Option<i64>,
    value_f64: Option<f64>,
    special_value: Option<MetricSpecialValue>,
    is_anomaly: bool,
}

#[derive(Debug, Serialize)]
struct EvalHarnessReport {
    eval_schema_version: u32,
    raw_bytes_total: u64,
    compacted_bytes_total: u64,
    log_compression_ratio: f64,
    raw_to_compacted_factor: f64,
    traceback_recall: f64,
    max_envelope_bytes: usize,
    true_positives: usize,
    predicted_total: usize,
    ground_truth_total: usize,
    precision: f64,
    recall: f64,
    f1: f64,
}

fn evaluate_ground_truth(
    base_dir: &Path,
    ground_truth: &GroundTruthFile,
) -> Result<EvalHarnessReport, Box<dyn Error>> {
    let processor = DeterministicLogProcessor::new();
    let mut raw_bytes_total: u64 = 0;
    let mut compacted_bytes_total: u64 = 0;
    let mut required_substrings_total: usize = 0;
    let mut required_substrings_hit: usize = 0;
    let mut max_envelope_bytes: usize = 0;
    let mut true_positives: usize = 0;
    let mut predicted_total: usize = 0;
    let mut ground_truth_total: usize = 0;
    let mut visited_files: BTreeSet<PathBuf> = BTreeSet::new();

    for case in &ground_truth.cases {
        let log_path = base_dir.join(&case.log_file);
        if let Ok(canon) = std::fs::canonicalize(&log_path) {
            visited_files.insert(canon);
        }
        let raw_bytes = std::fs::read(&log_path)?;
        let processed = processor.process_chunk(LogStream::Stdout, &raw_bytes);

        raw_bytes_total = raw_bytes_total.saturating_add(processed.raw_bytes as u64);
        compacted_bytes_total =
            compacted_bytes_total.saturating_add(processed.compacted_bytes as u64);

        for needle in &case.required_preserved_substrings {
            required_substrings_total += 1;
            if processed.compacted_text.contains(needle.as_str()) {
                required_substrings_hit += 1;
            }
        }

        let mut used_predicted = vec![false; processed.extracted_metrics.len()];
        predicted_total += processed.extracted_metrics.len();
        ground_truth_total += case.expected_metrics.len();

        for expected in &case.expected_metrics {
            for (idx, pred) in processed.extracted_metrics.iter().enumerate() {
                if used_predicted[idx] {
                    continue;
                }
                let key_match = pred.name == expected.name
                    && pred.step == expected.step
                    && pred.epoch == expected.epoch
                    && pred.is_anomaly == expected.is_anomaly;
                if !key_match {
                    continue;
                }
                let value_match = match (expected.value_f64, expected.special_value) {
                    (Some(exp_val), None) => pred
                        .value_f64
                        .is_some_and(|p| (p - exp_val).abs() <= ground_truth.float_tolerance),
                    (None, Some(exp_special)) => {
                        pred.value_f64.is_none() && pred.special_value == Some(exp_special)
                    }
                    _ => false,
                };
                if value_match {
                    used_predicted[idx] = true;
                    true_positives += 1;
                    break;
                }
            }
        }

        let lines: Vec<LogLineView> = processed
            .compacted_text
            .lines()
            .enumerate()
            .map(|(i, text)| LogLineView {
                seq: u64::try_from(i + 1).unwrap_or(u64::MAX),
                stream: LogStream::Stdout,
                text: text.to_owned(),
            })
            .collect();
        let metrics: Vec<MetricPointView> = processed
            .extracted_metrics
            .iter()
            .map(|m| MetricPointView {
                name: m.name.clone(),
                step: m.step,
                epoch: m.epoch,
                value_f64: m.value_f64,
                special_value: m.special_value,
                unit: m.unit.clone(),
                is_anomaly: m.is_anomaly,
            })
            .collect();
        let anomalies = metrics.iter().filter(|m| m.is_anomaly).count();
        let env_data = LogAndMetricsData {
            exp_id: ExperimentId::new(format!("eval_{}", case.case_id))?,
            mode: LogQueryMode::Summary,
            compression: CompressionStats::from_totals(
                processed.raw_bytes as u64,
                processed.compacted_bytes as u64,
                processed.has_fatal_trace,
            ),
            log_lines: lines,
            metrics,
            anomalies_detected: anomalies,
            artifact_ref: Some(ArtifactRef::new(format!("eval/{}.raw.log", case.case_id))?),
            artifacts: Vec::new(),
            compare: None,
            guard_verdict: None,
        };
        let bounded = ResponseEnvelope::ok(
            "log_and_metrics",
            RequestId::new(format!("req_{}", case.case_id))?,
            env_data,
        )
        .into_bounded_json();
        assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
        max_envelope_bytes = max_envelope_bytes.max(bounded.len());
    }

    let logs_dir = base_dir.join("logs");
    if logs_dir.is_dir() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&logs_dir)?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "log"))
            .collect();
        entries.sort();
        for extra_log in entries {
            let canon = std::fs::canonicalize(&extra_log)?;
            if visited_files.contains(&canon) {
                continue;
            }
            let raw_bytes = std::fs::read(&extra_log)?;
            let processed = processor.process_chunk(LogStream::Stdout, &raw_bytes);
            raw_bytes_total = raw_bytes_total.saturating_add(processed.raw_bytes as u64);
            compacted_bytes_total =
                compacted_bytes_total.saturating_add(processed.compacted_bytes as u64);
        }
    }

    let log_compression_ratio = if raw_bytes_total == 0 {
        0.0
    } else {
        1.0 - (compacted_bytes_total as f64 / raw_bytes_total as f64)
    };
    let raw_to_compacted_factor = raw_bytes_total as f64 / compacted_bytes_total.max(1) as f64;
    let traceback_recall = if required_substrings_total == 0 {
        1.0
    } else {
        required_substrings_hit as f64 / required_substrings_total as f64
    };
    let precision = if predicted_total == 0 {
        0.0
    } else {
        true_positives as f64 / predicted_total as f64
    };
    let recall = if ground_truth_total == 0 {
        0.0
    } else {
        true_positives as f64 / ground_truth_total as f64
    };
    let f1 = if precision + recall == 0.0 {
        0.0
    } else {
        (2.0 * precision * recall) / (precision + recall)
    };

    Ok(EvalHarnessReport {
        eval_schema_version: ground_truth.eval_schema_version,
        raw_bytes_total,
        compacted_bytes_total,
        log_compression_ratio,
        raw_to_compacted_factor,
        traceback_recall,
        max_envelope_bytes,
        true_positives,
        predicted_total,
        ground_truth_total,
        precision,
        recall,
        f1,
    })
}

#[test]
fn eval_logs_and_metrics_harness() -> Result<(), Box<dyn Error>> {
    if let Some(gt_path_os) = std::env::var_os(ENV_GROUND_TRUTH_PATH) {
        let gt_path = PathBuf::from(gt_path_os);
        let raw_gt = std::fs::read_to_string(&gt_path)?;
        let ground_truth: GroundTruthFile = serde_json::from_str(&raw_gt)?;
        let base_dir = gt_path
            .parent()
            .ok_or("ground truth path has no parent directory")?;
        let report = evaluate_ground_truth(base_dir, &ground_truth)?;
        if let Some(out_path_os) = std::env::var_os(ENV_REPORT_OUT_PATH) {
            let out_path = PathBuf::from(out_path_os);
            if let Some(parent) = out_path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(out_path, serde_json::to_string_pretty(&report)?)?;
        }
        assert!(report.max_envelope_bytes <= MAX_ENVELOPE_BYTES);
        return Ok(());
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let temp_dir = std::env::temp_dir().join(format!(
        "siftrun_eval_harness_{}_{nanos}",
        std::process::id()
    ));
    let logs_dir = temp_dir.join("logs");
    std::fs::create_dir_all(&logs_dir)?;

    let mut noisy = String::new();
    for step in 1..=200 {
        noisy.push_str(&format!(
            "2026-12-30 10:00:{:02} INFO Epoch 1/1 worker batch {step}/200 ok\n",
            step % 60
        ));
    }
    noisy.push_str("step=100 epoch=1 loss=0.412 acc=0.895\n");
    noisy.push_str("Traceback (most recent call last):\n");
    noisy.push_str("torch.cuda.OutOfMemoryError: CUDA out of memory\n");
    std::fs::write(logs_dir.join("sample.log"), noisy)?;

    let gt = GroundTruthFile {
        eval_schema_version: 1,
        float_tolerance: 1e-6,
        cases: vec![GroundTruthCase {
            case_id: "sample".to_owned(),
            log_file: "logs/sample.log".to_owned(),
            required_preserved_substrings: vec![
                "Traceback (most recent call last):".to_owned(),
                "torch.cuda.OutOfMemoryError".to_owned(),
            ],
            expected_metrics: vec![
                ExpectedMetric {
                    name: "loss".to_owned(),
                    step: Some(100),
                    epoch: Some(1),
                    value_f64: Some(0.412),
                    special_value: None,
                    is_anomaly: false,
                },
                ExpectedMetric {
                    name: "acc".to_owned(),
                    step: Some(100),
                    epoch: Some(1),
                    value_f64: Some(0.895),
                    special_value: None,
                    is_anomaly: false,
                },
            ],
        }],
    };

    let report = evaluate_ground_truth(&temp_dir, &gt)?;
    let _ = std::fs::remove_dir_all(&temp_dir);

    assert!(report.log_compression_ratio >= 0.70);
    assert!((report.traceback_recall - 1.0).abs() <= f64::EPSILON);
    assert!((report.f1 - 1.0).abs() <= f64::EPSILON);
    assert!(report.max_envelope_bytes <= MAX_ENVELOPE_BYTES);
    Ok(())
}
