use std::collections::BTreeMap;
use std::path::Path;

use crate::constants::{MAX_HYPERPARAM_VALUE_BYTES, MAX_HYPERPARAMS_COUNT};
use crate::envelope::{EnvelopeShrinkable, ShrinkOutcome};
use crate::error::CoreError;
use crate::ids::{ArtifactRef, ExperimentId};

pub const MAX_COMPARE_EXPERIMENTS: usize = 8;
pub const MAX_EXTERNAL_RUNS_PER_COMPARE: usize = 4;

const MAX_GIT_HEAD_LEN: usize = 64;

pub trait ExternalRunReader: Send + Sync {
    fn read_external_run(&self, path: &Path) -> ExternalRunSummary;
}

fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

fn is_valid_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn validate_non_empty_no_control(field: &str, value: &str) -> Result<(), CoreError> {
    if value.trim().is_empty() {
        return Err(CoreError::InvalidInput(format!(
            "{field} must not be empty"
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(CoreError::InvalidInput(format!(
            "{field} must not contain control characters"
        )));
    }
    Ok(())
}

fn validate_optional_git_head(git_head: Option<&str>) -> Result<(), CoreError> {
    if let Some(head) = git_head {
        if head.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "git_head must not be empty when present".to_owned(),
            ));
        }
        if head.len() > MAX_GIT_HEAD_LEN {
            return Err(CoreError::InvalidInput(format!(
                "git_head length {} exceeds limit {MAX_GIT_HEAD_LEN}",
                head.len()
            )));
        }
        if head.chars().any(|ch| ch.is_control() || ch.is_whitespace()) {
            return Err(CoreError::InvalidInput(
                "git_head must not contain control or whitespace characters".to_owned(),
            ));
        }
    }
    Ok(())
}

fn validate_optional_sha256(field: &str, digest: Option<&str>) -> Result<(), CoreError> {
    if let Some(value) = digest
        && !is_valid_sha256_hex(value)
    {
        return Err(CoreError::InvalidInput(format!(
            "{field} must be 64 hexadecimal characters"
        )));
    }
    Ok(())
}

fn validate_hyperparams(hyperparams: &BTreeMap<String, String>) -> Result<(), CoreError> {
    if hyperparams.len() > MAX_HYPERPARAMS_COUNT {
        return Err(CoreError::InvalidInput(format!(
            "hyperparams count {} exceeds limit {MAX_HYPERPARAMS_COUNT}",
            hyperparams.len()
        )));
    }
    for (key, value) in hyperparams {
        validate_non_empty_no_control("hyperparam key", key)?;
        if value.len() > MAX_HYPERPARAM_VALUE_BYTES {
            return Err(CoreError::InvalidInput(format!(
                "hyperparam '{key}' value length {} exceeds limit {MAX_HYPERPARAM_VALUE_BYTES}",
                value.len()
            )));
        }
        if value.chars().any(char::is_control) {
            return Err(CoreError::InvalidInput(format!(
                "hyperparam '{key}' value must not contain control characters"
            )));
        }
    }
    Ok(())
}

fn validate_optional_finite(field: &str, value: Option<f64>) -> Result<(), CoreError> {
    if let Some(number) = value
        && !number.is_finite()
    {
        return Err(CoreError::InvalidInput(format!("{field} must be finite")));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RunLineage {
    pub exp_id: ExperimentId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_head: Option<String>,
    #[serde(default)]
    pub git_dirty: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dirty_diff_sha256: Option<String>,
    #[serde(default)]
    pub diff_truncated: bool,
    pub command_fingerprint: String,
    pub env_fingerprint: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub hyperparams: BTreeMap<String, String>,
    pub created_at_ms: i64,
}

impl RunLineage {
    pub fn validate(&self) -> Result<(), CoreError> {
        validate_optional_git_head(self.git_head.as_deref())?;
        validate_optional_sha256("dirty_diff_sha256", self.dirty_diff_sha256.as_deref())?;
        validate_non_empty_no_control("command_fingerprint", &self.command_fingerprint)?;
        validate_non_empty_no_control("env_fingerprint", &self.env_fingerprint)?;
        validate_hyperparams(&self.hyperparams)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CompareRunValue {
    pub exp_id: ExperimentId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_abs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_pct: Option<f64>,
    pub count: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub special_value_count: u64,
}

impl CompareRunValue {
    pub fn validate(&self) -> Result<(), CoreError> {
        validate_optional_finite("final_value", self.final_value)?;
        validate_optional_finite("min_value", self.min_value)?;
        validate_optional_finite("max_value", self.max_value)?;
        validate_optional_finite("best_value", self.best_value)?;
        validate_optional_finite("delta_abs", self.delta_abs)?;
        validate_optional_finite("delta_pct", self.delta_pct)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CompareRow {
    pub metric_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_value: Option<f64>,
    #[serde(default)]
    pub values: Vec<CompareRunValue>,
}

impl CompareRow {
    pub fn validate(&self) -> Result<(), CoreError> {
        validate_non_empty_no_control("metric_name", &self.metric_name)?;
        if let Some(unit) = &self.unit {
            validate_non_empty_no_control("unit", unit)?;
        }
        validate_optional_finite("baseline_value", self.baseline_value)?;
        for value in &self.values {
            value.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HyperparamDiff {
    pub key: String,
    #[serde(default)]
    pub values: BTreeMap<ExperimentId, Option<String>>,
}

impl HyperparamDiff {
    pub fn validate(&self) -> Result<(), CoreError> {
        validate_non_empty_no_control("hyperparam diff key", &self.key)?;
        for value in self.values.values().flatten() {
            if value.len() > MAX_HYPERPARAM_VALUE_BYTES {
                return Err(CoreError::InvalidInput(format!(
                    "hyperparam diff '{}' value length {} exceeds limit {MAX_HYPERPARAM_VALUE_BYTES}",
                    self.key,
                    value.len()
                )));
            }
            if value.chars().any(char::is_control) {
                return Err(CoreError::InvalidInput(format!(
                    "hyperparam diff '{}' value must not contain control characters",
                    self.key
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LineageView {
    pub exp_id: ExperimentId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_head: Option<String>,
    #[serde(default)]
    pub git_dirty: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dirty_diff_sha256: Option<String>,
    #[serde(default)]
    pub diff_truncated: bool,
    pub command_fingerprint: String,
    pub env_fingerprint: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub hyperparams: BTreeMap<String, String>,
}

impl LineageView {
    pub fn validate(&self) -> Result<(), CoreError> {
        validate_optional_git_head(self.git_head.as_deref())?;
        validate_optional_sha256("dirty_diff_sha256", self.dirty_diff_sha256.as_deref())?;
        validate_non_empty_no_control("command_fingerprint", &self.command_fingerprint)?;
        validate_non_empty_no_control("env_fingerprint", &self.env_fingerprint)?;
        validate_hyperparams(&self.hyperparams)?;
        Ok(())
    }
}

impl From<&RunLineage> for LineageView {
    fn from(value: &RunLineage) -> Self {
        Self {
            exp_id: value.exp_id.clone(),
            git_head: value.git_head.clone(),
            git_dirty: value.git_dirty,
            dirty_diff_sha256: value.dirty_diff_sha256.clone(),
            diff_truncated: value.diff_truncated,
            command_fingerprint: value.command_fingerprint.clone(),
            env_fingerprint: value.env_fingerprint.clone(),
            hyperparams: value.hyperparams.clone(),
        }
    }
}

impl From<RunLineage> for LineageView {
    fn from(value: RunLineage) -> Self {
        Self {
            exp_id: value.exp_id,
            git_head: value.git_head,
            git_dirty: value.git_dirty,
            dirty_diff_sha256: value.dirty_diff_sha256,
            diff_truncated: value.diff_truncated,
            command_fingerprint: value.command_fingerprint,
            env_fingerprint: value.env_fingerprint,
            hyperparams: value.hyperparams,
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExternalRunMetric {
    pub tag: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_step: Option<i64>,
    pub count: u64,
}

impl ExternalRunMetric {
    pub fn validate(&self) -> Result<(), CoreError> {
        validate_non_empty_no_control("external metric tag", &self.tag)?;
        validate_optional_finite("min_value", self.min_value)?;
        validate_optional_finite("max_value", self.max_value)?;
        validate_optional_finite("last_value", self.last_value)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExternalRunSummary {
    pub path: String,
    pub format: String,
    pub status: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metrics: Vec<ExternalRunMetric>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub hyperparams: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub skipped_records: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degraded_note: Option<String>,
}

impl ExternalRunSummary {
    pub fn validate(&self) -> Result<(), CoreError> {
        validate_non_empty_no_control("external run path", &self.path)?;
        validate_non_empty_no_control("external run format", &self.format)?;
        validate_non_empty_no_control("external run status", &self.status)?;
        for metric in &self.metrics {
            metric.validate()?;
        }
        validate_hyperparams(&self.hyperparams)?;
        if let Some(note) = &self.degraded_note
            && note.chars().any(char::is_control)
        {
            return Err(CoreError::InvalidInput(
                "external run degraded_note must not contain control characters".to_owned(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CompareArtifactSummary {
    pub exp_id: ExperimentId,
    pub total_count: usize,
    pub total_bytes: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_paths: Vec<String>,
}

impl CompareArtifactSummary {
    pub fn validate(&self) -> Result<(), CoreError> {
        for path in &self.top_paths {
            validate_non_empty_no_control("compare artifact path", path)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CompareData {
    pub baseline_exp_id: ExperimentId,
    #[serde(default)]
    pub compared_exp_ids: Vec<ExperimentId>,
    #[serde(default)]
    pub rows: Vec<CompareRow>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hyperparam_diff: Vec<HyperparamDiff>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lineage: Vec<LineageView>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifact_summary: Vec<CompareArtifactSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub external_runs: Vec<ExternalRunSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_ref: Option<ArtifactRef>,
}

impl CompareData {
    pub fn validate(&self) -> Result<(), CoreError> {
        for row in &self.rows {
            row.validate()?;
        }
        for diff in &self.hyperparam_diff {
            diff.validate()?;
        }
        for item in &self.lineage {
            item.validate()?;
        }
        for artifact in &self.artifact_summary {
            artifact.validate()?;
        }
        for external in &self.external_runs {
            external.validate()?;
        }
        Ok(())
    }
}

impl EnvelopeShrinkable for CompareData {
    fn shrink_step(&mut self) -> Option<ShrinkOutcome> {
        if self.external_runs.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: self.artifact_ref.clone(),
            });
        }
        if self.artifact_summary.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: self.artifact_ref.clone(),
            });
        }
        if let Some(view) = self
            .lineage
            .iter_mut()
            .rev()
            .find(|item| !item.hyperparams.is_empty())
        {
            let dropped = view.hyperparams.len();
            view.hyperparams.clear();
            return Some(ShrinkOutcome {
                omitted_delta: dropped,
                next_cursor: None,
                artifact_ref: self.artifact_ref.clone(),
            });
        }
        if self.rows.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: self.artifact_ref.clone(),
            });
        }
        if self.hyperparam_diff.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: self.artifact_ref.clone(),
            });
        }
        if self.lineage.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: self.artifact_ref.clone(),
            });
        }
        None
    }

    fn artifact_ref(&self) -> Option<ArtifactRef> {
        self.artifact_ref.clone()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{
        CompareData, CompareRow, CompareRunValue, ExternalRunMetric, ExternalRunSummary,
        HyperparamDiff, LineageView, RunLineage,
    };
    use crate::constants::{MAX_ENVELOPE_BYTES, MAX_HYPERPARAM_VALUE_BYTES, MAX_HYPERPARAMS_COUNT};
    use crate::envelope::{EnvelopeStatus, ResponseEnvelope};
    use crate::error::ErrorCode;
    use crate::hash::sha256_hex;
    use crate::ids::{ArtifactRef, ExperimentId, RequestId};

    fn sample_lineage(exp_id: &str) -> Result<RunLineage, Box<dyn std::error::Error>> {
        let mut hyperparams = BTreeMap::new();
        hyperparams.insert("lr".to_owned(), "1e-3".to_owned());
        hyperparams.insert("batch_size".to_owned(), "64".to_owned());
        Ok(RunLineage {
            exp_id: ExperimentId::new(exp_id)?,
            git_head: Some("955ff928a85ace39b41303beabea9cf704cec3a4".to_owned()),
            git_dirty: true,
            dirty_diff_sha256: Some(sha256_hex(b"diff-payload")),
            diff_truncated: false,
            command_fingerprint: sha256_hex(b"cmd"),
            env_fingerprint: sha256_hex(b"env"),
            hyperparams,
            created_at_ms: 1_700_000_000_000,
        })
    }

    #[test]
    fn run_lineage_round_trips_and_skips_optional_fields() -> Result<(), Box<dyn std::error::Error>>
    {
        let minimal = RunLineage {
            exp_id: ExperimentId::new("exp_lin_01")?,
            git_head: None,
            git_dirty: false,
            dirty_diff_sha256: None,
            diff_truncated: false,
            command_fingerprint: sha256_hex(b"cmd"),
            env_fingerprint: sha256_hex(b"env"),
            hyperparams: BTreeMap::new(),
            created_at_ms: 1_700_000_000_001,
        };
        minimal.validate()?;
        let minimal_json = serde_json::to_string(&minimal)?;
        assert!(!minimal_json.contains("\"git_head\""));
        assert!(!minimal_json.contains("\"dirty_diff_sha256\""));
        assert!(!minimal_json.contains("\"hyperparams\""));
        assert_eq!(serde_json::from_str::<RunLineage>(&minimal_json)?, minimal);

        let full = sample_lineage("exp_lin_02")?;
        full.validate()?;
        let full_json = serde_json::to_string(&full)?;
        assert!(full_json.contains("\"git_head\""));
        assert!(full_json.contains("\"dirty_diff_sha256\""));
        assert!(full_json.contains("\"hyperparams\""));
        assert_eq!(serde_json::from_str::<RunLineage>(&full_json)?, full);

        let view = LineageView::from(&full);
        view.validate()?;
        assert_eq!(view, LineageView::from(full));
        Ok(())
    }

    #[test]
    fn run_lineage_validate_rejects_invalid_fields() -> Result<(), Box<dyn std::error::Error>> {
        let base = sample_lineage("exp_val_01")?;

        let mut empty_cmd_fp = base.clone();
        empty_cmd_fp.command_fingerprint = "   ".to_owned();
        assert_eq!(
            empty_cmd_fp.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );

        let mut empty_env_fp = base.clone();
        empty_env_fp.env_fingerprint = String::new();
        assert_eq!(
            empty_env_fp.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );

        let mut bad_sha = base.clone();
        bad_sha.dirty_diff_sha256 = Some("not-a-valid-sha256".to_owned());
        assert_eq!(
            bad_sha.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );

        let mut non_hex_sha = base.clone();
        non_hex_sha.dirty_diff_sha256 = Some("z".repeat(64));
        assert_eq!(
            non_hex_sha.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );

        let mut too_many = base.clone();
        too_many.hyperparams.clear();
        for idx in 0..=MAX_HYPERPARAMS_COUNT {
            too_many
                .hyperparams
                .insert(format!("k{idx:02}"), "1".to_owned());
        }
        assert_eq!(
            too_many.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );

        let mut too_long_value = base.clone();
        too_long_value.hyperparams.insert(
            "long".to_owned(),
            "x".repeat(MAX_HYPERPARAM_VALUE_BYTES + 1),
        );
        assert_eq!(
            too_long_value.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );

        let mut ctrl_value = base.clone();
        ctrl_value
            .hyperparams
            .insert("lr".to_owned(), "1e-3\n".to_owned());
        assert_eq!(
            ctrl_value.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );

        let mut ctrl_head = base.clone();
        ctrl_head.git_head = Some("abc\ndef".to_owned());
        assert_eq!(
            ctrl_head.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );

        let mut ctrl_fp = base;
        ctrl_fp.command_fingerprint = "abc\u{0000}def".to_owned();
        assert_eq!(
            ctrl_fp.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );
        Ok(())
    }

    #[test]
    fn compare_data_round_trips_validates_and_shrinks_within_envelope()
    -> Result<(), Box<dyn std::error::Error>> {
        let exp_a = ExperimentId::new("exp_cmp_01")?;
        let exp_b = ExperimentId::new("exp_cmp_02")?;
        let mut diff_values = BTreeMap::new();
        diff_values.insert(exp_a.clone(), Some("1e-3".to_owned()));
        diff_values.insert(exp_b.clone(), Some("5e-4".to_owned()));

        let data = CompareData {
            baseline_exp_id: exp_a.clone(),
            compared_exp_ids: vec![exp_a.clone(), exp_b.clone()],
            rows: vec![CompareRow {
                metric_name: "total_loss".to_owned(),
                unit: None,
                baseline_value: Some(0.32),
                values: vec![
                    CompareRunValue {
                        exp_id: exp_a.clone(),
                        final_value: Some(0.32),
                        min_value: Some(0.31),
                        max_value: Some(0.95),
                        best_value: Some(0.31),
                        delta_abs: Some(0.0),
                        delta_pct: Some(0.0),
                        count: 20,
                        special_value_count: 0,
                    },
                    CompareRunValue {
                        exp_id: exp_b.clone(),
                        final_value: Some(0.24),
                        min_value: Some(0.24),
                        max_value: Some(0.91),
                        best_value: Some(0.24),
                        delta_abs: Some(-0.08),
                        delta_pct: Some(-25.0),
                        count: 20,
                        special_value_count: 1,
                    },
                ],
            }],
            hyperparam_diff: vec![HyperparamDiff {
                key: "lr".to_owned(),
                values: diff_values,
            }],
            lineage: vec![
                LineageView::from(sample_lineage("exp_cmp_01")?),
                LineageView::from(sample_lineage("exp_cmp_02")?),
            ],
            artifact_summary: Vec::new(),
            external_runs: vec![ExternalRunSummary {
                path: "external/events_run_01".to_owned(),
                format: "event_log".to_owned(),
                status: "ok".to_owned(),
                metrics: vec![ExternalRunMetric {
                    tag: "train/loss".to_owned(),
                    min_value: Some(0.22),
                    max_value: Some(0.98),
                    last_value: Some(0.23),
                    last_step: Some(100),
                    count: 50,
                }],
                hyperparams: BTreeMap::new(),
                skipped_records: 0,
                degraded_note: None,
            }],
            artifact_ref: Some(ArtifactRef::new("artifacts/compare_01.json")?),
        };
        data.validate()?;
        let json = serde_json::to_string(&data)?;
        assert!(!json.contains("\"skipped_records\""));
        assert!(!json.contains("\"degraded_note\""));
        assert_eq!(serde_json::from_str::<CompareData>(&json)?, data);

        let mut bad_row = data.clone();
        bad_row.rows[0].baseline_value = Some(f64::NAN);
        assert_eq!(
            bad_row.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );

        let mut oversized = data;
        for idx in 0..40usize {
            oversized.rows.push(CompareRow {
                metric_name: format!("metric_{idx:02}_{}", "m".repeat(40)),
                unit: None,
                baseline_value: Some(0.5),
                values: vec![CompareRunValue {
                    exp_id: exp_a.clone(),
                    final_value: Some(0.5),
                    min_value: Some(0.4),
                    max_value: Some(0.9),
                    best_value: Some(0.4),
                    delta_abs: Some(0.0),
                    delta_pct: Some(0.0),
                    count: 10,
                    special_value_count: 0,
                }],
            });
        }
        let bounded = ResponseEnvelope::ok(
            "log_and_metrics",
            RequestId::new("req_cmp_shrink")?,
            oversized,
        )
        .into_bounded_json();
        assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
        let parsed: ResponseEnvelope<CompareData> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(parsed.status, EnvelopeStatus::Ok);
        assert!(parsed.truncated);
        assert_eq!(
            parsed.truncation_meta.and_then(|meta| meta.artifact_ref),
            Some(ArtifactRef::new("artifacts/compare_01.json")?)
        );
        Ok(())
    }

    #[test]
    fn log_and_metrics_input_validate_enforces_compare_mode_rules()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::tools::{LogAndMetricsInput, LogQueryMode};

        let exp_a = ExperimentId::new("exp_cmp_val_a")?;
        let exp_b = ExperimentId::new("exp_cmp_val_b")?;

        let non_compare_with_peers = LogAndMetricsInput {
            exp_id: exp_a.clone(),
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(vec![exp_b.clone()]),
            external_runs: None,
        };
        assert_eq!(
            non_compare_with_peers.validate().err().map(|e| e.code()),
            Some(ErrorCode::InvalidInput)
        );

        let non_compare_with_ext = LogAndMetricsInput {
            exp_id: exp_a.clone(),
            mode: LogQueryMode::Metrics,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: None,
            external_runs: Some(vec!["runs/tb".to_owned()]),
        };
        assert_eq!(
            non_compare_with_ext.validate().err().map(|e| e.code()),
            Some(ErrorCode::InvalidInput)
        );

        let compare_single = LogAndMetricsInput {
            exp_id: exp_a.clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(vec![exp_a.clone()]),
            external_runs: None,
        };
        assert_eq!(
            compare_single.validate().err().map(|e| e.code()),
            Some(ErrorCode::InvalidInput)
        );

        let mut nine_peers = Vec::new();
        for idx in 0..8usize {
            nine_peers.push(ExperimentId::new(format!("exp_cmp_peer_{idx}"))?);
        }
        let compare_too_many = LogAndMetricsInput {
            exp_id: exp_a.clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(nine_peers),
            external_runs: None,
        };
        assert_eq!(
            compare_too_many.validate().err().map(|e| e.code()),
            Some(ErrorCode::InvalidInput)
        );

        let compare_too_many_ext = LogAndMetricsInput {
            exp_id: exp_a.clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(vec![exp_b.clone()]),
            external_runs: Some(vec![
                "r1".to_owned(),
                "r2".to_owned(),
                "r3".to_owned(),
                "r4".to_owned(),
                "r5".to_owned(),
            ]),
        };
        assert_eq!(
            compare_too_many_ext.validate().err().map(|e| e.code()),
            Some(ErrorCode::InvalidInput)
        );

        let compare_traversal = LogAndMetricsInput {
            exp_id: exp_a.clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(vec![exp_b.clone()]),
            external_runs: Some(vec!["../escape".to_owned()]),
        };
        assert_eq!(
            compare_traversal.validate().err().map(|e| e.code()),
            Some(ErrorCode::PathTraversalDenied)
        );

        let compare_valid = LogAndMetricsInput {
            exp_id: exp_a,
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(vec![exp_b]),
            external_runs: Some(vec!["runs/wandb_01".to_owned()]),
        };
        compare_valid.validate()?;
        Ok(())
    }

    #[test]
    fn log_and_metrics_compare_shrink_follows_deterministic_priority_and_preserves_artifact_ref()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::CompareArtifactSummary;
        use crate::envelope::EnvelopeShrinkable;
        use crate::log::CompressionStats;
        use crate::tools::{LogAndMetricsData, LogQueryMode};

        let exp_a = ExperimentId::new("exp_pri_a")?;
        let exp_b = ExperimentId::new("exp_pri_b")?;
        let artifact_ref = ArtifactRef::new(".siftrun/compare/0123456789abcdef.json")?;
        let mut diff_vals = BTreeMap::new();
        diff_vals.insert(exp_a.clone(), Some("1e-3".to_owned()));
        diff_vals.insert(exp_b.clone(), Some("3e-4".to_owned()));

        let mut data = LogAndMetricsData {
            exp_id: exp_a.clone(),
            mode: LogQueryMode::Compare,
            compression: CompressionStats::from_totals(0, 0, false),
            log_lines: Vec::new(),
            metrics: Vec::new(),
            anomalies_detected: 0,
            artifact_ref: Some(artifact_ref.clone()),
            artifacts: Vec::new(),
            compare: Some(CompareData {
                baseline_exp_id: exp_a.clone(),
                compared_exp_ids: vec![exp_a.clone(), exp_b.clone()],
                rows: vec![CompareRow {
                    metric_name: "loss".to_owned(),
                    unit: None,
                    baseline_value: Some(0.5),
                    values: Vec::new(),
                }],
                hyperparam_diff: vec![HyperparamDiff {
                    key: "lr".to_owned(),
                    values: diff_vals,
                }],
                lineage: vec![LineageView::from(sample_lineage("exp_pri_a")?)],
                artifact_summary: vec![CompareArtifactSummary {
                    exp_id: exp_a,
                    total_count: 1,
                    total_bytes: 128,
                    top_paths: vec!["model.pt".to_owned()],
                }],
                external_runs: vec![ExternalRunSummary {
                    path: "ext/tb".to_owned(),
                    format: "tfevents".to_owned(),
                    status: "ok".to_owned(),
                    metrics: Vec::new(),
                    hyperparams: BTreeMap::new(),
                    skipped_records: 0,
                    degraded_note: None,
                }],
                artifact_ref: Some(artifact_ref.clone()),
            }),
            guard_verdict: None,
        };

        let s1 = data.shrink_step().ok_or("step 1 external_runs")?;
        assert_eq!(s1.artifact_ref, Some(artifact_ref.clone()));
        assert!(
            data.compare
                .as_ref()
                .is_some_and(|c| c.external_runs.is_empty())
        );

        let s2 = data.shrink_step().ok_or("step 2 artifact_summary")?;
        assert_eq!(s2.artifact_ref, Some(artifact_ref.clone()));
        assert!(
            data.compare
                .as_ref()
                .is_some_and(|c| c.artifact_summary.is_empty())
        );

        let s3 = data.shrink_step().ok_or("step 3 lineage hyperparams")?;
        assert_eq!(s3.artifact_ref, Some(artifact_ref.clone()));
        assert!(
            data.compare
                .as_ref()
                .is_some_and(|c| c.lineage[0].hyperparams.is_empty())
        );

        let s4 = data.shrink_step().ok_or("step 4 rows")?;
        assert_eq!(s4.artifact_ref, Some(artifact_ref.clone()));
        assert!(data.compare.as_ref().is_some_and(|c| c.rows.is_empty()));

        let s5 = data.shrink_step().ok_or("step 5 hyperparam_diff")?;
        assert_eq!(s5.artifact_ref, Some(artifact_ref.clone()));
        assert!(
            data.compare
                .as_ref()
                .is_some_and(|c| c.hyperparam_diff.is_empty())
        );

        let s6 = data.shrink_step().ok_or("step 6 lineage")?;
        assert_eq!(s6.artifact_ref, Some(artifact_ref.clone()));
        assert!(data.compare.as_ref().is_some_and(|c| c.lineage.is_empty()));

        let s7 = data.shrink_step().ok_or("step 7 drop compare")?;
        assert_eq!(s7.artifact_ref, Some(artifact_ref.clone()));
        assert!(data.compare.is_none());
        assert_eq!(data.artifact_ref, Some(artifact_ref));

        assert!(data.shrink_step().is_none());
        Ok(())
    }
}
