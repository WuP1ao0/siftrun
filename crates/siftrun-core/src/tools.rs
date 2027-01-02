use std::collections::{BTreeMap, HashSet};

use crate::artifacts::{ArtifactDelta, ArtifactEntry, CaptureArtifactsSpec};
use crate::audit::{AuditSummary, AuditorStatus};
use crate::brief::ReproBrief;
use crate::constants::MAX_WAIT_SECS;
use crate::envelope::{EnvelopeShrinkable, ShrinkOutcome, truncate_utf8_bytes};
use crate::error::CoreError;
use crate::exec::{ExecTargetSpec, LogStream};
use crate::gpu::{GpuInventory, GpuLeaseView, GpuPolicy, QueueSnapshot};
use crate::guard::{EarlyStopGuard, GuardVerdict};
use crate::ids::{ArtifactRef, ExperimentId, WorkspaceId, validate_relative_path};
use crate::lineage::{CompareData, MAX_COMPARE_EXPERIMENTS, MAX_EXTERNAL_RUNS_PER_COMPARE};
use crate::log::{CompressionStats, LogLineView, MetricPointView};
use crate::status::{ExperimentStatus, StatusCounts};
use crate::store::ExperimentBrief;

pub fn encode_seq_cursor(seq: u64) -> String {
    format!("seq:{seq}")
}

pub fn decode_seq_cursor(cursor: &str) -> Result<u64, CoreError> {
    let rest = cursor
        .strip_prefix("seq:")
        .ok_or_else(|| CoreError::InvalidInput(format!("invalid cursor format: {cursor}")))?;
    rest.parse::<u64>()
        .map_err(|_| CoreError::InvalidInput(format!("invalid cursor sequence: {cursor}")))
}

pub fn validate_wait_secs(wait_secs: Option<u64>) -> Result<u64, CoreError> {
    let secs = wait_secs.unwrap_or(0);
    if secs > MAX_WAIT_SECS {
        return Err(CoreError::InvalidInput(format!(
            "wait_secs {secs} must be within 0..={MAX_WAIT_SECS}"
        )));
    }
    Ok(secs)
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RuntimeEnvSnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub torch_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_available: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_vram_mb: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bf16_supported: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triton_available: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_error: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WorkspaceStatusInput {
    pub recent_limit: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_runtime_env: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_artifacts_tree: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_repro_brief: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_gpu_live: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WorkspaceStatusData {
    pub workspace_id: WorkspaceId,
    pub sqlite_schema_version: u32,
    pub config_version: u32,
    pub counts: StatusCounts,
    pub auditor: AuditorStatus,
    pub recent_experiments: Vec<ExperimentBrief>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_env: Option<RuntimeEnvSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifacts_tree: Option<Vec<ArtifactEntry>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repro_brief: Option<ReproBrief>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_live: Option<GpuInventory>,
}

impl EnvelopeShrinkable for WorkspaceStatusData {
    fn shrink_step(&mut self) -> Option<ShrinkOutcome> {
        if self.recent_experiments.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: None,
            });
        }
        if let Some(tree) = self.artifacts_tree.as_mut() {
            if tree.pop().is_some() {
                if tree.is_empty() {
                    self.artifacts_tree = None;
                }
                return Some(ShrinkOutcome {
                    omitted_delta: 1,
                    next_cursor: None,
                    artifact_ref: None,
                });
            }
            self.artifacts_tree = None;
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: None,
            });
        }
        if self.repro_brief.take().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: None,
            });
        }
        if self.gpu_live.take().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: None,
            });
        }
        if self.runtime_env.take().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: None,
            });
        }
        None
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExpSubmitInput {
    pub name: String,
    pub command: Vec<String>,
    pub cwd_rel: Option<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    pub target: ExecTargetSpec,
    pub timeout_secs: Option<u64>,
    pub run_audit: Option<bool>,
    pub idempotency_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wait_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_artifacts: Option<CaptureArtifactsSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guard: Option<EarlyStopGuard>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_policy: Option<GpuPolicy>,
}

impl ExpSubmitInput {
    pub fn validate(&self) -> Result<(), CoreError> {
        if let Some(spec) = &self.capture_artifacts {
            spec.validate()?;
        }
        if let Some(guard) = &self.guard {
            guard.validate()?;
        }
        if let Some(policy) = &self.gpu_policy {
            policy.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExpSubmitData {
    pub exp_id: ExperimentId,
    pub status: ExperimentStatus,
    pub deduplicated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audit_summary: Option<AuditSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<LogAndMetricsData>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_delta: Option<ArtifactDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guard_verdict: Option<GuardVerdict>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_position: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_lease: Option<GpuLeaseView>,
    pub next_hint: String,
}

impl EnvelopeShrinkable for ExpSubmitData {
    fn shrink_step(&mut self) -> Option<ShrinkOutcome> {
        if let Some(outcome) = shrink_inline_summary(&mut self.summary) {
            return Some(outcome);
        }
        if let Some(summary) = self.audit_summary.as_mut()
            && let Some(outcome) = shrink_audit_summary(summary)
        {
            return Some(outcome);
        }
        if let Some(outcome) = shrink_artifact_delta(&mut self.artifact_delta) {
            return Some(outcome);
        }
        if self.gpu_lease.take().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: None,
            });
        }
        if self.next_hint.len() > 80 {
            self.next_hint = truncate_utf8_bytes(&self.next_hint, 80);
            return Some(ShrinkOutcome {
                omitted_delta: 0,
                next_cursor: None,
                artifact_ref: None,
            });
        }
        if let Some(outcome) = shrink_guard_verdict(&mut self.guard_verdict, None) {
            return Some(outcome);
        }
        None
    }

    fn artifact_ref(&self) -> Option<ArtifactRef> {
        self.summary
            .as_ref()
            .and_then(|summary| summary.artifact_ref.clone())
            .or_else(|| {
                self.artifact_delta.as_ref().and_then(|delta| {
                    ArtifactRef::new(format!(
                        ".siftrun/snapshots/{}.post.tsv",
                        delta.exp_id.as_str()
                    ))
                    .ok()
                })
            })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlAction {
    Status,
    Cancel,
    Retry,
    RecoverOrphans,
    #[serde(rename = "queue")]
    Queue,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExpControlInput {
    pub action: ControlAction,
    pub exp_id: Option<ExperimentId>,
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wait_secs: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExpControlData {
    pub action: ControlAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exp_id: Option<ExperimentId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_status: Option<ExperimentStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_status: Option<ExperimentStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_exp_id: Option<ExperimentId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recovered_exp_ids: Vec<ExperimentId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audit_summary: Option<AuditSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<LogAndMetricsData>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_delta: Option<ArtifactDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guard_verdict: Option<GuardVerdict>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue: Option<QueueSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_lease: Option<GpuLeaseView>,
}

impl EnvelopeShrinkable for ExpControlData {
    fn shrink_step(&mut self) -> Option<ShrinkOutcome> {
        if let Some(outcome) = shrink_inline_summary(&mut self.summary) {
            return Some(outcome);
        }
        if let Some(outcome) = shrink_artifact_delta(&mut self.artifact_delta) {
            return Some(outcome);
        }
        if let Some(queue) = self.queue.as_mut() {
            if let Some(outcome) = queue.shrink_step() {
                return Some(outcome);
            }
            self.queue = None;
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: None,
            });
        }
        if self.recovered_exp_ids.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: None,
            });
        }
        if let Some(summary) = self.audit_summary.as_mut()
            && let Some(outcome) = shrink_audit_summary(summary)
        {
            return Some(outcome);
        }
        if self.gpu_lease.take().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: None,
            });
        }
        if let Some(outcome) = shrink_guard_verdict(&mut self.guard_verdict, None) {
            return Some(outcome);
        }
        None
    }

    fn artifact_ref(&self) -> Option<ArtifactRef> {
        self.summary
            .as_ref()
            .and_then(|summary| summary.artifact_ref.clone())
            .or_else(|| {
                self.artifact_delta.as_ref().and_then(|delta| {
                    ArtifactRef::new(format!(
                        ".siftrun/snapshots/{}.post.tsv",
                        delta.exp_id.as_str()
                    ))
                    .ok()
                })
            })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogQueryMode {
    Summary,
    Search,
    Tail,
    Metrics,
    Artifacts,
    Compare,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LogAndMetricsInput {
    pub exp_id: ExperimentId,
    pub mode: LogQueryMode,
    pub query: Option<String>,
    pub stream: Option<LogStream>,
    pub metric_names: Option<Vec<String>>,
    pub cursor: Option<String>,
    pub limit: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compare_exp_ids: Option<Vec<ExperimentId>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_runs: Option<Vec<String>>,
}

impl LogAndMetricsInput {
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.mode != LogQueryMode::Compare {
            if self
                .compare_exp_ids
                .as_ref()
                .is_some_and(|ids| !ids.is_empty())
            {
                return Err(CoreError::InvalidInput(
                    "compare_exp_ids is only valid when mode is compare".to_owned(),
                ));
            }
            if self
                .external_runs
                .as_ref()
                .is_some_and(|runs| !runs.is_empty())
            {
                return Err(CoreError::InvalidInput(
                    "external_runs is only valid when mode is compare".to_owned(),
                ));
            }
            return Ok(());
        }

        let mut distinct = HashSet::new();
        distinct.insert(self.exp_id.as_str());
        if let Some(extra_ids) = &self.compare_exp_ids {
            for exp_id in extra_ids {
                distinct.insert(exp_id.as_str());
            }
        }
        if distinct.len() < 2 {
            return Err(CoreError::InvalidInput(
                "compare mode requires at least 2 distinct experiment IDs".to_owned(),
            ));
        }
        if distinct.len() > MAX_COMPARE_EXPERIMENTS {
            return Err(CoreError::InvalidInput(format!(
                "compare mode supports at most {MAX_COMPARE_EXPERIMENTS} distinct experiment IDs, got {}",
                distinct.len()
            )));
        }

        if let Some(runs) = &self.external_runs {
            if runs.len() > MAX_EXTERNAL_RUNS_PER_COMPARE {
                return Err(CoreError::InvalidInput(format!(
                    "external_runs count {} exceeds limit {MAX_EXTERNAL_RUNS_PER_COMPARE}",
                    runs.len()
                )));
            }
            for raw_path in runs {
                if raw_path.trim().is_empty() {
                    return Err(CoreError::InvalidInput(
                        "external_runs path must not be empty".to_owned(),
                    ));
                }
                if raw_path.chars().any(char::is_control) {
                    return Err(CoreError::InvalidInput(
                        "external_runs path must not contain control characters".to_owned(),
                    ));
                }
                let _ = validate_relative_path(raw_path)?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LogAndMetricsData {
    pub exp_id: ExperimentId,
    pub mode: LogQueryMode,
    pub compression: CompressionStats,
    pub log_lines: Vec<LogLineView>,
    pub metrics: Vec<MetricPointView>,
    pub anomalies_detected: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_ref: Option<ArtifactRef>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<ArtifactEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compare: Option<CompareData>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guard_verdict: Option<GuardVerdict>,
}

impl EnvelopeShrinkable for LogAndMetricsData {
    fn shrink_step(&mut self) -> Option<ShrinkOutcome> {
        if let Some(compare) = self.compare.as_mut() {
            if let Some(mut outcome) = compare.shrink_step() {
                if outcome.artifact_ref.is_none() {
                    outcome.artifact_ref = self.artifact_ref.clone();
                }
                return Some(outcome);
            }
            let artifact_ref = self
                .artifact_ref
                .clone()
                .or_else(|| compare.artifact_ref.clone());
            self.compare = None;
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref,
            });
        }
        if let Some(removed) = self.log_lines.pop() {
            let cursor = self
                .log_lines
                .last()
                .map(|line| encode_seq_cursor(line.seq))
                .or_else(|| Some(encode_seq_cursor(removed.seq)));
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: cursor,
                artifact_ref: self.artifact_ref.clone(),
            });
        }
        if self.metrics.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: self.artifact_ref.clone(),
            });
        }
        if let Some(entry) = self
            .artifacts
            .iter_mut()
            .find(|entry| entry.text_excerpt.is_some())
        {
            entry.text_excerpt = None;
            return Some(ShrinkOutcome {
                omitted_delta: 0,
                next_cursor: None,
                artifact_ref: self.artifact_ref.clone(),
            });
        }
        if self.artifacts.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: self.artifact_ref.clone(),
            });
        }
        if let Some(outcome) =
            shrink_guard_verdict(&mut self.guard_verdict, self.artifact_ref.clone())
        {
            return Some(outcome);
        }
        None
    }

    fn artifact_ref(&self) -> Option<ArtifactRef> {
        self.artifact_ref.clone().or_else(|| {
            self.compare
                .as_ref()
                .and_then(|compare| compare.artifact_ref.clone())
        })
    }
}

fn shrink_inline_summary(summary: &mut Option<LogAndMetricsData>) -> Option<ShrinkOutcome> {
    if let Some(inner) = summary.as_mut() {
        if let Some(outcome) = inner.shrink_step() {
            return Some(outcome);
        }
        let artifact_ref = inner.artifact_ref.clone();
        *summary = None;
        return Some(ShrinkOutcome {
            omitted_delta: 1,
            next_cursor: None,
            artifact_ref,
        });
    }
    None
}

fn shrink_artifact_delta(delta: &mut Option<ArtifactDelta>) -> Option<ShrinkOutcome> {
    if let Some(inner) = delta.as_mut() {
        let artifact_ref = ArtifactRef::new(format!(
            ".siftrun/snapshots/{}.post.tsv",
            inner.exp_id.as_str()
        ))
        .ok();
        if inner.entries.pop().is_some() {
            inner.omitted_entries = inner.omitted_entries.saturating_add(1);
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref,
            });
        }
        *delta = None;
        return Some(ShrinkOutcome {
            omitted_delta: 1,
            next_cursor: None,
            artifact_ref,
        });
    }
    None
}

fn shrink_audit_summary(summary: &mut AuditSummary) -> Option<ShrinkOutcome> {
    if summary.findings.pop().is_some() {
        return Some(ShrinkOutcome {
            omitted_delta: 1,
            next_cursor: None,
            artifact_ref: None,
        });
    }
    if let Some(reason) = summary.degraded_reason.as_mut()
        && reason.len() > 120
    {
        *reason = truncate_utf8_bytes(reason, 120);
        return Some(ShrinkOutcome {
            omitted_delta: 0,
            next_cursor: None,
            artifact_ref: None,
        });
    }
    None
}

fn shrink_guard_verdict(
    verdict: &mut Option<GuardVerdict>,
    artifact_ref: Option<ArtifactRef>,
) -> Option<ShrinkOutcome> {
    if let Some(inner) = verdict.as_mut()
        && inner.message.len() > 120
    {
        inner.message = truncate_utf8_bytes(&inner.message, 120);
        return Some(ShrinkOutcome {
            omitted_delta: 0,
            next_cursor: None,
            artifact_ref,
        });
    }
    if verdict.take().is_some() {
        return Some(ShrinkOutcome {
            omitted_delta: 1,
            next_cursor: None,
            artifact_ref,
        });
    }
    None
}
