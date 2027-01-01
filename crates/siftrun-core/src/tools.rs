use std::collections::BTreeMap;

use crate::audit::{AuditSummary, AuditorStatus};
use crate::constants::MAX_WAIT_SECS;
use crate::envelope::{EnvelopeShrinkable, ShrinkOutcome, truncate_utf8_bytes};
use crate::error::CoreError;
use crate::exec::{ExecTargetSpec, LogStream};
use crate::ids::{ArtifactRef, ExperimentId, WorkspaceId};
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
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WorkspaceStatusData {
    pub workspace_id: WorkspaceId,
    pub sqlite_schema_version: u32,
    pub config_version: u32,
    pub counts: StatusCounts,
    pub auditor: AuditorStatus,
    pub recent_experiments: Vec<ExperimentBrief>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_env: Option<RuntimeEnvSnapshot>,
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

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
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
        if self.next_hint.len() > 80 {
            self.next_hint = truncate_utf8_bytes(&self.next_hint, 80);
            return Some(ShrinkOutcome {
                omitted_delta: 0,
                next_cursor: None,
                artifact_ref: None,
            });
        }
        None
    }

    fn artifact_ref(&self) -> Option<ArtifactRef> {
        self.summary
            .as_ref()
            .and_then(|summary| summary.artifact_ref.clone())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlAction {
    Status,
    Cancel,
    Retry,
    RecoverOrphans,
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
}

impl EnvelopeShrinkable for ExpControlData {
    fn shrink_step(&mut self) -> Option<ShrinkOutcome> {
        if let Some(outcome) = shrink_inline_summary(&mut self.summary) {
            return Some(outcome);
        }
        if self.recovered_exp_ids.pop().is_some() {
            return Some(ShrinkOutcome {
                omitted_delta: 1,
                next_cursor: None,
                artifact_ref: None,
            });
        }
        if let Some(summary) = self.audit_summary.as_mut() {
            return shrink_audit_summary(summary);
        }
        None
    }

    fn artifact_ref(&self) -> Option<ArtifactRef> {
        self.summary
            .as_ref()
            .and_then(|summary| summary.artifact_ref.clone())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogQueryMode {
    Summary,
    Search,
    Tail,
    Metrics,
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
}

impl EnvelopeShrinkable for LogAndMetricsData {
    fn shrink_step(&mut self) -> Option<ShrinkOutcome> {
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
        None
    }

    fn artifact_ref(&self) -> Option<ArtifactRef> {
        self.artifact_ref.clone()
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
