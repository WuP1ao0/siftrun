use std::collections::BTreeMap;

use crate::artifacts::{ArtifactEntry, ReproBookmark};
use crate::audit::AuditSummary;
use crate::constants::SQLITE_SCHEMA_VERSION;
use crate::error::CoreError;
use crate::exec::{ExecTargetSpec, LogStream};
use crate::gpu::GpuPolicy;
use crate::guard::EarlyStopGuard;
use crate::ids::{ArtifactRef, ExperimentId, WorkspaceId};
use crate::lineage::RunLineage;
use crate::log::{CompressionStats, ExtractedMetric, MetricSpecialValue};
use crate::status::{ExperimentStatus, StatusCounts};

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WorkspaceRecord {
    pub workspace_id: WorkspaceId,
    pub root_path: String,
    pub config_version: u32,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct NewExperiment {
    pub exp_id: ExperimentId,
    pub workspace_id: WorkspaceId,
    pub name: String,
    pub idempotency_key: Option<String>,
    pub command: Vec<String>,
    pub cwd_rel: String,
    pub env: BTreeMap<String, String>,
    pub target: ExecTargetSpec,
    pub timeout_secs: u64,
    pub attempt_number: u32,
    pub parent_exp_id: Option<ExperimentId>,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExperimentRecord {
    pub exp_id: ExperimentId,
    pub workspace_id: WorkspaceId,
    pub name: String,
    pub idempotency_key: Option<String>,
    pub command: Vec<String>,
    pub cwd_rel: String,
    pub env: BTreeMap<String, String>,
    pub target: ExecTargetSpec,
    pub timeout_secs: u64,
    pub status: ExperimentStatus,
    pub exit_code: Option<i32>,
    pub os_pid: Option<u32>,
    pub attempt_number: u32,
    pub parent_exp_id: Option<ExperimentId>,
    pub recovery_count: u32,
    pub created_at_ms: i64,
    pub started_at_ms: Option<i64>,
    pub finished_at_ms: Option<i64>,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExperimentBrief {
    pub exp_id: ExperimentId,
    pub name: String,
    pub status: ExperimentStatus,
    pub exit_code: Option<i32>,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StatusTransition {
    pub exp_id: ExperimentId,
    pub expected_from: ExperimentStatus,
    pub to_status: ExperimentStatus,
    pub reason: String,
    pub exit_code: Option<i32>,
    pub os_pid: Option<u32>,
    pub now_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExperimentEventRecord {
    pub event_id: i64,
    pub exp_id: ExperimentId,
    pub seq: u64,
    pub from_status: Option<ExperimentStatus>,
    pub to_status: ExperimentStatus,
    pub reason: String,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct NewLogChunk {
    pub exp_id: ExperimentId,
    pub stream: LogStream,
    pub seq: u64,
    pub raw_bytes: usize,
    pub compacted_bytes: usize,
    pub raw_line_count: usize,
    pub compacted_line_count: usize,
    pub has_fatal_trace: bool,
    pub content_text: String,
    pub artifact_ref: Option<ArtifactRef>,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LogChunkRecord {
    pub chunk_id: i64,
    pub exp_id: ExperimentId,
    pub stream: LogStream,
    pub seq: u64,
    pub raw_bytes: usize,
    pub compacted_bytes: usize,
    pub raw_line_count: usize,
    pub compacted_line_count: usize,
    pub has_fatal_trace: bool,
    pub content_text: String,
    pub artifact_ref: Option<ArtifactRef>,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MetricRecord {
    pub metric_id: i64,
    pub exp_id: ExperimentId,
    pub name: String,
    pub step: Option<i64>,
    pub epoch: Option<i64>,
    pub value_f64: Option<f64>,
    pub special_value: Option<MetricSpecialValue>,
    pub unit: Option<String>,
    pub is_anomaly: bool,
    pub source_seq: u64,
    pub recorded_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MetricQuery {
    pub exp_id: ExperimentId,
    pub names: Option<Vec<String>>,
    pub limit: u32,
}

pub trait ExperimentStore: Send + Sync {
    fn schema_version(&self) -> Result<u32, CoreError> {
        Ok(SQLITE_SCHEMA_VERSION)
    }

    fn ensure_workspace(&self, record: &WorkspaceRecord) -> Result<(), CoreError>;

    fn create_experiment(&self, exp: &NewExperiment) -> Result<ExperimentRecord, CoreError>;

    fn find_by_idempotency_key(
        &self,
        workspace_id: &WorkspaceId,
        key: &str,
    ) -> Result<Option<ExperimentRecord>, CoreError>;

    fn get_experiment(&self, exp_id: &ExperimentId) -> Result<Option<ExperimentRecord>, CoreError>;

    fn list_experiments(
        &self,
        workspace_id: &WorkspaceId,
        limit: u32,
    ) -> Result<Vec<ExperimentBrief>, CoreError>;

    fn transition_status(
        &self,
        transition: &StatusTransition,
    ) -> Result<ExperimentRecord, CoreError>;

    fn set_experiment_pid(
        &self,
        exp_id: &ExperimentId,
        os_pid: u32,
        now_ms: i64,
    ) -> Result<(), CoreError>;

    fn list_experiment_events(
        &self,
        exp_id: &ExperimentId,
    ) -> Result<Vec<ExperimentEventRecord>, CoreError>;

    fn append_log_chunk(&self, chunk: &NewLogChunk) -> Result<LogChunkRecord, CoreError>;

    fn search_logs_fts(
        &self,
        exp_id: &ExperimentId,
        query: &str,
        stream: Option<LogStream>,
        after_seq: Option<u64>,
        limit: u32,
    ) -> Result<Vec<LogChunkRecord>, CoreError>;

    fn list_log_chunks(
        &self,
        exp_id: &ExperimentId,
        stream: Option<LogStream>,
        after_seq: Option<u64>,
        limit: u32,
        tail: bool,
    ) -> Result<Vec<LogChunkRecord>, CoreError>;

    fn log_compression_stats(&self, exp_id: &ExperimentId) -> Result<CompressionStats, CoreError>;

    fn record_metrics(
        &self,
        exp_id: &ExperimentId,
        source_seq: u64,
        recorded_at_ms: i64,
        metrics: &[ExtractedMetric],
    ) -> Result<(), CoreError>;

    fn query_metrics(&self, query: &MetricQuery) -> Result<Vec<MetricRecord>, CoreError>;

    fn record_audit(
        &self,
        exp_id: &ExperimentId,
        summary: &AuditSummary,
        created_at_ms: i64,
    ) -> Result<(), CoreError>;

    fn get_latest_audit(&self, exp_id: &ExperimentId) -> Result<Option<AuditSummary>, CoreError>;

    fn mark_stale_running_as_orphaned(
        &self,
        workspace_id: &WorkspaceId,
        exp_id: Option<&ExperimentId>,
        reason: &str,
        now_ms: i64,
    ) -> Result<Vec<ExperimentId>, CoreError>;

    fn workspace_counts(&self, workspace_id: &WorkspaceId) -> Result<StatusCounts, CoreError>;

    fn record_run_artifacts(
        &self,
        _exp_id: &ExperimentId,
        _entries: &[ArtifactEntry],
        _now_ms: i64,
    ) -> Result<(), CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn list_run_artifacts(
        &self,
        _exp_id: &ExperimentId,
        _limit: u32,
    ) -> Result<Vec<ArtifactEntry>, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn search_run_artifacts_fts(
        &self,
        _workspace_id: &WorkspaceId,
        _query: &str,
        _limit: u32,
    ) -> Result<Vec<ArtifactEntry>, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn upsert_repro_bookmark(&self, _bookmark: &ReproBookmark) -> Result<i64, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn list_repro_bookmarks(
        &self,
        _workspace_id: &WorkspaceId,
        _limit: u32,
    ) -> Result<Vec<ReproBookmark>, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn record_run_lineage(&self, _lineage: &RunLineage) -> Result<(), CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn get_run_lineage(&self, _exp_id: &ExperimentId) -> Result<Option<RunLineage>, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn list_queued_experiments(
        &self,
        _workspace_id: &WorkspaceId,
        _limit: u32,
    ) -> Result<Vec<ExperimentRecord>, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn set_experiment_gpu_policy(
        &self,
        _exp_id: &ExperimentId,
        _policy: Option<&GpuPolicy>,
    ) -> Result<(), CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn get_experiment_gpu_policy(
        &self,
        _exp_id: &ExperimentId,
    ) -> Result<Option<GpuPolicy>, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn set_experiment_guard(
        &self,
        _exp_id: &ExperimentId,
        _guard: Option<&EarlyStopGuard>,
    ) -> Result<(), CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn get_experiment_guard(
        &self,
        _exp_id: &ExperimentId,
    ) -> Result<Option<EarlyStopGuard>, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }
}
