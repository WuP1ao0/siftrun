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
use crate::paper::{
    AssetCacheRecord, PaperChunkKind, PaperChunkRecord, PaperClaimRecord, PaperClaimStatus,
    PaperDocRecord,
};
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

    fn upsert_asset_cache(&self, _record: &AssetCacheRecord) -> Result<(), CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn get_asset_cache(&self, _asset_id: &str) -> Result<Option<AssetCacheRecord>, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn replace_paper_doc_and_contents(
        &self,
        _doc: &PaperDocRecord,
        _chunks: &[PaperChunkRecord],
        _claims: &[PaperClaimRecord],
    ) -> Result<(), CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn get_paper_doc(
        &self,
        _workspace_id: &WorkspaceId,
        _doc_id: &str,
    ) -> Result<Option<PaperDocRecord>, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn list_paper_docs(
        &self,
        _workspace_id: &WorkspaceId,
    ) -> Result<Vec<PaperDocRecord>, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn list_paper_chunks(
        &self,
        _doc_id: &str,
        _kind: Option<PaperChunkKind>,
        _limit: usize,
    ) -> Result<Vec<PaperChunkRecord>, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn search_paper_chunks_fts(
        &self,
        _doc_id: &str,
        _query: &str,
        _limit: usize,
    ) -> Result<Vec<PaperChunkRecord>, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn list_paper_claims(
        &self,
        _doc_id: &str,
        _limit: usize,
    ) -> Result<Vec<PaperClaimRecord>, CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }

    fn update_paper_claim_status(
        &self,
        _claim_id: &str,
        _status: PaperClaimStatus,
    ) -> Result<(), CoreError> {
        Err(CoreError::StorageFailure("unsupported".to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ExperimentBrief, ExperimentEventRecord, ExperimentRecord, ExperimentStore, LogChunkRecord,
        MetricQuery, MetricRecord, NewExperiment, NewLogChunk, StatusTransition, WorkspaceRecord,
    };
    use crate::audit::AuditSummary;
    use crate::error::CoreError;
    use crate::exec::LogStream;
    use crate::guard::GuardGoal;
    use crate::hash::sha256_hex;
    use crate::ids::{ExperimentId, WorkspaceId};
    use crate::log::{CompressionStats, ExtractedMetric};
    use crate::paper::{
        AssetCacheRecord, PaperChunkKind, PaperChunkRecord, PaperClaimRecord, PaperClaimStatus,
        PaperDocRecord, PaperSourceKind,
    };
    use crate::status::StatusCounts;

    struct MinimalStoreStub;

    impl ExperimentStore for MinimalStoreStub {
        fn ensure_workspace(&self, _record: &WorkspaceRecord) -> Result<(), CoreError> {
            Ok(())
        }

        fn create_experiment(&self, _exp: &NewExperiment) -> Result<ExperimentRecord, CoreError> {
            Err(CoreError::StorageFailure("stub".to_owned()))
        }

        fn find_by_idempotency_key(
            &self,
            _workspace_id: &WorkspaceId,
            _key: &str,
        ) -> Result<Option<ExperimentRecord>, CoreError> {
            Ok(None)
        }

        fn get_experiment(
            &self,
            _exp_id: &ExperimentId,
        ) -> Result<Option<ExperimentRecord>, CoreError> {
            Ok(None)
        }

        fn list_experiments(
            &self,
            _workspace_id: &WorkspaceId,
            _limit: u32,
        ) -> Result<Vec<ExperimentBrief>, CoreError> {
            Ok(Vec::new())
        }

        fn transition_status(
            &self,
            _transition: &StatusTransition,
        ) -> Result<ExperimentRecord, CoreError> {
            Err(CoreError::StorageFailure("stub".to_owned()))
        }

        fn set_experiment_pid(
            &self,
            _exp_id: &ExperimentId,
            _os_pid: u32,
            _now_ms: i64,
        ) -> Result<(), CoreError> {
            Ok(())
        }

        fn list_experiment_events(
            &self,
            _exp_id: &ExperimentId,
        ) -> Result<Vec<ExperimentEventRecord>, CoreError> {
            Ok(Vec::new())
        }

        fn append_log_chunk(&self, _chunk: &NewLogChunk) -> Result<LogChunkRecord, CoreError> {
            Err(CoreError::StorageFailure("stub".to_owned()))
        }

        fn search_logs_fts(
            &self,
            _exp_id: &ExperimentId,
            _query: &str,
            _stream: Option<LogStream>,
            _after_seq: Option<u64>,
            _limit: u32,
        ) -> Result<Vec<LogChunkRecord>, CoreError> {
            Ok(Vec::new())
        }

        fn list_log_chunks(
            &self,
            _exp_id: &ExperimentId,
            _stream: Option<LogStream>,
            _after_seq: Option<u64>,
            _limit: u32,
            _tail: bool,
        ) -> Result<Vec<LogChunkRecord>, CoreError> {
            Ok(Vec::new())
        }

        fn log_compression_stats(
            &self,
            _exp_id: &ExperimentId,
        ) -> Result<CompressionStats, CoreError> {
            Ok(CompressionStats::from_totals(0, 0, false))
        }

        fn record_metrics(
            &self,
            _exp_id: &ExperimentId,
            _source_seq: u64,
            _recorded_at_ms: i64,
            _metrics: &[ExtractedMetric],
        ) -> Result<(), CoreError> {
            Ok(())
        }

        fn query_metrics(&self, _query: &MetricQuery) -> Result<Vec<MetricRecord>, CoreError> {
            Ok(Vec::new())
        }

        fn record_audit(
            &self,
            _exp_id: &ExperimentId,
            _summary: &AuditSummary,
            _created_at_ms: i64,
        ) -> Result<(), CoreError> {
            Ok(())
        }

        fn get_latest_audit(
            &self,
            _exp_id: &ExperimentId,
        ) -> Result<Option<AuditSummary>, CoreError> {
            Ok(None)
        }

        fn mark_stale_running_as_orphaned(
            &self,
            _workspace_id: &WorkspaceId,
            _exp_id: Option<&ExperimentId>,
            _reason: &str,
            _now_ms: i64,
        ) -> Result<Vec<ExperimentId>, CoreError> {
            Ok(Vec::new())
        }

        fn workspace_counts(&self, _workspace_id: &WorkspaceId) -> Result<StatusCounts, CoreError> {
            Ok(StatusCounts::default())
        }
    }

    #[test]
    fn phase_c_default_store_methods_return_unsupported_storage_failure()
    -> Result<(), Box<dyn std::error::Error>> {
        let store = MinimalStoreStub;
        let ws_id = WorkspaceId::new("ws_phase_c")?;
        let asset = AssetCacheRecord {
            asset_id: "asset_1".to_owned(),
            source_url: "https://example.com/file.bin".to_owned(),
            sha256: sha256_hex(b"asset"),
            size_bytes: 5,
            cache_path: ".siftrun/cache/asset_1".to_owned(),
            created_at_ms: 1,
            last_used_at_ms: 2,
        };
        let doc = PaperDocRecord {
            doc_id: "paper_1".to_owned(),
            workspace_id: ws_id.clone(),
            source_kind: PaperSourceKind::LocalTex,
            source_ref: "papers/main.tex".to_owned(),
            title: Some("Title".to_owned()),
            source_sha256: sha256_hex(b"doc"),
            chunk_count: 1,
            claim_count: 1,
            imported_at_ms: 10,
        };
        let chunks = vec![PaperChunkRecord {
            chunk_id: "c1".to_owned(),
            doc_id: "paper_1".to_owned(),
            kind: PaperChunkKind::Section,
            ordinal: 0,
            label: None,
            title: "Intro".to_owned(),
            content: "Body".to_owned(),
            source_file: None,
            line_start: None,
        }];
        let claims = vec![PaperClaimRecord {
            claim_id: "cl1".to_owned(),
            doc_id: "paper_1".to_owned(),
            table_id: "t1".to_owned(),
            method_label: "Ours".to_owned(),
            metric_name: "acc".to_owned(),
            goal: GuardGoal::Max,
            expected_value: 0.9,
            tolerance: None,
            unit: None,
            dataset: None,
            status: PaperClaimStatus::Unverified,
        }];

        let expected_err = Some(CoreError::StorageFailure("unsupported".to_owned()));
        assert_eq!(store.upsert_asset_cache(&asset).err(), expected_err);
        assert_eq!(store.get_asset_cache("asset_1").err(), expected_err);
        assert_eq!(
            store
                .replace_paper_doc_and_contents(&doc, &chunks, &claims)
                .err(),
            expected_err
        );
        assert_eq!(store.get_paper_doc(&ws_id, "paper_1").err(), expected_err);
        assert_eq!(store.list_paper_docs(&ws_id).err(), expected_err);
        assert_eq!(
            store
                .list_paper_chunks("paper_1", Some(PaperChunkKind::Section), 10)
                .err(),
            expected_err
        );
        assert_eq!(
            store.search_paper_chunks_fts("paper_1", "intro", 10).err(),
            expected_err
        );
        assert_eq!(store.list_paper_claims("paper_1", 10).err(), expected_err);
        assert_eq!(
            store
                .update_paper_claim_status("cl1", PaperClaimStatus::Verified)
                .err(),
            expected_err
        );
        Ok(())
    }
}
