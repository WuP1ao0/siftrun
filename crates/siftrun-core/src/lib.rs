pub mod artifacts;
pub mod audit;
pub mod brief;
pub mod clock;
pub mod config;
pub mod constants;
pub mod envelope;
pub mod error;
pub mod exec;
pub mod gpu;
pub mod guard;
pub mod hash;
pub mod ids;
pub mod lineage;
pub mod log;
pub mod paper;
pub mod status;
pub mod store;
pub mod tools;

pub use artifacts::{
    ArtifactChangeKind, ArtifactDelta, ArtifactEntry, CaptureArtifactsSpec, ReproBookmark,
    ReproBookmarkKind,
};
pub use audit::{
    AuditFinding, AuditMode, AuditRequest, AuditSeverity, AuditSummary, AuditVerdict,
    AuditorStatus, PaperAuditor,
};
pub use brief::{
    BriefArtifact, BriefClaim, BriefFailure, BriefRun, ReproBrief, shrink_repro_brief_to_budget,
};
pub use clock::{Clock, SystemClock};
pub use config::{SlurmProfileConfig, SshProfileConfig, WorkspaceConfig};
pub use constants::{
    AUDIT_SUMMARY_SCHEMA_VERSION, CONFIG_SCHEMA_VERSION, DEFAULT_BOOTSTRAP_TIMEOUT_SECS,
    DEFAULT_LOG_LIMIT, DEFAULT_PREFETCH_TIMEOUT_SECS, DEFAULT_RECENT_LIMIT, DEFAULT_TIMEOUT_SECS,
    ENVELOPE_VERSION, GPU_LEASE_TTL_MS, MAX_ARTIFACT_DELTA_ENTRIES, MAX_ARTIFACT_EXCERPT_BYTES,
    MAX_ARTIFACT_REF_LEN, MAX_ASSET_COPY_BYTES, MAX_AUDIT_FINDINGS_INLINE, MAX_CONTAINER_MOUNTS,
    MAX_ENV_ENTRIES, MAX_ENV_ENTRY_BYTES, MAX_ENVELOPE_BYTES, MAX_ENVELOPE_FALLBACK_BYTES,
    MAX_EXTERNAL_RUN_BYTES, MAX_GIT_OUTPUT_BYTES, MAX_GPU_PROBE_BYTES, MAX_HYPERPARAM_VALUE_BYTES,
    MAX_HYPERPARAMS_COUNT, MAX_ID_LEN, MAX_INSTALL_STDOUT_BYTES, MAX_LOG_LIMIT, MAX_NAME_LEN,
    MAX_PAPER_ARCHIVE_BYTES, MAX_PAPER_CHUNK_EXCERPT_BYTES, MAX_PAPER_CLAIMS_PER_DOC,
    MAX_PAPER_INPUT_DEPTH, MAX_PAPER_SECTION_BYTES, MAX_REASON_LEN, MAX_RECENT_LIMIT,
    MAX_REPRO_BRIEF_BYTES, MAX_SLURM_EXTRA_ARGS, MAX_SNAPSHOT_FILE_BYTES, MAX_TIMEOUT_SECS,
    MAX_WAIT_SECS, MAX_WORKSPACE_WALK_DEPTH, MAX_WORKSPACE_WALK_ENTRIES, SAFE_RPC_WAIT_SECS,
    SQLITE_SCHEMA_VERSION,
};
pub use envelope::{
    BoundedJson, EnvelopeShrinkable, EnvelopeStatus, ResponseEnvelope, ShrinkOutcome,
    TruncationMeta, truncate_utf8_bytes,
};
pub use error::{CoreError, ErrorCode, StructuredError};
pub use exec::{
    CancelFuture, CancelToken, CommandExecutor, ContainerRuntime, ExecOutcome, ExecRequest,
    ExecTargetKind, ExecTargetSpec, ExecTermination, LogStream, LogStreamSink,
};
pub use gpu::{
    GpuDevice, GpuInventory, GpuLeaseView, GpuPolicy, GpuProbe, QueueSnapshot, QueuedRunView,
};
pub use guard::{
    DEFAULT_GUARD_NAN_PATIENCE, DEFAULT_GUARD_PATIENCE_STEPS, DEFAULT_GUARD_PLATEAU_EPSILON,
    EarlyStopGuard, GUARD_PLATEAU_MIN_WARMUP_STEPS, GuardDecision, GuardGoal, GuardState,
    GuardTrigger, GuardVerdict, evaluate_guard, is_reserved_guard_reason,
};
pub use hash::{
    Sha256, canonical_command_fingerprint, canonical_env_fingerprint, crc32c, extract_hyperparams,
    masked_crc32c, sha256_hex,
};
pub use ids::{
    ArtifactRef, ExperimentId, RequestId, WorkspaceId, validate_env_map, validate_experiment_name,
    validate_relative_path, validate_timeout_secs,
};
pub use lineage::{
    CompareArtifactSummary, CompareData, CompareRow, CompareRunValue, ExternalRunMetric,
    ExternalRunReader, ExternalRunSummary, HyperparamDiff, LineageView, MAX_COMPARE_EXPERIMENTS,
    MAX_EXTERNAL_RUNS_PER_COMPARE, RunLineage,
};
pub use log::{
    CompressionStats, ExtractedMetric, LogLineView, LogProcessor, MetricPointView,
    MetricSpecialValue, ProcessedLogChunk,
};
pub use paper::{
    AssetCacheRecord, AssetMapping, AssetMappingMode, ClaimVerdict, EnvBootstrapAction,
    EnvBootstrapResult, EnvManagerKind, EnvMode, InstallPlan, PaperChunkKind, PaperChunkRecord,
    PaperClaimRecord, PaperClaimStatus, PaperDocRecord, PaperSearchHit, PaperSectionView,
    PaperSourceKind, PaperSpecData, PaperSpecInput, PaperSpecMode, PaperTableView,
    validate_arxiv_id, validate_asset_url,
};
pub use status::{ExperimentStatus, StatusCounts};
pub use store::{
    ExperimentBrief, ExperimentEventRecord, ExperimentRecord, ExperimentStore, LogChunkRecord,
    MetricQuery, MetricRecord, NewExperiment, NewLogChunk, StatusTransition, WorkspaceRecord,
};
pub use tools::{
    ControlAction, ExpControlData, ExpControlInput, ExpSubmitData, ExpSubmitInput,
    LogAndMetricsData, LogAndMetricsInput, LogQueryMode, RuntimeEnvSnapshot, WorkspaceStatusData,
    WorkspaceStatusInput, decode_seq_cursor, encode_seq_cursor, validate_wait_secs,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::error::Error;
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll, Waker};

    use super::*;

    #[derive(Debug, Clone, serde::Serialize)]
    struct UnshrinkableOversizedPayload {
        blob: String,
    }

    impl EnvelopeShrinkable for UnshrinkableOversizedPayload {
        fn shrink_step(&mut self) -> Option<ShrinkOutcome> {
            None
        }

        fn artifact_ref(&self) -> Option<ArtifactRef> {
            ArtifactRef::new("artifacts/huge.log").ok()
        }
    }

    #[test]
    fn envelope_never_exceeds_4096_bytes_under_oversized_payload() -> Result<(), Box<dyn Error>> {
        let exp_id = ExperimentId::new("exp_001")?;
        let req_id = RequestId::new("req_001")?;
        let artifact = ArtifactRef::new("artifacts/exp_001.raw.log")?;
        let mut lines = Vec::new();
        for i in 0..120u64 {
            lines.push(LogLineView {
                seq: i + 1,
                stream: LogStream::Stdout,
                text: format!("step={i} payload={}", "x".repeat(80)),
            });
        }
        let data = LogAndMetricsData {
            exp_id,
            mode: LogQueryMode::Tail,
            compression: CompressionStats::from_totals(100_000, 12_000, false),
            log_lines: lines,
            metrics: Vec::new(),
            anomalies_detected: 0,
            artifact_ref: Some(artifact.clone()),
            artifacts: Vec::new(),
            compare: None,
            guard_verdict: None,
        };

        let bounded = ResponseEnvelope::ok("log_and_metrics", req_id, data).into_bounded_json();
        assert!(bounded.len() <= MAX_ENVELOPE_BYTES);

        let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(parsed.envelope_version, ENVELOPE_VERSION);
        assert_eq!(parsed.status, EnvelopeStatus::Ok);
        assert!(parsed.truncated);
        let meta = parsed
            .truncation_meta
            .ok_or("expected truncation_meta when shrinking oversized log payload")?;
        assert!(meta.total_bytes > MAX_ENVELOPE_BYTES);
        assert!(meta.omitted_items > 0);
        assert!(meta.next_cursor.is_some());
        assert_eq!(meta.artifact_ref, Some(artifact));
        Ok(())
    }

    #[test]
    fn envelope_overflow_fallback_is_valid_json_and_under_512_bytes() -> Result<(), Box<dyn Error>>
    {
        let req_id = RequestId::new("req_overflow_001")?;
        let payload = UnshrinkableOversizedPayload {
            blob: "A".repeat(16_384),
        };

        let bounded = ResponseEnvelope::ok("log_and_metrics", req_id, payload).into_bounded_json();
        assert!(bounded.len() <= MAX_ENVELOPE_FALLBACK_BYTES);

        let parsed: ResponseEnvelope<serde_json::Value> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(parsed.envelope_version, ENVELOPE_VERSION);
        assert_eq!(parsed.status, EnvelopeStatus::Error);
        assert!(parsed.truncated);
        let err = parsed.error.ok_or("expected structured overflow error")?;
        assert_eq!(err.code, ErrorCode::EnvelopeOverflow);
        let meta = parsed.truncation_meta.ok_or("expected truncation meta")?;
        assert!(meta.total_bytes > MAX_ENVELOPE_BYTES);
        assert_eq!(
            meta.artifact_ref,
            Some(ArtifactRef::new("artifacts/huge.log")?)
        );
        Ok(())
    }

    #[test]
    fn experiment_status_fsm_accepts_valid_and_rejects_illegal_transitions() {
        use ExperimentStatus::*;

        assert!(Queued.can_transition_to(Running));
        assert!(Queued.can_transition_to(Cancelled));
        assert!(Queued.can_transition_to(Failed));
        assert!(!Queued.can_transition_to(Succeeded));
        assert!(!Queued.can_transition_to(Orphaned));
        assert!(!Queued.can_transition_to(TimedOut));

        assert!(Running.can_transition_to(Succeeded));
        assert!(Running.can_transition_to(Failed));
        assert!(Running.can_transition_to(Cancelled));
        assert!(Running.can_transition_to(TimedOut));
        assert!(Running.can_transition_to(Orphaned));
        assert!(!Running.can_transition_to(Queued));
        assert!(!Running.can_transition_to(Running));

        for terminal in [Succeeded, Failed, Cancelled, Orphaned, TimedOut] {
            assert!(terminal.is_terminal());
            for target in [
                Queued, Running, Succeeded, Failed, Cancelled, Orphaned, TimedOut,
            ] {
                assert!(!terminal.can_transition_to(target));
            }
        }
        assert!(!Succeeded.is_retryable());
        assert!(Failed.is_retryable());
        assert!(Cancelled.is_retryable());
        assert!(Orphaned.is_retryable());
        assert!(TimedOut.is_retryable());
    }

    #[test]
    fn newtype_ids_reject_empty_and_path_traversal_inputs() -> Result<(), Box<dyn Error>> {
        assert!(WorkspaceId::new("").is_err());
        assert!(ExperimentId::new("../etc/passwd").is_err());
        assert!(RequestId::new("req/123").is_err());
        assert!(WorkspaceId::new(r"ws\evil").is_err());
        assert!(ExperimentId::new("a".repeat(MAX_ID_LEN + 1)).is_err());
        assert!(ExperimentId::new("exp with space").is_err());

        assert_eq!(
            ExperimentId::new("../escape").err().map(|e| e.code()),
            Some(ErrorCode::PathTraversalDenied)
        );
        assert_eq!(
            validate_relative_path("../../secret")
                .err()
                .map(|e| e.code()),
            Some(ErrorCode::PathTraversalDenied)
        );
        assert_eq!(
            validate_relative_path("/etc/shadow")
                .err()
                .map(|e| e.code()),
            Some(ErrorCode::PathTraversalDenied)
        );
        assert_eq!(
            validate_relative_path("C:\\Windows\\System32")
                .err()
                .map(|e| e.code()),
            Some(ErrorCode::PathTraversalDenied)
        );
        assert_eq!(validate_relative_path("./runs/exp_1")?, "runs/exp_1");
        assert_eq!(validate_relative_path("")?, ".");

        let ok_ws = WorkspaceId::new("lab_ws-01")?;
        assert_eq!(ok_ws.as_str(), "lab_ws-01");
        let deserialized_err: Result<ExperimentId, _> = serde_json::from_str(r#""../bad""#);
        assert!(deserialized_err.is_err());
        Ok(())
    }

    #[test]
    fn audit_summary_clamps_findings_by_severity_and_preserves_total() {
        let mut findings = Vec::new();
        for idx in 0..24u32 {
            let severity = match idx % 3 {
                0 => AuditSeverity::Info,
                1 => AuditSeverity::Warning,
                _ => AuditSeverity::Critical,
            };
            findings.push(AuditFinding {
                rule_id: format!("R{idx:02}"),
                severity,
                location: None,
                summary: format!("finding {idx}"),
            });
        }
        let mut summary = AuditSummary {
            schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
            auditor_id: "stub".to_owned(),
            auditor_version: Some("1.0".to_owned()),
            verdict: AuditVerdict::Warn,
            findings_total: 24,
            findings,
            degraded_reason: None,
            duration_ms: 12,
        };
        summary.clamp_findings();
        assert_eq!(summary.findings.len(), MAX_AUDIT_FINDINGS_INLINE);
        assert_eq!(summary.findings_total, 24);
        assert_eq!(summary.findings[0].severity, AuditSeverity::Critical);
    }

    #[test]
    fn extracted_metric_maps_nan_and_infinities_to_special_anomalies() {
        let nan_metric =
            ExtractedMetric::from_f64("loss", Some(10), Some(1), f64::NAN, None, false);
        assert_eq!(nan_metric.value_f64, None);
        assert_eq!(nan_metric.special_value, Some(MetricSpecialValue::Nan));
        assert!(nan_metric.is_anomaly);

        let pos_inf =
            ExtractedMetric::from_f64("grad_norm", Some(10), None, f64::INFINITY, None, false);
        assert_eq!(pos_inf.special_value, Some(MetricSpecialValue::PosInf));
        assert!(pos_inf.is_anomaly);

        let neg_inf =
            ExtractedMetric::from_f64("score", Some(10), None, f64::NEG_INFINITY, None, false);
        assert_eq!(neg_inf.special_value, Some(MetricSpecialValue::NegInf));
        assert!(neg_inf.is_anomaly);

        let finite = ExtractedMetric::from_f64("acc", Some(10), Some(1), 0.91, None, false);
        assert_eq!(finite.value_f64, Some(0.91));
        assert_eq!(finite.special_value, None);
        assert!(!finite.is_anomaly);
    }

    #[test]
    fn config_validation_rejects_wrong_version_and_traversal() -> Result<(), Box<dyn Error>> {
        let ws = WorkspaceId::new("default")?;
        let mut cfg = WorkspaceConfig::default_for_workspace(ws);
        cfg.validate()?;

        cfg.config_version = 99;
        assert!(cfg.validate().is_err());

        cfg.config_version = CONFIG_SCHEMA_VERSION;
        cfg.db_rel_path = "../outside.sqlite3".to_owned();
        assert_eq!(
            cfg.validate().err().map(|e| e.code()),
            Some(ErrorCode::PathTraversalDenied)
        );
        Ok(())
    }

    #[test]
    fn env_and_cursor_validation_enforces_bounds() -> Result<(), Box<dyn Error>> {
        assert_eq!(decode_seq_cursor(&encode_seq_cursor(42))?, 42);
        assert!(decode_seq_cursor("bad:42").is_err());

        let mut env = BTreeMap::new();
        env.insert("CUDA_VISIBLE_DEVICES".to_owned(), "0".to_owned());
        validate_env_map(&env)?;

        let mut bad_env = BTreeMap::new();
        bad_env.insert("A=B".to_owned(), "1".to_owned());
        assert!(validate_env_map(&bad_env).is_err());
        Ok(())
    }

    #[test]
    fn cancel_token_transitions_future_from_pending_to_ready() {
        let token = CancelToken::new();
        assert!(!token.is_cancelled());

        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        let mut fut = token.cancelled();
        assert!(matches!(Pin::new(&mut fut).poll(&mut cx), Poll::Pending));

        token.cancel();
        assert!(token.is_cancelled());
        assert!(matches!(Pin::new(&mut fut).poll(&mut cx), Poll::Ready(())));
    }

    #[test]
    fn validate_wait_secs_enforces_bounds() -> Result<(), Box<dyn Error>> {
        assert_eq!(MAX_WAIT_SECS, 60);
        assert_eq!(SAFE_RPC_WAIT_SECS, 45);
        assert_eq!(validate_wait_secs(None)?, 0);
        assert_eq!(validate_wait_secs(Some(0))?, 0);
        assert_eq!(validate_wait_secs(Some(60))?, 60);
        let err = validate_wait_secs(Some(61)).err().ok_or("expected error")?;
        assert_eq!(err.code(), ErrorCode::InvalidInput);
        Ok(())
    }

    #[test]
    fn runtime_env_contract_skips_empty_fields_round_trips_and_shrinks_after_recent()
    -> Result<(), Box<dyn Error>> {
        let empty_input = WorkspaceStatusInput {
            recent_limit: Some(5),
            include_runtime_env: None,
            include_artifacts_tree: None,
            include_repro_brief: None,
            include_gpu_live: None,
        };
        let empty_input_json = serde_json::to_string(&empty_input)?;
        assert!(!empty_input_json.contains("include_runtime_env"));
        assert!(!empty_input_json.contains("include_gpu_live"));
        let populated_input = WorkspaceStatusInput {
            recent_limit: Some(5),
            include_runtime_env: Some(true),
            include_artifacts_tree: None,
            include_repro_brief: None,
            include_gpu_live: Some(true),
        };
        let populated_input_json = serde_json::to_string(&populated_input)?;
        assert!(populated_input_json.contains("\"include_runtime_env\":true"));
        assert!(populated_input_json.contains("\"include_gpu_live\":true"));
        let input_round_trip: WorkspaceStatusInput = serde_json::from_str(&populated_input_json)?;
        assert_eq!(input_round_trip, populated_input);

        let snapshot = RuntimeEnvSnapshot {
            python_version: Some("3.11.9".to_owned()),
            torch_version: Some("2.4.0".to_owned()),
            cuda_available: Some(true),
            gpu_name: Some("RTX 2080 Ti".to_owned()),
            gpu_vram_mb: Some(11264),
            bf16_supported: Some(true),
            triton_available: Some(true),
            probe_error: None,
        };
        let gpu_live = GpuInventory {
            devices: vec![GpuDevice {
                index: 0,
                uuid: "GPU-00000000-0000-0000-0000-000000000001".to_owned(),
                name: "RTX 2080 Ti".to_owned(),
                vram_total_mb: 11264,
                vram_free_mb: 10240,
                utilization_pct: Some(5),
                temperature_c: Some(40),
            }],
            source: "nvidia-smi".to_owned(),
            probe_error: None,
        };
        let empty_data = WorkspaceStatusData {
            workspace_id: WorkspaceId::new("ws_env")?,
            sqlite_schema_version: SQLITE_SCHEMA_VERSION,
            config_version: CONFIG_SCHEMA_VERSION,
            counts: StatusCounts::default(),
            auditor: AuditorStatus {
                auditor_id: "stub".to_owned(),
                available: true,
                mode: "deterministic_static".to_owned(),
            },
            recent_experiments: Vec::new(),
            runtime_env: None,
            artifacts_tree: None,
            repro_brief: None,
            gpu_live: None,
        };
        let empty_data_json = serde_json::to_string(&empty_data)?;
        assert!(!empty_data_json.contains("runtime_env"));
        assert!(!empty_data_json.contains("gpu_live"));

        let brief = ExperimentBrief {
            exp_id: ExperimentId::new("exp_env_001")?,
            name: "env_probe".to_owned(),
            status: ExperimentStatus::Succeeded,
            exit_code: Some(0),
            updated_at_ms: 1_700_000_000_000,
        };
        let mut populated_data = WorkspaceStatusData {
            recent_experiments: vec![brief],
            runtime_env: Some(snapshot.clone()),
            gpu_live: Some(gpu_live.clone()),
            ..empty_data.clone()
        };
        let populated_data_json = serde_json::to_string(&populated_data)?;
        assert!(populated_data_json.contains("\"runtime_env\""));
        assert!(populated_data_json.contains("\"gpu_live\""));
        let data_round_trip: WorkspaceStatusData = serde_json::from_str(&populated_data_json)?;
        assert_eq!(data_round_trip, populated_data);

        let first = populated_data.shrink_step().ok_or("expected recent pop")?;
        assert_eq!(first.omitted_delta, 1);
        assert!(populated_data.recent_experiments.is_empty());
        assert_eq!(populated_data.gpu_live, Some(gpu_live));
        assert_eq!(populated_data.runtime_env, Some(snapshot.clone()));
        let second = populated_data
            .shrink_step()
            .ok_or("expected gpu_live pop before runtime_env")?;
        assert_eq!(second.omitted_delta, 1);
        assert!(populated_data.gpu_live.is_none());
        assert_eq!(populated_data.runtime_env, Some(snapshot));
        let third = populated_data.shrink_step().ok_or("expected runtime pop")?;
        assert_eq!(third.omitted_delta, 1);
        assert!(populated_data.runtime_env.is_none());
        assert!(populated_data.shrink_step().is_none());
        Ok(())
    }

    #[test]
    fn metric_point_view_compact_json_omits_defaults_round_trips_and_saves_bytes()
    -> Result<(), Box<dyn Error>> {
        let normal = MetricPointView {
            name: "loss".to_owned(),
            step: Some(10),
            epoch: None,
            value_f64: Some(0.412),
            special_value: None,
            unit: None,
            is_anomaly: false,
        };
        let normal_json = serde_json::to_string(&normal)?;
        assert!(!normal_json.contains("\"epoch\""));
        assert!(!normal_json.contains("\"special_value\""));
        assert!(!normal_json.contains("\"unit\""));
        assert!(!normal_json.contains("\"is_anomaly\""));
        let normal_round_trip: MetricPointView = serde_json::from_str(&normal_json)?;
        assert_eq!(normal_round_trip, normal);

        let anomalous = MetricPointView {
            name: "grad_norm".to_owned(),
            step: Some(11),
            epoch: Some(1),
            value_f64: None,
            special_value: Some(MetricSpecialValue::Nan),
            unit: Some("l2".to_owned()),
            is_anomaly: true,
        };
        let anomalous_json = serde_json::to_string(&anomalous)?;
        assert!(!anomalous_json.contains("\"value_f64\""));
        assert!(anomalous_json.contains("\"special_value\":\"nan\""));
        assert!(anomalous_json.contains("\"unit\":\"l2\""));
        assert!(anomalous_json.contains("\"is_anomaly\":true"));
        let anomalous_round_trip: MetricPointView = serde_json::from_str(&anomalous_json)?;
        assert_eq!(anomalous_round_trip, anomalous);

        let mut points = Vec::with_capacity(20);
        let mut legacy_entries = Vec::with_capacity(20);
        for idx in 1..=20i64 {
            let value = 0.5 + (idx as f64) * 0.01;
            points.push(MetricPointView {
                name: "loss".to_owned(),
                step: Some(idx * 10),
                epoch: None,
                value_f64: Some(value),
                special_value: None,
                unit: None,
                is_anomaly: false,
            });
            legacy_entries.push(serde_json::json!({
                "name": "loss",
                "step": idx * 10,
                "epoch": serde_json::Value::Null,
                "value_f64": value,
                "special_value": serde_json::Value::Null,
                "unit": serde_json::Value::Null,
                "is_anomaly": false,
            }));
        }
        let compact_bytes = serde_json::to_string(&points)?.len();
        let legacy_bytes = serde_json::to_string(&legacy_entries)?.len();
        let savings_ratio = (legacy_bytes - compact_bytes) as f64 / legacy_bytes as f64;
        assert!(savings_ratio >= 0.38);
        Ok(())
    }

    #[test]
    fn compact_json_omits_optional_fields_keeps_required_fields_and_round_trips()
    -> Result<(), Box<dyn Error>> {
        let finding = AuditFinding {
            rule_id: "R01".to_owned(),
            severity: AuditSeverity::Warning,
            location: None,
            summary: "warn".to_owned(),
        };
        let finding_json = serde_json::to_string(&finding)?;
        assert!(!finding_json.contains("\"location\""));
        assert_eq!(
            serde_json::from_str::<AuditFinding>(&finding_json)?,
            finding
        );

        let audit = AuditSummary {
            schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
            auditor_id: "stub".to_owned(),
            auditor_version: None,
            verdict: AuditVerdict::Pass,
            findings_total: 0,
            findings: Vec::new(),
            degraded_reason: None,
            duration_ms: 5,
        };
        let audit_json = serde_json::to_string(&audit)?;
        assert!(!audit_json.contains("\"auditor_version\""));
        assert!(!audit_json.contains("\"degraded_reason\""));
        assert!(audit_json.contains("\"findings\":[]"));
        assert_eq!(serde_json::from_str::<AuditSummary>(&audit_json)?, audit);

        let meta = TruncationMeta {
            total_bytes: 5000,
            omitted_items: 3,
            next_cursor: None,
            artifact_ref: None,
        };
        let meta_json = serde_json::to_string(&meta)?;
        assert!(!meta_json.contains("\"next_cursor\""));
        assert!(!meta_json.contains("\"artifact_ref\""));
        assert_eq!(serde_json::from_str::<TruncationMeta>(&meta_json)?, meta);

        let exp_id = ExperimentId::new("exp_compact_01")?;
        let submit = ExpSubmitData {
            exp_id: exp_id.clone(),
            status: ExperimentStatus::Queued,
            deduplicated: false,
            audit_summary: None,
            exit_code: None,
            summary: None,
            artifact_delta: None,
            guard_verdict: None,
            queue_position: None,
            gpu_lease: None,
            next_hint: "poll".to_owned(),
        };
        let submit_json = serde_json::to_string(&submit)?;
        assert!(submit_json.contains("\"deduplicated\":false"));
        assert!(!submit_json.contains("\"audit_summary\""));
        assert!(!submit_json.contains("\"exit_code\""));
        assert!(!submit_json.contains("\"summary\""));
        assert!(!submit_json.contains("\"guard_verdict\""));
        assert!(!submit_json.contains("\"queue_position\""));
        assert!(!submit_json.contains("\"gpu_lease\""));
        assert_eq!(serde_json::from_str::<ExpSubmitData>(&submit_json)?, submit);

        let control = ExpControlData {
            action: ControlAction::Status,
            exp_id: Some(exp_id.clone()),
            previous_status: None,
            current_status: Some(ExperimentStatus::Running),
            new_exp_id: None,
            exit_code: None,
            recovered_exp_ids: Vec::new(),
            audit_summary: None,
            summary: None,
            artifact_delta: None,
            guard_verdict: None,
            queue: None,
            gpu_lease: None,
        };
        let control_json = serde_json::to_string(&control)?;
        assert!(!control_json.contains("\"previous_status\""));
        assert!(!control_json.contains("\"new_exp_id\""));
        assert!(!control_json.contains("\"exit_code\""));
        assert!(!control_json.contains("\"recovered_exp_ids\""));
        assert!(!control_json.contains("\"audit_summary\""));
        assert!(!control_json.contains("\"summary\""));
        assert!(!control_json.contains("\"guard_verdict\""));
        assert!(!control_json.contains("\"queue\""));
        assert!(!control_json.contains("\"gpu_lease\""));
        assert_eq!(
            serde_json::from_str::<ExpControlData>(&control_json)?,
            control
        );
        assert_eq!(serde_json::to_string(&ControlAction::Queue)?, "\"queue\"");
        assert_eq!(
            serde_json::from_str::<ControlAction>("\"queue\"")?,
            ControlAction::Queue
        );

        let log_data = LogAndMetricsData {
            exp_id,
            mode: LogQueryMode::Summary,
            compression: CompressionStats::from_totals(100, 50, false),
            log_lines: Vec::new(),
            metrics: Vec::new(),
            anomalies_detected: 0,
            artifact_ref: None,
            artifacts: Vec::new(),
            compare: None,
            guard_verdict: None,
        };
        let log_json = serde_json::to_string(&log_data)?;
        assert!(log_json.contains("\"log_lines\":[]"));
        assert!(log_json.contains("\"metrics\":[]"));
        assert!(!log_json.contains("\"artifact_ref\""));
        assert!(!log_json.contains("\"guard_verdict\""));
        assert_eq!(
            serde_json::from_str::<LogAndMetricsData>(&log_json)?,
            log_data
        );

        let legacy_submit_input = r#"{"name":"run","command":["python"],"cwd_rel":null,"target":{"kind":"local"},"timeout_secs":null,"run_audit":null,"idempotency_key":null}"#;
        let parsed_submit_input: ExpSubmitInput = serde_json::from_str(legacy_submit_input)?;
        assert_eq!(parsed_submit_input.wait_secs, None);
        assert!(!serde_json::to_string(&parsed_submit_input)?.contains("\"wait_secs\""));

        let legacy_control_input = r#"{"action":"status","exp_id":"exp_compact_01","reason":null}"#;
        let parsed_control_input: ExpControlInput = serde_json::from_str(legacy_control_input)?;
        assert_eq!(parsed_control_input.wait_secs, None);
        assert!(!serde_json::to_string(&parsed_control_input)?.contains("\"wait_secs\""));
        Ok(())
    }

    #[test]
    fn exp_submit_and_control_inline_summaries_shrink_within_4096_bytes()
    -> Result<(), Box<dyn Error>> {
        let exp_id = ExperimentId::new("exp_inline_shrink")?;
        let artifact = ArtifactRef::new("artifacts/exp_inline_shrink.raw.log")?;
        let mut lines = Vec::new();
        for i in 0..100u64 {
            lines.push(LogLineView {
                seq: i + 1,
                stream: LogStream::Stderr,
                text: format!("line={i} detail={}", "Y".repeat(90)),
            });
        }
        let mut metrics = Vec::new();
        for i in 0..30i64 {
            metrics.push(MetricPointView {
                name: format!("metric_{i}"),
                step: Some(i),
                epoch: Some(1),
                value_f64: Some(0.1 * i as f64),
                special_value: None,
                unit: None,
                is_anomaly: false,
            });
        }
        let huge_summary = LogAndMetricsData {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Summary,
            compression: CompressionStats::from_totals(200_000, 18_000, true),
            log_lines: lines,
            metrics,
            anomalies_detected: 0,
            artifact_ref: Some(artifact.clone()),
            artifacts: Vec::new(),
            compare: None,
            guard_verdict: None,
        };

        let submit_data = ExpSubmitData {
            exp_id: exp_id.clone(),
            status: ExperimentStatus::Failed,
            deduplicated: false,
            audit_summary: None,
            exit_code: Some(1),
            summary: Some(huge_summary.clone()),
            artifact_delta: None,
            guard_verdict: None,
            queue_position: None,
            gpu_lease: None,
            next_hint: "completed; inline summary included".to_owned(),
        };
        let submit_bounded =
            ResponseEnvelope::ok("exp_submit", RequestId::new("req_sub_shrink")?, submit_data)
                .into_bounded_json();
        assert!(submit_bounded.len() <= MAX_ENVELOPE_BYTES);
        let parsed_submit: ResponseEnvelope<ExpSubmitData> =
            serde_json::from_str(submit_bounded.as_str())?;
        assert_eq!(parsed_submit.status, EnvelopeStatus::Ok);
        assert!(parsed_submit.truncated);
        let submit_meta = parsed_submit
            .truncation_meta
            .ok_or("expected submit truncation_meta")?;
        assert_eq!(submit_meta.artifact_ref, Some(artifact.clone()));

        let control_data = ExpControlData {
            action: ControlAction::Status,
            exp_id: Some(exp_id.clone()),
            previous_status: Some(ExperimentStatus::Running),
            current_status: Some(ExperimentStatus::Failed),
            new_exp_id: None,
            exit_code: Some(1),
            recovered_exp_ids: Vec::new(),
            audit_summary: None,
            summary: Some(huge_summary.clone()),
            artifact_delta: None,
            guard_verdict: None,
            queue: None,
            gpu_lease: None,
        };
        let control_bounded = ResponseEnvelope::ok(
            "exp_control",
            RequestId::new("req_ctl_shrink")?,
            control_data,
        )
        .into_bounded_json();
        assert!(control_bounded.len() <= MAX_ENVELOPE_BYTES);
        let parsed_control: ResponseEnvelope<ExpControlData> =
            serde_json::from_str(control_bounded.as_str())?;
        assert_eq!(parsed_control.status, EnvelopeStatus::Ok);
        assert!(parsed_control.truncated);
        let control_meta = parsed_control
            .truncation_meta
            .ok_or("expected control truncation_meta")?;
        assert_eq!(control_meta.artifact_ref, Some(artifact.clone()));

        let mut large_findings = Vec::new();
        for idx in 0..16u32 {
            large_findings.push(AuditFinding {
                rule_id: format!("CRIT_{idx:02}"),
                severity: AuditSeverity::Critical,
                location: Some(format!("src/module_{idx}.py:42")),
                summary: format!("critical issue {idx}: {}", "Z".repeat(260)),
            });
        }
        let heavy_audit = AuditSummary {
            schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
            auditor_id: "stub".to_owned(),
            auditor_version: Some("1.0.0".to_owned()),
            verdict: AuditVerdict::Fail,
            findings_total: 16,
            findings: large_findings,
            degraded_reason: Some("R".repeat(300)),
            duration_ms: 45,
        };

        let extreme_submit = ExpSubmitData {
            exp_id: exp_id.clone(),
            status: ExperimentStatus::Failed,
            deduplicated: false,
            audit_summary: Some(heavy_audit.clone()),
            exit_code: Some(1),
            summary: Some(huge_summary.clone()),
            artifact_delta: None,
            guard_verdict: None,
            queue_position: None,
            gpu_lease: Some(GpuLeaseView {
                exp_id: exp_id.clone(),
                gpu_uuid: "GPU-00000000-0000-0000-0000-000000000001".to_owned(),
                gpu_index: 0,
                pid: Some(1234),
                acquired_at_ms: 1_700_000_000_000,
                lease_expires_at_ms: 1_700_000_120_000,
            }),
            next_hint: "H".repeat(240),
        };
        let extreme_submit_bounded = ResponseEnvelope::ok(
            "exp_submit",
            RequestId::new("req_sub_extreme")?,
            extreme_submit,
        )
        .into_bounded_json();
        assert!(extreme_submit_bounded.len() <= MAX_ENVELOPE_BYTES);
        let parsed_extreme_submit: ResponseEnvelope<ExpSubmitData> =
            serde_json::from_str(extreme_submit_bounded.as_str())?;
        assert_eq!(parsed_extreme_submit.status, EnvelopeStatus::Ok);
        assert!(parsed_extreme_submit.truncated);
        assert_eq!(
            parsed_extreme_submit
                .truncation_meta
                .and_then(|m| m.artifact_ref),
            Some(artifact.clone())
        );

        let extreme_control = ExpControlData {
            action: ControlAction::Retry,
            exp_id: Some(exp_id.clone()),
            previous_status: Some(ExperimentStatus::Failed),
            current_status: Some(ExperimentStatus::Failed),
            new_exp_id: Some(ExperimentId::new("exp_inline_retry")?),
            exit_code: Some(2),
            recovered_exp_ids: Vec::new(),
            audit_summary: Some(heavy_audit),
            summary: Some(huge_summary),
            artifact_delta: None,
            guard_verdict: None,
            queue: None,
            gpu_lease: Some(GpuLeaseView {
                exp_id: exp_id.clone(),
                gpu_uuid: "GPU-00000000-0000-0000-0000-000000000001".to_owned(),
                gpu_index: 0,
                pid: Some(1234),
                acquired_at_ms: 1_700_000_000_000,
                lease_expires_at_ms: 1_700_000_120_000,
            }),
        };
        let extreme_control_bounded = ResponseEnvelope::ok(
            "exp_control",
            RequestId::new("req_ctl_extreme")?,
            extreme_control,
        )
        .into_bounded_json();
        assert!(extreme_control_bounded.len() <= MAX_ENVELOPE_BYTES);
        let parsed_extreme_control: ResponseEnvelope<ExpControlData> =
            serde_json::from_str(extreme_control_bounded.as_str())?;
        assert_eq!(parsed_extreme_control.status, EnvelopeStatus::Ok);
        assert!(parsed_extreme_control.truncated);
        assert_eq!(
            parsed_extreme_control
                .truncation_meta
                .and_then(|m| m.artifact_ref),
            Some(artifact)
        );

        let mut huge_queued = Vec::new();
        for idx in 1..=80u32 {
            huge_queued.push(QueuedRunView {
                exp_id: ExperimentId::new(format!("exp_q_{idx:03}"))?,
                name: format!("queued_seed_{idx:03}_{}", "q".repeat(32)),
                queue_position: idx,
                gpu_policy: Some(GpuPolicy::Auto),
                created_at_ms: 1_700_000_000_000 + i64::from(idx),
            });
        }
        let huge_queue_control = ExpControlData {
            action: ControlAction::Queue,
            exp_id: None,
            previous_status: None,
            current_status: None,
            new_exp_id: None,
            exit_code: None,
            recovered_exp_ids: Vec::new(),
            audit_summary: None,
            summary: None,
            artifact_delta: None,
            guard_verdict: None,
            queue: Some(QueueSnapshot {
                running_leases: vec![GpuLeaseView {
                    exp_id,
                    gpu_uuid: "GPU-00000000-0000-0000-0000-000000000001".to_owned(),
                    gpu_index: 0,
                    pid: Some(1234),
                    acquired_at_ms: 1_700_000_000_000,
                    lease_expires_at_ms: 1_700_000_120_000,
                }],
                queued: huge_queued,
                promoted: Vec::new(),
            }),
            gpu_lease: None,
        };
        let queue_bounded = ResponseEnvelope::ok(
            "exp_control",
            RequestId::new("req_ctl_queue_shrink")?,
            huge_queue_control,
        )
        .into_bounded_json();
        assert!(queue_bounded.len() <= MAX_ENVELOPE_BYTES);
        let parsed_queue: ResponseEnvelope<ExpControlData> =
            serde_json::from_str(queue_bounded.as_str())?;
        assert_eq!(parsed_queue.status, EnvelopeStatus::Ok);
        assert!(parsed_queue.truncated);

        let invalid_gpu_submit = ExpSubmitInput {
            name: "invalid_vram".to_owned(),
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: None,
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: None,
            run_audit: None,
            idempotency_key: None,
            wait_secs: None,
            capture_artifacts: None,
            guard: None,
            gpu_policy: Some(GpuPolicy::MinVramMb { mb: 0 }),
        };
        assert_eq!(
            invalid_gpu_submit.validate().err().map(|err| err.code()),
            Some(ErrorCode::InvalidInput)
        );
        Ok(())
    }

    #[test]
    fn exp_submit_input_validates_guard_and_shrink_preserves_guard_verdict_until_late_step()
    -> Result<(), Box<dyn Error>> {
        let valid_guard = EarlyStopGuard {
            target_metric: "total_loss".to_owned(),
            goal: GuardGoal::Min,
            threshold: 0.25,
            patience_steps: DEFAULT_GUARD_PATIENCE_STEPS,
            plateau_epsilon: DEFAULT_GUARD_PLATEAU_EPSILON,
            nan_patience: DEFAULT_GUARD_NAN_PATIENCE,
            min_warmup_steps: None,
        };
        let mut input = ExpSubmitInput {
            name: "guarded_run".to_owned(),
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: None,
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: Some(60),
            run_audit: Some(false),
            idempotency_key: None,
            wait_secs: Some(30),
            capture_artifacts: None,
            guard: Some(valid_guard.clone()),
            gpu_policy: None,
        };
        input.validate()?;

        for bad_guard in [
            EarlyStopGuard {
                threshold: f64::NAN,
                ..valid_guard.clone()
            },
            EarlyStopGuard {
                threshold: f64::INFINITY,
                ..valid_guard.clone()
            },
            EarlyStopGuard {
                target_metric: "   ".to_owned(),
                ..valid_guard.clone()
            },
            EarlyStopGuard {
                patience_steps: 0,
                ..valid_guard.clone()
            },
            EarlyStopGuard {
                plateau_epsilon: -1e-4,
                ..valid_guard.clone()
            },
            EarlyStopGuard {
                nan_patience: 0,
                ..valid_guard
            },
        ] {
            input.guard = Some(bad_guard);
            assert_eq!(
                input.validate().err().map(|err| err.code()),
                Some(ErrorCode::InvalidInput)
            );
        }

        let exp_id = ExperimentId::new("exp_guard_shrink_01")?;
        let artifact = ArtifactRef::new("artifacts/exp_guard_shrink_01.raw.log")?;
        let verdict = GuardVerdict {
            trigger: GuardTrigger::TargetReached,
            observed_value: Some(0.20),
            step: Some(2),
            message: format!("target reached: {}", "M".repeat(200)),
        };

        let mut log_data = LogAndMetricsData {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Summary,
            compression: CompressionStats::from_totals(10_000, 1_000, false),
            log_lines: vec![LogLineView {
                seq: 1,
                stream: LogStream::Stdout,
                text: "line1".to_owned(),
            }],
            metrics: vec![MetricPointView {
                name: "loss".to_owned(),
                step: Some(2),
                epoch: None,
                value_f64: Some(0.20),
                special_value: None,
                unit: None,
                is_anomaly: false,
            }],
            anomalies_detected: 0,
            artifact_ref: Some(artifact.clone()),
            artifacts: Vec::new(),
            compare: None,
            guard_verdict: Some(verdict.clone()),
        };
        assert!(log_data.shrink_step().is_some());
        assert!(log_data.log_lines.is_empty());
        assert!(log_data.guard_verdict.is_some());
        assert!(log_data.shrink_step().is_some());
        assert!(log_data.metrics.is_empty());
        assert!(log_data.guard_verdict.is_some());
        let trunc_step = log_data
            .shrink_step()
            .ok_or("expected verdict message shrink")?;
        assert_eq!(trunc_step.omitted_delta, 0);
        assert!(
            log_data
                .guard_verdict
                .as_ref()
                .is_some_and(|v| v.message.len() <= 120)
        );
        let drop_step = log_data.shrink_step().ok_or("expected verdict drop")?;
        assert_eq!(drop_step.omitted_delta, 1);
        assert!(log_data.guard_verdict.is_none());
        assert!(log_data.shrink_step().is_none());

        let mut submit_data = ExpSubmitData {
            exp_id: exp_id.clone(),
            status: ExperimentStatus::Succeeded,
            deduplicated: false,
            audit_summary: None,
            exit_code: Some(0),
            summary: None,
            artifact_delta: None,
            guard_verdict: Some(verdict.clone()),
            queue_position: None,
            gpu_lease: None,
            next_hint: "H".repeat(120),
        };
        assert!(submit_data.shrink_step().is_some());
        assert!(submit_data.next_hint.len() <= 80);
        assert!(submit_data.guard_verdict.is_some());
        assert!(submit_data.shrink_step().is_some());
        assert!(
            submit_data
                .guard_verdict
                .as_ref()
                .is_some_and(|v| v.message.len() <= 120)
        );
        assert!(submit_data.shrink_step().is_some());
        assert!(submit_data.guard_verdict.is_none());
        assert!(submit_data.shrink_step().is_none());

        let mut control_data = ExpControlData {
            action: ControlAction::Status,
            exp_id: Some(exp_id),
            previous_status: Some(ExperimentStatus::Running),
            current_status: Some(ExperimentStatus::Succeeded),
            new_exp_id: None,
            exit_code: Some(0),
            recovered_exp_ids: vec![ExperimentId::new("exp_rec_01")?],
            audit_summary: Some(AuditSummary {
                schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
                auditor_id: "stub".to_owned(),
                auditor_version: None,
                verdict: AuditVerdict::Pass,
                findings_total: 0,
                findings: Vec::new(),
                degraded_reason: None,
                duration_ms: 1,
            }),
            summary: None,
            artifact_delta: None,
            guard_verdict: Some(verdict),
            queue: None,
            gpu_lease: None,
        };
        assert!(control_data.shrink_step().is_some());
        assert!(control_data.recovered_exp_ids.is_empty());
        assert!(control_data.guard_verdict.is_some());
        assert!(control_data.shrink_step().is_some());
        assert!(
            control_data
                .guard_verdict
                .as_ref()
                .is_some_and(|v| v.message.len() <= 120)
        );
        assert!(control_data.shrink_step().is_some());
        assert!(control_data.guard_verdict.is_none());
        assert!(control_data.shrink_step().is_none());
        Ok(())
    }
}
