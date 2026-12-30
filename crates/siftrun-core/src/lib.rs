pub mod audit;
pub mod clock;
pub mod config;
pub mod constants;
pub mod envelope;
pub mod error;
pub mod exec;
pub mod ids;
pub mod log;
pub mod status;
pub mod store;
pub mod tools;

pub use audit::{
    AuditFinding, AuditMode, AuditRequest, AuditSeverity, AuditSummary, AuditVerdict,
    AuditorStatus, PaperAuditor,
};
pub use clock::{Clock, SystemClock};
pub use config::{SshProfileConfig, WorkspaceConfig};
pub use constants::{
    AUDIT_SUMMARY_SCHEMA_VERSION, CONFIG_SCHEMA_VERSION, DEFAULT_LOG_LIMIT, DEFAULT_RECENT_LIMIT,
    DEFAULT_TIMEOUT_SECS, ENVELOPE_VERSION, MAX_ARTIFACT_REF_LEN, MAX_AUDIT_FINDINGS_INLINE,
    MAX_ENV_ENTRIES, MAX_ENV_ENTRY_BYTES, MAX_ENVELOPE_BYTES, MAX_ENVELOPE_FALLBACK_BYTES,
    MAX_ID_LEN, MAX_LOG_LIMIT, MAX_NAME_LEN, MAX_REASON_LEN, MAX_RECENT_LIMIT, MAX_TIMEOUT_SECS,
    SQLITE_SCHEMA_VERSION,
};
pub use envelope::{
    BoundedJson, EnvelopeShrinkable, EnvelopeStatus, ResponseEnvelope, ShrinkOutcome,
    TruncationMeta, truncate_utf8_bytes,
};
pub use error::{CoreError, ErrorCode, StructuredError};
pub use exec::{
    CancelFuture, CancelToken, CommandExecutor, ExecOutcome, ExecRequest, ExecTargetKind,
    ExecTargetSpec, ExecTermination, LogStream, LogStreamSink,
};
pub use ids::{
    ArtifactRef, ExperimentId, RequestId, WorkspaceId, validate_env_map, validate_experiment_name,
    validate_relative_path, validate_timeout_secs,
};
pub use log::{
    CompressionStats, ExtractedMetric, LogLineView, LogProcessor, MetricPointView,
    MetricSpecialValue, ProcessedLogChunk,
};
pub use status::{ExperimentStatus, StatusCounts};
pub use store::{
    ExperimentBrief, ExperimentEventRecord, ExperimentRecord, ExperimentStore, LogChunkRecord,
    MetricQuery, MetricRecord, NewExperiment, NewLogChunk, StatusTransition, WorkspaceRecord,
};
pub use tools::{
    ControlAction, ExpControlData, ExpControlInput, ExpSubmitData, ExpSubmitInput,
    LogAndMetricsData, LogAndMetricsInput, LogQueryMode, WorkspaceStatusData, WorkspaceStatusInput,
    decode_seq_cursor, encode_seq_cursor,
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
}
