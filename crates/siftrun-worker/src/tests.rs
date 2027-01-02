use std::collections::{BTreeMap, HashMap, HashSet};
use std::error::Error;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use siftrun_core::{
    AUDIT_SUMMARY_SCHEMA_VERSION, ArtifactChangeKind, ArtifactEntry, ArtifactRef, AuditFinding,
    AuditMode, AuditRequest, AuditSeverity, AuditSummary, AuditVerdict, CompressionStats,
    ControlAction, CoreError, DEFAULT_GUARD_NAN_PATIENCE, DEFAULT_GUARD_PATIENCE_STEPS,
    DEFAULT_GUARD_PLATEAU_EPSILON, ENVELOPE_VERSION, EarlyStopGuard, EnvelopeStatus, ErrorCode,
    ExecTargetSpec, ExpControlData, ExpControlInput, ExpSubmitData, ExpSubmitInput, ExperimentId,
    ExperimentStatus, ExperimentStore, ExtractedMetric, GuardGoal, GuardTrigger, GuardVerdict,
    LogAndMetricsData, LogAndMetricsInput, LogChunkRecord, LogLineView, LogQueryMode, LogStream,
    MAX_AUDIT_FINDINGS_INLINE, MAX_ENVELOPE_BYTES, MAX_WAIT_SECS, MetricPointView, MetricQuery,
    MetricRecord, MetricSpecialValue, NewExperiment, NewLogChunk, PaperAuditor, ReproBookmark,
    ReproBookmarkKind, RequestId, ResponseEnvelope, StatusTransition, SystemClock, WorkspaceConfig,
    WorkspaceId, WorkspaceRecord, WorkspaceStatusData, WorkspaceStatusInput, truncate_utf8_bytes,
};
use tokio::sync::Notify;

use crate::auditor::{NO_EXTERNAL_AUDITOR_REASON, NOOP_AUDITOR_ID, NoopPaperAuditor};
use crate::config::{DEFAULT_MAX_RAW_ARTIFACT_BYTES, WorkerConfig};
use crate::dedup::CrossChunkMetricDedup;
use crate::framing::{StreamCoalescer, find_frame_split};
use crate::runtime::{
    ParsedLogCursor, WorkerRuntime, audit_findings_signature, compute_workspace_source_fingerprint,
    describe_silent_exit_hint, encode_chunk_cursor, executors_from_iter, is_inline_probe_command,
    parse_log_cursor, parse_runtime_env_probe_stdout, remaining_safe_wait_duration,
};
use crate::summary::{
    ParsedSearchTerm, SummaryAssemblyInput, assemble_summary, chunks_to_matching_line_views,
    has_assertion_failed, has_fatal_colon_header, has_killed_process_diagnostic,
    is_fatal_diagnostic_line, line_matches_parsed_term, line_matches_search_term,
    normalize_volatile_fatal_signature, parse_search_terms, parse_structured_search_terms,
    strip_rank_prefix, truncate_fatal_line_head_tail, truncate_line_around_match,
};
use crate::test_doubles::{
    FakeClock, FakeExecutor, FakeLogProcessor, FakeRouteOutcome, InMemoryStore,
    JsonCompactingLogProcessor, LiveSubprocessExecutor, ObservingTerminalStore, PassingAuditorStub,
    SlowTimeoutAuditorStub, SwitchableAuditMode, SwitchableAuditorStub, UnavailableAuditorStub,
    UncoordMetricLogProcessor, WarningAuditorStub, find_python_binary, is_process_alive,
};

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(tag: &str) -> Result<Self, Box<dyn Error>> {
        let path =
            std::env::temp_dir().join(format!("siftrun_worker_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn run_async<F: Future>(future: F) -> Result<F::Output, Box<dyn Error>> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    Ok(rt.block_on(future))
}

fn make_config(
    root: PathBuf,
    require_audit: bool,
    audit_timeout_ms: u64,
) -> Result<WorkerConfig, Box<dyn Error>> {
    let mut ws = WorkspaceConfig::default_for_workspace(WorkspaceId::new("lab_ws")?);
    ws.require_audit = require_audit;
    Ok(WorkerConfig::from_workspace(root, ws).with_audit_timeout_ms(audit_timeout_ms))
}

fn sample_submit_input(name: &str, idempotency_key: Option<&str>) -> ExpSubmitInput {
    ExpSubmitInput {
        name: name.to_owned(),
        command: vec!["python".to_owned(), "train.py".to_owned()],
        cwd_rel: Some(".".to_owned()),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: Some(60),
        run_audit: Some(true),
        idempotency_key: idempotency_key.map(str::to_owned),
        wait_secs: None,
        capture_artifacts: None,
        guard: None,
        gpu_policy: None,
    }
}

fn audit_finding(rule_id: &str, severity: AuditSeverity, summary: &str) -> AuditFinding {
    AuditFinding {
        rule_id: rule_id.to_owned(),
        severity,
        location: Some("paper/table.tex:12".to_owned()),
        summary: summary.to_owned(),
    }
}

fn audit_summary_with(
    verdict: AuditVerdict,
    findings_total: u32,
    findings: Vec<AuditFinding>,
) -> AuditSummary {
    AuditSummary {
        schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
        auditor_id: "scripted_stub".to_owned(),
        auditor_version: Some("1.0.0".to_owned()),
        verdict,
        findings_total,
        findings,
        degraded_reason: None,
        duration_ms: 5,
    }
}

struct SequencedAuditor {
    responses: Mutex<Vec<AuditSummary>>,
    calls: AtomicU64,
}

impl SequencedAuditor {
    fn new(responses: Vec<AuditSummary>) -> Self {
        Self {
            responses: Mutex::new(responses),
            calls: AtomicU64::new(0),
        }
    }

    fn call_count(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }
}

impl PaperAuditor for SequencedAuditor {
    fn auditor_id(&self) -> &'static str {
        "sequenced_stub"
    }

    fn is_available(&self) -> bool {
        true
    }

    fn audit<'a>(
        &'a self,
        _request: &'a AuditRequest,
    ) -> Pin<Box<dyn Future<Output = Result<AuditSummary, CoreError>> + Send + 'a>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let summary = {
            let mut guard = self
                .responses
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.len() > 1 {
                guard.remove(0)
            } else if let Some(first) = guard.first() {
                first.clone()
            } else {
                AuditSummary::unavailable("sequenced_stub", "missing_scripted_response", 1)
            }
        };
        Box::pin(async move { Ok(summary) })
    }
}

struct ConcurrentSameFindingsAuditor {
    calls: AtomicU64,
    entered: Notify,
    release: Notify,
}

impl ConcurrentSameFindingsAuditor {
    fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            entered: Notify::new(),
            release: Notify::new(),
        }
    }

    fn call_count(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    async fn wait_until_entered(&self) {
        self.entered.notified().await;
    }

    fn release_audit(&self) {
        self.release.notify_one();
    }
}

impl PaperAuditor for ConcurrentSameFindingsAuditor {
    fn auditor_id(&self) -> &'static str {
        "concurrent_stub"
    }

    fn is_available(&self) -> bool {
        true
    }

    fn audit<'a>(
        &'a self,
        _request: &'a AuditRequest,
    ) -> Pin<Box<dyn Future<Output = Result<AuditSummary, CoreError>> + Send + 'a>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Box::pin(async move {
            self.entered.notify_one();
            self.release.notified().await;
            Ok(audit_summary_with(
                AuditVerdict::Warn,
                2,
                vec![
                    audit_finding("R_2", AuditSeverity::Warning, "second finding"),
                    audit_finding("R_1", AuditSeverity::Critical, "first finding"),
                ],
            ))
        })
    }
}

#[test]
fn submit_with_passing_auditor_executes_and_persists_compacted_logs_and_metrics()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("passing")?;
        let store = Arc::new(InMemoryStore::new());
        let raw_stdout = b"NOISE: progress 10%\nNOISE: progress 20%\nstep=10 loss=1.25 acc=0.82\nstep=20 loss=NaN\n".to_vec();
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, raw_stdout.clone())],
            Some(0),
            Some(4242),
        ));
        let auditor = Arc::new(PassingAuditorStub::new());
        let clock = Arc::new(FakeClock::new(1_700_000_000_000));
        let config = make_config(temp.path.clone(), true, 1_000)?;

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            clock,
            config,
        )?;

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_pass_1")?,
                sample_submit_input("baseline", None),
            )
            .await;
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let bounded_submit = submit_env.clone().into_bounded_json();
        assert!(bounded_submit.len() <= MAX_ENVELOPE_BYTES);

        let submit_data = submit_env.data.ok_or("missing submit data")?;
        assert!(!submit_data.deduplicated);
        let audit_summary = submit_data.audit_summary.ok_or("missing audit summary")?;
        assert_eq!(audit_summary.verdict, AuditVerdict::Pass);
        assert_eq!(auditor.call_count(), 1);

        let finished = runtime.wait_for_experiment(&submit_data.exp_id).await?;
        assert_eq!(finished.status, ExperimentStatus::Succeeded);
        assert_eq!(finished.exit_code, Some(0));
        assert_eq!(finished.os_pid, Some(4242));
        assert_eq!(executor.invocation_count(), 1);

        let raw_artifact_path = temp
            .path
            .join(".siftrun/artifacts")
            .join(format!("{}.raw.log", submit_data.exp_id.as_str()));
        let persisted_raw = std::fs::read(&raw_artifact_path)?;
        assert_eq!(persisted_raw, raw_stdout);

        let metrics = store.query_metrics(&MetricQuery {
            exp_id: submit_data.exp_id.clone(),
            names: None,
            limit: 20,
        })?;
        assert_eq!(metrics.len(), 3);
        assert_eq!(metrics[0].name, "loss");
        assert_eq!(metrics[0].value_f64, Some(1.25));
        assert_eq!(metrics[1].name, "acc");
        assert_eq!(metrics[1].value_f64, Some(0.82));
        assert_eq!(metrics[2].special_value, Some(MetricSpecialValue::Nan));
        assert!(metrics[2].is_anomaly);

        let log_env = runtime.query_log_and_metrics(
            RequestId::new("req_log_1")?,
            LogAndMetricsInput {
                exp_id: submit_data.exp_id,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(20),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert_eq!(log_env.status, EnvelopeStatus::Ok);
        let log_data = log_env.data.as_ref().ok_or("missing log data")?;
        assert!(log_data.compression.compacted_bytes < log_data.compression.raw_bytes);
        assert_eq!(log_data.log_lines.len(), 2);
        assert_eq!(log_data.anomalies_detected, 1);
        assert!(log_data.artifact_ref.is_some());
        assert!(log_env.into_bounded_json().len() <= MAX_ENVELOPE_BYTES);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn submit_with_unavailable_auditor_degrades_gracefully_when_not_required()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("unavail_degrade")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"step=1 loss=0.5\n".to_vec())],
            Some(0),
            Some(101),
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_001_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(UnavailableAuditorStub::new("binary_not_found")),
            clock,
            config,
        )?;

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_degrade_1")?,
                sample_submit_input("degraded_run", None),
            )
            .await;
        assert_eq!(submit_env.status, EnvelopeStatus::Degraded);
        let submit_data = submit_env.data.ok_or("missing submit data")?;
        let audit_summary = submit_data.audit_summary.ok_or("missing audit summary")?;
        assert_eq!(audit_summary.verdict, AuditVerdict::Unavailable);
        assert_eq!(
            audit_summary.degraded_reason.as_deref(),
            Some("binary_not_found")
        );

        let finished = runtime.wait_for_experiment(&submit_data.exp_id).await?;
        assert_eq!(finished.status, ExperimentStatus::Succeeded);
        assert_eq!(executor.invocation_count(), 1);
        let persisted_audit = store
            .get_latest_audit(&submit_data.exp_id)?
            .ok_or("expected persisted audit record")?;
        assert_eq!(persisted_audit.verdict, AuditVerdict::Unavailable);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn submit_with_unavailable_auditor_blocks_when_require_audit_is_true() -> Result<(), Box<dyn Error>>
{
    run_async(async {
        let temp = TempWorkspace::new("unavail_block")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(102)));
        let clock = Arc::new(FakeClock::new(1_700_000_002_000));
        let config = make_config(temp.path.clone(), true, 1_000)?;

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(UnavailableAuditorStub::new("binary_not_found")),
            clock,
            config,
        )?;

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_block_1")?,
                sample_submit_input("blocked_run", None),
            )
            .await;
        assert_eq!(submit_env.status, EnvelopeStatus::Error);
        assert!(submit_env.data.is_none());
        let err = submit_env
            .error
            .as_ref()
            .ok_or("expected structured error")?;
        assert_eq!(err.code, ErrorCode::AuditorUnavailable);
        assert_eq!(executor.invocation_count(), 0);
        assert_eq!(
            store
                .list_experiments(&WorkspaceId::new("lab_ws")?, 10)?
                .len(),
            0
        );
        assert!(submit_env.into_bounded_json().len() <= MAX_ENVELOPE_BYTES);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn submit_with_slow_auditor_times_out_and_degrades_without_blocking() -> Result<(), Box<dyn Error>>
{
    run_async(async {
        let temp = TempWorkspace::new("slow_audit")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"step=1 loss=0.9\n".to_vec())],
            Some(0),
            Some(103),
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_003_000));
        let config = make_config(temp.path.clone(), false, 40)?;

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(SlowTimeoutAuditorStub::new(Duration::from_secs(5))),
            clock,
            config,
        )?;

        let started = std::time::Instant::now();
        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_slow_1")?,
                sample_submit_input("slow_audit_run", None),
            )
            .await;
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(submit_env.status, EnvelopeStatus::Degraded);
        let submit_data = submit_env.data.ok_or("missing submit data")?;
        let audit_summary = submit_data.audit_summary.ok_or("missing audit summary")?;
        assert_eq!(audit_summary.verdict, AuditVerdict::Unavailable);
        assert_eq!(
            audit_summary.degraded_reason.as_deref(),
            Some("audit_timeout")
        );

        let finished = runtime.wait_for_experiment(&submit_data.exp_id).await?;
        assert_eq!(finished.status, ExperimentStatus::Succeeded);
        assert_eq!(executor.invocation_count(), 1);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn submit_idempotency_key_returns_existing_experiment_without_reexecuting()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("idempotency")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"step=1 loss=0.4\n".to_vec())],
            Some(0),
            Some(104),
        ));
        let auditor = Arc::new(PassingAuditorStub::new());
        let clock = Arc::new(FakeClock::new(1_700_000_004_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            clock,
            config,
        )?;

        let first_env = runtime
            .submit_experiment(
                RequestId::new("req_idem_1")?,
                sample_submit_input("idem_run", Some("key_001")),
            )
            .await;
        assert_eq!(first_env.status, EnvelopeStatus::Ok);
        let first_data = first_env.data.ok_or("missing first data")?;
        assert!(!first_data.deduplicated);
        let _ = runtime.wait_for_experiment(&first_data.exp_id).await?;

        let second_env = runtime
            .submit_experiment(
                RequestId::new("req_idem_2")?,
                sample_submit_input("idem_run", Some("key_001")),
            )
            .await;
        assert_eq!(second_env.status, EnvelopeStatus::Ok);
        let second_data = second_env.data.ok_or("missing second data")?;
        assert!(second_data.deduplicated);
        assert_eq!(second_data.exp_id, first_data.exp_id);
        assert_eq!(second_data.status, ExperimentStatus::Succeeded);
        assert_eq!(executor.invocation_count(), 1);
        assert_eq!(auditor.call_count(), 1);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn cancel_active_experiment_transitions_to_cancelled() -> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("cancel")?;
        let store = Arc::new(InMemoryStore::new());
        let started = Arc::new(Notify::new());
        let executor = Arc::new(FakeExecutor::wait_for_cancel(Arc::clone(&started), 7777));
        let clock = Arc::new(FakeClock::new(1_700_000_005_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_cancel_submit")?,
                sample_submit_input("long_run", None),
            )
            .await;
        let submit_data = submit_env.data.ok_or("missing submit data")?;

        tokio::time::timeout(Duration::from_secs(2), started.notified()).await?;

        let cancel_env = runtime
            .control_experiment(
                RequestId::new("req_cancel_do")?,
                ExpControlInput {
                    action: ControlAction::Cancel,
                    exp_id: Some(submit_data.exp_id.clone()),
                    reason: Some("user_abort".to_owned()),
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(cancel_env.status, EnvelopeStatus::Ok);
        let cancel_data = cancel_env.data.as_ref().ok_or("missing cancel data")?;
        assert_eq!(cancel_data.previous_status, Some(ExperimentStatus::Running));
        assert_eq!(
            cancel_data.current_status,
            Some(ExperimentStatus::Cancelled)
        );
        assert!(cancel_env.into_bounded_json().len() <= MAX_ENVELOPE_BYTES);

        let stored = store
            .get_experiment(&submit_data.exp_id)?
            .ok_or("missing experiment")?;
        assert_eq!(stored.status, ExperimentStatus::Cancelled);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn startup_recover_orphans_marks_stale_running_and_allows_retry() -> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("orphan")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"step=1 loss=0.25\n".to_vec())],
            Some(0),
            Some(8888),
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_006_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::clone(&clock) as Arc<dyn siftrun_core::Clock>,
            config,
        )?;

        let stale_id = ExperimentId::new("exp_stale_001")?;
        store.create_experiment(&NewExperiment {
            exp_id: stale_id.clone(),
            workspace_id: WorkspaceId::new("lab_ws")?,
            name: "crashed_job".to_owned(),
            idempotency_key: Some("orig_key".to_owned()),
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 120,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: 1_700_000_000_000,
        })?;
        store.transition_status(&StatusTransition {
            exp_id: stale_id.clone(),
            expected_from: ExperimentStatus::Queued,
            to_status: ExperimentStatus::Running,
            reason: "started_before_crash".to_owned(),
            exit_code: None,
            os_pid: Some(99_999),
            now_ms: 1_700_000_000_500,
        })?;

        let recovered = runtime.recover_orphans()?;
        assert_eq!(recovered, vec![stale_id.clone()]);

        let orphaned = store
            .get_experiment(&stale_id)?
            .ok_or("missing stale experiment")?;
        assert_eq!(orphaned.status, ExperimentStatus::Orphaned);
        assert_eq!(orphaned.recovery_count, 1);
        let events = store.list_experiment_events(&stale_id)?;
        assert_eq!(
            events.last().map(|e| e.to_status),
            Some(ExperimentStatus::Orphaned)
        );

        clock.advance(500);
        let retry_env = runtime
            .control_experiment(
                RequestId::new("req_retry_1")?,
                ExpControlInput {
                    action: ControlAction::Retry,
                    exp_id: Some(stale_id.clone()),
                    reason: Some("retry_after_orphan_recovery".to_owned()),
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(retry_env.status, EnvelopeStatus::Ok);
        let retry_data = retry_env.data.ok_or("missing retry data")?;
        assert_eq!(retry_data.previous_status, Some(ExperimentStatus::Orphaned));
        let new_exp_id = retry_data.new_exp_id.ok_or("missing derived new_exp_id")?;
        assert_ne!(new_exp_id, stale_id);

        let finished = runtime.wait_for_experiment(&new_exp_id).await?;
        assert_eq!(finished.status, ExperimentStatus::Succeeded);
        assert_eq!(finished.parent_exp_id, Some(stale_id));
        assert_eq!(finished.attempt_number, 2);
        assert_eq!(executor.invocation_count(), 1);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn noop_paper_auditor_reports_unavailable_with_spec_reason() -> Result<(), Box<dyn Error>> {
    run_async(async {
        let auditor = NoopPaperAuditor;
        assert_eq!(auditor.auditor_id(), NOOP_AUDITOR_ID);
        assert!(!auditor.is_available());
        let request = AuditRequest {
            workspace_root: PathBuf::from("."),
            target_paths: vec![PathBuf::from(".")],
            mode: AuditMode::DeterministicStatic,
            timeout_ms: 1_000,
        };
        let summary = auditor.audit(&request).await?;
        assert_eq!(summary.verdict, AuditVerdict::Unavailable);
        assert_eq!(
            summary.degraded_reason.as_deref(),
            Some(NO_EXTERNAL_AUDITOR_REASON)
        );
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn warning_auditor_clamps_findings_and_bounded_envelope_never_exceeds_4096_bytes()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("warning_4kb")?;
        let store = Arc::new(InMemoryStore::new());
        let mut huge_log = String::new();
        for idx in 0..120u32 {
            huge_log.push_str(&format!(
                "step={idx} loss=0.55 payload={}\n",
                "Z".repeat(90)
            ));
        }
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, huge_log.into_bytes())],
            Some(0),
            Some(505),
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_007_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(WarningAuditorStub::new(64)),
            clock,
            config,
        )?;

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_warn_1")?,
                sample_submit_input("warn_run", None),
            )
            .await;
        let submit_data = submit_env.data.as_ref().ok_or("missing submit data")?;
        let audit_summary = submit_data
            .audit_summary
            .as_ref()
            .ok_or("missing audit summary")?;
        assert_eq!(audit_summary.verdict, AuditVerdict::Warn);
        assert_eq!(audit_summary.findings_total, 64);
        assert_eq!(audit_summary.findings.len(), MAX_AUDIT_FINDINGS_INLINE);
        let exp_id = submit_data.exp_id.clone();

        let bounded_submit = submit_env.into_bounded_json();
        assert!(bounded_submit.len() <= MAX_ENVELOPE_BYTES);

        let _ = runtime.wait_for_experiment(&exp_id).await?;

        let bounded_logs = runtime.query_log_and_metrics_json(
            RequestId::new("req_overflow_logs")?,
            LogAndMetricsInput {
                exp_id,
                mode: LogQueryMode::Tail,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(100),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(bounded_logs.len() <= MAX_ENVELOPE_BYTES);
        let parsed: ResponseEnvelope<LogAndMetricsData> =
            serde_json::from_str(bounded_logs.as_str())?;
        assert_eq!(parsed.envelope_version, ENVELOPE_VERSION);
        assert!(parsed.truncated);
        let meta = parsed
            .truncation_meta
            .ok_or("expected truncation_meta on oversized log query")?;
        assert!(meta.artifact_ref.is_some());
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn query_log_and_metrics_supports_search_tail_metrics_and_workspace_status()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("modes")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![
                (
                    LogStream::Stdout,
                    b"step=10 loss=1.5 acc=0.6\nEpoch 1 completed\n".to_vec(),
                ),
                (
                    LogStream::Stderr,
                    b"Traceback (most recent call last):\ntorch.cuda.OutOfMemoryError\n".to_vec(),
                ),
            ],
            Some(1),
            Some(606),
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_008_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(NoopPaperAuditor),
            clock,
            config,
        )?;

        let status_before = runtime
            .workspace_status(
                RequestId::new("req_ws_1")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: None,
                    include_artifacts_tree: None,
                    include_repro_brief: None,
                    include_gpu_live: None,
                },
            )
            .await;
        assert_eq!(status_before.status, EnvelopeStatus::Ok);
        let ws_data = status_before.data.ok_or("missing workspace status data")?;
        assert!(!ws_data.auditor.available);
        assert_eq!(ws_data.auditor.auditor_id, NOOP_AUDITOR_ID);

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_modes_submit")?,
                sample_submit_input("oom_run", None),
            )
            .await;
        let exp_id = submit_env.data.ok_or("missing submit data")?.exp_id;
        let finished = runtime.wait_for_experiment(&exp_id).await?;
        assert_eq!(finished.status, ExperimentStatus::Failed);
        assert_eq!(finished.exit_code, Some(1));

        let search_env = runtime.query_log_and_metrics(
            RequestId::new("req_search")?,
            LogAndMetricsInput {
                exp_id: exp_id.clone(),
                mode: LogQueryMode::Search,
                query: Some("OutOfMemoryError".to_owned()),
                stream: Some(LogStream::Stderr),
                metric_names: None,
                cursor: None,
                limit: Some(10),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert_eq!(search_env.status, EnvelopeStatus::Ok);
        let search_data = search_env.data.ok_or("missing search data")?;
        assert!(search_data.compression.has_fatal_trace);
        assert!(
            search_data
                .log_lines
                .iter()
                .any(|line| line.text.contains("OutOfMemoryError"))
        );

        let metrics_env = runtime.query_log_and_metrics(
            RequestId::new("req_metrics")?,
            LogAndMetricsInput {
                exp_id: exp_id.clone(),
                mode: LogQueryMode::Metrics,
                query: None,
                stream: None,
                metric_names: Some(vec!["loss".to_owned()]),
                cursor: None,
                limit: Some(10),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert_eq!(metrics_env.status, EnvelopeStatus::Ok);
        let metrics_data = metrics_env.data.ok_or("missing metrics data")?;
        assert_eq!(metrics_data.metrics.len(), 1);
        assert_eq!(metrics_data.metrics[0].name, "loss");
        assert_eq!(metrics_data.metrics[0].value_f64, Some(1.5));

        let status_after = runtime
            .workspace_status(RequestId::new("req_ws_2")?, WorkspaceStatusInput::default())
            .await;
        let ws_after = status_after.data.ok_or("missing workspace status after")?;
        assert_eq!(ws_after.counts.failed, 1);
        assert_eq!(ws_after.recent_experiments.len(), 1);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn timed_out_execution_and_path_traversal_inputs_are_handled_cleanly() -> Result<(), Box<dyn Error>>
{
    run_async(async {
        let temp = TempWorkspace::new("timeout_and_validation")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::timed_out(Some(909)));
        let clock = Arc::new(FakeClock::new(1_700_000_009_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let mut bad_input = sample_submit_input("escape", None);
        bad_input.cwd_rel = Some("../../etc".to_owned());
        let bad_env = runtime
            .submit_experiment(RequestId::new("req_bad_path")?, bad_input)
            .await;
        assert_eq!(bad_env.status, EnvelopeStatus::Error);
        assert_eq!(
            bad_env.error.map(|e| e.code),
            Some(ErrorCode::PathTraversalDenied)
        );
        assert_eq!(executor.invocation_count(), 0);

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_timeout_1")?,
                sample_submit_input("slow_cmd", None),
            )
            .await;
        let exp_id = submit_env.data.ok_or("missing submit data")?.exp_id;
        let finished = runtime.wait_for_experiment(&exp_id).await?;
        assert_eq!(finished.status, ExperimentStatus::TimedOut);

        let status_env = runtime
            .control_experiment(
                RequestId::new("req_status_after_timeout")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id),
                    reason: None,
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(status_env.status, EnvelopeStatus::Ok);
        assert_eq!(
            status_env.data.and_then(|d| d.current_status),
            Some(ExperimentStatus::TimedOut)
        );
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn control_recover_orphans_action_and_retry_guards_work() -> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("control_guards")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"step=1 loss=0.1\n".to_vec())],
            Some(0),
            Some(303),
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_010_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_ok_run")?,
                sample_submit_input("ok_run", None),
            )
            .await;
        let ok_id = submit_env.data.ok_or("missing submit data")?.exp_id;
        let _ = runtime.wait_for_experiment(&ok_id).await?;

        let retry_succeeded = runtime
            .control_experiment(
                RequestId::new("req_retry_ok")?,
                ExpControlInput {
                    action: ControlAction::Retry,
                    exp_id: Some(ok_id),
                    reason: None,
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(retry_succeeded.status, EnvelopeStatus::Error);
        assert_eq!(
            retry_succeeded.error.map(|e| e.code),
            Some(ErrorCode::InvalidStateTransition)
        );

        let stale_id = ExperimentId::new("exp_stale_ctl")?;
        store.create_experiment(&NewExperiment {
            exp_id: stale_id.clone(),
            workspace_id: WorkspaceId::new("lab_ws")?,
            name: "stale_ctl".to_owned(),
            idempotency_key: None,
            command: vec!["python".to_owned(), "eval.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 60,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: 1_700_000_009_000,
        })?;
        store.transition_status(&StatusTransition {
            exp_id: stale_id.clone(),
            expected_from: ExperimentStatus::Queued,
            to_status: ExperimentStatus::Running,
            reason: "pre_crash".to_owned(),
            exit_code: None,
            os_pid: Some(55_555),
            now_ms: 1_700_000_009_100,
        })?;

        let recover_env = runtime
            .control_experiment(
                RequestId::new("req_recover_ctl")?,
                ExpControlInput {
                    action: ControlAction::RecoverOrphans,
                    exp_id: None,
                    reason: Some("manual_scan".to_owned()),
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(recover_env.status, EnvelopeStatus::Ok);
        let recover_data = recover_env.data.ok_or("missing recover data")?;
        assert_eq!(recover_data.recovered_exp_ids, vec![stale_id]);

        let ws_degraded = runtime
            .workspace_status(
                RequestId::new("req_ws_degraded")?,
                WorkspaceStatusInput::default(),
            )
            .await;
        assert_eq!(ws_degraded.status, EnvelopeStatus::Degraded);
        assert_eq!(ws_degraded.data.map(|d| d.counts.orphaned), Some(1));

        runtime.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn query_log_and_metrics_cursor_and_validation_work() -> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("cursor_val")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![
                (LogStream::Stdout, b"chunk 00001 line\n".to_vec()),
                (LogStream::Stdout, b"chunk 00002 line\n".to_vec()),
                (LogStream::Stdout, b"chunk 00003 line\n".to_vec()),
            ],
            Some(0),
            Some(404),
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_011_000));
        let config = make_config(temp.path.clone(), false, 1_000)?.with_stream_flush_bytes(17);

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_cur_submit")?,
                sample_submit_input("cursor_run", None),
            )
            .await;
        let exp_id = submit_env.data.ok_or("missing submit data")?.exp_id;
        let _ = runtime.wait_for_experiment(&exp_id).await?;

        let paged = runtime.query_log_and_metrics(
            RequestId::new("req_cur_page")?,
            LogAndMetricsInput {
                exp_id: exp_id.clone(),
                mode: LogQueryMode::Tail,
                query: None,
                stream: None,
                metric_names: None,
                cursor: Some(siftrun_core::encode_seq_cursor(1)),
                limit: Some(10),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert_eq!(paged.status, EnvelopeStatus::Ok);
        let paged_data = paged.data.ok_or("missing paged data")?;
        assert_eq!(paged_data.log_lines.len(), 2);
        assert_eq!(paged_data.log_lines[0].seq, 2);
        assert_eq!(paged_data.log_lines[1].seq, 3);

        let empty_search = runtime.query_log_and_metrics(
            RequestId::new("req_bad_search")?,
            LogAndMetricsInput {
                exp_id,
                mode: LogQueryMode::Search,
                query: Some("   ".to_owned()),
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(10),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert_eq!(empty_search.status, EnvelopeStatus::Error);
        assert_eq!(
            empty_search.error.map(|e| e.code),
            Some(ErrorCode::InvalidInput)
        );
        Ok::<(), Box<dyn Error>>(())
    })?
}

fn seed_experiment_for_summary_test(
    store: &InMemoryStore,
    exp_id: &ExperimentId,
    name: &str,
) -> Result<(), Box<dyn Error>> {
    store.create_experiment(&NewExperiment {
        exp_id: exp_id.clone(),
        workspace_id: WorkspaceId::new("lab_ws")?,
        name: name.to_owned(),
        idempotency_key: None,
        command: vec!["python".to_owned(), "train.py".to_owned()],
        cwd_rel: ".".to_owned(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 60,
        attempt_number: 1,
        parent_exp_id: None,
        created_at_ms: 1_700_000_050_000,
    })?;
    Ok(())
}

#[test]
fn summary_prioritizes_fatal_stderr_and_anomalies_within_4kb_envelope() -> Result<(), Box<dyn Error>>
{
    let temp = TempWorkspace::new("summary_fatal_priority")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(710)));
    let clock = Arc::new(FakeClock::new(1_700_000_050_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_summary_fatal_001")?;
    seed_experiment_for_summary_test(&store, &exp_id, "ddp_nccl_crash")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_summary_fatal_001.raw.log")?;

    for seq in 1..=25u64 {
        let mut block = String::new();
        for row in 0..8u64 {
            block.push_str(&format!(
                "[rank0]: prefetch batch {} took 1.2ms payload={}\n",
                seq * 10 + row,
                "A".repeat(48)
            ));
        }
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_id.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: block.len() * 8,
            compacted_bytes: block.len(),
            raw_line_count: 64,
            compacted_line_count: 8,
            has_fatal_trace: false,
            content_text: block,
            artifact_ref: Some(artifact_ref.clone()),
            created_at_ms: 1_700_000_050_000 + i64::try_from(seq)?,
        })?;
    }

    let anomaly_stdout = "[rank0]: Epoch 2/3 | Step 250 | train/loss: NaN | grad_norm: inf\n";
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stdout,
        seq: 26,
        raw_bytes: anomaly_stdout.len(),
        compacted_bytes: anomaly_stdout.len(),
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: false,
        content_text: anomaly_stdout.to_owned(),
        artifact_ref: Some(artifact_ref.clone()),
        created_at_ms: 1_700_000_050_100,
    })?;

    let mut recorded_metrics = Vec::new();
    for step in 1..=2i64 {
        for idx in 0..16u32 {
            recorded_metrics.push(ExtractedMetric::from_f64(
                format!("metric_{idx:02}"),
                Some(step * 100),
                Some(step),
                f64::from(idx) + (step as f64) * 0.25,
                None,
                false,
            ));
        }
    }
    recorded_metrics.push(ExtractedMetric::from_f64(
        "train/loss",
        Some(250),
        Some(2),
        f64::NAN,
        None,
        true,
    ));
    recorded_metrics.push(ExtractedMetric::from_f64(
        "grad_norm",
        Some(250),
        Some(2),
        f64::INFINITY,
        None,
        true,
    ));
    store.record_metrics(&exp_id, 26, 1_700_000_050_100, &recorded_metrics)?;

    let fatal_stderr = concat!(
        "[rank0]:[E ProcessGroupNCCL.cpp:1289] [Rank 0] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=42, OpType=ALLREDUCE) ran for 1800000 milliseconds\n",
        "slurmstepd: error: *** JOB 984122 ON gpu-node-07 CANCELLED AT 2026-12-30T11:10:00 DUE TO TIME LIMIT ***\n",
        "slurmstepd: error: Detected 1 oom_kill event in StepId=984122.0. Some of the step tasks have been OOM Killed.\n",
        "RuntimeError: NCCL communicator was aborted on rank 0.\n",
        "torch.cuda.OutOfMemoryError: CUDA out of memory.\n"
    );
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 27,
        raw_bytes: fatal_stderr.len(),
        compacted_bytes: fatal_stderr.len(),
        raw_line_count: 5,
        compacted_line_count: 5,
        has_fatal_trace: true,
        content_text: fatal_stderr.to_owned(),
        artifact_ref: Some(artifact_ref),
        created_at_ms: 1_700_000_050_200,
    })?;

    let bounded_summary = runtime.query_log_and_metrics_json(
        RequestId::new("req_summary_fatal_1")?,
        LogAndMetricsInput {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(100),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded_summary.len() <= MAX_ENVELOPE_BYTES);

    let parsed: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(bounded_summary.as_str())?;
    assert_eq!(parsed.status, EnvelopeStatus::Ok);
    let data = parsed.data.ok_or("missing summary data")?;
    assert!(data.compression.has_fatal_trace);
    assert_eq!(data.anomalies_detected, 2);
    assert!(data.metrics.len() <= 12);
    assert_eq!(data.metrics.len(), 12);
    assert!(data.metrics[0].is_anomaly);
    assert!(data.metrics[1].is_anomaly);
    assert_eq!(data.metrics[0].name, "train/loss");
    assert_eq!(data.metrics[0].special_value, Some(MetricSpecialValue::Nan));
    assert_eq!(data.metrics[1].name, "grad_norm");
    assert_eq!(
        data.metrics[1].special_value,
        Some(MetricSpecialValue::PosInf)
    );

    let combined_lines = data
        .log_lines
        .iter()
        .map(|line| line.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(combined_lines.contains("Watchdog caught collective operation timeout"));
    assert!(combined_lines.contains("DUE TO TIME LIMIT"));
    assert!(combined_lines.contains("oom_kill"));
    assert!(combined_lines.contains("RuntimeError: NCCL communicator"));
    assert!(combined_lines.contains("CUDA out of memory"));

    let first_stdout_pos = data
        .log_lines
        .iter()
        .position(|line| line.stream == LogStream::Stdout);
    let last_stderr_pos = data
        .log_lines
        .iter()
        .rposition(|line| line.stream == LogStream::Stderr);
    if let (Some(stdout_idx), Some(stderr_idx)) = (first_stdout_pos, last_stderr_pos) {
        assert!(stderr_idx < stdout_idx);
    }

    let full_metrics_env = runtime.query_log_and_metrics(
        RequestId::new("req_full_metrics_1")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Metrics,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(100),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(full_metrics_env.status, EnvelopeStatus::Ok);
    let full_metrics_data = full_metrics_env.data.ok_or("missing full metrics data")?;
    assert_eq!(full_metrics_data.metrics.len(), 34);
    assert_eq!(full_metrics_data.anomalies_detected, 2);
    Ok(())
}

#[test]
fn summary_normal_healthy_run_returns_concise_tail_and_latest_metrics_within_4kb()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("summary_healthy")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(711)));
    let clock = Arc::new(FakeClock::new(1_700_000_060_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_summary_healthy_001")?;
    seed_experiment_for_summary_test(&store, &exp_id, "healthy_train")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_summary_healthy_001.raw.log")?;

    for seq in 1..=80u64 {
        let text = format!("Epoch 1 | Step {seq} | train/loss=0.{seq:03} | status=healthy\n");
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_id.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text,
            artifact_ref: Some(artifact_ref.clone()),
            created_at_ms: 1_700_000_060_000 + i64::try_from(seq)?,
        })?;
    }

    let mut metrics = Vec::new();
    for step in [10i64, 50i64, 80i64] {
        for idx in 0..15u32 {
            metrics.push(ExtractedMetric::from_f64(
                format!("m_{idx:02}"),
                Some(step),
                Some(1),
                (step as f64) + f64::from(idx) * 0.1,
                None,
                false,
            ));
        }
    }
    store.record_metrics(&exp_id, 80, 1_700_000_060_100, &metrics)?;

    let bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_summary_healthy")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(50),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded.len() <= MAX_ENVELOPE_BYTES);

    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    assert_eq!(parsed.status, EnvelopeStatus::Ok);
    let data = parsed.data.ok_or("missing healthy summary data")?;
    assert_eq!(data.anomalies_detected, 0);
    assert_eq!(data.metrics.len(), 12);

    let mut seen_names = HashSet::new();
    for item in &data.metrics {
        assert!(!item.is_anomaly);
        assert!(seen_names.insert(item.name.clone()));
        assert_eq!(item.step, Some(80));
    }

    let last_line = data
        .log_lines
        .last()
        .ok_or("expected non-empty summary tail lines")?;
    assert!(last_line.text.contains("Step 80"));
    assert_eq!(last_line.seq, 80);
    Ok(())
}

#[test]
fn summary_preserves_earlier_fatal_stderr_after_many_trailing_stdout_chunks()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("summary_early_stderr")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(712)));
    let clock = Arc::new(FakeClock::new(1_700_000_070_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_summary_early_err")?;
    seed_experiment_for_summary_test(&store, &exp_id, "early_stderr_then_noise")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_summary_early_err.raw.log")?;

    let err_text = "RuntimeError: NCCL communicator failed on rank 3\n";
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: err_text.len(),
        compacted_bytes: err_text.len(),
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: true,
        content_text: err_text.to_owned(),
        artifact_ref: Some(artifact_ref.clone()),
        created_at_ms: 1_700_000_070_001,
    })?;

    for seq in 2..=125u64 {
        let noise = format!("teardown cleanup line {seq}\n");
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_id.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: noise.len(),
            compacted_bytes: noise.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: noise,
            artifact_ref: Some(artifact_ref.clone()),
            created_at_ms: 1_700_000_070_000 + i64::try_from(seq)?,
        })?;
    }

    let bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_summary_early_err")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded.len() <= MAX_ENVELOPE_BYTES);

    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    let data = parsed.data.ok_or("missing early stderr summary data")?;
    let first_line = data
        .log_lines
        .first()
        .ok_or("expected fatal stderr line first")?;
    assert_eq!(first_line.stream, LogStream::Stderr);
    assert!(first_line.text.contains("RuntimeError: NCCL communicator"));
    Ok(())
}

#[test]
fn summary_counts_all_anomalies_above_cap_and_respects_stream_filter() -> Result<(), Box<dyn Error>>
{
    let temp = TempWorkspace::new("summary_anomalies_stream")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(713)));
    let clock = Arc::new(FakeClock::new(1_700_000_080_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_summary_anom_stream")?;
    seed_experiment_for_summary_test(&store, &exp_id, "many_anomalies")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_summary_anom_stream.raw.log")?;

    let stdout_tb = concat!(
        "training step 1 ok\n",
        "Traceback (most recent call last):\n",
        "  File \"train.py\", line 42, in main\n",
        "ValueError: invalid tensor shape\n"
    );
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stdout,
        seq: 1,
        raw_bytes: stdout_tb.len(),
        compacted_bytes: stdout_tb.len(),
        raw_line_count: 4,
        compacted_line_count: 4,
        has_fatal_trace: true,
        content_text: stdout_tb.to_owned(),
        artifact_ref: Some(artifact_ref.clone()),
        created_at_ms: 1_700_000_080_001,
    })?;
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 2,
        raw_bytes: 32,
        compacted_bytes: 32,
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: true,
        content_text: "FATAL: stderr only message\n".to_owned(),
        artifact_ref: Some(artifact_ref),
        created_at_ms: 1_700_000_080_002,
    })?;

    let mut metrics = Vec::new();
    for step in 1..=15i64 {
        metrics.push(ExtractedMetric::from_f64(
            if step == 15 { "grad_norm" } else { "loss" },
            Some(step),
            Some(1),
            f64::NAN,
            None,
            true,
        ));
    }
    for step in 1..=10i64 {
        metrics.push(ExtractedMetric::from_f64(
            "lr",
            Some(step),
            Some(1),
            1e-4,
            None,
            false,
        ));
    }
    store.record_metrics(&exp_id, 1, 1_700_000_080_003, &metrics)?;

    let bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_summary_anom_stream")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: Some(LogStream::Stdout),
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded.len() <= MAX_ENVELOPE_BYTES);

    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    let data = parsed.data.ok_or("missing filtered summary data")?;
    assert_eq!(data.anomalies_detected, 15);
    assert_eq!(data.metrics.len(), 12);
    assert!(data.metrics.iter().all(|m| m.is_anomaly));
    assert!(data.metrics.iter().any(|m| m.name == "grad_norm"));
    assert!(data.metrics.iter().any(|m| m.name == "loss"));
    assert!(
        data.log_lines
            .iter()
            .all(|line| line.stream == LogStream::Stdout)
    );
    assert!(
        data.log_lines
            .iter()
            .any(|line| line.text.contains("ValueError: invalid tensor shape"))
    );
    Ok(())
}

#[test]
fn stream_framing_preserves_split_json_metrics_and_multibyte_utf8_across_pipe_boundaries()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("split_boundary_utf8")?;
        let store = Arc::new(InMemoryStore::new());
        let clock = Arc::new(FakeClock::new(1_700_000_090_000));

        let mut steps: Vec<(LogStream, Vec<u8>, i64)> = Vec::new();
        for idx in 1..=10i64 {
            let line = format!(
                "{{\"step\": {}, \"epoch\": 1, \"eval_f1\": {:.2}, \"loss\": {:.2}}}\n",
                idx * 10,
                0.70 + (idx as f64) * 0.02,
                1.50 - (idx as f64) * 0.10
            );
            let split_at = 27;
            steps.push((LogStream::Stdout, line.as_bytes()[..split_at].to_vec(), 250));
            steps.push((LogStream::Stderr, b"stderr note ".to_vec(), 10));
            steps.push((LogStream::Stdout, line.as_bytes()[split_at..].to_vec(), 250));
            steps.push((LogStream::Stderr, format!("rank={idx}\n").into_bytes(), 10));
        }

        let utf8_line = "进度██±μ完成🚀 status=ok\n";
        let utf8_bytes = utf8_line.as_bytes();
        for byte_chunk in utf8_bytes.chunks(2) {
            steps.push((LogStream::Stdout, byte_chunk.to_vec(), 250));
        }

        let executor = Arc::new(FakeExecutor::completing_with_clock_steps(
            steps,
            Arc::clone(&clock),
            Some(0),
            Some(9101),
        ));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(JsonCompactingLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_split_utf8")?,
                sample_submit_input("split_boundary_run", None),
            )
            .await;
        let exp_id = submit_env.data.ok_or("missing submit data")?.exp_id;
        let finished = runtime.wait_for_experiment(&exp_id).await?;
        assert_eq!(finished.status, ExperimentStatus::Succeeded);

        let f1_metrics = store.query_metrics(&MetricQuery {
            exp_id: exp_id.clone(),
            names: Some(vec!["eval_f1".to_owned()]),
            limit: 50,
        })?;
        assert_eq!(f1_metrics.len(), 10);
        let loss_metrics = store.query_metrics(&MetricQuery {
            exp_id: exp_id.clone(),
            names: Some(vec!["loss".to_owned()]),
            limit: 50,
        })?;
        assert_eq!(loss_metrics.len(), 10);

        let stdout_chunks =
            store.list_log_chunks(&exp_id, Some(LogStream::Stdout), None, 100, false)?;
        let combined_stdout: String = stdout_chunks
            .iter()
            .map(|c| c.content_text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!combined_stdout.contains('\u{FFFD}'));
        assert!(combined_stdout.contains("进度██±μ完成🚀 status=ok"));
        assert!(!combined_stdout.contains("stderr note"));

        let stderr_chunks =
            store.list_log_chunks(&exp_id, Some(LogStream::Stderr), None, 100, false)?;
        let combined_stderr: String = stderr_chunks
            .iter()
            .map(|c| c.content_text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(combined_stderr.contains("stderr note rank=1"));
        assert!(combined_stderr.contains("stderr note rank=10"));
        assert!(!combined_stderr.contains("eval_f1"));

        let mut coalescer = StreamCoalescer::new(16, 200);
        let long_utf8_no_nl = "进度██±μ完成🚀进度██±μ完成🚀";
        let mut emitted = Vec::new();
        for piece in long_utf8_no_nl.as_bytes().chunks(7) {
            for frame in coalescer.push(piece, 1_000) {
                let decoded = std::str::from_utf8(&frame)?;
                assert!(!decoded.contains('\u{FFFD}'));
                emitted.push(decoded.to_owned());
            }
        }
        if let Some(tail) = coalescer.finish() {
            emitted.push(std::str::from_utf8(&tail)?.to_owned());
        }
        assert_eq!(emitted.concat(), long_utf8_no_nl);

        let mut invalid_coalescer = StreamCoalescer::new(16, 200);
        let mut mixed = vec![b'x'; 10];
        mixed.extend_from_slice(&[0xFF, 0xFE]);
        mixed.extend_from_slice("完成".as_bytes());
        let first_frames = invalid_coalescer.push(&mixed[..17], 1_000);
        assert_eq!(first_frames.len(), 1);
        let second_frames = invalid_coalescer.push(&mixed[17..], 1_000);
        let tail = invalid_coalescer.finish();
        let mut reconstructed = Vec::new();
        for f in first_frames.into_iter().chain(second_frames).chain(tail) {
            reconstructed.extend_from_slice(&f);
        }
        assert_eq!(reconstructed, mixed);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn stream_framing_64kib_vs_16kib_comparison_reduces_chunks_and_preserves_high_compaction()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let mut bulk_raw = String::with_capacity(270_000);
        for iter in 1..=3_200u32 {
            bulk_raw.push_str(&format!(
                "[rank0]: warmup calibration iter {iter:04} lr_scale=1.0000 note=alpha_{iter:04}\n"
            ));
        }
        let bulk_bytes = bulk_raw.into_bytes();
        let pipe_chunks: Vec<(LogStream, Vec<u8>)> = bulk_bytes
            .chunks(4_096)
            .map(|slice| (LogStream::Stdout, slice.to_vec()))
            .collect();

        let run_with_threshold = |tag: &'static str, flush_bytes: usize| {
            let pipe_chunks = pipe_chunks.clone();
            let bulk_bytes = bulk_bytes.clone();
            async move {
                let temp = TempWorkspace::new(tag)?;
                let store = Arc::new(InMemoryStore::new());
                let executor = Arc::new(FakeExecutor::completing(pipe_chunks, Some(0), Some(9102)));
                let clock = Arc::new(FakeClock::new(1_700_000_095_000));
                let config = make_config(temp.path.clone(), false, 1_000)?
                    .with_stream_flush_bytes(flush_bytes);
                let runtime = WorkerRuntime::new(
                    Arc::clone(&store) as Arc<dyn ExperimentStore>,
                    executors_from_iter([
                        Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>
                    ]),
                    Arc::new(JsonCompactingLogProcessor),
                    Arc::new(PassingAuditorStub::new()),
                    clock,
                    config,
                )?;
                let submit_env = runtime
                    .submit_experiment(
                        RequestId::new(format!("req_{tag}"))?,
                        sample_submit_input(tag, None),
                    )
                    .await;
                let exp_id = submit_env.data.ok_or("missing submit data")?.exp_id;
                let finished = runtime.wait_for_experiment(&exp_id).await?;
                assert_eq!(finished.status, ExperimentStatus::Succeeded);
                let chunks = store.list_log_chunks(&exp_id, None, None, 1_000, false)?;
                let stats = store.log_compression_stats(&exp_id)?;
                let raw_path = temp
                    .path
                    .join(".siftrun/artifacts")
                    .join(format!("{}.raw.log", exp_id.as_str()));
                let persisted_raw = std::fs::read(&raw_path)?;
                assert_eq!(persisted_raw, bulk_bytes);
                Ok::<(usize, f64, u64), Box<dyn Error>>((
                    chunks.len(),
                    stats.compression_ratio,
                    stats.compacted_bytes,
                ))
            }
        };

        let (chunks_16k, ratio_16k, compacted_16k) = run_with_threshold("cmp_16k", 16_384).await?;
        let (chunks_64k, ratio_64k, compacted_64k) = run_with_threshold("cmp_64k", 65_536).await?;

        assert_eq!(chunks_16k, 14);
        assert_eq!(chunks_64k, 4);
        assert_eq!(compacted_16k, 2_170);
        assert_eq!(compacted_64k, 620);
        assert!(chunks_64k * 3 <= chunks_16k);
        assert!(ratio_16k >= 0.99);
        assert!(ratio_64k >= 0.997);
        assert!(compacted_64k < compacted_16k);

        let temp_flushed = TempWorkspace::new("flushed_250")?;
        let store_flushed = Arc::new(InMemoryStore::new());
        let clock_flushed = Arc::new(FakeClock::new(1_700_000_096_000));
        let mut flushed_steps = Vec::with_capacity(250);
        for idx in 1..=250u32 {
            flushed_steps.push((
                LogStream::Stdout,
                format!("step={idx} loss=0.5000 status=running_batch_{idx:03}\n").into_bytes(),
                0,
            ));
        }
        let exec_flushed = Arc::new(FakeExecutor::completing_with_clock_steps(
            flushed_steps,
            Arc::clone(&clock_flushed),
            Some(0),
            Some(9103),
        ));
        let runtime_flushed = WorkerRuntime::new(
            Arc::clone(&store_flushed) as Arc<dyn ExperimentStore>,
            executors_from_iter([
                Arc::clone(&exec_flushed) as Arc<dyn siftrun_core::CommandExecutor>
            ]),
            Arc::new(JsonCompactingLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock_flushed,
            make_config(temp_flushed.path.clone(), false, 1_000)?,
        )?;
        let submit_flushed = runtime_flushed
            .submit_experiment(
                RequestId::new("req_flushed_250")?,
                sample_submit_input("flushed_250_run", None),
            )
            .await;
        let exp_flushed = submit_flushed
            .data
            .ok_or("missing flushed submit data")?
            .exp_id;
        let finished_flushed = runtime_flushed.wait_for_experiment(&exp_flushed).await?;
        assert_eq!(finished_flushed.status, ExperimentStatus::Succeeded);

        let flushed_chunks = store_flushed.list_log_chunks(&exp_flushed, None, None, 100, false)?;
        let flushed_stats = store_flushed.log_compression_stats(&exp_flushed)?;
        assert!(flushed_chunks.len() <= 5);
        assert_eq!(flushed_chunks.len(), 1);
        assert!(flushed_stats.compression_ratio >= 0.85);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn streaming_sink_finish_flushes_trailing_partial_line_metrics_and_artifact_before_terminal_status()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("finish_ordering")?;
        let inner_store = Arc::new(InMemoryStore::new());
        let observing_store = Arc::new(ObservingTerminalStore::new(
            Arc::clone(&inner_store),
            temp.path.clone(),
        ));
        let raw_payload =
            b"warmup line ok\n{\"step\": 99, \"epoch\": 3, \"eval_f1\": 0.91, \"loss\": 0.21}"
                .to_vec();
        let executor = Arc::new(FakeExecutor::completing(
            vec![
                (LogStream::Stdout, raw_payload[..28].to_vec()),
                (LogStream::Stdout, raw_payload[28..].to_vec()),
            ],
            Some(0),
            Some(9104),
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_097_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&observing_store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(JsonCompactingLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_finish_order")?,
                sample_submit_input("finish_order_run", None),
            )
            .await;
        let exp_id = submit_env.data.ok_or("missing submit data")?.exp_id;
        let finished = runtime.wait_for_experiment(&exp_id).await?;
        assert_eq!(finished.status, ExperimentStatus::Succeeded);

        let snapshots = observing_store.snapshots();
        assert_eq!(snapshots.len(), 1);
        let snap = &snapshots[0];
        assert_eq!(snap.to_status, ExperimentStatus::Succeeded);
        assert_eq!(snap.chunks.len(), 1);
        assert!(snap.chunks[0].content_text.contains("\"eval_f1\": 0.91"));
        assert!(
            snap.metrics
                .iter()
                .any(|m| m.name == "eval_f1" && m.step == Some(99) && m.value_f64 == Some(0.91))
        );
        assert_eq!(
            snap.raw_artifact_bytes.as_deref(),
            Some(raw_payload.as_slice())
        );
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn stream_framing_200ms_interval_flushes_complete_lines_only_and_holds_partial_tail()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("interval_200ms")?;
        let store = Arc::new(InMemoryStore::new());
        let clock = Arc::new(FakeClock::new(1_700_000_098_000));
        let steps = vec![
            (LogStream::Stdout, b"line 1 ok\n".to_vec(), 0),
            (
                LogStream::Stdout,
                b"line 2 ok\n{\"step\": 42, ".to_vec(),
                100,
            ),
            (LogStream::Stdout, b"\"loss\": 0.125".to_vec(), 150),
            (LogStream::Stdout, b", \"eval_f1\": 0.88}\n".to_vec(), 50),
        ];
        let executor = Arc::new(FakeExecutor::completing_with_clock_steps(
            steps,
            Arc::clone(&clock),
            Some(0),
            Some(9105),
        ));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(JsonCompactingLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_interval_200")?,
                sample_submit_input("interval_200_run", None),
            )
            .await;
        let exp_id = submit_env.data.ok_or("missing submit data")?.exp_id;
        let finished = runtime.wait_for_experiment(&exp_id).await?;
        assert_eq!(finished.status, ExperimentStatus::Succeeded);

        let chunks = store.list_log_chunks(&exp_id, Some(LogStream::Stdout), None, 20, false)?;
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].content_text.contains("line 1 ok"));
        assert!(chunks[0].content_text.contains("line 2 ok"));
        assert!(!chunks[0].content_text.contains("\"step\": 42"));
        assert!(chunks[1].content_text.contains("\"eval_f1\": 0.88"));

        let metrics = store.query_metrics(&MetricQuery {
            exp_id,
            names: Some(vec!["eval_f1".to_owned()]),
            limit: 10,
        })?;
        assert_eq!(metrics.len(), 1);
        assert_eq!(metrics[0].step, Some(42));
        assert_eq!(metrics[0].value_f64, Some(0.88));
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn search_mode_long_chunk_returns_matching_lines_first_within_limit_and_4kb_budget()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("search_long_chunk")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(9106)));
    let clock = Arc::new(FakeClock::new(1_700_000_099_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_search_long_chunk_001")?;
    seed_experiment_for_summary_test(&store, &exp_id, "long_chunk_search")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_search_long_chunk_001.raw.log")?;

    let mut content = String::new();
    for iter in 1..=168u32 {
        content.push_str(&format!(
            "[rank0]: warmup calibration iter {iter} lr_scale=1.0000 note=alpha_{iter}\n"
        ));
    }
    content.push_str("[rank0]: entering collective allreduce barrier\n");
    content.push_str(
        "[rank0]:[E ProcessGroupNCCL.cpp:1289] [Rank 0] Watchdog caught collective operation timeout\n",
    );
    content.push_str("[rank0]: RuntimeError: NCCL communicator aborted\n");
    for iter in 172..=177u32 {
        content.push_str(&format!("[rank0]: recovery step {iter} status=retrying\n"));
    }
    content.push_str("[rank0]: Epoch 2/3 | Step 250 | train/loss: NaN | grad_norm: inf\n");
    for iter in 179..=182u32 {
        content.push_str(&format!("[rank0]: checkpoint flush {iter} pending\n"));
    }
    content.push_str(
        "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.00 GiB on device 0\n",
    );
    content.push_str("[rank0]: teardown exit code 1\n");

    let long_oom_line = format!(
        "[rank0]: prefix={} torch.cuda.OutOfMemoryError: late_token_match_visible",
        "P".repeat(1_400)
    );
    content.push_str(&long_oom_line);
    content.push('\n');

    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stdout,
        seq: 1,
        raw_bytes: content.len(),
        compacted_bytes: content.len(),
        raw_line_count: content.lines().count(),
        compacted_line_count: content.lines().count(),
        has_fatal_trace: true,
        content_text: content,
        artifact_ref: Some(artifact_ref),
        created_at_ms: 1_700_000_099_100,
    })?;

    let oom_json = runtime.query_log_and_metrics_json(
        RequestId::new("req_search_oom")?,
        LogAndMetricsInput {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Search,
            query: Some("OutOfMemoryError".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(5),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(oom_json.len() <= MAX_ENVELOPE_BYTES);
    let oom_env: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(oom_json.as_str())?;
    let oom_data = oom_env.data.ok_or("missing oom search data")?;
    assert!(!oom_data.log_lines.is_empty());
    assert!(oom_data.log_lines.len() <= 5);
    assert!(oom_data.log_lines[0].text.contains("OutOfMemoryError"));
    assert!(
        oom_data
            .log_lines
            .iter()
            .any(|l| l.text.contains("late_token_match_visible"))
    );
    assert!(
        !oom_data
            .log_lines
            .iter()
            .any(|l| l.text.contains("warmup calibration iter 1 "))
    );

    let nan_json = runtime.query_log_and_metrics_json(
        RequestId::new("req_search_nan")?,
        LogAndMetricsInput {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Search,
            query: Some("train/loss NaN".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(5),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(nan_json.len() <= MAX_ENVELOPE_BYTES);
    let nan_env: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(nan_json.as_str())?;
    let nan_data = nan_env.data.ok_or("missing nan search data")?;
    assert!(!nan_data.log_lines.is_empty());
    assert!(nan_data.log_lines.len() <= 5);
    assert!(nan_data.log_lines[0].text.contains("train/loss: NaN"));

    let nccl_json = runtime.query_log_and_metrics_json(
        RequestId::new("req_search_nccl")?,
        LogAndMetricsInput {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Search,
            query: Some("NCCL timeout".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(5),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(nccl_json.len() <= MAX_ENVELOPE_BYTES);
    let nccl_env: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(nccl_json.as_str())?;
    let nccl_data = nccl_env.data.ok_or("missing nccl search data")?;
    assert!(!nccl_data.log_lines.is_empty());
    assert!(nccl_data.log_lines.len() <= 5);
    assert!(nccl_data.log_lines[0].text.contains("ProcessGroupNCCL"));
    assert!(nccl_data.log_lines[0].text.contains("timeout"));

    let phrase_json = runtime.query_log_and_metrics_json(
        RequestId::new("req_search_phrase")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Search,
            query: Some("\"CUDA out of memory\"".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(5),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(phrase_json.len() <= MAX_ENVELOPE_BYTES);
    let phrase_env: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(phrase_json.as_str())?;
    let phrase_data = phrase_env.data.ok_or("missing phrase search data")?;
    assert!(!phrase_data.log_lines.is_empty());
    assert!(phrase_data.log_lines[0].text.contains("CUDA out of memory"));
    Ok(())
}

#[test]
fn cross_chunk_dedup_persists_constant_uncoordinated_metrics_once_and_preserves_changes_and_coords()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("cross_chunk_dedup")?;
        let store = Arc::new(InMemoryStore::new());
        let clock = Arc::new(FakeClock::new(1_700_000_110_000));

        let mut constant_chunks = Vec::new();
        for idx in 1..=25u32 {
            let line = format!(
                "[rank0]: heartbeat iter={idx:03} pad={} latency=1.2ms cache_hit=0.99\n",
                "x".repeat(80)
            );
            constant_chunks.push((LogStream::Stdout, line.into_bytes()));
        }

        let mut mixed_chunks = Vec::new();
        mixed_chunks.push((
            LogStream::Stdout,
            format!(
                "[rank0]: init pad={} latency=1.2ms cache_hit=0.99\nstep=10 loss=1.50\n",
                "a".repeat(60)
            )
            .into_bytes(),
        ));
        for idx in 2..=11u32 {
            mixed_chunks.push((
                LogStream::Stdout,
                format!(
                    "[rank0]: steady iter={idx:02} pad={} latency=1.2ms cache_hit=0.99\n",
                    "b".repeat(80)
                )
                .into_bytes(),
            ));
        }
        mixed_chunks.push((
            LogStream::Stdout,
            format!(
                "[rank0]: drift_up pad={} latency=1.5ms cache_hit=0.99\n",
                "c".repeat(80)
            )
            .into_bytes(),
        ));
        mixed_chunks.push((
            LogStream::Stdout,
            format!(
                "[rank0]: drift_hold pad={} latency=1.5ms cache_hit=0.99\n",
                "d".repeat(80)
            )
            .into_bytes(),
        ));
        mixed_chunks.push((
            LogStream::Stdout,
            format!(
                "[rank0]: drift_back pad={} latency=1.2ms cache_hit=0.99\n",
                "e".repeat(80)
            )
            .into_bytes(),
        ));
        mixed_chunks.push((
            LogStream::Stdout,
            format!(
                "[rank0]: unit_change pad={} latency=1.2s cache_hit=0.99\n",
                "f".repeat(80)
            )
            .into_bytes(),
        ));
        mixed_chunks.push((
            LogStream::Stdout,
            format!(
                "[rank0]: anomaly_nan_1 pad={} latency=NaN cache_hit=0.99\n",
                "g".repeat(80)
            )
            .into_bytes(),
        ));
        mixed_chunks.push((
            LogStream::Stdout,
            format!(
                "[rank0]: anomaly_nan_2 pad={} latency=NaN cache_hit=0.99\n",
                "h".repeat(80)
            )
            .into_bytes(),
        ));
        mixed_chunks.push((
            LogStream::Stdout,
            format!(
                "[rank0]: anomaly_inf pad={} latency=inf cache_hit=0.99\n",
                "i".repeat(80)
            )
            .into_bytes(),
        ));
        mixed_chunks.push((
            LogStream::Stdout,
            format!(
                "[rank0]: coord_step_repeat pad={} step=10 loss=1.50\n",
                "j".repeat(80)
            )
            .into_bytes(),
        ));
        mixed_chunks.push((
            LogStream::Stdout,
            format!(
                "[rank0]: coord_epoch_1 pad={} epoch=2 acc=0.88\n",
                "k".repeat(80)
            )
            .into_bytes(),
        ));
        mixed_chunks.push((
            LogStream::Stdout,
            format!(
                "[rank0]: coord_epoch_2 pad={} epoch=2 acc=0.88\n",
                "m".repeat(80)
            )
            .into_bytes(),
        ));

        let mut routes = HashMap::new();
        routes.insert(
            "constant".to_owned(),
            FakeRouteOutcome {
                chunks: constant_chunks,
                exit_code: Some(0),
                os_pid: Some(9201),
            },
        );
        routes.insert(
            "mixed".to_owned(),
            FakeRouteOutcome {
                chunks: mixed_chunks,
                exit_code: Some(0),
                os_pid: Some(9202),
            },
        );
        let executor = Arc::new(FakeExecutor::routed_by_env("DEDUP_SCENARIO", routes));
        let config = make_config(temp.path.clone(), false, 1_000)?.with_stream_flush_bytes(160);

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(UncoordMetricLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let mut const_input = sample_submit_input("const_25_chunks", None);
        const_input
            .env
            .insert("DEDUP_SCENARIO".to_owned(), "constant".to_owned());
        let const_submit = runtime
            .submit_experiment(RequestId::new("req_dedup_const")?, const_input)
            .await;
        let const_exp_id = const_submit.data.ok_or("missing const submit data")?.exp_id;
        let const_done = runtime.wait_for_experiment(&const_exp_id).await?;
        assert_eq!(const_done.status, ExperimentStatus::Succeeded);

        let const_stored_chunks = store.list_log_chunks(&const_exp_id, None, None, 100, false)?;
        assert!(const_stored_chunks.len() >= 20);
        assert_eq!(const_stored_chunks.len(), 25);

        let const_metrics = store.query_metrics(&MetricQuery {
            exp_id: const_exp_id,
            names: None,
            limit: 100,
        })?;
        assert_eq!(const_metrics.len(), 2);
        assert_eq!(const_metrics[0].name, "latency");
        assert_eq!(const_metrics[0].value_f64, Some(1.2));
        assert_eq!(const_metrics[0].unit.as_deref(), Some("ms"));
        assert_eq!(const_metrics[1].name, "cache_hit");
        assert_eq!(const_metrics[1].value_f64, Some(0.99));
        assert_eq!(store.record_metrics_call_count(), 1);

        let mut mixed_input = sample_submit_input("mixed_transitions", None);
        mixed_input
            .env
            .insert("DEDUP_SCENARIO".to_owned(), "mixed".to_owned());
        let mixed_submit = runtime
            .submit_experiment(RequestId::new("req_dedup_mixed")?, mixed_input)
            .await;
        let mixed_exp_id = mixed_submit.data.ok_or("missing mixed submit data")?.exp_id;
        let mixed_done = runtime.wait_for_experiment(&mixed_exp_id).await?;
        assert_eq!(mixed_done.status, ExperimentStatus::Succeeded);

        let mixed_stored_chunks = store.list_log_chunks(&mixed_exp_id, None, None, 100, false)?;
        assert_eq!(mixed_stored_chunks.len(), 21);

        let latency_metrics = store.query_metrics(&MetricQuery {
            exp_id: mixed_exp_id.clone(),
            names: Some(vec!["latency".to_owned()]),
            limit: 100,
        })?;
        assert_eq!(latency_metrics.len(), 6);
        assert_eq!(latency_metrics[0].value_f64, Some(1.2));
        assert_eq!(latency_metrics[0].unit.as_deref(), Some("ms"));
        assert_eq!(latency_metrics[1].value_f64, Some(1.5));
        assert_eq!(latency_metrics[1].unit.as_deref(), Some("ms"));
        assert_eq!(latency_metrics[2].value_f64, Some(1.2));
        assert_eq!(latency_metrics[2].unit.as_deref(), Some("ms"));
        assert_eq!(latency_metrics[3].value_f64, Some(1.2));
        assert_eq!(latency_metrics[3].unit.as_deref(), Some("s"));
        assert_eq!(
            latency_metrics[4].special_value,
            Some(MetricSpecialValue::Nan)
        );
        assert!(latency_metrics[4].is_anomaly);
        assert_eq!(
            latency_metrics[5].special_value,
            Some(MetricSpecialValue::PosInf)
        );
        assert!(latency_metrics[5].is_anomaly);

        let cache_metrics = store.query_metrics(&MetricQuery {
            exp_id: mixed_exp_id.clone(),
            names: Some(vec!["cache_hit".to_owned()]),
            limit: 100,
        })?;
        assert_eq!(cache_metrics.len(), 1);
        assert_eq!(cache_metrics[0].value_f64, Some(0.99));

        let loss_metrics = store.query_metrics(&MetricQuery {
            exp_id: mixed_exp_id.clone(),
            names: Some(vec!["loss".to_owned()]),
            limit: 100,
        })?;
        assert_eq!(loss_metrics.len(), 2);
        assert!(loss_metrics.iter().all(|m| m.step == Some(10)));

        let acc_metrics = store.query_metrics(&MetricQuery {
            exp_id: mixed_exp_id,
            names: Some(vec!["acc".to_owned()]),
            limit: 100,
        })?;
        assert_eq!(acc_metrics.len(), 2);
        assert!(acc_metrics.iter().all(|m| m.epoch == Some(2)));

        assert_eq!(store.record_metrics_call_count(), 1 + 9);

        let mut bounded = CrossChunkMetricDedup::with_capacity_limit(2);
        let first_pass = bounded.filter_batch(vec![
            ExtractedMetric::from_f64("a", None, None, 1.0, None, false),
            ExtractedMetric::from_f64("b", None, None, 2.0, None, false),
            ExtractedMetric::from_f64("c", None, None, 3.0, None, false),
        ]);
        assert_eq!(first_pass.len(), 3);
        let second_pass = bounded.filter_batch(vec![
            ExtractedMetric::from_f64("a", None, None, 1.0, None, false),
            ExtractedMetric::from_f64("b", None, None, 2.0, None, false),
            ExtractedMetric::from_f64("c", None, None, 3.0, None, false),
        ]);
        assert_eq!(second_pass.len(), 1);
        assert_eq!(second_pass[0].name, "c");
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn multi_experiment_hyperparam_comparison_stays_isolated_and_within_4kb()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("multi_exp_hyperparam")?;
        let store = Arc::new(InMemoryStore::new());
        let clock = Arc::new(FakeClock::new(1_700_000_120_000));

        let mut exp1_chunks = Vec::new();
        for idx in 1..=10u32 {
            exp1_chunks.push((
                LogStream::Stdout,
                format!(
                    "[run1]: pad={} latency=1.2ms cache_hit=0.98 iter={idx}\n",
                    "p".repeat(80)
                )
                .into_bytes(),
            ));
        }
        exp1_chunks.push((
            LogStream::Stdout,
            b"step=100 epoch=1 loss=0.45 val_acc=0.84\nstep=200 epoch=2 loss=0.22 val_acc=0.91\n"
                .to_vec(),
        ));

        let mut exp2_chunks = Vec::new();
        for idx in 1..=10u32 {
            exp2_chunks.push((
                LogStream::Stdout,
                format!(
                    "[run2]: pad={} latency=1.8ms cache_hit=0.99 iter={idx}\n",
                    "q".repeat(80)
                )
                .into_bytes(),
            ));
        }
        exp2_chunks.push((
            LogStream::Stdout,
            b"step=100 epoch=1 loss=0.38 val_acc=0.88\nstep=200 epoch=2 loss=0.14 val_acc=0.95\n"
                .to_vec(),
        ));

        let exp3_chunks = vec![
            (
                LogStream::Stdout,
                b"step=50 epoch=1 loss=0.95 val_acc=0.61\nstep=100 epoch=1 loss=NaN grad_norm=inf\n"
                    .to_vec(),
            ),
            (
                LogStream::Stderr,
                b"RuntimeError: gradient exploded at lr=1e-2\n".to_vec(),
            ),
        ];

        let mut routes = HashMap::new();
        routes.insert(
            "lr_1e3_bs32".to_owned(),
            FakeRouteOutcome {
                chunks: exp1_chunks,
                exit_code: Some(0),
                os_pid: Some(9301),
            },
        );
        routes.insert(
            "lr_3e4_bs64".to_owned(),
            FakeRouteOutcome {
                chunks: exp2_chunks,
                exit_code: Some(0),
                os_pid: Some(9302),
            },
        );
        routes.insert(
            "lr_1e2_bs16".to_owned(),
            FakeRouteOutcome {
                chunks: exp3_chunks,
                exit_code: Some(1),
                os_pid: Some(9303),
            },
        );
        let executor = Arc::new(FakeExecutor::routed_by_env("HP_PROFILE", routes));
        let config = make_config(temp.path.clone(), false, 1_000)?.with_stream_flush_bytes(160);

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(UncoordMetricLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::clone(&clock) as Arc<dyn siftrun_core::Clock>,
            config,
        )?;

        let specs = [
            (
                "exp_lr_1e3_bs32",
                "lr_1e3_bs32",
                "1e-3",
                "32",
                ExperimentStatus::Succeeded,
            ),
            (
                "exp_lr_3e4_bs64",
                "lr_3e4_bs64",
                "3e-4",
                "64",
                ExperimentStatus::Succeeded,
            ),
            (
                "exp_lr_1e2_bs16",
                "lr_1e2_bs16",
                "1e-2",
                "16",
                ExperimentStatus::Failed,
            ),
        ];

        let mut exp_ids = Vec::new();
        for (idx, (name, profile, lr, bs, expected_status)) in specs.iter().enumerate() {
            clock.advance(100);
            let mut env = BTreeMap::new();
            env.insert("HP_PROFILE".to_owned(), (*profile).to_owned());
            env.insert("LR".to_owned(), (*lr).to_owned());
            env.insert("BATCH_SIZE".to_owned(), (*bs).to_owned());
            let submit = runtime
                .submit_experiment(
                    RequestId::new(format!("req_hp_submit_{idx}"))?,
                    ExpSubmitInput {
                        name: (*name).to_owned(),
                        command: vec![
                            "python".to_owned(),
                            "train.py".to_owned(),
                            "--lr".to_owned(),
                            (*lr).to_owned(),
                            "--batch-size".to_owned(),
                            (*bs).to_owned(),
                        ],
                        cwd_rel: Some(".".to_owned()),
                        env,
                        target: ExecTargetSpec::Local,
                        timeout_secs: Some(60),
                        run_audit: Some(false),
                        idempotency_key: None,
                        wait_secs: None,
                        capture_artifacts: None,
                        guard: None,
                        gpu_policy: None,
                    },
                )
                .await;
            assert_eq!(submit.status, EnvelopeStatus::Ok);
            let exp_id = submit.data.ok_or("missing submit data")?.exp_id;
            let finished = runtime.wait_for_experiment(&exp_id).await?;
            assert_eq!(finished.status, *expected_status);
            assert_eq!(finished.env.get("LR").map(String::as_str), Some(*lr));
            assert_eq!(
                finished.env.get("BATCH_SIZE").map(String::as_str),
                Some(*bs)
            );
            exp_ids.push(exp_id);
        }

        let ws_json = runtime
            .workspace_status_json(
                RequestId::new("req_hp_ws_status")?,
                WorkspaceStatusInput {
                    recent_limit: Some(10),
                    include_runtime_env: None,
                    include_artifacts_tree: None,
                    include_repro_brief: None,
                    include_gpu_live: None,
                },
            )
            .await;
        assert!(ws_json.len() <= MAX_ENVELOPE_BYTES);
        let ws_env: ResponseEnvelope<WorkspaceStatusData> = serde_json::from_str(ws_json.as_str())?;
        assert_eq!(ws_env.status, EnvelopeStatus::Ok);
        let ws_data = ws_env.data.ok_or("missing workspace status data")?;
        assert_eq!(ws_data.counts.succeeded, 2);
        assert_eq!(ws_data.counts.failed, 1);
        assert_eq!(ws_data.recent_experiments.len(), 3);

        let mut summary_best_acc = Vec::new();
        for (idx, exp_id) in exp_ids.iter().enumerate() {
            let summary_json = runtime.query_log_and_metrics_json(
                RequestId::new(format!("req_hp_summary_{idx}"))?,
                LogAndMetricsInput {
                    exp_id: exp_id.clone(),
                    mode: LogQueryMode::Summary,
                    query: None,
                    stream: None,
                    metric_names: None,
                    cursor: None,
                    limit: Some(20),
                    compare_exp_ids: None,
                    external_runs: None,
                },
            );
            assert!(summary_json.len() <= MAX_ENVELOPE_BYTES);
            let summary_env: ResponseEnvelope<LogAndMetricsData> =
                serde_json::from_str(summary_json.as_str())?;
            let summary_data = summary_env.data.ok_or("missing summary data")?;

            let metrics_json = runtime.query_log_and_metrics_json(
                RequestId::new(format!("req_hp_metrics_{idx}"))?,
                LogAndMetricsInput {
                    exp_id: exp_id.clone(),
                    mode: LogQueryMode::Metrics,
                    query: None,
                    stream: None,
                    metric_names: None,
                    cursor: None,
                    limit: Some(50),
                    compare_exp_ids: None,
                    external_runs: None,
                },
            );
            assert!(metrics_json.len() <= MAX_ENVELOPE_BYTES);
            let metrics_env: ResponseEnvelope<LogAndMetricsData> =
                serde_json::from_str(metrics_json.as_str())?;
            let metrics_data = metrics_env.data.ok_or("missing metrics data")?;

            if idx == 0 {
                assert_eq!(summary_data.anomalies_detected, 0);
                let lat: Vec<_> = metrics_data
                    .metrics
                    .iter()
                    .filter(|m| m.name == "latency")
                    .collect();
                assert_eq!(lat.len(), 1);
                assert_eq!(lat[0].value_f64, Some(1.2));
                let best = metrics_data
                    .metrics
                    .iter()
                    .filter(|m| m.name == "val_acc")
                    .filter_map(|m| m.value_f64)
                    .next_back()
                    .ok_or("missing exp1 val_acc")?;
                summary_best_acc.push(best);
            } else if idx == 1 {
                assert_eq!(summary_data.anomalies_detected, 0);
                let lat: Vec<_> = metrics_data
                    .metrics
                    .iter()
                    .filter(|m| m.name == "latency")
                    .collect();
                assert_eq!(lat.len(), 1);
                assert_eq!(lat[0].value_f64, Some(1.8));
                let best = metrics_data
                    .metrics
                    .iter()
                    .filter(|m| m.name == "val_acc")
                    .filter_map(|m| m.value_f64)
                    .next_back()
                    .ok_or("missing exp2 val_acc")?;
                summary_best_acc.push(best);
            } else {
                assert_eq!(summary_data.anomalies_detected, 2);
                assert!(
                    summary_data
                        .log_lines
                        .iter()
                        .any(|l| l.text.contains("RuntimeError: gradient exploded"))
                );
                assert!(
                    metrics_data
                        .metrics
                        .iter()
                        .any(|m| m.name == "loss"
                            && m.special_value == Some(MetricSpecialValue::Nan))
                );
            }
        }

        assert_eq!(summary_best_acc, vec![0.91, 0.95]);
        assert!(summary_best_acc[1] > summary_best_acc[0]);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn burst_stream_cancellation_flushes_captured_chunks_metrics_and_bytes_before_cancelled()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("burst_cancel_flush")?;
        let inner_store = Arc::new(InMemoryStore::new());
        let observing_store = Arc::new(ObservingTerminalStore::new(
            Arc::clone(&inner_store),
            temp.path.clone(),
        ));
        let burst_sent = Arc::new(Notify::new());

        let mut burst_chunks: Vec<(LogStream, Vec<u8>)> = Vec::new();
        let mut expected_raw_bytes: Vec<u8> = Vec::new();
        for step in 1..=12i64 {
            let line = format!(
                "[burst]: pad={} latency=1.2ms cache_hit=0.99\nstep={step} loss={:.3}\n",
                "z".repeat(60),
                1.0 - (step as f64) * 0.05
            );
            let bytes = line.into_bytes();
            expected_raw_bytes.extend_from_slice(&bytes);
            burst_chunks.push((LogStream::Stdout, bytes));
        }

        let partial_stdout = b"step=999 loss=0.333".to_vec();
        expected_raw_bytes.extend_from_slice(&partial_stdout);
        burst_chunks.push((LogStream::Stdout, partial_stdout));

        let partial_stderr = b"stderr_partial_tail_marker_before_cancel".to_vec();
        expected_raw_bytes.extend_from_slice(&partial_stderr);
        burst_chunks.push((LogStream::Stderr, partial_stderr));

        let post_cancel_stdout = b" tail_after_cancel_signal".to_vec();
        expected_raw_bytes.extend_from_slice(&post_cancel_stdout);
        let post_cancel_chunks = vec![(LogStream::Stdout, post_cancel_stdout)];

        let executor = Arc::new(FakeExecutor::burst_then_wait_for_cancel(
            burst_chunks,
            Arc::clone(&burst_sent),
            post_cancel_chunks,
            9401,
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_130_000));
        let config = make_config(temp.path.clone(), false, 1_000)?.with_stream_flush_bytes(160);

        let runtime = WorkerRuntime::new(
            Arc::clone(&observing_store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(UncoordMetricLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_burst_cancel_submit")?,
                sample_submit_input("burst_cancel_run", None),
            )
            .await;
        let exp_id = submit_env.data.ok_or("missing submit data")?.exp_id;

        tokio::time::timeout(Duration::from_secs(2), burst_sent.notified()).await?;

        let cancel_env = runtime
            .control_experiment(
                RequestId::new("req_burst_cancel_do")?,
                ExpControlInput {
                    action: ControlAction::Cancel,
                    exp_id: Some(exp_id.clone()),
                    reason: Some("cancel_during_burst".to_owned()),
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(cancel_env.status, EnvelopeStatus::Ok);
        let cancel_data = cancel_env.data.as_ref().ok_or("missing cancel data")?;
        assert_eq!(
            cancel_data.current_status,
            Some(ExperimentStatus::Cancelled)
        );
        assert!(cancel_env.into_bounded_json().len() <= MAX_ENVELOPE_BYTES);

        let snapshots = observing_store.snapshots();
        assert_eq!(snapshots.len(), 1);
        let snap = &snapshots[0];
        assert_eq!(snap.to_status, ExperimentStatus::Cancelled);

        assert_eq!(
            snap.raw_artifact_bytes.as_deref(),
            Some(expected_raw_bytes.as_slice())
        );

        let total_chunk_raw_bytes: usize = snap.chunks.iter().map(|c| c.raw_bytes).sum();
        assert_eq!(total_chunk_raw_bytes, expected_raw_bytes.len());
        assert!(snap.chunks.len() >= 13);

        let combined_stdout: String = snap
            .chunks
            .iter()
            .filter(|c| c.stream == LogStream::Stdout)
            .map(|c| c.content_text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(combined_stdout.contains("step=999 loss=0.333"));
        assert!(combined_stdout.contains("tail_after_cancel_signal"));

        let combined_stderr: String = snap
            .chunks
            .iter()
            .filter(|c| c.stream == LogStream::Stderr)
            .map(|c| c.content_text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(combined_stderr.contains("stderr_partial_tail_marker_before_cancel"));

        let loss_metrics: Vec<_> = snap.metrics.iter().filter(|m| m.name == "loss").collect();
        assert_eq!(loss_metrics.len(), 13);
        assert!(
            loss_metrics
                .iter()
                .any(|m| m.step == Some(999) && m.value_f64 == Some(0.333))
        );
        for step in 1..=12i64 {
            assert!(loss_metrics.iter().any(|m| m.step == Some(step)));
        }

        let latency_metrics: Vec<_> = snap
            .metrics
            .iter()
            .filter(|m| m.name == "latency")
            .collect();
        assert_eq!(latency_metrics.len(), 1);

        let cache_metrics: Vec<_> = snap
            .metrics
            .iter()
            .filter(|m| m.name == "cache_hit")
            .collect();
        assert_eq!(cache_metrics.len(), 1);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn tail_forward_cursor_pagination_walks_all_single_and_multiline_chunks_without_skipping()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("tail_forward_cursor")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9501)));
    let clock = Arc::new(FakeClock::new(1_700_000_140_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let single_exp = ExperimentId::new("exp_tail_single_10")?;
    seed_experiment_for_summary_test(&store, &single_exp, "tail_single_10")?;
    let single_ref = ArtifactRef::new(".siftrun/artifacts/exp_tail_single_10.raw.log")?;
    for seq in 1..=10u64 {
        let text = format!("SINGLE_CHUNK seq={seq:02} status=ok\n");
        store.append_log_chunk(&NewLogChunk {
            exp_id: single_exp.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text,
            artifact_ref: Some(single_ref.clone()),
            created_at_ms: 1_700_000_140_000 + i64::try_from(seq)?,
        })?;
    }

    let expected_pages: [(Vec<u64>, Option<&str>); 4] = [
        (vec![1, 2, 3], Some("seq:3")),
        (vec![4, 5, 6], Some("seq:6")),
        (vec![7, 8, 9], Some("seq:9")),
        (vec![10], None),
    ];
    let mut cursor = Some(siftrun_core::encode_seq_cursor(0));
    let mut visited_seqs = Vec::new();
    for (page_idx, (expected_seqs, expected_next)) in expected_pages.iter().enumerate() {
        let bounded = runtime.query_log_and_metrics_json(
            RequestId::new(format!("req_tail_single_p{page_idx}"))?,
            LogAndMetricsInput {
                exp_id: single_exp.clone(),
                mode: LogQueryMode::Tail,
                query: None,
                stream: None,
                metric_names: None,
                cursor: cursor.clone(),
                limit: Some(3),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
        let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(parsed.status, EnvelopeStatus::Ok);
        assert!(!parsed.truncated);
        let data = parsed.data.ok_or("missing single tail page data")?;
        let page_seqs: Vec<u64> = data.log_lines.iter().map(|line| line.seq).collect();
        assert_eq!(&page_seqs, expected_seqs);
        visited_seqs.extend(page_seqs);

        match expected_next {
            Some(expected_cur) => {
                let meta = parsed
                    .truncation_meta
                    .ok_or("expected truncation_meta on intermediate tail page")?;
                assert_eq!(meta.total_bytes, 0);
                assert_eq!(meta.omitted_items, 1);
                assert_eq!(meta.next_cursor.as_deref(), Some(*expected_cur));
                assert_eq!(meta.artifact_ref, Some(single_ref.clone()));
                cursor = meta.next_cursor;
            }
            None => {
                assert!(parsed.truncation_meta.is_none());
                cursor = None;
            }
        }
    }
    assert!(cursor.is_none());
    assert_eq!(visited_seqs, (1..=10u64).collect::<Vec<_>>());

    let latest_tail_json = runtime.query_log_and_metrics_json(
        RequestId::new("req_tail_latest_3")?,
        LogAndMetricsInput {
            exp_id: single_exp,
            mode: LogQueryMode::Tail,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(3),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(latest_tail_json.len() <= MAX_ENVELOPE_BYTES);
    let latest_tail: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(latest_tail_json.as_str())?;
    assert!(!latest_tail.truncated);
    assert!(latest_tail.truncation_meta.is_none());
    let latest_seqs: Vec<u64> = latest_tail
        .data
        .ok_or("missing latest tail data")?
        .log_lines
        .iter()
        .map(|line| line.seq)
        .collect();
    assert_eq!(latest_seqs, vec![8, 9, 10]);

    let multi_exp = ExperimentId::new("exp_tail_multi_10")?;
    seed_experiment_for_summary_test(&store, &multi_exp, "tail_multi_10")?;
    let multi_ref = ArtifactRef::new(".siftrun/artifacts/exp_tail_multi_10.raw.log")?;
    for seq in 1..=10u64 {
        let text = format!("MULTI_CHUNK seq={seq:02} line=a\nMULTI_CHUNK seq={seq:02} line=b\n");
        store.append_log_chunk(&NewLogChunk {
            exp_id: multi_exp.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 2,
            compacted_line_count: 2,
            has_fatal_trace: false,
            content_text: text,
            artifact_ref: Some(multi_ref.clone()),
            created_at_ms: 1_700_000_141_000 + i64::try_from(seq)?,
        })?;
    }

    let mut multi_cursor = Some(siftrun_core::encode_seq_cursor(0));
    let mut multi_seen_chunks = Vec::new();
    let mut multi_pages = 0usize;
    loop {
        multi_pages += 1;
        assert!(multi_pages <= 10);
        let bounded = runtime.query_log_and_metrics_json(
            RequestId::new(format!("req_tail_multi_p{multi_pages}"))?,
            LogAndMetricsInput {
                exp_id: multi_exp.clone(),
                mode: LogQueryMode::Tail,
                query: None,
                stream: None,
                metric_names: None,
                cursor: multi_cursor.clone(),
                limit: Some(3),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
        let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
        assert!(!parsed.truncated);
        let data = parsed.data.ok_or("missing multi tail page data")?;
        assert!(!data.log_lines.is_empty());
        assert!(data.log_lines.len() <= 3);
        let mut page_unique_seqs = Vec::new();
        for line in &data.log_lines {
            if page_unique_seqs.last() != Some(&line.seq) {
                page_unique_seqs.push(line.seq);
            }
        }
        if multi_pages == 1 {
            assert_eq!(page_unique_seqs.first().copied(), Some(1));
        }
        if let Some(&prev_seq) = multi_seen_chunks.last() {
            assert!(page_unique_seqs[0] > prev_seq);
        }
        let max_page_seq = *page_unique_seqs
            .last()
            .ok_or("expected non-empty page_unique_seqs")?;
        multi_seen_chunks.extend(page_unique_seqs);

        if let Some(meta) = parsed.truncation_meta {
            assert_eq!(meta.total_bytes, 0);
            assert!(meta.omitted_items > 0);
            assert_eq!(
                meta.next_cursor.as_deref(),
                Some(siftrun_core::encode_seq_cursor(max_page_seq).as_str())
            );
            multi_cursor = meta.next_cursor;
        } else {
            break;
        }
    }
    assert_eq!(multi_seen_chunks, (1..=10u64).collect::<Vec<_>>());
    Ok(())
}

#[test]
fn search_lookahead_pagination_and_4kb_overflow_preserve_cursor_contract()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("search_lookahead_4kb")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9502)));
    let clock = Arc::new(FakeClock::new(1_700_000_145_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_search_lookahead_10")?;
    seed_experiment_for_summary_test(&store, &exp_id, "search_lookahead_10")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_search_lookahead_10.raw.log")?;
    for seq in 1..=10u64 {
        let text = format!("SEARCH_PAGE_MARKER chunk={seq:02} detail=ok\n");
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_id.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text,
            artifact_ref: Some(artifact_ref.clone()),
            created_at_ms: 1_700_000_145_000 + i64::try_from(seq)?,
        })?;
    }

    let mut search_cursor: Option<String> = None;
    let mut visited_seqs = Vec::new();
    let expected_cursors = [Some("seq:3"), Some("seq:6"), Some("seq:9"), None];
    for (page_idx, expected_cur) in expected_cursors.iter().enumerate() {
        let bounded = runtime.query_log_and_metrics_json(
            RequestId::new(format!("req_search_p{page_idx}"))?,
            LogAndMetricsInput {
                exp_id: exp_id.clone(),
                mode: LogQueryMode::Search,
                query: Some("SEARCH_PAGE_MARKER".to_owned()),
                stream: None,
                metric_names: None,
                cursor: search_cursor.clone(),
                limit: Some(3),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
        let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(parsed.status, EnvelopeStatus::Ok);
        assert!(!parsed.truncated);
        let data = parsed.data.ok_or("missing search lookahead page data")?;
        let page_seqs: Vec<u64> = data.log_lines.iter().map(|line| line.seq).collect();
        visited_seqs.extend(page_seqs);

        match expected_cur {
            Some(cur) => {
                let meta = parsed
                    .truncation_meta
                    .ok_or("expected truncation_meta on intermediate search page")?;
                assert_eq!(meta.total_bytes, 0);
                assert_eq!(meta.omitted_items, 1);
                assert_eq!(meta.next_cursor.as_deref(), Some(*cur));
                assert_eq!(meta.artifact_ref, Some(artifact_ref.clone()));
                search_cursor = meta.next_cursor;
            }
            None => {
                assert!(parsed.truncation_meta.is_none());
                search_cursor = None;
            }
        }
    }
    assert!(search_cursor.is_none());
    assert_eq!(visited_seqs, (1..=10u64).collect::<Vec<_>>());

    let big_exp = ExperimentId::new("exp_overflow_cursor_12")?;
    seed_experiment_for_summary_test(&store, &big_exp, "overflow_cursor_12")?;
    let big_ref = ArtifactRef::new(".siftrun/artifacts/exp_overflow_cursor_12.raw.log")?;
    for seq in 1..=12u64 {
        let text = format!(
            "OVERFLOW_MARKER chunk={seq:02} payload={}\n",
            "X".repeat(520)
        );
        store.append_log_chunk(&NewLogChunk {
            exp_id: big_exp.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text,
            artifact_ref: Some(big_ref.clone()),
            created_at_ms: 1_700_000_146_000 + i64::try_from(seq)?,
        })?;
    }

    let mut overflow_tail_cursor = Some(siftrun_core::encode_seq_cursor(0));
    let mut overflow_tail_seqs = Vec::new();
    let mut saw_tail_overflow = false;
    for page_idx in 0..10usize {
        let bounded = runtime.query_log_and_metrics_json(
            RequestId::new(format!("req_ov_tail_p{page_idx}"))?,
            LogAndMetricsInput {
                exp_id: big_exp.clone(),
                mode: LogQueryMode::Tail,
                query: None,
                stream: None,
                metric_names: None,
                cursor: overflow_tail_cursor.clone(),
                limit: Some(100),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
        let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
        let data = parsed.data.ok_or("missing overflow tail data")?;
        for line in &data.log_lines {
            overflow_tail_seqs.push(line.seq);
        }
        if parsed.truncated {
            saw_tail_overflow = true;
            let meta = parsed
                .truncation_meta
                .ok_or("missing truncation_meta on overflow tail")?;
            assert!(meta.total_bytes > MAX_ENVELOPE_BYTES);
            assert!(meta.omitted_items > 0);
            assert_eq!(meta.artifact_ref, Some(big_ref.clone()));
            assert!(meta.next_cursor.is_some());
            overflow_tail_cursor = meta.next_cursor;
        } else {
            assert!(parsed.truncation_meta.is_none());
            break;
        }
    }
    assert!(saw_tail_overflow);
    assert_eq!(overflow_tail_seqs, (1..=12u64).collect::<Vec<_>>());

    let mut overflow_search_cursor: Option<String> = None;
    let mut overflow_search_seqs = Vec::new();
    let mut saw_search_overflow = false;
    for page_idx in 0..10usize {
        let bounded = runtime.query_log_and_metrics_json(
            RequestId::new(format!("req_ov_search_p{page_idx}"))?,
            LogAndMetricsInput {
                exp_id: big_exp.clone(),
                mode: LogQueryMode::Search,
                query: Some("OVERFLOW_MARKER".to_owned()),
                stream: None,
                metric_names: None,
                cursor: overflow_search_cursor.clone(),
                limit: Some(100),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
        let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
        let data = parsed.data.ok_or("missing overflow search data")?;
        for line in &data.log_lines {
            overflow_search_seqs.push(line.seq);
        }
        if parsed.truncated {
            saw_search_overflow = true;
            let meta = parsed
                .truncation_meta
                .ok_or("missing truncation_meta on overflow search")?;
            assert!(meta.total_bytes > MAX_ENVELOPE_BYTES);
            assert!(meta.omitted_items > 0);
            assert_eq!(meta.artifact_ref, Some(big_ref.clone()));
            assert!(meta.next_cursor.is_some());
            overflow_search_cursor = meta.next_cursor;
        } else {
            assert!(parsed.truncation_meta.is_none());
            break;
        }
    }
    assert!(saw_search_overflow);
    assert_eq!(overflow_search_seqs, (1..=12u64).collect::<Vec<_>>());
    Ok(())
}

#[test]
fn in_memory_store_query_metrics_returns_latest_limit_in_ascending_order()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("in_mem_latest_metrics")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9503)));
    let clock = Arc::new(FakeClock::new(1_700_000_150_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_latest_metrics_500")?;
    seed_experiment_for_summary_test(&store, &exp_id, "latest_metrics_500")?;

    let mut batch = Vec::with_capacity(1_000);
    for step in 1..=500i64 {
        batch.push(ExtractedMetric::from_f64(
            "train/loss",
            Some(step),
            Some(1),
            1.0 / (step as f64),
            None,
            false,
        ));
        batch.push(ExtractedMetric::from_f64(
            "val/acc@1",
            Some(step),
            Some(1),
            50.0 + (step as f64) * 0.08,
            Some("%".to_owned()),
            false,
        ));
    }
    store.record_metrics(&exp_id, 1, 1_700_000_150_001, &batch)?;

    let latest_loss = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: Some(vec!["train/loss".to_owned()]),
        limit: 20,
    })?;
    assert_eq!(latest_loss.len(), 20);
    let loss_steps: Vec<Option<i64>> = latest_loss.iter().map(|m| m.step).collect();
    let expected_loss_steps: Vec<Option<i64>> = (481..=500i64).map(Some).collect();
    assert_eq!(loss_steps, expected_loss_steps);
    for window in latest_loss.windows(2) {
        assert!(window[0].metric_id < window[1].metric_id);
    }

    let latest_all = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: None,
        limit: 10,
    })?;
    assert_eq!(latest_all.len(), 10);
    assert_eq!(latest_all.first().and_then(|m| m.step), Some(496));
    assert_eq!(latest_all.last().and_then(|m| m.step), Some(500));
    for window in latest_all.windows(2) {
        assert!(window[0].metric_id < window[1].metric_id);
    }

    let zero_limit = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: Some(vec!["train/loss".to_owned()]),
        limit: 0,
    })?;
    assert!(zero_limit.is_empty());

    let empty_names = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: Some(Vec::new()),
        limit: 20,
    })?;
    assert!(empty_names.is_empty());

    let metrics_env = runtime.query_log_and_metrics(
        RequestId::new("req_latest_metrics_500")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Metrics,
            query: None,
            stream: None,
            metric_names: Some(vec!["train/loss".to_owned()]),
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(metrics_env.status, EnvelopeStatus::Ok);
    assert!(!metrics_env.truncated);
    assert!(metrics_env.truncation_meta.is_none());
    let data = metrics_env.data.ok_or("missing latest metrics data")?;
    assert_eq!(data.metrics.len(), 20);
    assert_eq!(data.metrics.first().and_then(|m| m.step), Some(481));
    assert_eq!(data.metrics.last().and_then(|m| m.step), Some(500));
    Ok(())
}

#[test]
fn stream_coalescer_flush_if_due_handles_deadline_newlines_utf8_and_clock_rollback()
-> Result<(), Box<dyn Error>> {
    let mut coalescer = StreamCoalescer::new(65_536, 200);
    assert!(coalescer.flush_if_due(1_000).is_none());

    assert!(coalescer.push(b"line1\nline2\npartial", 1_000).is_empty());
    assert!(coalescer.flush_if_due(1_199).is_none());

    let nl_frame = coalescer
        .flush_if_due(1_200)
        .ok_or("expected newline-aligned flush at deadline")?;
    assert_eq!(nl_frame, b"line1\nline2\n");

    assert!(coalescer.flush_if_due(1_350).is_none());
    let partial_frame = coalescer
        .flush_if_due(1_400)
        .ok_or("expected partial tail flush on second deadline")?;
    assert_eq!(partial_frame, b"partial");
    assert!(coalescer.flush_if_due(1_800).is_none());

    let mut utf8_split = Vec::from("进度".as_bytes());
    let full_char = "完".as_bytes();
    utf8_split.extend_from_slice(&full_char[..2]);
    assert!(coalescer.push(&utf8_split, 2_000).is_empty());
    let utf8_prefix = coalescer
        .flush_if_due(2_250)
        .ok_or("expected utf8-safe prefix flush")?;
    assert_eq!(std::str::from_utf8(&utf8_prefix)?, "进度");

    assert!(coalescer.flush_if_due(2_600).is_none());
    assert!(coalescer.push(&full_char[2..], 2_600).is_empty());
    let utf8_rest = coalescer
        .flush_if_due(2_800)
        .ok_or("expected completed utf8 char flush")?;
    assert_eq!(std::str::from_utf8(&utf8_rest)?, "完");

    assert!(coalescer.push(b"rollback_line\n", 5_000).is_empty());
    assert!(coalescer.flush_if_due(4_500).is_none());
    assert!(coalescer.flush_if_due(4_650).is_none());
    let after_rollback = coalescer
        .flush_if_due(4_700)
        .ok_or("expected flush after clock rollback interval")?;
    assert_eq!(after_rollback, b"rollback_line\n");
    assert!(coalescer.finish().is_none());
    Ok(())
}

#[test]
fn live_idle_flush_exposes_running_logs_and_metrics_without_duplicates_on_finish()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("live_idle_flush")?;
        let store = Arc::new(InMemoryStore::new());
        let emitted = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let live_line = b"Epoch 1 | step=1 loss=2.345 marker=LIVE_STEP_ONE\n".to_vec();
        let executor = Arc::new(FakeExecutor::emit_then_wait_for_release(
            vec![(LogStream::Stdout, live_line.clone())],
            Arc::clone(&emitted),
            Arc::clone(&release),
            Some(0),
            9601,
        ));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(SystemClock),
            config,
        )?;

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_live_flush_submit")?,
                sample_submit_input("live_flush_run", None),
            )
            .await;
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let exp_id = submit_env.data.ok_or("missing submit data")?.exp_id;

        tokio::time::timeout(Duration::from_secs(2), emitted.notified()).await?;
        let running = store
            .get_experiment(&exp_id)?
            .ok_or("missing running experiment")?;
        assert_eq!(running.status, ExperimentStatus::Running);

        let wait_start = std::time::Instant::now();
        let mut saw_live_log = false;
        let mut saw_live_metric = false;
        while wait_start.elapsed() <= Duration::from_millis(350) {
            let tail_env = runtime.query_log_and_metrics(
                RequestId::new("req_live_tail")?,
                LogAndMetricsInput {
                    exp_id: exp_id.clone(),
                    mode: LogQueryMode::Tail,
                    query: None,
                    stream: None,
                    metric_names: None,
                    cursor: None,
                    limit: Some(10),
                    compare_exp_ids: None,
                    external_runs: None,
                },
            );
            let metrics_env = runtime.query_log_and_metrics(
                RequestId::new("req_live_metrics")?,
                LogAndMetricsInput {
                    exp_id: exp_id.clone(),
                    mode: LogQueryMode::Metrics,
                    query: None,
                    stream: None,
                    metric_names: Some(vec!["loss".to_owned()]),
                    cursor: None,
                    limit: Some(10),
                    compare_exp_ids: None,
                    external_runs: None,
                },
            );
            if let Some(tail_data) = tail_env.data
                && tail_data
                    .log_lines
                    .iter()
                    .any(|line| line.text.contains("LIVE_STEP_ONE"))
            {
                saw_live_log = true;
            }
            if let Some(metrics_data) = metrics_env.data
                && metrics_data
                    .metrics
                    .iter()
                    .any(|m| m.name == "loss" && m.step == Some(1) && m.value_f64 == Some(2.345))
            {
                saw_live_metric = true;
            }
            if saw_live_log && saw_live_metric {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        assert!(saw_live_log);
        assert!(saw_live_metric);
        let still_running = store
            .get_experiment(&exp_id)?
            .ok_or("missing running experiment after live flush")?;
        assert_eq!(still_running.status, ExperimentStatus::Running);

        let raw_path = temp
            .path
            .join(".siftrun/artifacts")
            .join(format!("{}.raw.log", exp_id.as_str()));
        assert_eq!(std::fs::read(&raw_path)?, live_line);

        release.notify_one();
        let finished = runtime.wait_for_experiment(&exp_id).await?;
        assert_eq!(finished.status, ExperimentStatus::Succeeded);

        let final_chunks = store.list_log_chunks(&exp_id, None, None, 20, false)?;
        assert_eq!(final_chunks.len(), 1);
        assert_eq!(final_chunks[0].raw_bytes, live_line.len());

        let final_metrics = store.query_metrics(&MetricQuery {
            exp_id,
            names: Some(vec!["loss".to_owned()]),
            limit: 20,
        })?;
        assert_eq!(final_metrics.len(), 1);
        assert_eq!(final_metrics[0].value_f64, Some(2.345));
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn retry_enforces_require_audit_gate_across_fail_unavailable_and_pass_transitions()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("retry_require_audit")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"step=1 loss=0.42\n".to_vec())],
            Some(0),
            Some(9701),
        ));
        let auditor = Arc::new(SwitchableAuditorStub::new(SwitchableAuditMode::Fail(
            "missing_repro_seed".to_owned(),
        )));
        let clock = Arc::new(FakeClock::new(1_700_000_160_000));
        let config = make_config(temp.path.clone(), true, 1_000)?;

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            Arc::clone(&clock) as Arc<dyn siftrun_core::Clock>,
            config,
        )?;

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_ra_submit_1")?,
                sample_submit_input("gated_run", None),
            )
            .await;
        assert_eq!(submit_env.status, EnvelopeStatus::Degraded);
        let submit_data = submit_env.data.ok_or("missing submit data")?;
        assert_eq!(submit_data.status, ExperimentStatus::Failed);
        assert_eq!(
            submit_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Fail)
        );
        assert_eq!(executor.invocation_count(), 0);
        assert_eq!(auditor.call_count(), 1);

        clock.advance(100);
        let retry_fail_env = runtime
            .control_experiment(
                RequestId::new("req_ra_retry_fail")?,
                ExpControlInput {
                    action: ControlAction::Retry,
                    exp_id: Some(submit_data.exp_id.clone()),
                    reason: Some("retry_while_still_failing".to_owned()),
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(retry_fail_env.status, EnvelopeStatus::Degraded);
        let retry_fail_data = retry_fail_env
            .data
            .as_ref()
            .ok_or("missing retry fail data")?;
        assert_eq!(
            retry_fail_data.previous_status,
            Some(ExperimentStatus::Failed)
        );
        assert_eq!(
            retry_fail_data.current_status,
            Some(ExperimentStatus::Failed)
        );
        assert_eq!(
            retry_fail_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Fail)
        );
        let retry_fail_id = retry_fail_data
            .new_exp_id
            .clone()
            .ok_or("missing retry fail new_exp_id")?;
        assert_ne!(retry_fail_id, submit_data.exp_id);
        assert_eq!(executor.invocation_count(), 0);
        assert_eq!(auditor.call_count(), 2);
        assert!(retry_fail_env.into_bounded_json().len() <= MAX_ENVELOPE_BYTES);

        let stored_retry_fail = store
            .get_experiment(&retry_fail_id)?
            .ok_or("missing retry fail stored experiment")?;
        assert_eq!(stored_retry_fail.status, ExperimentStatus::Failed);
        assert_eq!(stored_retry_fail.attempt_number, 2);
        assert_eq!(
            stored_retry_fail.parent_exp_id,
            Some(submit_data.exp_id.clone())
        );
        let fail_events = store.list_experiment_events(&retry_fail_id)?;
        assert_eq!(
            fail_events.last().map(|e| e.reason.as_str()),
            Some("audit_failed")
        );

        auditor.set_mode(SwitchableAuditMode::Unavailable(
            "binary_not_found".to_owned(),
        ));
        clock.advance(100);
        let retry_unavail_env = runtime
            .control_experiment(
                RequestId::new("req_ra_retry_unavail")?,
                ExpControlInput {
                    action: ControlAction::Retry,
                    exp_id: Some(retry_fail_id.clone()),
                    reason: Some("retry_while_unavailable".to_owned()),
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(retry_unavail_env.status, EnvelopeStatus::Error);
        assert!(retry_unavail_env.data.is_none());
        assert_eq!(
            retry_unavail_env.error.as_ref().map(|e| e.code),
            Some(ErrorCode::AuditorUnavailable)
        );
        assert_eq!(executor.invocation_count(), 0);
        assert_eq!(auditor.call_count(), 3);
        assert_eq!(
            store
                .list_experiments(&WorkspaceId::new("lab_ws")?, 10)?
                .len(),
            2
        );
        assert!(retry_unavail_env.into_bounded_json().len() <= MAX_ENVELOPE_BYTES);

        auditor.set_mode(SwitchableAuditMode::Pass);
        clock.advance(100);
        let retry_pass_env = runtime
            .control_experiment(
                RequestId::new("req_ra_retry_pass")?,
                ExpControlInput {
                    action: ControlAction::Retry,
                    exp_id: Some(retry_fail_id.clone()),
                    reason: Some("retry_after_fix".to_owned()),
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(retry_pass_env.status, EnvelopeStatus::Ok);
        let retry_pass_data = retry_pass_env
            .data
            .as_ref()
            .ok_or("missing retry pass data")?;
        assert_eq!(
            retry_pass_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        let retry_pass_id = retry_pass_data
            .new_exp_id
            .clone()
            .ok_or("missing retry pass new_exp_id")?;
        assert!(retry_pass_env.into_bounded_json().len() <= MAX_ENVELOPE_BYTES);

        let finished = runtime.wait_for_experiment(&retry_pass_id).await?;
        assert_eq!(finished.status, ExperimentStatus::Succeeded);
        assert_eq!(finished.attempt_number, 3);
        assert_eq!(finished.parent_exp_id, Some(retry_fail_id));
        assert_eq!(executor.invocation_count(), 1);
        assert_eq!(auditor.call_count(), 4);

        let persisted_audit = store
            .get_latest_audit(&retry_pass_id)?
            .ok_or("missing persisted pass audit on retried experiment")?;
        assert_eq!(persisted_audit.verdict, AuditVerdict::Pass);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn retry_reaudits_prior_failed_audit_even_when_require_audit_is_false() -> Result<(), Box<dyn Error>>
{
    run_async(async {
        let temp = TempWorkspace::new("retry_reaudit_optional")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"step=1 loss=0.5\n".to_vec())],
            Some(1),
            Some(9702),
        ));
        let auditor = Arc::new(SwitchableAuditorStub::new(SwitchableAuditMode::Fail(
            "non_fatal_when_optional".to_owned(),
        )));
        let clock = Arc::new(FakeClock::new(1_700_000_170_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            Arc::clone(&clock) as Arc<dyn siftrun_core::Clock>,
            config,
        )?;

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_opt_submit")?,
                sample_submit_input("opt_run", None),
            )
            .await;
        assert_eq!(submit_env.status, EnvelopeStatus::Degraded);
        let first_id = submit_env.data.ok_or("missing first submit data")?.exp_id;
        let first_done = runtime.wait_for_experiment(&first_id).await?;
        assert_eq!(first_done.status, ExperimentStatus::Failed);
        assert_eq!(auditor.call_count(), 1);
        assert_eq!(executor.invocation_count(), 1);

        auditor.set_mode(SwitchableAuditMode::Pass);
        clock.advance(100);
        let retry_env = runtime
            .control_experiment(
                RequestId::new("req_opt_retry")?,
                ExpControlInput {
                    action: ControlAction::Retry,
                    exp_id: Some(first_id),
                    reason: None,
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(retry_env.status, EnvelopeStatus::Ok);
        let retry_data = retry_env.data.ok_or("missing retry data")?;
        assert_eq!(
            retry_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        let second_id = retry_data.new_exp_id.ok_or("missing second exp id")?;
        let _ = runtime.wait_for_experiment(&second_id).await?;
        assert_eq!(auditor.call_count(), 2);
        assert_eq!(executor.invocation_count(), 2);
        let persisted = store
            .get_latest_audit(&second_id)?
            .ok_or("missing persisted audit on optional retry")?;
        assert_eq!(persisted.verdict, AuditVerdict::Pass);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn summary_distills_deep_chained_python_traceback_within_4kb_and_keeps_short_verbatim()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("summary_deep_tb_distill")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(9801)));
    let clock = Arc::new(FakeClock::new(1_700_000_180_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let deep_exp = ExperimentId::new("exp_deep_chained_tb")?;
    seed_experiment_for_summary_test(&store, &deep_exp, "deep_chained_tb")?;
    let deep_ref = ArtifactRef::new(".siftrun/artifacts/exp_deep_chained_tb.raw.log")?;

    let mut tb_lines = vec![
        "Traceback (most recent call last):".to_owned(),
        "  File \"/workspace/paper_repro/train.py\", line 142, in main".to_owned(),
        "    outputs = model(batch_ids, attention_mask=mask)".to_owned(),
        "  File \"/workspace/paper_repro/models/attention.py\", line 87, in forward".to_owned(),
        "    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)".to_owned(),
    ];
    for idx in 1..=15u32 {
        tb_lines.push(format!(
            "  File \"/opt/conda/lib/python3.11/site-packages/torch/nn/modules/layer_{idx}.py\", line {}, in _call_impl",
            100 + idx * 7
        ));
        tb_lines.push(format!("    return forward_call_{idx}(*args, **kwargs)"));
    }
    tb_lines.push(
        "  File \"/opt/conda/lib/python3.11/site-packages/torch/nn/functional.py\", line 5512, in scaled_dot_product_attention"
            .to_owned(),
    );
    tb_lines.push(
        "    return torch._C._nn.scaled_dot_product_attention(query, key, value, attn_mask)"
            .to_owned(),
    );
    tb_lines.push("RuntimeError: Expected attn_mask dtype bool or float, got int64".to_owned());
    tb_lines.push(String::new());
    tb_lines.push("During handling of the above exception, another exception occurred:".to_owned());
    tb_lines.push(String::new());
    tb_lines.push("Traceback (most recent call last):".to_owned());
    for idx in 1..=12u32 {
        tb_lines.push(format!(
            "  File \"/opt/conda/lib/python3.11/site-packages/transformers/trainer_stage_{idx}.py\", line {}, in _inner_training_loop",
            300 + idx * 11
        ));
        tb_lines.push(format!(
            "    tr_loss_step = self.training_step_stage_{idx}(model, inputs)"
        ));
    }
    tb_lines.push(
        "  File \"/opt/conda/lib/python3.11/site-packages/hydra/_internal/utils.py\", line 415, in _run_job"
            .to_owned(),
    );
    tb_lines.push("    raise ex".to_owned());
    tb_lines.push("RuntimeError: Training loop aborted at step 1".to_owned());

    let deep_text = format!("{}\n", tb_lines.join("\n"));
    store.append_log_chunk(&NewLogChunk {
        exp_id: deep_exp.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: deep_text.len(),
        compacted_bytes: deep_text.len(),
        raw_line_count: tb_lines.len(),
        compacted_line_count: tb_lines.len(),
        has_fatal_trace: true,
        content_text: deep_text,
        artifact_ref: Some(deep_ref),
        created_at_ms: 1_700_000_180_001,
    })?;

    let bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_deep_tb_20")?,
        LogAndMetricsInput {
            exp_id: deep_exp.clone(),
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    assert_eq!(parsed.status, EnvelopeStatus::Ok);
    assert!(!parsed.truncated);
    let data = parsed.data.ok_or("missing deep tb summary data")?;
    let lines: Vec<&str> = data.log_lines.iter().map(|l| l.text.as_str()).collect();
    let joined = lines.join("\n");

    assert!(joined.contains("train.py\", line 142"));
    assert!(joined.contains("outputs = model(batch_ids, attention_mask=mask)"));
    assert!(joined.contains("attention.py\", line 87"));
    assert!(joined.contains("F.scaled_dot_product_attention"));
    assert!(joined.contains("[... 15 library frames omitted ...]"));
    assert!(joined.contains("torch/nn/functional.py\", line 5512"));
    assert!(joined.contains("Expected attn_mask dtype bool or float, got int64"));
    assert!(joined.contains("During handling of the above exception"));
    assert!(joined.contains("[... 12 library frames omitted ...]"));
    assert!(joined.contains("hydra/_internal/utils.py\", line 415"));
    assert!(joined.contains("Training loop aborted at step 1"));
    assert!(!joined.contains("layer_7.py"));
    assert!(!joined.contains("trainer_stage_6.py"));

    let pos_train = lines
        .iter()
        .position(|l| l.contains("train.py\", line 142"))
        .ok_or("missing train.py position")?;
    let pos_attn = lines
        .iter()
        .position(|l| l.contains("attention.py\", line 87"))
        .ok_or("missing attention.py position")?;
    let pos_omit_15 = lines
        .iter()
        .position(|l| *l == "[... 15 library frames omitted ...]")
        .ok_or("missing 15 omitted marker")?;
    let pos_root_err = lines
        .iter()
        .position(|l| l.contains("Expected attn_mask dtype bool or float, got int64"))
        .ok_or("missing root error")?;
    let pos_connector = lines
        .iter()
        .position(|l| l.contains("During handling of the above exception"))
        .ok_or("missing chained connector")?;
    let pos_omit_12 = lines
        .iter()
        .position(|l| *l == "[... 12 library frames omitted ...]")
        .ok_or("missing 12 omitted marker")?;
    let pos_outer_err = lines
        .iter()
        .position(|l| l.contains("Training loop aborted at step 1"))
        .ok_or("missing outer error")?;
    assert!(pos_train < pos_attn);
    assert!(pos_attn < pos_omit_15);
    assert!(pos_omit_15 < pos_root_err);
    assert!(pos_root_err < pos_connector);
    assert!(pos_connector < pos_omit_12);
    assert!(pos_omit_12 < pos_outer_err);

    let tight_bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_deep_tb_8")?,
        LogAndMetricsInput {
            exp_id: deep_exp,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(8),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(tight_bounded.len() <= MAX_ENVELOPE_BYTES);
    let tight_parsed: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(tight_bounded.as_str())?;
    let tight_data = tight_parsed.data.ok_or("missing tight deep tb data")?;
    assert!(tight_data.log_lines.len() <= 8);
    let tight_joined = tight_data
        .log_lines
        .iter()
        .map(|l| l.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(tight_joined.contains("train.py\", line 142"));
    assert!(tight_joined.contains("attention.py\", line 87"));
    assert!(tight_joined.contains("Expected attn_mask dtype bool or float, got int64"));
    assert!(tight_joined.contains("During handling of the above exception"));
    assert!(tight_joined.contains("Training loop aborted at step 1"));

    let short_exp = ExperimentId::new("exp_short_verbatim_tb")?;
    seed_experiment_for_summary_test(&store, &short_exp, "short_verbatim_tb")?;
    let short_ref = ArtifactRef::new(".siftrun/artifacts/exp_short_verbatim_tb.raw.log")?;
    let short_tb = concat!(
        "Traceback (most recent call last):\n",
        "  File \"/workspace/train.py\", line 12, in main\n",
        "    run_step()\n",
        "  File \"/opt/conda/lib/python3.11/site-packages/torch/nn/module.py\", line 1500, in _call_impl\n",
        "    return forward_call(*args)\n",
        "  File \"/opt/conda/lib/python3.11/site-packages/torch/nn/functional.py\", line 220, in linear\n",
        "    return torch._C._nn.linear(input, weight)\n",
        "ValueError: shape mismatch\n"
    );
    store.append_log_chunk(&NewLogChunk {
        exp_id: short_exp.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: short_tb.len(),
        compacted_bytes: short_tb.len(),
        raw_line_count: 8,
        compacted_line_count: 8,
        has_fatal_trace: true,
        content_text: short_tb.to_owned(),
        artifact_ref: Some(short_ref),
        created_at_ms: 1_700_000_180_002,
    })?;

    let short_bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_short_tb_20")?,
        LogAndMetricsInput {
            exp_id: short_exp,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(short_bounded.len() <= MAX_ENVELOPE_BYTES);
    let short_parsed: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(short_bounded.as_str())?;
    let short_data = short_parsed.data.ok_or("missing short tb data")?;
    let short_lines: Vec<&str> = short_data
        .log_lines
        .iter()
        .map(|l| l.text.as_str())
        .collect();
    let expected_short: Vec<&str> = short_tb.lines().collect();
    assert_eq!(short_lines, expected_short);

    let direct_cause_exp = ExperimentId::new("exp_direct_cause_tb")?;
    seed_experiment_for_summary_test(&store, &direct_cause_exp, "direct_cause_tb")?;
    let dc_ref = ArtifactRef::new(".siftrun/artifacts/exp_direct_cause_tb.raw.log")?;
    let dc_tb = concat!(
        "Traceback (most recent call last):\n",
        "  File \"C:\\repo\\train.py\", line 20, in main\n",
        "    load_data()\n",
        "  File \"C:\\venv\\Lib\\site-packages\\datasets\\load.py\", line 99, in load_dataset\n",
        "    return builder.download_and_prepare()\n",
        "  File \"/usr/lib/python3.11/json/__init__.py\", line 346, in loads\n",
        "    return _default_decoder.decode(s)\n",
        "KeyError: 'split'\n",
        "\n",
        "The above exception was the direct cause of the following exception:\n",
        "\n",
        "Traceback (most recent call last):\n",
        "  File \"<frozen importlib._bootstrap>\", line 1176, in _find_and_load\n",
        "    return _find_and_load_unlocked(name, import_)\n",
        "  File \"/usr/lib/python3.11/runpy.py\", line 88, in _run_code\n",
        "    exec(code, run_globals)\n",
        "RuntimeError: dataset bootstrap failed\n"
    );
    store.append_log_chunk(&NewLogChunk {
        exp_id: direct_cause_exp.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: dc_tb.len(),
        compacted_bytes: dc_tb.len(),
        raw_line_count: dc_tb.lines().count(),
        compacted_line_count: dc_tb.lines().count(),
        has_fatal_trace: true,
        content_text: dc_tb.to_owned(),
        artifact_ref: Some(dc_ref),
        created_at_ms: 1_700_000_180_003,
    })?;

    let dc_bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_dc_tb_14")?,
        LogAndMetricsInput {
            exp_id: direct_cause_exp,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(14),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(dc_bounded.len() <= MAX_ENVELOPE_BYTES);
    let dc_parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(dc_bounded.as_str())?;
    let dc_data = dc_parsed.data.ok_or("missing direct cause tb data")?;
    let dc_joined = dc_data
        .log_lines
        .iter()
        .map(|l| l.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(dc_joined.contains("C:\\repo\\train.py\", line 20"));
    assert!(dc_joined.contains("[... 1 library frame omitted ...]"));
    assert!(dc_joined.contains("KeyError: 'split'"));
    assert!(dc_joined.contains("The above exception was the direct cause"));
    assert!(dc_joined.contains("RuntimeError: dataset bootstrap failed"));
    Ok(())
}

#[test]
fn summary_demotes_benign_stderr_warnings_below_anomalies_and_context_stdout()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("summary_warn_demotion")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9802)));
    let clock = Arc::new(FakeClock::new(1_700_000_185_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_benign_warn_storm")?;
    seed_experiment_for_summary_test(&store, &exp_id, "benign_warn_storm")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_benign_warn_storm.raw.log")?;

    let mut stderr_storm = String::new();
    stderr_storm.push_str(
        "/opt/conda/lib/python3.11/site-packages/transformers/models/mod_0.py:200: FutureWarning: deprecated parameter legacy_flag_0 will be removed in v5.\n",
    );
    stderr_storm.push_str("  warnings.warn(\"legacy_flag_0 is deprecated\", FutureWarning)\n");
    stderr_storm.push_str("[repeated 116x]\n");
    stderr_storm.push_str(
        "/opt/conda/lib/python3.11/site-packages/torch/nn/init.py:42: UserWarning: deprecated init helper\n",
    );
    stderr_storm.push_str("  return old_init(tensor)\n");
    stderr_storm.push_str(
        "/opt/conda/lib/python3.11/site-packages/numpy/core.py:18: DeprecationWarning: old dtype alias\n",
    );
    stderr_storm.push_str(
        "/opt/conda/lib/python3.11/site-packages/scipy/stats.py:90: PendingDeprecationWarning: pending removal\n",
    );
    stderr_storm.push_str(
        "/opt/conda/lib/python3.11/site-packages/torch/optim.py:55: RuntimeWarning: divider clamped\n",
    );
    stderr_storm.push_str(
        "/opt/conda/lib/python3.11/site-packages/transformers/models/mod_59.py:259: FutureWarning: deprecated parameter legacy_flag_59 will be removed in v5.\n",
    );
    stderr_storm.push_str("  warnings.warn(\"legacy_flag_59 is deprecated\", FutureWarning)\n");

    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: stderr_storm.len(),
        compacted_bytes: stderr_storm.len(),
        raw_line_count: 10,
        compacted_line_count: 10,
        has_fatal_trace: false,
        content_text: stderr_storm,
        artifact_ref: Some(artifact_ref.clone()),
        created_at_ms: 1_700_000_185_001,
    })?;

    let stdout_signal = concat!(
        "Epoch 1 | Step 48 | train/loss: 1.42 | val/acc@1: 55.00%\n",
        "Epoch 1 | Step 49 | train/loss: 1.38 | val/acc@1: 56.10%\n",
        "Epoch 1 | Step 50 | train/loss: NaN | val/acc@1: 12.50%\n",
        "WARNING: loss is NaN detected after mixed precision overflow\n"
    );
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stdout,
        seq: 2,
        raw_bytes: stdout_signal.len(),
        compacted_bytes: stdout_signal.len(),
        raw_line_count: 4,
        compacted_line_count: 4,
        has_fatal_trace: false,
        content_text: stdout_signal.to_owned(),
        artifact_ref: Some(artifact_ref),
        created_at_ms: 1_700_000_185_002,
    })?;

    let tight_json = runtime.query_log_and_metrics_json(
        RequestId::new("req_warn_tight")?,
        LogAndMetricsInput {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(4),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(tight_json.len() <= MAX_ENVELOPE_BYTES);
    let tight_parsed: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(tight_json.as_str())?;
    let tight_data = tight_parsed.data.ok_or("missing tight warn data")?;
    assert_eq!(tight_data.log_lines.len(), 4);
    assert!(
        tight_data
            .log_lines
            .iter()
            .all(|l| l.stream == LogStream::Stdout)
    );
    assert!(tight_data.log_lines[0].text.contains("train/loss: NaN"));
    assert!(
        tight_data.log_lines[1]
            .text
            .contains("loss is NaN detected")
    );
    assert!(tight_data.log_lines[2].text.contains("Step 48"));
    assert!(tight_data.log_lines[3].text.contains("Step 49"));

    let full_json = runtime.query_log_and_metrics_json(
        RequestId::new("req_warn_full")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(full_json.len() <= MAX_ENVELOPE_BYTES);
    let full_parsed: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(full_json.as_str())?;
    let full_data = full_parsed.data.ok_or("missing full warn data")?;
    let full_lines: Vec<&str> = full_data
        .log_lines
        .iter()
        .map(|l| l.text.as_str())
        .collect();
    let warn_count = full_lines
        .iter()
        .filter(|l| l.contains("FutureWarning") || l.contains("warnings.warn("))
        .count();
    assert!(warn_count <= 2);

    let anom_pos = full_lines
        .iter()
        .position(|l| l.contains("loss is NaN detected"))
        .ok_or("missing anomaly line in summary")?;
    let ctx_pos = full_lines
        .iter()
        .position(|l| l.contains("Step 49"))
        .ok_or("missing context stdout line in summary")?;
    let first_warn_pos = full_lines
        .iter()
        .position(|l| l.contains("FutureWarning") || l.contains("warnings.warn("));
    assert!(anom_pos < ctx_pos);
    if let Some(warn_idx) = first_warn_pos {
        assert!(ctx_pos < warn_idx);
    }
    Ok(())
}

#[test]
fn submit_with_bounded_wait_returns_terminal_status_and_inline_summary_for_success_and_failure()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("bounded_wait_submit_terminal")?;
        let store = Arc::new(InMemoryStore::new());

        let mut deep_tb = vec![
            "Traceback (most recent call last):".to_owned(),
            "  File \"/workspace/paper_repro/train.py\", line 142, in main".to_owned(),
            "    outputs = model(batch_ids, attention_mask=mask)".to_owned(),
            "  File \"/workspace/paper_repro/models/attention.py\", line 87, in forward".to_owned(),
            "    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)".to_owned(),
        ];
        for idx in 1..=15u32 {
            deep_tb.push(format!(
                "  File \"/opt/conda/lib/python3.11/site-packages/torch/nn/modules/layer_{idx}.py\", line {}, in _call_impl",
                100 + idx * 7
            ));
            deep_tb.push(format!("    return forward_call_{idx}(*args, **kwargs)"));
        }
        deep_tb.push(
            "  File \"/opt/conda/lib/python3.11/site-packages/torch/nn/functional.py\", line 5512, in scaled_dot_product_attention"
                .to_owned(),
        );
        deep_tb.push(
            "    return torch._C._nn.scaled_dot_product_attention(query, key, value, attn_mask)"
                .to_owned(),
        );
        deep_tb.push("RuntimeError: Expected attn_mask dtype bool or float, got int64".to_owned());
        let deep_tb_bytes = format!("{}\n", deep_tb.join("\n")).into_bytes();

        let executor = Arc::new(FakeExecutor::sequential(vec![
            FakeRouteOutcome {
                chunks: vec![(
                    LogStream::Stdout,
                    b"NOISE: warmup\nstep=10 loss=0.85 acc=0.72\nstep=20 loss=0.31 acc=0.91\n"
                        .to_vec(),
                )],
                exit_code: Some(0),
                os_pid: Some(7101),
            },
            FakeRouteOutcome {
                chunks: vec![
                    (LogStream::Stdout, b"step=1 loss=2.40\n".to_vec()),
                    (LogStream::Stderr, deep_tb_bytes),
                ],
                exit_code: Some(1),
                os_pid: Some(7102),
            },
        ]));
        let clock = Arc::new(FakeClock::new(1_700_000_200_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let mut ok_input = sample_submit_input("fast_success", None);
        ok_input.wait_secs = Some(MAX_WAIT_SECS);
        let ok_json = runtime
            .submit_experiment_json(RequestId::new("req_bw_ok")?, ok_input)
            .await;
        assert!(ok_json.len() <= MAX_ENVELOPE_BYTES);
        let ok_env: ResponseEnvelope<ExpSubmitData> = serde_json::from_str(ok_json.as_str())?;
        assert_eq!(ok_env.status, EnvelopeStatus::Ok);
        assert!(!ok_env.truncated);
        let ok_data = ok_env.data.ok_or("missing bounded success submit data")?;
        assert_eq!(ok_data.status, ExperimentStatus::Succeeded);
        assert_eq!(ok_data.exit_code, Some(0));
        assert!(!ok_data.deduplicated);
        assert!(ok_data.next_hint.contains("completed"));
        let ok_summary = ok_data.summary.ok_or("missing inline summary on success")?;
        assert_eq!(ok_summary.mode, LogQueryMode::Summary);
        assert!(ok_summary.log_lines.len() <= 12);
        assert!(
            ok_summary
                .metrics
                .iter()
                .any(|m| m.name == "loss" && m.value_f64 == Some(0.31))
        );
        assert!(
            ok_summary
                .metrics
                .iter()
                .any(|m| m.name == "acc" && m.value_f64 == Some(0.91))
        );

        let mut fail_input = sample_submit_input("fast_fail_tb", None);
        fail_input.wait_secs = Some(5);
        let fail_json = runtime
            .submit_experiment_json(RequestId::new("req_bw_fail")?, fail_input)
            .await;
        assert!(fail_json.len() <= MAX_ENVELOPE_BYTES);
        let fail_env: ResponseEnvelope<ExpSubmitData> = serde_json::from_str(fail_json.as_str())?;
        assert_eq!(fail_env.status, EnvelopeStatus::Ok);
        assert!(!fail_env.truncated);
        let fail_data = fail_env.data.ok_or("missing bounded failure submit data")?;
        assert_eq!(fail_data.status, ExperimentStatus::Failed);
        assert_eq!(fail_data.exit_code, Some(1));
        assert!(fail_data.next_hint.contains("completed"));
        let fail_summary = fail_data
            .summary
            .ok_or("missing inline summary on failure")?;
        assert_eq!(fail_summary.mode, LogQueryMode::Summary);
        assert!(fail_summary.compression.has_fatal_trace);
        assert!(fail_summary.log_lines.len() <= 12);
        let joined = fail_summary
            .log_lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("train.py\", line 142"));
        assert!(joined.contains("attention.py\", line 87"));
        assert!(joined.contains("[... 15 library frames omitted ...]"));
        assert!(joined.contains("Expected attn_mask dtype bool or float, got int64"));
        assert!(!joined.contains("layer_7.py"));
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn slow_submit_bounded_wait_returns_running_then_status_wait_returns_terminal_summary()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("bounded_wait_slow_then_status")?;
        let store = Arc::new(InMemoryStore::new());
        let emitted = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let executor = Arc::new(FakeExecutor::emit_then_wait_for_release(
            vec![(LogStream::Stdout, b"step=5 loss=0.64 acc=0.80\n".to_vec())],
            Arc::clone(&emitted),
            Arc::clone(&release),
            Some(0),
            7201,
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_205_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let mut slow_input = sample_submit_input("slow_job", None);
        slow_input.wait_secs = Some(1);
        let submit_json = runtime
            .submit_experiment_json(RequestId::new("req_bw_slow_submit")?, slow_input)
            .await;
        assert!(submit_json.len() <= MAX_ENVELOPE_BYTES);
        assert!(!submit_json.as_str().contains("\"summary\""));
        assert!(!submit_json.as_str().contains("\"exit_code\""));
        let submit_env: ResponseEnvelope<ExpSubmitData> =
            serde_json::from_str(submit_json.as_str())?;
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let submit_data = submit_env.data.ok_or("missing slow submit data")?;
        assert_eq!(submit_data.status, ExperimentStatus::Running);
        assert_eq!(submit_data.exit_code, None);
        assert!(submit_data.summary.is_none());
        assert!(submit_data.next_hint.contains("still running"));

        let exp_id = submit_data.exp_id;

        let status_still_running_json = runtime
            .control_experiment_json(
                RequestId::new("req_bw_status_still_running")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id.clone()),
                    reason: None,
                    wait_secs: Some(1),
                },
            )
            .await;
        assert!(status_still_running_json.len() <= MAX_ENVELOPE_BYTES);
        let status_still_running_env: ResponseEnvelope<ExpControlData> =
            serde_json::from_str(status_still_running_json.as_str())?;
        let status_still_running = status_still_running_env
            .data
            .ok_or("missing still-running status wait data")?;
        assert_eq!(
            status_still_running.current_status,
            Some(ExperimentStatus::Running)
        );
        assert_eq!(status_still_running.exit_code, None);
        assert!(status_still_running.summary.is_none());

        let release_for_task = Arc::clone(&release);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(60)).await;
            release_for_task.notify_waiters();
        });

        let status_json = runtime
            .control_experiment_json(
                RequestId::new("req_bw_status_wait")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id.clone()),
                    reason: None,
                    wait_secs: Some(5),
                },
            )
            .await;
        assert!(status_json.len() <= MAX_ENVELOPE_BYTES);
        let status_env: ResponseEnvelope<ExpControlData> =
            serde_json::from_str(status_json.as_str())?;
        assert_eq!(status_env.status, EnvelopeStatus::Ok);
        let status_data = status_env.data.ok_or("missing status wait data")?;
        assert_eq!(status_data.previous_status, Some(ExperimentStatus::Running));
        assert_eq!(
            status_data.current_status,
            Some(ExperimentStatus::Succeeded)
        );
        assert_eq!(status_data.exit_code, Some(0));
        let summary = status_data
            .summary
            .ok_or("missing inline summary from status wait")?;
        assert_eq!(summary.mode, LogQueryMode::Summary);
        assert!(
            summary
                .metrics
                .iter()
                .any(|m| m.name == "loss" && m.value_f64 == Some(0.64))
        );

        let already_done_json = runtime
            .control_experiment_json(
                RequestId::new("req_bw_status_terminal")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id),
                    reason: None,
                    wait_secs: Some(5),
                },
            )
            .await;
        assert!(already_done_json.len() <= MAX_ENVELOPE_BYTES);
        let already_done_env: ResponseEnvelope<ExpControlData> =
            serde_json::from_str(already_done_json.as_str())?;
        let already_done = already_done_env
            .data
            .ok_or("missing terminal status wait data")?;
        assert_eq!(
            already_done.previous_status,
            Some(ExperimentStatus::Succeeded)
        );
        assert_eq!(
            already_done.current_status,
            Some(ExperimentStatus::Succeeded)
        );
        assert_eq!(already_done.exit_code, Some(0));
        assert!(already_done.summary.is_some());
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn deduplicated_submit_with_bounded_wait_awaits_inflight_and_returns_inline_summary()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("bounded_wait_dedup")?;
        let store = Arc::new(InMemoryStore::new());
        let emitted = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let executor = Arc::new(FakeExecutor::emit_then_wait_for_release(
            vec![(LogStream::Stdout, b"step=3 loss=0.45 acc=0.88\n".to_vec())],
            Arc::clone(&emitted),
            Arc::clone(&release),
            Some(0),
            7301,
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_210_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let first_env = runtime
            .submit_experiment(
                RequestId::new("req_dedup_bw_1")?,
                sample_submit_input("dedup_wait_job", Some("idem_bw_01")),
            )
            .await;
        let first_data = first_env.data.ok_or("missing first submit data")?;
        assert!(!first_data.deduplicated);
        tokio::time::timeout(Duration::from_secs(2), emitted.notified()).await?;

        let release_for_task = Arc::clone(&release);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(60)).await;
            release_for_task.notify_waiters();
        });

        let mut dedup_wait_input = sample_submit_input("dedup_wait_job", Some("idem_bw_01"));
        dedup_wait_input.wait_secs = Some(5);
        let dedup_json = runtime
            .submit_experiment_json(RequestId::new("req_dedup_bw_2")?, dedup_wait_input)
            .await;
        assert!(dedup_json.len() <= MAX_ENVELOPE_BYTES);
        let dedup_env: ResponseEnvelope<ExpSubmitData> = serde_json::from_str(dedup_json.as_str())?;
        assert_eq!(dedup_env.status, EnvelopeStatus::Ok);
        let dedup_data = dedup_env.data.ok_or("missing dedup wait data")?;
        assert!(dedup_data.deduplicated);
        assert_eq!(dedup_data.exp_id, first_data.exp_id);
        assert_eq!(dedup_data.status, ExperimentStatus::Succeeded);
        assert_eq!(dedup_data.exit_code, Some(0));
        assert!(dedup_data.next_hint.contains("completed"));
        let summary = dedup_data
            .summary
            .ok_or("missing inline summary on deduplicated bounded wait")?;
        assert!(
            summary
                .metrics
                .iter()
                .any(|m| m.name == "acc" && m.value_f64 == Some(0.88))
        );
        assert_eq!(executor.invocation_count(), 1);

        let mut dedup_zero_input = sample_submit_input("dedup_wait_job", Some("idem_bw_01"));
        dedup_zero_input.wait_secs = Some(0);
        let dedup_zero_env = runtime
            .submit_experiment(RequestId::new("req_dedup_bw_0")?, dedup_zero_input)
            .await;
        let dedup_zero_data = dedup_zero_env.data.ok_or("missing dedup zero data")?;
        assert!(dedup_zero_data.deduplicated);
        assert_eq!(dedup_zero_data.status, ExperimentStatus::Succeeded);
        assert_eq!(dedup_zero_data.exit_code, None);
        assert!(dedup_zero_data.summary.is_none());
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn control_retry_with_bounded_wait_returns_terminal_status_and_inline_summary()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("bounded_wait_retry")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::sequential(vec![
            FakeRouteOutcome {
                chunks: vec![(
                    LogStream::Stderr,
                    b"Traceback (most recent call last):\n  File \"/workspace/train.py\", line 18, in main\n    step()\nRuntimeError: shape mismatch\n"
                        .to_vec(),
                )],
                exit_code: Some(1),
                os_pid: Some(7401),
            },
            FakeRouteOutcome {
                chunks: vec![(
                    LogStream::Stdout,
                    b"step=10 loss=0.52 acc=0.81\nstep=20 loss=0.19 acc=0.94\n".to_vec(),
                )],
                exit_code: Some(0),
                os_pid: Some(7402),
            },
        ]));
        let clock = Arc::new(FakeClock::new(1_700_000_215_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::clone(&clock) as Arc<dyn siftrun_core::Clock>,
            config,
        )?;

        let mut first_input = sample_submit_input("repro_loop", None);
        first_input.wait_secs = Some(5);
        let first_json = runtime
            .submit_experiment_json(RequestId::new("req_retry_bw_submit")?, first_input)
            .await;
        assert!(first_json.len() <= MAX_ENVELOPE_BYTES);
        let first_env: ResponseEnvelope<ExpSubmitData> = serde_json::from_str(first_json.as_str())?;
        let first_data = first_env.data.ok_or("missing initial failing submit")?;
        assert_eq!(first_data.status, ExperimentStatus::Failed);
        assert_eq!(first_data.exit_code, Some(1));
        let first_summary = first_data
            .summary
            .ok_or("missing initial failure inline summary")?;
        assert!(
            first_summary
                .log_lines
                .iter()
                .any(|l| l.text.contains("RuntimeError: shape mismatch"))
        );

        clock.advance(250);
        let retry_json = runtime
            .control_experiment_json(
                RequestId::new("req_retry_bw_retry")?,
                ExpControlInput {
                    action: ControlAction::Retry,
                    exp_id: Some(first_data.exp_id.clone()),
                    reason: Some("fixed_tensor_shape".to_owned()),
                    wait_secs: Some(5),
                },
            )
            .await;
        assert!(retry_json.len() <= MAX_ENVELOPE_BYTES);
        let retry_env: ResponseEnvelope<ExpControlData> =
            serde_json::from_str(retry_json.as_str())?;
        assert_eq!(retry_env.status, EnvelopeStatus::Ok);
        assert!(!retry_env.truncated);
        let retry_data = retry_env.data.ok_or("missing retry bounded wait data")?;
        assert_eq!(retry_data.exp_id, Some(first_data.exp_id));
        assert_eq!(retry_data.previous_status, Some(ExperimentStatus::Failed));
        assert_eq!(retry_data.current_status, Some(ExperimentStatus::Succeeded));
        assert_eq!(retry_data.exit_code, Some(0));
        let new_exp_id = retry_data.new_exp_id.ok_or("missing retry new_exp_id")?;
        let retry_summary = retry_data
            .summary
            .ok_or("missing inline summary from retry bounded wait")?;
        assert_eq!(retry_summary.exp_id, new_exp_id);
        assert_eq!(retry_summary.mode, LogQueryMode::Summary);
        assert!(
            retry_summary
                .metrics
                .iter()
                .any(|m| m.name == "loss" && m.value_f64 == Some(0.19))
        );
        assert!(
            retry_summary
                .metrics
                .iter()
                .any(|m| m.name == "acc" && m.value_f64 == Some(0.94))
        );
        assert_eq!(executor.invocation_count(), 2);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn wait_secs_validation_and_zero_or_none_instant_async_non_regression() -> Result<(), Box<dyn Error>>
{
    run_async(async {
        let temp = TempWorkspace::new("bounded_wait_validation_and_async")?;
        let store = Arc::new(InMemoryStore::new());
        let emitted = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let executor = Arc::new(FakeExecutor::emit_then_wait_for_release(
            vec![(LogStream::Stdout, b"step=1 loss=0.9\n".to_vec())],
            Arc::clone(&emitted),
            Arc::clone(&release),
            Some(0),
            7501,
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_220_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let mut invalid_submit = sample_submit_input("too_long_wait", None);
        invalid_submit.wait_secs = Some(MAX_WAIT_SECS + 1);
        let invalid_submit_env = runtime
            .submit_experiment(RequestId::new("req_bw_inv_sub")?, invalid_submit)
            .await;
        assert_eq!(invalid_submit_env.status, EnvelopeStatus::Error);
        assert_eq!(
            invalid_submit_env.error.map(|e| e.code),
            Some(ErrorCode::InvalidInput)
        );
        assert_eq!(executor.invocation_count(), 0);

        for action in [
            ControlAction::Status,
            ControlAction::Retry,
            ControlAction::Cancel,
            ControlAction::RecoverOrphans,
        ] {
            let invalid_ctl_env = runtime
                .control_experiment(
                    RequestId::new("req_bw_inv_ctl")?,
                    ExpControlInput {
                        action,
                        exp_id: Some(ExperimentId::new("exp_any_001")?),
                        reason: None,
                        wait_secs: Some(MAX_WAIT_SECS + 1),
                    },
                )
                .await;
            assert_eq!(invalid_ctl_env.status, EnvelopeStatus::Error);
            assert_eq!(
                invalid_ctl_env.error.map(|e| e.code),
                Some(ErrorCode::InvalidInput)
            );
        }

        let started_none = std::time::Instant::now();
        let none_env = runtime
            .submit_experiment(
                RequestId::new("req_bw_none")?,
                sample_submit_input("async_none", None),
            )
            .await;
        assert!(started_none.elapsed() < Duration::from_millis(500));
        let none_data = none_env.data.ok_or("missing wait_secs=None submit data")?;
        assert_eq!(none_data.status, ExperimentStatus::Queued);
        assert_eq!(none_data.exit_code, None);
        assert!(none_data.summary.is_none());

        tokio::time::timeout(Duration::from_secs(2), emitted.notified()).await?;

        let started_status_zero = std::time::Instant::now();
        let status_zero_env = runtime
            .control_experiment(
                RequestId::new("req_bw_status_zero")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(none_data.exp_id.clone()),
                    reason: None,
                    wait_secs: Some(0),
                },
            )
            .await;
        assert!(started_status_zero.elapsed() < Duration::from_millis(500));
        let status_zero_data = status_zero_env
            .data
            .ok_or("missing wait_secs=0 status data")?;
        assert_eq!(
            status_zero_data.current_status,
            Some(ExperimentStatus::Running)
        );
        assert!(status_zero_data.summary.is_none());

        release.notify_waiters();
        let _ = runtime.wait_for_experiment(&none_data.exp_id).await?;

        let status_after_none = runtime
            .control_experiment(
                RequestId::new("req_bw_status_after_none")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(none_data.exp_id),
                    reason: None,
                    wait_secs: None,
                },
            )
            .await;
        let status_after_data = status_after_none
            .data
            .ok_or("missing wait_secs=None terminal status data")?;
        assert_eq!(
            status_after_data.current_status,
            Some(ExperimentStatus::Succeeded)
        );
        assert_eq!(status_after_data.exit_code, Some(0));
        assert!(status_after_data.summary.is_none());

        let mut zero_input = sample_submit_input("async_zero", None);
        zero_input.wait_secs = Some(0);
        let started_zero = std::time::Instant::now();
        let zero_env = runtime
            .submit_experiment(RequestId::new("req_bw_zero")?, zero_input)
            .await;
        assert!(started_zero.elapsed() < Duration::from_millis(500));
        let zero_data = zero_env.data.ok_or("missing wait_secs=0 submit data")?;
        assert_eq!(zero_data.status, ExperimentStatus::Queued);
        assert_eq!(zero_data.exit_code, None);
        assert!(zero_data.summary.is_none());

        tokio::time::timeout(Duration::from_secs(2), emitted.notified()).await?;
        release.notify_waiters();
        let _ = runtime.wait_for_experiment(&zero_data.exp_id).await?;
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn slow_retry_bounded_wait_returns_running_and_heavy_inline_summary_stays_under_4kb()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("bounded_wait_slow_retry_and_4kb")?;
        let store = Arc::new(InMemoryStore::new());
        let emitted = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let executor = Arc::new(FakeExecutor::emit_then_wait_for_release(
            vec![(LogStream::Stdout, b"step=1 loss=0.77\n".to_vec())],
            Arc::clone(&emitted),
            Arc::clone(&release),
            Some(0),
            7601,
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_225_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::clone(&clock) as Arc<dyn siftrun_core::Clock>,
            config,
        )?;

        let failed_id = ExperimentId::new("exp_failed_seed_retry")?;
        store.create_experiment(&NewExperiment {
            exp_id: failed_id.clone(),
            workspace_id: WorkspaceId::new("lab_ws")?,
            name: "seeded_fail".to_owned(),
            idempotency_key: None,
            command: vec!["python".to_owned(), "train.py".to_owned()],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 60,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: 1_700_000_224_000,
        })?;
        store.transition_status(&StatusTransition {
            exp_id: failed_id.clone(),
            expected_from: ExperimentStatus::Queued,
            to_status: ExperimentStatus::Failed,
            reason: "seeded_failure".to_owned(),
            exit_code: Some(1),
            os_pid: None,
            now_ms: 1_700_000_224_100,
        })?;

        let slow_retry_json = runtime
            .control_experiment_json(
                RequestId::new("req_bw_slow_retry")?,
                ExpControlInput {
                    action: ControlAction::Retry,
                    exp_id: Some(failed_id),
                    reason: Some("retry_slow_run".to_owned()),
                    wait_secs: Some(1),
                },
            )
            .await;
        assert!(slow_retry_json.len() <= MAX_ENVELOPE_BYTES);
        let slow_retry_env: ResponseEnvelope<ExpControlData> =
            serde_json::from_str(slow_retry_json.as_str())?;
        assert_eq!(slow_retry_env.status, EnvelopeStatus::Ok);
        let slow_retry = slow_retry_env
            .data
            .ok_or("missing slow retry bounded wait data")?;
        assert_eq!(slow_retry.previous_status, Some(ExperimentStatus::Failed));
        assert_eq!(slow_retry.current_status, Some(ExperimentStatus::Running));
        assert_eq!(slow_retry.exit_code, None);
        assert!(slow_retry.summary.is_none());
        let retry_new_id = slow_retry.new_exp_id.ok_or("missing slow retry exp_id")?;

        release.notify_waiters();
        let finished_retry = runtime.wait_for_experiment(&retry_new_id).await?;
        assert_eq!(finished_retry.status, ExperimentStatus::Succeeded);

        let heavy_temp = TempWorkspace::new("bounded_wait_heavy_4kb")?;
        let heavy_store = Arc::new(InMemoryStore::new());
        let mut huge_stderr = String::new();
        for idx in 0..40u32 {
            huge_stderr.push_str(&format!("RuntimeError frame_{idx}: {}\n", "E".repeat(420)));
        }
        let heavy_exec = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stderr, huge_stderr.into_bytes())],
            Some(1),
            Some(7602),
        ));
        let heavy_runtime = WorkerRuntime::new(
            Arc::clone(&heavy_store) as Arc<dyn ExperimentStore>,
            executors_from_iter(
                [Arc::clone(&heavy_exec) as Arc<dyn siftrun_core::CommandExecutor>],
            ),
            Arc::new(FakeLogProcessor),
            Arc::new(WarningAuditorStub::new(64)),
            Arc::new(FakeClock::new(1_700_000_226_000)),
            make_config(heavy_temp.path.clone(), false, 1_000)?,
        )?;

        let mut heavy_input = sample_submit_input("heavy_inline", None);
        heavy_input.wait_secs = Some(5);
        let heavy_json = heavy_runtime
            .submit_experiment_json(RequestId::new("req_bw_heavy")?, heavy_input)
            .await;
        assert!(heavy_json.len() <= MAX_ENVELOPE_BYTES);
        let heavy_env: ResponseEnvelope<ExpSubmitData> = serde_json::from_str(heavy_json.as_str())?;
        assert_eq!(heavy_env.status, EnvelopeStatus::Ok);
        let heavy_data = heavy_env.data.ok_or("missing heavy inline submit data")?;
        assert_eq!(heavy_data.status, ExperimentStatus::Failed);
        assert_eq!(heavy_data.exit_code, Some(1));
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn submit_with_execution_error_emits_synthetic_stderr_into_inline_summary_and_tail()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("exec_err_synthetic_stderr")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::failing_with_error(
            "failed to spawn command 'torchrun': not found",
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_230_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let mut input = sample_submit_input("missing_torchrun", None);
        input.command = vec!["torchrun".to_owned(), "train.py".to_owned()];
        input.wait_secs = Some(5);

        let submit_json = runtime
            .submit_experiment_json(RequestId::new("req_exec_err_1")?, input)
            .await;
        assert!(submit_json.len() <= MAX_ENVELOPE_BYTES);

        let submit_env: ResponseEnvelope<ExpSubmitData> =
            serde_json::from_str(submit_json.as_str())?;
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let submit_data = submit_env.data.ok_or("missing submit data")?;
        assert_eq!(submit_data.status, ExperimentStatus::Failed);
        assert_eq!(submit_data.exit_code, None);

        let summary = submit_data
            .summary
            .ok_or("expected inline summary on execution failure")?;
        assert!(!summary.log_lines.is_empty());
        assert!(summary.log_lines.iter().any(|line| {
            line.stream == LogStream::Stderr
                && line.text.contains("[siftrun] execution_error:")
                && line.text.contains("torchrun")
        }));

        let tail_json = runtime.query_log_and_metrics_json(
            RequestId::new("req_exec_err_tail")?,
            LogAndMetricsInput {
                exp_id: submit_data.exp_id.clone(),
                mode: LogQueryMode::Tail,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(tail_json.len() <= MAX_ENVELOPE_BYTES);
        let tail_env: ResponseEnvelope<LogAndMetricsData> =
            serde_json::from_str(tail_json.as_str())?;
        let tail_data = tail_env.data.ok_or("missing tail data")?;
        assert!(tail_data.log_lines.iter().any(|line| {
            line.stream == LogStream::Stderr
                && line.text.contains("[siftrun] execution_error:")
                && line.text.contains("torchrun")
        }));

        let raw_artifact_path = temp
            .path
            .join(".siftrun/artifacts")
            .join(format!("{}.raw.log", submit_data.exp_id.as_str()));
        let raw_text = std::fs::read_to_string(&raw_artifact_path)?;
        assert!(raw_text.contains("[siftrun] execution_error:"));
        assert!(raw_text.contains("torchrun"));
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn submit_with_silent_timeout_emits_synthetic_stderr_into_inline_summary()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("silent_timeout_synthetic_stderr")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::silent_timed_out(Some(8101)));
        let clock = Arc::new(FakeClock::new(1_700_000_235_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let mut input = sample_submit_input("silent_hang", None);
        input.timeout_secs = Some(45);
        input.wait_secs = Some(5);

        let submit_json = runtime
            .submit_experiment_json(RequestId::new("req_silent_timeout_1")?, input)
            .await;
        assert!(submit_json.len() <= MAX_ENVELOPE_BYTES);

        let submit_env: ResponseEnvelope<ExpSubmitData> =
            serde_json::from_str(submit_json.as_str())?;
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let submit_data = submit_env.data.ok_or("missing timeout submit data")?;
        assert_eq!(submit_data.status, ExperimentStatus::TimedOut);
        assert_eq!(submit_data.exit_code, None);

        let summary = submit_data
            .summary
            .ok_or("expected inline summary on silent timeout")?;
        assert!(summary.log_lines.iter().any(|line| {
            line.stream == LogStream::Stderr
                && line.text.contains("[siftrun] execution_timeout:")
                && line.text.contains("timeout_secs=45")
        }));

        let warn_exp_id = ExperimentId::new("exp_siftrun_diag_priority")?;
        seed_experiment_for_summary_test(&store, &warn_exp_id, "diag_priority")?;
        let artifact_ref =
            ArtifactRef::new(".siftrun/artifacts/exp_siftrun_diag_priority.raw.log")?;
        let stderr_mix = concat!(
            "/opt/conda/lib/python3.11/site-packages/torch/nn/init.py:42: UserWarning: deprecated\n",
            "  warnings.warn(\"deprecated\", UserWarning)\n",
            "[siftrun] execution_timeout: exceeded timeout_secs=45\n"
        );
        store.append_log_chunk(&NewLogChunk {
            exp_id: warn_exp_id.clone(),
            stream: LogStream::Stderr,
            seq: 1,
            raw_bytes: stderr_mix.len(),
            compacted_bytes: stderr_mix.len(),
            raw_line_count: 3,
            compacted_line_count: 3,
            has_fatal_trace: false,
            content_text: stderr_mix.to_owned(),
            artifact_ref: Some(artifact_ref),
            created_at_ms: 1_700_000_235_100,
        })?;
        let prio_json = runtime.query_log_and_metrics_json(
            RequestId::new("req_diag_prio")?,
            LogAndMetricsInput {
                exp_id: warn_exp_id,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(1),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(prio_json.len() <= MAX_ENVELOPE_BYTES);
        let prio_env: ResponseEnvelope<LogAndMetricsData> =
            serde_json::from_str(prio_json.as_str())?;
        let prio_data = prio_env.data.ok_or("missing diag priority data")?;
        assert_eq!(prio_data.log_lines.len(), 1);
        assert!(
            prio_data.log_lines[0]
                .text
                .contains("[siftrun] execution_timeout: exceeded timeout_secs=45")
        );
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn cancelled_experiment_returning_err_does_not_emit_synthetic_execution_error()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("cancel_err_no_diag")?;
        let store = Arc::new(InMemoryStore::new());
        let started = Arc::new(Notify::new());
        let executor = Arc::new(FakeExecutor::wait_for_cancel_then_error(
            Arc::clone(&started),
            "process aborted after cancel",
            8202,
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_240_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_cancel_err_submit")?,
                sample_submit_input("cancel_err_job", None),
            )
            .await;
        let exp_id = submit_env.data.ok_or("missing submit data")?.exp_id;
        tokio::time::timeout(Duration::from_secs(2), started.notified()).await?;

        let cancel_env = runtime
            .control_experiment(
                RequestId::new("req_cancel_err_do")?,
                ExpControlInput {
                    action: ControlAction::Cancel,
                    exp_id: Some(exp_id.clone()),
                    reason: Some("user_stopped".to_owned()),
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(cancel_env.status, EnvelopeStatus::Ok);
        let cancel_data = cancel_env.data.ok_or("missing cancel data")?;
        assert_eq!(
            cancel_data.current_status,
            Some(ExperimentStatus::Cancelled)
        );

        let finished = runtime.wait_for_experiment(&exp_id).await?;
        assert_eq!(finished.status, ExperimentStatus::Cancelled);

        let summary_env = runtime.query_log_and_metrics(
            RequestId::new("req_cancel_err_summary")?,
            LogAndMetricsInput {
                exp_id: exp_id.clone(),
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        let summary_data = summary_env.data.ok_or("missing cancel summary data")?;
        assert!(
            !summary_data
                .log_lines
                .iter()
                .any(|line| line.text.contains("execution_error"))
        );

        let stderr_chunks =
            store.list_log_chunks(&exp_id, Some(LogStream::Stderr), None, 20, false)?;
        assert!(stderr_chunks.is_empty());
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn summary_stdout_pytest_fatal_scoped_ahead_of_35_distinct_teardown_lines()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("summary_stdout_pytest_scope")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(8301)));
    let clock = Arc::new(FakeClock::new(1_700_000_245_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_pytest_stdout_scope")?;
    seed_experiment_for_summary_test(&store, &exp_id, "pytest_stdout_scope")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_pytest_stdout_scope.raw.log")?;

    let mut content = String::new();
    content.push_str(
        "============================= test session starts ==============================\n",
    );
    content.push_str("collected 42 items\n");
    content.push_str("[repeated 40x]\n");
    content.push_str("tests/test_rope.py::test_rotary_emb FAILED\n");
    content.push_str(">       assert torch.allclose(out, ref)\n");
    content.push_str("E       AssertionError: max diff 0.42\n");
    content.push_str("FAILED tests/test_rope.py::test_rotary_emb - AssertionError\n");
    for idx in 1..=35u32 {
        content.push_str(&format!(
            "teardown cleanup step {idx:02}: released temporary cache shard_{idx:02}\n"
        ));
    }

    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stdout,
        seq: 1,
        raw_bytes: content.len(),
        compacted_bytes: content.len(),
        raw_line_count: content.lines().count(),
        compacted_line_count: content.lines().count(),
        has_fatal_trace: true,
        content_text: content,
        artifact_ref: Some(artifact_ref),
        created_at_ms: 1_700_000_245_001,
    })?;

    let bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_pytest_scope_12")?,
        LogAndMetricsInput {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    let data = parsed.data.ok_or("missing pytest scope summary data")?;

    let failed_pos = data
        .log_lines
        .iter()
        .position(|line| {
            line.text
                .contains("FAILED tests/test_rope.py::test_rotary_emb - AssertionError")
        })
        .ok_or("missing FAILED pytest line in summary")?;
    let assertion_pos = data
        .log_lines
        .iter()
        .position(|line| line.text.contains("AssertionError: max diff 0.42"))
        .ok_or("missing AssertionError line in summary")?;
    let trailing_teardown_pos = data
        .log_lines
        .iter()
        .position(|line| line.text.contains("teardown cleanup step 35"))
        .ok_or("expected trailing context teardown line after fatal block")?;
    assert!(assertion_pos < trailing_teardown_pos);
    assert!(failed_pos < trailing_teardown_pos);
    assert!(
        !data
            .log_lines
            .iter()
            .take(trailing_teardown_pos)
            .any(|line| line.text.trim() == "[repeated 40x]")
    );

    let tight = runtime.query_log_and_metrics_json(
        RequestId::new("req_pytest_scope_5")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(5),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(tight.len() <= MAX_ENVELOPE_BYTES);
    let tight_parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(tight.as_str())?;
    let tight_data = tight_parsed
        .data
        .ok_or("missing tight pytest summary data")?;
    assert!(tight_data.log_lines.iter().any(|line| {
        line.text
            .contains("FAILED tests/test_rope.py::test_rotary_emb - AssertionError")
    }));
    assert!(
        tight_data
            .log_lines
            .iter()
            .any(|line| line.text.contains("AssertionError: max diff 0.42"))
    );
    assert!(
        !tight_data
            .log_lines
            .iter()
            .any(|line| line.text.contains("teardown cleanup step 10")
                || line.text.contains("teardown cleanup step 35"))
    );
    Ok(())
}

#[test]
fn summary_stdout_compiler_and_ninja_fatal_scoped_ahead_of_35_distinct_teardown_lines()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("summary_stdout_nvcc_scope")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(8302)));
    let clock = Arc::new(FakeClock::new(1_700_000_250_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_nvcc_stdout_scope")?;
    seed_experiment_for_summary_test(&store, &exp_id, "nvcc_stdout_scope")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_nvcc_stdout_scope.raw.log")?;

    let mut content = String::new();
    for idx in 1..=5u32 {
        content.push_str(&format!("[{idx}/50] Building CUDA object kernel_{idx}.o\n"));
    }
    content.push_str("[repeated 25x]\n");
    content.push_str("csrc/flash_attn.cu:142:21: error: identifier \"__half2\" is undefined\n");
    content.push_str("csrc/kernel.cu(88): error: expected a \";\"\n");
    content.push_str("ninja: build stopped: subcommand failed.\n");
    for idx in 1..=35u32 {
        content.push_str(&format!(
            "cleanup build artifact {idx:02}: removed temp object obj_{idx:02}.o\n"
        ));
    }

    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stdout,
        seq: 1,
        raw_bytes: content.len(),
        compacted_bytes: content.len(),
        raw_line_count: content.lines().count(),
        compacted_line_count: content.lines().count(),
        has_fatal_trace: true,
        content_text: content,
        artifact_ref: Some(artifact_ref.clone()),
        created_at_ms: 1_700_000_250_001,
    })?;

    let bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_nvcc_scope_12")?,
        LogAndMetricsInput {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    let data = parsed.data.ok_or("missing nvcc scope summary data")?;

    let nvcc_pos = data
        .log_lines
        .iter()
        .position(|line| {
            line.text
                .contains("csrc/flash_attn.cu:142:21: error: identifier \"__half2\" is undefined")
        })
        .ok_or("missing nvcc colon compiler error line in summary")?;
    let paren_pos = data
        .log_lines
        .iter()
        .position(|line| {
            line.text
                .contains("csrc/kernel.cu(88): error: expected a \";\"")
        })
        .ok_or("missing nvcc paren compiler error line in summary")?;
    let ninja_pos = data
        .log_lines
        .iter()
        .position(|line| {
            line.text
                .contains("ninja: build stopped: subcommand failed.")
        })
        .ok_or("missing ninja build stopped line in summary")?;
    let teardown_pos = data
        .log_lines
        .iter()
        .position(|line| line.text.contains("cleanup build artifact 35"))
        .ok_or("expected trailing teardown line after fatal block")?;

    assert!(nvcc_pos < teardown_pos);
    assert!(paren_pos < teardown_pos);
    assert!(ninja_pos < teardown_pos);
    assert!(
        !data
            .log_lines
            .iter()
            .take(teardown_pos)
            .any(|line| line.text.trim() == "[repeated 25x]")
    );

    let tight = runtime.query_log_and_metrics_json(
        RequestId::new("req_nvcc_scope_5")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(5),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(tight.len() <= MAX_ENVELOPE_BYTES);
    let tight_parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(tight.as_str())?;
    let tight_data = tight_parsed.data.ok_or("missing tight nvcc summary data")?;
    assert!(tight_data.log_lines.iter().any(|line| {
        line.text
            .contains("csrc/flash_attn.cu:142:21: error: identifier \"__half2\" is undefined")
    }));
    assert!(tight_data.log_lines.iter().any(|line| {
        line.text
            .contains("ninja: build stopped: subcommand failed.")
    }));
    assert!(
        !tight_data
            .log_lines
            .iter()
            .any(|line| line.text.contains("cleanup build artifact 10")
                || line.text.contains("cleanup build artifact 35"))
    );

    let fallback_exp_id = ExperimentId::new("exp_stdout_fatal_fallback")?;
    seed_experiment_for_summary_test(&store, &fallback_exp_id, "stdout_fatal_fallback")?;
    let fallback_chunk = "opaque diagnostic line 1\nopaque diagnostic line 2\n";
    store.append_log_chunk(&NewLogChunk {
        exp_id: fallback_exp_id.clone(),
        stream: LogStream::Stdout,
        seq: 1,
        raw_bytes: fallback_chunk.len(),
        compacted_bytes: fallback_chunk.len(),
        raw_line_count: 2,
        compacted_line_count: 2,
        has_fatal_trace: true,
        content_text: fallback_chunk.to_owned(),
        artifact_ref: Some(artifact_ref),
        created_at_ms: 1_700_000_250_002,
    })?;
    let fallback_env = runtime.query_log_and_metrics(
        RequestId::new("req_stdout_fallback")?,
        LogAndMetricsInput {
            exp_id: fallback_exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(5),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    let fallback_data = fallback_env.data.ok_or("missing fallback summary data")?;
    assert_eq!(fallback_data.log_lines.len(), 2);
    assert!(
        fallback_data
            .log_lines
            .iter()
            .any(|line| line.text.contains("opaque diagnostic line 2"))
    );
    Ok(())
}

#[test]
fn strip_rank_prefix_normalizes_supported_distributed_formats_and_preserves_indent() {
    assert_eq!(
        strip_rank_prefix("[rank0]:   File \"/app/train_ddp.py\", line 95"),
        ("  File \"/app/train_ddp.py\", line 95", true)
    );
    assert_eq!(
        strip_rank_prefix("[rank7]:     loss = trainer.step(batch)"),
        ("    loss = trainer.step(batch)", true)
    );
    assert_eq!(strip_rank_prefix("[rank7]:"), ("", true));
    assert_eq!(strip_rank_prefix("[rank7]: "), ("", true));
    assert_eq!(
        strip_rank_prefix("[RANK12] Traceback (most recent call last):"),
        ("Traceback (most recent call last):", true)
    );
    assert_eq!(
        strip_rank_prefix("[1,0]<stderr>:Traceback (most recent call last):"),
        ("Traceback (most recent call last):", true)
    );
    assert_eq!(
        strip_rank_prefix("[1,3]<STDOUT>:   File \"/app/train.py\", line 10"),
        ("  File \"/app/train.py\", line 10", true)
    );
    assert_eq!(
        strip_rank_prefix("rank0: RuntimeError: NCCL timeout"),
        ("RuntimeError: NCCL timeout", true)
    );
    assert_eq!(
        strip_rank_prefix("Rank 3:   File \"/app/train.py\", line 42"),
        ("  File \"/app/train.py\", line 42", true)
    );
    assert_eq!(
        strip_rank_prefix("[rank0]: \u{9519}\u{8bef}"),
        ("\u{9519}\u{8bef}", true)
    );
    assert_eq!(
        strip_rank_prefix("  File \"/app/train.py\", line 10"),
        ("  File \"/app/train.py\", line 10", false)
    );
    assert_eq!(
        strip_rank_prefix("[1/50] Building CUDA object"),
        ("[1/50] Building CUDA object", false)
    );
    assert_eq!(
        strip_rank_prefix("[rank]: missing digits"),
        ("[rank]: missing digits", false)
    );
    assert_eq!(strip_rank_prefix("rank: 3"), ("rank: 3", false));
    assert_eq!(
        strip_rank_prefix("rank0 missing colon"),
        ("rank0 missing colon", false)
    );
    assert_eq!(
        strip_rank_prefix("[1,\u{4e2d}]<stderr>: boom"),
        ("[1,\u{4e2d}]<stderr>: boom", false)
    );
}

#[test]
fn summary_deduplicates_8rank_ddp_oom_traceback_and_preserves_user_frames_under_4kb()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("summary_ddp_8rank_dedup")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(8401)));
    let clock = Arc::new(FakeClock::new(1_700_000_260_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_ddp_8rank_oom")?;
    seed_experiment_for_summary_test(&store, &exp_id, "ddp_8rank_oom")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_ddp_8rank_oom.raw.log")?;

    let mut content = String::new();
    for rank in 0..8u32 {
        content.push_str(&format!(
            "[rank{rank}]: Traceback (most recent call last):\n"
        ));
        content.push_str(&format!(
            "[rank{rank}]:   File \"/workspace/paper/train_ddp.py\", line 95, in main\n"
        ));
        content.push_str(&format!("[rank{rank}]:     loss = trainer.step(batch)\n"));
        content.push_str(&format!(
            "[rank{rank}]:   File \"/workspace/paper/models/decoder.py\", line 214, in forward\n"
        ));
        content.push_str(&format!(
            "[rank{rank}]:     attn = torch.matmul(q, k.transpose(-2, -1))\n"
        ));
        for k in 0..4u32 {
            content.push_str(&format!(
                "[rank{rank}]:   File \"/opt/conda/lib/python3.11/site-packages/torch/nn/m_{k}.py\", line {}, in _call_impl\n",
                100 + k
            ));
            content.push_str(&format!(
                "[rank{rank}]:     return forward_call(*args, **kwargs)\n"
            ));
        }
        content.push_str(&format!(
            "[rank{rank}]: torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n"
        ));
    }

    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: content.len(),
        compacted_bytes: content.len(),
        raw_line_count: content.lines().count(),
        compacted_line_count: content.lines().count(),
        has_fatal_trace: true,
        content_text: content,
        artifact_ref: Some(artifact_ref.clone()),
        created_at_ms: 1_700_000_260_001,
    })?;

    let bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_ddp_8rank_12")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    assert_eq!(parsed.status, EnvelopeStatus::Ok);
    assert!(!parsed.truncated);
    let data = parsed.data.ok_or("missing ddp 8rank summary data")?;
    let lines: Vec<&str> = data.log_lines.iter().map(|l| l.text.as_str()).collect();
    let joined = lines.join("\n");

    let train_count = lines.iter().filter(|l| l.contains("train_ddp.py")).count();
    let decoder_count = lines
        .iter()
        .filter(|l| l.contains("models/decoder.py"))
        .count();
    let oom_count = lines
        .iter()
        .filter(|l| l.contains("OutOfMemoryError"))
        .count();
    assert_eq!(train_count, 1);
    assert_eq!(decoder_count, 1);
    assert_eq!(oom_count, 1);
    assert!(joined.contains("[... 7 duplicate rank tracebacks collapsed ...]"));
    assert!(joined.contains("[... 3 library frames omitted ...]"));

    let compacted_exp_id = ExperimentId::new("exp_ddp_8rank_compacted")?;
    seed_experiment_for_summary_test(&store, &compacted_exp_id, "ddp_8rank_compacted")?;
    let mut compacted = String::new();
    compacted.push_str("[rank0]: Traceback (most recent call last):\n");
    compacted.push_str("[rank0]:   File \"/workspace/paper/train_ddp.py\", line 95, in main\n");
    compacted.push_str("[rank0]:     loss = trainer.step(batch)\n");
    compacted
        .push_str("[rank0]:   File \"/workspace/paper/models/decoder.py\", line 214, in forward\n");
    compacted.push_str("[rank0]:     attn = torch.matmul(q, k.transpose(-2, -1))\n");
    compacted.push_str(
        "[rank0]:   File \"/opt/conda/lib/python3.11/site-packages/torch/nn/m_0.py\", line 100, in _call_impl\n",
    );
    compacted.push_str("[rank0]:     return forward_call(*args, **kwargs)\n");
    compacted.push_str("[repeated 4x]\n");
    compacted.push_str(
        "[rank0]:   File \"/opt/conda/lib/python3.11/site-packages/torch/nn/m_3.py\", line 103, in _call_impl\n",
    );
    compacted.push_str("[rank0]:     return forward_call(*args, **kwargs)\n");
    compacted.push_str(
        "[rank0]: torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n",
    );
    for rank in 1..7u32 {
        compacted.push_str(&format!(
            "[rank{rank}]: Traceback (most recent call last):\n"
        ));
        compacted.push_str(&format!(
            "[rank{rank}]:   File \"/workspace/paper/train_ddp.py\", line 95, in main\n"
        ));
        compacted.push_str(&format!("[rank{rank}]:     loss = trainer.step(batch)\n"));
        compacted.push_str("[repeated 8x]\n");
        compacted.push_str(&format!(
            "[rank{rank}]:   File \"/opt/conda/lib/python3.11/site-packages/torch/nn/m_3.py\", line 103, in _call_impl\n"
        ));
        compacted.push_str(&format!(
            "[rank{rank}]:     return forward_call(*args, **kwargs)\n"
        ));
        compacted.push_str(&format!(
            "[rank{rank}]: torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n"
        ));
    }
    compacted.push_str("[rank7]: Traceback (most recent call last):\n");
    compacted.push_str("[rank7]:   File \"/workspace/paper/train_ddp.py\", line 95, in main\n");
    compacted.push_str("[rank7]:     loss = trainer.step(batch)\n");
    compacted
        .push_str("[rank7]:   File \"/workspace/paper/models/decoder.py\", line 214, in forward\n");
    compacted.push_str("[rank7]:     attn = torch.matmul(q, k.transpose(-2, -1))\n");
    compacted.push_str("[repeated 4x]\n");
    compacted.push_str(
        "[rank7]:   File \"/opt/conda/lib/python3.11/site-packages/torch/nn/m_2.py\", line 102, in _call_impl\n",
    );
    compacted.push_str("[rank7]:     return forward_call(*args, **kwargs)\n");
    compacted.push_str(
        "[rank7]:   File \"/opt/conda/lib/python3.11/site-packages/torch/nn/m_3.py\", line 103, in _call_impl\n",
    );
    compacted.push_str("[rank7]:     return forward_call(*args, **kwargs)\n");
    compacted.push_str(
        "[rank7]: torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n",
    );

    store.append_log_chunk(&NewLogChunk {
        exp_id: compacted_exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: compacted.len(),
        compacted_bytes: compacted.len(),
        raw_line_count: compacted.lines().count(),
        compacted_line_count: compacted.lines().count(),
        has_fatal_trace: true,
        content_text: compacted,
        artifact_ref: Some(artifact_ref),
        created_at_ms: 1_700_000_260_002,
    })?;

    let compacted_bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_ddp_8rank_compacted_12")?,
        LogAndMetricsInput {
            exp_id: compacted_exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(compacted_bounded.len() <= MAX_ENVELOPE_BYTES);
    let compacted_parsed: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(compacted_bounded.as_str())?;
    let compacted_data = compacted_parsed
        .data
        .ok_or("missing compacted ddp summary data")?;
    let compacted_lines: Vec<&str> = compacted_data
        .log_lines
        .iter()
        .map(|l| l.text.as_str())
        .collect();
    let compacted_joined = compacted_lines.join("\n");
    assert_eq!(
        compacted_lines
            .iter()
            .filter(|l| l.contains("train_ddp.py"))
            .count(),
        1
    );
    assert_eq!(
        compacted_lines
            .iter()
            .filter(|l| l.contains("models/decoder.py"))
            .count(),
        1
    );
    assert_eq!(
        compacted_lines
            .iter()
            .filter(|l| l.contains("OutOfMemoryError"))
            .count(),
        1
    );
    assert!(compacted_joined.contains("[... 7 duplicate rank tracebacks collapsed ...]"));
    Ok(())
}

#[test]
fn summary_preserves_heterogeneous_multirank_errors_without_false_merging()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("summary_ddp_heterogeneous")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(8402)));
    let clock = Arc::new(FakeClock::new(1_700_000_265_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_ddp_heterogeneous")?;
    seed_experiment_for_summary_test(&store, &exp_id, "ddp_heterogeneous")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_ddp_heterogeneous.raw.log")?;

    let content = concat!(
        "[rank0]: Traceback (most recent call last):\n",
        "[rank0]:   File \"/workspace/paper/train_ddp.py\", line 95, in main\n",
        "[rank0]:     loss = trainer.step(batch)\n",
        "[rank0]:   File \"/workspace/paper/models/decoder.py\", line 214, in forward\n",
        "[rank0]:     attn = torch.matmul(q, k.transpose(-2, -1))\n",
        "[rank0]: torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n",
        "[rank3]: Traceback (most recent call last):\n",
        "[rank3]:   File \"/workspace/paper/distributed/comm.py\", line 48, in sync_grads\n",
        "[rank3]:     dist.all_reduce(bucket)\n",
        "[rank3]: RuntimeError: NCCL timeout waiting for collective\n"
    );

    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: content.len(),
        compacted_bytes: content.len(),
        raw_line_count: content.lines().count(),
        compacted_line_count: content.lines().count(),
        has_fatal_trace: true,
        content_text: content.to_owned(),
        artifact_ref: Some(artifact_ref),
        created_at_ms: 1_700_000_265_001,
    })?;

    let bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_ddp_hetero_12")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    let data = parsed
        .data
        .ok_or("missing heterogeneous ddp summary data")?;
    let joined = data
        .log_lines
        .iter()
        .map(|l| l.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");

    assert!(joined.contains("train_ddp.py"));
    assert!(joined.contains("models/decoder.py"));
    assert!(joined.contains("torch.cuda.OutOfMemoryError"));
    assert!(joined.contains("distributed/comm.py"));
    assert!(joined.contains("RuntimeError: NCCL timeout"));
    assert!(!joined.contains("duplicate rank traceback"));
    Ok(())
}

#[test]
fn summary_deduplicates_openmpi_and_plain_rank_prefixed_tracebacks() -> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("summary_openmpi_dedup")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(8403)));
    let clock = Arc::new(FakeClock::new(1_700_000_270_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_openmpi_4rank")?;
    seed_experiment_for_summary_test(&store, &exp_id, "openmpi_4rank")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_openmpi_4rank.raw.log")?;

    let mut content = String::new();
    for rank in 0..4u32 {
        content.push_str(&format!(
            "[1,{rank}]<stderr>:Traceback (most recent call last):\n"
        ));
        content.push_str(&format!(
            "[1,{rank}]<stderr>:  File \"/workspace/paper/train_mpi.py\", line 77, in run\n"
        ));
        content.push_str(&format!("[1,{rank}]<stderr>:    step_fn(batch)\n"));
        for k in 0..3u32 {
            content.push_str(&format!(
                "[1,{rank}]<stderr>:  File \"/opt/venv/lib/python3.11/site-packages/deepspeed/stage_{k}.py\", line {}, in step\n",
                50 + k
            ));
            content.push_str(&format!(
                "[1,{rank}]<stderr>:    self.engine.backward(loss)\n"
            ));
        }
        content.push_str(&format!(
            "[1,{rank}]<stderr>:RuntimeError: ZeRO stage 3 partition mismatch\n"
        ));
    }

    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: content.len(),
        compacted_bytes: content.len(),
        raw_line_count: content.lines().count(),
        compacted_line_count: content.lines().count(),
        has_fatal_trace: true,
        content_text: content,
        artifact_ref: Some(artifact_ref),
        created_at_ms: 1_700_000_270_001,
    })?;

    let bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_openmpi_12")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    let data = parsed.data.ok_or("missing openmpi summary data")?;
    let lines: Vec<&str> = data.log_lines.iter().map(|l| l.text.as_str()).collect();
    let joined = lines.join("\n");

    assert_eq!(
        lines.iter().filter(|l| l.contains("train_mpi.py")).count(),
        1
    );
    assert_eq!(
        lines
            .iter()
            .filter(|l| l.contains("RuntimeError: ZeRO stage 3 partition mismatch"))
            .count(),
        1
    );
    assert!(joined.contains("[... 3 duplicate rank tracebacks collapsed ...]"));
    assert!(joined.contains("[... 2 library frames omitted ...]"));
    Ok(())
}

#[test]
fn summary_collapses_standalone_duplicate_rank_fatal_lines_and_keeps_single_rank_verbatim()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("summary_standalone_rank_fatal")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(8404)));
    let clock = Arc::new(FakeClock::new(1_700_000_275_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_standalone_rank_fatals")?;
    seed_experiment_for_summary_test(&store, &exp_id, "standalone_rank_fatals")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_standalone_rank_fatals.raw.log")?;

    let content = concat!(
        "rank 0: RuntimeError: NCCL communicator aborted\n",
        "rank 1: RuntimeError: NCCL communicator aborted\n",
        "rank 2: RuntimeError: NCCL communicator aborted\n",
        "rank 3: RuntimeError: NCCL communicator aborted\n",
        "rank 4: ValueError: invalid tensor shard\n",
        "rank 5: ValueError: invalid tensor shard\n"
    );

    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: content.len(),
        compacted_bytes: content.len(),
        raw_line_count: content.lines().count(),
        compacted_line_count: content.lines().count(),
        has_fatal_trace: true,
        content_text: content.to_owned(),
        artifact_ref: Some(artifact_ref.clone()),
        created_at_ms: 1_700_000_275_001,
    })?;

    let bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_standalone_rank_12")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    let data = parsed
        .data
        .ok_or("missing standalone rank fatal summary data")?;
    let lines: Vec<&str> = data.log_lines.iter().map(|l| l.text.as_str()).collect();
    assert_eq!(
        lines,
        vec![
            "rank 0: RuntimeError: NCCL communicator aborted",
            "[... 3 duplicate rank fatal lines collapsed ...]",
            "rank 4: ValueError: invalid tensor shard",
            "[... 1 duplicate rank fatal line collapsed ...]",
        ]
    );

    let single_exp = ExperimentId::new("exp_single_nonrank_verbatim")?;
    seed_experiment_for_summary_test(&store, &single_exp, "single_nonrank_verbatim")?;
    let single_tb = concat!(
        "Traceback (most recent call last):\n",
        "  File \"/workspace/train.py\", line 14, in main\n",
        "    step()\n",
        "ValueError: bad batch\n"
    );
    store.append_log_chunk(&NewLogChunk {
        exp_id: single_exp.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: single_tb.len(),
        compacted_bytes: single_tb.len(),
        raw_line_count: 4,
        compacted_line_count: 4,
        has_fatal_trace: true,
        content_text: single_tb.to_owned(),
        artifact_ref: Some(artifact_ref),
        created_at_ms: 1_700_000_275_002,
    })?;

    let single_bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_single_nonrank_12")?,
        LogAndMetricsInput {
            exp_id: single_exp,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(single_bounded.len() <= MAX_ENVELOPE_BYTES);
    let single_parsed: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(single_bounded.as_str())?;
    let single_data = single_parsed
        .data
        .ok_or("missing single nonrank summary data")?;
    let single_lines: Vec<&str> = single_data
        .log_lines
        .iter()
        .map(|l| l.text.as_str())
        .collect();
    let expected: Vec<&str> = single_tb.lines().collect();
    assert_eq!(single_lines, expected);
    Ok(())
}

#[test]
fn summary_deduplicates_six_identical_nonrank_dataloader_tracebacks_within_4kb()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("summary_nonrank_dataloader_dedup")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(8501)));
    let clock = Arc::new(FakeClock::new(1_700_000_280_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_nonrank_dataloader_6x")?;
    seed_experiment_for_summary_test(&store, &exp_id, "nonrank_dataloader_6x")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_nonrank_dataloader_6x.raw.log")?;

    let mut content = String::new();
    for _ in 0..6u32 {
        content.push_str("Traceback (most recent call last):\n");
        content.push_str(
            "  File \"/workspace/paper/datasets/coco_loader.py\", line 64, in __getitem__\n",
        );
        content.push_str("    with open(self.ann_path, 'r') as f:\n");
        for k in 0..3u32 {
            content.push_str(&format!(
                "  File \"/opt/conda/lib/python3.11/site-packages/torch/utils/data/worker_{k}.py\", line {}, in _worker_loop\n",
                40 + k
            ));
            content.push_str("    data = fetcher.fetch(index)\n");
        }
        content.push_str(
            "FileNotFoundError: [Errno 2] No such file or directory: '/data/coco/train2017.json'\n",
        );
    }

    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: content.len(),
        compacted_bytes: content.len(),
        raw_line_count: content.lines().count(),
        compacted_line_count: content.lines().count(),
        has_fatal_trace: true,
        content_text: content,
        artifact_ref: Some(artifact_ref),
        created_at_ms: 1_700_000_280_001,
    })?;

    let bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_nonrank_dl_12")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    assert_eq!(parsed.status, EnvelopeStatus::Ok);
    assert!(!parsed.truncated);
    let data = parsed
        .data
        .ok_or("missing nonrank dataloader summary data")?;
    let lines: Vec<&str> = data.log_lines.iter().map(|l| l.text.as_str()).collect();
    let joined = lines.join("\n");

    assert_eq!(
        lines
            .iter()
            .filter(|l| l.contains("coco_loader.py"))
            .count(),
        1
    );
    assert_eq!(
        lines
            .iter()
            .filter(|l| l.contains("FileNotFoundError"))
            .count(),
        1
    );
    assert!(joined.contains("[... 5 duplicate tracebacks collapsed ...]"));
    assert!(!joined.contains("duplicate rank traceback"));
    assert!(joined.contains("[... 2 library frames omitted ...]"));
    Ok(())
}

#[test]
fn summary_preserves_two_distinct_nonrank_tracebacks_without_false_merging()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("summary_distinct_nonrank_tbs")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(8502)));
    let clock = Arc::new(FakeClock::new(1_700_000_285_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_distinct_nonrank_tbs")?;
    seed_experiment_for_summary_test(&store, &exp_id, "distinct_nonrank_tbs")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_distinct_nonrank_tbs.raw.log")?;

    let content = concat!(
        "Traceback (most recent call last):\n",
        "  File \"/workspace/paper/datasets/coco_loader.py\", line 64, in __getitem__\n",
        "    with open(self.ann_path, 'r') as f:\n",
        "FileNotFoundError: missing train2017.json\n",
        "Traceback (most recent call last):\n",
        "  File \"/workspace/paper/train.py\", line 112, in step\n",
        "    loss = criterion(logits, targets)\n",
        "ValueError: expected target shape (32) got (32, 4)\n"
    );

    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: content.len(),
        compacted_bytes: content.len(),
        raw_line_count: content.lines().count(),
        compacted_line_count: content.lines().count(),
        has_fatal_trace: true,
        content_text: content.to_owned(),
        artifact_ref: Some(artifact_ref),
        created_at_ms: 1_700_000_285_001,
    })?;

    let bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_distinct_nonrank_12")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    let data = parsed.data.ok_or("missing distinct nonrank summary data")?;
    let lines: Vec<&str> = data.log_lines.iter().map(|l| l.text.as_str()).collect();
    let expected: Vec<&str> = content.lines().collect();
    assert_eq!(lines, expected);
    assert!(!lines.join("\n").contains("collapsed"));
    Ok(())
}

#[test]
fn summary_preserves_chronological_order_across_cross_chunk_split_stderr_traceback()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("summary_cross_chunk_tb")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(8503)));
    let clock = Arc::new(FakeClock::new(1_700_000_290_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_cross_chunk_split_tb")?;
    seed_experiment_for_summary_test(&store, &exp_id, "cross_chunk_split_tb")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_cross_chunk_split_tb.raw.log")?;

    let chunk1 = concat!(
        "Traceback (most recent call last):\n",
        "  File \"/workspace/paper/train.py\", line 77, in run_epoch\n",
        "    logits = model(x)\n"
    );
    let interleaved_stdout = "step=10 loss=0.95\n";
    let chunk2 = concat!(
        "  File \"/workspace/paper/models/encoder.py\", line 42, in forward\n",
        "    return self.head(hidden)\n",
        "  File \"/opt/conda/lib/python3.11/site-packages/torch/nn/m_0.py\", line 120, in forward\n",
        "    return self.proj(x)\n",
        "  File \"/opt/conda/lib/python3.11/site-packages/torch/nn/m_1.py\", line 121, in forward\n",
        "    return self.proj(x)\n",
        "ValueError: bad shape\n"
    );

    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: chunk1.len(),
        compacted_bytes: chunk1.len(),
        raw_line_count: chunk1.lines().count(),
        compacted_line_count: chunk1.lines().count(),
        has_fatal_trace: true,
        content_text: chunk1.to_owned(),
        artifact_ref: Some(artifact_ref.clone()),
        created_at_ms: 1_700_000_290_001,
    })?;
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stdout,
        seq: 2,
        raw_bytes: interleaved_stdout.len(),
        compacted_bytes: interleaved_stdout.len(),
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: false,
        content_text: interleaved_stdout.to_owned(),
        artifact_ref: Some(artifact_ref.clone()),
        created_at_ms: 1_700_000_290_002,
    })?;
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 3,
        raw_bytes: chunk2.len(),
        compacted_bytes: chunk2.len(),
        raw_line_count: chunk2.lines().count(),
        compacted_line_count: chunk2.lines().count(),
        has_fatal_trace: false,
        content_text: chunk2.to_owned(),
        artifact_ref: Some(artifact_ref),
        created_at_ms: 1_700_000_290_003,
    })?;

    let bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_cross_chunk_tb_12")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    let data = parsed
        .data
        .ok_or("missing cross-chunk split tb summary data")?;
    let lines: Vec<&str> = data.log_lines.iter().map(|l| l.text.as_str()).collect();

    let pos_train = lines
        .iter()
        .position(|l| l.contains("train.py\", line 77"))
        .ok_or("missing train.py frame")?;
    let pos_encoder = lines
        .iter()
        .position(|l| l.contains("encoder.py\", line 42"))
        .ok_or("missing encoder.py inner frame")?;
    let pos_innermost = lines
        .iter()
        .position(|l| l.contains("m_1.py\", line 121"))
        .ok_or("missing innermost frame")?;
    let pos_val_err = lines
        .iter()
        .position(|l| l.contains("ValueError: bad shape"))
        .ok_or("missing ValueError line")?;

    assert!(pos_train < pos_encoder);
    assert!(pos_encoder < pos_innermost);
    assert!(pos_innermost < pos_val_err);
    Ok(())
}

#[test]
fn submit_with_silent_nonzero_exit_emits_diagnostic_and_hint_into_inline_summary()
-> Result<(), Box<dyn Error>> {
    assert_eq!(
        describe_silent_exit_hint(Some(137)),
        Some("SIGKILL / likely OOM killer")
    );
    assert_eq!(
        describe_silent_exit_hint(Some(139)),
        Some("SIGSEGV / segmentation fault")
    );
    assert_eq!(describe_silent_exit_hint(Some(134)), Some("SIGABRT"));
    assert_eq!(describe_silent_exit_hint(Some(136)), Some("SIGFPE"));
    assert_eq!(describe_silent_exit_hint(Some(143)), Some("SIGTERM"));
    assert_eq!(
        describe_silent_exit_hint(Some(-1073741819)),
        Some("STATUS_ACCESS_VIOLATION")
    );
    assert_eq!(
        describe_silent_exit_hint(Some(-1073741571)),
        Some("STATUS_STACK_OVERFLOW")
    );
    assert_eq!(
        describe_silent_exit_hint(Some(-1073740791)),
        Some("STATUS_STACK_BUFFER_OVERRUN")
    );
    assert_eq!(describe_silent_exit_hint(Some(0)), None);
    assert_eq!(describe_silent_exit_hint(Some(2)), None);
    assert_eq!(describe_silent_exit_hint(None), None);

    run_async(async {
        let temp = TempWorkspace::new("silent_nonzero_exit_137")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(137), Some(8504)));
        let clock = Arc::new(FakeClock::new(1_700_000_295_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let mut input = sample_submit_input("silent_oom_137", None);
        input.wait_secs = Some(5);

        let submit_json = runtime
            .submit_experiment_json(RequestId::new("req_silent_137")?, input)
            .await;
        assert!(submit_json.len() <= MAX_ENVELOPE_BYTES);
        let submit_env: ResponseEnvelope<ExpSubmitData> =
            serde_json::from_str(submit_json.as_str())?;
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let submit_data = submit_env.data.ok_or("missing silent 137 submit data")?;
        assert_eq!(submit_data.status, ExperimentStatus::Failed);
        assert_eq!(submit_data.exit_code, Some(137));

        let summary = submit_data
            .summary
            .ok_or("expected inline summary on silent non-zero exit")?;
        assert!(summary.log_lines.iter().any(|line| {
            line.stream == LogStream::Stderr
                && line.text.contains("[siftrun] process exited silently")
                && line.text.contains("exit_code=137")
                && line.text.contains("SIGKILL / likely OOM killer")
        }));

        let unmapped_exec = Arc::new(FakeExecutor::completing(Vec::new(), Some(2), Some(8506)));
        let unmapped_rt = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([
                Arc::clone(&unmapped_exec) as Arc<dyn siftrun_core::CommandExecutor>
            ]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(FakeClock::new(1_700_000_295_050)),
            make_config(temp.path.clone(), false, 1_000)?,
        )?;
        let mut unmapped_input = sample_submit_input("silent_exit_2", None);
        unmapped_input.wait_secs = Some(5);
        let unmapped_env = unmapped_rt
            .submit_experiment(RequestId::new("req_silent_2")?, unmapped_input)
            .await;
        let unmapped_data = unmapped_env.data.ok_or("missing silent 2 submit data")?;
        assert_eq!(unmapped_data.status, ExperimentStatus::Failed);
        assert_eq!(unmapped_data.exit_code, Some(2));
        let unmapped_summary = unmapped_data
            .summary
            .ok_or("expected inline summary on silent exit 2")?;
        assert!(unmapped_summary.log_lines.iter().any(|line| {
            line.stream == LogStream::Stderr
                && line.text
                    == "[siftrun] process exited silently with exit_code=2 (no stdout/stderr output)"
        }));

        let ok_exec = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(8507)));
        let ok_rt = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&ok_exec) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(FakeClock::new(1_700_000_295_075)),
            make_config(temp.path.clone(), false, 1_000)?,
        )?;
        let mut ok_input = sample_submit_input("silent_exit_0", None);
        ok_input.wait_secs = Some(5);
        let ok_env = ok_rt
            .submit_experiment(RequestId::new("req_silent_0")?, ok_input)
            .await;
        let ok_data = ok_env.data.ok_or("missing silent 0 submit data")?;
        assert_eq!(ok_data.status, ExperimentStatus::Succeeded);
        assert_eq!(ok_data.exit_code, Some(0));
        let ok_summary = ok_data
            .summary
            .ok_or("expected inline summary on silent exit 0")?;
        assert!(ok_summary.log_lines.is_empty());

        let sig_exp = ExperimentId::new("exp_signal_term_priority")?;
        seed_experiment_for_summary_test(&store, &sig_exp, "signal_term_priority")?;
        let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_signal_term_priority.raw.log")?;
        let mixed_stderr = concat!(
            "/opt/conda/lib/python3.11/site-packages/torch/nn/init.py:42: UserWarning: deprecated\n",
            "  warnings.warn(\"deprecated\", UserWarning)\n",
            "[siftrun] terminated_by_signal: signal 9, exit_code 137 (SIGKILL (likely OOM killer))\n"
        );
        store.append_log_chunk(&NewLogChunk {
            exp_id: sig_exp.clone(),
            stream: LogStream::Stderr,
            seq: 1,
            raw_bytes: mixed_stderr.len(),
            compacted_bytes: mixed_stderr.len(),
            raw_line_count: 3,
            compacted_line_count: 3,
            has_fatal_trace: false,
            content_text: mixed_stderr.to_owned(),
            artifact_ref: Some(artifact_ref),
            created_at_ms: 1_700_000_295_100,
        })?;
        let sig_env = runtime.query_log_and_metrics(
            RequestId::new("req_sig_prio_1")?,
            LogAndMetricsInput {
                exp_id: sig_exp,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(1),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        let sig_data = sig_env.data.ok_or("missing signal priority summary data")?;
        assert_eq!(sig_data.log_lines.len(), 1);
        assert!(
            sig_data.log_lines[0]
                .text
                .contains("[siftrun] terminated_by_signal")
        );
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn submit_with_nonzero_exit_and_normal_stderr_does_not_emit_silent_exit_line()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("nonzero_exit_with_stderr")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(
                LogStream::Stderr,
                b"RuntimeError: invalid checkpoint header\n".to_vec(),
            )],
            Some(1),
            Some(8505),
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_300_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let mut input = sample_submit_input("noisy_fail", None);
        input.wait_secs = Some(5);

        let submit_json = runtime
            .submit_experiment_json(RequestId::new("req_noisy_fail_1")?, input)
            .await;
        assert!(submit_json.len() <= MAX_ENVELOPE_BYTES);
        let submit_env: ResponseEnvelope<ExpSubmitData> =
            serde_json::from_str(submit_json.as_str())?;
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let submit_data = submit_env.data.ok_or("missing noisy fail submit data")?;
        assert_eq!(submit_data.status, ExperimentStatus::Failed);
        assert_eq!(submit_data.exit_code, Some(1));

        let summary = submit_data
            .summary
            .ok_or("expected inline summary on failed run")?;
        assert!(summary.log_lines.iter().any(|line| {
            line.text
                .contains("RuntimeError: invalid checkpoint header")
        }));
        assert!(
            !summary
                .log_lines
                .iter()
                .any(|line| line.text.contains("process exited silently"))
        );
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn summary_spare_slots_anchor_start_to_end_trajectory_and_case_tolerant_metric_filter()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("summary_trajectory_anchor")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(8601)));
    let clock = Arc::new(FakeClock::new(1_700_000_310_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_summary_trajectory_001")?;
    seed_experiment_for_summary_test(&store, &exp_id, "convergence_20_steps")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_summary_trajectory_001.raw.log")?;

    let mut metrics = Vec::new();
    for step in 1..=20i64 {
        let loss = 2.0 - ((step - 1) as f64) * 0.06;
        let acc = 60.0 + ((step - 1) as f64) * 1.5;
        let line = format!("step={step} train/loss={loss:.2} val/acc@1={acc:.1}%\n");
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_id.clone(),
            stream: LogStream::Stdout,
            seq: u64::try_from(step)?,
            raw_bytes: line.len(),
            compacted_bytes: line.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: line,
            artifact_ref: Some(artifact_ref.clone()),
            created_at_ms: 1_700_000_310_000 + step,
        })?;
        metrics.push(ExtractedMetric::from_f64(
            "train/loss",
            Some(step),
            Some(1),
            loss,
            None,
            false,
        ));
        metrics.push(ExtractedMetric::from_f64(
            "val/acc@1",
            Some(step),
            Some(1),
            acc,
            Some("%".to_owned()),
            false,
        ));
    }
    store.record_metrics(&exp_id, 20, 1_700_000_310_100, &metrics)?;

    let bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_summary_traj_1")?,
        LogAndMetricsInput {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(bounded.len() <= MAX_ENVELOPE_BYTES);

    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    assert_eq!(parsed.status, EnvelopeStatus::Ok);
    let data = parsed.data.ok_or("missing trajectory summary data")?;
    assert_eq!(data.anomalies_detected, 0);
    assert_eq!(data.metrics.len(), 4);

    let observed: Vec<(&str, Option<i64>)> = data
        .metrics
        .iter()
        .map(|item| (item.name.as_str(), item.step))
        .collect();
    assert_eq!(
        observed,
        vec![
            ("train/loss", Some(20)),
            ("val/acc@1", Some(20)),
            ("train/loss", Some(1)),
            ("val/acc@1", Some(1)),
        ]
    );
    let loss_end = data.metrics[0]
        .value_f64
        .ok_or("missing end train/loss value")?;
    let acc_end = data.metrics[1]
        .value_f64
        .ok_or("missing end val/acc@1 value")?;
    let loss_start = data.metrics[2]
        .value_f64
        .ok_or("missing start train/loss value")?;
    let acc_start = data.metrics[3]
        .value_f64
        .ok_or("missing start val/acc@1 value")?;
    assert!((loss_end - 0.86).abs() < 1e-9);
    assert!((acc_end - 88.5).abs() < 1e-9);
    assert!((loss_start - 2.0).abs() < 1e-9);
    assert!((acc_start - 60.0).abs() < 1e-9);

    let case_tolerant_env = runtime.query_log_and_metrics(
        RequestId::new("req_case_tolerant_metrics_1")?,
        LogAndMetricsInput {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Metrics,
            query: None,
            stream: None,
            metric_names: Some(vec!["Train/Loss".to_owned(), "Val/Acc@1".to_owned()]),
            cursor: None,
            limit: Some(50),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(case_tolerant_env.status, EnvelopeStatus::Ok);
    let case_tolerant_data = case_tolerant_env
        .data
        .ok_or("missing case-tolerant metrics data")?;
    assert_eq!(case_tolerant_data.metrics.len(), 40);
    assert!(
        case_tolerant_data
            .metrics
            .iter()
            .any(|m| m.name == "train/loss")
    );
    assert!(
        case_tolerant_data
            .metrics
            .iter()
            .any(|m| m.name == "val/acc@1")
    );

    store.record_metrics(
        &exp_id,
        21,
        1_700_000_310_200,
        &[ExtractedMetric::from_f64(
            "CustomScore",
            Some(21),
            Some(1),
            0.91,
            None,
            false,
        )],
    )?;
    let exact_custom = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: Some(vec!["CustomScore".to_owned()]),
        limit: 10,
    })?;
    assert_eq!(exact_custom.len(), 1);
    assert_eq!(exact_custom[0].name, "CustomScore");

    let lowered_custom = store.query_metrics(&MetricQuery {
        exp_id,
        names: Some(vec!["customscore".to_owned()]),
        limit: 10,
    })?;
    assert!(lowered_custom.is_empty());
    Ok(())
}

#[test]
fn summary_trajectory_preserves_twelve_distinct_latest_metrics_and_anomalies_first()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("summary_traj_invariants")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(8602)));
    let clock = Arc::new(FakeClock::new(1_700_000_315_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let wide_id = ExperimentId::new("exp_summary_wide_14")?;
    seed_experiment_for_summary_test(&store, &wide_id, "wide_14_metrics")?;
    let mut wide_metrics = Vec::new();
    for step in [1i64, 10i64, 20i64] {
        for idx in 0..14u32 {
            wide_metrics.push(ExtractedMetric::from_f64(
                format!("series_{idx:02}"),
                Some(step),
                Some(1),
                (step as f64) + f64::from(idx) * 0.01,
                None,
                false,
            ));
        }
    }
    store.record_metrics(&wide_id, 1, 1_700_000_315_010, &wide_metrics)?;

    let wide_bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_wide_14_1")?,
        LogAndMetricsInput {
            exp_id: wide_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(wide_bounded.len() <= MAX_ENVELOPE_BYTES);
    let wide_parsed: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(wide_bounded.as_str())?;
    let wide_data = wide_parsed.data.ok_or("missing wide summary data")?;
    assert_eq!(wide_data.metrics.len(), 12);
    let mut wide_names = HashSet::new();
    for item in &wide_data.metrics {
        assert!(!item.is_anomaly);
        assert!(wide_names.insert(item.name.clone()));
        assert_eq!(item.step, Some(20));
    }

    let anom_id = ExperimentId::new("exp_summary_anom_traj")?;
    seed_experiment_for_summary_test(&store, &anom_id, "anom_plus_traj")?;
    let mut anom_metrics = Vec::new();
    for step in 1..=19i64 {
        anom_metrics.push(ExtractedMetric::from_f64(
            "train/loss",
            Some(step),
            Some(1),
            2.0 - ((step - 1) as f64) * 0.05,
            None,
            false,
        ));
        anom_metrics.push(ExtractedMetric::from_f64(
            "val/acc@1",
            Some(step),
            Some(1),
            55.0 + ((step - 1) as f64),
            Some("%".to_owned()),
            false,
        ));
    }
    anom_metrics.push(ExtractedMetric::from_f64(
        "train/loss",
        Some(20),
        Some(1),
        f64::NAN,
        None,
        true,
    ));
    anom_metrics.push(ExtractedMetric::from_f64(
        "grad_norm",
        Some(20),
        Some(1),
        f64::INFINITY,
        None,
        true,
    ));
    anom_metrics.push(ExtractedMetric::from_f64(
        "val/acc@1",
        Some(20),
        Some(1),
        74.0,
        Some("%".to_owned()),
        false,
    ));
    store.record_metrics(&anom_id, 1, 1_700_000_315_020, &anom_metrics)?;

    let anom_bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_anom_traj_1")?,
        LogAndMetricsInput {
            exp_id: anom_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(anom_bounded.len() <= MAX_ENVELOPE_BYTES);
    let anom_parsed: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(anom_bounded.as_str())?;
    let anom_data = anom_parsed.data.ok_or("missing anomaly trajectory data")?;
    assert_eq!(anom_data.anomalies_detected, 2);
    assert_eq!(anom_data.metrics.len(), 5);
    assert!(anom_data.metrics[0].is_anomaly);
    assert!(anom_data.metrics[1].is_anomaly);
    assert_eq!(anom_data.metrics[0].name, "train/loss");
    assert_eq!(
        anom_data.metrics[0].special_value,
        Some(MetricSpecialValue::Nan)
    );
    assert_eq!(anom_data.metrics[1].name, "grad_norm");
    assert_eq!(
        anom_data.metrics[1].special_value,
        Some(MetricSpecialValue::PosInf)
    );

    let non_anomalous_tail: Vec<(&str, Option<i64>)> = anom_data.metrics[2..]
        .iter()
        .map(|item| (item.name.as_str(), item.step))
        .collect();
    assert_eq!(
        non_anomalous_tail,
        vec![
            ("val/acc@1", Some(20)),
            ("train/loss", Some(1)),
            ("val/acc@1", Some(1)),
        ]
    );
    Ok(())
}

#[test]
fn raw_artifact_cap_bounds_disk_file_while_preserving_compacted_logs_and_final_metrics()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("raw_artifact_cap")?;
        let store = Arc::new(InMemoryStore::new());

        let mut chunk1 = String::from("step=1 loss=1.50 acc=0.60\n");
        let filler_a = "A".repeat(72);
        for idx in 0..180u32 {
            chunk1.push_str(&format!("NOISE: burst_head idx={idx:03} pad={filler_a}\n"));
        }
        let mut chunk2 = String::new();
        let filler_b = "B".repeat(72);
        for idx in 0..70u32 {
            chunk2.push_str(&format!("NOISE: burst_tail idx={idx:03} pad={filler_b}\n"));
        }
        chunk2.push_str("step=999 loss=0.125 acc=0.95\nFINAL_RUN_MARKER_COMPLETE\n");
        assert!(chunk1.len() + chunk2.len() >= 20 * 1024);

        let executor = Arc::new(FakeExecutor::completing(
            vec![
                (LogStream::Stdout, chunk1.into_bytes()),
                (LogStream::Stdout, chunk2.into_bytes()),
            ],
            Some(0),
            Some(8603),
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_320_000));
        let config =
            make_config(temp.path.clone(), false, 1_000)?.with_max_raw_artifact_bytes(2_048);

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_raw_cap_1")?,
                sample_submit_input("raw_cap_burst", None),
            )
            .await;
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let exp_id = submit_env.data.ok_or("missing submit data")?.exp_id;
        let finished = runtime.wait_for_experiment(&exp_id).await?;
        assert_eq!(finished.status, ExperimentStatus::Succeeded);

        let raw_artifact_path = temp
            .path
            .join(".siftrun/artifacts")
            .join(format!("{}.raw.log", exp_id.as_str()));
        let persisted_raw = std::fs::read(&raw_artifact_path)?;
        assert!(persisted_raw.len() <= 2_048 + 128);
        let raw_text = String::from_utf8_lossy(&persisted_raw);
        let notice = "[siftrun] raw artifact truncated at 2048 bytes";
        assert_eq!(raw_text.matches(notice).count(), 1);
        assert!(!raw_text.contains("FINAL_RUN_MARKER_COMPLETE"));

        let tail_env = runtime.query_log_and_metrics(
            RequestId::new("req_raw_cap_tail")?,
            LogAndMetricsInput {
                exp_id: exp_id.clone(),
                mode: LogQueryMode::Tail,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(20),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert_eq!(tail_env.status, EnvelopeStatus::Ok);
        let tail_data = tail_env.data.ok_or("missing tail data")?;
        assert!(
            tail_data
                .log_lines
                .iter()
                .any(|line| line.text.contains("FINAL_RUN_MARKER_COMPLETE"))
        );

        let summary_env = runtime.query_log_and_metrics(
            RequestId::new("req_raw_cap_summary")?,
            LogAndMetricsInput {
                exp_id,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert_eq!(summary_env.status, EnvelopeStatus::Ok);
        let summary_data = summary_env.data.ok_or("missing summary data")?;
        let summary_points: Vec<(&str, Option<i64>)> = summary_data
            .metrics
            .iter()
            .map(|m| (m.name.as_str(), m.step))
            .collect();
        assert_eq!(
            summary_points,
            vec![
                ("loss", Some(999)),
                ("acc", Some(999)),
                ("loss", Some(1)),
                ("acc", Some(1)),
            ]
        );
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn worker_config_validate_rejects_raw_artifact_cap_below_1024() -> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("config_raw_cap_validate")?;
    let ws = WorkspaceConfig::default_for_workspace(WorkspaceId::new("lab_ws")?);
    let default_cfg = WorkerConfig::from_workspace(temp.path.clone(), ws);
    assert_eq!(DEFAULT_MAX_RAW_ARTIFACT_BYTES, 64 * 1024 * 1024);
    assert_eq!(
        default_cfg.max_raw_artifact_bytes,
        DEFAULT_MAX_RAW_ARTIFACT_BYTES
    );
    assert!(default_cfg.validate().is_ok());

    let min_ok = default_cfg.clone().with_max_raw_artifact_bytes(1_024);
    assert!(min_ok.validate().is_ok());

    for invalid_bytes in [0u64, 512u64, 1_023u64] {
        let invalid_cfg = default_cfg
            .clone()
            .with_max_raw_artifact_bytes(invalid_bytes);
        let err = invalid_cfg.validate();
        assert!(matches!(err, Err(CoreError::InvalidInput(_))));
    }
    Ok(())
}

fn distinct_teardown_lines(prefix: &str) -> Vec<String> {
    const WORDS: [&str; 18] = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
        "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
    ];
    WORDS
        .iter()
        .map(|w| format!("{prefix} {w}_handle cleaned up"))
        .collect()
}

fn make_chunk_record(
    exp_id: &ExperimentId,
    chunk_id: i64,
    seq: u64,
    stream: LogStream,
    has_fatal_trace: bool,
    content_text: String,
) -> LogChunkRecord {
    let line_count = content_text.lines().count();
    let byte_len = content_text.len();
    LogChunkRecord {
        chunk_id,
        exp_id: exp_id.clone(),
        stream,
        seq,
        raw_bytes: byte_len,
        compacted_bytes: byte_len,
        raw_line_count: line_count,
        compacted_line_count: line_count,
        has_fatal_trace,
        content_text,
        artifact_ref: None,
        created_at_ms: 1_700_000_400_000 + chunk_id,
    }
}

fn assemble_summary_bounded_envelope(
    exp_id: &ExperimentId,
    chunks: &[LogChunkRecord],
    line_limit: usize,
) -> Result<(Vec<String>, usize), Box<dyn Error>> {
    let raw_bytes: u64 = chunks
        .iter()
        .map(|c| u64::try_from(c.raw_bytes).unwrap_or(u64::MAX))
        .sum();
    let compacted_bytes: u64 = chunks
        .iter()
        .map(|c| u64::try_from(c.compacted_bytes).unwrap_or(u64::MAX))
        .sum();
    let has_fatal_trace = chunks.iter().any(|c| c.has_fatal_trace);
    let compression = CompressionStats {
        raw_bytes,
        compacted_bytes,
        compression_ratio: 0.0,
        has_fatal_trace,
    };
    let output = assemble_summary(SummaryAssemblyInput {
        exp_id,
        compression: &compression,
        chunks,
        metric_records: &[],
        artifact_ref: None,
        guard_verdict: None,
        line_limit,
        metric_limit: 12,
        max_data_bytes: None,
    });
    let data = LogAndMetricsData {
        exp_id: exp_id.clone(),
        mode: LogQueryMode::Summary,
        compression,
        log_lines: output.log_lines.clone(),
        metrics: output.metrics,
        anomalies_detected: output.anomalies_detected,
        artifact_ref: None,
        artifacts: Vec::new(),
        compare: None,
        guard_verdict: None,
    };
    let env = ResponseEnvelope::ok("log_and_metrics", RequestId::new("req_c13_summary")?, data);
    let bounded = env.into_bounded_json();
    let lines = output.log_lines.into_iter().map(|l| l.text).collect();
    Ok((lines, bounded.len()))
}

#[test]
fn summary_nontraceback_fatals_hydra_syntax_cmake_ld_make_and_pytest_survive_teardown()
-> Result<(), Box<dyn Error>> {
    let exp_hydra = ExperimentId::new("exp_c13_hydra")?;
    let mut hydra_lines = vec![
        "hydra initializing workspace config".to_owned(),
        "Could not override 'model.hidden_size'.".to_owned(),
        "To append to your config use +model.hidden_size=768".to_owned(),
        "Key 'hidden_size' is not in struct".to_owned(),
        "In 'config': Could not find 'model/resnet'".to_owned(),
        "In \"train\": Could not load \"dataset/imagenet\"".to_owned(),
        "Set the environment variable HYDRA_FULL_ERROR=1 for a complete stack trace.".to_owned(),
    ];
    hydra_lines.extend(distinct_teardown_lines("wrapper teardown"));
    let hydra_chunk = make_chunk_record(
        &exp_hydra,
        1,
        1,
        LogStream::Stdout,
        true,
        format!("{}\n", hydra_lines.join("\n")),
    );
    let (hydra_out, hydra_bytes) =
        assemble_summary_bounded_envelope(&exp_hydra, &[hydra_chunk], 12)?;
    assert!(hydra_bytes <= MAX_ENVELOPE_BYTES);
    assert!(
        hydra_out
            .iter()
            .any(|l| l.contains("Could not override 'model.hidden_size'"))
    );
    assert!(
        hydra_out
            .iter()
            .any(|l| l.contains("Key 'hidden_size' is not in struct"))
    );
    assert!(
        hydra_out
            .iter()
            .any(|l| l.contains("In 'config': Could not find 'model/resnet'"))
    );
    assert!(
        hydra_out
            .iter()
            .any(|l| l.contains("In \"train\": Could not load \"dataset/imagenet\""))
    );
    assert!(hydra_out.iter().any(|l| l.contains("HYDRA_FULL_ERROR=1")));

    let exp_struct_fp = ExperimentId::new("exp_c13_struct_fp")?;
    let mut struct_fp_lines = vec!["this option is not in struct mode".to_owned()];
    struct_fp_lines.extend(distinct_teardown_lines("tail progress"));
    let struct_fp_chunk = make_chunk_record(
        &exp_struct_fp,
        2,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", struct_fp_lines.join("\n")),
    );
    let (struct_fp_out, _) =
        assemble_summary_bounded_envelope(&exp_struct_fp, &[struct_fp_chunk], 5)?;
    assert!(
        !struct_fp_out
            .iter()
            .any(|l| l.contains("is not in struct mode"))
    );

    let exp_syntax = ExperimentId::new("exp_c13_bare_syntax")?;
    let mut syntax_lines = vec![
        "starting python syntax precheck".to_owned(),
        "  File \"models/rope.py\", line 42".to_owned(),
        "    return q * cos + rotate_half(q) * sin(".to_owned(),
        "                                         ^".to_owned(),
        "SyntaxError: '(' was never closed".to_owned(),
    ];
    syntax_lines.extend(distinct_teardown_lines("postrun hook"));
    let syntax_chunk = make_chunk_record(
        &exp_syntax,
        3,
        1,
        LogStream::Stdout,
        true,
        format!("{}\n", syntax_lines.join("\n")),
    );
    let (syntax_out, syntax_bytes) =
        assemble_summary_bounded_envelope(&exp_syntax, &[syntax_chunk], 12)?;
    assert!(syntax_bytes <= MAX_ENVELOPE_BYTES);
    assert!(
        syntax_out
            .iter()
            .any(|l| l.contains("File \"models/rope.py\", line 42"))
    );
    assert!(
        syntax_out
            .iter()
            .any(|l| l.contains("return q * cos + rotate_half(q) * sin("))
    );
    assert!(
        syntax_out
            .iter()
            .any(|l| l.contains("SyntaxError: '(' was never closed"))
    );

    let exp_syntax_cross = ExperimentId::new("exp_c13_bare_syntax_cross_chunk")?;
    let cross_c1 = make_chunk_record(
        &exp_syntax_cross,
        4,
        1,
        LogStream::Stderr,
        false,
        "  File \"models/mlp.py\", line 18\n    x = 1\n".to_owned(),
    );
    let mut cross_tail = vec![
        "    ^".to_owned(),
        "IndentationError: unexpected indent".to_owned(),
    ];
    cross_tail.extend(distinct_teardown_lines("cleanup step"));
    let cross_c2 = make_chunk_record(
        &exp_syntax_cross,
        5,
        2,
        LogStream::Stderr,
        true,
        format!("{}\n", cross_tail.join("\n")),
    );
    let (cross_out, cross_bytes) =
        assemble_summary_bounded_envelope(&exp_syntax_cross, &[cross_c1, cross_c2], 6)?;
    assert!(cross_bytes <= MAX_ENVELOPE_BYTES);
    assert!(
        cross_out
            .iter()
            .any(|l| l.contains("File \"models/mlp.py\", line 18"))
    );
    assert!(
        cross_out
            .iter()
            .any(|l| l.contains("IndentationError: unexpected indent"))
    );

    let exp_syntax_blank = ExperimentId::new("exp_c13_bare_syntax_blank")?;
    let mut blank_lines = vec![
        "  File \"models/empty.py\", line 99".to_owned(),
        String::new(),
        "    ^".to_owned(),
        "TabError: inconsistent use of tabs and spaces in indentation".to_owned(),
    ];
    blank_lines.extend(distinct_teardown_lines("blank teardown"));
    let blank_chunk = make_chunk_record(
        &exp_syntax_blank,
        6,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", blank_lines.join("\n")),
    );
    let (blank_out, _) = assemble_summary_bounded_envelope(&exp_syntax_blank, &[blank_chunk], 6)?;
    assert!(
        blank_out
            .iter()
            .any(|l| l.contains("File \"models/empty.py\", line 99"))
    );
    assert!(blank_out.iter().any(|l| l.contains("TabError:")));

    let exp_file_fp = ExperimentId::new("exp_c13_file_fp")?;
    let mut file_fp_lines = vec![
        "  File \"models/util.py\", line 10".to_owned(),
        "    except ValueError:".to_owned(),
        "      pass".to_owned(),
        "normal continuation line".to_owned(),
    ];
    file_fp_lines.extend(distinct_teardown_lines("normal tail"));
    let file_fp_chunk = make_chunk_record(
        &exp_file_fp,
        7,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", file_fp_lines.join("\n")),
    );
    let (file_fp_out, _) = assemble_summary_bounded_envelope(&exp_file_fp, &[file_fp_chunk], 4)?;
    assert!(
        !file_fp_out
            .iter()
            .any(|l| l.contains("File \"models/util.py\", line 10"))
    );

    let exp_cmake = ExperimentId::new("exp_c13_cmake_ld_make")?;
    let mut cmake_lines = vec![
        "configuring custom cuda extension".to_owned(),
        "CMake Error at CMakeLists.txt:42 (find_package):".to_owned(),
        "/usr/bin/ld: cannot find -lcudart: No such file or directory".to_owned(),
        "ext.o: undefined reference to `cublasGemmEx'".to_owned(),
        "ext.o: multiple definition of `launch_kernel'".to_owned(),
        "collect2: ld returned 1 exit status".to_owned(),
        "make[1]: *** [CMakeFiles/ext.dir/build.make:76: ext.o] Error 1".to_owned(),
        "make: *** [Makefile:12: all] Error 2".to_owned(),
        "bash: line 1: nvcc: command not found".to_owned(),
        "'nvcc' is not recognized as an internal or external command".to_owned(),
        "No module named 'flash_attn'".to_owned(),
    ];
    cmake_lines.extend(distinct_teardown_lines("build wrapper"));
    let cmake_chunk = make_chunk_record(
        &exp_cmake,
        8,
        1,
        LogStream::Stdout,
        true,
        format!("{}\n", cmake_lines.join("\n")),
    );
    let (cmake_out, cmake_bytes) =
        assemble_summary_bounded_envelope(&exp_cmake, &[cmake_chunk], 16)?;
    assert!(cmake_bytes <= MAX_ENVELOPE_BYTES);
    for expected in [
        "CMake Error at CMakeLists.txt:42",
        "cannot find -lcudart",
        "undefined reference to",
        "multiple definition of",
        "ld returned 1 exit status",
        "make[1]: *** ",
        "make: *** ",
        "nvcc: command not found",
        "is not recognized as an internal or external command",
        "No module named 'flash_attn'",
    ] {
        assert!(cmake_out.iter().any(|l| l.contains(expected)));
    }

    let exp_pytest = ExperimentId::new("exp_c13_pytest_assert")?;
    let mut pytest_lines = vec![
        "=================================== FAILURES ==================================="
            .to_owned(),
        ">       assert round(val_acc, 4) == 0.8500".to_owned(),
        "E       assert 0.421 == 0.85".to_owned(),
        "E\tassert expected_dim == actual_dim".to_owned(),
    ];
    for idx in 0..8u32 {
        pytest_lines.push(format!("captured log section layer_{idx} verified"));
    }
    pytest_lines.push("FAILED tests/test_eval.py::test_accuracy - assert 0.421 == 0.85".to_owned());
    pytest_lines.extend(distinct_teardown_lines("pytest fixture teardown"));
    let pytest_chunk = make_chunk_record(
        &exp_pytest,
        9,
        1,
        LogStream::Stdout,
        true,
        format!("{}\n", pytest_lines.join("\n")),
    );
    let (pytest_out, pytest_bytes) =
        assemble_summary_bounded_envelope(&exp_pytest, &[pytest_chunk], 12)?;
    assert!(pytest_bytes <= MAX_ENVELOPE_BYTES);
    assert!(
        pytest_out
            .iter()
            .any(|l| l.contains("E       assert 0.421 == 0.85"))
    );
    assert!(
        pytest_out
            .iter()
            .any(|l| l.contains("E\tassert expected_dim == actual_dim"))
    );
    assert!(
        pytest_out
            .iter()
            .any(|l| l.contains("FAILED tests/test_eval.py::test_accuracy"))
    );

    let exp_pytest_fp = ExperimentId::new("exp_c13_pytest_fp")?;
    let mut pytest_fp_lines = vec![
        "E: informational tag".to_owned(),
        "Epoch 1/10 started".to_owned(),
        "E single space note".to_owned(),
        "E   ".to_owned(),
    ];
    pytest_fp_lines.extend(distinct_teardown_lines("later stdout"));
    let pytest_fp_chunk = make_chunk_record(
        &exp_pytest_fp,
        10,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", pytest_fp_lines.join("\n")),
    );
    let (pytest_fp_out, _) =
        assemble_summary_bounded_envelope(&exp_pytest_fp, &[pytest_fp_chunk], 4)?;
    assert!(
        !pytest_fp_out
            .iter()
            .any(|l| l.contains("E: informational tag") || l.contains("E single space note"))
    );
    Ok(())
}

#[test]
fn summary_demotes_benign_stderr_info_debug_and_tqdm_below_anomaly_stdout_with_safety_guards()
-> Result<(), Box<dyn Error>> {
    let exp_id = ExperimentId::new("exp_c13_stderr_info_vs_nan")?;
    let stderr_info = concat!(
        "INFO:accelerate.utils.modeling:Loaded pretrained weights into ResNet50 backbone\n",
        "INFO:transformers.tokenization_utils_base:loading file tokenizer.json from cache\n",
        "INFO:transformers.configuration_utils:Model config LlamaConfig hidden_size=4096\n",
        "INFO:datasets.builder:Using custom data configuration default-imagenet\n",
        "INFO:datasets.info:Generating train split from cached arrow shards\n",
        "INFO:torch.distributed.nn:Initialized single-node execution context on cuda\n",
        "DEBUG:urllib3.connectionpool:Starting new HTTPS connection\n",
        "[INFO] lightning.pytorch.utilities.rank_zero:GPU available: True (cuda), used: True\n",
        "[DEBUG] timm.models._builder:Loading pretrained weights from huggingface hub\n",
        "INFO 12-30 10:00:00 engine.py:42] Initialized worker pool\n",
        "DEBUG 12-30 10:00:01 scheduler.py:18] Warmup cosine schedule active\n",
        "2026-12-30 10:00:02 - hydra - INFO - Working directory set to outputs/run\n",
        "2026-12-30 10:00:03 | DEBUG | train:88 | DataLoader prefetch ready\n",
        "[2026-12-30 10:00:04] [INFO] Checkpoint monitor watching validation accuracy\n",
        "[repeated 5x]\n",
        "100%|██████████| 50/50 [00:05<00:00,  9.81it/s]\n",
        " 45%|####      | 45/100 [00:02<00:03, 18.0it/s]\n",
    );
    let stdout_nan = concat!(
        "Epoch 1 | Step 10 | train/loss: 1.4200\n",
        "Epoch 1 | Step 20 | train/loss: NaN | grad_norm: inf\n",
    );
    let chunks = vec![
        make_chunk_record(
            &exp_id,
            1,
            1,
            LogStream::Stderr,
            false,
            stderr_info.to_owned(),
        ),
        make_chunk_record(
            &exp_id,
            2,
            2,
            LogStream::Stdout,
            false,
            stdout_nan.to_owned(),
        ),
    ];

    let (tight_lines, tight_bytes) = assemble_summary_bounded_envelope(&exp_id, &chunks, 2)?;
    assert!(tight_bytes <= MAX_ENVELOPE_BYTES);
    assert_eq!(tight_lines.len(), 2);
    assert!(tight_lines[0].contains("train/loss: NaN | grad_norm: inf"));
    assert!(tight_lines[1].contains("train/loss: 1.4200"));

    let (full_lines, full_bytes) = assemble_summary_bounded_envelope(&exp_id, &chunks, 12)?;
    assert!(full_bytes <= MAX_ENVELOPE_BYTES);
    assert!(full_lines[0].contains("train/loss: NaN | grad_norm: inf"));
    assert!(full_lines[1].contains("train/loss: 1.4200"));
    assert!(full_lines.len() <= 4);

    let exp_guard = ExperimentId::new("exp_c13_stderr_safety_guards")?;
    let guarded_stderr = concat!(
        "INFO:root:starting validation pass\n",
        "  indented custom diagnostic must not be swallowed\n",
        "custom untagged stderr failure notice\n",
        "INFO: loss is NaN on rank 0\n",
        "INFO: RuntimeError: illegal memory access\n",
    );
    let guarded_stdout = "Epoch 1 | Step 10 | train/loss: 0.9500\n";
    let guarded_chunks = vec![
        make_chunk_record(
            &exp_guard,
            3,
            1,
            LogStream::Stderr,
            false,
            guarded_stderr.to_owned(),
        ),
        make_chunk_record(
            &exp_guard,
            4,
            2,
            LogStream::Stdout,
            false,
            guarded_stdout.to_owned(),
        ),
    ];

    let (guard_lines, guard_bytes) =
        assemble_summary_bounded_envelope(&exp_guard, &guarded_chunks, 4)?;
    assert!(guard_bytes <= MAX_ENVELOPE_BYTES);
    assert_eq!(guard_lines.len(), 4);
    assert!(guard_lines[0].contains("INFO: RuntimeError: illegal memory access"));
    assert!(
        guard_lines
            .iter()
            .any(|l| l.contains("indented custom diagnostic must not be swallowed"))
    );
    assert!(
        guard_lines
            .iter()
            .any(|l| l.contains("custom untagged stderr failure notice"))
    );
    assert!(
        guard_lines
            .iter()
            .any(|l| l.contains("INFO: loss is NaN on rank 0"))
    );
    assert!(!guard_lines.iter().any(|l| l.contains("train/loss: 0.9500")));
    Ok(())
}

#[test]
fn search_unicode_case_folding_parity_and_safe_truncation_around_match()
-> Result<(), Box<dyn Error>> {
    assert_eq!(parse_search_terms("ÜBUNG"), vec!["übung".to_owned()]);
    assert_eq!(
        parse_search_terms("验证集准确率"),
        vec!["验证集准确率".to_owned()]
    );

    let exp_id = ExperimentId::new("exp_c13_unicode_search")?;
    let mut lines: Vec<String> = distinct_teardown_lines("warmup prelude")
        .into_iter()
        .take(15)
        .collect();
    lines.push("checkpoint übung_eval_pass 验证集准确率=91.2% sentinel_ok".to_owned());
    lines.push("final evaluation complete".to_owned());
    let content = format!("{}\n", lines.join("\n"));
    let chunk = make_chunk_record(&exp_id, 1, 1, LogStream::Stdout, false, content.clone());

    let upper_views = chunks_to_matching_line_views(std::slice::from_ref(&chunk), "ÜBUNG", 5, 256);
    assert!(!upper_views.is_empty());
    assert!(upper_views[0].text.contains("übung_eval_pass"));

    let cjk_views =
        chunks_to_matching_line_views(std::slice::from_ref(&chunk), "验证集准确率", 5, 256);
    assert!(!cjk_views.is_empty());
    assert!(cjk_views[0].text.contains("验证集准确率=91.2%"));

    let temp = TempWorkspace::new("unicode_search_runtime")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(8701)));
    let clock = Arc::new(FakeClock::new(1_700_000_410_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;
    seed_experiment_for_summary_test(&store, &exp_id, "unicode_search")?;
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stdout,
        seq: 1,
        raw_bytes: content.len(),
        compacted_bytes: content.len(),
        raw_line_count: 17,
        compacted_line_count: 17,
        has_fatal_trace: false,
        content_text: content,
        artifact_ref: None,
        created_at_ms: 1_700_000_410_001,
    })?;
    let rt_env = runtime.query_log_and_metrics(
        RequestId::new("req_c13_unicode_rt")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Search,
            query: Some("ÜBUNG".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(5),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(rt_env.status, EnvelopeStatus::Ok);
    let rt_data = rt_env.data.as_ref().ok_or("missing unicode search data")?;
    assert!(!rt_data.log_lines.is_empty());
    assert!(rt_data.log_lines[0].text.contains("übung_eval_pass"));
    assert!(rt_env.into_bounded_json().len() <= MAX_ENVELOPE_BYTES);

    let expanding_prefix = "İ".repeat(160);
    let long_dotted_i = format!("{expanding_prefix} tail übung_eval_pass suffix_end");
    let terms_uebung = parse_structured_search_terms("ÜBUNG");
    let clipped_dotted_i = truncate_line_around_match(&long_dotted_i, &terms_uebung, 120);
    assert!(clipped_dotted_i.len() <= 120);
    assert!(clipped_dotted_i.contains("übung_eval_pass"));

    let shrinking_prefix = "ẞ".repeat(120);
    let long_sharp_s = format!("{shrinking_prefix} tail übung_eval_pass suffix_end");
    let clipped_sharp_s = truncate_line_around_match(&long_sharp_s, &terms_uebung, 120);
    assert!(clipped_sharp_s.len() <= 120);
    assert!(clipped_sharp_s.contains("übung_eval_pass"));

    let mixed_long = format!(
        "{}{}{}{} 验证集准确率=91.2% ß İ übung_eval_pass {}",
        "İ".repeat(40),
        "ß".repeat(40),
        "ẞ".repeat(40),
        "训练日志".repeat(30),
        "结尾".repeat(30)
    );
    for query in ["ÜBUNG", "验证集准确率", "ß", "İ"] {
        let terms = parse_structured_search_terms(query);
        for max_bytes in [2usize, 16, 64, 120, 200] {
            let truncated = truncate_line_around_match(&mixed_long, &terms, max_bytes);
            assert!(truncated.len() <= max_bytes);
        }
    }
    Ok(())
}

#[test]
fn stream_coalescer_cr_only_tqdm_200kb_splits_on_cr_boundaries_and_preserves_utf8()
-> Result<(), Box<dyn Error>> {
    let mut raw_stream = Vec::with_capacity(225_000);
    for step in 1..=3_000u32 {
        let pct = (step * 100) / 3_000;
        let line = format!(
            "Epoch 2: {pct:>3}%|####################| {step:>4}/3000 [00:01<00:01, 1200.0it/s]\r"
        );
        raw_stream.extend_from_slice(line.as_bytes());
    }
    assert!(raw_stream.len() > 200_000);
    assert!(!raw_stream.contains(&b'\n'));

    let mut coalescer = StreamCoalescer::new(65_536, 200);
    let mut flushed_chunks = Vec::new();
    let mut now_ms = 1_000i64;
    for piece in raw_stream.chunks(4_097) {
        now_ms += 1;
        flushed_chunks.extend(coalescer.push(piece, now_ms));
    }
    assert!(flushed_chunks.len() >= 3);
    for chunk in &flushed_chunks {
        assert!(!chunk.is_empty());
        assert_eq!(chunk.last(), Some(&b'\r'));
        let decoded = std::str::from_utf8(chunk)?;
        for segment in decoded.split('\r').filter(|seg| !seg.is_empty()) {
            assert!(segment.starts_with("Epoch 2: "));
            assert!(segment.ends_with("1200.0it/s]"));
        }
    }
    let tail = coalescer.finish();
    if let Some(ref last_chunk) = tail {
        assert_eq!(last_chunk.last(), Some(&b'\r'));
    }

    let mut reconstructed = Vec::with_capacity(raw_stream.len());
    for chunk in flushed_chunks.into_iter().chain(tail) {
        reconstructed.extend_from_slice(&chunk);
    }
    assert_eq!(reconstructed, raw_stream);

    assert_eq!(find_frame_split(b"line1\nprog\rpartial"), 6);
    assert_eq!(find_frame_split(b"prog1\rprog2\rpartial"), 12);

    let mut live_cr = StreamCoalescer::new(65_536, 200);
    assert!(
        live_cr
            .push(b"Epoch 1:  10%|#         |\rEpoch 1:  20%|##", 1_000)
            .is_empty()
    );
    let elapsed_frames = live_cr.push(b"|", 1_250);
    assert_eq!(elapsed_frames.len(), 1);
    assert_eq!(elapsed_frames[0], b"Epoch 1:  10%|#         |\r");
    let remaining_due = live_cr
        .flush_if_due(1_500)
        .ok_or("expected partial CR tail flush on flush_if_due")?;
    assert_eq!(remaining_due, b"Epoch 1:  20%|##|");

    let mut due_cr = StreamCoalescer::new(65_536, 200);
    assert!(due_cr.push(b"step=1\rstep=2\rpartial", 2_000).is_empty());
    let first_due = due_cr
        .flush_if_due(2_200)
        .ok_or("expected CR-aligned flush_if_due")?;
    assert_eq!(first_due, b"step=1\rstep=2\r");
    let second_due = due_cr
        .flush_if_due(2_400)
        .ok_or("expected trailing partial flush_if_due")?;
    assert_eq!(second_due, b"partial");

    let utf8_no_breaks = "训练进度██±μ完成🚀".repeat(25);
    assert!(!utf8_no_breaks.contains('\n'));
    assert!(!utf8_no_breaks.contains('\r'));
    let mut utf8_coalescer = StreamCoalescer::new(16, 200);
    let mut utf8_parts = Vec::new();
    for piece in utf8_no_breaks.as_bytes().chunks(7) {
        for frame in utf8_coalescer.push(piece, 3_000) {
            let text = std::str::from_utf8(&frame)?;
            assert!(!text.contains('\u{FFFD}'));
            utf8_parts.push(text.to_owned());
        }
    }
    if let Some(tail_utf8) = utf8_coalescer.finish() {
        let text = std::str::from_utf8(&tail_utf8)?;
        assert!(!text.contains('\u{FFFD}'));
        utf8_parts.push(text.to_owned());
    }
    assert_eq!(utf8_parts.concat(), utf8_no_breaks);
    Ok(())
}

#[test]
fn in_memory_store_query_metrics_parity_filtered_rare_series_and_long_run_anchors()
-> Result<(), Box<dyn Error>> {
    let store = InMemoryStore::new();
    store.ensure_workspace(&siftrun_core::WorkspaceRecord {
        workspace_id: WorkspaceId::new("lab_ws")?,
        root_path: ".".to_owned(),
        config_version: siftrun_core::CONFIG_SCHEMA_VERSION,
        created_at_ms: 1_700_000_500_000,
        updated_at_ms: 1_700_000_500_000,
    })?;
    let exp_id = ExperimentId::new("exp_c14_metrics_parity")?;
    seed_experiment_for_summary_test(&store, &exp_id, "c14_metrics_parity")?;

    let mut batch = Vec::with_capacity(5_003);
    for step in 1..=5_000i64 {
        if step == 250 {
            batch.push(ExtractedMetric::from_f64(
                "train/loss",
                Some(step),
                Some(1),
                f64::NAN,
                None,
                true,
            ));
        } else {
            batch.push(ExtractedMetric::from_f64(
                "train/loss",
                Some(step),
                Some(1),
                2.0 / (step as f64),
                None,
                false,
            ));
        }
        if step == 100 || step == 500 {
            batch.push(ExtractedMetric::from_f64(
                "val/acc@1",
                Some(step),
                Some(1),
                70.0 + (step as f64) * 0.04,
                Some("%".to_owned()),
                false,
            ));
        }
    }
    store.record_metrics(&exp_id, 1, 1_700_000_500_000, &batch)?;

    let filtered_20 = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: Some(vec!["train/loss".to_owned(), "val/acc@1".to_owned()]),
        limit: 20,
    })?;
    assert_eq!(filtered_20.len(), 20);
    for pair in filtered_20.windows(2) {
        assert!(pair[0].metric_id < pair[1].metric_id);
    }
    assert!(
        filtered_20
            .iter()
            .any(|m| m.name == "val/acc@1" && m.step == Some(500))
    );
    assert!(
        filtered_20
            .iter()
            .any(|m| m.name == "train/loss" && m.step == Some(5_000))
    );
    assert!(
        filtered_20
            .iter()
            .any(|m| m.name == "train/loss" && m.step == Some(250) && m.is_anomaly)
    );
    assert!(
        !filtered_20
            .iter()
            .any(|m| m.name == "train/loss" && m.step == Some(1))
    );

    let filtered_case_tolerant = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: Some(vec!["Train/Loss".to_owned(), "Val/Acc@1".to_owned()]),
        limit: 20,
    })?;
    assert_eq!(filtered_case_tolerant, filtered_20);

    let long_unfiltered = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: None,
        limit: 4_096,
    })?;
    assert_eq!(long_unfiltered.len(), 4_096);
    for pair in long_unfiltered.windows(2) {
        assert!(pair[0].metric_id < pair[1].metric_id);
    }
    assert!(
        long_unfiltered
            .iter()
            .any(|m| m.name == "train/loss" && m.step == Some(1))
    );
    assert!(
        long_unfiltered
            .iter()
            .any(|m| m.name == "train/loss" && m.step == Some(5_000))
    );
    assert!(
        long_unfiltered
            .iter()
            .any(|m| m.name == "train/loss" && m.step == Some(250) && m.is_anomaly)
    );
    assert!(
        long_unfiltered
            .iter()
            .any(|m| m.name == "val/acc@1" && m.step == Some(100))
    );
    assert!(
        long_unfiltered
            .iter()
            .any(|m| m.name == "val/acc@1" && m.step == Some(500))
    );

    let long_filtered = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: Some(vec!["train/loss".to_owned(), "val/acc@1".to_owned()]),
        limit: 4_096,
    })?;
    assert_eq!(long_filtered, long_unfiltered);

    let single_exp = ExperimentId::new("exp_c14_tight_tail_500")?;
    seed_experiment_for_summary_test(&store, &single_exp, "c14_tight_tail_500")?;
    let single_batch: Vec<ExtractedMetric> = (1..=500i64)
        .map(|step| ExtractedMetric::from_f64("train/loss", Some(step), Some(1), 1.0, None, false))
        .collect();
    store.record_metrics(&single_exp, 1, 1_700_000_500_001, &single_batch)?;
    let tight_tail = store.query_metrics(&MetricQuery {
        exp_id: single_exp,
        names: None,
        limit: 20,
    })?;
    let tight_steps: Vec<Option<i64>> = tight_tail.iter().map(|m| m.step).collect();
    let expected_steps: Vec<Option<i64>> = (481..=500i64).map(Some).collect();
    assert_eq!(tight_steps, expected_steps);

    let prio_exp = ExperimentId::new("exp_c14_anchor_priority")?;
    seed_experiment_for_summary_test(&store, &prio_exp, "c14_anchor_priority")?;
    let mut prio_batch = Vec::with_capacity(180);
    for idx in 0..60u32 {
        let name = format!("metric_{idx:02}");
        prio_batch.push(ExtractedMetric::from_f64(
            &name,
            Some(1),
            Some(1),
            0.5,
            None,
            false,
        ));
        prio_batch.push(ExtractedMetric::from_f64(
            &name,
            Some(2),
            Some(1),
            f64::NAN,
            None,
            true,
        ));
        prio_batch.push(ExtractedMetric::from_f64(
            &name,
            Some(3),
            Some(1),
            0.25,
            None,
            false,
        ));
    }
    store.record_metrics(&prio_exp, 1, 1_700_000_500_002, &prio_batch)?;
    let prio_result = store.query_metrics(&MetricQuery {
        exp_id: prio_exp,
        names: None,
        limit: 101,
    })?;
    assert_eq!(prio_result.len(), 101);
    assert!(prio_result.iter().all(|m| m.step != Some(1)));
    for pair in prio_result.windows(2) {
        assert!(pair[0].metric_id < pair[1].metric_id);
    }
    Ok(())
}

fn build_deep_flash_attention_failure_streams() -> (Vec<u8>, Vec<u8>) {
    let stdout = concat!(
        "{\"step\":10,\"epoch\":1,\"train_loss\":2.14,\"val_loss\":2.31,\"train_acc\":0.61,\"val_acc\":0.58,\"grad_norm\":1.42,\"lr\":0.0003,\"throughput\":128.5,\"gpu_mem_gb\":18.4,\"step_time_ms\":74.2,\"perplexity\":8.51}\n",
        "{\"step\":20,\"epoch\":1,\"train_loss\":1.78,\"val_loss\":1.94,\"train_acc\":0.69,\"val_acc\":0.65,\"grad_norm\":1.85,\"lr\":0.00028,\"throughput\":131.2,\"gpu_mem_gb\":19.1,\"step_time_ms\":72.8,\"perplexity\":5.93}\n"
    )
    .as_bytes()
    .to_vec();

    let mut stderr = String::from("Traceback (most recent call last):\n");
    for idx in 0..16u32 {
        stderr.push_str(&format!(
            "  File \"/opt/conda/lib/python3.11/site-packages/torch/nn/modules/module_{idx}.py\", line {}, in _call_impl\n    return forward_call(*args, **kwargs)\n",
            100 + idx * 7
        ));
    }
    stderr
        .push_str("  File \"/workspace/models/flash_attention_kernel.py\", line 187, in forward\n");
    stderr.push_str(
        "    out = flash_attn_cuda.varlen_fwd(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen)\n",
    );
    stderr.push_str(
        "  File \"/opt/conda/lib/python3.11/site-packages/flash_attn/flash_attn_interface.py\", line 92, in varlen_fwd\n",
    );
    stderr.push_str("    return _flash_attn_varlen_forward(q, k, v, dropout_p, softmax_scale)\n");
    stderr.push_str(
        "RuntimeError: CUDA illegal memory access in flash attention kernel (ROOT_CAUSE_SENTINEL)\n",
    );
    (stdout, stderr.into_bytes())
}

#[test]
fn inline_summary_and_audit_cobudget_preserves_root_cause_across_all_four_zero_polling_paths()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("c15_t2_cobudget_all_paths")?;
        let store = Arc::new(InMemoryStore::new());
        let (stdout_bytes, stderr_bytes) = build_deep_flash_attention_failure_streams();
        let executor = Arc::new(FakeExecutor::completing(
            vec![
                (LogStream::Stdout, stdout_bytes),
                (LogStream::Stderr, stderr_bytes),
            ],
            Some(1),
            Some(9150),
        ));
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(JsonCompactingLogProcessor),
            Arc::new(WarningAuditorStub::new(16)),
            Arc::new(FakeClock::new(1_700_000_600_000)),
            make_config(temp.path.clone(), false, 1_000)?,
        )?;

        let assert_cobudget_audit_and_summary =
            |label: &str,
             raw_len: usize,
             truncated: bool,
             truncation_meta: &Option<siftrun_core::TruncationMeta>,
             audit: Option<&siftrun_core::AuditSummary>,
             summary: Option<&LogAndMetricsData>|
             -> Result<(), Box<dyn Error>> {
                assert!(
                    raw_len <= MAX_ENVELOPE_BYTES,
                    "{label}: envelope exceeded 4KB ({raw_len})"
                );
                assert!(!truncated, "{label}: envelope unexpectedly truncated");
                assert!(
                    truncation_meta.is_none(),
                    "{label}: truncation_meta should be None"
                );
                let audit = audit.ok_or(format!("{label}: missing audit_summary"))?;
                assert_eq!(audit.findings_total, 16, "{label}: findings_total mismatch");
                assert!(
                    !audit.findings.is_empty() && audit.findings.len() < 16,
                    "{label}: expected co-budgeted findings in 1..16, got {}",
                    audit.findings.len()
                );
                assert_eq!(
                    audit.findings[0].severity,
                    AuditSeverity::Critical,
                    "{label}: highest severity finding should remain first"
                );
                let audit_json_len = serde_json::to_string(audit)?.len();
                assert!(
                    audit_json_len <= 1_200,
                    "{label}: co-budgeted audit_summary exceeded 1200 B ({audit_json_len})"
                );
                let summary = summary.ok_or(format!("{label}: missing inline summary"))?;
                let joined: String = summary
                    .log_lines
                    .iter()
                    .map(|line| line.text.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                assert!(
                    joined.contains("flash_attention_kernel.py"),
                    "{label}: missing user frame in summary.log_lines: {joined}"
                );
                assert!(
                    joined.contains("ROOT_CAUSE_SENTINEL"),
                    "{label}: missing root cause sentinel in summary.log_lines: {joined}"
                );
                Ok(())
            };

        let mut submit_input = sample_submit_input("cobudget_submit", Some("idem_cobudget_v13"));
        submit_input.wait_secs = Some(5);
        let submit_json = runtime
            .submit_experiment_json(RequestId::new("req_c15_submit_wait")?, submit_input.clone())
            .await;
        let submit_env: ResponseEnvelope<ExpSubmitData> =
            serde_json::from_str(submit_json.as_str())?;
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let submit_data = submit_env.data.ok_or("missing submit wait data")?;
        assert_eq!(submit_data.status, ExperimentStatus::Failed);
        assert_eq!(submit_data.exit_code, Some(1));
        assert!(!submit_data.deduplicated);
        assert_cobudget_audit_and_summary(
            "submit_wait",
            submit_json.len(),
            submit_env.truncated,
            &submit_env.truncation_meta,
            submit_data.audit_summary.as_ref(),
            submit_data.summary.as_ref(),
        )?;

        let stored_audit = store
            .get_latest_audit(&submit_data.exp_id)?
            .ok_or("missing persisted audit in store")?;
        assert_eq!(stored_audit.findings_total, 16);
        assert_eq!(stored_audit.findings.len(), 16);
        assert!(serde_json::to_string(&stored_audit)?.len() >= 2_800);

        let dedup_json = runtime
            .submit_experiment_json(RequestId::new("req_c15_dedup_wait")?, submit_input)
            .await;
        let dedup_env: ResponseEnvelope<ExpSubmitData> = serde_json::from_str(dedup_json.as_str())?;
        assert_eq!(dedup_env.status, EnvelopeStatus::Ok);
        let dedup_data = dedup_env.data.ok_or("missing dedup wait data")?;
        assert!(dedup_data.deduplicated);
        assert_eq!(dedup_data.exp_id, submit_data.exp_id);
        assert_cobudget_audit_and_summary(
            "dedup_wait",
            dedup_json.len(),
            dedup_env.truncated,
            &dedup_env.truncation_meta,
            dedup_data.audit_summary.as_ref(),
            dedup_data.summary.as_ref(),
        )?;

        let status_json = runtime
            .control_experiment_json(
                RequestId::new("req_c15_status_wait")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(submit_data.exp_id.clone()),
                    reason: None,
                    wait_secs: Some(5),
                },
            )
            .await;
        let status_env: ResponseEnvelope<ExpControlData> =
            serde_json::from_str(status_json.as_str())?;
        assert_eq!(status_env.status, EnvelopeStatus::Ok);
        let status_data = status_env.data.ok_or("missing status wait data")?;
        assert_eq!(status_data.current_status, Some(ExperimentStatus::Failed));
        assert!(status_json.len() <= MAX_ENVELOPE_BYTES);
        assert!(!status_env.truncated);
        assert!(status_env.truncation_meta.is_none());
        assert!(status_data.audit_summary.is_none());
        let status_summary = status_data
            .summary
            .as_ref()
            .ok_or("status_wait: missing inline summary")?;
        let status_joined: String = status_summary
            .log_lines
            .iter()
            .map(|line| line.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            status_joined.contains("flash_attention_kernel.py")
                && status_joined.contains("ROOT_CAUSE_SENTINEL"),
            "status_wait: missing root cause in summary.log_lines: {status_joined}"
        );

        let retry_json = runtime
            .control_experiment_json(
                RequestId::new("req_c15_retry_wait")?,
                ExpControlInput {
                    action: ControlAction::Retry,
                    exp_id: Some(submit_data.exp_id.clone()),
                    reason: Some("retry_with_cobudget".to_owned()),
                    wait_secs: Some(5),
                },
            )
            .await;
        let retry_env: ResponseEnvelope<ExpControlData> =
            serde_json::from_str(retry_json.as_str())?;
        assert_eq!(retry_env.status, EnvelopeStatus::Ok);
        let retry_data = retry_env.data.ok_or("missing retry wait data")?;
        assert_eq!(retry_data.current_status, Some(ExperimentStatus::Failed));
        let retry_exp_id = retry_data
            .new_exp_id
            .clone()
            .ok_or("missing retry new_exp_id")?;
        assert_cobudget_audit_and_summary(
            "retry_wait",
            retry_json.len(),
            retry_env.truncated,
            &retry_env.truncation_meta,
            retry_data.audit_summary.as_ref(),
            retry_data.summary.as_ref(),
        )?;
        let stored_retry_audit = store
            .get_latest_audit(&retry_exp_id)?
            .ok_or("missing persisted retry audit in store")?;
        assert_eq!(stored_retry_audit.findings_total, 16);
        assert_eq!(stored_retry_audit.findings.len(), 16);

        let mut no_wait_input = sample_submit_input("cobudget_no_wait", None);
        no_wait_input.wait_secs = Some(0);
        let no_wait_json = runtime
            .submit_experiment_json(RequestId::new("req_c15_submit_nowait")?, no_wait_input)
            .await;
        assert!(no_wait_json.len() <= MAX_ENVELOPE_BYTES);
        let no_wait_env: ResponseEnvelope<ExpSubmitData> =
            serde_json::from_str(no_wait_json.as_str())?;
        assert_eq!(no_wait_env.status, EnvelopeStatus::Ok);
        assert!(!no_wait_env.truncated);
        assert!(no_wait_env.truncation_meta.is_none());
        let no_wait_data = no_wait_env.data.ok_or("missing wait_secs=0 submit data")?;
        assert!(no_wait_data.summary.is_none());
        let full_audit = no_wait_data
            .audit_summary
            .ok_or("missing wait_secs=0 audit_summary")?;
        assert_eq!(full_audit.findings_total, 16);
        assert_eq!(full_audit.findings.len(), 16);
        let _ = runtime.wait_for_experiment(&no_wait_data.exp_id).await?;

        let none_wait_input = sample_submit_input("cobudget_none_wait", None);
        let none_wait_json = runtime
            .submit_experiment_json(RequestId::new("req_c15_submit_nonewait")?, none_wait_input)
            .await;
        assert!(none_wait_json.len() <= MAX_ENVELOPE_BYTES);
        let none_wait_env: ResponseEnvelope<ExpSubmitData> =
            serde_json::from_str(none_wait_json.as_str())?;
        assert_eq!(none_wait_env.status, EnvelopeStatus::Ok);
        assert!(!none_wait_env.truncated);
        assert!(none_wait_env.truncation_meta.is_none());
        let none_wait_data = none_wait_env
            .data
            .ok_or("missing wait_secs=None submit data")?;
        assert!(none_wait_data.summary.is_none());
        let none_full_audit = none_wait_data
            .audit_summary
            .ok_or("missing wait_secs=None audit_summary")?;
        assert_eq!(none_full_audit.findings_total, 16);
        assert_eq!(none_full_audit.findings.len(), 16);
        let _ = runtime.wait_for_experiment(&none_wait_data.exp_id).await?;

        let status_nowait_json = runtime
            .control_experiment_json(
                RequestId::new("req_c15_status_nowait")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(submit_data.exp_id),
                    reason: None,
                    wait_secs: Some(0),
                },
            )
            .await;
        assert!(status_nowait_json.len() <= MAX_ENVELOPE_BYTES);
        let status_nowait_env: ResponseEnvelope<ExpControlData> =
            serde_json::from_str(status_nowait_json.as_str())?;
        assert!(!status_nowait_env.truncated);
        assert!(status_nowait_env.truncation_meta.is_none());
        let status_nowait_data = status_nowait_env
            .data
            .ok_or("missing wait_secs=0 status data")?;
        assert!(status_nowait_data.summary.is_none());
        assert!(status_nowait_data.audit_summary.is_none());

        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn assemble_summary_honors_custom_max_data_bytes_for_fatal_and_nonfatal_runs()
-> Result<(), Box<dyn Error>> {
    let exp_id = ExperimentId::new("exp_c15_custom_budget")?;
    let (_, stderr_bytes) = build_deep_flash_attention_failure_streams();
    let stderr_text = String::from_utf8(stderr_bytes)?;
    let fatal_chunk = make_chunk_record(&exp_id, 1, 1, LogStream::Stderr, true, stderr_text);
    let compression = CompressionStats {
        raw_bytes: 4_096,
        compacted_bytes: 2_048,
        compression_ratio: 0.5,
        has_fatal_trace: true,
    };
    let metric_records: Vec<MetricRecord> = (0..12i64)
        .map(|idx| MetricRecord {
            metric_id: idx + 1,
            exp_id: exp_id.clone(),
            name: format!("metric_series_{idx:02}_validation_score"),
            step: Some(100 + idx),
            epoch: Some(1),
            value_f64: Some(0.5 + (idx as f64) * 0.01),
            special_value: None,
            unit: Some("%".to_owned()),
            is_anomaly: false,
            source_seq: 1,
            recorded_at_ms: 1_700_000_600_000 + idx,
        })
        .collect();

    let cap = 1_800usize;
    let tight = assemble_summary(SummaryAssemblyInput {
        exp_id: &exp_id,
        compression: &compression,
        chunks: &[fatal_chunk],
        metric_records: &metric_records,
        artifact_ref: None,
        guard_verdict: None,
        line_limit: 12,
        metric_limit: 12,
        max_data_bytes: Some(cap),
    });
    let tight_data = LogAndMetricsData {
        exp_id: exp_id.clone(),
        mode: LogQueryMode::Summary,
        compression: compression.clone(),
        log_lines: tight.log_lines,
        metrics: tight.metrics,
        anomalies_detected: tight.anomalies_detected,
        artifact_ref: None,
        artifacts: Vec::new(),
        compare: None,
        guard_verdict: None,
    };
    let tight_len = serde_json::to_string(&tight_data)?.len();
    assert!(tight_len <= cap);
    assert!(tight_data.metrics.len() < 12);
    let joined: String = tight_data
        .log_lines
        .iter()
        .map(|line| line.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined.contains("flash_attention_kernel.py"));
    assert!(joined.contains("ROOT_CAUSE_SENTINEL"));

    let ok_chunk = make_chunk_record(
        &exp_id,
        2,
        2,
        LogStream::Stdout,
        false,
        "training step completed cleanly\n".to_owned(),
    );
    let ok_compression = CompressionStats {
        raw_bytes: 256,
        compacted_bytes: 128,
        compression_ratio: 0.5,
        has_fatal_trace: false,
    };
    let nonfatal_cap = 1_000usize;
    let nonfatal = assemble_summary(SummaryAssemblyInput {
        exp_id: &exp_id,
        compression: &ok_compression,
        chunks: &[ok_chunk],
        metric_records: &metric_records,
        artifact_ref: None,
        guard_verdict: None,
        line_limit: 12,
        metric_limit: 12,
        max_data_bytes: Some(nonfatal_cap),
    });
    let nonfatal_data = LogAndMetricsData {
        exp_id,
        mode: LogQueryMode::Summary,
        compression: ok_compression,
        log_lines: nonfatal.log_lines,
        metrics: nonfatal.metrics,
        anomalies_detected: nonfatal.anomalies_detected,
        artifact_ref: None,
        artifacts: Vec::new(),
        compare: None,
        guard_verdict: None,
    };
    let nonfatal_len = serde_json::to_string(&nonfatal_data)?.len();
    assert!(nonfatal_len <= nonfatal_cap);
    Ok(())
}

#[test]
fn summary_recovers_early_fatal_chunk_past_100_chunks_for_summary_and_inline_status()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("c16_t3_early_fatal_recovery")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(9160)));
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(FakeClock::new(1_700_000_700_000)),
            make_config(temp.path.clone(), false, 1_000)?,
        )?;

        let exp_id = ExperimentId::new("exp_c16_early_fatal_120")?;
        seed_experiment_for_summary_test(&store, &exp_id, "c16_early_fatal_120")?;
        store.transition_status(&StatusTransition {
            exp_id: exp_id.clone(),
            expected_from: ExperimentStatus::Queued,
            to_status: ExperimentStatus::Running,
            reason: "started".to_owned(),
            exit_code: None,
            os_pid: Some(9160),
            now_ms: 1_700_000_700_001,
        })?;
        store.transition_status(&StatusTransition {
            exp_id: exp_id.clone(),
            expected_from: ExperimentStatus::Running,
            to_status: ExperimentStatus::Failed,
            reason: "non_zero_exit:1".to_owned(),
            exit_code: Some(1),
            os_pid: Some(9160),
            now_ms: 1_700_000_700_500,
        })?;

        let fatal_text = "FAILED tests/test_early_attention.py::test_causal_mask - AssertionError: EARLY_FATAL_CHUNK_SENTINEL\n";
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_id.clone(),
            stream: LogStream::Stdout,
            seq: 1,
            raw_bytes: fatal_text.len(),
            compacted_bytes: fatal_text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: true,
            content_text: fatal_text.to_owned(),
            artifact_ref: None,
            created_at_ms: 1_700_000_700_010,
        })?;
        for seq in 2..=121u64 {
            let text = format!(
                "=== chunk_marker_{seq:03} ===\nstep progress heartbeat batch processing normal status ok\n"
            );
            store.append_log_chunk(&NewLogChunk {
                exp_id: exp_id.clone(),
                stream: LogStream::Stdout,
                seq,
                raw_bytes: text.len(),
                compacted_bytes: text.len(),
                raw_line_count: 2,
                compacted_line_count: 2,
                has_fatal_trace: false,
                content_text: text,
                artifact_ref: None,
                created_at_ms: 1_700_000_700_010 + i64::try_from(seq).unwrap_or(0),
            })?;
        }

        let summary_json = runtime.query_log_and_metrics_json(
            RequestId::new("req_c16_early_summary")?,
            LogAndMetricsInput {
                exp_id: exp_id.clone(),
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(summary_json.len() <= MAX_ENVELOPE_BYTES);
        let summary_env: ResponseEnvelope<LogAndMetricsData> =
            serde_json::from_str(summary_json.as_str())?;
        assert_eq!(summary_env.status, EnvelopeStatus::Ok);
        let summary_data = summary_env.data.ok_or("missing early fatal summary data")?;
        assert!(summary_data.compression.has_fatal_trace);
        let joined: String = summary_data
            .log_lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("EARLY_FATAL_CHUNK_SENTINEL"));

        let inline_json = runtime
            .control_experiment_json(
                RequestId::new("req_c16_inline_status")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id.clone()),
                    reason: None,
                    wait_secs: Some(1),
                },
            )
            .await;
        assert!(inline_json.len() <= MAX_ENVELOPE_BYTES);
        let inline_env: ResponseEnvelope<ExpControlData> =
            serde_json::from_str(inline_json.as_str())?;
        let inline_summary = inline_env
            .data
            .and_then(|d| d.summary)
            .ok_or("missing inline summary for terminal status")?;
        assert!(
            inline_summary
                .log_lines
                .iter()
                .any(|l| l.text.contains("EARLY_FATAL_CHUNK_SENTINEL"))
        );

        let exp_stderr_first = ExperimentId::new("exp_c16_stderr_seq1_fatal_seq2")?;
        seed_experiment_for_summary_test(&store, &exp_stderr_first, "c16_stderr_seq1")?;
        let warn_text = "UserWarning: benign startup deprecation notice\n";
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_stderr_first.clone(),
            stream: LogStream::Stderr,
            seq: 1,
            raw_bytes: warn_text.len(),
            compacted_bytes: warn_text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: warn_text.to_owned(),
            artifact_ref: None,
            created_at_ms: 1_700_000_701_000,
        })?;
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_stderr_first.clone(),
            stream: LogStream::Stdout,
            seq: 2,
            raw_bytes: fatal_text.len(),
            compacted_bytes: fatal_text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: true,
            content_text: fatal_text.to_owned(),
            artifact_ref: None,
            created_at_ms: 1_700_000_701_001,
        })?;
        for seq in 3..=122u64 {
            let text = format!("heartbeat_ok_{seq:03}\n");
            store.append_log_chunk(&NewLogChunk {
                exp_id: exp_stderr_first.clone(),
                stream: LogStream::Stdout,
                seq,
                raw_bytes: text.len(),
                compacted_bytes: text.len(),
                raw_line_count: 1,
                compacted_line_count: 1,
                has_fatal_trace: false,
                content_text: text,
                artifact_ref: None,
                created_at_ms: 1_700_000_701_001 + i64::try_from(seq).unwrap_or(0),
            })?;
        }
        let stderr_first_env = runtime.query_log_and_metrics(
            RequestId::new("req_c16_stderr_seq1")?,
            LogAndMetricsInput {
                exp_id: exp_stderr_first,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        let stderr_first_data = stderr_first_env
            .data
            .ok_or("missing stderr_first summary data")?;
        assert!(
            stderr_first_data
                .log_lines
                .iter()
                .any(|l| l.text.contains("EARLY_FATAL_CHUNK_SENTINEL"))
        );

        let exp_normal = ExperimentId::new("exp_c16_no_extra_recovery_query")?;
        seed_experiment_for_summary_test(&store, &exp_normal, "c16_normal_tail")?;
        for seq in 1..=120u64 {
            let is_fatal = seq == 120;
            let text = if is_fatal {
                "RuntimeError: tail_fatal_already_loaded\n".to_owned()
            } else {
                format!("normal_tail_line_{seq:03}\n")
            };
            store.append_log_chunk(&NewLogChunk {
                exp_id: exp_normal.clone(),
                stream: LogStream::Stdout,
                seq,
                raw_bytes: text.len(),
                compacted_bytes: text.len(),
                raw_line_count: 1,
                compacted_line_count: 1,
                has_fatal_trace: is_fatal,
                content_text: text,
                artifact_ref: Some(ArtifactRef::new(
                    ".siftrun/artifacts/exp_c16_normal.raw.log",
                )?),
                created_at_ms: 1_700_000_702_000 + i64::try_from(seq).unwrap_or(0),
            })?;
        }
        store.reset_list_log_chunks_call_count();
        let normal_env = runtime.query_log_and_metrics(
            RequestId::new("req_c16_normal_zero_overhead")?,
            LogAndMetricsInput {
                exp_id: exp_normal,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert_eq!(normal_env.status, EnvelopeStatus::Ok);
        assert_eq!(store.list_log_chunks_call_count(), 2);

        let exp_many_fatals = ExperimentId::new("exp_c16_many_early_fatals")?;
        seed_experiment_for_summary_test(&store, &exp_many_fatals, "c16_many_early_fatals")?;
        for seq in 1..=20u64 {
            let text = format!(
                "FAILED tests/test_batch.py::test_{seq:02} - AssertionError: FATAL_{seq:02}\n"
            );
            store.append_log_chunk(&NewLogChunk {
                exp_id: exp_many_fatals.clone(),
                stream: LogStream::Stdout,
                seq,
                raw_bytes: text.len(),
                compacted_bytes: text.len(),
                raw_line_count: 1,
                compacted_line_count: 1,
                has_fatal_trace: true,
                content_text: text,
                artifact_ref: None,
                created_at_ms: 1_700_000_703_000 + i64::try_from(seq).unwrap_or(0),
            })?;
        }
        for seq in 21..=140u64 {
            let text = format!("later_normal_chunk_{seq:03}\n");
            store.append_log_chunk(&NewLogChunk {
                exp_id: exp_many_fatals.clone(),
                stream: LogStream::Stdout,
                seq,
                raw_bytes: text.len(),
                compacted_bytes: text.len(),
                raw_line_count: 1,
                compacted_line_count: 1,
                has_fatal_trace: false,
                content_text: text,
                artifact_ref: None,
                created_at_ms: 1_700_000_703_000 + i64::try_from(seq).unwrap_or(0),
            })?;
        }
        let many_env = runtime.query_log_and_metrics(
            RequestId::new("req_c16_many_fatals")?,
            LogAndMetricsInput {
                exp_id: exp_many_fatals,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(12),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        let many_data = many_env.data.ok_or("missing many_fatals summary data")?;
        let many_joined: String = many_data
            .log_lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(many_joined.contains("FATAL_20"));
        assert!(!many_joined.contains("FATAL_01"));

        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn summary_preserves_multiline_einops_validation_error_rustc_span_and_abseil_xla_above_teardown()
-> Result<(), Box<dyn Error>> {
    let exp_exc = ExperimentId::new("exp_c16_multiline_exc")?;
    let mut exc_lines = vec![
        "einops.EinopsError: Error while processing rearrange pattern b n (h d) -> b h n d."
            .to_owned(),
        "  Input tensor shape: (4, 128, 768). Additional info: h=16 d=64.".to_owned(),
        "  Shape mismatch, can't divide axis of length 768 in chunks of 1024".to_owned(),
        "pydantic_core._pydantic_core.ValidationError: 2 validation errors for ModelConfig"
            .to_owned(),
        "hidden_size".to_owned(),
        "  Input should be a valid integer [type=int_parsing, input_value='auto']".to_owned(),
        "num_heads".to_owned(),
        "  Field required [type=missing, input_value={}]".to_owned(),
    ];
    exc_lines.extend(distinct_teardown_lines("wrapper teardown released"));
    let exc_chunk = make_chunk_record(
        &exp_exc,
        1,
        1,
        LogStream::Stdout,
        true,
        format!("{}\n", exc_lines.join("\n")),
    );
    let (exc_selected, exc_bytes) = assemble_summary_bounded_envelope(&exp_exc, &[exc_chunk], 12)?;
    assert!(exc_bytes <= MAX_ENVELOPE_BYTES);
    let exc_joined = exc_selected.join("\n");
    assert!(exc_joined.contains("einops.EinopsError:"));
    assert!(exc_joined.contains("Input tensor shape: (4, 128, 768)"));
    assert!(exc_joined.contains("can't divide axis of length 768 in chunks of 1024"));
    assert!(exc_joined.contains("ValidationError: 2 validation errors for ModelConfig"));
    assert!(exc_joined.contains("hidden_size"));
    assert!(exc_joined.contains("num_heads"));
    assert!(exc_joined.contains("Field required [type=missing"));

    let exp_rustc = ExperimentId::new("exp_c16_rustc_abseil")?;
    let mut rustc_lines = vec![
        "error[E0308]: mismatched types".to_owned(),
        "  --> crates/kernel/src/attn.rs:88:17".to_owned(),
        "   |".to_owned(),
        "88 |     let scale: f32 = head_dim;".to_owned(),
        "   |                ---   ^^^^^^^^ expected f32, found usize".to_owned(),
        "   = note: required by bound in attention_kernel".to_owned(),
        "   = help: cast head_dim as f32".to_owned(),
        "F1230 23:00:01.123456 12345 pjrt_client.cc:412] Check failed: device_count > 0 (0 vs. 0) No CUDA GPUs".to_owned(),
        "E1230 23:00:01.124000 12345 xla_compiler.cc:901] FAILED_PRECONDITION: DNN library initialization failed".to_owned(),
        "E1230 23:00:01.125000 12345 bfc_allocator.cc:77] RESOURCE_EXHAUSTED: OOM allocating tensor".to_owned(),
        "E1230 23:00:01.126000 12345 checkpoint_io.cc:44] DATA_LOSS: corrupted shard header".to_owned(),
    ];
    rustc_lines.extend(distinct_teardown_lines("postrun cleanup flushed"));
    let rustc_chunk = make_chunk_record(
        &exp_rustc,
        2,
        1,
        LogStream::Stderr,
        true,
        format!("{}\n", rustc_lines.join("\n")),
    );
    let (rustc_selected, rustc_bytes) =
        assemble_summary_bounded_envelope(&exp_rustc, &[rustc_chunk], 12)?;
    assert!(rustc_bytes <= MAX_ENVELOPE_BYTES);
    let rustc_joined = rustc_selected.join("\n");
    assert!(rustc_joined.contains("error[E0308]: mismatched types"));
    assert!(rustc_joined.contains("--> crates/kernel/src/attn.rs:88:17"));
    assert!(rustc_joined.contains("88 |     let scale: f32 = head_dim;"));
    assert!(rustc_joined.contains("expected f32, found usize"));
    assert!(rustc_joined.contains("= note: required by bound"));
    assert!(rustc_joined.contains("= help: cast head_dim as f32"));
    assert!(rustc_joined.contains("Check failed: device_count > 0"));
    assert!(rustc_joined.contains("FAILED_PRECONDITION: DNN library initialization failed"));
    assert!(rustc_joined.contains("RESOURCE_EXHAUSTED: OOM allocating tensor"));
    assert!(rustc_joined.contains("DATA_LOSS: corrupted shard header"));

    let exp_tb_val = ExperimentId::new("exp_c16_tb_validation")?;
    let mut tb_lines = vec!["Traceback (most recent call last):".to_owned()];
    for idx in 0..16u32 {
        tb_lines.push(format!(
            "  File \"/opt/conda/lib/python3.11/site-packages/pydantic/lib_{idx}.py\", line {}, in validate",
            10 + idx
        ));
        tb_lines.push("    return validator.validate_python(data)".to_owned());
    }
    tb_lines.push("  File \"/workspace/config/model_cfg.py\", line 42, in load_config".to_owned());
    tb_lines.push("    return ModelConfig(**raw)".to_owned());
    tb_lines.push(
        "pydantic_core._pydantic_core.ValidationError: 2 validation errors for ModelConfig"
            .to_owned(),
    );
    tb_lines.push("model.layers.0".to_owned());
    tb_lines.push(
        "  Input should be a valid integer [type=int_parsing, input_value='auto']".to_owned(),
    );
    tb_lines.push("num_heads".to_owned());
    tb_lines.push("  Field required [type=missing, input_value={}]".to_owned());
    tb_lines.extend(distinct_teardown_lines("post_tb teardown released"));
    let tb_chunk = make_chunk_record(
        &exp_tb_val,
        3,
        1,
        LogStream::Stderr,
        true,
        format!("{}\n", tb_lines.join("\n")),
    );
    let (tb_selected, tb_bytes) = assemble_summary_bounded_envelope(&exp_tb_val, &[tb_chunk], 12)?;
    assert!(tb_bytes <= MAX_ENVELOPE_BYTES);
    let tb_joined = tb_selected.join("\n");
    assert!(tb_joined.contains("model_cfg.py"));
    assert!(tb_joined.contains("ValidationError: 2 validation errors for ModelConfig"));
    assert!(tb_joined.contains("model.layers.0"));
    assert!(tb_joined.contains("num_heads"));
    assert!(tb_joined.contains("Field required [type=missing"));

    let exp_cap = ExperimentId::new("exp_c16_continuation_cap")?;
    let mut cap_lines = vec!["einops.EinopsError: capped detail test".to_owned()];
    for idx in 1..=15u32 {
        cap_lines.push(format!("  indented_detail_line_{idx:02}"));
    }
    let cap_chunk = make_chunk_record(
        &exp_cap,
        4,
        1,
        LogStream::Stderr,
        true,
        format!("{}\n", cap_lines.join("\n")),
    );
    let (cap_selected, cap_bytes) = assemble_summary_bounded_envelope(&exp_cap, &[cap_chunk], 12)?;
    assert!(cap_bytes <= MAX_ENVELOPE_BYTES);
    let cap_joined = cap_selected.join("\n");
    assert!(cap_joined.contains("indented_detail_line_12"));
    assert!(!cap_joined.contains("indented_detail_line_13"));
    assert!(!cap_joined.contains("indented_detail_line_15"));

    Ok(())
}

#[test]
fn summary_early_fatal_recovery_handles_shared_seq_cutoff_page_boundary_and_saturated_stderr()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("c16_t3_per_stream_recovery")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(9161)));
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        Arc::new(FakeClock::new(1_700_000_710_000)),
        make_config(temp.path.clone(), false, 1_000)?,
    )?;

    let exp_cutoff = ExperimentId::new("exp_c16_shared_seq_cutoff")?;
    seed_experiment_for_summary_test(&store, &exp_cutoff, "c16_shared_seq_cutoff")?;
    let cutoff_fatal =
        "FAILED tests/test_cutoff.py::test_shared - AssertionError: SHARED_CUTOFF_FATAL\n";
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_cutoff.clone(),
        stream: LogStream::Stdout,
        seq: 21,
        raw_bytes: cutoff_fatal.len(),
        compacted_bytes: cutoff_fatal.len(),
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: true,
        content_text: cutoff_fatal.to_owned(),
        artifact_ref: None,
        created_at_ms: 1_700_000_710_001,
    })?;
    let benign_stderr_21 = "UserWarning: benign stderr sharing seq 21\n";
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_cutoff.clone(),
        stream: LogStream::Stderr,
        seq: 21,
        raw_bytes: benign_stderr_21.len(),
        compacted_bytes: benign_stderr_21.len(),
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: false,
        content_text: benign_stderr_21.to_owned(),
        artifact_ref: None,
        created_at_ms: 1_700_000_710_002,
    })?;
    for seq in 22..=120u64 {
        let text = format!("benign_stdout_after_cutoff_{seq:03}\n");
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_cutoff.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text,
            artifact_ref: None,
            created_at_ms: 1_700_000_710_002 + i64::try_from(seq).unwrap_or(0),
        })?;
    }
    let cutoff_json = runtime.query_log_and_metrics_json(
        RequestId::new("req_c16_shared_cutoff")?,
        LogAndMetricsInput {
            exp_id: exp_cutoff,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(cutoff_json.len() <= MAX_ENVELOPE_BYTES);
    let cutoff_env: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(cutoff_json.as_str())?;
    let cutoff_data = cutoff_env
        .data
        .ok_or("missing shared cutoff summary data")?;
    assert!(cutoff_data.compression.has_fatal_trace);
    assert!(
        cutoff_data
            .log_lines
            .iter()
            .any(|line| line.text.contains("SHARED_CUTOFF_FATAL"))
    );

    let exp_page = ExperimentId::new("exp_c16_page_boundary_shared_seq")?;
    seed_experiment_for_summary_test(&store, &exp_page, "c16_page_boundary_shared_seq")?;
    for seq in 1..=199u64 {
        let text = format!("benign_stdout_pre_page_{seq:03}\n");
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_page.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text,
            artifact_ref: None,
            created_at_ms: 1_700_000_711_000 + i64::try_from(seq).unwrap_or(0),
        })?;
    }
    let benign_stderr_200 = "UserWarning: benign stderr occupying row 200\n";
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_page.clone(),
        stream: LogStream::Stderr,
        seq: 200,
        raw_bytes: benign_stderr_200.len(),
        compacted_bytes: benign_stderr_200.len(),
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: false,
        content_text: benign_stderr_200.to_owned(),
        artifact_ref: None,
        created_at_ms: 1_700_000_711_200,
    })?;
    let page_fatal = "FAILED tests/test_page.py::test_boundary - AssertionError: PAGE_BOUNDARY_SHARED_SEQ_FATAL\n";
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_page.clone(),
        stream: LogStream::Stdout,
        seq: 200,
        raw_bytes: page_fatal.len(),
        compacted_bytes: page_fatal.len(),
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: true,
        content_text: page_fatal.to_owned(),
        artifact_ref: None,
        created_at_ms: 1_700_000_711_201,
    })?;
    for seq in 201..=309u64 {
        let text = format!("benign_stdout_post_page_{seq:03}\n");
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_page.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text,
            artifact_ref: None,
            created_at_ms: 1_700_000_711_201 + i64::try_from(seq).unwrap_or(0),
        })?;
    }
    let page_json = runtime.query_log_and_metrics_json(
        RequestId::new("req_c16_page_boundary")?,
        LogAndMetricsInput {
            exp_id: exp_page,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(page_json.len() <= MAX_ENVELOPE_BYTES);
    let page_env: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(page_json.as_str())?;
    let page_data = page_env.data.ok_or("missing page boundary summary data")?;
    assert!(page_data.compression.has_fatal_trace);
    assert!(
        page_data
            .log_lines
            .iter()
            .any(|line| line.text.contains("PAGE_BOUNDARY_SHARED_SEQ_FATAL"))
    );

    let exp_stderr_sat = ExperimentId::new("exp_c16_saturated_stderr_early_fatal")?;
    seed_experiment_for_summary_test(&store, &exp_stderr_sat, "c16_saturated_stderr")?;
    let stderr_fatal = "RuntimeError: SATURATED_STDERR_EARLY_FATAL\n";
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_stderr_sat.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: stderr_fatal.len(),
        compacted_bytes: stderr_fatal.len(),
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: true,
        content_text: stderr_fatal.to_owned(),
        artifact_ref: None,
        created_at_ms: 1_700_000_712_001,
    })?;
    for seq in 2..=121u64 {
        let text = format!("INFO: benign stderr progress chunk {seq:03}\n");
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_stderr_sat.clone(),
            stream: LogStream::Stderr,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text,
            artifact_ref: None,
            created_at_ms: 1_700_000_712_001 + i64::try_from(seq).unwrap_or(0),
        })?;
    }
    for seq in 1..=20u64 {
        let text = format!("benign_stdout_companion_{seq:03}\n");
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_stderr_sat.clone(),
            stream: LogStream::Stdout,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text,
            artifact_ref: None,
            created_at_ms: 1_700_000_712_200 + i64::try_from(seq).unwrap_or(0),
        })?;
    }
    let sat_all_env = runtime.query_log_and_metrics(
        RequestId::new("req_c16_sat_stderr_all")?,
        LogAndMetricsInput {
            exp_id: exp_stderr_sat.clone(),
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    let sat_all_data = sat_all_env
        .data
        .ok_or("missing saturated stderr all-stream summary")?;
    assert!(
        sat_all_data
            .log_lines
            .iter()
            .any(|line| line.text.contains("SATURATED_STDERR_EARLY_FATAL"))
    );

    let sat_only_env = runtime.query_log_and_metrics(
        RequestId::new("req_c16_sat_stderr_only")?,
        LogAndMetricsInput {
            exp_id: exp_stderr_sat,
            mode: LogQueryMode::Summary,
            query: None,
            stream: Some(LogStream::Stderr),
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    let sat_only_data = sat_only_env
        .data
        .ok_or("missing saturated stderr single-stream summary")?;
    assert!(
        sat_only_data
            .log_lines
            .iter()
            .any(|line| line.text.contains("SATURATED_STDERR_EARLY_FATAL"))
    );

    Ok(())
}

#[test]
fn normalize_volatile_fatal_signature_replaces_hex_and_numeric_spans_preserving_utf8() {
    let r0 = "[rank0]: torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of 23.65 GiB of which 12.00 MiB is free. Process 14200 has 21.10 GiB memory in use.";
    let r7 = "[rank7]: torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 7 has a total capacity of 23.65 GiB of which 33.00 MiB is free. Process 14207 has 21.17 GiB memory in use.";
    let norm_r0 = normalize_volatile_fatal_signature(r0);
    let norm_r7 = normalize_volatile_fatal_signature(r7);
    assert_eq!(norm_r0, norm_r7);
    assert_eq!(
        norm_r0,
        "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate <N> GiB. GPU <N> has a total capacity of <N> GiB of which <N> MiB is free. Process <N> has <N> GiB memory in use."
    );

    let hex_a =
        "RuntimeError: illegal access at 0x7f8b12340000 (stream 0X00aB, offset -0x10, delta -3.5)";
    let hex_b =
        "RuntimeError: illegal access at 0x7f9cdeadbeef (stream 0Xff12, offset -0x20, delta +4.25)";
    assert_eq!(
        normalize_volatile_fatal_signature(hex_a),
        normalize_volatile_fatal_signature(hex_b)
    );
    assert_eq!(
        normalize_volatile_fatal_signature(hex_a),
        "RuntimeError: illegal access at <H> (stream <H>, offset -<H>, delta <N>)"
    );

    assert_eq!(
        normalize_volatile_fatal_signature("RuntimeError: \u{9519}\u{8bef} pid 14201 at 0x1a2b."),
        "RuntimeError: \u{9519}\u{8bef} pid <N> at <H>."
    );
}

#[test]
fn summary_deduplicates_volatile_8gpu_oom_and_6pid_dataloader_while_keeping_distinct_lines_separate()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("summary_volatile_oom_and_pid_dedup")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(8601)));
    let clock = Arc::new(FakeClock::new(1_700_000_720_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let oom_exp_id = ExperimentId::new("exp_c17_volatile_8gpu_oom")?;
    seed_experiment_for_summary_test(&store, &oom_exp_id, "c17_volatile_8gpu_oom")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_c17_volatile_8gpu_oom.raw.log")?;
    let mut oom_content = String::new();
    for rank in 0..8u32 {
        oom_content.push_str(&format!(
            "[rank{rank}]: Traceback (most recent call last):\n"
        ));
        oom_content.push_str(&format!(
            "[rank{rank}]:   File \"models/transformer.py\", line 142, in forward\n"
        ));
        oom_content.push_str(&format!(
            "[rank{rank}]:     out = self.flash_attn(q, k, v)\n"
        ));
        oom_content.push_str(&format!(
            "[rank{rank}]:   File \"/opt/conda/lib/python3.11/site-packages/torch/nn/functional.py\", line 3102, in sdpa\n"
        ));
        oom_content.push_str(&format!(
            "[rank{rank}]:     return torch._C._nn.scaled_dot_product_attention(q, k, v)\n"
        ));
        oom_content.push_str(&format!(
            "[rank{rank}]: torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU {rank} has a total capacity of 23.65 GiB of which {}.00 MiB is free. Process {} has 21.{} GiB memory in use.\n",
            12 + rank * 3,
            14200 + rank,
            10 + rank
        ));
    }
    store.append_log_chunk(&NewLogChunk {
        exp_id: oom_exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: oom_content.len(),
        compacted_bytes: oom_content.len(),
        raw_line_count: oom_content.lines().count(),
        compacted_line_count: oom_content.lines().count(),
        has_fatal_trace: true,
        content_text: oom_content,
        artifact_ref: Some(artifact_ref.clone()),
        created_at_ms: 1_700_000_720_001,
    })?;

    let oom_bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_c17_volatile_8gpu_oom")?,
        LogAndMetricsInput {
            exp_id: oom_exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(oom_bounded.len() <= MAX_ENVELOPE_BYTES);
    let oom_parsed: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(oom_bounded.as_str())?;
    assert_eq!(oom_parsed.status, EnvelopeStatus::Ok);
    assert!(!oom_parsed.truncated);
    let oom_data = oom_parsed
        .data
        .ok_or("missing volatile 8gpu oom summary data")?;
    let oom_lines: Vec<&str> = oom_data.log_lines.iter().map(|l| l.text.as_str()).collect();
    let oom_joined = oom_lines.join("\n");
    assert_eq!(
        oom_lines
            .iter()
            .filter(|l| l.contains("OutOfMemoryError:"))
            .count(),
        1
    );
    assert!(oom_joined.contains("File \"models/transformer.py\", line 142, in forward"));
    assert!(oom_joined.contains("out = self.flash_attn(q, k, v)"));
    assert!(oom_joined.contains("GPU 0 has a total capacity of 23.65 GiB of which 12.00 MiB is free. Process 14200 has 21.10 GiB memory in use."));
    assert!(!oom_joined.contains("<N>"));
    assert!(!oom_joined.contains("<H>"));
    assert!(oom_joined.contains("[... 7 duplicate rank tracebacks collapsed ...]"));

    let distinct_exp_id = ExperimentId::new("exp_c17_distinct_lines_oom")?;
    seed_experiment_for_summary_test(&store, &distinct_exp_id, "c17_distinct_lines_oom")?;
    let distinct_content = concat!(
        "[rank0]: Traceback (most recent call last):\n",
        "[rank0]:   File \"models/transformer.py\", line 142, in forward\n",
        "[rank0]:     out = self.flash_attn(q, k, v)\n",
        "[rank0]: torch.cuda.OutOfMemoryError: CUDA out of memory. GPU 0 has 12.00 MiB free. Process 14200.\n",
        "[rank1]: Traceback (most recent call last):\n",
        "[rank1]:   File \"models/transformer.py\", line 205, in forward\n",
        "[rank1]:     out = self.mlp(hidden)\n",
        "[rank1]: torch.cuda.OutOfMemoryError: CUDA out of memory. GPU 1 has 15.00 MiB free. Process 14201.\n",
        "[rank2]: Traceback (most recent call last):\n",
        "[rank2]:   File \"models/transformer.py\", line 142, in forward\n",
        "[rank2]:     out = self.flash_attn(q, k, v)\n",
        "[rank2]: ValueError: attention head mismatch on GPU 2 (pid 14202)\n"
    );
    store.append_log_chunk(&NewLogChunk {
        exp_id: distinct_exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: distinct_content.len(),
        compacted_bytes: distinct_content.len(),
        raw_line_count: distinct_content.lines().count(),
        compacted_line_count: distinct_content.lines().count(),
        has_fatal_trace: true,
        content_text: distinct_content.to_owned(),
        artifact_ref: Some(artifact_ref.clone()),
        created_at_ms: 1_700_000_720_002,
    })?;
    let distinct_bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_c17_distinct_lines")?,
        LogAndMetricsInput {
            exp_id: distinct_exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(16),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(distinct_bounded.len() <= MAX_ENVELOPE_BYTES);
    let distinct_parsed: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(distinct_bounded.as_str())?;
    let distinct_data = distinct_parsed
        .data
        .ok_or("missing distinct lines summary data")?;
    let distinct_lines: Vec<&str> = distinct_data
        .log_lines
        .iter()
        .map(|l| l.text.as_str())
        .collect();
    let distinct_joined = distinct_lines.join("\n");
    assert!(distinct_joined.contains("File \"models/transformer.py\", line 142, in forward"));
    assert!(distinct_joined.contains("File \"models/transformer.py\", line 205, in forward"));
    assert_eq!(
        distinct_lines
            .iter()
            .filter(|l| l.contains("OutOfMemoryError:"))
            .count(),
        2
    );
    assert!(distinct_joined.contains("ValueError: attention head mismatch on GPU 2 (pid 14202)"));
    assert!(!distinct_joined.contains("collapsed"));

    let pid_exp_id = ExperimentId::new("exp_c17_6pid_dataloader")?;
    seed_experiment_for_summary_test(&store, &pid_exp_id, "c17_6pid_dataloader")?;
    let mut pid_content = String::new();
    for worker_idx in 0..6u32 {
        let pid = 14201 + worker_idx;
        pid_content.push_str("Traceback (most recent call last):\n");
        pid_content.push_str("  File \"data/loader.py\", line 88, in __getitem__\n");
        pid_content.push_str("    sample = self.decode_frame(idx)\n");
        pid_content.push_str(
            "  File \"/opt/conda/lib/python3.11/site-packages/torch/utils/data/dataloader.py\", line 1277, in _try_get_data\n",
        );
        pid_content.push_str("    data = self._data_queue.get(timeout=timeout)\n");
        pid_content.push_str(&format!(
            "RuntimeError: DataLoader worker (pid {pid}) is killed by signal: Killed.\n"
        ));
    }
    store.append_log_chunk(&NewLogChunk {
        exp_id: pid_exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: pid_content.len(),
        compacted_bytes: pid_content.len(),
        raw_line_count: pid_content.lines().count(),
        compacted_line_count: pid_content.lines().count(),
        has_fatal_trace: true,
        content_text: pid_content,
        artifact_ref: Some(artifact_ref),
        created_at_ms: 1_700_000_720_003,
    })?;

    let pid_bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_c17_6pid_dataloader")?,
        LogAndMetricsInput {
            exp_id: pid_exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(pid_bounded.len() <= MAX_ENVELOPE_BYTES);
    let pid_parsed: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(pid_bounded.as_str())?;
    let pid_data = pid_parsed
        .data
        .ok_or("missing 6pid dataloader summary data")?;
    let pid_lines: Vec<&str> = pid_data.log_lines.iter().map(|l| l.text.as_str()).collect();
    let pid_joined = pid_lines.join("\n");
    assert_eq!(
        pid_lines
            .iter()
            .filter(|l| l.contains("DataLoader worker"))
            .count(),
        1
    );
    assert!(pid_joined.contains("File \"data/loader.py\", line 88, in __getitem__"));
    assert!(pid_joined.contains("sample = self.decode_frame(idx)"));
    assert!(
        pid_joined
            .contains("RuntimeError: DataLoader worker (pid 14201) is killed by signal: Killed.")
    );
    assert!(pid_joined.contains("[... 5 duplicate tracebacks collapsed ...]"));
    assert!(!pid_joined.contains("duplicate rank traceback"));

    let standalone_exp_id = ExperimentId::new("exp_c17_volatile_standalone")?;
    seed_experiment_for_summary_test(&store, &standalone_exp_id, "c17_volatile_standalone")?;
    let mut standalone_content = String::new();
    for rank in 0..4u32 {
        standalone_content.push_str(&format!(
            "[rank{rank}]: RuntimeError: CUDA error at 0x7f0000{rank:02x} on GPU {rank} (pid {})\n",
            15000 + rank
        ));
    }
    store.append_log_chunk(&NewLogChunk {
        exp_id: standalone_exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: standalone_content.len(),
        compacted_bytes: standalone_content.len(),
        raw_line_count: standalone_content.lines().count(),
        compacted_line_count: standalone_content.lines().count(),
        has_fatal_trace: true,
        content_text: standalone_content,
        artifact_ref: None,
        created_at_ms: 1_700_000_720_004,
    })?;
    let standalone_bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_c17_volatile_standalone")?,
        LogAndMetricsInput {
            exp_id: standalone_exp_id,
            mode: LogQueryMode::Summary,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(12),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(standalone_bounded.len() <= MAX_ENVELOPE_BYTES);
    let standalone_parsed: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(standalone_bounded.as_str())?;
    let standalone_data = standalone_parsed
        .data
        .ok_or("missing volatile standalone summary data")?;
    let standalone_lines: Vec<&str> = standalone_data
        .log_lines
        .iter()
        .map(|l| l.text.as_str())
        .collect();
    assert_eq!(
        standalone_lines,
        vec![
            "[rank0]: RuntimeError: CUDA error at 0x7f000000 on GPU 0 (pid 15000)",
            "[... 3 duplicate rank fatal lines collapsed ...]",
        ]
    );
    Ok(())
}

#[test]
fn long_fatal_line_preserves_head_and_tail_within_512_bytes_in_summary()
-> Result<(), Box<dyn Error>> {
    let mut include_flags = String::new();
    for idx in 0..32u32 {
        include_flags.push_str(&format!(
            " -I/opt/conda/envs/torch24/lib/python3.11/site-packages/pkg_{idx:02}/include"
        ));
    }
    let long_fatal = format!(
        "RuntimeError: Error building extension 'fused_adam_cuda': /usr/local/cuda/bin/nvcc{include_flags} -O3 -arch=sm_89 csrc/fused_adam.cu(42): error: identifier \"warp_reduce_sum\" is undefined (TAIL_ERROR_SENTINEL)"
    );
    assert!(long_fatal.len() >= 1_400);

    let direct = truncate_fatal_line_head_tail(&long_fatal, 512);
    assert!(direct.len() <= 512);
    assert!(direct.contains("RuntimeError: Error building extension"));
    assert!(direct.contains(" ... "));
    assert!(direct.contains("csrc/fused_adam.cu(42): error:"));
    assert!(direct.contains("TAIL_ERROR_SENTINEL"));

    let exp_id = ExperimentId::new("exp_c18_long_fatal_head_tail")?;
    let compression = CompressionStats::from_totals(
        u64::try_from(long_fatal.len()).unwrap_or(0),
        u64::try_from(long_fatal.len()).unwrap_or(0),
        true,
    );
    let long_other_stderr =
        format!("nvcc_driver_stderr_prefix{include_flags} OTHER_STDERR_TAIL_SENTINEL");
    let long_context_stdout =
        format!("stdout_context_prefix{include_flags} CONTEXT_STDOUT_TAIL_SENTINEL");
    let chunks = vec![
        LogChunkRecord {
            chunk_id: 1,
            exp_id: exp_id.clone(),
            stream: LogStream::Stderr,
            seq: 1,
            raw_bytes: long_fatal.len(),
            compacted_bytes: long_fatal.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: true,
            content_text: long_fatal,
            artifact_ref: None,
            created_at_ms: 1_700_000_800_001,
        },
        LogChunkRecord {
            chunk_id: 2,
            exp_id: exp_id.clone(),
            stream: LogStream::Stderr,
            seq: 2,
            raw_bytes: long_other_stderr.len(),
            compacted_bytes: long_other_stderr.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: long_other_stderr,
            artifact_ref: None,
            created_at_ms: 1_700_000_800_002,
        },
        LogChunkRecord {
            chunk_id: 3,
            exp_id: exp_id.clone(),
            stream: LogStream::Stdout,
            seq: 3,
            raw_bytes: long_context_stdout.len(),
            compacted_bytes: long_context_stdout.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: long_context_stdout,
            artifact_ref: None,
            created_at_ms: 1_700_000_800_003,
        },
    ];

    let summary = assemble_summary(SummaryAssemblyInput {
        exp_id: &exp_id,
        compression: &compression,
        chunks: &chunks,
        metric_records: &[],
        artifact_ref: None,
        guard_verdict: None,
        line_limit: 8,
        metric_limit: 4,
        max_data_bytes: Some(3_000),
    });

    let fatal_view = summary
        .log_lines
        .iter()
        .find(|line| line.text.contains("RuntimeError: Error building extension"))
        .ok_or("missing head+tail fatal summary line")?;
    assert!(fatal_view.text.len() <= 512);
    assert!(fatal_view.text.contains(" ... "));
    assert!(fatal_view.text.contains("TAIL_ERROR_SENTINEL"));

    let other_stderr_view = summary
        .log_lines
        .iter()
        .find(|line| line.text.contains("nvcc_driver_stderr_prefix"))
        .ok_or("missing head+tail other stderr summary line")?;
    assert!(other_stderr_view.text.len() <= 512);
    assert!(other_stderr_view.text.contains(" ... "));
    assert!(
        other_stderr_view
            .text
            .contains("OTHER_STDERR_TAIL_SENTINEL")
    );

    let context_view = summary
        .log_lines
        .iter()
        .find(|line| line.text.contains("stdout_context_prefix"))
        .ok_or("missing context stdout summary line")?;
    assert!(context_view.text.len() <= 256);
    assert!(!context_view.text.contains("CONTEXT_STDOUT_TAIL_SENTINEL"));
    Ok(())
}

#[test]
fn truncate_fatal_line_head_tail_preserves_multibyte_utf8_and_small_budget_fallback() {
    let mut middle = String::new();
    for _ in 0..85 {
        middle.push_str("\u{6838}\u{5fc3}\u{7f16}\u{8bd1}\u{1f525}\u{1f680}");
    }
    let long_utf8 = format!(
        "RuntimeError: \u{5934}\u{90e8}\u{6807}\u{8bb0}\u{1f6a8} {middle} \u{5c3e}\u{90e8}\u{9519}\u{8bef}\u{1f4a5}UTF8_TAIL_SENTINEL"
    );
    assert!(long_utf8.len() >= 1_200);

    let truncated_512 = truncate_fatal_line_head_tail(&long_utf8, 512);
    assert!(truncated_512.len() <= 512);
    assert!(truncated_512.contains("RuntimeError: \u{5934}\u{90e8}\u{6807}\u{8bb0}\u{1f6a8}"));
    assert!(truncated_512.contains(" ... "));
    assert!(truncated_512.contains("\u{5c3e}\u{90e8}\u{9519}\u{8bef}\u{1f4a5}UTF8_TAIL_SENTINEL"));

    for budget in (64..=96).chain(500..=520) {
        let clipped = truncate_fatal_line_head_tail(&long_utf8, budget);
        assert!(clipped.len() <= budget);
        assert!(clipped.contains(" ... "));
    }

    for small_budget in [0usize, 1, 2, 3, 4, 15, 32, 63] {
        let clipped = truncate_fatal_line_head_tail(&long_utf8, small_budget);
        assert!(clipped.len() <= small_budget);
        assert_eq!(clipped, truncate_utf8_bytes(&long_utf8, small_budget));
        assert!(!clipped.contains(" ... "));
    }

    let short = "RuntimeError: \u{77ed}\u{9519}\u{8bef}\u{1f525}";
    assert_eq!(truncate_fatal_line_head_tail(short, short.len()), short);
    assert_eq!(truncate_fatal_line_head_tail(short, 128), short);
}

#[test]
fn archive_fatal_lines_survive_distinct_teardown_chatter_in_assemble_summary()
-> Result<(), Box<dyn Error>> {
    let exp_id = ExperimentId::new("exp_c18_archive_fatal_parity")?;
    let mut teardown_block = String::from("tar: Error is not recoverable: exiting now\n");
    for idx in 1..=20u32 {
        teardown_block.push_str(&format!(
            "teardown cleanup step {idx:02}: releasing staging handle shard_{idx:02}\n"
        ));
    }
    let compression = CompressionStats::from_totals(
        u64::try_from(teardown_block.len()).unwrap_or(0),
        u64::try_from(teardown_block.len()).unwrap_or(0),
        true,
    );
    let chunk = LogChunkRecord {
        chunk_id: 1,
        exp_id: exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 1,
        raw_bytes: teardown_block.len(),
        compacted_bytes: teardown_block.len(),
        raw_line_count: teardown_block.lines().count(),
        compacted_line_count: teardown_block.lines().count(),
        has_fatal_trace: false,
        content_text: teardown_block,
        artifact_ref: None,
        created_at_ms: 1_700_000_810_001,
    };

    let summary = assemble_summary(SummaryAssemblyInput {
        exp_id: &exp_id,
        compression: &compression,
        chunks: &[chunk],
        metric_records: &[],
        artifact_ref: None,
        guard_verdict: None,
        line_limit: 8,
        metric_limit: 4,
        max_data_bytes: Some(2_000),
    });
    assert!(
        summary
            .log_lines
            .iter()
            .any(|line| line.text == "tar: Error is not recoverable: exiting now")
    );

    for archive_fatal in [
        "gzip: stdin: unexpected end of file",
        "unzip: cannot find zipfile directory in one of dataset.zip",
        "archive_tool: Corrupt Archive detected while unpacking shard_07.tar.gz",
    ] {
        let mut content = format!("{archive_fatal}\n");
        for idx in 1..=20u32 {
            content.push_str(&format!("post_unpack_cleanup_line_{idx:02}: status=done\n"));
        }
        let c = LogChunkRecord {
            chunk_id: 2,
            exp_id: exp_id.clone(),
            stream: LogStream::Stdout,
            seq: 2,
            raw_bytes: content.len(),
            compacted_bytes: content.len(),
            raw_line_count: content.lines().count(),
            compacted_line_count: content.lines().count(),
            has_fatal_trace: false,
            content_text: content,
            artifact_ref: None,
            created_at_ms: 1_700_000_810_002,
        };
        let out = assemble_summary(SummaryAssemblyInput {
            exp_id: &exp_id,
            compression: &compression,
            chunks: &[c],
            metric_records: &[],
            artifact_ref: None,
            guard_verdict: None,
            line_limit: 6,
            metric_limit: 4,
            max_data_bytes: Some(2_000),
        });
        assert!(
            out.log_lines.iter().any(|line| line.text == archive_fatal),
            "expected archive fatal line to survive teardown chatter: {archive_fatal}"
        );
    }

    Ok(())
}

#[test]
fn in_memory_store_query_metrics_trims_and_skips_blank_metric_names() -> Result<(), Box<dyn Error>>
{
    let store = InMemoryStore::new();
    store.ensure_workspace(&siftrun_core::WorkspaceRecord {
        workspace_id: WorkspaceId::new("lab_ws")?,
        root_path: ".".to_owned(),
        config_version: siftrun_core::CONFIG_SCHEMA_VERSION,
        created_at_ms: 1_700_000_820_000,
        updated_at_ms: 1_700_000_820_000,
    })?;
    let exp_id = ExperimentId::new("exp_c18_trimmed_metric_names")?;
    seed_experiment_for_summary_test(&store, &exp_id, "c18_trimmed_metric_names")?;
    store.record_metrics(
        &exp_id,
        1,
        1_700_000_820_001,
        &[
            ExtractedMetric {
                name: "train/loss".to_owned(),
                step: Some(10),
                epoch: Some(1),
                value_f64: Some(0.42),
                special_value: None,
                unit: None,
                is_anomaly: false,
            },
            ExtractedMetric {
                name: "val/acc@1".to_owned(),
                step: Some(10),
                epoch: Some(1),
                value_f64: Some(0.91),
                special_value: None,
                unit: None,
                is_anomaly: false,
            },
            ExtractedMetric {
                name: "lr".to_owned(),
                step: Some(10),
                epoch: Some(1),
                value_f64: Some(0.001),
                special_value: None,
                unit: None,
                is_anomaly: false,
            },
        ],
    )?;

    let padded = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: Some(vec!["  Train/Loss ".to_owned(), " Val/Acc@1 ".to_owned()]),
        limit: 10,
    })?;
    let padded_names: Vec<&str> = padded.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(padded_names, vec!["train/loss", "val/acc@1"]);

    let mixed_blank = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: Some(vec![
            "   ".to_owned(),
            "  Train/Loss ".to_owned(),
            "\t\n".to_owned(),
        ]),
        limit: 10,
    })?;
    let mixed_names: Vec<&str> = mixed_blank.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(mixed_names, vec!["train/loss"]);

    let all_blank = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: Some(vec!["  ".to_owned(), "\t".to_owned()]),
        limit: 10,
    })?;
    assert!(all_blank.is_empty());

    let empty = store.query_metrics(&MetricQuery {
        exp_id: exp_id.clone(),
        names: Some(Vec::new()),
        limit: 10,
    })?;
    assert!(empty.is_empty());

    let unfiltered = store.query_metrics(&MetricQuery {
        exp_id,
        names: None,
        limit: 10,
    })?;
    assert_eq!(unfiltered.len(), 3);

    Ok(())
}

fn distinct_teardown_35_lines(prefix: &str) -> Vec<String> {
    const WORDS: [&str; 35] = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
        "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra",
        "tango", "uniform", "victor", "whiskey", "xray", "yankee", "zulu", "amber", "bronze",
        "cobalt", "emerald", "garnet", "ivory", "jasper", "onyx", "quartz",
    ];
    WORDS
        .iter()
        .map(|w| format!("{prefix} subsystem_{w} flushed_buffer_{w} cleanly"))
        .collect()
}

#[test]
fn cancel_returns_cobudgeted_inline_summary_with_metrics_and_hang_line()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("c19_cancel_inline_plain")?;
        let store = Arc::new(InMemoryStore::new());
        let burst_sent = Arc::new(Notify::new());
        let burst_stdout = concat!(
            "step=10 loss=0.8123 acc=71.2\n",
            "step=20 loss=0.6543 acc=79.5\n",
            "WAITING_ON_BARRIER_RANK_0\n"
        )
        .as_bytes()
        .to_vec();
        let executor = Arc::new(FakeExecutor::burst_then_wait_for_cancel(
            vec![(LogStream::Stdout, burst_stdout)],
            Arc::clone(&burst_sent),
            Vec::new(),
            9191,
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_900_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let mut submit_input = sample_submit_input("c19_cancel_plain_hang", None);
        submit_input.run_audit = Some(false);
        let submit_env = runtime
            .submit_experiment(RequestId::new("req_c19_cancel_plain_submit")?, submit_input)
            .await;
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let exp_id = submit_env.data.ok_or("missing submit data")?.exp_id;

        tokio::time::timeout(Duration::from_secs(2), burst_sent.notified()).await?;

        let cancel_json = runtime
            .control_experiment_json(
                RequestId::new("req_c19_cancel_plain_do")?,
                ExpControlInput {
                    action: ControlAction::Cancel,
                    exp_id: Some(exp_id),
                    reason: Some("hung_on_barrier".to_owned()),
                    wait_secs: None,
                },
            )
            .await;
        assert!(
            cancel_json.len() <= MAX_ENVELOPE_BYTES,
            "plain cancel envelope exceeded 4KB: {}",
            cancel_json.len()
        );
        let cancel_env: ResponseEnvelope<ExpControlData> =
            serde_json::from_str(cancel_json.as_str())?;
        assert_eq!(cancel_env.status, EnvelopeStatus::Ok);
        assert!(!cancel_env.truncated);
        assert!(cancel_env.truncation_meta.is_none());

        let cancel_data = cancel_env.data.ok_or("missing plain cancel data")?;
        assert_eq!(cancel_data.action, ControlAction::Cancel);
        assert_eq!(cancel_data.previous_status, Some(ExperimentStatus::Running));
        assert_eq!(
            cancel_data.current_status,
            Some(ExperimentStatus::Cancelled)
        );
        assert!(cancel_data.audit_summary.is_none());

        let summary = cancel_data
            .summary
            .ok_or("expected inline summary on plain cancel")?;
        assert!(
            summary
                .log_lines
                .iter()
                .any(|line| line.text.contains("WAITING_ON_BARRIER_RANK_0"))
        );
        let loss_latest = summary
            .metrics
            .iter()
            .find(|m| m.name == "loss" && m.step == Some(20))
            .ok_or("missing latest step=20 loss metric on plain cancel")?;
        assert!(
            loss_latest
                .value_f64
                .is_some_and(|v| (v - 0.6543).abs() < 1e-6)
        );
        let acc_latest = summary
            .metrics
            .iter()
            .find(|m| m.name == "acc" && m.step == Some(20))
            .ok_or("missing latest step=20 acc metric on plain cancel")?;
        assert!(
            acc_latest
                .value_f64
                .is_some_and(|v| (v - 79.5).abs() < 1e-6)
        );
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn cancel_with_large_audit_summary_cobudgets_inline_summary_without_truncation()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("c19_cancel_inline_audited")?;
        let store = Arc::new(InMemoryStore::new());
        let burst_sent = Arc::new(Notify::new());
        let burst_stdout = concat!(
            "step=5 loss=1.421 acc=64.5\n",
            "STUCK_WAITING_NCCL_CANCEL_SENTINEL\n"
        )
        .as_bytes()
        .to_vec();
        let executor = Arc::new(FakeExecutor::burst_then_wait_for_cancel(
            vec![(LogStream::Stdout, burst_stdout)],
            Arc::clone(&burst_sent),
            Vec::new(),
            9192,
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_910_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(WarningAuditorStub::new(16)),
            clock,
            config,
        )?;

        let submit_input = sample_submit_input("c19_cancel_audited_hang", None);
        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_c19_cancel_audited_submit")?,
                submit_input,
            )
            .await;
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let exp_id = submit_env.data.ok_or("missing audited submit data")?.exp_id;

        tokio::time::timeout(Duration::from_secs(2), burst_sent.notified()).await?;

        let cancel_json = runtime
            .control_experiment_json(
                RequestId::new("req_c19_cancel_audited_do")?,
                ExpControlInput {
                    action: ControlAction::Cancel,
                    exp_id: Some(exp_id.clone()),
                    reason: Some("hung_audited".to_owned()),
                    wait_secs: None,
                },
            )
            .await;
        assert!(
            cancel_json.len() <= MAX_ENVELOPE_BYTES,
            "audited cancel envelope exceeded 4KB: {}",
            cancel_json.len()
        );
        let cancel_env: ResponseEnvelope<ExpControlData> =
            serde_json::from_str(cancel_json.as_str())?;
        assert_eq!(cancel_env.status, EnvelopeStatus::Ok);
        assert!(!cancel_env.truncated);
        assert!(cancel_env.truncation_meta.is_none());

        let cancel_data = cancel_env.data.ok_or("missing audited cancel data")?;
        assert_eq!(cancel_data.action, ControlAction::Cancel);
        assert_eq!(cancel_data.previous_status, Some(ExperimentStatus::Running));
        assert_eq!(
            cancel_data.current_status,
            Some(ExperimentStatus::Cancelled)
        );

        let audit = cancel_data
            .audit_summary
            .as_ref()
            .ok_or("missing co-budgeted audit_summary on audited cancel")?;
        assert_eq!(audit.findings_total, 16);
        assert!(!audit.findings.is_empty() && audit.findings.len() < 16);
        assert_eq!(audit.findings[0].severity, AuditSeverity::Critical);
        assert!(serde_json::to_string(audit)?.len() <= 1_200);

        let persisted_audit = store
            .get_latest_audit(&exp_id)?
            .ok_or("missing full persisted audit in store")?;
        assert_eq!(persisted_audit.findings_total, 16);
        assert_eq!(persisted_audit.findings.len(), 16);

        let summary = cancel_data
            .summary
            .ok_or("expected inline summary on audited cancel")?;
        assert!(
            summary
                .log_lines
                .iter()
                .any(|line| line.text.contains("STUCK_WAITING_NCCL_CANCEL_SENTINEL"))
        );
        let loss_metric = summary
            .metrics
            .iter()
            .find(|m| m.name == "loss" && m.step == Some(5))
            .ok_or("missing step=5 loss metric on audited cancel")?;
        assert!(
            loss_metric
                .value_f64
                .is_some_and(|v| (v - 1.421).abs() < 1e-6)
        );
        let acc_metric = summary
            .metrics
            .iter()
            .find(|m| m.name == "acc" && m.step == Some(5))
            .ok_or("missing step=5 acc metric on audited cancel")?;
        assert!(
            acc_metric
                .value_f64
                .is_some_and(|v| (v - 64.5).abs() < 1e-6)
        );
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn summary_prioritizes_cpp_cuda_dynamo_asan_and_curl_fatals_over_35_distinct_teardown_lines()
-> Result<(), Box<dyn Error>> {
    let cases: [(&str, &[&str], &[&str]); 9] = [
        (
            "cuda_device_assert",
            &[
                "python: aten/src/ATen/native/cuda/Indexing.cu:1289: indexSelectLargeIndex: block: [0,0,0], thread: [0,0,0] Assertion `srcIndex < srcSelectDimSize` failed.",
            ],
            &["Assertion `srcIndex < srcSelectDimSize` failed."],
        ),
        (
            "cpp_terminate",
            &[
                "terminate called after throwing an instance of 'c10::Error'",
                "  what():  CUDA allocator failed to reserve 4096 MiB",
            ],
            &[
                "terminate called after throwing",
                "what():  CUDA allocator failed",
            ],
        ),
        (
            "cpp_terminate_no_active",
            &[
                "terminate called without an active exception",
                "  what():  background worker aborted",
            ],
            &[
                "terminate called without an active exception",
                "what():  background worker aborted",
            ],
        ),
        (
            "torch_dynamo_compile",
            &[
                "torch._dynamo.exc.BackendCompilerFailed: backend='inductor' raised:",
                "  Lowering failure in custom_flash_op(q, k, v)",
            ],
            &[
                "BackendCompilerFailed",
                "Lowering failure in custom_flash_op",
            ],
        ),
        (
            "asan_heap_overflow",
            &[
                "==12345==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x602000000014",
                "    #0 0x7f123456 in flash_fwd_kernel csrc/flash_attn.cu:88",
            ],
            &[
                "AddressSanitizer: heap-buffer-overflow",
                "flash_fwd_kernel csrc/flash_attn.cu:88",
            ],
        ),
        (
            "ubsan_and_other_sanitizers",
            &[
                "runtime error: UndefinedBehaviorSanitizer: signed integer overflow",
                "    #0 0x7f999999 in layernorm_fwd csrc/ln.cu:41",
            ],
            &[
                "UndefinedBehaviorSanitizer: signed integer overflow",
                "layernorm_fwd csrc/ln.cu:41",
            ],
        ),
        (
            "curl_dns_error",
            &["curl: (6) Could not resolve host: datasets.example.invalid"],
            &["curl: (6) Could not resolve host"],
        ),
        (
            "floating_point_exception",
            &["Floating point exception (core dumped)"],
            &["Floating point exception (core dumped)"],
        ),
        (
            "sigfpe_signal",
            &["Program received signal SIGFPE, Arithmetic exception."],
            &["SIGFPE"],
        ),
    ];

    for (case_idx, (name, fatal_lines, expected_needles)) in cases.iter().enumerate() {
        for has_fatal_flag in [false, true] {
            let exp_id = ExperimentId::new(format!(
                "exp_c19_v17b_{name}_{}",
                usize::from(has_fatal_flag)
            ))?;
            let mut lines: Vec<String> = (0..15u32)
                .map(|i| format!("INFO warmup_batch_{i} elapsed=0.{i}s"))
                .collect();
            for &fl in *fatal_lines {
                lines.push(fl.to_owned());
            }
            lines.extend(distinct_teardown_35_lines("INFO teardown"));
            let chunk = make_chunk_record(
                &exp_id,
                i64::try_from(case_idx + 1).unwrap_or(1),
                1,
                LogStream::Stdout,
                has_fatal_flag,
                format!("{}\n", lines.join("\n")),
            );
            let (selected, envelope_bytes) =
                assemble_summary_bounded_envelope(&exp_id, &[chunk], 12)?;
            assert!(envelope_bytes <= MAX_ENVELOPE_BYTES);
            let joined = selected.join("\n");
            for &needle in *expected_needles {
                assert!(
                    joined.contains(needle),
                    "case {name} (has_fatal={has_fatal_flag}) missing '{needle}' in summary:\n{joined}"
                );
            }
        }
    }

    let fp_exp_id = ExperimentId::new("exp_c19_v17b_anti_fp")?;
    let mut fp_lines = vec![
        "test assertion passed for all 64 shards".to_owned(),
        "registered my_sigfpe_handler for telemetry".to_owned(),
        "curl: (1234) ignored malformed status code".to_owned(),
        "BackendCompilerFailedHelper initialized".to_owned(),
    ];
    fp_lines.extend(distinct_teardown_35_lines("INFO teardown"));
    let fp_chunk = make_chunk_record(
        &fp_exp_id,
        99,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", fp_lines.join("\n")),
    );
    let (fp_selected, fp_bytes) = assemble_summary_bounded_envelope(&fp_exp_id, &[fp_chunk], 12)?;
    assert!(fp_bytes <= MAX_ENVELOPE_BYTES);
    let fp_joined = fp_selected.join("\n");
    assert!(!fp_joined.contains("test assertion passed"));
    assert!(!fp_joined.contains("my_sigfpe_handler"));
    assert!(!fp_joined.contains("curl: (1234)"));
    assert!(!fp_joined.contains("BackendCompilerFailedHelper"));
    assert!(fp_joined.contains("subsystem_quartz"));

    Ok(())
}

#[test]
fn search_exact_cpp_and_quoted_phrase_reject_false_positives_and_rank_exact_first()
-> Result<(), Box<dyn Error>> {
    assert_eq!(
        parse_structured_search_terms("C++ \"CUDA out of memory\""),
        vec![
            ParsedSearchTerm {
                text: "c++".to_owned(),
                quoted: false,
            },
            ParsedSearchTerm {
                text: "cuda out of memory".to_owned(),
                quoted: true,
            },
        ]
    );
    assert!(!line_matches_search_term(
        "build step 0: gcc -c src/module_0.c -o build/module_0.o",
        "c++",
    ));
    assert!(!line_matches_search_term("gcc -g main.c", "g++"));
    assert!(!line_matches_search_term("alpha beta", "a+"));
    assert!(!line_matches_search_term("epoch 1 error", "e_1"));
    assert!(line_matches_search_term(
        "fatal: c++ abi mismatch real_cpp_sentinel",
        "c++",
    ));
    assert!(!line_matches_parsed_term(
        "info unrelated cuda memory note out of order",
        &ParsedSearchTerm {
            text: "cuda out of memory".to_owned(),
            quoted: true,
        },
    ));
    assert!(line_matches_search_term(
        "epoch 1 train loss 0.42",
        "train_loss",
    ));
    assert!(!line_matches_parsed_term(
        "epoch 1 train loss 0.42",
        &ParsedSearchTerm {
            text: "train_loss".to_owned(),
            quoted: true,
        },
    ));

    let exp_cpp = ExperimentId::new("exp_c20_cpp_exact")?;
    let mut cpp_chunks = Vec::new();
    for idx in 0..15u64 {
        cpp_chunks.push(make_chunk_record(
            &exp_cpp,
            i64::try_from(idx + 1).unwrap_or(1),
            idx + 1,
            LogStream::Stdout,
            false,
            format!("build step {idx}: gcc -c src/module_{idx}.c -o build/module_{idx}.o\n"),
        ));
    }
    cpp_chunks.push(make_chunk_record(
        &exp_cpp,
        16,
        16,
        LogStream::Stdout,
        true,
        "fatal: C++ ABI mismatch (_GLIBCXX_USE_CXX11_ABI=0) REAL_CPP_SENTINEL\n".to_owned(),
    ));

    let cpp_views = chunks_to_matching_line_views(&cpp_chunks, "C++", 5, 256);
    assert_eq!(cpp_views.len(), 1);
    assert!(cpp_views[0].text.contains("REAL_CPP_SENTINEL"));
    assert!(!cpp_views.iter().any(|l| l.text.contains("gcc -c")));

    let temp = TempWorkspace::new("c20_t3_search_parity")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9201)));
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        Arc::new(FakeClock::new(1_700_000_920_000)),
        make_config(temp.path.clone(), false, 1_000)?,
    )?;
    seed_experiment_for_summary_test(&store, &exp_cpp, "c20_cpp_exact")?;
    for chunk in &cpp_chunks {
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_cpp.clone(),
            stream: chunk.stream,
            seq: chunk.seq,
            raw_bytes: chunk.raw_bytes,
            compacted_bytes: chunk.compacted_bytes,
            raw_line_count: chunk.raw_line_count,
            compacted_line_count: chunk.compacted_line_count,
            has_fatal_trace: chunk.has_fatal_trace,
            content_text: chunk.content_text.clone(),
            artifact_ref: None,
            created_at_ms: chunk.created_at_ms,
        })?;
    }
    let cpp_rt_env = runtime.query_log_and_metrics(
        RequestId::new("req_c20_cpp_search")?,
        LogAndMetricsInput {
            exp_id: exp_cpp,
            mode: LogQueryMode::Search,
            query: Some("C++".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(5),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(cpp_rt_env.status, EnvelopeStatus::Ok);
    let cpp_rt_data = cpp_rt_env.data.ok_or("missing cpp runtime search data")?;
    assert_eq!(cpp_rt_data.log_lines.len(), 1);
    assert!(cpp_rt_data.log_lines[0].text.contains("REAL_CPP_SENTINEL"));
    assert!(
        !cpp_rt_data
            .log_lines
            .iter()
            .any(|l| l.text.contains("gcc -c"))
    );

    let exp_phrase = ExperimentId::new("exp_c20_quoted_phrase")?;
    let mixed_phrase_content = concat!(
        "INFO startup header line 0\n",
        "INFO unrelated CUDA memory note out of order\n",
        "INFO middle separator line 1\n",
        "RuntimeError: CUDA out of memory. Tried to allocate 4.00 GiB\n",
        "INFO middle separator line 3\n",
    );
    let phrase_chunk = make_chunk_record(
        &exp_phrase,
        1,
        1,
        LogStream::Stdout,
        true,
        mixed_phrase_content.to_owned(),
    );
    let phrase_views = chunks_to_matching_line_views(
        std::slice::from_ref(&phrase_chunk),
        "\"CUDA out of memory\"",
        5,
        256,
    );
    assert!(!phrase_views.is_empty());
    assert!(
        phrase_views[0]
            .text
            .contains("RuntimeError: CUDA out of memory")
    );
    assert!(!phrase_views.iter().any(|l| l.text.contains("out of order")));

    seed_experiment_for_summary_test(&store, &exp_phrase, "c20_quoted_phrase")?;
    let out_of_order_only = "INFO unrelated CUDA memory note out of order\n";
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_phrase.clone(),
        stream: LogStream::Stdout,
        seq: 1,
        raw_bytes: out_of_order_only.len(),
        compacted_bytes: out_of_order_only.len(),
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: false,
        content_text: out_of_order_only.to_owned(),
        artifact_ref: None,
        created_at_ms: 1_700_000_920_100,
    })?;
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_phrase.clone(),
        stream: LogStream::Stdout,
        seq: 2,
        raw_bytes: mixed_phrase_content.len(),
        compacted_bytes: mixed_phrase_content.len(),
        raw_line_count: 5,
        compacted_line_count: 5,
        has_fatal_trace: true,
        content_text: mixed_phrase_content.to_owned(),
        artifact_ref: None,
        created_at_ms: 1_700_000_920_101,
    })?;
    let fts_phrase_hits =
        store.search_logs_fts(&exp_phrase, "\"CUDA out of memory\"", None, None, 5)?;
    assert_eq!(fts_phrase_hits.len(), 1);
    assert_eq!(fts_phrase_hits[0].seq, 2);

    let exp_compound = ExperimentId::new("exp_c20_compound_rank")?;
    let subtoken_only_chunk = make_chunk_record(
        &exp_compound,
        1,
        1,
        LogStream::Stdout,
        false,
        "step 1: train loss = 0.812\n".to_owned(),
    );
    let subtoken_views = chunks_to_matching_line_views(
        std::slice::from_ref(&subtoken_only_chunk),
        "train_loss",
        5,
        256,
    );
    assert_eq!(subtoken_views.len(), 1);
    assert!(subtoken_views[0].text.contains("train loss = 0.812"));

    let mixed_rank_chunk = make_chunk_record(
        &exp_compound,
        2,
        2,
        LogStream::Stdout,
        false,
        concat!(
            "step 1: train loss = 0.812\n",
            "step 2: separator line\n",
            "step 3: train_loss = 0.415\n",
        )
        .to_owned(),
    );
    let ranked_views = chunks_to_matching_line_views(
        std::slice::from_ref(&mixed_rank_chunk),
        "train_loss",
        5,
        256,
    );
    assert!(ranked_views.len() >= 2);
    assert!(ranked_views[0].text.contains("train_loss = 0.415"));
    assert!(ranked_views[1].text.contains("train loss = 0.812"));

    let long_quoted_center_line = format!(
        "train loss header {} late_exact_sentinel_token tail",
        "x".repeat(260)
    );
    let quoted_and_exact_terms =
        parse_structured_search_terms("\"train_loss\" late_exact_sentinel_token");
    let clipped_quoted =
        truncate_line_around_match(&long_quoted_center_line, &quoted_and_exact_terms, 96);
    assert!(clipped_quoted.len() <= 96);
    assert!(clipped_quoted.contains("late_exact_sentinel_token"));

    Ok(())
}

#[test]
fn summary_prioritizes_infra_and_signal_fatals_over_35_distinct_teardown_lines()
-> Result<(), Box<dyn Error>> {
    let cases: [(&str, &str, &str); 13] = [
        (
            "bare_enospc",
            "cp: error writing '/mnt/ckpt/model.pt': No space left on device",
            "No space left on device",
        ),
        (
            "bare_edquot",
            "write failed: Disk quota exceeded",
            "Disk quota exceeded",
        ),
        (
            "mpirun_sig9",
            "mpirun noticed that process rank 3 with PID 48120 on node gpu04 exited on signal 9 (Killed).",
            "exited on signal 9",
        ),
        (
            "ssh_perm_denied",
            "git@github.com: Permission denied (publickey).",
            "Permission denied (publickey)",
        ),
        (
            "ssh_perm_denied_multi_method",
            "git@github.com: Permission denied (publickey,keyboard-interactive).",
            "Permission denied (publickey,keyboard-interactive)",
        ),
        (
            "colon_perm_denied",
            "bash: ./run_train.sh: Permission denied",
            "Permission denied",
        ),
        ("bare_aborted", "Aborted", "Aborted"),
        (
            "shell_aborted",
            "run.sh: line 12: 4512 Aborted   python train.py",
            "4512 Aborted",
        ),
        (
            "shell_pid_eq_aborted",
            "bash: pid=4512 Aborted",
            "pid=4512 Aborted",
        ),
        (
            "shell_bracket_pid_aborted",
            "sh: [4512] Aborted",
            "[4512] Aborted",
        ),
        (
            "shell_oom_killed",
            "run.sh: line 4: 18492 Killed   python train.py",
            "18492 Killed",
        ),
        (
            "exited_with_signal_11",
            "worker rank 1 exited with signal 11",
            "exited with signal 11",
        ),
        (
            "terminated_with_signal_8",
            "child process terminated with signal 8",
            "terminated with signal 8",
        ),
    ];

    for (case_idx, (name, fatal_line, expected_needle)) in cases.iter().enumerate() {
        for has_fatal_flag in [false, true] {
            let exp_id = ExperimentId::new(format!(
                "exp_c20_v18d_{name}_{}",
                usize::from(has_fatal_flag)
            ))?;
            let mut lines: Vec<String> = (0..10u32)
                .map(|i| format!("INFO warmup_batch_{i} elapsed=0.{i}s"))
                .collect();
            lines.push((*fatal_line).to_owned());
            lines.extend(distinct_teardown_35_lines("INFO teardown"));
            let chunk = make_chunk_record(
                &exp_id,
                i64::try_from(case_idx + 1).unwrap_or(1),
                1,
                LogStream::Stdout,
                has_fatal_flag,
                format!("{}\n", lines.join("\n")),
            );
            let (selected, envelope_bytes) =
                assemble_summary_bounded_envelope(&exp_id, &[chunk], 12)?;
            assert!(envelope_bytes <= MAX_ENVELOPE_BYTES);
            let joined = selected.join("\n");
            assert!(
                joined.contains(expected_needle),
                "case {name} (has_fatal={has_fatal_flag}) missing '{expected_needle}' in summary:\n{joined}"
            );
        }
    }

    assert!(is_fatal_diagnostic_line("bash: pid=4512 Aborted"));
    assert!(is_fatal_diagnostic_line("sh: [4512] Aborted"));
    assert!(is_fatal_diagnostic_line("sh: (4512 Aborted"));
    assert!(is_fatal_diagnostic_line(
        "git@github.com: Permission denied (publickey,keyboard-interactive)."
    ));
    assert!(is_fatal_diagnostic_line(
        "git@github.com: Permission denied (publickey,gssapi-keyex,gssapi-with-mic)."
    ));
    assert!(!is_fatal_diagnostic_line("0 aborted tasks"));
    assert!(!is_fatal_diagnostic_line("0 killed workers"));
    assert!(!is_fatal_diagnostic_line("INFO: permission denied_count=0"));

    let fp_exp_id = ExperimentId::new("exp_c20_v18d_anti_fp")?;
    let mut fp_lines = vec![
        "user aborted cleanly".to_owned(),
        "operation aborted".to_owned(),
        "0 aborted tasks".to_owned(),
        "0 killed workers".to_owned(),
        "INFO: permission denied_count=0".to_owned(),
        "permission denied errors are caught".to_owned(),
        "process killed cleanly".to_owned(),
        "killed 0 workers".to_owned(),
        "received signal 110 during telemetry".to_owned(),
    ];
    fp_lines.extend(distinct_teardown_35_lines("INFO teardown"));
    let fp_chunk = make_chunk_record(
        &fp_exp_id,
        99,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", fp_lines.join("\n")),
    );
    let (fp_selected, fp_bytes) = assemble_summary_bounded_envelope(&fp_exp_id, &[fp_chunk], 12)?;
    assert!(fp_bytes <= MAX_ENVELOPE_BYTES);
    let fp_joined = fp_selected.join("\n");
    assert!(!fp_joined.contains("user aborted cleanly"));
    assert!(!fp_joined.contains("operation aborted"));
    assert!(!fp_joined.contains("0 aborted tasks"));
    assert!(!fp_joined.contains("0 killed workers"));
    assert!(!fp_joined.contains("permission denied_count=0"));
    assert!(!fp_joined.contains("permission denied errors are caught"));
    assert!(!fp_joined.contains("process killed cleanly"));
    assert!(!fp_joined.contains("killed 0 workers"));
    assert!(!fp_joined.contains("signal 110"));
    assert!(fp_joined.contains("subsystem_quartz"));

    Ok(())
}

#[test]
fn has_assertion_failed_and_shell_termination_scans_are_linear_on_repeated_tokens() {
    let repeated_assertion = "assertion ".repeat(4096);
    assert!(!has_assertion_failed(&repeated_assertion));
    assert!(has_assertion_failed(
        "python: indexing.cu:1289: assertion `srcindex < srcselectdimsize` failed."
    ));
    assert!(has_assertion_failed(
        "my_assertion assertion x > 0 failed: bad input"
    ));
    assert!(!has_assertion_failed(
        "info assertion 'x' failed_gracefully with fallback"
    ));
    assert!(!has_assertion_failed("info my_assertion failed."));

    let repeated_aborted = format!("INFO {}", "1 aborted ".repeat(2048));
    assert!(!is_fatal_diagnostic_line(&repeated_aborted));

    let repeated_killed = format!("INFO {}", "1 killed ".repeat(4096));
    assert!(!is_fatal_diagnostic_line(&repeated_killed));
}

#[test]
fn in_memory_store_search_logs_fts_sorts_by_seq_and_chunk_id_before_limit()
-> Result<(), Box<dyn Error>> {
    let store = InMemoryStore::new();
    store.ensure_workspace(&siftrun_core::WorkspaceRecord {
        workspace_id: WorkspaceId::new("lab_ws")?,
        root_path: ".".to_owned(),
        config_version: siftrun_core::CONFIG_SCHEMA_VERSION,
        created_at_ms: 1_700_000_930_000,
        updated_at_ms: 1_700_000_930_000,
    })?;
    let exp_id = ExperimentId::new("exp_c20_fts_order_parity")?;
    seed_experiment_for_summary_test(&store, &exp_id, "c20_fts_order_parity")?;

    let entries = [
        (LogStream::Stdout, 2u64, "C++ mismatch later seq=2 stdout\n"),
        (LogStream::Stderr, 0u64, "C++ mismatch early seq=0 stderr\n"),
        (LogStream::Stdout, 0u64, "C++ mismatch early seq=0 stdout\n"),
    ];
    for (idx, (stream, seq, text)) in entries.into_iter().enumerate() {
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_id.clone(),
            stream,
            seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text.to_owned(),
            artifact_ref: None,
            created_at_ms: 1_700_000_930_001 + i64::try_from(idx).unwrap_or(0),
        })?;
    }

    let empty = store.search_logs_fts(&exp_id, "C++", None, None, 0)?;
    assert!(empty.is_empty());

    let top_two = store.search_logs_fts(&exp_id, "C++", None, None, 2)?;
    assert_eq!(top_two.len(), 2);
    assert_eq!(top_two[0].seq, 0);
    assert_eq!(top_two[0].stream, LogStream::Stderr);
    assert_eq!(top_two[1].seq, 0);
    assert_eq!(top_two[1].stream, LogStream::Stdout);
    assert!(top_two[0].chunk_id < top_two[1].chunk_id);

    let all_three = store.search_logs_fts(&exp_id, "C++", None, None, 5)?;
    assert_eq!(all_three.len(), 3);
    assert_eq!(all_three[2].seq, 2);
    assert_eq!(all_three[2].stream, LogStream::Stdout);

    Ok(())
}

#[test]
fn parse_log_cursor_handles_legacy_composite_and_invalid_inputs() -> Result<(), Box<dyn Error>> {
    assert_eq!(parse_log_cursor("seq:0")?, ParsedLogCursor::AfterSeq(0));
    assert_eq!(parse_log_cursor("seq:42")?, ParsedLogCursor::AfterSeq(42));
    assert_eq!(
        parse_log_cursor("seq:0:0")?,
        ParsedLogCursor::AfterSeqChunk {
            seq: 0,
            chunk_id: 0
        }
    );
    assert_eq!(
        parse_log_cursor("seq:0:1")?,
        ParsedLogCursor::AfterSeqChunk {
            seq: 0,
            chunk_id: 1
        }
    );
    assert_eq!(
        parse_log_cursor("seq:1:2")?,
        ParsedLogCursor::AfterSeqChunk {
            seq: 1,
            chunk_id: 2
        }
    );
    assert_eq!(
        parse_log_cursor("seq:9223372036854775807")?,
        ParsedLogCursor::AfterSeq(9_223_372_036_854_775_807)
    );
    assert_eq!(
        parse_log_cursor("seq:9223372036854775807:0")?,
        ParsedLogCursor::AfterSeqChunk {
            seq: 9_223_372_036_854_775_807,
            chunk_id: 0
        }
    );

    assert_eq!(encode_chunk_cursor(0, 1, true), "seq:0:1");
    assert_eq!(encode_chunk_cursor(0, 1, false), "seq:0");
    assert_eq!(encode_chunk_cursor(7, 19, true), "seq:7:19");
    assert_eq!(encode_chunk_cursor(7, 19, false), "seq:7");

    for bad in [
        "seq:1:-1",
        "seq:1:2:3",
        "seq:",
        "seq:1:",
        "seq::1",
        "seq:-1",
        "seq:+1",
        "seq:1:+2",
        "seq:abc",
        "seq:1:abc",
        "seq:9223372036854775808",
        "seq:18446744073709551615",
        "seq:9223372036854775809:0",
        "bad",
        "",
    ] {
        let err = parse_log_cursor(bad);
        assert!(
            matches!(err, Err(CoreError::InvalidInput(_))),
            "expected InvalidInput for cursor '{bad}', got {err:?}"
        );
    }

    Ok(())
}

#[test]
fn dual_stream_shared_seq_cursor_walk_is_lossless_for_search_and_tail() -> Result<(), Box<dyn Error>>
{
    let temp = TempWorkspace::new("dual_stream_shared_seq_cursor")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9601)));
    let clock = Arc::new(FakeClock::new(1_700_000_960_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_dual_stream_shared_seq")?;
    seed_experiment_for_summary_test(&store, &exp_id, "dual_stream_shared_seq")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_dual_stream_shared_seq.raw.log")?;
    let seeded = [
        (LogStream::Stdout, 0u64, "SHARED_SEQ_TOKEN out_seq_0"),
        (LogStream::Stderr, 0u64, "SHARED_SEQ_TOKEN err_seq_0"),
        (LogStream::Stdout, 1u64, "SHARED_SEQ_TOKEN out_seq_1"),
        (LogStream::Stderr, 1u64, "SHARED_SEQ_TOKEN err_seq_1"),
        (LogStream::Stdout, 2u64, "SHARED_SEQ_TOKEN out_seq_2"),
    ];
    let mut chunk_ids = Vec::with_capacity(seeded.len());
    for (idx, (stream, seq, line)) in seeded.iter().enumerate() {
        let text = format!("{line}\n");
        let rec = store.append_log_chunk(&NewLogChunk {
            exp_id: exp_id.clone(),
            stream: *stream,
            seq: *seq,
            raw_bytes: text.len(),
            compacted_bytes: text.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: text,
            artifact_ref: Some(artifact_ref.clone()),
            created_at_ms: 1_700_000_960_001 + i64::try_from(idx)?,
        })?;
        chunk_ids.push(rec.chunk_id);
    }

    let expected_search: Vec<(u64, LogStream, String)> = seeded
        .iter()
        .map(|(stream, seq, line)| (*seq, *stream, (*line).to_owned()))
        .collect();
    let expected_tail: Vec<(u64, LogStream, String)> = seeded[2..]
        .iter()
        .map(|(stream, seq, line)| (*seq, *stream, (*line).to_owned()))
        .collect();

    for (limit, expected_cursors) in [
        (
            1u32,
            vec![
                Some(format!("seq:0:{}", chunk_ids[0])),
                Some("seq:0".to_owned()),
                Some(format!("seq:1:{}", chunk_ids[2])),
                Some("seq:1".to_owned()),
                None,
            ],
        ),
        (
            2u32,
            vec![Some("seq:0".to_owned()), Some("seq:1".to_owned()), None],
        ),
    ] {
        let mut cursor: Option<String> = None;
        let mut seen = Vec::new();
        let mut emitted_cursors = Vec::new();
        for page_idx in 0..10usize {
            let bounded = runtime.query_log_and_metrics_json(
                RequestId::new(format!("req_ds_search_l{limit}_p{page_idx}"))?,
                LogAndMetricsInput {
                    exp_id: exp_id.clone(),
                    mode: LogQueryMode::Search,
                    query: Some("SHARED_SEQ_TOKEN".to_owned()),
                    stream: None,
                    metric_names: None,
                    cursor: cursor.clone(),
                    limit: Some(limit),
                    compare_exp_ids: None,
                    external_runs: None,
                },
            );
            assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
            let parsed: ResponseEnvelope<LogAndMetricsData> =
                serde_json::from_str(bounded.as_str())?;
            assert_eq!(parsed.status, EnvelopeStatus::Ok);
            assert!(!parsed.truncated);
            let data = parsed.data.ok_or("missing dual-stream search page data")?;
            for line in data.log_lines {
                seen.push((line.seq, line.stream, line.text));
            }
            let next_cur = parsed.truncation_meta.and_then(|meta| meta.next_cursor);
            emitted_cursors.push(next_cur.clone());
            if next_cur.is_none() {
                break;
            }
            cursor = next_cur;
        }
        assert_eq!(seen, expected_search);
        assert_eq!(emitted_cursors, expected_cursors);
    }

    for (limit, expected_cursors) in [
        (
            1u32,
            vec![
                Some(format!("seq:1:{}", chunk_ids[2])),
                Some("seq:1".to_owned()),
                None,
            ],
        ),
        (2u32, vec![Some("seq:1".to_owned()), None]),
    ] {
        let mut cursor = Some("seq:0".to_owned());
        let mut seen = Vec::new();
        let mut emitted_cursors = Vec::new();
        for page_idx in 0..10usize {
            let bounded = runtime.query_log_and_metrics_json(
                RequestId::new(format!("req_ds_tail_l{limit}_p{page_idx}"))?,
                LogAndMetricsInput {
                    exp_id: exp_id.clone(),
                    mode: LogQueryMode::Tail,
                    query: None,
                    stream: None,
                    metric_names: None,
                    cursor: cursor.clone(),
                    limit: Some(limit),
                    compare_exp_ids: None,
                    external_runs: None,
                },
            );
            assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
            let parsed: ResponseEnvelope<LogAndMetricsData> =
                serde_json::from_str(bounded.as_str())?;
            assert_eq!(parsed.status, EnvelopeStatus::Ok);
            assert!(!parsed.truncated);
            let data = parsed.data.ok_or("missing dual-stream tail page data")?;
            for line in data.log_lines {
                seen.push((line.seq, line.stream, line.text));
            }
            let next_cur = parsed.truncation_meta.and_then(|meta| meta.next_cursor);
            emitted_cursors.push(next_cur.clone());
            if next_cur.is_none() {
                break;
            }
            cursor = next_cur;
        }
        assert_eq!(seen, expected_tail);
        assert_eq!(emitted_cursors, expected_cursors);
    }

    let multi_exp = ExperimentId::new("exp_dual_stream_multiline_shared")?;
    seed_experiment_for_summary_test(&store, &multi_exp, "dual_stream_multiline_shared")?;
    let c_out = store.append_log_chunk(&NewLogChunk {
        exp_id: multi_exp.clone(),
        stream: LogStream::Stdout,
        seq: 0,
        raw_bytes: 52,
        compacted_bytes: 52,
        raw_line_count: 2,
        compacted_line_count: 2,
        has_fatal_trace: false,
        content_text: "MULTI_SHARED out_a\nMULTI_SHARED out_b\n".to_owned(),
        artifact_ref: None,
        created_at_ms: 1_700_000_961_001,
    })?;
    let _c_err = store.append_log_chunk(&NewLogChunk {
        exp_id: multi_exp.clone(),
        stream: LogStream::Stderr,
        seq: 0,
        raw_bytes: 26,
        compacted_bytes: 26,
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: false,
        content_text: "MULTI_SHARED err_a\n".to_owned(),
        artifact_ref: None,
        created_at_ms: 1_700_000_961_002,
    })?;
    let page1_env = runtime.query_log_and_metrics(
        RequestId::new("req_ds_multi_p1")?,
        LogAndMetricsInput {
            exp_id: multi_exp.clone(),
            mode: LogQueryMode::Search,
            query: Some("MULTI_SHARED".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(2),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(page1_env.status, EnvelopeStatus::Ok);
    let page1_lines = page1_env.data.ok_or("missing multi p1 data")?.log_lines;
    assert_eq!(page1_lines.len(), 2);
    assert!(page1_lines.iter().all(|l| l.stream == LogStream::Stdout));
    let page1_cursor = page1_env
        .truncation_meta
        .and_then(|m| m.next_cursor)
        .ok_or("expected composite next_cursor when stdout filled limit at shared seq=0")?;
    assert_eq!(page1_cursor, format!("seq:0:{}", c_out.chunk_id));

    let page2_env = runtime.query_log_and_metrics(
        RequestId::new("req_ds_multi_p2")?,
        LogAndMetricsInput {
            exp_id: multi_exp,
            mode: LogQueryMode::Search,
            query: Some("MULTI_SHARED".to_owned()),
            stream: None,
            metric_names: None,
            cursor: Some(page1_cursor),
            limit: Some(2),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(page2_env.status, EnvelopeStatus::Ok);
    assert!(page2_env.truncation_meta.is_none());
    let page2_lines = page2_env.data.ok_or("missing multi p2 data")?.log_lines;
    assert_eq!(page2_lines.len(), 1);
    assert_eq!(page2_lines[0].stream, LogStream::Stderr);
    assert_eq!(page2_lines[0].seq, 0);
    assert_eq!(page2_lines[0].text, "MULTI_SHARED err_a");

    Ok(())
}

#[test]
fn dual_stream_4kb_overflow_preserves_composite_cursor_for_search_and_tail()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("dual_stream_4kb_overflow")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9602)));
    let clock = Arc::new(FakeClock::new(1_700_000_962_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_dual_4kb_overflow")?;
    seed_experiment_for_summary_test(&store, &exp_id, "dual_4kb_overflow")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_dual_4kb_overflow.raw.log")?;
    let mut expected_all = Vec::new();
    let pad = "P".repeat(240);
    for seq in 1..=10u64 {
        for (stream, label) in [(LogStream::Stdout, "out"), (LogStream::Stderr, "err")] {
            let line = format!("DUAL_4KB_TOKEN {label}_seq_{seq:02} {pad}");
            let text = format!("{line}\n");
            store.append_log_chunk(&NewLogChunk {
                exp_id: exp_id.clone(),
                stream,
                seq,
                raw_bytes: text.len(),
                compacted_bytes: text.len(),
                raw_line_count: 1,
                compacted_line_count: 1,
                has_fatal_trace: false,
                content_text: text,
                artifact_ref: Some(artifact_ref.clone()),
                created_at_ms: 1_700_000_962_000 + i64::try_from(expected_all.len())?,
            })?;
            expected_all.push((seq, stream, line));
        }
    }

    let mut search_cursor: Option<String> = None;
    let mut search_seen = Vec::new();
    let mut search_saw_overflow = false;
    let mut search_saw_composite = false;
    for page_idx in 0..10usize {
        let bounded = runtime.query_log_and_metrics_json(
            RequestId::new(format!("req_ds4kb_search_p{page_idx}"))?,
            LogAndMetricsInput {
                exp_id: exp_id.clone(),
                mode: LogQueryMode::Search,
                query: Some("DUAL_4KB_TOKEN".to_owned()),
                stream: None,
                metric_names: None,
                cursor: search_cursor.clone(),
                limit: Some(100),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
        let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(parsed.status, EnvelopeStatus::Ok);
        let data = parsed.data.ok_or("missing dual 4kb search data")?;
        for line in data.log_lines {
            search_seen.push((line.seq, line.stream, line.text));
        }
        if parsed.truncated {
            search_saw_overflow = true;
            let meta = parsed
                .truncation_meta
                .ok_or("missing truncation_meta on dual 4kb search overflow")?;
            assert!(meta.total_bytes > MAX_ENVELOPE_BYTES);
            assert!(meta.omitted_items > 0);
            assert_eq!(meta.artifact_ref, Some(artifact_ref.clone()));
            let next_cur = meta
                .next_cursor
                .ok_or("missing next_cursor on dual 4kb search overflow")?;
            if matches!(
                parse_log_cursor(&next_cur)?,
                ParsedLogCursor::AfterSeqChunk { .. }
            ) {
                search_saw_composite = true;
            }
            search_cursor = Some(next_cur);
        } else {
            assert!(parsed.truncation_meta.is_none());
            break;
        }
    }
    assert!(search_saw_overflow);
    assert!(search_saw_composite);
    assert_eq!(search_seen, expected_all);

    for (run_label, initial_cursor) in [
        ("tail_from_seq0", Some("seq:0".to_owned())),
        ("tail_from_none", None),
    ] {
        let mut tail_cursor = initial_cursor;
        let mut tail_seen = Vec::new();
        let mut tail_saw_overflow = false;
        let mut tail_saw_composite = false;
        for page_idx in 0..10usize {
            let bounded = runtime.query_log_and_metrics_json(
                RequestId::new(format!("req_ds4kb_{run_label}_p{page_idx}"))?,
                LogAndMetricsInput {
                    exp_id: exp_id.clone(),
                    mode: LogQueryMode::Tail,
                    query: None,
                    stream: None,
                    metric_names: None,
                    cursor: tail_cursor.clone(),
                    limit: Some(100),
                    compare_exp_ids: None,
                    external_runs: None,
                },
            );
            assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
            let parsed: ResponseEnvelope<LogAndMetricsData> =
                serde_json::from_str(bounded.as_str())?;
            assert_eq!(parsed.status, EnvelopeStatus::Ok);
            let data = parsed.data.ok_or("missing dual 4kb tail data")?;
            for line in data.log_lines {
                tail_seen.push((line.seq, line.stream, line.text));
            }
            if parsed.truncated {
                tail_saw_overflow = true;
                let meta = parsed
                    .truncation_meta
                    .ok_or("missing truncation_meta on dual 4kb tail overflow")?;
                assert!(meta.total_bytes > MAX_ENVELOPE_BYTES);
                assert!(meta.omitted_items > 0);
                assert_eq!(meta.artifact_ref, Some(artifact_ref.clone()));
                let next_cur = meta
                    .next_cursor
                    .ok_or("missing next_cursor on dual 4kb tail overflow")?;
                if matches!(
                    parse_log_cursor(&next_cur)?,
                    ParsedLogCursor::AfterSeqChunk { .. }
                ) {
                    tail_saw_composite = true;
                }
                tail_cursor = Some(next_cur);
            } else {
                assert!(parsed.truncation_meta.is_none());
                break;
            }
        }
        assert!(tail_saw_overflow);
        assert!(tail_saw_composite);
        assert_eq!(tail_seen, expected_all);
    }

    Ok(())
}

#[test]
fn multiline_chunk_4kb_overflow_preserves_shared_seq_composite_cursor() -> Result<(), Box<dyn Error>>
{
    let temp = TempWorkspace::new("multiline_4kb_shared_seq")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9603)));
    let clock = Arc::new(FakeClock::new(1_700_000_963_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_multiline_4kb_shared")?;
    seed_experiment_for_summary_test(&store, &exp_id, "multiline_4kb_shared")?;
    let artifact_ref = ArtifactRef::new(".siftrun/artifacts/exp_multiline_4kb_shared.raw.log")?;
    let line_pad = "M".repeat(220);
    let mut stdout_content = String::new();
    for idx in 0..20usize {
        stdout_content.push_str(&format!("SHARED_1B_TOKEN out_line_{idx:02} {line_pad}\n"));
    }
    let c_out = store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stdout,
        seq: 0,
        raw_bytes: stdout_content.len(),
        compacted_bytes: stdout_content.len(),
        raw_line_count: 20,
        compacted_line_count: 20,
        has_fatal_trace: false,
        content_text: stdout_content,
        artifact_ref: Some(artifact_ref.clone()),
        created_at_ms: 1_700_000_963_001,
    })?;
    let stderr_content = "SHARED_1B_TOKEN err_sibling_seq_0\n".to_owned();
    let _c_err = store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 0,
        raw_bytes: stderr_content.len(),
        compacted_bytes: stderr_content.len(),
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: false,
        content_text: stderr_content,
        artifact_ref: Some(artifact_ref.clone()),
        created_at_ms: 1_700_000_963_002,
    })?;

    for mode in [LogQueryMode::Search, LogQueryMode::Tail] {
        let query = if mode == LogQueryMode::Search {
            Some("SHARED_1B_TOKEN".to_owned())
        } else {
            None
        };
        let p1_json = runtime.query_log_and_metrics_json(
            RequestId::new(format!("req_1b_{mode:?}_p1"))?,
            LogAndMetricsInput {
                exp_id: exp_id.clone(),
                mode,
                query: query.clone(),
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(20),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(p1_json.len() <= MAX_ENVELOPE_BYTES);
        let p1: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(p1_json.as_str())?;
        assert_eq!(p1.status, EnvelopeStatus::Ok);
        assert!(p1.truncated);
        let p1_data = p1.data.ok_or("missing 1b page 1 data")?;
        assert!(!p1_data.log_lines.is_empty());
        assert!(p1_data.log_lines.len() < 20);
        assert!(
            p1_data
                .log_lines
                .iter()
                .all(|l| l.seq == 0 && l.stream == LogStream::Stdout)
        );
        let p1_meta = p1
            .truncation_meta
            .ok_or("missing truncation_meta on 1b page 1")?;
        assert!(p1_meta.total_bytes > MAX_ENVELOPE_BYTES);
        assert!(p1_meta.omitted_items > 0);
        assert_eq!(p1_meta.artifact_ref, Some(artifact_ref.clone()));
        let expected_cur = format!("seq:0:{}", c_out.chunk_id);
        assert_eq!(p1_meta.next_cursor.as_deref(), Some(expected_cur.as_str()));

        let p2_json = runtime.query_log_and_metrics_json(
            RequestId::new(format!("req_1b_{mode:?}_p2"))?,
            LogAndMetricsInput {
                exp_id: exp_id.clone(),
                mode,
                query,
                stream: None,
                metric_names: None,
                cursor: p1_meta.next_cursor,
                limit: Some(20),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(p2_json.len() <= MAX_ENVELOPE_BYTES);
        let p2: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(p2_json.as_str())?;
        assert_eq!(p2.status, EnvelopeStatus::Ok);
        assert!(!p2.truncated);
        assert!(p2.truncation_meta.is_none());
        let p2_data = p2.data.ok_or("missing 1b page 2 data")?;
        assert_eq!(p2_data.log_lines.len(), 1);
        assert_eq!(p2_data.log_lines[0].seq, 0);
        assert_eq!(p2_data.log_lines[0].stream, LogStream::Stderr);
        assert_eq!(
            p2_data.log_lines[0].text,
            "SHARED_1B_TOKEN err_sibling_seq_0"
        );
    }

    Ok(())
}

#[test]
fn summary_prioritizes_env_cli_nvcc_apt_pytest_conda_fatals_over_35_distinct_teardown_lines()
-> Result<(), Box<dyn Error>> {
    let cases: [(&str, &[&str], &[&str]); 7] = [
        (
            "python_cant_open_file",
            &[
                "python3: can't open file '/workspace/train.py': [Errno 2] No such file or directory",
            ],
            &[
                "python3: can't open file '/workspace/train.py': [Errno 2] No such file or directory",
            ],
        ),
        (
            "env_crlf_shebang_enoent",
            &["/usr/bin/env: 'python3\\r': No such file or directory"],
            &["/usr/bin/env: 'python3\\r': No such file or directory"],
        ),
        (
            "bash_script_enoent",
            &["bash: ./scripts/train.sh: No such file or directory"],
            &["bash: ./scripts/train.sh: No such file or directory"],
        ),
        (
            "nvcc_fatal_multi_space_colon",
            &["nvcc fatal   : Unsupported gpu architecture 'compute_90'"],
            &["nvcc fatal   : Unsupported gpu architecture 'compute_90'"],
        ),
        (
            "apt_unable_to_locate_package",
            &["E: Unable to locate package flash-attn-cuda"],
            &["E: Unable to locate package flash-attn-cuda"],
        ),
        (
            "pytest_error_collecting",
            &["ERROR collecting tests/test_model.py"],
            &["ERROR collecting tests/test_model.py"],
        ),
        (
            "conda_resolve_package_not_found",
            &["ResolvePackageNotFound:", "  - flash-attn==2.6.3"],
            &["ResolvePackageNotFound:", "  - flash-attn==2.6.3"],
        ),
    ];

    for (case_idx, (name, fatal_lines, expected_needles)) in cases.iter().enumerate() {
        for has_fatal_flag in [false, true] {
            let exp_id = ExperimentId::new(format!(
                "exp_c23_v21a_{name}_{}",
                usize::from(has_fatal_flag)
            ))?;
            let mut lines: Vec<String> = (0..10u32)
                .map(|i| format!("INFO warmup_batch_{i} elapsed=0.{i}s"))
                .collect();
            for &fl in *fatal_lines {
                lines.push(fl.to_owned());
            }
            lines.extend(distinct_teardown_35_lines("INFO teardown"));
            let chunk = make_chunk_record(
                &exp_id,
                i64::try_from(case_idx + 1).unwrap_or(1),
                1,
                LogStream::Stdout,
                has_fatal_flag,
                format!("{}\n", lines.join("\n")),
            );
            let (selected, envelope_bytes) =
                assemble_summary_bounded_envelope(&exp_id, &[chunk], 12)?;
            assert!(envelope_bytes <= MAX_ENVELOPE_BYTES);
            let joined = selected.join("\n");
            for &needle in *expected_needles {
                assert!(
                    joined.contains(needle),
                    "case {name} (has_fatal={has_fatal_flag}) missing '{needle}' in summary:\n{joined}"
                );
            }
        }
    }

    for stream in [LogStream::Stdout, LogStream::Stderr] {
        let cross_exp_id = ExperimentId::new(format!(
            "exp_c23_conda_cross_chunk_{}",
            if stream == LogStream::Stderr {
                "err"
            } else {
                "out"
            }
        ))?;
        let chunk_header = make_chunk_record(
            &cross_exp_id,
            1,
            1,
            stream,
            true,
            "INFO solving environment\nResolvePackageNotFound:\n".to_owned(),
        );
        let mut cont_lines = vec!["  - flash-attn==2.6.3".to_owned()];
        cont_lines.extend(distinct_teardown_35_lines("INFO teardown"));
        let chunk_cont = make_chunk_record(
            &cross_exp_id,
            2,
            2,
            stream,
            false,
            format!("{}\n", cont_lines.join("\n")),
        );
        let (cross_selected, cross_bytes) =
            assemble_summary_bounded_envelope(&cross_exp_id, &[chunk_header, chunk_cont], 12)?;
        assert!(cross_bytes <= MAX_ENVELOPE_BYTES);
        let cross_joined = cross_selected.join("\n");
        assert!(
            cross_joined.contains("ResolvePackageNotFound:"),
            "cross-chunk ({stream:?}) missing header:\n{cross_joined}"
        );
        assert!(
            cross_joined.contains("  - flash-attn==2.6.3"),
            "cross-chunk ({stream:?}) missing indented package line:\n{cross_joined}"
        );
    }

    assert!(is_fatal_diagnostic_line(
        "python: can't open file 'train.py'"
    ));
    assert!(is_fatal_diagnostic_line(
        "/usr/bin/env: 'python3\r': No such file or directory"
    ));
    assert!(is_fatal_diagnostic_line(
        "nvcc fatal\t: Unsupported gpu architecture 'compute_90'"
    ));
    assert!(is_fatal_diagnostic_line("nvcc fatal        : eight spaces"));
    assert!(is_fatal_diagnostic_line("app:fatal: immediate colon"));
    assert!(is_fatal_diagnostic_line("[fatal: bracketed colon]"));
    assert!(is_fatal_diagnostic_line(
        "E: Sub-process /usr/bin/dpkg returned an error code (1)"
    ));
    assert!(is_fatal_diagnostic_line(
        "[rank0] E: Unable to locate package libnccl-dev"
    ));
    assert!(is_fatal_diagnostic_line(
        "conda.exceptions.ResolvePackageNotFound:"
    ));

    let anti_fp_lines = [
        "E: 0.42",
        "E: 12",
        "E: X = 1.0",
        "E: X = 1.000000",
        "E: Val=0.420000",
        "e: Unable to locate package lowercase",
        "non-fatal: ok",
        "nonfatal: ok",
        "my_fatal: ok",
        "nvcc fatal         : nine spaces exceeds bound",
        "handled no such file or directory gracefully",
        "error collecting metrics from worker",
        "MyResolvePackageNotFound:",
    ];
    for fp in anti_fp_lines {
        assert!(
            !is_fatal_diagnostic_line(fp),
            "anti-FP line unexpectedly classified as fatal: '{fp}'"
        );
    }

    let fp_exp_id = ExperimentId::new("exp_c23_v21a_anti_fp")?;
    let mut fp_lines: Vec<String> = anti_fp_lines.iter().map(|s| (*s).to_owned()).collect();
    fp_lines.extend(distinct_teardown_35_lines("INFO teardown"));
    let fp_chunk = make_chunk_record(
        &fp_exp_id,
        99,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", fp_lines.join("\n")),
    );
    let (fp_selected, fp_bytes) = assemble_summary_bounded_envelope(&fp_exp_id, &[fp_chunk], 12)?;
    assert!(fp_bytes <= MAX_ENVELOPE_BYTES);
    let fp_joined = fp_selected.join("\n");
    for fp in anti_fp_lines {
        assert!(
            !fp_joined.contains(fp),
            "anti-FP line '{fp}' unexpectedly prioritized into summary:\n{fp_joined}"
        );
    }
    assert!(fp_joined.contains("subsystem_quartz"));

    Ok(())
}

#[test]
fn has_fatal_colon_header_is_linear_on_repeated_fatal_tokens() {
    let repeated_fatal = "fatal ".repeat(4096);
    assert!(!has_fatal_colon_header(&repeated_fatal));
    assert!(!is_fatal_diagnostic_line(&repeated_fatal));

    let repeated_spaced_fatal = "fatal   ".repeat(4096);
    assert!(!has_fatal_colon_header(&repeated_spaced_fatal));
    assert!(!is_fatal_diagnostic_line(&repeated_spaced_fatal));

    let trailing_match = format!("{repeated_fatal}nvcc fatal   : compute_90");
    assert!(has_fatal_colon_header(&trailing_match));
    assert!(is_fatal_diagnostic_line(&trailing_match));
}

#[test]
fn summary_does_not_promote_zero_killed_processes_to_fatal() -> Result<(), Box<dyn Error>> {
    let anti_fp_lines = [
        "0 killed processes, 0 aborted jobs",
        "0 killed process, 0 aborted jobs",
        "summary: 00 killed process",
        "count=0 killed process",
        "summary: 5 killed processes cleaned up",
        "unkilled process 18492 still running",
    ];
    for line in anti_fp_lines {
        assert!(
            !has_killed_process_diagnostic(&line.to_ascii_lowercase()),
            "anti-FP line unexpectedly matched has_killed_process_diagnostic: '{line}'"
        );
        assert!(
            !is_fatal_diagnostic_line(line),
            "anti-FP line unexpectedly classified as fatal: '{line}'"
        );
    }
    assert!(!has_killed_process_diagnostic(
        "5 killed processes cleaned up"
    ));

    let positive_lines = [
        "Out of memory: Killed process 18492 (python)",
        "[12345.678] Killed process 18492 (python3) total-vm:8192000kB",
        "[0.000] Killed process 42 (worker)",
        "00:00:00 Killed process 42 (worker)",
        "oom-killer: killed process: 42",
        "killed process(42) exceeded cgroup limit",
        "killed process, pid=42",
        "killed process.",
    ];
    for line in positive_lines {
        assert!(
            has_killed_process_diagnostic(&line.to_ascii_lowercase()),
            "positive killed-process line missed has_killed_process_diagnostic: '{line}'"
        );
        assert!(
            is_fatal_diagnostic_line(line),
            "positive killed-process line missed is_fatal_diagnostic_line: '{line}'"
        );
    }

    let exp_antifp = ExperimentId::new("exp_c24_v22a_zero_killed_processes")?;
    let mut antifp_log = vec!["0 killed processes, 0 aborted jobs".to_owned()];
    antifp_log.extend(
        distinct_teardown_35_lines("INFO completed_stage")
            .into_iter()
            .take(20),
    );
    let antifp_chunk = make_chunk_record(
        &exp_antifp,
        1,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", antifp_log.join("\n")),
    );
    let (antifp_selected, antifp_bytes) =
        assemble_summary_bounded_envelope(&exp_antifp, &[antifp_chunk], 12)?;
    assert!(antifp_bytes <= MAX_ENVELOPE_BYTES);
    assert!(
        !antifp_selected
            .iter()
            .any(|line| line.contains("0 killed processes")),
        "benign zero-killed-processes line jumped above trailing lines:\n{}",
        antifp_selected.join("\n")
    );
    assert!(
        antifp_selected
            .last()
            .is_some_and(|line| line.contains("subsystem_tango"))
    );

    let exp_oom = ExperimentId::new("exp_c24_v22a_oom_killed_process")?;
    let mut oom_log: Vec<String> = (0..10u32)
        .map(|i| format!("INFO warmup_step_{i} ok"))
        .collect();
    oom_log.push("Out of memory: Killed process 18492 (python)".to_owned());
    oom_log.extend(distinct_teardown_35_lines("INFO teardown"));
    let oom_chunk = make_chunk_record(
        &exp_oom,
        2,
        1,
        LogStream::Stdout,
        true,
        format!("{}\n", oom_log.join("\n")),
    );
    let (oom_selected, oom_bytes) = assemble_summary_bounded_envelope(&exp_oom, &[oom_chunk], 12)?;
    assert!(oom_bytes <= MAX_ENVELOPE_BYTES);
    assert!(
        oom_selected
            .iter()
            .any(|line| line.contains("Out of memory: Killed process 18492 (python)")),
        "real OOM killed process line was evicted:\n{}",
        oom_selected.join("\n")
    );

    let repeated_benign = "0 killed processes ".repeat(4096);
    assert!(!has_killed_process_diagnostic(&repeated_benign));
    Ok(())
}

#[test]
fn summary_prioritizes_latex_fatals_and_line_pointer_over_35_distinct_teardown_lines()
-> Result<(), Box<dyn Error>> {
    let cases: [(&str, &[&str], &[&str]); 6] = [
        (
            "undef_ctrl_seq",
            &[
                "! Undefined control sequence.",
                "<recently read> \\badmacro",
                "l.42 \\badmacro{x}",
                "              {y}",
            ],
            &["! Undefined control sequence.", "l.42 \\badmacro{x}"],
        ),
        (
            "emergency_stop",
            &["! Emergency stop.", "<*> main.tex"],
            &["! Emergency stop.", "<*> main.tex"],
        ),
        (
            "missing_dollar",
            &["! Missing $ inserted.", "l.108 x_1 + y_2"],
            &["! Missing $ inserted.", "l.108 x_1 + y_2"],
        ),
        (
            "extra_brace",
            &["! Extra }, or forgotten $.", "l.19 \\end{equation}"],
            &["! Extra }, or forgotten $.", "l.19 \\end{equation}"],
        ),
        (
            "latex_error_file",
            &[
                "! LaTeX Error: File `foo.sty' not found.",
                "l.12 \\usepackage{foo}",
            ],
            &[
                "! LaTeX Error: File `foo.sty' not found.",
                "l.12 \\usepackage{foo}",
            ],
        ),
        (
            "package_error",
            &[
                "! Package hyperref Error: Wrong driver option.",
                "l.7 \\RequirePackage{hyperref}",
            ],
            &[
                "! Package hyperref Error: Wrong driver option.",
                "l.7 \\RequirePackage{hyperref}",
            ],
        ),
    ];

    for (idx, (name, fatal_lines, expected_needles)) in cases.iter().enumerate() {
        for has_fatal_flag in [false, true] {
            let exp_id = ExperimentId::new(format!(
                "exp_c24_v22b_{name}_{}",
                usize::from(has_fatal_flag)
            ))?;
            let mut lines: Vec<String> = (0..10u32)
                .map(|i| format!("INFO latex_pass_{i} ok"))
                .collect();
            for &fl in *fatal_lines {
                lines.push(fl.to_owned());
            }
            lines.extend(distinct_teardown_35_lines("INFO teardown"));
            let chunk = make_chunk_record(
                &exp_id,
                i64::try_from(idx + 1).unwrap_or(1),
                1,
                LogStream::Stdout,
                has_fatal_flag,
                format!("{}\n", lines.join("\n")),
            );
            let (selected, envelope_bytes) =
                assemble_summary_bounded_envelope(&exp_id, &[chunk], 12)?;
            assert!(envelope_bytes <= MAX_ENVELOPE_BYTES);
            let joined = selected.join("\n");
            for &needle in *expected_needles {
                assert!(
                    joined.contains(needle),
                    "LaTeX case {name} (has_fatal={has_fatal_flag}) missing '{needle}':\n{joined}"
                );
            }
        }
    }

    for stream in [LogStream::Stdout, LogStream::Stderr] {
        let cross_exp_id = ExperimentId::new(format!(
            "exp_c24_latex_cross_chunk_{}",
            if stream == LogStream::Stderr {
                "err"
            } else {
                "out"
            }
        ))?;
        let chunk_header = make_chunk_record(
            &cross_exp_id,
            1,
            1,
            stream,
            true,
            "INFO compiling paper.tex\n! Undefined control sequence.\n".to_owned(),
        );
        let mut cont_lines = vec!["l.42 \\badmacro{x}".to_owned()];
        cont_lines.extend(distinct_teardown_35_lines("INFO teardown"));
        let chunk_cont = make_chunk_record(
            &cross_exp_id,
            2,
            2,
            stream,
            false,
            format!("{}\n", cont_lines.join("\n")),
        );
        let (cross_selected, cross_bytes) =
            assemble_summary_bounded_envelope(&cross_exp_id, &[chunk_header, chunk_cont], 12)?;
        assert!(cross_bytes <= MAX_ENVELOPE_BYTES);
        let cross_joined = cross_selected.join("\n");
        assert!(
            cross_joined.contains("! Undefined control sequence."),
            "cross-chunk ({stream:?}) missing LaTeX header:\n{cross_joined}"
        );
        assert!(
            cross_joined.contains("l.42 \\badmacro{x}"),
            "cross-chunk ({stream:?}) missing TeX line pointer:\n{cross_joined}"
        );
    }

    let more_positive_latex = [
        "! Misplaced alignment tab character &.",
        "! Runaway argument?",
        "! File ended while scanning use of \\textbf.",
        "! Too many }'s.",
    ];
    for line in more_positive_latex {
        assert!(
            is_fatal_diagnostic_line(line),
            "LaTeX fatal line missed: '{line}'"
        );
    }

    let anti_fp_lines = [
        "! ready to train",
        "! checkpoint saved successfully",
        "done!",
        "l.42 \\badmacro{x}",
    ];
    for fp in anti_fp_lines {
        assert!(
            !is_fatal_diagnostic_line(fp),
            "anti-FP line unexpectedly classified as fatal: '{fp}'"
        );
    }

    let bound_exp_id = ExperimentId::new("exp_c24_latex_cont_bound")?;
    let mut bound_lines = vec![
        "! Undefined control sequence.".to_owned(),
        "<argument> \\foo".to_owned(),
        "  indented context 1".to_owned(),
        "  indented context 2".to_owned(),
        "l.42 \\badmacro{x}".to_owned(),
        "  indented_line_5_exceeds_bound".to_owned(),
    ];
    bound_lines.extend(distinct_teardown_35_lines("INFO teardown"));
    let bound_chunk = make_chunk_record(
        &bound_exp_id,
        10,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", bound_lines.join("\n")),
    );
    let (bound_selected, bound_bytes) =
        assemble_summary_bounded_envelope(&bound_exp_id, &[bound_chunk], 8)?;
    assert!(bound_bytes <= MAX_ENVELOPE_BYTES);
    let bound_joined = bound_selected.join("\n");
    assert!(bound_joined.contains("! Undefined control sequence."));
    assert!(bound_joined.contains("l.42 \\badmacro{x}"));
    assert!(!bound_joined.contains("indented_line_5_exceeds_bound"));

    Ok(())
}

#[test]
fn summary_task_prefix_word_boundary_rejects_multitask_and_subtask_prose()
-> Result<(), Box<dyn Error>> {
    let anti_fp_lines = [
        "INFO multitask eval: 42 aborted trials skipped, acc=0.88",
        "INFO subtask runner: 3 killed workers cleaned up",
        "INFO rapid eval: 42 aborted trials skipped",
        "INFO stupid runner: 3 killed workers cleaned up",
        "INFO pidfile check: 3 killed workers cleaned up",
        "INFO baseline runner: 3 killed workers cleaned up",
        "INFO crash: 3 killed workers cleaned up",
        "INFO multitask: 42 aborted trials skipped",
        "INFO 评测 multitask 任务: 42 aborted trials skipped",
    ];
    for line in anti_fp_lines {
        assert!(
            !is_fatal_diagnostic_line(line),
            "anti-FP task/pid/shell prefix line unexpectedly classified as fatal: '{line}'"
        );
    }

    let exp_antifp = ExperimentId::new("exp_c25_v23d1_task_prefix_antifp")?;
    let mut antifp_log = vec![
        "INFO multitask eval: 42 aborted trials skipped, acc=0.88".to_owned(),
        "INFO subtask runner: 3 killed workers cleaned up".to_owned(),
    ];
    antifp_log.extend(
        distinct_teardown_35_lines("INFO completed_stage")
            .into_iter()
            .take(20),
    );
    let antifp_chunk = make_chunk_record(
        &exp_antifp,
        1,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", antifp_log.join("\n")),
    );
    let (antifp_selected, antifp_bytes) =
        assemble_summary_bounded_envelope(&exp_antifp, &[antifp_chunk], 12)?;
    assert!(antifp_bytes <= MAX_ENVELOPE_BYTES);
    let antifp_joined = antifp_selected.join("\n");
    assert!(
        !antifp_joined.contains("INFO multitask eval:"),
        "multitask prose jumped above trailing lines:\n{antifp_joined}"
    );
    assert!(
        !antifp_joined.contains("INFO subtask runner:"),
        "subtask prose jumped above trailing lines:\n{antifp_joined}"
    );
    assert!(
        antifp_selected
            .last()
            .is_some_and(|line| line.contains("subsystem_tango"))
    );

    let positive_cases: [(&str, &str); 7] = [
        ("slurmstepd_task_killed", "slurmstepd: task 12345 killed"),
        ("task_colon_aborted", "task: 12345 aborted"),
        ("task_colon_tight_aborted", "task:12345 aborted"),
        ("bash_line_killed", "bash: line 12: 8812 Killed"),
        ("pid_eq_killed", "worker pid=8812 killed"),
        ("pid_bracket_aborted", "worker pid[8812] aborted"),
        (
            "multitask_then_real_task_killed",
            "INFO multitask runner: task 12345 killed",
        ),
    ];
    for (idx, (name, fatal_line)) in positive_cases.iter().enumerate() {
        assert!(
            is_fatal_diagnostic_line(fatal_line),
            "positive shell/task fatal line missed: '{fatal_line}'"
        );
        for has_fatal_flag in [false, true] {
            let exp_id = ExperimentId::new(format!(
                "exp_c25_v23d1_{name}_{}",
                usize::from(has_fatal_flag)
            ))?;
            let mut lines: Vec<String> = (0..10u32)
                .map(|i| format!("INFO warmup_step_{i} ok"))
                .collect();
            lines.push((*fatal_line).to_owned());
            lines.extend(distinct_teardown_35_lines("INFO teardown"));
            let chunk = make_chunk_record(
                &exp_id,
                i64::try_from(idx + 1).unwrap_or(1),
                1,
                LogStream::Stdout,
                has_fatal_flag,
                format!("{}\n", lines.join("\n")),
            );
            let (selected, envelope_bytes) =
                assemble_summary_bounded_envelope(&exp_id, &[chunk], 12)?;
            assert!(envelope_bytes <= MAX_ENVELOPE_BYTES);
            let joined = selected.join("\n");
            assert!(
                joined.contains(fatal_line),
                "positive case {name} (has_fatal={has_fatal_flag}) evicted from summary:\n{joined}"
            );
        }
    }

    let repeated_aborted = format!("{}{}", "multitask ".repeat(4096), "1 aborted ".repeat(128));
    assert!(!is_fatal_diagnostic_line(&repeated_aborted));

    let repeated_killed = format!("{}{}", "subtask ".repeat(4096), "1 killed ".repeat(128));
    assert!(!is_fatal_diagnostic_line(&repeated_killed));

    let repeated_then_real = format!("{}task 12345 killed", "multitask ".repeat(4096));
    assert!(is_fatal_diagnostic_line(&repeated_then_real));

    Ok(())
}

#[test]
fn summary_prioritizes_cycle25_polyglot_and_infra_fatals_over_35_teardown_lines()
-> Result<(), Box<dyn Error>> {
    let cases: [(&str, &[&str], &[&str]); 12] = [
        (
            "torchrun_elastic_local_rank",
            &[
                "E1231 07:10:05.412000 12345 api.py:869] failed (exitcode: 1) local_rank: 0 (pid: 4821) of binary: /usr/bin/python3",
            ],
            &["failed (exitcode: 1) local_rank: 0"],
        ),
        (
            "torchrun_elastic_path",
            &[
                "W1231 07:10:05.412000 12345 torch/distributed/elastic/multiprocessing/api.py:869] failed (exitcode: -9) of binary: /opt/conda/bin/python",
            ],
            &["torch/distributed/elastic/multiprocessing/api.py:869] failed (exitcode: -9)"],
        ),
        (
            "rust_cargo_test_item_failed",
            &["test training::tests::test_step ... FAILED"],
            &["test training::tests::test_step ... FAILED"],
        ),
        (
            "rust_cargo_test_result_failed",
            &[
                "test result: FAILED. 3 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.12s",
            ],
            &["test result: FAILED. 3 passed; 1 failed"],
        ),
        (
            "go_test_fail",
            &["--- FAIL: TestTrain (0.42s)"],
            &["--- FAIL: TestTrain (0.42s)"],
        ),
        (
            "r_error_in",
            &["Error in lm(y ~ x): object 'y' not found"],
            &["Error in lm(y ~ x): object 'y' not found"],
        ),
        (
            "r_execution_halted",
            &["Execution halted"],
            &["Execution halted"],
        ),
        (
            "docker_daemon_error",
            &[
                "docker: Error response from daemon: pull access denied for myorg/private-img, repository does not exist.",
            ],
            &["Error response from daemon: pull access denied"],
        ),
        (
            "oci_runtime_create_failed",
            &[
                "OCI runtime create failed: container_linux.go:380: starting container process caused: exec: \"python\": executable file not found in $PATH: unknown",
            ],
            &["OCI runtime create failed: container_linux.go:380"],
        ),
        (
            "nvml_driver_mismatch",
            &["Failed to initialize NVML: Driver/library version mismatch"],
            &["Failed to initialize NVML: Driver/library version mismatch"],
        ),
        (
            "bibtex_missing_database",
            &[
                "I couldn't open database file refs.bib",
                "I couldn't open file name `paper.aux'",
            ],
            &[
                "I couldn't open database file refs.bib",
                "I couldn't open file name `paper.aux'",
            ],
        ),
        (
            "latexmk_errors",
            &["Latexmk: Errors, so I did not complete making targets"],
            &["Latexmk: Errors, so I did not complete making targets"],
        ),
    ];

    for (idx, (name, fatal_lines, expected_needles)) in cases.iter().enumerate() {
        for &fl in *fatal_lines {
            assert!(
                is_fatal_diagnostic_line(fl),
                "Cycle 25 fatal case {name} missed is_fatal_diagnostic_line: '{fl}'"
            );
        }
        for has_fatal_flag in [false, true] {
            let exp_id = ExperimentId::new(format!(
                "exp_c25_v23c_{name}_{}",
                usize::from(has_fatal_flag)
            ))?;
            let mut lines: Vec<String> = (0..10u32)
                .map(|i| format!("INFO warmup_batch_{i} elapsed=0.{i}s"))
                .collect();
            for &fl in *fatal_lines {
                lines.push(fl.to_owned());
            }
            lines.extend(distinct_teardown_35_lines("INFO teardown"));
            let chunk = make_chunk_record(
                &exp_id,
                i64::try_from(idx + 1).unwrap_or(1),
                1,
                LogStream::Stdout,
                has_fatal_flag,
                format!("{}\n", lines.join("\n")),
            );
            let (selected, envelope_bytes) =
                assemble_summary_bounded_envelope(&exp_id, &[chunk], 12)?;
            assert!(envelope_bytes <= MAX_ENVELOPE_BYTES);
            let joined = selected.join("\n");
            for &needle in *expected_needles {
                assert!(
                    joined.contains(needle),
                    "Cycle 25 case {name} (has_fatal={has_fatal_flag}) missing '{needle}' in summary:\n{joined}"
                );
            }
        }
    }

    let anti_fp_lines = [
        "test result: ok.",
        "test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
        "test foo ... ok",
        "0 failed",
        "INFO multitask eval: 42 aborted trials skipped, acc=0.88",
        "INFO subtask runner: 3 killed workers cleaned up",
        "Error in progress without colon",
        "INFO Execution halted cleanly",
        "failed (exitcode: 1) standalone without elastic marker",
    ];
    for fp in anti_fp_lines {
        assert!(
            !is_fatal_diagnostic_line(fp),
            "Cycle 25 anti-FP line unexpectedly classified as fatal: '{fp}'"
        );
    }

    let fp_exp_id = ExperimentId::new("exp_c25_v23c_antifp")?;
    let mut fp_lines: Vec<String> = anti_fp_lines.iter().map(|s| (*s).to_owned()).collect();
    fp_lines.extend(distinct_teardown_35_lines("INFO teardown"));
    let fp_chunk = make_chunk_record(
        &fp_exp_id,
        99,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", fp_lines.join("\n")),
    );
    let (fp_selected, fp_bytes) = assemble_summary_bounded_envelope(&fp_exp_id, &[fp_chunk], 12)?;
    assert!(fp_bytes <= MAX_ENVELOPE_BYTES);
    let fp_joined = fp_selected.join("\n");
    for fp in anti_fp_lines {
        assert!(
            !fp_joined.contains(fp),
            "Cycle 25 anti-FP line '{fp}' unexpectedly prioritized into summary:\n{fp_joined}"
        );
    }
    assert!(fp_joined.contains("subsystem_quartz"));

    Ok(())
}

#[test]
fn summary_prioritizes_cycle26_glibc_uv_pip_fatals_over_35_teardown_lines()
-> Result<(), Box<dyn Error>> {
    let cases: [(&str, &str, &str); 10] = [
        (
            "glibc_double_free",
            "double free or corruption (out)",
            "double free or corruption (out)",
        ),
        (
            "glibc_malloc_corrupted",
            "malloc(): corrupted top size",
            "malloc(): corrupted top size",
        ),
        (
            "glibc_free_invalid_ptr",
            "free(): invalid pointer",
            "free(): invalid pointer",
        ),
        (
            "glibc_munmap_chunk",
            "munmap_chunk(): invalid pointer",
            "munmap_chunk(): invalid pointer",
        ),
        (
            "glibc_corrupted_prev_size",
            "corrupted size vs. prev_size",
            "corrupted size vs. prev_size",
        ),
        (
            "cpp_pure_virtual",
            "pure virtual method called",
            "pure virtual method called",
        ),
        (
            "uv_ascii_no_solution",
            "x No solution found when resolving dependencies:",
            "No solution found when resolving dependencies:",
        ),
        (
            "uv_unicode_no_solution",
            "\u{00d7} No solution found when resolving dependencies:",
            "No solution found when resolving dependencies:",
        ),
        (
            "pip_error_no_matching_dist",
            "ERROR: No matching distribution found for flash-attn==9.9.9",
            "No matching distribution found for flash-attn==9.9.9",
        ),
        (
            "pip_bare_no_matching_dist",
            "No matching distribution found for flash-attn==9.9.9",
            "No matching distribution found for flash-attn==9.9.9",
        ),
    ];

    for (idx, (name, fatal_line, expected_needle)) in cases.iter().enumerate() {
        assert!(
            is_fatal_diagnostic_line(fatal_line),
            "Cycle 26 fatal case {name} missed is_fatal_diagnostic_line: '{fatal_line}'"
        );
        for has_fatal_flag in [false, true] {
            let exp_id = ExperimentId::new(format!(
                "exp_c26_v24d_{name}_{}",
                usize::from(has_fatal_flag)
            ))?;
            let mut lines: Vec<String> = (0..10u32)
                .map(|i| format!("INFO warmup_batch_{i} elapsed=0.{i}s"))
                .collect();
            lines.push((*fatal_line).to_owned());
            lines.extend(distinct_teardown_35_lines("INFO teardown"));
            let chunk = make_chunk_record(
                &exp_id,
                i64::try_from(idx + 1).unwrap_or(1),
                1,
                LogStream::Stdout,
                has_fatal_flag,
                format!("{}\n", lines.join("\n")),
            );
            let (selected, envelope_bytes) =
                assemble_summary_bounded_envelope(&exp_id, &[chunk], 12)?;
            assert!(envelope_bytes <= MAX_ENVELOPE_BYTES);
            let joined = selected.join("\n");
            assert!(
                joined.contains(expected_needle),
                "Cycle 26 case {name} (has_fatal={has_fatal_flag}) missing '{expected_needle}' in summary:\n{joined}"
            );
        }
    }

    let anti_fp_lines = [
        "0 distributions",
        "free memory: 24 GB",
        "solution found",
        "malloc stats ok",
    ];
    for fp in anti_fp_lines {
        assert!(
            !is_fatal_diagnostic_line(fp),
            "Cycle 26 anti-FP line unexpectedly classified as fatal: '{fp}'"
        );
    }

    let fp_exp_id = ExperimentId::new("exp_c26_v24d_antifp")?;
    let mut fp_lines: Vec<String> = anti_fp_lines.iter().map(|s| (*s).to_owned()).collect();
    fp_lines.extend(distinct_teardown_35_lines("INFO teardown"));
    let fp_chunk = make_chunk_record(
        &fp_exp_id,
        99,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", fp_lines.join("\n")),
    );
    let (fp_selected, fp_bytes) = assemble_summary_bounded_envelope(&fp_exp_id, &[fp_chunk], 12)?;
    assert!(fp_bytes <= MAX_ENVELOPE_BYTES);
    let fp_joined = fp_selected.join("\n");
    for fp in anti_fp_lines {
        assert!(
            !fp_joined.contains(fp),
            "Cycle 26 anti-FP line '{fp}' unexpectedly prioritized into summary:\n{fp_joined}"
        );
    }
    assert!(fp_joined.contains("subsystem_quartz"));

    Ok(())
}

#[test]
fn inmemory_store_search_quoted_phrase_skips_hyphenated_decoys_under_limit()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("c26_quoted_phrase_parity")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(726)));
    let clock = Arc::new(FakeClock::new(1_700_000_960_000));
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        clock,
        config,
    )?;

    let exp_id = ExperimentId::new("exp_c26_v24a_phrase_parity")?;
    seed_experiment_for_summary_test(&store, &exp_id, "c26_v24a_phrase_parity")?;

    for idx in 0..6u64 {
        let decoy = format!("INFO chunk_{idx} out-of-memory guard enabled on device {idx}\n");
        store.append_log_chunk(&NewLogChunk {
            exp_id: exp_id.clone(),
            stream: LogStream::Stdout,
            seq: idx + 1,
            raw_bytes: decoy.len(),
            compacted_bytes: decoy.len(),
            raw_line_count: 1,
            compacted_line_count: 1,
            has_fatal_trace: false,
            content_text: decoy,
            artifact_ref: None,
            created_at_ms: 1_700_000_960_001 + i64::try_from(idx).unwrap_or(0),
        })?;
    }

    let real_chunk = "FATAL real out of memory event REAL_PHRASE_SENTINEL\n";
    store.append_log_chunk(&NewLogChunk {
        exp_id: exp_id.clone(),
        stream: LogStream::Stderr,
        seq: 7,
        raw_bytes: real_chunk.len(),
        compacted_bytes: real_chunk.len(),
        raw_line_count: 1,
        compacted_line_count: 1,
        has_fatal_trace: true,
        content_text: real_chunk.to_owned(),
        artifact_ref: None,
        created_at_ms: 1_700_000_960_010,
    })?;

    let empty = store.search_logs_fts(&exp_id, "\"out of memory\"", None, None, 0)?;
    assert!(empty.is_empty());

    let store_hits = store.search_logs_fts(&exp_id, "\"out of memory\"", None, None, 3)?;
    assert_eq!(store_hits.len(), 1);
    assert_eq!(store_hits[0].seq, 7);
    assert!(store_hits[0].content_text.contains("REAL_PHRASE_SENTINEL"));
    assert!(
        store_hits
            .iter()
            .all(|chunk| !chunk.content_text.contains("out-of-memory"))
    );

    let search_env = runtime.query_log_and_metrics(
        RequestId::new("req_c26_v24a_phrase")?,
        LogAndMetricsInput {
            exp_id,
            mode: LogQueryMode::Search,
            query: Some("\"out of memory\"".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(3),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(search_env.status, EnvelopeStatus::Ok);
    let data = search_env.data.as_ref().ok_or("missing search data")?;
    assert_eq!(data.log_lines.len(), 1);
    assert_eq!(data.log_lines[0].seq, 7);
    assert!(data.log_lines[0].text.contains("REAL_PHRASE_SENTINEL"));
    assert!(
        data.log_lines
            .iter()
            .all(|line| !line.text.contains("out-of-memory"))
    );
    assert!(search_env.into_bounded_json().len() <= MAX_ENVELOPE_BYTES);

    Ok(())
}

#[test]
fn summary_closes_slurmstepd_preemption_splitbrain_and_preserves_slurm_fatals()
-> Result<(), Box<dyn Error>> {
    let cases: [(&str, &str, &str); 9] = [
        (
            "slurmstepd_error_preemption",
            "slurmstepd: error: *** JOB 482910 ON gpu-04 CANCELLED AT 2026-12-31T16:50:00 DUE TO PREEMPTION ***",
            "DUE TO PREEMPTION",
        ),
        (
            "slurmstepd_bare_cancelled_preemption",
            "slurmstepd: *** JOB 482910 ON gpu-04 CANCELLED DUE TO PREEMPTION ***",
            "CANCELLED DUE TO PREEMPTION",
        ),
        (
            "slurmstepd_host_suffix_preemption",
            "slurmstepd-gpu04: notice: job 482910 stopped for preemption",
            "slurmstepd-gpu04: notice: job 482910 stopped for preemption",
        ),
        (
            "slurmstepd_exceeded_memory",
            "slurmstepd: Job 482910 exceeded job memory limit at some point",
            "exceeded job memory limit",
        ),
        (
            "slurmstepd_time_limit",
            "slurmstepd: *** JOB 482910 HIT TIME LIMIT ON gpu-04 ***",
            "HIT TIME LIMIT",
        ),
        (
            "slurmstepd_oom_event",
            "slurmstepd: Detected 1 OOM event in step 482910.0",
            "Detected 1 OOM event",
        ),
        (
            "slurmstepd_cancelled_job",
            "slurmstepd: *** JOB 482910 ON gpu-04 CANCELLED ***",
            "JOB 482910 ON gpu-04 CANCELLED",
        ),
        (
            "slurmstepd_task_killed",
            "slurmstepd: task 0 on gpu-04 killed by cgroup",
            "task 0 on gpu-04 killed by cgroup",
        ),
        (
            "slurmstepd_node_failure",
            "slurmstepd: step 482910.0 exited on node failure",
            "exited on node failure",
        ),
    ];

    for (idx, (name, fatal_line, expected_needle)) in cases.iter().enumerate() {
        assert!(
            is_fatal_diagnostic_line(fatal_line),
            "slurmstepd fatal case {name} missed is_fatal_diagnostic_line: '{fatal_line}'"
        );
        for stream in [LogStream::Stdout, LogStream::Stderr] {
            for has_fatal_flag in [false, true] {
                let exp_id = ExperimentId::new(format!(
                    "exp_c28_slurm_{name}_{}_{}",
                    if stream == LogStream::Stderr {
                        "err"
                    } else {
                        "out"
                    },
                    usize::from(has_fatal_flag)
                ))?;
                let mut lines: Vec<String> = (0..10u32)
                    .map(|i| format!("INFO warmup_step_{i} ok"))
                    .collect();
                lines.push((*fatal_line).to_owned());
                lines.extend(distinct_teardown_35_lines("INFO teardown"));
                let chunk = make_chunk_record(
                    &exp_id,
                    i64::try_from(idx + 1).unwrap_or(1),
                    1,
                    stream,
                    has_fatal_flag,
                    format!("{}\n", lines.join("\n")),
                );
                let (selected, envelope_bytes) =
                    assemble_summary_bounded_envelope(&exp_id, &[chunk], 12)?;
                assert!(envelope_bytes <= MAX_ENVELOPE_BYTES);
                let joined = selected.join("\n");
                assert!(
                    joined.contains(expected_needle),
                    "slurmstepd case {name} ({stream:?}, has_fatal={has_fatal_flag}) evicted from summary:\n{joined}"
                );
            }
        }
    }

    let benign_slurm_lines = [
        "slurmstepd: info: job step 12345.0 started on gpu-04",
        "slurmstepd: debug: task 0 launched pid 9921 on gpu-04",
        "slurmstepd: info: job 12345 completed cleanly",
    ];
    for benign in benign_slurm_lines {
        assert!(
            !is_fatal_diagnostic_line(benign),
            "benign slurmstepd line unexpectedly classified fatal: '{benign}'"
        );
    }

    Ok(())
}

#[test]
fn summary_prioritizes_cycle28_infra_fatals_and_rejects_anti_fp() -> Result<(), Box<dyn Error>> {
    let cases: [(&str, &str, &str); 9] = [
        (
            "slurm_due_to_preemption",
            "*** JOB 918273 ON gpu-node-02 STOPPED DUE TO PREEMPTION ***",
            "DUE TO PREEMPTION",
        ),
        (
            "slurm_due_to_node_failure",
            "*** JOB 918273 ON gpu-node-02 TERMINATED DUE TO NODE FAILURE ***",
            "DUE TO NODE FAILURE",
        ),
        (
            "onnxruntime_cpp_error",
            "2026-12-31 16:50:01.123456 [E:onnxruntime:Default, provider_bridge_ort.cc:1548] CUDA provider load status 1",
            "[E:onnxruntime:Default",
        ),
        (
            "onnxruntime_lowercase_ci",
            "[e:onnxruntime:, sequential_executor.cc:514] Non-zero status code returned",
            "[e:onnxruntime:, sequential_executor.cc:514]",
        ),
        (
            "npm_err_code_e404",
            "npm ERR! code E404",
            "npm ERR! code E404",
        ),
        (
            "npm_error_code_eresolve",
            "npm error code ERESOLVE",
            "npm error code ERESOLVE",
        ),
        (
            "npm_error_colon_and_bare",
            "npm error: missing script build",
            "npm error: missing script build",
        ),
        (
            "dns_temporary_failure",
            "socket.gaierror: [Errno -3] Temporary failure in name resolution",
            "Temporary failure in name resolution",
        ),
        (
            "read_only_file_system",
            "touch: cannot touch '/checkpoints/model.pt': Read-only file system",
            "Read-only file system",
        ),
    ];

    assert!(is_fatal_diagnostic_line("npm error"));
    assert!(is_fatal_diagnostic_line(
        "npm error! peer dependency conflict"
    ));
    assert!(is_fatal_diagnostic_line("NPM ERROR code ENOENT"));
    assert!(is_fatal_diagnostic_line("[rank0]: npm ERR! code E404"));

    for (idx, (name, fatal_line, expected_needle)) in cases.iter().enumerate() {
        assert!(
            is_fatal_diagnostic_line(fatal_line),
            "Cycle 28 fatal case {name} missed is_fatal_diagnostic_line: '{fatal_line}'"
        );
        for has_fatal_flag in [false, true] {
            let exp_id = ExperimentId::new(format!(
                "exp_c28_v26c_{name}_{}",
                usize::from(has_fatal_flag)
            ))?;
            let mut lines: Vec<String> = (0..10u32)
                .map(|i| format!("INFO warmup_batch_{i} elapsed=0.{i}s"))
                .collect();
            lines.push((*fatal_line).to_owned());
            lines.extend(distinct_teardown_35_lines("INFO teardown"));
            let chunk = make_chunk_record(
                &exp_id,
                i64::try_from(idx + 1).unwrap_or(1),
                1,
                LogStream::Stdout,
                has_fatal_flag,
                format!("{}\n", lines.join("\n")),
            );
            let (selected, envelope_bytes) =
                assemble_summary_bounded_envelope(&exp_id, &[chunk], 12)?;
            assert!(envelope_bytes <= MAX_ENVELOPE_BYTES);
            let joined = selected.join("\n");
            assert!(
                joined.contains(expected_needle),
                "Cycle 28 case {name} (has_fatal={has_fatal_flag}) missing '{expected_needle}' in summary:\n{joined}"
            );
        }
    }

    let anti_fp_lines = [
        "0 errors",
        "read-only mode enabled",
        "name resolution cached",
        "[I:onnxruntime:Default] session ready",
        "preemption policy configured",
        "node failure monitor initialized",
        "npm error_count=0",
        "npm errors: 0",
        "INFO npm error handling initialized",
        "INFO npm ERR! parser check passed",
        "npm error\u{00e9}suffix",
        "slurmstepd: info: job step 12345.0 started on gpu-04",
    ];
    for fp in anti_fp_lines {
        assert!(
            !is_fatal_diagnostic_line(fp),
            "Cycle 28 anti-FP line unexpectedly classified as fatal: '{fp}'"
        );
    }

    let fp_exp_id = ExperimentId::new("exp_c28_v26c_antifp")?;
    let mut fp_lines: Vec<String> = anti_fp_lines.iter().map(|s| (*s).to_owned()).collect();
    fp_lines.extend(distinct_teardown_35_lines("INFO teardown"));
    let fp_chunk = make_chunk_record(
        &fp_exp_id,
        99,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", fp_lines.join("\n")),
    );
    let (fp_selected, fp_bytes) = assemble_summary_bounded_envelope(&fp_exp_id, &[fp_chunk], 12)?;
    assert!(fp_bytes <= MAX_ENVELOPE_BYTES);
    let fp_joined = fp_selected.join("\n");
    for fp in anti_fp_lines {
        assert!(
            !fp_joined.contains(fp),
            "Cycle 28 anti-FP line '{fp}' unexpectedly prioritized into summary:\n{fp_joined}"
        );
    }
    assert!(fp_joined.contains("subsystem_quartz"));

    let adversarial_benign_slurm = format!("{}info step started", "slurmstepd ".repeat(8192));
    assert!(!is_fatal_diagnostic_line(&adversarial_benign_slurm));

    let adversarial_fatal_slurm = format!("{}preemption", "slurmstepd ".repeat(8192));
    assert!(is_fatal_diagnostic_line(&adversarial_fatal_slurm));

    let adversarial_npm_midline = format!("{}npm error code ERESOLVE", "info ".repeat(8192));
    assert!(!is_fatal_diagnostic_line(&adversarial_npm_midline));

    let adversarial_npm_ident = format!("npm error_count={}", "0".repeat(32_768));
    assert!(!is_fatal_diagnostic_line(&adversarial_npm_ident));

    let adversarial_utf8_long =
        format!("{}read-only mode enabled", "\u{4e2d}\u{6587} ".repeat(8192));
    assert!(!is_fatal_diagnostic_line(&adversarial_utf8_long));

    Ok(())
}

#[test]
fn summary_prioritizes_cycle29_os_fatals_and_lander_npm_preempt_parity()
-> Result<(), Box<dyn Error>> {
    let cases: [(&str, &str, &str); 13] = [
        (
            "lander_slurmstepd_preempted",
            "slurmstepd: job 42 preempted by higher priority partition",
            "job 42 preempted by higher priority partition",
        ),
        (
            "lander_slurmstepd_due_to_preemption",
            "slurmstepd: *** JOB 98123 ON gpu04 CANCELLED DUE TO PREEMPTION ***",
            "DUE TO PREEMPTION",
        ),
        (
            "lander_npm_err_lower",
            "npm err! missing script: build",
            "npm err! missing script: build",
        ),
        (
            "os_eaddrinuse_py",
            "OSError: [Errno 98] Address already in use",
            "Address already in use",
        ),
        (
            "os_eaddrinuse_bare",
            "ddp bind 0.0.0.0:29500 failed: address already in use",
            "address already in use",
        ),
        (
            "os_emfile_py",
            "OSError: [Errno 24] Too many open files",
            "Too many open files",
        ),
        (
            "os_emfile_bare",
            "ulimit fd exhausted: Too many open files",
            "Too many open files",
        ),
        (
            "os_enomem_py",
            "OSError: [Errno 12] Cannot allocate memory",
            "Cannot allocate memory",
        ),
        (
            "os_enomem_bare",
            "mmap allocator: cannot allocate memory for 4096 MiB",
            "cannot allocate memory",
        ),
        (
            "os_sigill_core",
            "Illegal instruction (core dumped)",
            "Illegal instruction (core dumped)",
        ),
        (
            "os_sigill_bare",
            "worker process hit Illegal instruction",
            "Illegal instruction",
        ),
        (
            "os_econnreset_py",
            "ConnectionResetError: [Errno 104] Connection reset by peer",
            "Connection reset by peer",
        ),
        (
            "os_econnreset_bare",
            "[rank2]: recv from master: Connection reset by peer",
            "Connection reset by peer",
        ),
    ];

    assert!(is_fatal_diagnostic_line(
        "[rank0]: npm err! missing script: build"
    ));
    assert!(is_fatal_diagnostic_line("NPM ERR! code ECONNRESET"));
    assert!(is_fatal_diagnostic_line("npm error missing script: build"));
    assert!(is_fatal_diagnostic_line("ADDRESS ALREADY IN USE"));
    assert!(is_fatal_diagnostic_line("TOO MANY OPEN FILES"));
    assert!(is_fatal_diagnostic_line("CANNOT ALLOCATE MEMORY"));
    assert!(is_fatal_diagnostic_line("ILLEGAL INSTRUCTION"));
    assert!(is_fatal_diagnostic_line("CONNECTION RESET BY PEER"));

    for (idx, (name, fatal_line, expected_needle)) in cases.iter().enumerate() {
        assert!(
            is_fatal_diagnostic_line(fatal_line),
            "Cycle 29 fatal case {name} missed is_fatal_diagnostic_line: '{fatal_line}'"
        );
        for stream in [LogStream::Stdout, LogStream::Stderr] {
            for has_fatal_flag in [false, true] {
                let exp_id = ExperimentId::new(format!(
                    "exp_c29_{name}_{}_{}",
                    if stream == LogStream::Stderr {
                        "err"
                    } else {
                        "out"
                    },
                    usize::from(has_fatal_flag)
                ))?;
                let mut lines: Vec<String> = (0..10u32)
                    .map(|i| format!("INFO warmup_batch_{i} elapsed=0.{i}s"))
                    .collect();
                lines.push((*fatal_line).to_owned());
                lines.extend(distinct_teardown_35_lines("INFO teardown"));
                let chunk = make_chunk_record(
                    &exp_id,
                    i64::try_from(idx + 1).unwrap_or(1),
                    1,
                    stream,
                    has_fatal_flag,
                    format!("{}\n", lines.join("\n")),
                );
                let (selected, envelope_bytes) =
                    assemble_summary_bounded_envelope(&exp_id, &[chunk], 12)?;
                assert!(envelope_bytes <= MAX_ENVELOPE_BYTES);
                let joined = selected.join("\n");
                assert!(
                    joined.contains(expected_needle),
                    "Cycle 29 case {name} ({stream:?}, has_fatal={has_fatal_flag}) missing '{expected_needle}' in summary:\n{joined}"
                );
            }
        }
    }

    let anti_fp_lines = [
        "0 open files",
        "instruction count: 42",
        "peer connected",
        "allocated memory: 12 GB",
        "slurmstepd: info: job step started",
        "npm error_count=0",
        "address already assigned to rank 0",
        "too many epochs configured",
        "connection established with peer",
        "INFO npm err! telemetry check passed",
    ];
    for fp in anti_fp_lines {
        assert!(
            !is_fatal_diagnostic_line(fp),
            "Cycle 29 anti-FP line unexpectedly classified as fatal: '{fp}'"
        );
    }

    let fp_exp_id = ExperimentId::new("exp_c29_v27b_antifp")?;
    let mut fp_lines: Vec<String> = anti_fp_lines.iter().map(|s| (*s).to_owned()).collect();
    fp_lines.extend(distinct_teardown_35_lines("INFO teardown"));
    let fp_chunk = make_chunk_record(
        &fp_exp_id,
        99,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", fp_lines.join("\n")),
    );
    let (fp_selected, fp_bytes) = assemble_summary_bounded_envelope(&fp_exp_id, &[fp_chunk], 12)?;
    assert!(fp_bytes <= MAX_ENVELOPE_BYTES);
    let fp_joined = fp_selected.join("\n");
    for fp in anti_fp_lines {
        assert!(
            !fp_joined.contains(fp),
            "Cycle 29 anti-FP line '{fp}' unexpectedly prioritized into summary:\n{fp_joined}"
        );
    }
    assert!(fp_joined.contains("subsystem_quartz"));

    let adversarial_benign_slurm = format!("{}info step started", "slurmstepd ".repeat(8192));
    assert!(!is_fatal_diagnostic_line(&adversarial_benign_slurm));

    let adversarial_fatal_slurm = format!("{}preempted", "slurmstepd ".repeat(8192));
    assert!(is_fatal_diagnostic_line(&adversarial_fatal_slurm));

    let adversarial_partial_os = format!(
        "{}{}{}{}{}",
        "address already ".repeat(2048),
        "too many open ".repeat(2048),
        "cannot allocate ".repeat(2048),
        "illegal ".repeat(2048),
        "connection reset by ".repeat(2048)
    );
    let started = std::time::Instant::now();
    assert!(!is_fatal_diagnostic_line(&adversarial_partial_os));
    assert!(started.elapsed() < Duration::from_secs(2));

    let adversarial_utf8_fatal = format!("{}Too many open files", "\u{4e2d}\u{6587} ".repeat(8192));
    assert!(is_fatal_diagnostic_line(&adversarial_utf8_fatal));

    let adversarial_utf8_benign = format!("{}0 open files", "\u{4e2d}\u{6587} ".repeat(8192));
    assert!(!is_fatal_diagnostic_line(&adversarial_utf8_benign));

    Ok(())
}

#[test]
fn summary_prioritizes_cycle30_cuda_abi_nccl_and_systemexit_fatals() -> Result<(), Box<dyn Error>> {
    let cases: [(&str, &str, &str); 18] = [
        (
            "glibcxx_importerror",
            "ImportError: /lib/x86_64-linux-gnu/libstdc++.so.6: version 'GLIBCXX_3.4.30' not found",
            "GLIBCXX_3.4.30",
        ),
        (
            "glibcxx_bare_loader",
            "/lib/x86_64-linux-gnu/libstdc++.so.6: version 'GLIBCXX_3.4.30' not found (required by /opt/venv/lib/torch/_C.so)",
            "GLIBCXX_3.4.30",
        ),
        (
            "glibc_backtick_loader",
            "/lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.34' not found (required by ./train_worker)",
            "GLIBC_2.34",
        ),
        (
            "glibc_single_quote_loader",
            "/lib/x86_64-linux-gnu/libc.so.6: version 'GLIBC_2.34' not found (required by ./train_worker)",
            "GLIBC_2.34",
        ),
        (
            "undef_symbol_importerror",
            "ImportError: /opt/venv/lib/torch/_C.so: undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_jb",
            "undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_jb",
        ),
        (
            "undef_symbol_bare_loader",
            "/opt/venv/lib/torch/_C.so: undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_jb",
            "undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_jb",
        ),
        (
            "nccl_unhandled_system",
            "NCCL WARN Call to connect returned Connection refused, unhandled system error",
            "unhandled system error",
        ),
        (
            "nccl_unhandled_cuda",
            "NCCL error: unhandled cuda error",
            "unhandled cuda error",
        ),
        (
            "nccl_warn_unhandled_cuda",
            "NCCL WARN Call to cudaMemcpy returned unhandled cuda error",
            "unhandled cuda error",
        ),
        (
            "cuda_illegal_mem",
            "CUDA error: an illegal memory access was encountered",
            "an illegal memory access was encountered",
        ),
        (
            "cuda_illegal_mem_bare",
            "kernel launch fault: an illegal memory access was encountered",
            "an illegal memory access was encountered",
        ),
        (
            "cuda_device_assert",
            "CUDA error: device-side assert triggered",
            "device-side assert triggered",
        ),
        (
            "cuda_device_assert_bare",
            "async kernel abort: device-side assert triggered",
            "device-side assert triggered",
        ),
        ("systemexit_code", "SystemExit: 2", "SystemExit: 2"),
        ("systemexit_bare", "SystemExit", "SystemExit"),
        (
            "systemexit_rank0",
            "[rank0]: SystemExit: 1",
            "[rank0]: SystemExit: 1",
        ),
        (
            "systemexit_rank_space",
            "Rank 3: SystemExit: 1",
            "Rank 3: SystemExit: 1",
        ),
        ("systemexit_leading_ws", "   SystemExit: 0", "SystemExit: 0"),
    ];

    assert!(is_fatal_diagnostic_line("VERSION `GLIBC_2.34' NOT FOUND"));
    assert!(is_fatal_diagnostic_line(
        "VERSION 'GLIBCXX_3.4.30' NOT FOUND"
    ));
    assert!(is_fatal_diagnostic_line(
        "UNDEFINED SYMBOL: PyModule_Create2"
    ));
    assert!(is_fatal_diagnostic_line("UNHANDLED SYSTEM ERROR"));
    assert!(is_fatal_diagnostic_line("UNHANDLED CUDA ERROR"));
    assert!(is_fatal_diagnostic_line(
        "AN ILLEGAL MEMORY ACCESS WAS ENCOUNTERED"
    ));
    assert!(is_fatal_diagnostic_line("DEVICE-SIDE ASSERT TRIGGERED"));
    assert!(is_fatal_diagnostic_line("[1,0]<stderr>: SystemExit: 1"));
    assert!(is_fatal_diagnostic_line("[rank0]: SystemExit"));

    for (idx, (name, fatal_line, expected_needle)) in cases.iter().enumerate() {
        assert!(
            is_fatal_diagnostic_line(fatal_line),
            "Cycle 30 fatal case {name} missed is_fatal_diagnostic_line: '{fatal_line}'"
        );
        for stream in [LogStream::Stdout, LogStream::Stderr] {
            for has_fatal_flag in [false, true] {
                let exp_id = ExperimentId::new(format!(
                    "exp_c30_{name}_{}_{}",
                    if stream == LogStream::Stderr {
                        "err"
                    } else {
                        "out"
                    },
                    usize::from(has_fatal_flag)
                ))?;
                let mut lines: Vec<String> = (0..10u32)
                    .map(|i| format!("INFO warmup_batch_{i} elapsed=0.{i}s"))
                    .collect();
                lines.push((*fatal_line).to_owned());
                lines.extend(distinct_teardown_35_lines("INFO teardown"));
                let chunk = make_chunk_record(
                    &exp_id,
                    i64::try_from(idx + 1).unwrap_or(1),
                    1,
                    stream,
                    has_fatal_flag,
                    format!("{}\n", lines.join("\n")),
                );
                let (selected, envelope_bytes) =
                    assemble_summary_bounded_envelope(&exp_id, &[chunk], 12)?;
                assert!(envelope_bytes <= MAX_ENVELOPE_BYTES);
                let joined = selected.join("\n");
                assert!(
                    joined.contains(expected_needle),
                    "Cycle 30 case {name} ({stream:?}, has_fatal={has_fatal_flag}) missing '{expected_needle}' in summary:\n{joined}"
                );
            }
        }
    }

    let anti_fp_lines = [
        "GLIBCXX_3.4.30 available",
        "version 'GLIBC_2.34' verified",
        "0 undefined symbols",
        "memory access latency: 12ns",
        "catching SystemExit cleanly in test harness",
        "SystemExitHandler initialized",
        "SystemExitHandler: initialized",
        "systemexit: 2",
        "SystemExit 2",
        "NCCL INFO initialized successfully",
        "device-side metrics logged",
    ];
    for fp in anti_fp_lines {
        assert!(
            !is_fatal_diagnostic_line(fp),
            "Cycle 30 anti-FP line unexpectedly classified as fatal: '{fp}'"
        );
    }

    let fp_exp_id = ExperimentId::new("exp_c30_v28c_antifp")?;
    let mut fp_lines: Vec<String> = anti_fp_lines.iter().map(|s| (*s).to_owned()).collect();
    fp_lines.extend(distinct_teardown_35_lines("INFO teardown"));
    let fp_chunk = make_chunk_record(
        &fp_exp_id,
        99,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", fp_lines.join("\n")),
    );
    let (fp_selected, fp_bytes) = assemble_summary_bounded_envelope(&fp_exp_id, &[fp_chunk], 12)?;
    assert!(fp_bytes <= MAX_ENVELOPE_BYTES);
    let fp_joined = fp_selected.join("\n");
    for fp in anti_fp_lines {
        assert!(
            !fp_joined.contains(fp),
            "Cycle 30 anti-FP line '{fp}' unexpectedly prioritized into summary:\n{fp_joined}"
        );
    }
    assert!(fp_joined.contains("subsystem_quartz"));

    let adversarial_benign = format!(
        "{}{}{}{}{}{}{}",
        "GLIBCXX_3.4.30 ".repeat(2048),
        "version 'GLIBC_2.34' ".repeat(2048),
        "undefined symbol ".repeat(2048),
        "unhandled system ".repeat(2048),
        "an illegal memory access ".repeat(2048),
        "device-side assert ".repeat(2048),
        "SystemExitHandler ".repeat(2048)
    );
    let started = std::time::Instant::now();
    assert!(!is_fatal_diagnostic_line(&adversarial_benign));
    assert!(started.elapsed() < Duration::from_secs(2));

    let adversarial_utf8_fatal = format!(
        "{}version 'GLIBCXX_3.4.30' not found",
        "\u{4e2d}\u{6587} ".repeat(8192)
    );
    let started_fatal = std::time::Instant::now();
    assert!(is_fatal_diagnostic_line(&adversarial_utf8_fatal));
    assert!(started_fatal.elapsed() < Duration::from_secs(2));

    let adversarial_utf8_benign = format!(
        "{}GLIBCXX_3.4.30 available",
        "\u{4e2d}\u{6587} ".repeat(8192)
    );
    assert!(!is_fatal_diagnostic_line(&adversarial_utf8_benign));

    Ok(())
}

#[test]
fn summary_closes_v29a_benign_nccl_info_parity_and_retains_real_nccl_errors()
-> Result<(), Box<dyn Error>> {
    let benign_nccl_info_lines = [
        "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] [Rank 0] ProcessGroupNCCL initialization options: size: 8",
        "[I1231 09:10:01.000010 ProcessGroupNCCL.cpp:1022] [Rank 1] ProcessGroupNCCL created with device cuda:1 on host gpu01",
        "[rank0]: [I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] [Rank 0] ProcessGroupNCCL initialization options: size: 8",
        "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] [Rank 0] ProcessGroupNCCL info ready",
    ];
    for benign in benign_nccl_info_lines {
        assert!(
            !is_fatal_diagnostic_line(benign),
            "benign PyTorch 2.3+ ProcessGroupNCCL info line unexpectedly classified fatal: '{benign}'"
        );
    }

    let stage_names = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
        "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra",
        "tango", "uniform", "victor", "whiskey", "xray", "yankee", "zulu", "amber", "bronze",
        "cobalt", "emerald", "garnet", "indigo", "jade", "onyx", "quartz",
    ];

    let v29a_benign_line = "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] [Rank 0] ProcessGroupNCCL initialization options: size: 8";
    for stream in [LogStream::Stdout, LogStream::Stderr] {
        let exp_id = ExperimentId::new(format!(
            "exp_c31_v29a_benign_{}",
            if stream == LogStream::Stderr {
                "err"
            } else {
                "out"
            }
        ))?;
        let mut lines = vec![v29a_benign_line.to_owned()];
        for name in stage_names {
            lines.push(format!("INFO completed_stage_{name} status=ok"));
        }
        let chunk = make_chunk_record(
            &exp_id,
            1,
            1,
            stream,
            false,
            format!("{}\n", lines.join("\n")),
        );
        let (selected, envelope_bytes) = assemble_summary_bounded_envelope(&exp_id, &[chunk], 12)?;
        assert!(envelope_bytes <= MAX_ENVELOPE_BYTES);
        assert!(
            !selected
                .first()
                .is_some_and(|line| line.contains("ProcessGroupNCCL.cpp:915")),
            "v29a benign NCCL info line was promoted to summary.log_lines[0] on {stream:?}:\n{}",
            selected.join("\n")
        );
        assert!(
            selected
                .iter()
                .all(|line| !line.contains("ProcessGroupNCCL.cpp:915")),
            "v29a benign NCCL info line was not evicted cleanly on {stream:?}:\n{}",
            selected.join("\n")
        );
        assert!(
            selected
                .iter()
                .any(|line| line.contains("completed_stage_quartz"))
        );
    }

    let mixed_exp_id = ExperimentId::new("exp_c31_v29a_benign_mixed_streams")?;
    let stderr_chunk = make_chunk_record(
        &mixed_exp_id,
        1,
        1,
        LogStream::Stderr,
        false,
        format!("{v29a_benign_line}\n"),
    );
    let stdout_lines: Vec<String> = stage_names
        .iter()
        .map(|name| format!("INFO completed_stage_{name} status=ok"))
        .collect();
    let stdout_chunk = make_chunk_record(
        &mixed_exp_id,
        2,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", stdout_lines.join("\n")),
    );
    let (mixed_selected, mixed_bytes) =
        assemble_summary_bounded_envelope(&mixed_exp_id, &[stderr_chunk, stdout_chunk], 12)?;
    assert!(mixed_bytes <= MAX_ENVELOPE_BYTES);
    assert!(
        mixed_selected
            .iter()
            .all(|line| !line.contains("ProcessGroupNCCL.cpp:915")),
        "v29a benign stderr NCCL info line was promoted over stdout INFO lines:\n{}",
        mixed_selected.join("\n")
    );

    let fatal_nccl_cases: [(&str, &str, &str); 10] = [
        (
            "pt23_e1231_collective_error",
            "[E1231 09:10:05.123456 ProcessGroupNCCL.cpp:1538] [Rank 3] Caught collective operation error on device 3",
            "ProcessGroupNCCL.cpp:1538",
        ),
        (
            "pt_legacy_e_watchdog",
            "[E ProcessGroupNCCL.cpp:1289] Watchdog caught collective operation timeout",
            "ProcessGroupNCCL.cpp:1289",
        ),
        (
            "pt_rank_e_watchdog",
            "[rank0]:[E ProcessGroupNCCL.cpp:1289] [Rank 0] Watchdog caught collective operation timeout",
            "Watchdog caught collective operation timeout",
        ),
        (
            "pt23_w1231_nccl_warn",
            "[W1231 09:10:05.123456 ProcessGroupNCCL.cpp:1538] [Rank 3] ProcessGroupNCCL degraded communicator",
            "ProcessGroupNCCL degraded communicator",
        ),
        (
            "pt23_i1231_fatal_payload",
            "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] [Rank 0] ProcessGroupNCCL fatal failure",
            "ProcessGroupNCCL fatal failure",
        ),
        (
            "pt23_i1231_error_payload",
            "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] [Rank 0] ProcessGroupNCCL caught error during init",
            "ProcessGroupNCCL caught error during init",
        ),
        (
            "pt23_i1231_oom_payload",
            "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] [Rank 0] ProcessGroupNCCL hit OOM on buffer alloc",
            "ProcessGroupNCCL hit OOM on buffer alloc",
        ),
        (
            "pt23_i1231_exception_payload",
            "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] [Rank 0] ProcessGroupNCCL exception in ring",
            "ProcessGroupNCCL exception in ring",
        ),
        (
            "pt23_i1231_nan_payload",
            "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] [Rank 0] ProcessGroupNCCL observed nan",
            "ProcessGroupNCCL observed nan",
        ),
        (
            "pt23_i1231_inf_payload",
            "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] [Rank 0] ProcessGroupNCCL observed inf",
            "ProcessGroupNCCL observed inf",
        ),
    ];

    for (idx, (name, fatal_line, expected_needle)) in fatal_nccl_cases.iter().enumerate() {
        assert!(
            is_fatal_diagnostic_line(fatal_line),
            "fatal NCCL case {name} missed is_fatal_diagnostic_line: '{fatal_line}'"
        );
        for stream in [LogStream::Stdout, LogStream::Stderr] {
            for has_fatal_flag in [false, true] {
                let exp_id = ExperimentId::new(format!(
                    "exp_c31_nccl_fatal_{name}_{}_{}",
                    if stream == LogStream::Stderr {
                        "err"
                    } else {
                        "out"
                    },
                    usize::from(has_fatal_flag)
                ))?;
                let mut lines: Vec<String> = (0..8u32)
                    .map(|i| format!("INFO warmup_step_{i} status=ok"))
                    .collect();
                lines.push((*fatal_line).to_owned());
                lines.extend(distinct_teardown_35_lines("INFO teardown"));
                let chunk = make_chunk_record(
                    &exp_id,
                    i64::try_from(idx + 1).unwrap_or(1),
                    1,
                    stream,
                    has_fatal_flag,
                    format!("{}\n", lines.join("\n")),
                );
                let (selected, envelope_bytes) =
                    assemble_summary_bounded_envelope(&exp_id, &[chunk], 12)?;
                assert!(envelope_bytes <= MAX_ENVELOPE_BYTES);
                let joined = selected.join("\n");
                assert!(
                    joined.contains(expected_needle),
                    "fatal NCCL case {name} ({stream:?}, has_fatal={has_fatal_flag}) missing '{expected_needle}':\n{joined}"
                );
            }
        }
    }

    let adversarial_benign_nccl = format!(
        "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] {}",
        "ProcessGroupNCCL ".repeat(4096)
    );
    let started_benign = std::time::Instant::now();
    assert!(!is_fatal_diagnostic_line(&adversarial_benign_nccl));
    assert!(started_benign.elapsed() < Duration::from_secs(2));

    let adversarial_fatal_nccl = format!(
        "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] {}error",
        "ProcessGroupNCCL ".repeat(4096)
    );
    let started_fatal = std::time::Instant::now();
    assert!(is_fatal_diagnostic_line(&adversarial_fatal_nccl));
    assert!(started_fatal.elapsed() < Duration::from_secs(2));

    let adversarial_utf8_nccl = format!(
        "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] {}\u{4e2d}\u{6587}",
        "ProcessGroupNCCL ".repeat(4096)
    );
    assert!(!is_fatal_diagnostic_line(&adversarial_utf8_nccl));

    Ok(())
}

#[test]
fn summary_prioritizes_cycle31_gpu_hf_429_and_keyboard_interrupt_fatals()
-> Result<(), Box<dyn Error>> {
    let cases: [(&str, &str, &str); 15] = [
        (
            "cuda_driver_insuff_py",
            "RuntimeError: CUDA driver version is insufficient for CUDA runtime version",
            "CUDA driver version is insufficient",
        ),
        (
            "cuda_driver_insuff_bare",
            "CUDA driver version is insufficient for CUDA runtime version",
            "CUDA driver version is insufficient",
        ),
        (
            "no_nvidia_driver_py",
            "RuntimeError: Found no NVIDIA driver on your system",
            "Found no NVIDIA driver on your system",
        ),
        (
            "no_nvidia_driver_bare",
            "Found no NVIDIA driver on your system. Please check that you have an NVIDIA GPU",
            "Found no NVIDIA driver on your system",
        ),
        (
            "hf_gated_repo_err",
            "GatedRepoError: 401 Client Error: Unauthorized for url: https://huggingface.co/meta-llama/Llama-3-8B/resolve/main/config.json. Cannot access gated repo for url",
            "Cannot access gated repo",
        ),
        (
            "hf_gated_repo_bare",
            "401 Client Error: Unauthorized. Cannot access gated repo for url https://huggingface.co/org/private",
            "Cannot access gated repo",
        ),
        (
            "http_429_err",
            "HTTPError: 429 Too Many Requests for url: https://huggingface.co/api/models/org/repo",
            "429 Too Many Requests",
        ),
        (
            "http_429_bare",
            "429 Too Many Requests: rate limit exceeded",
            "429 Too Many Requests",
        ),
        (
            "keyboard_interrupt_bare",
            "KeyboardInterrupt",
            "KeyboardInterrupt",
        ),
        (
            "keyboard_interrupt_colon",
            "KeyboardInterrupt: user abort",
            "KeyboardInterrupt: user abort",
        ),
        (
            "keyboard_interrupt_rank0",
            "[rank0]: KeyboardInterrupt",
            "[rank0]: KeyboardInterrupt",
        ),
        (
            "keyboard_interrupt_rank0_msg",
            "[rank0]: KeyboardInterrupt: cancelled by SIGINT",
            "[rank0]: KeyboardInterrupt: cancelled by SIGINT",
        ),
        (
            "keyboard_interrupt_rank_space",
            "Rank 3: KeyboardInterrupt",
            "Rank 3: KeyboardInterrupt",
        ),
        (
            "keyboard_interrupt_mpi_stderr",
            "[1,0]<stderr>: KeyboardInterrupt",
            "[1,0]<stderr>: KeyboardInterrupt",
        ),
        (
            "keyboard_interrupt_leading_ws",
            "   KeyboardInterrupt: ctrl-c",
            "KeyboardInterrupt: ctrl-c",
        ),
    ];

    assert!(is_fatal_diagnostic_line(
        "CUDA DRIVER VERSION IS INSUFFICIENT"
    ));
    assert!(is_fatal_diagnostic_line(
        "FOUND NO NVIDIA DRIVER ON YOUR SYSTEM"
    ));
    assert!(is_fatal_diagnostic_line("CANNOT ACCESS GATED REPO"));
    assert!(is_fatal_diagnostic_line("429 TOO MANY REQUESTS"));

    for (idx, (name, fatal_line, expected_needle)) in cases.iter().enumerate() {
        assert!(
            is_fatal_diagnostic_line(fatal_line),
            "Cycle 31 fatal case {name} missed is_fatal_diagnostic_line: '{fatal_line}'"
        );
        for stream in [LogStream::Stdout, LogStream::Stderr] {
            for has_fatal_flag in [false, true] {
                let exp_id = ExperimentId::new(format!(
                    "exp_c31_{name}_{}_{}",
                    if stream == LogStream::Stderr {
                        "err"
                    } else {
                        "out"
                    },
                    usize::from(has_fatal_flag)
                ))?;
                let mut lines: Vec<String> = (0..10u32)
                    .map(|i| format!("INFO warmup_batch_{i} elapsed=0.{i}s"))
                    .collect();
                lines.push((*fatal_line).to_owned());
                lines.extend(distinct_teardown_35_lines("INFO teardown"));
                let chunk = make_chunk_record(
                    &exp_id,
                    i64::try_from(idx + 1).unwrap_or(1),
                    1,
                    stream,
                    has_fatal_flag,
                    format!("{}\n", lines.join("\n")),
                );
                let (selected, envelope_bytes) =
                    assemble_summary_bounded_envelope(&exp_id, &[chunk], 12)?;
                assert!(envelope_bytes <= MAX_ENVELOPE_BYTES);
                let joined = selected.join("\n");
                assert!(
                    joined.contains(expected_needle),
                    "Cycle 31 case {name} ({stream:?}, has_fatal={has_fatal_flag}) missing '{expected_needle}' in summary:\n{joined}"
                );
            }
        }
    }

    let anti_fp_lines = [
        "nvidia driver version: 550.54",
        "cuda driver version: 550.54",
        "gated attention layer",
        "0 requests",
        "429 requests completed",
        "catching KeyboardInterrupt cleanly",
        "KeyboardInterruptHandler ready",
        "KeyboardInterruptHandler: ready",
        "keyboardinterrupt",
        "keyboardinterrupt: user abort",
        "KeyboardInterrupt 2",
    ];
    for fp in anti_fp_lines {
        assert!(
            !is_fatal_diagnostic_line(fp),
            "Cycle 31 anti-FP line unexpectedly classified as fatal: '{fp}'"
        );
    }

    let fp_exp_id = ExperimentId::new("exp_c31_v29d1_antifp")?;
    let mut fp_lines: Vec<String> = anti_fp_lines.iter().map(|s| (*s).to_owned()).collect();
    fp_lines.extend(distinct_teardown_35_lines("INFO teardown"));
    let fp_chunk = make_chunk_record(
        &fp_exp_id,
        99,
        1,
        LogStream::Stdout,
        false,
        format!("{}\n", fp_lines.join("\n")),
    );
    let (fp_selected, fp_bytes) = assemble_summary_bounded_envelope(&fp_exp_id, &[fp_chunk], 12)?;
    assert!(fp_bytes <= MAX_ENVELOPE_BYTES);
    let fp_joined = fp_selected.join("\n");
    for fp in anti_fp_lines {
        assert!(
            !fp_joined.contains(fp),
            "Cycle 31 anti-FP line '{fp}' unexpectedly prioritized into summary:\n{fp_joined}"
        );
    }
    assert!(fp_joined.contains("subsystem_quartz"));

    let adversarial_benign = format!(
        "{}{}{}{}{}",
        "cuda driver version is ".repeat(2048),
        "found no nvidia driver ".repeat(2048),
        "cannot access gated ".repeat(2048),
        "429 too many ".repeat(2048),
        "KeyboardInterruptHandler ".repeat(2048)
    );
    let started_benign = std::time::Instant::now();
    assert!(!is_fatal_diagnostic_line(&adversarial_benign));
    assert!(started_benign.elapsed() < Duration::from_secs(2));

    let adversarial_utf8_fatal = format!(
        "{}Cannot access gated repo for url",
        "\u{4e2d}\u{6587} ".repeat(8192)
    );
    let started_fatal = std::time::Instant::now();
    assert!(is_fatal_diagnostic_line(&adversarial_utf8_fatal));
    assert!(started_fatal.elapsed() < Duration::from_secs(2));

    let adversarial_utf8_benign = format!(
        "{}nvidia driver version: 550.54",
        "\u{4e2d}\u{6587} ".repeat(8192)
    );
    assert!(!is_fatal_diagnostic_line(&adversarial_utf8_benign));

    Ok(())
}

struct CapstoneAuditorStub;

impl PaperAuditor for CapstoneAuditorStub {
    fn auditor_id(&self) -> &'static str {
        "capstone_manusift_stub"
    }

    fn is_available(&self) -> bool {
        true
    }

    fn audit<'a>(
        &'a self,
        _request: &'a AuditRequest,
    ) -> std::pin::Pin<
        Box<dyn Future<Output = Result<siftrun_core::AuditSummary, CoreError>> + Send + 'a>,
    > {
        Box::pin(async move {
            Ok(siftrun_core::AuditSummary {
                schema_version: siftrun_core::AUDIT_SUMMARY_SCHEMA_VERSION,
                auditor_id: "capstone_manusift_stub".to_owned(),
                auditor_version: Some("0.4.0".to_owned()),
                verdict: AuditVerdict::Warn,
                findings_total: 6,
                findings: vec![
                    siftrun_core::AuditFinding {
                        rule_id: "portability.hardcoded_path".to_owned(),
                        severity: AuditSeverity::Critical,
                        location: Some("train.py:14".to_owned()),
                        summary: "hardcoded absolute path /data/imagenet (3 occurrences)"
                            .to_owned(),
                    },
                    siftrun_core::AuditFinding {
                        rule_id: "dependency.undeclared_import".to_owned(),
                        severity: AuditSeverity::Warning,
                        location: Some("train.py:4".to_owned()),
                        summary: "undeclared import: flash_attn".to_owned(),
                    },
                    siftrun_core::AuditFinding {
                        rule_id: "notebook.state_hazard".to_owned(),
                        severity: AuditSeverity::Warning,
                        location: Some("notebooks/eval.ipynb".to_owned()),
                        summary: "out-of-order execution cells rolled up (4 cells)".to_owned(),
                    },
                    siftrun_core::AuditFinding {
                        rule_id: "notebook.state_hazard".to_owned(),
                        severity: AuditSeverity::Warning,
                        location: Some("notebooks/train.ipynb".to_owned()),
                        summary: "hidden state mutation across cells rolled up (2 cells)"
                            .to_owned(),
                    },
                    siftrun_core::AuditFinding {
                        rule_id: "risk_flag.missing_dependency_manifest".to_owned(),
                        severity: AuditSeverity::Info,
                        location: None,
                        summary: "missing dependency manifest in workspace root".to_owned(),
                    },
                    siftrun_core::AuditFinding {
                        rule_id: "risk_flag.no_lockfile".to_owned(),
                        severity: AuditSeverity::Info,
                        location: None,
                        summary: "no pinned dependency lockfile found".to_owned(),
                    },
                ],
                degraded_reason: None,
                duration_ms: 18,
            })
        })
    }
}

struct CapstoneLogProcessor;

impl CapstoneLogProcessor {
    fn normalize_split_metric_name(raw_label: &str) -> String {
        raw_label
            .trim()
            .to_ascii_lowercase()
            .replace([' ', '-'], "_")
    }
}

impl siftrun_core::LogProcessor for CapstoneLogProcessor {
    fn process_chunk(&self, stream: LogStream, raw: &[u8]) -> siftrun_core::ProcessedLogChunk {
        let text = String::from_utf8_lossy(raw);
        let raw_line_count = text.lines().count();
        let mut kept_lines = Vec::new();
        let mut metrics = Vec::new();
        let mut has_fatal_trace = false;
        let mut in_model_repr = false;
        let mut current_epoch: Option<i64> = None;
        let mut current_step: Option<i64> = None;

        for line in text.lines() {
            let trimmed = line.trim();
            if in_model_repr {
                if line == ")" {
                    in_model_repr = false;
                }
                continue;
            }
            if trimmed.starts_with("LlamaForCausalLM(") {
                in_model_repr = true;
                continue;
            }
            if trimmed.contains('\u{2501}') {
                continue;
            }
            if trimmed.contains("[INFO] [") && trimmed.contains(".py:") {
                continue;
            }
            if trimmed.starts_with("[INFO|") && trimmed.contains(" >> ") {
                continue;
            }

            if is_fatal_diagnostic_line(trimmed) {
                has_fatal_trace = true;
            }

            if let Some(rest) = trimmed.strip_prefix("Epoch ")
                && let Some((header, body)) = rest.split_once(':')
            {
                let mut header_parts = header.split_whitespace();
                if let Some(epoch_str) = header_parts.next()
                    && let Ok(ep) = epoch_str.parse::<i64>()
                {
                    current_epoch = Some(ep);
                }
                if let Some(bracket) = header_parts.next()
                    && let Some(inner) = bracket
                        .strip_prefix('[')
                        .and_then(|val| val.strip_suffix(']'))
                    && let Some((step_str, _total)) = inner.split_once('/')
                    && let Ok(step) = step_str.parse::<i64>()
                {
                    current_step = Some(step);
                }
                for segment in body.split('|') {
                    for token in segment.split_whitespace() {
                        if let Some((key, raw_val)) = token.split_once('=') {
                            let (num_str, unit) = if let Some(stripped) = raw_val.strip_suffix('%')
                            {
                                (stripped, Some("%".to_owned()))
                            } else {
                                (raw_val, None)
                            };
                            if let Ok(val) = num_str.parse::<f64>() {
                                metrics.push(ExtractedMetric::from_f64(
                                    key,
                                    current_step,
                                    current_epoch,
                                    val,
                                    unit,
                                    false,
                                ));
                            }
                        }
                    }
                }
            } else if (trimmed.starts_with("Val ") || trimmed.starts_with("Test "))
                && let Some((label, val_str)) = trimmed.split_once(": ")
                && let Ok(val) = val_str.trim().parse::<f64>()
            {
                let name = Self::normalize_split_metric_name(label);
                metrics.push(ExtractedMetric::from_f64(
                    name,
                    current_step,
                    current_epoch,
                    val,
                    None,
                    false,
                ));
            }

            kept_lines.push(line);
        }

        let compacted_text = kept_lines.join("\n");
        let compacted_bytes = compacted_text.len();
        let compacted_line_count = kept_lines.len();
        siftrun_core::ProcessedLogChunk {
            stream,
            compacted_text,
            raw_bytes: raw.len(),
            compacted_bytes,
            raw_line_count,
            compacted_line_count,
            has_fatal_trace,
            extracted_metrics: metrics,
        }
    }
}

#[test]
fn paper_reproduction_capstone_zero_polling_three_turn_loop() -> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("c32_paper_repro_capstone")?;
        let store = Arc::new(InMemoryStore::new());
        let clock = Arc::new(FakeClock::new(1_700_000_900_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;

        let benign_nccl_info = "[I1231 09:10:01.000000 ProcessGroupNCCL.cpp:915] [Rank 0] ProcessGroupNCCL initialization options: size: 8";
        assert!(!is_fatal_diagnostic_line(benign_nccl_info));

        let turn1_stdout = concat!(
            "[2026-12-31 09:10:00,123] [INFO] [real_accelerator.py:203:get_accelerator] Setting ds_accelerator to cuda (auto detect)\n",
            "[2026-12-31 09:10:00,456] [INFO] [comm.py:652:init_distributed] cdb=None\n",
            "[INFO|configuration_utils.py:728] 2026-12-31 09:10:00,789 >> loading configuration file meta-llama/Llama-3-8B/config.json\n",
            "[INFO|modeling_utils.py:3452] 2026-12-31 09:10:00,901 >> loading weights file model.safetensors\n",
            "LlamaForCausalLM(\n",
            "  (model): LlamaModel(\n",
            "    (embed_tokens): Embedding(128256, 4096)\n",
            "    (layers): ModuleList(\n",
            "      (0-31): 32 x LlamaDecoderLayer(\n",
            "        (self_attn): LlamaSdpaAttention(\n",
            "          (q_proj): Linear(in_features=4096, out_features=4096, bias=False)\n",
            "          (k_proj): Linear(in_features=4096, out_features=1024, bias=False)\n",
            "          (v_proj): Linear(in_features=4096, out_features=1024, bias=False)\n",
            "          (o_proj): Linear(in_features=4096, out_features=4096, bias=False)\n",
            "        )\n",
            "      )\n",
            "    )\n",
            "  )\n",
            "  (lm_head): Linear(in_features=4096, out_features=128256, bias=False)\n",
            ")\n"
        );

        let mut turn1_stderr_lines = vec![
            benign_nccl_info.to_owned(),
            "Traceback (most recent call last):".to_owned(),
            "  File \"train.py\", line 42, in <module>".to_owned(),
            "    import flash_attn_2_cuda".to_owned(),
            "ImportError: /opt/venv/lib/python3.11/site-packages/flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so: undefined symbol: _ZN3c104cuda9SetDeviceEa".to_owned(),
        ];
        turn1_stderr_lines.extend(distinct_teardown_35_lines("INFO teardown"));
        let turn1_stderr = format!("{}\n", turn1_stderr_lines.join("\n"));

        let mut turn2_stdout_lines: Vec<String> = (1..=20u32)
            .map(|step_idx| {
                let done = step_idx * 25;
                format!(
                    "{done}/500 \u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501} {step_idx}s 95ms/step - loss: 0.{:04}",
                    9500 - step_idx * 350
                )
            })
            .collect();
        turn2_stdout_lines.push("Epoch 3 [500/500]: loss=0.2415 | acc1=88.40%".to_owned());
        turn2_stdout_lines.push("Val BLEU-4: 34.81".to_owned());
        turn2_stdout_lines.push("Val mAP@0.5:0.95: 0.395".to_owned());
        turn2_stdout_lines.push("Test mAP@0.5:0.95: 0.412".to_owned());
        let turn2_stdout = format!("{}\n", turn2_stdout_lines.join("\n"));

        let executor = Arc::new(FakeExecutor::sequential(vec![
            FakeRouteOutcome {
                chunks: vec![
                    (LogStream::Stdout, turn1_stdout.as_bytes().to_vec()),
                    (LogStream::Stderr, turn1_stderr.into_bytes()),
                ],
                exit_code: Some(1),
                os_pid: Some(9101),
            },
            FakeRouteOutcome {
                chunks: vec![(LogStream::Stdout, turn2_stdout.into_bytes())],
                exit_code: Some(0),
                os_pid: Some(9102),
            },
        ]));

        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(CapstoneLogProcessor),
            Arc::new(CapstoneAuditorStub),
            Arc::clone(&clock) as Arc<dyn siftrun_core::Clock>,
            config,
        )?;

        let mut turn1_input = sample_submit_input("paper_repro_capstone", None);
        turn1_input.wait_secs = Some(5);
        let turn1_json = runtime
            .submit_experiment_json(RequestId::new("req_capstone_turn1")?, turn1_input)
            .await;
        assert!(turn1_json.len() <= MAX_ENVELOPE_BYTES);
        let turn1_raw: serde_json::Value = serde_json::from_str(turn1_json.as_str())?;
        assert!(turn1_raw.get("truncation_meta").is_none());
        assert!(turn1_raw.get("truncation").is_none());
        assert_eq!(turn1_raw["data"]["status"].as_str(), Some("failed"));

        let turn1_env: ResponseEnvelope<ExpSubmitData> = serde_json::from_str(turn1_json.as_str())?;
        assert_eq!(turn1_env.status, EnvelopeStatus::Ok);
        assert!(!turn1_env.truncated);
        assert!(turn1_env.truncation_meta.is_none());

        let turn1_data = turn1_env.data.ok_or("missing turn1 submit data")?;
        assert_eq!(turn1_data.status, ExperimentStatus::Failed);
        assert_eq!(turn1_data.exit_code, Some(1));
        assert_eq!(executor.invocation_count(), 1);

        let turn1_summary = turn1_data.summary.ok_or("missing turn1 inline summary")?;
        assert!(turn1_summary.compression.has_fatal_trace);
        assert!(turn1_summary.compression.compacted_bytes < turn1_summary.compression.raw_bytes);
        let turn1_summary_joined: String = turn1_summary
            .log_lines
            .iter()
            .map(|line| line.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            turn1_summary_joined.contains("undefined symbol: _ZN3c104cuda9SetDeviceEa"),
            "turn1 summary missing undefined symbol root cause:\n{turn1_summary_joined}"
        );
        assert!(
            turn1_summary
                .log_lines
                .iter()
                .all(|line| !line.text.contains("ProcessGroupNCCL.cpp:915")),
            "turn1 summary falsely promoted benign ProcessGroupNCCL info line:\n{turn1_summary_joined}"
        );

        let turn1_audit = turn1_data
            .audit_summary
            .ok_or("missing turn1 co-budgeted audit_summary")?;
        assert_eq!(turn1_audit.verdict, AuditVerdict::Warn);
        assert_eq!(turn1_audit.findings_total, 6);
        assert_eq!(turn1_audit.findings.len(), 6);
        let audit_rule_ids: HashSet<&str> = turn1_audit
            .findings
            .iter()
            .map(|finding| finding.rule_id.as_str())
            .collect();
        for expected_rule in [
            "portability.hardcoded_path",
            "dependency.undeclared_import",
            "notebook.state_hazard",
            "risk_flag.missing_dependency_manifest",
            "risk_flag.no_lockfile",
        ] {
            assert!(
                audit_rule_ids.contains(expected_rule),
                "turn1 co-budgeted audit_summary missing rule '{expected_rule}'"
            );
        }

        clock.advance(500);
        let turn2_json = runtime
            .control_experiment_json(
                RequestId::new("req_capstone_turn2")?,
                ExpControlInput {
                    action: ControlAction::Retry,
                    exp_id: Some(turn1_data.exp_id.clone()),
                    reason: Some("rebuilt_flash_attn_matching_torch_abi".to_owned()),
                    wait_secs: Some(5),
                },
            )
            .await;
        assert!(turn2_json.len() <= MAX_ENVELOPE_BYTES);
        let turn2_raw: serde_json::Value = serde_json::from_str(turn2_json.as_str())?;
        assert!(turn2_raw.get("truncation_meta").is_none());
        assert!(turn2_raw.get("truncation").is_none());
        assert_eq!(
            turn2_raw["data"]["current_status"].as_str(),
            Some("succeeded")
        );

        let turn2_env: ResponseEnvelope<ExpControlData> =
            serde_json::from_str(turn2_json.as_str())?;
        assert_eq!(turn2_env.status, EnvelopeStatus::Ok);
        assert!(!turn2_env.truncated);
        assert!(turn2_env.truncation_meta.is_none());

        let turn2_data = turn2_env.data.ok_or("missing turn2 retry data")?;
        assert_eq!(turn2_data.previous_status, Some(ExperimentStatus::Failed));
        assert_eq!(turn2_data.current_status, Some(ExperimentStatus::Succeeded));
        assert_eq!(turn2_data.exit_code, Some(0));
        assert_eq!(executor.invocation_count(), 2);
        let retry_exp_id = turn2_data.new_exp_id.ok_or("missing retry new_exp_id")?;
        assert_ne!(retry_exp_id, turn1_data.exp_id);

        let turn2_summary = turn2_data.summary.ok_or("missing turn2 inline summary")?;
        assert_eq!(turn2_summary.exp_id, retry_exp_id);
        assert!(!turn2_summary.compression.has_fatal_trace);
        assert!(turn2_summary.compression.compacted_bytes < turn2_summary.compression.raw_bytes);

        let turn3_metrics_json = runtime.query_log_and_metrics_json(
            RequestId::new("req_capstone_turn3_metrics")?,
            LogAndMetricsInput {
                exp_id: retry_exp_id.clone(),
                mode: LogQueryMode::Metrics,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(50),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert!(turn3_metrics_json.len() <= MAX_ENVELOPE_BYTES);
        let turn3_metrics_raw: serde_json::Value =
            serde_json::from_str(turn3_metrics_json.as_str())?;
        assert!(turn3_metrics_raw.get("truncation_meta").is_none());
        assert!(turn3_metrics_raw.get("truncation").is_none());

        let turn3_metrics_env: ResponseEnvelope<LogAndMetricsData> =
            serde_json::from_str(turn3_metrics_json.as_str())?;
        assert_eq!(turn3_metrics_env.status, EnvelopeStatus::Ok);
        assert!(!turn3_metrics_env.truncated);
        assert!(turn3_metrics_env.truncation_meta.is_none());
        let turn3_metrics_data = turn3_metrics_env.data.ok_or("missing turn3 metrics data")?;
        assert_eq!(turn3_metrics_data.exp_id, retry_exp_id);
        assert_eq!(turn3_metrics_data.mode, LogQueryMode::Metrics);

        let find_metric = |name: &str| {
            turn3_metrics_data
                .metrics
                .iter()
                .find(|point| point.name == name)
        };
        let bleu = find_metric("val_bleu_4").ok_or("missing val_bleu_4 metric")?;
        assert!(bleu.value_f64.is_some_and(|v| (v - 34.81).abs() < 1e-9));

        let val_map = find_metric("val_map@0.5:0.95").ok_or("missing val_map@0.5:0.95 metric")?;
        assert!(val_map.value_f64.is_some_and(|v| (v - 0.395).abs() < 1e-9));

        let test_map =
            find_metric("test_map@0.5:0.95").ok_or("missing test_map@0.5:0.95 metric")?;
        assert!(test_map.value_f64.is_some_and(|v| (v - 0.412).abs() < 1e-9));

        let acc1 = find_metric("acc1").ok_or("missing acc1 metric")?;
        assert!(acc1.value_f64.is_some_and(|v| (v - 88.4).abs() < 1e-9));
        assert_eq!(acc1.epoch, Some(3));
        assert_eq!(acc1.step, Some(500));

        let loss = find_metric("loss").ok_or("missing loss metric")?;
        assert!(loss.value_f64.is_some_and(|v| (v - 0.2415).abs() < 1e-9));
        assert_eq!(loss.epoch, Some(3));
        assert_eq!(loss.step, Some(500));

        let turn3_ws_json = runtime
            .workspace_status_json(
                RequestId::new("req_capstone_turn3_ws")?,
                WorkspaceStatusInput {
                    recent_limit: Some(10),
                    include_runtime_env: None,
                    include_artifacts_tree: None,
                    include_repro_brief: None,
                    include_gpu_live: None,
                },
            )
            .await;
        assert!(turn3_ws_json.len() <= MAX_ENVELOPE_BYTES);
        let turn3_ws_raw: serde_json::Value = serde_json::from_str(turn3_ws_json.as_str())?;
        assert!(turn3_ws_raw.get("truncation_meta").is_none());
        assert!(turn3_ws_raw.get("truncation").is_none());

        let turn3_ws_env: ResponseEnvelope<WorkspaceStatusData> =
            serde_json::from_str(turn3_ws_json.as_str())?;
        assert_eq!(turn3_ws_env.status, EnvelopeStatus::Ok);
        assert!(!turn3_ws_env.truncated);
        assert!(turn3_ws_env.truncation_meta.is_none());
        let turn3_ws_data = turn3_ws_env
            .data
            .ok_or("missing turn3 workspace status data")?;
        assert_eq!(turn3_ws_data.counts.failed, 1);
        assert_eq!(turn3_ws_data.counts.succeeded, 1);
        assert_eq!(turn3_ws_data.counts.orphaned, 0);
        assert_eq!(turn3_ws_data.counts.running, 0);
        assert_eq!(turn3_ws_data.counts.queued, 0);

        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn remaining_safe_wait_duration_caps_at_45s_and_subtracts_elapsed() {
    assert_eq!(
        remaining_safe_wait_duration(60, Duration::ZERO),
        Duration::from_secs(45)
    );
    assert_eq!(
        remaining_safe_wait_duration(30, Duration::ZERO),
        Duration::from_secs(30)
    );
    assert_eq!(
        remaining_safe_wait_duration(60, Duration::from_millis(2_000)),
        Duration::from_secs(43)
    );
    assert_eq!(
        remaining_safe_wait_duration(45, Duration::from_millis(44_999)),
        Duration::from_millis(1)
    );
    assert_eq!(
        remaining_safe_wait_duration(60, Duration::from_secs(60)),
        Duration::ZERO
    );
    assert_eq!(
        remaining_safe_wait_duration(5, Duration::from_secs(10)),
        Duration::ZERO
    );
}

#[test]
fn inline_probe_command_detection_and_submit_auto_skip_audit() -> Result<(), Box<dyn Error>> {
    let to_argv = |parts: &[&str]| {
        parts
            .iter()
            .map(|part| (*part).to_owned())
            .collect::<Vec<String>>()
    };
    let true_cases: Vec<&[&str]> = vec![
        &["python", "-c", "print(1)"],
        &["python3", "-c", "print(1)"],
        &["C:\\Python312\\python.exe", "-c", "print(1)"],
        &["/usr/bin/python3.11", "-c", "print(1)"],
        &["python", "-W", "ignore", "-c", "print(1)"],
        &["node", "-e", "console.log(1)"],
        &["node", "--eval", "console.log(1)"],
        &["node", "-p", "1+1"],
        &["node", "--print", "1+1"],
        &["node", "--print=1+1"],
        &["bash", "-c", "echo hi"],
        &["bash", "-lc", "echo hi"],
        &["bash", "+o", "errexit", "-c", "echo 1"],
        &["sh", "-ec", "echo hi"],
        &["cmd", "/c", "echo hi"],
        &["cmd", "/d", "/c", "echo hi"],
        &["pwsh", "-Command", "Write-Host hi"],
        &["pwsh", "-enc", "ZQBjAGgAbwA="],
        &["powershell", "-command", "Write-Host hi"],
        &["powershell", "-EncodedCommand", "ZQBjAGgAbwA="],
    ];
    for parts in true_cases {
        let argv = to_argv(parts);
        assert!(
            is_inline_probe_command(&argv),
            "expected inline probe: {argv:?}"
        );
    }
    let false_cases: Vec<&[&str]> = vec![
        &["python", "train.py", "-c", "config.yaml"],
        &["python", "-m", "pytest", "-c", "pytest.ini"],
        &["python", "-u", "train.py", "-c", "config.yaml"],
        &["node", "app.js", "-e", "prod"],
        &["node", "app.js", "-p", "8080"],
        &["node", "--", "-e", "console.log(1)"],
        &["bash", "script.sh", "-c", "echo hi"],
        &["bash", "--", "-c", "echo hi"],
        &["bash", "/c"],
        &["sh", "/c"],
        &["bash", "-command", "train.sh"],
        &["pwsh", "/c"],
        &["cmd", "-c", "train.bat"],
        &["cmd", "-command", "train.bat"],
        &["cargo", "run", "-c", "dev"],
    ];
    for parts in false_cases {
        let argv = to_argv(parts);
        assert!(
            !is_inline_probe_command(&argv),
            "expected non-inline command: {argv:?}"
        );
    }
    assert!(!is_inline_probe_command(&[]));

    run_async(async {
        let temp = TempWorkspace::new("inline_probe_audit_skip")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"probe ok\n".to_vec())],
            Some(0),
            Some(8101),
        ));
        let auditor = Arc::new(PassingAuditorStub::new());
        let clock = Arc::new(FakeClock::new(1_700_000_950_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            clock,
            config,
        )?;

        let mut default_input = sample_submit_input("inline_probe_default", None);
        default_input.command = to_argv(&["python", "-c", "print(1)"]);
        default_input.run_audit = None;
        default_input.wait_secs = Some(0);
        let default_env = runtime
            .submit_experiment(RequestId::new("req_inline_1")?, default_input)
            .await;
        assert_eq!(default_env.status, EnvelopeStatus::Ok);
        let default_data = default_env.data.ok_or("missing inline default data")?;
        assert!(default_data.audit_summary.is_none());
        assert_eq!(auditor.call_count(), 0);
        let _ = runtime.wait_for_experiment(&default_data.exp_id).await?;

        let mut explicit_input = sample_submit_input("inline_probe_explicit", None);
        explicit_input.command = to_argv(&["python", "-c", "print(2)"]);
        explicit_input.run_audit = Some(true);
        explicit_input.wait_secs = Some(0);
        let explicit_env = runtime
            .submit_experiment(RequestId::new("req_inline_2")?, explicit_input)
            .await;
        assert_eq!(explicit_env.status, EnvelopeStatus::Ok);
        let explicit_data = explicit_env.data.ok_or("missing inline explicit data")?;
        assert_eq!(
            explicit_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        assert_eq!(auditor.call_count(), 1);
        let _ = runtime.wait_for_experiment(&explicit_data.exp_id).await?;
        Ok::<(), Box<dyn Error>>(())
    })??;

    run_async(async {
        let temp = TempWorkspace::new("inline_probe_require_audit")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"probe ok\n".to_vec())],
            Some(0),
            Some(8102),
        ));
        let auditor = Arc::new(PassingAuditorStub::new());
        let clock = Arc::new(FakeClock::new(1_700_000_951_000));
        let config = make_config(temp.path.clone(), true, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            clock,
            config,
        )?;
        let mut input = sample_submit_input("inline_probe_required", None);
        input.command = to_argv(&["python", "-c", "print(3)"]);
        input.run_audit = None;
        input.wait_secs = Some(0);
        let env = runtime
            .submit_experiment(RequestId::new("req_inline_required")?, input)
            .await;
        assert_eq!(env.status, EnvelopeStatus::Ok);
        let data = env.data.ok_or("missing inline required data")?;
        assert_eq!(
            data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        assert_eq!(auditor.call_count(), 1);
        let _ = runtime.wait_for_experiment(&data.exp_id).await?;
        Ok::<(), Box<dyn Error>>(())
    })??;
    Ok(())
}

#[test]
fn workspace_source_fingerprint_audit_cache_dedups_and_invalidates() -> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("audit_cache_fingerprint")?;
        let source_path = temp.path.join("train.py");
        std::fs::write(&source_path, "print('v1')\n")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"ok\n".to_vec())],
            Some(0),
            Some(8201),
        ));
        let auditor = Arc::new(PassingAuditorStub::new());
        let clock = Arc::new(FakeClock::new(1_700_001_000_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            clock,
            config,
        )?;

        let mut first_input = sample_submit_input("cache_first", None);
        first_input.run_audit = None;
        first_input.wait_secs = Some(0);
        let first_env = runtime
            .submit_experiment(RequestId::new("req_cache_1")?, first_input)
            .await;
        assert_eq!(first_env.status, EnvelopeStatus::Ok);
        let first_data = first_env.data.ok_or("missing first cache data")?;
        assert_eq!(
            first_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        assert!(!first_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 1);
        let _ = runtime.wait_for_experiment(&first_data.exp_id).await?;

        let mut second_input = sample_submit_input("cache_second", None);
        second_input.run_audit = None;
        second_input.wait_secs = Some(0);
        let second_env = runtime
            .submit_experiment(RequestId::new("req_cache_2")?, second_input)
            .await;
        assert_eq!(second_env.status, EnvelopeStatus::Ok);
        let second_data = second_env.data.ok_or("missing second cache data")?;
        assert!(second_data.audit_summary.is_none());
        assert!(second_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 1);
        let second_stored_audit = store
            .get_latest_audit(&second_data.exp_id)?
            .ok_or("missing cached persisted audit")?;
        assert_eq!(second_stored_audit.verdict, AuditVerdict::Pass);
        let _ = runtime.wait_for_experiment(&second_data.exp_id).await?;

        let mut explicit_input = sample_submit_input("cache_explicit", None);
        explicit_input.run_audit = Some(true);
        explicit_input.wait_secs = Some(0);
        let explicit_env = runtime
            .submit_experiment(RequestId::new("req_cache_3")?, explicit_input)
            .await;
        assert_eq!(explicit_env.status, EnvelopeStatus::Ok);
        let explicit_data = explicit_env.data.ok_or("missing explicit cache data")?;
        assert_eq!(
            explicit_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        assert_eq!(auditor.call_count(), 1);
        let _ = runtime.wait_for_experiment(&explicit_data.exp_id).await?;

        std::fs::write(&source_path, "print('v2 changed source fingerprint')\n")?;

        let mut changed_input = sample_submit_input("cache_changed", None);
        changed_input.run_audit = None;
        changed_input.wait_secs = Some(0);
        let changed_env = runtime
            .submit_experiment(RequestId::new("req_cache_4")?, changed_input)
            .await;
        assert_eq!(changed_env.status, EnvelopeStatus::Ok);
        let changed_data = changed_env.data.ok_or("missing changed cache data")?;
        assert!(changed_data.audit_summary.is_none());
        assert!(changed_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 2);
        let changed_stored_audit = store
            .get_latest_audit(&changed_data.exp_id)?
            .ok_or("missing changed persisted audit")?;
        assert_eq!(changed_stored_audit.verdict, AuditVerdict::Pass);
        let _ = runtime.wait_for_experiment(&changed_data.exp_id).await?;
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn audit_findings_signature_is_canonical_and_boundary_safe() {
    let base_findings = vec![
        audit_finding("B_RULE", AuditSeverity::Warning, "beta"),
        audit_finding("A_RULE", AuditSeverity::Critical, "alpha"),
        audit_finding("C_RULE", AuditSeverity::Info, "gamma"),
    ];
    let mut permuted_findings = base_findings.clone();
    permuted_findings.reverse();
    let base = audit_summary_with(AuditVerdict::Warn, 3, base_findings.clone());
    let permuted = audit_summary_with(AuditVerdict::Warn, 3, permuted_findings);
    assert_eq!(
        audit_findings_signature(&base),
        audit_findings_signature(&permuted)
    );
    let changed_verdict = audit_summary_with(AuditVerdict::Pass, 3, base_findings.clone());
    assert_ne!(
        audit_findings_signature(&base),
        audit_findings_signature(&changed_verdict)
    );
    let changed_total = audit_summary_with(AuditVerdict::Warn, 4, base_findings.clone());
    assert_ne!(
        audit_findings_signature(&base),
        audit_findings_signature(&changed_total)
    );
    let mut changed_finding = base_findings.clone();
    changed_finding[0] = audit_finding("B_RULE", AuditSeverity::Warning, "beta changed");
    let changed = audit_summary_with(AuditVerdict::Warn, 3, changed_finding);
    assert_ne!(
        audit_findings_signature(&base),
        audit_findings_signature(&changed)
    );
    let boundary_left = audit_summary_with(
        AuditVerdict::Warn,
        2,
        vec![
            audit_finding("AB", AuditSeverity::Info, "C"),
            audit_finding("D", AuditSeverity::Info, "E"),
        ],
    );
    let boundary_right = audit_summary_with(
        AuditVerdict::Warn,
        2,
        vec![
            audit_finding("A", AuditSeverity::Info, "BC"),
            audit_finding("D", AuditSeverity::Info, "E"),
        ],
    );
    assert_ne!(
        audit_findings_signature(&boundary_left),
        audit_findings_signature(&boundary_right)
    );
    let mut degraded_a = base.clone();
    degraded_a.degraded_reason = Some("reason_a".to_owned());
    let mut degraded_b = base.clone();
    degraded_b.degraded_reason = Some("reason_b".to_owned());
    let mut degraded_empty = base.clone();
    degraded_empty.degraded_reason = Some(String::new());
    assert_ne!(
        audit_findings_signature(&base),
        audit_findings_signature(&degraded_a)
    );
    assert_ne!(
        audit_findings_signature(&degraded_a),
        audit_findings_signature(&degraded_b)
    );
    assert_ne!(
        audit_findings_signature(&base),
        audit_findings_signature(&degraded_empty)
    );
}

#[test]
fn findings_signature_dedup_survives_source_edits_and_emits_changed_findings()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("audit_sig_source_edits")?;
        let source_path = temp.path.join("train.py");
        std::fs::write(&source_path, "print('v1')\n")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"ok\n".to_vec())],
            Some(0),
            Some(8501),
        ));
        let original_findings = vec![
            audit_finding("R_2", AuditSeverity::Warning, "second finding"),
            audit_finding("R_1", AuditSeverity::Critical, "first finding"),
            audit_finding("R_3", AuditSeverity::Info, "third finding"),
        ];
        let mut permuted_findings = original_findings.clone();
        permuted_findings.reverse();
        let mut changed_findings = original_findings.clone();
        changed_findings[0] = audit_finding("R_2", AuditSeverity::Critical, "second changed");
        let auditor = Arc::new(SequencedAuditor::new(vec![
            audit_summary_with(AuditVerdict::Warn, 3, original_findings),
            audit_summary_with(AuditVerdict::Warn, 3, permuted_findings),
            audit_summary_with(AuditVerdict::Warn, 3, changed_findings),
        ]));
        let clock = Arc::new(FakeClock::new(1_700_002_000_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            clock,
            config,
        )?;
        let first_fp = compute_workspace_source_fingerprint(&temp.path)
            .ok_or("missing initial workspace fingerprint")?
            .0;

        let mut first_input = sample_submit_input("sig_first", None);
        first_input.run_audit = None;
        first_input.wait_secs = Some(0);
        let first_env = runtime
            .submit_experiment(RequestId::new("req_sig_1")?, first_input)
            .await;
        assert_eq!(first_env.status, EnvelopeStatus::Ok);
        let first_data = first_env.data.ok_or("missing first signature data")?;
        let first_audit = first_data
            .audit_summary
            .as_ref()
            .ok_or("missing first audit summary")?;
        assert_eq!(first_audit.verdict, AuditVerdict::Warn);
        assert_eq!(first_audit.findings_total, 3);
        assert!(!first_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 1);
        let _ = runtime.wait_for_experiment(&first_data.exp_id).await?;

        std::fs::write(
            &source_path,
            "print('v2 edited while findings stay identical after canonical sort')\n",
        )?;
        let second_fp = compute_workspace_source_fingerprint(&temp.path)
            .ok_or("missing second workspace fingerprint")?
            .0;
        assert_ne!(first_fp, second_fp);

        let mut second_input = sample_submit_input("sig_second", None);
        second_input.run_audit = None;
        second_input.wait_secs = Some(0);
        let second_env = runtime
            .submit_experiment(RequestId::new("req_sig_2")?, second_input)
            .await;
        assert_eq!(second_env.status, EnvelopeStatus::Ok);
        let second_data = second_env.data.ok_or("missing second signature data")?;
        assert!(second_data.audit_summary.is_none());
        assert!(second_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 2);
        let second_stored = store
            .get_latest_audit(&second_data.exp_id)?
            .ok_or("missing second persisted audit")?;
        assert_eq!(second_stored.verdict, AuditVerdict::Warn);
        assert_eq!(second_stored.findings_total, 3);
        let _ = runtime.wait_for_experiment(&second_data.exp_id).await?;

        std::fs::write(
            &source_path,
            "print('v3 edited again to force a changed findings set on fresh audit')\n",
        )?;
        let third_fp = compute_workspace_source_fingerprint(&temp.path)
            .ok_or("missing third workspace fingerprint")?
            .0;
        assert_ne!(second_fp, third_fp);

        let mut third_input = sample_submit_input("sig_third", None);
        third_input.run_audit = None;
        third_input.wait_secs = Some(0);
        let third_env = runtime
            .submit_experiment(RequestId::new("req_sig_3")?, third_input)
            .await;
        assert_eq!(third_env.status, EnvelopeStatus::Ok);
        let third_data = third_env.data.ok_or("missing third signature data")?;
        let third_audit = third_data
            .audit_summary
            .as_ref()
            .ok_or("missing changed audit summary")?;
        assert_eq!(third_audit.verdict, AuditVerdict::Warn);
        assert_eq!(third_audit.findings[0].severity, AuditSeverity::Critical);
        assert_eq!(third_audit.findings[0].summary, "second changed");
        assert!(!third_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 3);
        let _ = runtime.wait_for_experiment(&third_data.exp_id).await?;
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn fail_audit_clears_emitted_signature_and_recovered_pass_emits_again() -> Result<(), Box<dyn Error>>
{
    run_async(async {
        let temp = TempWorkspace::new("audit_sig_fail_recovery")?;
        let source_path = temp.path.join("train.py");
        std::fs::write(&source_path, "print('v1')\n")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"ok\n".to_vec())],
            Some(0),
            Some(8502),
        ));
        let auditor = Arc::new(SwitchableAuditorStub::new(SwitchableAuditMode::Pass));
        let clock = Arc::new(FakeClock::new(1_700_002_010_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            clock,
            config,
        )?;

        let mut first_input = sample_submit_input("sig_pass_one", None);
        first_input.run_audit = None;
        first_input.wait_secs = Some(0);
        let first_env = runtime
            .submit_experiment(RequestId::new("req_sig_fail_1")?, first_input)
            .await;
        assert_eq!(first_env.status, EnvelopeStatus::Ok);
        let first_data = first_env.data.ok_or("missing first pass data")?;
        assert_eq!(
            first_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        assert_eq!(auditor.call_count(), 1);
        let _ = runtime.wait_for_experiment(&first_data.exp_id).await?;

        std::fs::write(
            &source_path,
            "print('v2 fail transition invalidates fingerprint cache')\n",
        )?;
        auditor.set_mode(SwitchableAuditMode::Fail("missing_repro_seed".to_owned()));
        let mut second_input = sample_submit_input("sig_pass_one_fail", None);
        second_input.run_audit = None;
        second_input.wait_secs = Some(0);
        let second_env = runtime
            .submit_experiment(RequestId::new("req_sig_fail_2")?, second_input)
            .await;
        assert_eq!(second_env.status, EnvelopeStatus::Degraded);
        let second_data = second_env.data.ok_or("missing fail data")?;
        assert_eq!(
            second_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Fail)
        );
        assert!(!second_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 2);
        let _ = runtime.wait_for_experiment(&second_data.exp_id).await?;

        std::fs::write(
            &source_path,
            "print('v3 recovered pass invalidates fingerprint cache again')\n",
        )?;
        auditor.set_mode(SwitchableAuditMode::Pass);
        let mut third_input = sample_submit_input("sig_pass_one_recovered", None);
        third_input.run_audit = None;
        third_input.wait_secs = Some(0);
        let third_env = runtime
            .submit_experiment(RequestId::new("req_sig_fail_3")?, third_input)
            .await;
        assert_eq!(third_env.status, EnvelopeStatus::Ok);
        let third_data = third_env.data.ok_or("missing recovered pass data")?;
        assert_eq!(
            third_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        assert!(!third_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 3);
        let _ = runtime.wait_for_experiment(&third_data.exp_id).await?;

        let mut fourth_input = sample_submit_input("sig_pass_one_cached", None);
        fourth_input.run_audit = None;
        fourth_input.wait_secs = Some(0);
        let fourth_env = runtime
            .submit_experiment(RequestId::new("req_sig_fail_4")?, fourth_input)
            .await;
        assert_eq!(fourth_env.status, EnvelopeStatus::Ok);
        let fourth_data = fourth_env.data.ok_or("missing cached pass data")?;
        assert!(fourth_data.audit_summary.is_none());
        assert!(fourth_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 3);
        let _ = runtime.wait_for_experiment(&fourth_data.exp_id).await?;
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn retry_fail_clears_emitted_signature_so_recovered_pass_submit_emits() -> Result<(), Box<dyn Error>>
{
    run_async(async {
        let temp = TempWorkspace::new("audit_sig_retry_fail_clear")?;
        let source_path = temp.path.join("train.py");
        std::fs::write(&source_path, "print('v1')\n")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"failed run\n".to_vec())],
            Some(1),
            Some(8601),
        ));
        let auditor = Arc::new(SwitchableAuditorStub::new(SwitchableAuditMode::Pass));
        let clock = Arc::new(FakeClock::new(1_700_002_100_000));
        let config = make_config(temp.path.clone(), true, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            clock,
            config,
        )?;

        let mut first_input = sample_submit_input("retry_fail_clear_first", None);
        first_input.run_audit = None;
        first_input.wait_secs = Some(0);
        let first_env = runtime
            .submit_experiment(RequestId::new("req_retry_fail_clear_1")?, first_input)
            .await;
        assert_eq!(first_env.status, EnvelopeStatus::Ok);
        let first_data = first_env
            .data
            .ok_or("missing retry fail clear first data")?;
        assert_eq!(
            first_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        assert_eq!(auditor.call_count(), 1);
        let first_id = first_data.exp_id;
        let first_done = runtime.wait_for_experiment(&first_id).await?;
        assert_eq!(first_done.status, ExperimentStatus::Failed);

        std::fs::write(
            &source_path,
            "print('v2 retry fail invalidates cached pass fingerprint')\n",
        )?;
        auditor.set_mode(SwitchableAuditMode::Fail("missing_repro_seed".to_owned()));
        let retry_env = runtime
            .control_experiment(
                RequestId::new("req_retry_fail_clear_retry")?,
                ExpControlInput {
                    action: ControlAction::Retry,
                    exp_id: Some(first_id),
                    reason: Some("audit_now_fails".to_owned()),
                    wait_secs: Some(0),
                },
            )
            .await;
        assert_eq!(retry_env.status, EnvelopeStatus::Degraded);
        let retry_data = retry_env
            .data
            .ok_or("missing retry fail clear retry data")?;
        assert_eq!(
            retry_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Fail)
        );
        assert_eq!(auditor.call_count(), 2);
        let retry_exp_id = retry_data
            .new_exp_id
            .ok_or("missing retry fail clear new exp id")?;
        let retry_done = runtime.wait_for_experiment(&retry_exp_id).await?;
        assert_eq!(retry_done.status, ExperimentStatus::Failed);

        std::fs::write(
            &source_path,
            "print('v3 submit pass after retry fail must emit fresh audit')\n",
        )?;
        auditor.set_mode(SwitchableAuditMode::Pass);
        let mut third_input = sample_submit_input("retry_fail_clear_third", None);
        third_input.run_audit = None;
        third_input.wait_secs = Some(0);
        let third_env = runtime
            .submit_experiment(RequestId::new("req_retry_fail_clear_3")?, third_input)
            .await;
        assert_eq!(third_env.status, EnvelopeStatus::Ok);
        let third_data = third_env
            .data
            .ok_or("missing retry fail clear third data")?;
        assert_eq!(
            third_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        assert!(!third_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 3);
        let _ = runtime.wait_for_experiment(&third_data.exp_id).await?;
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn retry_warn_updates_emitted_signature_so_reverted_warn_submit_emits() -> Result<(), Box<dyn Error>>
{
    run_async(async {
        let temp = TempWorkspace::new("audit_sig_retry_warn_update")?;
        let source_path = temp.path.join("train.py");
        std::fs::write(&source_path, "print('w1')\n")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"failed run\n".to_vec())],
            Some(1),
            Some(8602),
        ));
        let warn_one = audit_summary_with(
            AuditVerdict::Warn,
            1,
            vec![audit_finding("W_1", AuditSeverity::Warning, "warning one")],
        );
        let warn_two = audit_summary_with(
            AuditVerdict::Warn,
            1,
            vec![audit_finding("W_1", AuditSeverity::Warning, "warning two")],
        );
        let auditor = Arc::new(SequencedAuditor::new(vec![
            warn_one.clone(),
            warn_two,
            warn_one,
        ]));
        let clock = Arc::new(FakeClock::new(1_700_002_110_000));
        let config = make_config(temp.path.clone(), true, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            clock,
            config,
        )?;

        let mut first_input = sample_submit_input("retry_warn_update_first", None);
        first_input.run_audit = None;
        first_input.wait_secs = Some(0);
        let first_env = runtime
            .submit_experiment(RequestId::new("req_retry_warn_update_1")?, first_input)
            .await;
        assert_eq!(first_env.status, EnvelopeStatus::Ok);
        let first_data = first_env
            .data
            .ok_or("missing retry warn update first data")?;
        let first_audit = first_data
            .audit_summary
            .as_ref()
            .ok_or("missing retry warn update first audit")?;
        assert_eq!(first_audit.verdict, AuditVerdict::Warn);
        assert_eq!(first_audit.findings[0].summary, "warning one");
        assert_eq!(auditor.call_count(), 1);
        let first_id = first_data.exp_id;
        let first_done = runtime.wait_for_experiment(&first_id).await?;
        assert_eq!(first_done.status, ExperimentStatus::Failed);

        std::fs::write(
            &source_path,
            "print('w2 retry emits a different warning findings set')\n",
        )?;
        let retry_env = runtime
            .control_experiment(
                RequestId::new("req_retry_warn_update_retry")?,
                ExpControlInput {
                    action: ControlAction::Retry,
                    exp_id: Some(first_id),
                    reason: Some("retry_warn_changes".to_owned()),
                    wait_secs: Some(0),
                },
            )
            .await;
        assert_eq!(retry_env.status, EnvelopeStatus::Ok);
        let retry_data = retry_env
            .data
            .ok_or("missing retry warn update retry data")?;
        let retry_audit = retry_data
            .audit_summary
            .as_ref()
            .ok_or("missing retry warn update retry audit")?;
        assert_eq!(retry_audit.verdict, AuditVerdict::Warn);
        assert_eq!(retry_audit.findings[0].summary, "warning two");
        assert_eq!(auditor.call_count(), 2);
        let retry_exp_id = retry_data
            .new_exp_id
            .ok_or("missing retry warn update new exp id")?;
        let retry_done = runtime.wait_for_experiment(&retry_exp_id).await?;
        assert_eq!(retry_done.status, ExperimentStatus::Failed);

        std::fs::write(
            &source_path,
            "print('w1 reverted findings must emit instead of matching stale signature')\n",
        )?;
        let mut third_input = sample_submit_input("retry_warn_update_third", None);
        third_input.run_audit = None;
        third_input.wait_secs = Some(0);
        let third_env = runtime
            .submit_experiment(RequestId::new("req_retry_warn_update_3")?, third_input)
            .await;
        assert_eq!(third_env.status, EnvelopeStatus::Ok);
        let third_data = third_env
            .data
            .ok_or("missing retry warn update third data")?;
        let third_audit = third_data
            .audit_summary
            .as_ref()
            .ok_or("missing retry warn update third audit")?;
        assert_eq!(third_audit.verdict, AuditVerdict::Warn);
        assert_eq!(third_audit.findings[0].summary, "warning one");
        assert!(!third_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 3);
        let _ = runtime.wait_for_experiment(&third_data.exp_id).await?;
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn auditor_unavailable_error_clears_emitted_signature_for_submit_and_retry()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("audit_sig_unavail_submit")?;
        let source_path = temp.path.join("train.py");
        std::fs::write(&source_path, "print('v1')\n")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"ok\n".to_vec())],
            Some(0),
            Some(8603),
        ));
        let auditor = Arc::new(SwitchableAuditorStub::new(SwitchableAuditMode::Pass));
        let clock = Arc::new(FakeClock::new(1_700_002_120_000));
        let config = make_config(temp.path.clone(), true, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            Arc::clone(&clock) as Arc<dyn siftrun_core::Clock>,
            config,
        )?;

        let mut first_input = sample_submit_input("unavail_submit_first", None);
        first_input.run_audit = None;
        first_input.wait_secs = Some(0);
        let first_env = runtime
            .submit_experiment(RequestId::new("req_unavail_submit_1")?, first_input)
            .await;
        assert_eq!(first_env.status, EnvelopeStatus::Ok);
        let first_data = first_env.data.ok_or("missing unavail submit first data")?;
        assert_eq!(
            first_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        assert_eq!(auditor.call_count(), 1);
        let _ = runtime.wait_for_experiment(&first_data.exp_id).await?;

        std::fs::write(
            &source_path,
            "print('v2 unavailable submit invalidates cached fingerprint')\n",
        )?;
        auditor.set_mode(SwitchableAuditMode::Unavailable(
            "binary_not_found".to_owned(),
        ));
        let mut second_input = sample_submit_input("unavail_submit_second", None);
        second_input.run_audit = None;
        second_input.wait_secs = Some(0);
        let second_env = runtime
            .submit_experiment(RequestId::new("req_unavail_submit_2")?, second_input)
            .await;
        assert_eq!(second_env.status, EnvelopeStatus::Error);
        assert!(second_env.data.is_none());
        assert_eq!(
            second_env.error.as_ref().map(|e| e.code),
            Some(ErrorCode::AuditorUnavailable)
        );
        assert_eq!(auditor.call_count(), 2);

        std::fs::write(
            &source_path,
            "print('v3 recovered pass submit must emit fresh audit')\n",
        )?;
        auditor.set_mode(SwitchableAuditMode::Pass);
        clock.advance(100);
        let mut third_input = sample_submit_input("unavail_submit_third", None);
        third_input.run_audit = None;
        third_input.wait_secs = Some(0);
        let third_env = runtime
            .submit_experiment(RequestId::new("req_unavail_submit_3")?, third_input)
            .await;
        assert_eq!(third_env.status, EnvelopeStatus::Ok);
        let third_data = third_env.data.ok_or("missing unavail submit third data")?;
        assert_eq!(
            third_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        assert!(!third_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 3);
        let _ = runtime.wait_for_experiment(&third_data.exp_id).await?;
        Ok::<(), Box<dyn Error>>(())
    })??;

    run_async(async {
        let temp = TempWorkspace::new("audit_sig_unavail_retry")?;
        let source_path = temp.path.join("train.py");
        std::fs::write(&source_path, "print('r1')\n")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"failed run\n".to_vec())],
            Some(1),
            Some(8604),
        ));
        let auditor = Arc::new(SwitchableAuditorStub::new(SwitchableAuditMode::Pass));
        let clock = Arc::new(FakeClock::new(1_700_002_130_000));
        let config = make_config(temp.path.clone(), true, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            Arc::clone(&clock) as Arc<dyn siftrun_core::Clock>,
            config,
        )?;

        let mut first_input = sample_submit_input("unavail_retry_first", None);
        first_input.run_audit = None;
        first_input.wait_secs = Some(0);
        let first_env = runtime
            .submit_experiment(RequestId::new("req_unavail_retry_1")?, first_input)
            .await;
        assert_eq!(first_env.status, EnvelopeStatus::Ok);
        let first_data = first_env.data.ok_or("missing unavail retry first data")?;
        assert_eq!(
            first_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        assert_eq!(auditor.call_count(), 1);
        let first_id = first_data.exp_id;
        let first_done = runtime.wait_for_experiment(&first_id).await?;
        assert_eq!(first_done.status, ExperimentStatus::Failed);

        std::fs::write(
            &source_path,
            "print('r2 unavailable retry invalidates cached fingerprint')\n",
        )?;
        auditor.set_mode(SwitchableAuditMode::Unavailable(
            "binary_not_found".to_owned(),
        ));
        let retry_env = runtime
            .control_experiment(
                RequestId::new("req_unavail_retry_unavailable")?,
                ExpControlInput {
                    action: ControlAction::Retry,
                    exp_id: Some(first_id),
                    reason: Some("retry_auditor_unavailable".to_owned()),
                    wait_secs: Some(0),
                },
            )
            .await;
        assert_eq!(retry_env.status, EnvelopeStatus::Error);
        assert!(retry_env.data.is_none());
        assert_eq!(
            retry_env.error.as_ref().map(|e| e.code),
            Some(ErrorCode::AuditorUnavailable)
        );
        assert_eq!(auditor.call_count(), 2);

        std::fs::write(
            &source_path,
            "print('r3 recovered pass submit after unavailable retry must emit fresh audit')\n",
        )?;
        auditor.set_mode(SwitchableAuditMode::Pass);
        clock.advance(100);
        let mut second_input = sample_submit_input("unavail_retry_second", None);
        second_input.run_audit = None;
        second_input.wait_secs = Some(0);
        let second_env = runtime
            .submit_experiment(RequestId::new("req_unavail_retry_2")?, second_input)
            .await;
        assert_eq!(second_env.status, EnvelopeStatus::Ok);
        let second_data = second_env.data.ok_or("missing unavail retry second data")?;
        assert_eq!(
            second_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        assert!(!second_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 3);
        let _ = runtime.wait_for_experiment(&second_data.exp_id).await?;
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn concurrent_implicit_submits_singleflight_audit_and_emit_identical_findings_once()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("audit_sig_concurrent")?;
        let source_path = temp.path.join("train.py");
        std::fs::write(&source_path, "print('concurrent v1')\n")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"ok\n".to_vec())],
            Some(0),
            Some(8503),
        ));
        let auditor = Arc::new(ConcurrentSameFindingsAuditor::new());
        let clock = Arc::new(FakeClock::new(1_700_002_020_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = Arc::new(WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            clock,
            config,
        )?);
        let first_request = RequestId::new("req_sig_concurrent_1")?;
        let second_request = RequestId::new("req_sig_concurrent_2")?;
        let mut first_input = sample_submit_input("sig_concurrent_first", None);
        first_input.run_audit = None;
        first_input.wait_secs = Some(0);
        let mut second_input = sample_submit_input("sig_concurrent_second", None);
        second_input.run_audit = None;
        second_input.wait_secs = Some(0);
        let runtime_first = Arc::clone(&runtime);
        let first_task = tokio::spawn(async move {
            runtime_first
                .submit_experiment(first_request, first_input)
                .await
        });
        let runtime_second = Arc::clone(&runtime);
        let second_task = tokio::spawn(async move {
            runtime_second
                .submit_experiment(second_request, second_input)
                .await
        });
        auditor.wait_until_entered().await;
        tokio::task::yield_now().await;
        auditor.release_audit();
        let first_env = first_task
            .await
            .map_err(|err| std::io::Error::other(err.to_string()))?;
        let second_env = second_task
            .await
            .map_err(|err| std::io::Error::other(err.to_string()))?;
        assert_eq!(first_env.status, EnvelopeStatus::Ok);
        assert_eq!(second_env.status, EnvelopeStatus::Ok);
        let first_data = first_env.data.ok_or("missing concurrent first data")?;
        let second_data = second_env.data.ok_or("missing concurrent second data")?;
        assert_eq!(auditor.call_count(), 1);
        assert_eq!(
            first_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Warn)
        );
        assert!(second_data.audit_summary.is_none());
        assert!(!first_data.next_hint.contains("audit unchanged"));
        assert!(second_data.next_hint.contains("audit unchanged"));
        let _ = runtime.wait_for_experiment(&first_data.exp_id).await?;
        let _ = runtime.wait_for_experiment(&second_data.exp_id).await?;
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn status_omits_delivered_audit_on_immediate_and_terminal_polls_while_keeping_summary()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("status_poll_audit_omit")?;
        let store = Arc::new(InMemoryStore::new());
        let emitted = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let executor = Arc::new(FakeExecutor::emit_then_wait_for_release(
            vec![(LogStream::Stdout, b"step=7 loss=0.55\n".to_vec())],
            Arc::clone(&emitted),
            Arc::clone(&release),
            Some(0),
            8504,
        ));
        let clock = Arc::new(FakeClock::new(1_700_002_030_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let mut submit_input = sample_submit_input("status_poll_running", None);
        submit_input.run_audit = None;
        submit_input.wait_secs = Some(1);
        let submit_env = runtime
            .submit_experiment(RequestId::new("req_status_poll_submit")?, submit_input)
            .await;
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let submit_data = submit_env.data.ok_or("missing status poll submit data")?;
        assert_eq!(submit_data.status, ExperimentStatus::Running);
        assert_eq!(
            submit_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        let exp_id = submit_data.exp_id;

        let running_wait_env = runtime
            .control_experiment(
                RequestId::new("req_status_poll_running_wait")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id.clone()),
                    reason: None,
                    wait_secs: Some(1),
                },
            )
            .await;
        assert_eq!(running_wait_env.status, EnvelopeStatus::Ok);
        let running_wait_data = running_wait_env
            .data
            .ok_or("missing running status wait data")?;
        assert_eq!(
            running_wait_data.current_status,
            Some(ExperimentStatus::Running)
        );
        assert!(running_wait_data.audit_summary.is_none());

        let running_nowait_env = runtime
            .control_experiment(
                RequestId::new("req_status_poll_running_nowait")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id.clone()),
                    reason: None,
                    wait_secs: Some(0),
                },
            )
            .await;
        assert_eq!(running_nowait_env.status, EnvelopeStatus::Ok);
        let running_nowait_data = running_nowait_env
            .data
            .ok_or("missing running status nowait data")?;
        assert_eq!(
            running_nowait_data.current_status,
            Some(ExperimentStatus::Running)
        );
        assert!(running_nowait_data.audit_summary.is_none());

        release.notify_waiters();
        let finished = runtime.wait_for_experiment(&exp_id).await?;
        assert_eq!(finished.status, ExperimentStatus::Succeeded);

        let terminal_wait_env = runtime
            .control_experiment(
                RequestId::new("req_status_poll_terminal_wait")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id),
                    reason: None,
                    wait_secs: Some(5),
                },
            )
            .await;
        assert_eq!(terminal_wait_env.status, EnvelopeStatus::Ok);
        let terminal_wait_data = terminal_wait_env
            .data
            .ok_or("missing terminal status wait data")?;
        assert_eq!(
            terminal_wait_data.current_status,
            Some(ExperimentStatus::Succeeded)
        );
        assert!(terminal_wait_data.audit_summary.is_none());
        assert!(terminal_wait_data.summary.is_some());
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn workspace_status_runtime_env_probe_is_optional_cached_and_bounded() -> Result<(), Box<dyn Error>>
{
    run_async(async {
        let temp = TempWorkspace::new("workspace_runtime_env_probe")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(8301)));
        let clock = Arc::new(FakeClock::new(1_700_001_100_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let none_env = runtime
            .workspace_status(
                RequestId::new("req_env_none")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: None,
                    include_artifacts_tree: None,
                    include_repro_brief: None,
                    include_gpu_live: None,
                },
            )
            .await;
        assert_eq!(none_env.status, EnvelopeStatus::Ok);
        let none_data = none_env.data.ok_or("missing workspace status none data")?;
        assert!(none_data.runtime_env.is_none());

        let false_env = runtime
            .workspace_status(
                RequestId::new("req_env_false")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: Some(false),
                    include_artifacts_tree: None,
                    include_repro_brief: None,
                    include_gpu_live: None,
                },
            )
            .await;
        assert_eq!(false_env.status, EnvelopeStatus::Ok);
        let false_data = false_env
            .data
            .ok_or("missing workspace status false data")?;
        assert!(false_data.runtime_env.is_none());

        let probe_json = runtime
            .workspace_status_json(
                RequestId::new("req_env_true")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: Some(true),
                    include_artifacts_tree: None,
                    include_repro_brief: None,
                    include_gpu_live: None,
                },
            )
            .await;
        assert!(probe_json.len() <= MAX_ENVELOPE_BYTES);
        let probe_env: ResponseEnvelope<WorkspaceStatusData> =
            serde_json::from_str(probe_json.as_str())?;
        assert_eq!(probe_env.status, EnvelopeStatus::Ok);
        assert!(!probe_env.truncated);
        let probe_data = probe_env
            .data
            .ok_or("missing workspace status probe data")?;
        let first_snapshot = probe_data
            .runtime_env
            .ok_or("missing runtime_env snapshot")?;
        assert!(first_snapshot.python_version.is_some() || first_snapshot.probe_error.is_some());

        let second_env = runtime
            .workspace_status(
                RequestId::new("req_env_cached")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: Some(true),
                    include_artifacts_tree: None,
                    include_repro_brief: None,
                    include_gpu_live: None,
                },
            )
            .await;
        assert_eq!(second_env.status, EnvelopeStatus::Ok);
        let second_data = second_env
            .data
            .ok_or("missing workspace status cached data")?;
        assert_eq!(second_data.runtime_env, Some(first_snapshot));
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn unavailable_audit_is_not_cached_or_omitted_and_retry_reaudits() -> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("audit_unavailable_no_cache")?;
        let source_path = temp.path.join("train.py");
        std::fs::write(&source_path, "print('v1')\n")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(1), Some(8401)));
        let auditor = Arc::new(SwitchableAuditorStub::new(
            SwitchableAuditMode::Unavailable("binary_not_found".to_owned()),
        ));
        let clock = Arc::new(FakeClock::new(1_700_001_200_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            Arc::clone(&clock) as Arc<dyn siftrun_core::Clock>,
            config,
        )?;

        let mut first_input = sample_submit_input("unavail_first", None);
        first_input.run_audit = None;
        first_input.wait_secs = Some(0);
        let first_env = runtime
            .submit_experiment(RequestId::new("req_unavail_1")?, first_input)
            .await;
        assert_eq!(first_env.status, EnvelopeStatus::Degraded);
        let first_data = first_env.data.ok_or("missing unavail first data")?;
        assert_eq!(
            first_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Unavailable)
        );
        assert!(!first_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 1);
        let first_done = runtime.wait_for_experiment(&first_data.exp_id).await?;
        assert_eq!(first_done.status, ExperimentStatus::Failed);

        let mut second_input = sample_submit_input("unavail_second", None);
        second_input.run_audit = None;
        second_input.wait_secs = Some(0);
        let second_env = runtime
            .submit_experiment(RequestId::new("req_unavail_2")?, second_input)
            .await;
        assert_eq!(second_env.status, EnvelopeStatus::Degraded);
        let second_data = second_env.data.ok_or("missing unavail second data")?;
        assert_eq!(
            second_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Unavailable)
        );
        assert!(!second_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 2);
        let second_done = runtime.wait_for_experiment(&second_data.exp_id).await?;
        assert_eq!(second_done.status, ExperimentStatus::Failed);

        auditor.set_mode(SwitchableAuditMode::Pass);
        let retry_env = runtime
            .control_experiment(
                RequestId::new("req_unavail_retry")?,
                ExpControlInput {
                    action: ControlAction::Retry,
                    exp_id: Some(second_data.exp_id),
                    reason: None,
                    wait_secs: Some(0),
                },
            )
            .await;
        assert_eq!(retry_env.status, EnvelopeStatus::Ok);
        let retry_data = retry_env.data.ok_or("missing unavail retry data")?;
        assert_eq!(
            retry_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        assert_eq!(auditor.call_count(), 3);
        if let Some(new_exp_id) = retry_data.new_exp_id {
            let _ = runtime.wait_for_experiment(&new_exp_id).await?;
        }
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn non_blocking_fail_audit_is_cached_but_never_omitted() -> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("audit_fail_not_omitted")?;
        let source_path = temp.path.join("train.py");
        std::fs::write(&source_path, "print('v1')\n")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(8402)));
        let auditor = Arc::new(SwitchableAuditorStub::new(SwitchableAuditMode::Fail(
            "missing_repro_seed".to_owned(),
        )));
        let clock = Arc::new(FakeClock::new(1_700_001_300_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            clock,
            config,
        )?;

        let mut first_input = sample_submit_input("fail_first", None);
        first_input.run_audit = None;
        first_input.wait_secs = Some(0);
        let first_env = runtime
            .submit_experiment(RequestId::new("req_fail_1")?, first_input)
            .await;
        assert_eq!(first_env.status, EnvelopeStatus::Degraded);
        let first_data = first_env.data.ok_or("missing fail first data")?;
        assert_eq!(
            first_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Fail)
        );
        assert_eq!(auditor.call_count(), 1);
        let _ = runtime.wait_for_experiment(&first_data.exp_id).await?;

        let mut second_input = sample_submit_input("fail_second", None);
        second_input.run_audit = None;
        second_input.wait_secs = Some(0);
        let second_env = runtime
            .submit_experiment(RequestId::new("req_fail_2")?, second_input)
            .await;
        assert_eq!(second_env.status, EnvelopeStatus::Degraded);
        let second_data = second_env.data.ok_or("missing fail second data")?;
        assert_eq!(
            second_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Fail)
        );
        assert!(!second_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 1);
        let _ = runtime.wait_for_experiment(&second_data.exp_id).await?;
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn deep_non_excluded_subdir_returns_none_fingerprint_and_forces_reaudit()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("fingerprint_depth_fail_open")?;
        let source_path = temp.path.join("train.py");
        std::fs::write(&source_path, "print('v1')\n")?;
        assert!(compute_workspace_source_fingerprint(&temp.path).is_some());
        let deep_dir = temp
            .path
            .join("d1")
            .join("d2")
            .join("d3")
            .join("d4")
            .join("d5")
            .join("d6")
            .join("d7");
        std::fs::create_dir_all(&deep_dir)?;
        assert!(compute_workspace_source_fingerprint(&temp.path).is_none());

        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(8403)));
        let auditor = Arc::new(PassingAuditorStub::new());
        let clock = Arc::new(FakeClock::new(1_700_001_400_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            clock,
            config,
        )?;

        let mut first_input = sample_submit_input("deep_first", None);
        first_input.run_audit = None;
        first_input.wait_secs = Some(0);
        let first_env = runtime
            .submit_experiment(RequestId::new("req_deep_1")?, first_input)
            .await;
        assert_eq!(first_env.status, EnvelopeStatus::Ok);
        let first_data = first_env.data.ok_or("missing deep first data")?;
        assert_eq!(
            first_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        assert_eq!(auditor.call_count(), 1);
        let _ = runtime.wait_for_experiment(&first_data.exp_id).await?;

        let mut second_input = sample_submit_input("deep_second", None);
        second_input.run_audit = None;
        second_input.wait_secs = Some(0);
        let second_env = runtime
            .submit_experiment(RequestId::new("req_deep_2")?, second_input)
            .await;
        assert_eq!(second_env.status, EnvelopeStatus::Ok);
        let second_data = second_env.data.ok_or("missing deep second data")?;
        assert_eq!(
            second_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        assert!(!second_data.next_hint.contains("audit unchanged"));
        assert_eq!(auditor.call_count(), 2);
        let _ = runtime.wait_for_experiment(&second_data.exp_id).await?;
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn parse_runtime_env_probe_stdout_validates_clamps_and_bounds() -> Result<(), Box<dyn Error>> {
    let valid = serde_json::json!({
        "python_version": "3.12.10",
        "torch_version": format!("2.14.1+{}", "x".repeat(300)),
        "cuda_available": true,
        "gpu_name": format!("GPU-{}", "界".repeat(100)),
        "gpu_vram_mb": 22527,
        "bf16_supported": true,
        "triton_available": false,
        "probe_error": "e".repeat(300),
    });
    let snapshot = parse_runtime_env_probe_stdout(valid.to_string().as_bytes())
        .map_err(std::io::Error::other)?;
    assert_eq!(snapshot.python_version.as_deref(), Some("3.12.10"));
    let torch_version = snapshot.torch_version.ok_or("missing torch_version")?;
    assert!(torch_version.len() <= 128);
    let gpu_name = snapshot.gpu_name.ok_or("missing gpu_name")?;
    assert!(gpu_name.len() <= 128);
    assert!(gpu_name.starts_with("GPU-"));
    assert!(!gpu_name.contains('\u{FFFD}'));
    let probe_error = snapshot.probe_error.ok_or("missing probe_error")?;
    assert!(probe_error.len() <= 128);
    assert_eq!(snapshot.cuda_available, Some(true));
    assert_eq!(snapshot.gpu_vram_mb, Some(22527));
    assert_eq!(snapshot.bf16_supported, Some(true));
    assert_eq!(snapshot.triton_available, Some(false));

    let malformed = parse_runtime_env_probe_stdout(b"{not-json")
        .err()
        .ok_or("expected malformed json error")?;
    assert_eq!(malformed, "probe_invalid_json");
    let invalid_utf8 = parse_runtime_env_probe_stdout(&[0xff, 0xfe, 0xfd])
        .err()
        .ok_or("expected invalid utf8 error")?;
    assert_eq!(invalid_utf8, "probe_invalid_utf8");
    let oversized = vec![b' '; 8_193];
    let too_large = parse_runtime_env_probe_stdout(&oversized)
        .err()
        .ok_or("expected oversized error")?;
    assert_eq!(too_large, "probe_output_too_large");
    let missing_python = parse_runtime_env_probe_stdout(br#"{"torch_version":"2.0"}"#)
        .err()
        .ok_or("expected missing python_version error")?;
    assert_eq!(missing_python, "probe_missing_python_version");
    Ok(())
}

#[test]
fn status_suppresses_delivered_audit_and_emits_changed_fresh_fail_unavailable()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("status_audit_suppression")?;
        std::fs::write(temp.path.join("train.py"), "print('v1')\n")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"ok\n".to_vec())],
            Some(0),
            Some(8701),
        ));
        let auditor = Arc::new(SwitchableAuditorStub::new(SwitchableAuditMode::Pass));
        let clock = Arc::new(FakeClock::new(1_700_003_000_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            Arc::clone(&clock) as Arc<dyn siftrun_core::Clock>,
            config.clone(),
        )?;
        let mut submit_input = sample_submit_input("status_suppress_pass", None);
        submit_input.run_audit = None;
        submit_input.wait_secs = Some(0);
        let submit_env = runtime
            .submit_experiment(RequestId::new("req_status_suppress_submit")?, submit_input)
            .await;
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let submit_data = submit_env
            .data
            .ok_or("missing status suppression submit data")?;
        assert_eq!(
            submit_data.audit_summary.as_ref().map(|a| a.verdict),
            Some(AuditVerdict::Pass)
        );
        let exp_id = submit_data.exp_id;
        let _ = runtime.wait_for_experiment(&exp_id).await?;

        let status_immediate = runtime
            .control_experiment(
                RequestId::new("req_status_suppress_immediate")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id.clone()),
                    reason: None,
                    wait_secs: Some(0),
                },
            )
            .await;
        let status_immediate_data = status_immediate
            .data
            .ok_or("missing immediate suppressed status data")?;
        assert!(status_immediate_data.audit_summary.is_none());

        let status_terminal = runtime
            .control_experiment(
                RequestId::new("req_status_suppress_terminal")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id.clone()),
                    reason: None,
                    wait_secs: Some(1),
                },
            )
            .await;
        let status_terminal_data = status_terminal
            .data
            .ok_or("missing terminal suppressed status data")?;
        assert!(status_terminal_data.audit_summary.is_none());
        assert!(status_terminal_data.summary.is_some());

        let changed_summary = audit_summary_with(
            AuditVerdict::Warn,
            2,
            vec![
                audit_finding("R_CHANGED_1", AuditSeverity::Critical, "changed one"),
                audit_finding("R_CHANGED_2", AuditSeverity::Warning, "changed two"),
            ],
        );
        store.record_audit(&exp_id, &changed_summary, 1_700_003_000_100)?;
        let status_changed = runtime
            .control_experiment(
                RequestId::new("req_status_changed")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id.clone()),
                    reason: None,
                    wait_secs: Some(0),
                },
            )
            .await;
        let status_changed_data = status_changed.data.ok_or("missing changed status data")?;
        let changed_audit = status_changed_data
            .audit_summary
            .as_ref()
            .ok_or("changed findings must be emitted on status")?;
        assert_eq!(changed_audit.verdict, AuditVerdict::Warn);
        assert_eq!(changed_audit.findings_total, 2);

        let status_changed_repeat = runtime
            .control_experiment(
                RequestId::new("req_status_changed_repeat")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id.clone()),
                    reason: None,
                    wait_secs: Some(0),
                },
            )
            .await;
        let status_changed_repeat_data = status_changed_repeat
            .data
            .ok_or("missing changed repeat status data")?;
        assert!(status_changed_repeat_data.audit_summary.is_none());

        let fresh_runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::clone(&auditor) as Arc<dyn PaperAuditor>,
            Arc::clone(&clock) as Arc<dyn siftrun_core::Clock>,
            config,
        )?;
        let fresh_status = fresh_runtime
            .control_experiment(
                RequestId::new("req_status_fresh")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id.clone()),
                    reason: None,
                    wait_secs: Some(0),
                },
            )
            .await;
        let fresh_status_data = fresh_status.data.ok_or("missing fresh status data")?;
        let fresh_audit = fresh_status_data
            .audit_summary
            .as_ref()
            .ok_or("undelivered fresh-runtime status must emit audit")?;
        assert_eq!(fresh_audit.verdict, AuditVerdict::Warn);
        assert_eq!(fresh_audit.findings_total, 2);

        let fresh_repeat = fresh_runtime
            .control_experiment(
                RequestId::new("req_status_fresh_repeat")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id.clone()),
                    reason: None,
                    wait_secs: Some(0),
                },
            )
            .await;
        let fresh_repeat_data = fresh_repeat
            .data
            .ok_or("missing fresh repeat status data")?;
        assert!(fresh_repeat_data.audit_summary.is_none());

        let fail_summary = audit_summary_with(
            AuditVerdict::Fail,
            1,
            vec![audit_finding(
                "R_BLOCKING",
                AuditSeverity::Critical,
                "blocking failure",
            )],
        );
        store.record_audit(&exp_id, &fail_summary, 1_700_003_000_200)?;
        for request_tag in ["fail_first", "fail_second"] {
            let fail_status = fresh_runtime
                .control_experiment(
                    RequestId::new(format!("req_status_{request_tag}"))?,
                    ExpControlInput {
                        action: ControlAction::Status,
                        exp_id: Some(exp_id.clone()),
                        reason: None,
                        wait_secs: Some(0),
                    },
                )
                .await;
            let fail_data = fail_status.data.ok_or("missing fail status data")?;
            assert_eq!(
                fail_data.audit_summary.as_ref().map(|a| a.verdict),
                Some(AuditVerdict::Fail)
            );
        }

        let unavailable_summary = AuditSummary::unavailable("status_stub", "binary_missing", 3);
        store.record_audit(&exp_id, &unavailable_summary, 1_700_003_000_300)?;
        for request_tag in ["unavailable_first", "unavailable_second"] {
            let unavailable_status = fresh_runtime
                .control_experiment(
                    RequestId::new(format!("req_status_{request_tag}"))?,
                    ExpControlInput {
                        action: ControlAction::Status,
                        exp_id: Some(exp_id.clone()),
                        reason: None,
                        wait_secs: Some(0),
                    },
                )
                .await;
            let unavailable_data = unavailable_status
                .data
                .ok_or("missing unavailable status data")?;
            assert_eq!(
                unavailable_data.audit_summary.as_ref().map(|a| a.verdict),
                Some(AuditVerdict::Unavailable)
            );
        }
        Ok::<(), Box<dyn Error>>(())
    })?
}

fn seed_store_workspace_experiment(
    store: &InMemoryStore,
    workspace_id: &WorkspaceId,
    exp_id: &ExperimentId,
    now_ms: i64,
) -> Result<(), Box<dyn Error>> {
    store.ensure_workspace(&WorkspaceRecord {
        workspace_id: workspace_id.clone(),
        root_path: "phase_a_workspace".to_owned(),
        config_version: 1,
        created_at_ms: now_ms,
        updated_at_ms: now_ms,
    })?;
    store.create_experiment(&NewExperiment {
        exp_id: exp_id.clone(),
        workspace_id: workspace_id.clone(),
        name: "phase_a_run".to_owned(),
        idempotency_key: None,
        command: vec!["python".to_owned(), "train.py".to_owned()],
        cwd_rel: ".".to_owned(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 60,
        attempt_number: 1,
        parent_exp_id: None,
        created_at_ms: now_ms,
    })?;
    Ok(())
}

fn phase_a_artifact(
    path_rel: &str,
    change_kind: ArtifactChangeKind,
    is_text: bool,
    text_excerpt: Option<&str>,
) -> ArtifactEntry {
    ArtifactEntry {
        path_rel: path_rel.to_owned(),
        change_kind,
        size_bytes: 128,
        sha256: None,
        mtime_ms: Some(1_700_003_100_000),
        is_text,
        text_excerpt: text_excerpt.map(str::to_owned),
    }
}

#[test]
fn in_memory_store_phase_a_artifacts_and_bookmarks_match_contract() -> Result<(), Box<dyn Error>> {
    let store = InMemoryStore::new();
    let ws_a = WorkspaceId::new("ws_phase_a")?;
    let ws_b = WorkspaceId::new("ws_phase_b")?;
    let exp_a = ExperimentId::new("exp_phase_a_1")?;
    let exp_shared = ExperimentId::new("exp_phase_a_2")?;
    let exp_b = ExperimentId::new("exp_phase_b_1")?;
    seed_store_workspace_experiment(&store, &ws_a, &exp_a, 1_000)?;
    seed_store_workspace_experiment(&store, &ws_a, &exp_shared, 1_000)?;
    seed_store_workspace_experiment(&store, &ws_b, &exp_b, 1_000)?;

    let binary = phase_a_artifact(
        "runs\\exp_a\\weights.bin",
        ArtifactChangeKind::Created,
        false,
        Some("must be cleared"),
    );
    let text = phase_a_artifact(
        "runs/exp_a/log.txt",
        ArtifactChangeKind::Modified,
        true,
        Some("step=1 loss=0.42 SHARED_NEEDLE alpha"),
    );
    store.record_run_artifacts(&exp_a, &[binary, text], 1_000)?;
    let listed = store.list_run_artifacts(&exp_a, 10)?;
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0].path_rel, "runs/exp_a/log.txt");
    assert_eq!(listed[1].path_rel, "runs/exp_a/weights.bin");
    assert_eq!(listed[1].text_excerpt, None);

    let updated_text = phase_a_artifact(
        "runs/exp_a/log.txt",
        ArtifactChangeKind::Modified,
        true,
        Some("step=2 loss=0.20 SHARED_NEEDLE alpha"),
    );
    let mut updated_text = updated_text;
    updated_text.size_bytes = 256;
    store.record_run_artifacts(&exp_a, &[updated_text], 2_000)?;
    let listed_after_upsert = store.list_run_artifacts(&exp_a, 10)?;
    assert_eq!(listed_after_upsert.len(), 2);
    assert_eq!(listed_after_upsert[0].path_rel, "runs/exp_a/log.txt");
    assert_eq!(listed_after_upsert[0].size_bytes, 256);
    assert_eq!(
        listed_after_upsert[0].text_excerpt.as_deref(),
        Some("step=2 loss=0.20 SHARED_NEEDLE alpha")
    );

    let dup_created = phase_a_artifact(
        "runs/exp_a/dup.txt",
        ArtifactChangeKind::Created,
        true,
        Some("dup created"),
    );
    let dup_modified = phase_a_artifact(
        "runs/exp_a/dup.txt",
        ArtifactChangeKind::Modified,
        true,
        Some("dup modified"),
    );
    store.record_run_artifacts(&exp_a, &[dup_created], 4_000)?;
    store.record_run_artifacts(&exp_a, &[dup_modified], 4_000)?;
    let ordered = store.list_run_artifacts(&exp_a, 10)?;
    assert_eq!(ordered[0].path_rel, "runs/exp_a/dup.txt");
    assert_eq!(ordered[0].change_kind, ArtifactChangeKind::Modified);
    assert_eq!(ordered[1].change_kind, ArtifactChangeKind::Created);
    assert_eq!(ordered[2].path_rel, "runs/exp_a/log.txt");
    assert_eq!(ordered[3].path_rel, "runs/exp_a/weights.bin");
    assert!(store.list_run_artifacts(&exp_a, 0)?.is_empty());
    let one = store.list_run_artifacts(&exp_a, 1)?;
    assert_eq!(one.len(), 1);
    assert_eq!(one[0].change_kind, ArtifactChangeKind::Modified);

    let text_to_binary = phase_a_artifact(
        "runs/exp_a/classify.txt",
        ArtifactChangeKind::Present,
        true,
        Some("UNIQUE_OLD_EXCERPT_TOKEN"),
    );
    store.record_run_artifacts(&exp_a, &[text_to_binary], 5_000)?;
    assert_eq!(
        store
            .search_run_artifacts_fts(&ws_a, "UNIQUE_OLD_EXCERPT_TOKEN", 10)?
            .len(),
        1
    );
    let count_before_binary_upsert = store.list_run_artifacts(&exp_a, 10)?.len();
    let binary_upsert = phase_a_artifact(
        "runs/exp_a/classify.txt",
        ArtifactChangeKind::Present,
        false,
        Some("UNIQUE_OLD_EXCERPT_TOKEN retained attempt"),
    );
    let mut binary_upsert = binary_upsert;
    binary_upsert.size_bytes = 999;
    store.record_run_artifacts(&exp_a, &[binary_upsert], 6_000)?;
    assert_eq!(
        store.list_run_artifacts(&exp_a, 10)?.len(),
        count_before_binary_upsert
    );
    assert!(
        store
            .search_run_artifacts_fts(&ws_a, "UNIQUE_OLD_EXCERPT_TOKEN", 10)?
            .is_empty()
    );
    let listed_after_binary = store.list_run_artifacts(&exp_a, 10)?;
    assert_eq!(listed_after_binary[0].path_rel, "runs/exp_a/classify.txt");
    assert!(!listed_after_binary[0].is_text);
    assert_eq!(listed_after_binary[0].text_excerpt, None);
    assert_eq!(listed_after_binary[0].size_bytes, 999);

    let ws_b_artifact = phase_a_artifact(
        "runs/exp_b/train.py",
        ArtifactChangeKind::Present,
        true,
        Some("SHARED_NEEDLE beta"),
    );
    store.record_run_artifacts(&exp_b, &[ws_b_artifact], 3_000)?;
    let shared_a = phase_a_artifact(
        "runs/exp_a/shared.txt",
        ArtifactChangeKind::Present,
        true,
        Some("SHARED_NEEDLE gamma"),
    );
    store.record_run_artifacts(&exp_shared, &[shared_a], 3_000)?;

    let search_a = store.search_run_artifacts_fts(&ws_a, "shared_needle", 10)?;
    assert_eq!(search_a.len(), 2);
    assert!(
        search_a
            .iter()
            .all(|entry| entry.path_rel.starts_with("runs/exp_a/"))
    );
    let search_a_path = store.search_run_artifacts_fts(&ws_a, "runs/exp_a log", 10)?;
    assert_eq!(search_a_path.len(), 1);
    assert_eq!(search_a_path[0].path_rel, "runs/exp_a/log.txt");
    let search_b = store.search_run_artifacts_fts(&ws_b, "SHARED_NEEDLE", 10)?;
    assert_eq!(search_b.len(), 1);
    assert_eq!(search_b[0].path_rel, "runs/exp_b/train.py");
    assert!(store.search_run_artifacts_fts(&ws_a, "   ", 10)?.is_empty());
    assert!(
        store
            .search_run_artifacts_fts(&ws_a, "shared_needle", 0)?
            .is_empty()
    );
    assert!(
        store
            .search_run_artifacts_fts(&ws_a, "missing_token", 10)?
            .is_empty()
    );
    let limited = store.search_run_artifacts_fts(&ws_a, "shared_needle", 1)?;
    assert_eq!(limited.len(), 1);

    let mut bookmark = ReproBookmark {
        workspace_id: ws_a.clone(),
        exp_id: Some(exp_a.clone()),
        kind: ReproBookmarkKind::Pin,
        bookmark_key: "best_checkpoint".to_owned(),
        note: Some("first note".to_owned()),
        payload_json: "{\"step\":1}".to_owned(),
        created_at_ms: 10_000,
        updated_at_ms: 10_000,
    };
    let first_id = store.upsert_repro_bookmark(&bookmark)?;
    let mut bookmark_update = bookmark.clone();
    bookmark_update.note = Some("second note".to_owned());
    bookmark_update.payload_json = "{\"step\":2}".to_owned();
    bookmark_update.created_at_ms = 99_999;
    bookmark_update.updated_at_ms = 20_000;
    let second_id = store.upsert_repro_bookmark(&bookmark_update)?;
    assert_eq!(first_id, second_id);
    let bookmarks = store.list_repro_bookmarks(&ws_a, 10)?;
    assert_eq!(bookmarks.len(), 1);
    assert_eq!(bookmarks[0].note.as_deref(), Some("second note"));
    assert_eq!(bookmarks[0].payload_json, "{\"step\":2}");
    assert_eq!(bookmarks[0].created_at_ms, 10_000);
    assert_eq!(bookmarks[0].updated_at_ms, 20_000);

    let newer_bookmark = ReproBookmark {
        workspace_id: ws_a.clone(),
        exp_id: None,
        kind: ReproBookmarkKind::Note,
        bookmark_key: "note_a".to_owned(),
        note: Some("newer".to_owned()),
        payload_json: "{}".to_owned(),
        created_at_ms: 30_000,
        updated_at_ms: 30_000,
    };
    let newer_id = store.upsert_repro_bookmark(&newer_bookmark)?;
    assert_ne!(newer_id, first_id);
    let ordered_bookmarks = store.list_repro_bookmarks(&ws_a, 10)?;
    assert_eq!(ordered_bookmarks.len(), 2);
    assert_eq!(ordered_bookmarks[0].bookmark_key, "note_a");
    assert_eq!(ordered_bookmarks[1].bookmark_key, "best_checkpoint");
    assert!(store.list_repro_bookmarks(&ws_a, 0)?.is_empty());
    assert_eq!(store.list_repro_bookmarks(&ws_a, 1)?.len(), 1);

    let other_workspace_bookmark = ReproBookmark {
        workspace_id: ws_b.clone(),
        exp_id: Some(exp_b.clone()),
        kind: ReproBookmarkKind::Pin,
        bookmark_key: "best_checkpoint".to_owned(),
        note: None,
        payload_json: "{}".to_owned(),
        created_at_ms: 40_000,
        updated_at_ms: 40_000,
    };
    let other_id = store.upsert_repro_bookmark(&other_workspace_bookmark)?;
    assert_ne!(other_id, first_id);
    let ws_b_bookmarks = store.list_repro_bookmarks(&ws_b, 10)?;
    assert_eq!(ws_b_bookmarks.len(), 1);
    assert_eq!(ws_b_bookmarks[0].workspace_id, ws_b);

    let missing_exp_id = ExperimentId::new("exp_phase_a_missing")?;
    let missing_exp_bookmark = ReproBookmark {
        workspace_id: ws_a.clone(),
        exp_id: Some(missing_exp_id),
        kind: ReproBookmarkKind::BestRun,
        bookmark_key: "missing_exp".to_owned(),
        note: Some("missing experiment".to_owned()),
        payload_json: "{}".to_owned(),
        created_at_ms: 50_000,
        updated_at_ms: 50_000,
    };
    assert_eq!(
        store
            .upsert_repro_bookmark(&missing_exp_bookmark)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );
    assert!(
        store
            .list_repro_bookmarks(&ws_a, 10)?
            .iter()
            .all(|item| item.bookmark_key != "missing_exp")
    );

    let cross_workspace_insert = ReproBookmark {
        workspace_id: ws_a.clone(),
        exp_id: Some(exp_b.clone()),
        kind: ReproBookmarkKind::BestRun,
        bookmark_key: "cross_workspace_insert".to_owned(),
        note: Some("cross workspace experiment".to_owned()),
        payload_json: "{}".to_owned(),
        created_at_ms: 50_000,
        updated_at_ms: 50_000,
    };
    assert_eq!(
        store
            .upsert_repro_bookmark(&cross_workspace_insert)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );
    assert!(
        store
            .list_repro_bookmarks(&ws_a, 10)?
            .iter()
            .all(|item| item.bookmark_key != "cross_workspace_insert")
    );

    let mut missing_exp_update = bookmark.clone();
    missing_exp_update.exp_id = Some(ExperimentId::new("exp_phase_a_missing_update")?);
    missing_exp_update.note = Some("should not overwrite missing".to_owned());
    missing_exp_update.updated_at_ms = 60_000;
    assert_eq!(
        store
            .upsert_repro_bookmark(&missing_exp_update)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );

    let mut cross_workspace_update = bookmark.clone();
    cross_workspace_update.exp_id = Some(exp_b.clone());
    cross_workspace_update.note = Some("should not overwrite cross".to_owned());
    cross_workspace_update.updated_at_ms = 61_000;
    assert_eq!(
        store
            .upsert_repro_bookmark(&cross_workspace_update)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );
    let untouched_bookmark = store
        .list_repro_bookmarks(&ws_a, 10)?
        .into_iter()
        .find(|item| item.bookmark_key == "best_checkpoint")
        .ok_or("missing untouched bookmark")?;
    assert_eq!(untouched_bookmark.exp_id, Some(exp_a.clone()));
    assert_eq!(untouched_bookmark.note.as_deref(), Some("second note"));
    assert_eq!(untouched_bookmark.created_at_ms, 10_000);
    assert_eq!(untouched_bookmark.updated_at_ms, 20_000);

    bookmark.bookmark_key = "   ".to_owned();
    assert_eq!(
        store
            .upsert_repro_bookmark(&bookmark)
            .err()
            .map(|err| err.code()),
        Some(ErrorCode::InvalidInput)
    );
    Ok(())
}

#[test]
fn in_memory_store_record_run_artifacts_rejects_missing_experiment_and_empty_batch()
-> Result<(), Box<dyn Error>> {
    let store = InMemoryStore::new();
    let ws = WorkspaceId::new("ws_artifact_fk")?;
    let exp = ExperimentId::new("exp_artifact_fk")?;
    seed_store_workspace_experiment(&store, &ws, &exp, 1_000)?;
    store.record_run_artifacts(&exp, &[], 1_100)?;
    assert!(store.list_run_artifacts(&exp, 10)?.is_empty());

    let missing = ExperimentId::new("exp_artifact_missing")?;
    let orphan = phase_a_artifact(
        "runs/orphan.txt",
        ArtifactChangeKind::Created,
        true,
        Some("orphan needle"),
    );
    let err = store
        .record_run_artifacts(&missing, &[orphan], 1_200)
        .err()
        .ok_or("expected missing experiment rejection")?;
    assert!(matches!(err, CoreError::StorageFailure(_)));
    assert!(store.list_run_artifacts(&missing, 10)?.is_empty());
    assert!(
        store
            .search_run_artifacts_fts(&ws, "orphan needle", 10)?
            .is_empty()
    );
    store.record_run_artifacts(&missing, &[], 1_300)?;
    Ok(())
}

#[test]
fn in_memory_store_record_run_artifacts_is_atomic_on_batch_validation_failure()
-> Result<(), Box<dyn Error>> {
    let store = InMemoryStore::new();
    let ws = WorkspaceId::new("ws_artifact_atomic")?;
    let exp = ExperimentId::new("exp_artifact_atomic")?;
    seed_store_workspace_experiment(&store, &ws, &exp, 1_000)?;
    let valid_first = phase_a_artifact(
        "runs/first.txt",
        ArtifactChangeKind::Created,
        true,
        Some("valid first needle"),
    );
    let control_bad = phase_a_artifact(
        "runs/bad\nname.txt",
        ArtifactChangeKind::Created,
        true,
        Some("bad control"),
    );
    let traversal_bad = phase_a_artifact(
        "../escape.txt",
        ArtifactChangeKind::Created,
        true,
        Some("bad traversal"),
    );
    let mut overflow_bad = phase_a_artifact(
        "runs/huge.bin",
        ArtifactChangeKind::Created,
        false,
        Some("ignored"),
    );
    overflow_bad.size_bytes = u64::MAX;
    let cases = [
        ("control", control_bad, ErrorCode::InvalidInput),
        ("traversal", traversal_bad, ErrorCode::PathTraversalDenied),
        ("overflow", overflow_bad, ErrorCode::InvalidInput),
    ];
    for (label, bad, expected_code) in cases {
        let err = store
            .record_run_artifacts(&exp, &[valid_first.clone(), bad], 2_000)
            .err()
            .ok_or(format!("{label}: expected batch validation failure"))?;
        assert_eq!(err.code(), expected_code, "{label}: unexpected error code");
        assert!(
            store.list_run_artifacts(&exp, 10)?.is_empty(),
            "{label}: first entry mutated despite batch failure"
        );
        assert!(
            store
                .search_run_artifacts_fts(&ws, "valid first needle", 10)?
                .is_empty(),
            "{label}: first entry searchable despite batch failure"
        );
    }
    store.record_run_artifacts(&exp, &[valid_first], 2_500)?;
    assert_eq!(store.list_run_artifacts(&exp, 10)?.len(), 1);
    Ok(())
}

#[test]
fn in_memory_store_search_run_artifacts_matches_structured_term_parity()
-> Result<(), Box<dyn Error>> {
    let store = InMemoryStore::new();
    let ws = WorkspaceId::new("ws_artifact_structured")?;
    let exp = ExperimentId::new("exp_artifact_structured")?;
    seed_store_workspace_experiment(&store, &ws, &exp, 1_000)?;
    let entries = vec![
        phase_a_artifact(
            "runs/phrase.txt",
            ArtifactChangeKind::Created,
            true,
            Some("out of memory while training"),
        ),
        phase_a_artifact(
            "runs/decoy.txt",
            ArtifactChangeKind::Created,
            true,
            Some("out of bounds; of course; memory released"),
        ),
        phase_a_artifact(
            "runs/percent.txt",
            ArtifactChangeKind::Created,
            true,
            Some("progress 50% complete"),
        ),
        phase_a_artifact(
            "runs/flags.txt",
            ArtifactChangeKind::Modified,
            true,
            Some("compiled with g++ and error[E0308]"),
        ),
        phase_a_artifact(
            "runs/unicode.txt",
            ArtifactChangeKind::Present,
            true,
            Some("\u{8bad}\u{7ec3}\u{8fdb}\u{5ea6} 80% done"),
        ),
        phase_a_artifact(
            "runs/loss.txt",
            ArtifactChangeKind::Created,
            true,
            Some("loss=0.42 converged"),
        ),
        phase_a_artifact("beta.txt", ArtifactChangeKind::Created, true, Some("alpha")),
    ];
    store.record_run_artifacts(&exp, &entries, 2_000)?;

    let phrase = store.search_run_artifacts_fts(&ws, "\"out of memory\"", 10)?;
    assert_eq!(phrase.len(), 1);
    assert_eq!(phrase[0].path_rel, "runs/phrase.txt");

    let boundary = store.search_run_artifacts_fts(&ws, "\"alpha\nbeta\"", 10)?;
    assert!(boundary.is_empty());
    let boundary_space = store.search_run_artifacts_fts(&ws, "\"alpha beta\"", 10)?;
    assert!(boundary_space.is_empty());

    for punctuation_query in ["%", "***", "---", "()"] {
        assert!(
            store
                .search_run_artifacts_fts(&ws, punctuation_query, 10)?
                .is_empty(),
            "punctuation query should be empty: {punctuation_query}"
        );
    }
    assert!(store.search_run_artifacts_fts(&ws, "\0\0", 10)?.is_empty());
    let nul_loss = store.search_run_artifacts_fts(&ws, "loss\0", 10)?;
    assert_eq!(nul_loss.len(), 1);
    assert_eq!(nul_loss[0].path_rel, "runs/loss.txt");

    let percent = store.search_run_artifacts_fts(&ws, "50%", 10)?;
    assert_eq!(percent.len(), 1);
    assert_eq!(percent[0].path_rel, "runs/percent.txt");
    let cpp = store.search_run_artifacts_fts(&ws, "g++", 10)?;
    assert_eq!(cpp.len(), 1);
    assert_eq!(cpp[0].path_rel, "runs/flags.txt");
    let unicode = store.search_run_artifacts_fts(&ws, "\u{8fdb}\u{5ea6}", 10)?;
    assert_eq!(unicode.len(), 1);
    assert_eq!(unicode[0].path_rel, "runs/unicode.txt");
    Ok(())
}

struct SnapshotSideEffectExecutor {
    create: Vec<(String, Vec<u8>)>,
    delete: Vec<String>,
}

impl siftrun_core::CommandExecutor for SnapshotSideEffectExecutor {
    fn target_kind(&self) -> siftrun_core::ExecTargetKind {
        siftrun_core::ExecTargetKind::Local
    }

    fn execute<'a>(
        &'a self,
        request: &'a siftrun_core::ExecRequest,
        _cancel: siftrun_core::CancelToken,
        sink: Arc<dyn siftrun_core::LogStreamSink>,
    ) -> Pin<Box<dyn Future<Output = Result<siftrun_core::ExecOutcome, CoreError>> + Send + 'a>>
    {
        Box::pin(async move {
            sink.on_pid(4242);
            for (rel, bytes) in &self.create {
                let path = request.workspace_root.join(rel);
                if let Some(parent) = path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::write(&path, bytes);
            }
            for rel in &self.delete {
                let _ = std::fs::remove_file(request.workspace_root.join(rel));
            }
            Ok(siftrun_core::ExecOutcome {
                exit_code: Some(0),
                os_pid: Some(4242),
                termination: siftrun_core::ExecTermination::Completed,
                duration_ms: 5,
            })
        })
    }
}

#[test]
fn snapshot_walk_truncates_at_20000_entry_cap() -> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("snapshot_cap_20k")?;
    let bulk = temp.path.join("bulk");
    std::fs::create_dir_all(&bulk)?;
    let cap = siftrun_core::MAX_WORKSPACE_WALK_ENTRIES;
    for idx in 0..cap {
        let path = bulk.join(format!("f{idx:05}.txt"));
        std::fs::File::create(&path)?;
    }
    let spec = siftrun_core::CaptureArtifactsSpec::default();
    let exact = crate::snapshot::walk_workspace_with_limit(&temp.path, &spec, cap);
    assert!(!exact.walk_truncated);
    assert_eq!(exact.entries.len(), cap);
    let extra = bulk.join(format!("f{cap:05}.txt"));
    std::fs::File::create(&extra)?;
    let snapshot = crate::snapshot::walk_workspace(&temp.path, &spec);
    assert!(snapshot.walk_truncated);
    assert_eq!(snapshot.entries.len(), cap);
    assert!(
        snapshot
            .entries
            .windows(2)
            .all(|pair| pair[0].path_rel < pair[1].path_rel)
    );
    Ok(())
}

#[test]
fn snapshot_walk_exact_limit_is_not_truncated_for_tree_walk() -> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("snapshot_exact_limit_tree")?;
    let limit = crate::snapshot::MAX_WORKSPACE_TREE_WALK_ENTRIES;
    for idx in 0..limit {
        std::fs::write(temp.path.join(format!("t{idx:03}.txt")), b"x")?;
    }
    let spec = siftrun_core::CaptureArtifactsSpec::default();
    let exact = crate::snapshot::walk_workspace_with_limit(&temp.path, &spec, limit);
    assert!(!exact.walk_truncated);
    assert_eq!(exact.entries.len(), limit);
    let tree = crate::snapshot::walk_workspace_tree(&temp.path);
    assert_eq!(tree.len(), 1);
    assert_eq!(tree[0].path_rel, format!("*.txt [{limit} files]"));
    assert_eq!(tree[0].change_kind, ArtifactChangeKind::Present);
    assert_eq!(tree[0].size_bytes, u64::try_from(limit).unwrap_or(0));
    assert_eq!(tree[0].sha256, None);
    assert_eq!(tree[0].mtime_ms, None);
    assert!(!tree[0].is_text);
    assert_eq!(tree[0].text_excerpt, None);
    assert!(tree[0].validate().is_ok());
    std::fs::write(temp.path.join("t_extra.txt"), b"x")?;
    let over = crate::snapshot::walk_workspace_with_limit(&temp.path, &spec, limit);
    assert!(over.walk_truncated);
    assert_eq!(over.entries.len(), limit);
    Ok(())
}

#[test]
fn snapshot_walk_truncates_beyond_depth_limit() -> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("snapshot_depth")?;
    let mut current = temp.path.clone();
    for depth in 1..=8usize {
        current = current.join(format!("d{depth}"));
        std::fs::create_dir_all(&current)?;
        std::fs::write(current.join(format!("keep_{depth}.txt")), b"ok")?;
    }
    let deep = current.join("d9");
    std::fs::create_dir_all(&deep)?;
    std::fs::write(deep.join("drop.txt"), b"too deep")?;
    let snapshot =
        crate::snapshot::walk_workspace(&temp.path, &siftrun_core::CaptureArtifactsSpec::default());
    assert!(snapshot.walk_truncated);
    let paths: Vec<&str> = snapshot
        .entries
        .iter()
        .map(|entry| entry.path_rel.as_str())
        .collect();
    assert!(paths.contains(&"d1/keep_1.txt"));
    assert!(paths.iter().any(|path| path.ends_with("keep_8.txt")));
    assert!(!paths.iter().any(|path| path.contains("drop.txt")));
    Ok(())
}

#[test]
fn snapshot_walk_skips_symlinks_and_excluded_dirs() -> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("snapshot_symlink")?;
    let outside = TempWorkspace::new("snapshot_symlink_outside")?;
    std::fs::write(temp.path.join("target.txt"), b"target")?;
    std::fs::write(outside.path.join("secret.txt"), b"secret")?;
    for excluded in [
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".siftrun",
        "node_modules",
        "target",
        ".idea",
        ".vscode",
        "wandb",
    ] {
        let dir = temp.path.join(excluded);
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("ignored.txt"), b"ignored")?;
    }
    let file_link = temp.path.join("link.txt");
    let dir_link = temp.path.join("linkdir");
    let file_link_created = {
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(outside.path.join("secret.txt"), &file_link).is_ok()
        }
        #[cfg(windows)]
        {
            std::os::windows::fs::symlink_file(outside.path.join("secret.txt"), &file_link).is_ok()
        }
    };
    let dir_link_created = {
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside.path, &dir_link).is_ok()
        }
        #[cfg(windows)]
        {
            std::os::windows::fs::symlink_dir(&outside.path, &dir_link).is_ok()
        }
    };
    let snapshot =
        crate::snapshot::walk_workspace(&temp.path, &siftrun_core::CaptureArtifactsSpec::default());
    assert_eq!(snapshot.entries.len(), 1);
    assert_eq!(snapshot.entries[0].path_rel, "target.txt");
    if file_link_created {
        assert!(
            !snapshot
                .entries
                .iter()
                .any(|entry| entry.path_rel == "link.txt")
        );
    }
    if dir_link_created {
        assert!(
            !snapshot
                .entries
                .iter()
                .any(|entry| entry.path_rel.contains("linkdir"))
        );
    }
    Ok(())
}

#[test]
fn snapshot_paths_and_globs_are_normalized_bounded_and_deterministic() -> Result<(), Box<dyn Error>>
{
    assert_eq!(
        crate::snapshot::normalize_walk_path("runs\\exp_01\\model.pt").as_deref(),
        Some("runs/exp_01/model.pt")
    );
    for bad in [
        "../secret.txt",
        "runs/../../secret.txt",
        "/abs/path.txt",
        "C:/Windows/x.txt",
        "\\\\server\\share\\x.txt",
        "runs//double.txt",
        "runs/./dot.txt",
        "bad\nname.txt",
        "",
        ".",
    ] {
        assert_eq!(
            crate::snapshot::normalize_walk_path(bad),
            None,
            "unexpected accepted path: {bad:?}"
        );
    }
    assert!(crate::snapshot::glob_matches("*.pt", "model.pt"));
    assert!(!crate::snapshot::glob_matches("*.pt", "runs/model.pt"));
    assert!(crate::snapshot::glob_matches("**/*.json", "metrics.json"));
    assert!(crate::snapshot::glob_matches(
        "**/*.json",
        "runs/a/metrics.json"
    ));
    assert!(!crate::snapshot::glob_matches(
        "**/*.json",
        "runs/a/metrics.txt"
    ));
    assert!(crate::snapshot::glob_matches(
        "run_?/log*.txt",
        "run_a/log_1.txt"
    ));
    assert!(!crate::snapshot::glob_matches(
        "run_?/log*.txt",
        "run_ab/log_1.txt"
    ));
    let adversarial = "**/**/**/**/**/**/**/**/**/never";
    let long_path = "a/".repeat(80) + "file.txt";
    assert!(!crate::snapshot::glob_matches(adversarial, &long_path));
    assert!(crate::snapshot::glob_matches("**/**/**/**", &long_path));

    let temp = TempWorkspace::new("snapshot_globs")?;
    std::fs::create_dir_all(temp.path.join("logs"))?;
    std::fs::create_dir_all(temp.path.join("run_a"))?;
    std::fs::write(temp.path.join("root.json"), b"{}")?;
    std::fs::write(temp.path.join("root.txt"), b"text")?;
    std::fs::write(temp.path.join("logs/train.json"), b"{}")?;
    std::fs::write(temp.path.join("logs/train.log"), b"log")?;
    std::fs::write(temp.path.join("run_a/log_1.txt"), b"log")?;
    let spec = siftrun_core::CaptureArtifactsSpec {
        globs: vec!["**/*.json".to_owned(), "run_?/log*.txt".to_owned()],
        max_entries: None,
    };
    let snapshot = crate::snapshot::walk_workspace(&temp.path, &spec);
    let paths: Vec<&str> = snapshot
        .entries
        .iter()
        .map(|entry| entry.path_rel.as_str())
        .collect();
    assert_eq!(
        paths,
        vec!["logs/train.json", "root.json", "run_a/log_1.txt"]
    );
    Ok(())
}

#[test]
fn snapshot_delta_classifies_binary_text_hashes_and_limits() -> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("snapshot_content")?;
    std::fs::write(temp.path.join("model.pt"), [0u8, 1, 2, 3, 255, 254])?;
    let text = b"step=10 loss=0.125 converged\n";
    std::fs::write(temp.path.join("metrics.txt"), text)?;
    let big_path = temp.path.join("big.bin");
    let big_file = std::fs::File::create(&big_path)?;
    big_file.set_len(16 * 1024 * 1024 + 1)?;
    drop(big_file);
    let pre = crate::snapshot::WorkspaceSnapshot::default();
    let post =
        crate::snapshot::walk_workspace(&temp.path, &siftrun_core::CaptureArtifactsSpec::default());
    let exp_id = ExperimentId::new("exp_snapshot_content")?;
    let computed = crate::snapshot::compute_artifact_delta(&temp.path, &exp_id, &pre, &post, 128);
    assert_eq!(computed.persisted_entries.len(), 3);
    let model = computed
        .persisted_entries
        .iter()
        .find(|entry| entry.path_rel == "model.pt")
        .ok_or("missing model.pt")?;
    assert_eq!(model.change_kind, ArtifactChangeKind::Created);
    assert!(!model.is_text);
    assert_eq!(model.text_excerpt, None);
    assert_eq!(
        model.sha256.as_deref(),
        Some(siftrun_core::sha256_hex(&[0u8, 1, 2, 3, 255, 254]).as_str())
    );
    let metrics = computed
        .persisted_entries
        .iter()
        .find(|entry| entry.path_rel == "metrics.txt")
        .ok_or("missing metrics.txt")?;
    assert!(metrics.is_text);
    assert_eq!(
        metrics.sha256.as_deref(),
        Some(siftrun_core::sha256_hex(text).as_str())
    );
    assert!(
        metrics
            .text_excerpt
            .as_deref()
            .is_some_and(|excerpt| excerpt.contains("converged"))
    );
    let big = computed
        .persisted_entries
        .iter()
        .find(|entry| entry.path_rel == "big.bin")
        .ok_or("missing big.bin")?;
    assert_eq!(big.sha256, None);
    assert!(!big.is_text);
    let expected_total =
        i64::try_from(6usize + text.len() + 16 * 1024 * 1024 + 1).unwrap_or(i64::MAX);
    assert_eq!(computed.delta.total_bytes_delta, expected_total);
    assert!(
        computed
            .delta
            .entries
            .iter()
            .all(|entry| entry.text_excerpt.is_none())
    );
    Ok(())
}

#[test]
fn snapshot_delta_detects_created_modified_deleted_checkpoint_and_persists()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("snapshot_changes")?;
    std::fs::write(temp.path.join("keep.txt"), b"unchanged")?;
    std::fs::write(temp.path.join("modify.txt"), b"v1")?;
    std::fs::write(temp.path.join("old.pt"), [7u8, 8, 9])?;
    let spec = siftrun_core::CaptureArtifactsSpec::default();
    let exp_id = ExperimentId::new("exp_snapshot_changes")?;
    let pre = crate::snapshot::walk_workspace(&temp.path, &spec);
    std::fs::write(temp.path.join("modify.txt"), b"version two longer")?;
    std::fs::remove_file(temp.path.join("old.pt"))?;
    std::fs::write(temp.path.join("model.pt"), [0u8, 5, 6, 7, 8])?;
    let metrics_payload = b"{\"step\": 3, \"loss\": 0.25, \"marker\": \"CHECKPOINT_NEEDLE\"}";
    std::fs::write(temp.path.join("metrics.json"), metrics_payload)?;
    let post = crate::snapshot::walk_workspace(&temp.path, &spec);
    let computed = crate::snapshot::compute_artifact_delta(&temp.path, &exp_id, &pre, &post, 128);
    let paths_kinds: Vec<(String, ArtifactChangeKind)> = computed
        .delta
        .entries
        .iter()
        .map(|entry| (entry.path_rel.clone(), entry.change_kind))
        .collect();
    assert_eq!(
        paths_kinds,
        vec![
            ("metrics.json".to_owned(), ArtifactChangeKind::Created),
            ("model.pt".to_owned(), ArtifactChangeKind::Created),
            ("modify.txt".to_owned(), ArtifactChangeKind::Modified),
            ("old.pt".to_owned(), ArtifactChangeKind::Deleted),
        ]
    );
    let deleted = computed
        .delta
        .entries
        .iter()
        .find(|entry| entry.path_rel == "old.pt")
        .ok_or("deleted checkpoint missing")?;
    assert_eq!(deleted.change_kind, ArtifactChangeKind::Deleted);
    assert_eq!(deleted.size_bytes, 3);
    assert!(!deleted.is_text);
    assert_eq!(deleted.text_excerpt, None);
    let expected_total =
        i64::try_from(metrics_payload.len() + 5 + (b"version two longer".len() - b"v1".len()))
            .unwrap_or(i64::MAX)
            - 3;
    assert_eq!(computed.delta.total_bytes_delta, expected_total);
    assert!(
        computed
            .delta
            .entries
            .iter()
            .all(|entry| entry.text_excerpt.is_none())
    );
    assert!(!computed.delta.walk_truncated);
    assert_eq!(computed.delta.omitted_entries, 0);

    let _ = crate::snapshot::persist_snapshot(
        &temp.path,
        &exp_id,
        crate::snapshot::SnapshotPhase::Pre,
        &pre,
    )?;
    let post_ref = crate::snapshot::persist_snapshot(
        &temp.path,
        &exp_id,
        crate::snapshot::SnapshotPhase::Post,
        &post,
    )?;
    assert_eq!(
        post_ref.as_str(),
        format!(".siftrun/snapshots/{}.post.tsv", exp_id.as_str())
    );
    let snapshots_dir = temp.path.join(".siftrun").join("snapshots");
    let names: Vec<String> = std::fs::read_dir(&snapshots_dir)?
        .filter_map(Result::ok)
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect();
    assert!(names.contains(&format!("{}.pre.tsv", exp_id.as_str())));
    assert!(names.contains(&format!("{}.post.tsv", exp_id.as_str())));
    assert!(!names.iter().any(|name| name.ends_with(".tmp")));
    let post_tsv =
        std::fs::read_to_string(snapshots_dir.join(format!("{}.post.tsv", exp_id.as_str())))?;
    assert!(post_tsv.lines().all(|line| line.split('\t').count() == 3));
    assert!(post_tsv.contains("metrics.json\t"));
    assert!(!post_tsv.contains(".siftrun"));

    let store = InMemoryStore::new();
    let ws = WorkspaceId::new("ws_snapshot_changes")?;
    seed_store_workspace_experiment(&store, &ws, &exp_id, 1_000)?;
    store.record_run_artifacts(&exp_id, &computed.persisted_entries, 2_000)?;
    let listed = store.list_run_artifacts(&exp_id, 10)?;
    assert_eq!(listed.len(), 4);
    assert!(listed.iter().any(
        |entry| entry.path_rel == "old.pt" && entry.change_kind == ArtifactChangeKind::Deleted
    ));
    let stored_metrics = listed
        .iter()
        .find(|entry| entry.path_rel == "metrics.json")
        .ok_or("missing stored metrics")?;
    assert!(
        stored_metrics
            .text_excerpt
            .as_deref()
            .is_some_and(|excerpt| excerpt.contains("CHECKPOINT_NEEDLE"))
    );
    Ok(())
}

#[test]
fn snapshot_runtime_zero_change_run_omits_artifact_delta() -> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("snapshot_zero_change")?;
        std::fs::write(temp.path.join("train.py"), b"print('noop')\n")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9001)));
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(FakeClock::new(1_700_003_500_000)),
            make_config(temp.path.clone(), false, 1_000)?,
        )?;
        let mut input = sample_submit_input("zero_change_run", None);
        input.run_audit = Some(false);
        input.wait_secs = Some(30);
        let env = runtime
            .submit_experiment(RequestId::new("req_zero_change")?, input)
            .await;
        let data = env.data.ok_or("missing submit data")?;
        assert_eq!(data.status, ExperimentStatus::Succeeded);
        assert_eq!(data.artifact_delta, None);
        let exp_id = data.exp_id.clone();
        let seed = RequestId::new("req_zero_change_serialize")?;
        let envelope = ResponseEnvelope::ok("exp_submit", seed, data);
        let bounded = envelope.into_bounded_json();
        assert!(!bounded.as_str().contains("artifact_delta"));
        assert!(store.list_run_artifacts(&exp_id, 10)?.is_empty());
        let snapshots = temp.path.join(".siftrun").join("snapshots");
        assert!(
            snapshots
                .join(format!("{}.pre.tsv", exp_id.as_str()))
                .is_file()
        );
        assert!(
            snapshots
                .join(format!("{}.post.tsv", exp_id.as_str()))
                .is_file()
        );
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn snapshot_runtime_captures_delta_persists_once_and_serves_artifacts_queries()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("snapshot_runtime_capture")?;
        std::fs::write(temp.path.join("train.py"), b"print('train')\n")?;
        std::fs::write(temp.path.join("existing.pt"), [1u8, 2, 3, 4])?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(SnapshotSideEffectExecutor {
            create: vec![
                ("model.pt".to_owned(), vec![0u8, 1, 2, 3, 255]),
                (
                    "metrics.json".to_owned(),
                    b"{\"step\": 4, \"loss\": 0.125, \"marker\": \"CONVERGED_NEEDLE\"}".to_vec(),
                ),
            ],
            delete: vec!["existing.pt".to_owned()],
        });
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(FakeClock::new(1_700_003_600_000)),
            make_config(temp.path.clone(), false, 1_000)?,
        )?;
        let mut input = sample_submit_input("capture_run", None);
        input.run_audit = Some(false);
        input.wait_secs = Some(30);
        input.capture_artifacts = Some(siftrun_core::CaptureArtifactsSpec {
            globs: Vec::new(),
            max_entries: Some(16),
        });
        let submit_env = runtime
            .submit_experiment(RequestId::new("req_capture_submit")?, input)
            .await;
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let submit_json = serde_json::to_string(&submit_env)?;
        assert!(submit_json.len() <= MAX_ENVELOPE_BYTES);
        let data = submit_env.data.ok_or("missing submit data")?;
        assert_eq!(data.status, ExperimentStatus::Succeeded);
        let exp_id = data.exp_id.clone();
        let delta = data
            .artifact_delta
            .clone()
            .ok_or("missing artifact_delta")?;
        assert_eq!(delta.exp_id, exp_id);
        assert!(!delta.walk_truncated);
        assert_eq!(delta.omitted_entries, 0);
        assert!(delta.total_bytes_delta > 0);
        let kinds: Vec<(String, ArtifactChangeKind)> = delta
            .entries
            .iter()
            .map(|entry| (entry.path_rel.clone(), entry.change_kind))
            .collect();
        assert_eq!(
            kinds,
            vec![
                ("existing.pt".to_owned(), ArtifactChangeKind::Deleted),
                ("metrics.json".to_owned(), ArtifactChangeKind::Created),
                ("model.pt".to_owned(), ArtifactChangeKind::Created),
            ]
        );
        assert!(
            delta
                .entries
                .iter()
                .all(|entry| entry.text_excerpt.is_none())
        );
        let metrics_entry = delta
            .entries
            .iter()
            .find(|entry| entry.path_rel == "metrics.json")
            .ok_or("missing metrics delta entry")?;
        assert!(metrics_entry.is_text);
        assert_eq!(
            metrics_entry.sha256.as_deref(),
            Some(
                siftrun_core::sha256_hex(
                    b"{\"step\": 4, \"loss\": 0.125, \"marker\": \"CONVERGED_NEEDLE\"}"
                )
                .as_str()
            )
        );
        let persisted = store.list_run_artifacts(&exp_id, 10)?;
        assert_eq!(persisted.len(), 3);
        let persisted_metrics = persisted
            .iter()
            .find(|entry| entry.path_rel == "metrics.json")
            .ok_or("missing persisted metrics")?;
        assert!(
            persisted_metrics
                .text_excerpt
                .as_deref()
                .is_some_and(|excerpt| excerpt.contains("CONVERGED_NEEDLE"))
        );
        let persisted_model = persisted
            .iter()
            .find(|entry| entry.path_rel == "model.pt")
            .ok_or("missing persisted model")?;
        assert!(!persisted_model.is_text);
        assert_eq!(persisted_model.text_excerpt, None);
        assert!(
            delta
                .entries
                .iter()
                .any(|entry| entry.path_rel == "existing.pt"
                    && entry.change_kind == ArtifactChangeKind::Deleted)
        );
        let post_rel = format!(".siftrun/snapshots/{}.post.tsv", exp_id.as_str());
        assert!(temp.path.join(&post_rel).is_file());

        for req in ["req_capture_status_1", "req_capture_status_2"] {
            let status_env = runtime
                .control_experiment(
                    RequestId::new(req)?,
                    ExpControlInput {
                        action: ControlAction::Status,
                        exp_id: Some(exp_id.clone()),
                        reason: None,
                        wait_secs: Some(0),
                    },
                )
                .await;
            let status_data = status_env.data.as_ref().ok_or("missing status data")?;
            assert_eq!(status_data.artifact_delta.as_ref(), Some(&delta));
            let bounded = status_env.into_bounded_json();
            assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
        }
        assert_eq!(store.list_run_artifacts(&exp_id, 10)?.len(), 3);

        let artifacts_env = runtime.query_log_and_metrics(
            RequestId::new("req_artifacts_list")?,
            LogAndMetricsInput {
                exp_id: exp_id.clone(),
                mode: LogQueryMode::Artifacts,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(20),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        let artifacts_data = artifacts_env.data.ok_or("missing artifacts data")?;
        assert_eq!(artifacts_data.mode, LogQueryMode::Artifacts);
        assert_eq!(artifacts_data.artifacts.len(), 3);
        assert_eq!(
            artifacts_data
                .artifact_ref
                .as_ref()
                .map(ArtifactRef::as_str),
            Some(post_rel.as_str())
        );
        assert!(
            artifacts_data
                .artifacts
                .iter()
                .any(|entry| entry.path_rel == "existing.pt"
                    && entry.change_kind == ArtifactChangeKind::Deleted)
        );

        let search_env = runtime.query_log_and_metrics(
            RequestId::new("req_artifacts_search")?,
            LogAndMetricsInput {
                exp_id: exp_id.clone(),
                mode: LogQueryMode::Artifacts,
                query: Some("CONVERGED_NEEDLE".to_owned()),
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(20),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        let search_data = search_env.data.ok_or("missing artifact search data")?;
        assert_eq!(search_data.artifacts.len(), 1);
        assert_eq!(search_data.artifacts[0].path_rel, "metrics.json");
        assert_eq!(
            search_data.artifact_ref.as_ref().map(ArtifactRef::as_str),
            Some(post_rel.as_str())
        );
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn workspace_status_artifacts_tree_is_read_only_and_bounded() -> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("workspace_tree_readonly")?;
        std::fs::create_dir_all(temp.path.join("nested"))?;
        std::fs::write(temp.path.join("alpha.txt"), b"alpha content")?;
        std::fs::write(temp.path.join("nested/beta.json"), b"{\"beta\":true}")?;
        let before: Vec<(String, Vec<u8>)> = vec![
            (
                "alpha.txt".to_owned(),
                std::fs::read(temp.path.join("alpha.txt"))?,
            ),
            (
                "nested/beta.json".to_owned(),
                std::fs::read(temp.path.join("nested/beta.json"))?,
            ),
        ];
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9100)));
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(NoopPaperAuditor),
            Arc::new(FakeClock::new(1_700_003_700_000)),
            make_config(temp.path.clone(), false, 1_000)?,
        )?;

        let default_env = runtime
            .workspace_status(
                RequestId::new("req_tree_default")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: None,
                    include_artifacts_tree: None,
                    include_repro_brief: None,
                    include_gpu_live: None,
                },
            )
            .await;
        assert!(
            default_env
                .data
                .ok_or("missing default data")?
                .artifacts_tree
                .is_none()
        );
        let false_env = runtime
            .workspace_status(
                RequestId::new("req_tree_false")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: None,
                    include_artifacts_tree: Some(false),
                    include_repro_brief: None,
                    include_gpu_live: None,
                },
            )
            .await;
        assert!(
            false_env
                .data
                .ok_or("missing false data")?
                .artifacts_tree
                .is_none()
        );

        let tree_env = runtime
            .workspace_status(
                RequestId::new("req_tree_true")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: None,
                    include_artifacts_tree: Some(true),
                    include_repro_brief: None,
                    include_gpu_live: None,
                },
            )
            .await;
        assert_eq!(tree_env.status, EnvelopeStatus::Ok);
        let tree_data = tree_env.data.ok_or("missing tree data")?;
        let tree = tree_data.artifacts_tree.ok_or("missing artifacts_tree")?;
        assert_eq!(tree.len(), 2);
        assert_eq!(tree[0].path_rel, "alpha.txt");
        assert_eq!(tree[0].change_kind, ArtifactChangeKind::Present);
        assert_eq!(tree[0].text_excerpt, None);
        assert_eq!(tree[1].path_rel, "nested/beta.json");
        assert!(tree[1].is_text);
        assert_eq!(tree[1].text_excerpt, None);
        assert!(!temp.path.join(".siftrun").exists());
        assert_eq!(std::fs::read(temp.path.join("alpha.txt"))?, before[0].1);
        assert_eq!(
            std::fs::read(temp.path.join("nested/beta.json"))?,
            before[1].1
        );

        let ws = WorkspaceId::new("lab_ws")?;
        let exp_id = ExperimentId::new("exp_tree_persisted")?;
        seed_store_workspace_experiment(&store, &ws, &exp_id, 2_000)?;
        let mut entries = Vec::new();
        for idx in 0..60usize {
            entries.push(phase_a_artifact(
                &format!("runs/tree/f{idx:03}.txt"),
                ArtifactChangeKind::Created,
                true,
                Some("excerpt"),
            ));
        }
        store.record_run_artifacts(&exp_id, &entries, 2_000)?;
        let persisted_env = runtime
            .workspace_status(
                RequestId::new("req_tree_persisted")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: None,
                    include_artifacts_tree: Some(true),
                    include_repro_brief: None,
                    include_gpu_live: None,
                },
            )
            .await;
        let persisted_tree = persisted_env
            .data
            .ok_or("missing persisted tree data")?
            .artifacts_tree
            .ok_or("missing persisted tree")?;
        assert_eq!(persisted_tree.len(), 1);
        assert_eq!(persisted_tree[0].path_rel, "runs/tree/*.txt [60 files]");
        assert_eq!(persisted_tree[0].change_kind, ArtifactChangeKind::Created);
        assert!(persisted_tree[0].validate().is_ok());
        assert!(persisted_tree.iter().all(|entry| {
            entry.text_excerpt.is_none() && entry.sha256.is_none() && entry.mtime_ms.is_none()
        }));

        let exp_ckpts = ExperimentId::new("exp_tree_persisted_ckpts")?;
        seed_store_workspace_experiment(&store, &ws, &exp_ckpts, 3_000)?;
        let ckpt_entries: Vec<ArtifactEntry> = (0..20usize)
            .map(|idx| {
                let mut entry = phase_a_artifact(
                    &format!("runs/ckpts/ckpt_{idx:02}.pt"),
                    ArtifactChangeKind::Created,
                    false,
                    None,
                );
                entry.sha256 = Some(siftrun_core::sha256_hex(format!("ckpt-{idx}").as_bytes()));
                entry.mtime_ms = Some(1_700_003_700_000);
                entry
            })
            .collect();
        store.record_run_artifacts(&exp_ckpts, &ckpt_entries, 3_000)?;
        let capped_env = runtime
            .workspace_status(
                RequestId::new("req_tree_persisted_ckpts")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: None,
                    include_artifacts_tree: Some(true),
                    include_repro_brief: None,
                    include_gpu_live: None,
                },
            )
            .await;
        let capped_tree = capped_env
            .data
            .ok_or("missing capped tree data")?
            .artifacts_tree
            .ok_or("missing capped tree")?;
        assert_eq!(
            capped_tree.len(),
            crate::snapshot::MAX_WORKSPACE_TREE_ENTRIES
        );
        assert!(capped_tree.iter().all(|entry| {
            entry.text_excerpt.is_none()
                && entry.sha256.is_none()
                && entry.mtime_ms.is_none()
                && entry.validate().is_ok()
        }));
        assert!(!temp.path.join(".siftrun").exists());
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn log_and_metrics_artifacts_mode_scopes_queries_and_fits_envelope() -> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("artifacts_query_mode")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9200)));
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(NoopPaperAuditor),
        Arc::new(FakeClock::new(1_700_003_800_000)),
        make_config(temp.path.clone(), false, 1_000)?,
    )?;
    let ws = WorkspaceId::new("lab_ws")?;
    let exp_a = ExperimentId::new("exp_artifacts_scope_a")?;
    let exp_b = ExperimentId::new("exp_artifacts_scope_b")?;
    seed_store_workspace_experiment(&store, &ws, &exp_a, 1_000)?;
    seed_store_workspace_experiment(&store, &ws, &exp_b, 2_000)?;
    store.record_run_artifacts(
        &exp_a,
        &[phase_a_artifact(
            "runs/a/metrics.json",
            ArtifactChangeKind::Created,
            true,
            Some("SHARED_NEEDLE alpha converged"),
        )],
        1_500,
    )?;
    store.record_run_artifacts(
        &exp_b,
        &[
            phase_a_artifact(
                "runs/b/metrics.json",
                ArtifactChangeKind::Created,
                true,
                Some("SHARED_NEEDLE beta"),
            ),
            phase_a_artifact(
                "runs/b/only_b.txt",
                ArtifactChangeKind::Created,
                true,
                Some("ONLY_B_TOKEN"),
            ),
        ],
        2_500,
    )?;
    let huge_excerpt = "Q".repeat(siftrun_core::MAX_ARTIFACT_EXCERPT_BYTES);
    let exp_c = ExperimentId::new("exp_artifacts_scope_c")?;
    seed_store_workspace_experiment(&store, &ws, &exp_c, 3_000)?;
    store.record_run_artifacts(
        &exp_c,
        &[phase_a_artifact(
            "runs/c/huge.log",
            ArtifactChangeKind::Modified,
            true,
            Some(huge_excerpt.as_str()),
        )],
        3_500,
    )?;
    let snapshot_dir = temp.path.join(".siftrun").join("snapshots");
    std::fs::create_dir_all(&snapshot_dir)?;
    let post_a = format!("{}.post.tsv", exp_a.as_str());
    std::fs::write(snapshot_dir.join(&post_a), b"")?;

    let list_env = runtime.query_log_and_metrics(
        RequestId::new("req_artifacts_a_list")?,
        LogAndMetricsInput {
            exp_id: exp_a.clone(),
            mode: LogQueryMode::Artifacts,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    let list_data = list_env.data.ok_or("missing list data")?;
    assert_eq!(list_data.artifacts.len(), 1);
    let expected_post_ref = format!(".siftrun/snapshots/{post_a}");
    assert_eq!(
        list_data.artifact_ref.as_ref().map(ArtifactRef::as_str),
        Some(expected_post_ref.as_str())
    );

    let scoped_env = runtime.query_log_and_metrics(
        RequestId::new("req_artifacts_a_shared")?,
        LogAndMetricsInput {
            exp_id: exp_a.clone(),
            mode: LogQueryMode::Artifacts,
            query: Some("SHARED_NEEDLE".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    let scoped_data = scoped_env.data.ok_or("missing scoped data")?;
    assert_eq!(scoped_data.artifacts.len(), 1);
    assert_eq!(scoped_data.artifacts[0].path_rel, "runs/a/metrics.json");

    let other_env = runtime.query_log_and_metrics(
        RequestId::new("req_artifacts_a_only_b")?,
        LogAndMetricsInput {
            exp_id: exp_a,
            mode: LogQueryMode::Artifacts,
            query: Some("ONLY_B_TOKEN".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(
        other_env
            .data
            .ok_or("missing other data")?
            .artifacts
            .is_empty()
    );

    let huge_json = runtime.query_log_and_metrics_json(
        RequestId::new("req_artifacts_c_huge")?,
        LogAndMetricsInput {
            exp_id: exp_c,
            mode: LogQueryMode::Artifacts,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert!(huge_json.len() <= MAX_ENVELOPE_BYTES);
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(huge_json.as_str())?;
    assert_eq!(parsed.status, EnvelopeStatus::Ok);
    assert!(parsed.truncated);
    let parsed_data = parsed.data.ok_or("missing huge parsed data")?;
    assert!(
        parsed_data
            .artifacts
            .iter()
            .all(|entry| entry.text_excerpt.is_none())
    );
    Ok(())
}

#[test]
fn snapshot_runtime_respects_capture_globs_and_validates_spec() -> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("snapshot_capture_globs")?;
        std::fs::write(temp.path.join("train.py"), b"print('train')\n")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(SnapshotSideEffectExecutor {
            create: vec![
                ("model.pt".to_owned(), vec![0u8, 1, 2]),
                (
                    "metrics.json".to_owned(),
                    b"{\"loss\": 0.5, \"marker\": \"GLOB_NEEDLE\"}".to_vec(),
                ),
            ],
            delete: Vec::new(),
        });
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(FakeClock::new(1_700_003_900_000)),
            make_config(temp.path.clone(), false, 1_000)?,
        )?;
        let mut input = sample_submit_input("glob_capture_run", None);
        input.run_audit = Some(false);
        input.wait_secs = Some(30);
        input.capture_artifacts = Some(siftrun_core::CaptureArtifactsSpec {
            globs: vec!["**/*.json".to_owned()],
            max_entries: None,
        });
        let env = runtime
            .submit_experiment(RequestId::new("req_glob_capture")?, input)
            .await;
        let data = env.data.ok_or("missing glob submit data")?;
        let delta = data.artifact_delta.ok_or("missing glob delta")?;
        assert_eq!(delta.entries.len(), 1);
        assert_eq!(delta.entries[0].path_rel, "metrics.json");
        assert!(delta.entries[0].text_excerpt.is_none());

        let mut invalid = sample_submit_input("invalid_capture_spec", None);
        invalid.capture_artifacts = Some(siftrun_core::CaptureArtifactsSpec {
            globs: vec![String::new()],
            max_entries: None,
        });
        assert!(invalid.validate().is_err());
        invalid.capture_artifacts = Some(siftrun_core::CaptureArtifactsSpec {
            globs: Vec::new(),
            max_entries: Some(0),
        });
        assert!(invalid.validate().is_err());
        let invalid_env = runtime
            .submit_experiment(RequestId::new("req_invalid_capture")?, invalid)
            .await;
        assert_eq!(invalid_env.status, EnvelopeStatus::Error);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn artifact_envelopes_shrink_within_4096_bytes_across_tool_data_types() -> Result<(), Box<dyn Error>>
{
    let ws = WorkspaceId::new("ws_envelope_artifacts")?;
    let exp_id = ExperimentId::new("exp_envelope_artifacts")?;
    let busy_tree: Vec<ArtifactEntry> = (0..40usize)
        .map(|idx| {
            let mut entry = phase_a_artifact(
                &format!("runs/tree/really/long/nested/path/segment/number_{idx:03}.pt"),
                ArtifactChangeKind::Created,
                true,
                Some("tree-excerpt"),
            );
            entry.sha256 = Some(siftrun_core::sha256_hex(format!("tree-{idx}").as_bytes()));
            entry
        })
        .collect();
    let runtime_env = siftrun_core::RuntimeEnvSnapshot {
        python_version: Some("3.11.9".to_owned()),
        torch_version: Some("2.4.0".to_owned()),
        cuda_available: Some(true),
        gpu_name: Some("Test GPU".to_owned()),
        gpu_vram_mb: Some(8192),
        bf16_supported: Some(true),
        triton_available: Some(true),
        probe_error: None,
    };
    let mut status_with_tree = WorkspaceStatusData {
        workspace_id: ws.clone(),
        sqlite_schema_version: siftrun_core::SQLITE_SCHEMA_VERSION,
        config_version: siftrun_core::CONFIG_SCHEMA_VERSION,
        counts: siftrun_core::StatusCounts::default(),
        auditor: siftrun_core::AuditorStatus {
            auditor_id: "stub".to_owned(),
            available: true,
            mode: "deterministic_static".to_owned(),
        },
        recent_experiments: Vec::new(),
        runtime_env: Some(runtime_env.clone()),
        artifacts_tree: Some(vec![
            phase_a_artifact("a.txt", ArtifactChangeKind::Created, true, Some("a")),
            phase_a_artifact("b.txt", ArtifactChangeKind::Created, true, Some("b")),
        ]),
        repro_brief: None,
        gpu_live: None,
    };
    let first = siftrun_core::EnvelopeShrinkable::shrink_step(&mut status_with_tree)
        .ok_or("expected tree pop")?;
    assert_eq!(first.omitted_delta, 1);
    assert_eq!(
        status_with_tree.artifacts_tree.as_ref().map(Vec::len),
        Some(1)
    );
    assert!(status_with_tree.runtime_env.is_some());
    let second = siftrun_core::EnvelopeShrinkable::shrink_step(&mut status_with_tree)
        .ok_or("expected tree drop")?;
    assert_eq!(second.omitted_delta, 1);
    assert!(status_with_tree.artifacts_tree.is_none());
    assert!(status_with_tree.runtime_env.is_some());
    let third = siftrun_core::EnvelopeShrinkable::shrink_step(&mut status_with_tree)
        .ok_or("expected env drop")?;
    assert_eq!(third.omitted_delta, 1);
    assert!(status_with_tree.runtime_env.is_none());

    let heavy_status = WorkspaceStatusData {
        workspace_id: ws.clone(),
        sqlite_schema_version: siftrun_core::SQLITE_SCHEMA_VERSION,
        config_version: siftrun_core::CONFIG_SCHEMA_VERSION,
        counts: siftrun_core::StatusCounts::default(),
        auditor: siftrun_core::AuditorStatus {
            auditor_id: "stub".to_owned(),
            available: true,
            mode: "deterministic_static".to_owned(),
        },
        recent_experiments: vec![siftrun_core::ExperimentBrief {
            exp_id: exp_id.clone(),
            name: "tree_run".to_owned(),
            status: ExperimentStatus::Succeeded,
            exit_code: Some(0),
            updated_at_ms: 1_700_000_000_000,
        }],
        runtime_env: Some(runtime_env),
        artifacts_tree: Some(busy_tree),
        repro_brief: None,
        gpu_live: None,
    };
    let status_bounded = ResponseEnvelope::ok(
        "workspace_status",
        RequestId::new("req_ws_tree_stress")?,
        heavy_status,
    )
    .into_bounded_json();
    assert!(status_bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed_status: ResponseEnvelope<WorkspaceStatusData> =
        serde_json::from_str(status_bounded.as_str())?;
    assert!(parsed_status.truncated);

    let big_entries: Vec<ArtifactEntry> = (0..128usize)
        .map(|idx| {
            let mut entry = phase_a_artifact(
                &format!("runs/stress/very/long/nested/path/segment/artifact_{idx:03}.pt"),
                ArtifactChangeKind::Created,
                false,
                None,
            );
            entry.sha256 = Some(siftrun_core::sha256_hex(format!("stress-{idx}").as_bytes()));
            entry
        })
        .collect();
    let big_delta = siftrun_core::ArtifactDelta {
        exp_id: exp_id.clone(),
        entries: big_entries,
        total_bytes_delta: 65_536,
        walk_truncated: false,
        omitted_entries: 0,
    };
    let expected_ref =
        ArtifactRef::new(format!(".siftrun/snapshots/{}.post.tsv", exp_id.as_str()))?;
    let submit_bounded = ResponseEnvelope::ok(
        "exp_submit",
        RequestId::new("req_submit_delta_stress")?,
        ExpSubmitData {
            exp_id: exp_id.clone(),
            status: ExperimentStatus::Succeeded,
            deduplicated: false,
            audit_summary: None,
            exit_code: Some(0),
            summary: None,
            artifact_delta: Some(big_delta.clone()),
            guard_verdict: None,
            queue_position: None,
            gpu_lease: None,
            next_hint: "completed".to_owned(),
        },
    )
    .into_bounded_json();
    assert!(submit_bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed_submit: ResponseEnvelope<ExpSubmitData> =
        serde_json::from_str(submit_bounded.as_str())?;
    assert!(parsed_submit.truncated);
    assert_eq!(
        parsed_submit
            .truncation_meta
            .as_ref()
            .and_then(|meta| meta.artifact_ref.clone()),
        Some(expected_ref.clone())
    );
    if let Some(delta) = parsed_submit
        .data
        .as_ref()
        .and_then(|data| data.artifact_delta.as_ref())
    {
        assert!(delta.omitted_entries > 0);
    }

    let control_bounded = ResponseEnvelope::ok(
        "exp_control",
        RequestId::new("req_control_delta_stress")?,
        ExpControlData {
            action: ControlAction::Status,
            exp_id: Some(exp_id.clone()),
            previous_status: Some(ExperimentStatus::Running),
            current_status: Some(ExperimentStatus::Succeeded),
            new_exp_id: None,
            exit_code: Some(0),
            recovered_exp_ids: Vec::new(),
            audit_summary: None,
            summary: None,
            artifact_delta: Some(big_delta),
            guard_verdict: None,
            queue: None,
            gpu_lease: None,
        },
    )
    .into_bounded_json();
    assert!(control_bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed_control: ResponseEnvelope<ExpControlData> =
        serde_json::from_str(control_bounded.as_str())?;
    assert!(parsed_control.truncated);
    assert_eq!(
        parsed_control
            .truncation_meta
            .as_ref()
            .and_then(|meta| meta.artifact_ref.clone()),
        Some(expected_ref)
    );

    let excerpt = "X".repeat(1_024);
    let artifacts: Vec<ArtifactEntry> = (0..60usize)
        .map(|idx| {
            let mut entry = phase_a_artifact(
                &format!("runs/logs/artifact_{idx:03}.txt"),
                ArtifactChangeKind::Created,
                true,
                Some(excerpt.as_str()),
            );
            entry.sha256 = Some(siftrun_core::sha256_hex(format!("log-{idx}").as_bytes()));
            entry
        })
        .collect();
    let log_bounded = ResponseEnvelope::ok(
        "log_and_metrics",
        RequestId::new("req_log_artifacts_stress")?,
        LogAndMetricsData {
            exp_id: exp_id.clone(),
            mode: LogQueryMode::Artifacts,
            compression: CompressionStats::from_totals(4_096, 2_048, false),
            log_lines: Vec::new(),
            metrics: Vec::new(),
            anomalies_detected: 0,
            artifact_ref: Some(ArtifactRef::new(format!(
                ".siftrun/snapshots/{}.post.tsv",
                exp_id.as_str()
            ))?),
            artifacts,
            compare: None,
            guard_verdict: None,
        },
    )
    .into_bounded_json();
    assert!(log_bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed_log: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(log_bounded.as_str())?;
    assert!(parsed_log.truncated);
    let log_data = parsed_log.data.ok_or("missing log stress data")?;
    assert!(log_data.artifacts.len() < 60);
    assert!(
        log_data
            .artifacts
            .iter()
            .all(|entry| entry.text_excerpt.is_none())
    );
    Ok(())
}

#[test]
fn log_and_metrics_artifacts_fts_scopes_limit_and_scans_beyond_100() -> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("artifacts_fts_regression")?;
    let store = Arc::new(InMemoryStore::new());
    let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9300)));
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
        Arc::new(FakeLogProcessor),
        Arc::new(NoopPaperAuditor),
        Arc::new(FakeClock::new(1_700_003_950_000)),
        make_config(temp.path.clone(), false, 1_000)?,
    )?;
    let ws = WorkspaceId::new("lab_ws")?;

    let exp_old = ExperimentId::new("exp_fts_old")?;
    let exp_newer = ExperimentId::new("exp_fts_newer")?;
    seed_store_workspace_experiment(&store, &ws, &exp_old, 1_000)?;
    seed_store_workspace_experiment(&store, &ws, &exp_newer, 2_000)?;
    store.record_run_artifacts(
        &exp_old,
        &[phase_a_artifact(
            "runs/old/metrics.json",
            ArtifactChangeKind::Created,
            true,
            Some("STARVE_NEEDLE old value"),
        )],
        1_100,
    )?;
    store.record_run_artifacts(
        &exp_newer,
        &[phase_a_artifact(
            "runs/newer/metrics.json",
            ArtifactChangeKind::Created,
            true,
            Some("STARVE_NEEDLE newer value"),
        )],
        2_100,
    )?;

    let exp_a = ExperimentId::new("exp_fts_leak_a")?;
    let exp_b = ExperimentId::new("exp_fts_leak_b")?;
    seed_store_workspace_experiment(&store, &ws, &exp_a, 3_000)?;
    seed_store_workspace_experiment(&store, &ws, &exp_b, 4_000)?;
    let mut entry_a = phase_a_artifact(
        "metrics.json",
        ArtifactChangeKind::Created,
        true,
        Some("alpha only content"),
    );
    entry_a.sha256 = Some(siftrun_core::sha256_hex(b"alpha-only-sha"));
    let mut entry_b = phase_a_artifact(
        "metrics.json",
        ArtifactChangeKind::Created,
        true,
        Some("converged beta content"),
    );
    entry_b.sha256 = Some(siftrun_core::sha256_hex(b"beta-converged-sha"));
    store.record_run_artifacts(&exp_a, &[entry_a], 3_100)?;
    store.record_run_artifacts(&exp_b, &[entry_b.clone()], 4_100)?;

    let exp_c = ExperimentId::new("exp_fts_dup_c")?;
    let exp_d = ExperimentId::new("exp_fts_dup_d")?;
    seed_store_workspace_experiment(&store, &ws, &exp_c, 5_000)?;
    seed_store_workspace_experiment(&store, &ws, &exp_d, 5_100)?;
    let duplicate_entry = phase_a_artifact(
        "shared_metrics.json",
        ArtifactChangeKind::Created,
        true,
        Some("DUPLICATE_NEEDLE shared"),
    );
    store.record_run_artifacts(&exp_c, std::slice::from_ref(&duplicate_entry), 5_200)?;
    store.record_run_artifacts(&exp_d, &[duplicate_entry], 5_300)?;

    let exp_many = ExperimentId::new("exp_fts_many")?;
    seed_store_workspace_experiment(&store, &ws, &exp_many, 6_000)?;
    let mut many_entries = Vec::new();
    for idx in 0..105usize {
        let excerpt = if idx == 104 {
            "BEYOND100_NEEDLE deep artifact".to_owned()
        } else {
            format!("filler artifact {idx}")
        };
        many_entries.push(phase_a_artifact(
            &format!("runs/many/f{idx:03}.txt"),
            ArtifactChangeKind::Created,
            true,
            Some(excerpt.as_str()),
        ));
    }
    store.record_run_artifacts(&exp_many, &many_entries, 6_100)?;

    let starve_env = runtime.query_log_and_metrics(
        RequestId::new("req_fts_starve")?,
        LogAndMetricsInput {
            exp_id: exp_old,
            mode: LogQueryMode::Artifacts,
            query: Some("STARVE_NEEDLE".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(1),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    let starve_data = starve_env.data.ok_or("missing starve data")?;
    assert_eq!(starve_data.artifacts.len(), 1);
    assert_eq!(starve_data.artifacts[0].path_rel, "runs/old/metrics.json");

    let leak_env = runtime.query_log_and_metrics(
        RequestId::new("req_fts_leak")?,
        LogAndMetricsInput {
            exp_id: exp_a,
            mode: LogQueryMode::Artifacts,
            query: Some("converged".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(20),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    let leak_data = leak_env.data.ok_or("missing leak data")?;
    assert!(leak_data.artifacts.is_empty());
    assert!(
        !leak_data
            .artifacts
            .iter()
            .any(|entry| entry.text_excerpt.is_some() || entry.sha256 == entry_b.sha256)
    );

    let dup_env = runtime.query_log_and_metrics(
        RequestId::new("req_fts_dup")?,
        LogAndMetricsInput {
            exp_id: exp_c,
            mode: LogQueryMode::Artifacts,
            query: Some("DUPLICATE_NEEDLE".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(10),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    let dup_data = dup_env.data.ok_or("missing dup data")?;
    assert_eq!(dup_data.artifacts.len(), 1);
    assert_eq!(dup_data.artifacts[0].path_rel, "shared_metrics.json");

    let beyond_env = runtime.query_log_and_metrics(
        RequestId::new("req_fts_beyond_100")?,
        LogAndMetricsInput {
            exp_id: exp_many,
            mode: LogQueryMode::Artifacts,
            query: Some("BEYOND100_NEEDLE".to_owned()),
            stream: None,
            metric_names: None,
            cursor: None,
            limit: Some(10),
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    let beyond_data = beyond_env.data.ok_or("missing beyond data")?;
    assert_eq!(beyond_data.artifacts.len(), 1);
    assert_eq!(beyond_data.artifacts[0].path_rel, "runs/many/f104.txt");
    Ok(())
}

#[test]
fn cancel_fallback_finalizes_pending_capture_at_most_once() -> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("cancel_fallback_capture")?;
        std::fs::write(temp.path.join("train.py"), b"print('train')\n")?;
        let emitted = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::emit_then_wait_for_release(
            vec![(LogStream::Stdout, b"started\n".to_vec())],
            Arc::clone(&emitted),
            Arc::clone(&release),
            Some(0),
            9401,
        ));
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(FakeClock::new(1_700_004_000_000)),
            make_config(temp.path.clone(), false, 1_000)?,
        )?;
        let mut input = sample_submit_input("cancel_fallback_run", None);
        input.run_audit = Some(false);
        input.wait_secs = Some(0);
        let submit_env = runtime
            .submit_experiment(RequestId::new("req_cancel_fallback_submit")?, input)
            .await;
        let exp_id = submit_env.data.ok_or("missing submit data")?.exp_id;
        tokio::time::timeout(Duration::from_secs(2), emitted.notified()).await?;
        std::fs::write(temp.path.join("after_start.pt"), [9u8, 8, 7])?;
        let cancel_env = runtime
            .control_experiment(
                RequestId::new("req_cancel_fallback_cancel")?,
                ExpControlInput {
                    action: ControlAction::Cancel,
                    exp_id: Some(exp_id.clone()),
                    reason: Some("fallback_test".to_owned()),
                    wait_secs: Some(0),
                },
            )
            .await;
        let cancel_data = cancel_env.data.ok_or("missing cancel data")?;
        assert_eq!(
            cancel_data.current_status,
            Some(ExperimentStatus::Cancelled)
        );
        let delta = cancel_data
            .artifact_delta
            .ok_or("fallback cancel missing artifact_delta")?;
        assert!(
            delta
                .entries
                .iter()
                .any(|entry| entry.path_rel == "after_start.pt"
                    && entry.change_kind == ArtifactChangeKind::Created)
        );
        release.notify_waiters();
        let final_record = runtime.wait_for_experiment(&exp_id).await?;
        assert_eq!(final_record.status, ExperimentStatus::Cancelled);
        let persisted = store.list_run_artifacts(&exp_id, 10)?;
        assert_eq!(persisted.len(), 1);
        let status_env = runtime
            .control_experiment(
                RequestId::new("req_cancel_fallback_status")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id.clone()),
                    reason: None,
                    wait_secs: Some(0),
                },
            )
            .await;
        assert_eq!(
            status_env
                .data
                .and_then(|data| data.artifact_delta)
                .as_ref(),
            Some(&delta)
        );
        assert_eq!(store.list_run_artifacts(&exp_id, 10)?.len(), 1);
        runtime.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn artifact_delta_cache_evicts_oldest_entries_at_cap() -> Result<(), Box<dyn Error>> {
    let mut cache = crate::runtime::ArtifactDeltaCache::new();
    let cap = crate::runtime::MAX_CACHED_ARTIFACT_DELTAS;
    let mut exp_ids = Vec::new();
    for idx in 0..cap {
        let exp_id = ExperimentId::new(format!("exp_delta_cache_{idx:03}"))?;
        let delta = siftrun_core::ArtifactDelta {
            exp_id: exp_id.clone(),
            entries: Vec::new(),
            total_bytes_delta: 0,
            walk_truncated: true,
            omitted_entries: 0,
        };
        cache.insert(exp_id.clone(), delta);
        exp_ids.push(exp_id);
    }
    assert_eq!(cache.len(), cap);
    let newest = ExperimentId::new("exp_delta_cache_newest")?;
    let newest_delta = siftrun_core::ArtifactDelta {
        exp_id: newest.clone(),
        entries: Vec::new(),
        total_bytes_delta: 1,
        walk_truncated: true,
        omitted_entries: 0,
    };
    cache.insert(newest.clone(), newest_delta);
    assert_eq!(cache.len(), cap);
    assert!(cache.get(&exp_ids[0]).is_none());
    assert!(cache.get(&exp_ids[1]).is_some());
    assert!(cache.get(&newest).is_some());
    let updated = siftrun_core::ArtifactDelta {
        exp_id: exp_ids[1].clone(),
        entries: Vec::new(),
        total_bytes_delta: 2,
        walk_truncated: true,
        omitted_entries: 0,
    };
    cache.insert(exp_ids[1].clone(), updated);
    assert_eq!(cache.len(), cap);
    assert_eq!(
        cache.get(&exp_ids[1]).map(|delta| delta.total_bytes_delta),
        Some(2)
    );
    Ok(())
}

fn seed_brief_workspace(
    store: &InMemoryStore,
    workspace_id: &WorkspaceId,
) -> Result<(), Box<dyn Error>> {
    store.ensure_workspace(&WorkspaceRecord {
        workspace_id: workspace_id.clone(),
        root_path: ".".to_owned(),
        config_version: siftrun_core::CONFIG_SCHEMA_VERSION,
        created_at_ms: 1,
        updated_at_ms: 1,
    })?;
    Ok(())
}

fn seed_brief_experiment(
    store: &InMemoryStore,
    workspace_id: &WorkspaceId,
    exp_id: &str,
    name: &str,
    status_and_exit: (ExperimentStatus, Option<i32>),
    timing: (i64, i64),
    final_reason: &str,
) -> Result<ExperimentId, Box<dyn Error>> {
    let (status, exit_code) = status_and_exit;
    let (created_at_ms, finished_at_ms) = timing;
    let exp_id = ExperimentId::new(exp_id)?;
    store.create_experiment(&NewExperiment {
        exp_id: exp_id.clone(),
        workspace_id: workspace_id.clone(),
        name: name.to_owned(),
        idempotency_key: None,
        command: vec!["python".to_owned(), "train.py".to_owned()],
        cwd_rel: ".".to_owned(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 60,
        attempt_number: 1,
        parent_exp_id: None,
        created_at_ms,
    })?;
    if status == ExperimentStatus::Queued {
        return Ok(exp_id);
    }
    store.transition_status(&StatusTransition {
        exp_id: exp_id.clone(),
        expected_from: ExperimentStatus::Queued,
        to_status: ExperimentStatus::Running,
        reason: "started".to_owned(),
        exit_code: None,
        os_pid: None,
        now_ms: created_at_ms + 1,
    })?;
    if status == ExperimentStatus::Running {
        return Ok(exp_id);
    }
    store.transition_status(&StatusTransition {
        exp_id: exp_id.clone(),
        expected_from: ExperimentStatus::Running,
        to_status: status,
        reason: final_reason.to_owned(),
        exit_code,
        os_pid: None,
        now_ms: finished_at_ms,
    })?;
    Ok(exp_id)
}

#[test]
fn repro_brief_metric_selection_prefers_loss_then_score_then_latest_finite()
-> Result<(), Box<dyn Error>> {
    let store = InMemoryStore::new();

    let ws_loss = WorkspaceId::new("ws_brief_loss")?;
    seed_brief_workspace(&store, &ws_loss)?;
    let exp_loss = seed_brief_experiment(
        &store,
        &ws_loss,
        "exp_brief_loss_1",
        "train_loss",
        (ExperimentStatus::Succeeded, Some(0)),
        (1_000, 1_100),
        "completed_zero_exit",
    )?;
    store.record_metrics(
        &exp_loss,
        1,
        1_050,
        &[
            ExtractedMetric::from_f64("train/loss", Some(1), None, 0.5, None, false),
            ExtractedMetric::from_f64("train/loss", Some(2), None, 0.2118, None, false),
            ExtractedMetric::from_f64("a_loss", Some(2), None, 0.2118, None, false),
            ExtractedMetric::from_f64("loss", Some(3), None, f64::NAN, None, true),
            ExtractedMetric::from_f64("loss", Some(4), None, f64::INFINITY, None, true),
            ExtractedMetric {
                name: "loss_special".to_owned(),
                step: Some(5),
                epoch: None,
                value_f64: Some(0.0001),
                special_value: Some(MetricSpecialValue::Nan),
                unit: None,
                is_anomaly: true,
            },
            ExtractedMetric::from_f64("acc", Some(2), None, 0.99, None, false),
        ],
    )?;
    let brief_loss = crate::brief::build_repro_brief(&store, &ws_loss)?;
    assert_eq!(
        brief_loss.generated_from_schema,
        siftrun_core::SQLITE_SCHEMA_VERSION
    );
    assert_eq!(brief_loss.best_runs.len(), 1);
    assert_eq!(
        brief_loss.best_runs[0].target_metric.as_deref(),
        Some("a_loss")
    );
    let loss_value = brief_loss.best_runs[0]
        .best_value
        .ok_or("missing loss best_value")?;
    assert!((loss_value - 0.2118).abs() <= 1e-12);
    assert_eq!(brief_loss.best_runs[0].exit_code, Some(0));
    assert!(brief_loss.best_runs[0].git_head.is_none());

    let ws_score = WorkspaceId::new("ws_brief_score")?;
    seed_brief_workspace(&store, &ws_score)?;
    let exp_score = seed_brief_experiment(
        &store,
        &ws_score,
        "exp_brief_score_1",
        "train_score",
        (ExperimentStatus::Succeeded, Some(0)),
        (2_000, 2_100),
        "completed_zero_exit",
    )?;
    store.record_metrics(
        &exp_score,
        1,
        2_050,
        &[
            ExtractedMetric::from_f64("acc", Some(1), None, 0.88, None, false),
            ExtractedMetric::from_f64("f1", Some(1), None, 0.91, None, false),
            ExtractedMetric::from_f64("bleu", Some(1), None, 0.5, None, false),
            ExtractedMetric::from_f64("map", Some(1), None, 0.4, None, false),
            ExtractedMetric::from_f64("psnr", Some(1), None, 0.3, None, false),
            ExtractedMetric::from_f64("ssim", Some(1), None, 0.2, None, false),
            ExtractedMetric::from_f64("acc", Some(2), None, f64::NAN, None, true),
        ],
    )?;
    let brief_score = crate::brief::build_repro_brief(&store, &ws_score)?;
    assert_eq!(
        brief_score.best_runs[0].target_metric.as_deref(),
        Some("f1")
    );
    let score_value = brief_score.best_runs[0]
        .best_value
        .ok_or("missing score best_value")?;
    assert!((score_value - 0.91).abs() <= 1e-12);

    let ws_latest = WorkspaceId::new("ws_brief_latest")?;
    seed_brief_workspace(&store, &ws_latest)?;
    let exp_latest = seed_brief_experiment(
        &store,
        &ws_latest,
        "exp_brief_latest_1",
        "train_latest",
        (ExperimentStatus::Succeeded, Some(0)),
        (3_000, 3_100),
        "completed_zero_exit",
    )?;
    store.record_metrics(
        &exp_latest,
        1,
        3_050,
        &[
            ExtractedMetric::from_f64("grad_norm", Some(5), None, 1.2, None, false),
            ExtractedMetric::from_f64("lr", Some(10), None, 0.001, None, false),
            ExtractedMetric::from_f64("a_metric", Some(10), None, 8.0, None, false),
            ExtractedMetric::from_f64("z_metric", Some(10), None, 7.0, None, false),
        ],
    )?;
    let brief_latest = crate::brief::build_repro_brief(&store, &ws_latest)?;
    assert_eq!(
        brief_latest.best_runs[0].target_metric.as_deref(),
        Some("z_metric")
    );
    let latest_value = brief_latest.best_runs[0]
        .best_value
        .ok_or("missing fallback best_value")?;
    assert!((latest_value - 7.0).abs() <= 1e-12);

    let ws_none = WorkspaceId::new("ws_brief_none")?;
    seed_brief_workspace(&store, &ws_none)?;
    let exp_none = seed_brief_experiment(
        &store,
        &ws_none,
        "exp_brief_none_1",
        "train_none",
        (ExperimentStatus::Succeeded, Some(0)),
        (4_000, 4_100),
        "completed_zero_exit",
    )?;
    store.record_metrics(
        &exp_none,
        1,
        4_050,
        &[
            ExtractedMetric::from_f64("loss", Some(1), None, f64::NAN, None, true),
            ExtractedMetric::from_f64("acc", Some(2), None, f64::INFINITY, None, true),
        ],
    )?;
    let brief_none = crate::brief::build_repro_brief(&store, &ws_none)?;
    assert_eq!(brief_none.best_runs.len(), 1);
    assert!(brief_none.best_runs[0].target_metric.is_none());
    assert!(brief_none.best_runs[0].best_value.is_none());
    Ok(())
}

#[test]
fn repro_brief_checkpoint_detection_and_concrete_artifact_preference() -> Result<(), Box<dyn Error>>
{
    for checkpoint_path in [
        "checkpoints/model.pt",
        "checkpoints/model.PTH",
        "runs/step_10.ckpt",
        "weights/adapter.safetensors",
        "export/network.onnx",
        "runs/weights.bin",
        "models/head.h5",
        "models/encoder.weights",
        "served/model.model",
        "runs/my_checkpoint_state",
        "runs/run_ckpt_final",
        "runs/CKPT-FINAL.dat",
    ] {
        assert!(
            crate::brief::is_checkpoint_path(checkpoint_path),
            "expected checkpoint path: {checkpoint_path}"
        );
    }
    for non_checkpoint_path in [
        "samples/out.png",
        "metrics/summary.json",
        "logs/train.log",
        "checkpoints/readme.md",
        "reports/eval.csv",
    ] {
        assert!(
            !crate::brief::is_checkpoint_path(non_checkpoint_path),
            "expected non-checkpoint path: {non_checkpoint_path}"
        );
    }

    let store = InMemoryStore::new();
    let ws = WorkspaceId::new("ws_brief_artifacts")?;
    seed_brief_workspace(&store, &ws)?;
    let exp_id = seed_brief_experiment(
        &store,
        &ws,
        "exp_brief_artifacts_1",
        "train_artifacts",
        (ExperimentStatus::Succeeded, Some(0)),
        (1_000, 1_100),
        "completed_zero_exit",
    )?;
    store.record_run_artifacts(
        &exp_id,
        &[
            phase_a_artifact(
                "checkpoints/model.pt",
                ArtifactChangeKind::Created,
                false,
                None,
            ),
            phase_a_artifact(
                "metrics/summary.json",
                ArtifactChangeKind::Modified,
                true,
                Some("{}"),
            ),
            phase_a_artifact("samples/out.png", ArtifactChangeKind::Created, false, None),
        ],
        1_050,
    )?;
    store.record_run_artifacts(
        &exp_id,
        &[
            phase_a_artifact("unchanged/a.png", ArtifactChangeKind::Present, false, None),
            phase_a_artifact(
                "unchanged/b.json",
                ArtifactChangeKind::Present,
                true,
                Some("{}"),
            ),
            phase_a_artifact(
                "unchanged/c.log",
                ArtifactChangeKind::Present,
                true,
                Some("log"),
            ),
        ],
        2_000,
    )?;
    let brief = crate::brief::build_repro_brief(&store, &ws)?;
    assert_eq!(brief.latest_artifacts.len(), 3);
    assert!(
        brief
            .latest_artifacts
            .iter()
            .all(|artifact| artifact.change_kind != ArtifactChangeKind::Present)
    );
    let checkpoint = brief
        .latest_artifacts
        .iter()
        .find(|artifact| artifact.path_rel == "checkpoints/model.pt")
        .ok_or("missing checkpoint artifact")?;
    assert!(checkpoint.is_checkpoint);
    assert_eq!(checkpoint.change_kind, ArtifactChangeKind::Created);
    let sample = brief
        .latest_artifacts
        .iter()
        .find(|artifact| artifact.path_rel == "samples/out.png")
        .ok_or("missing sample artifact")?;
    assert!(!sample.is_checkpoint);
    Ok(())
}

#[test]
fn repro_brief_open_failures_respects_supersession_order_and_reason_codes()
-> Result<(), Box<dyn Error>> {
    let store = InMemoryStore::new();

    let ws_superseded = WorkspaceId::new("ws_brief_superseded")?;
    seed_brief_workspace(&store, &ws_superseded)?;
    let _old_failure = seed_brief_experiment(
        &store,
        &ws_superseded,
        "exp_brief_superseded_fail",
        "run_a",
        (ExperimentStatus::Failed, Some(1)),
        (1_000, 1_100),
        "non_zero_exit:1",
    )?;
    let _new_success = seed_brief_experiment(
        &store,
        &ws_superseded,
        "exp_brief_superseded_ok",
        "run_a",
        (ExperimentStatus::Succeeded, Some(0)),
        (2_000, 2_100),
        "completed_zero_exit",
    )?;
    let brief_superseded = crate::brief::build_repro_brief(&store, &ws_superseded)?;
    assert!(brief_superseded.open_failures.is_empty());

    let ws_later_failure = WorkspaceId::new("ws_brief_later_failure")?;
    seed_brief_workspace(&store, &ws_later_failure)?;
    let _old_success = seed_brief_experiment(
        &store,
        &ws_later_failure,
        "exp_brief_later_ok",
        "run_b",
        (ExperimentStatus::Succeeded, Some(0)),
        (1_000, 1_100),
        "completed_zero_exit",
    )?;
    let later_failure = seed_brief_experiment(
        &store,
        &ws_later_failure,
        "exp_brief_later_fail",
        "run_b",
        (ExperimentStatus::Failed, Some(1)),
        (2_000, 2_100),
        "non_zero_exit:1",
    )?;
    let brief_later = crate::brief::build_repro_brief(&store, &ws_later_failure)?;
    assert_eq!(brief_later.open_failures.len(), 1);
    assert_eq!(brief_later.open_failures[0].exp_id, later_failure);
    assert_eq!(brief_later.open_failures[0].name, "run_b");
    assert_eq!(brief_later.open_failures[0].reason_code, "non_zero_exit:1");

    let cases = [
        (
            "ws_brief_reason_exit",
            "exp_brief_reason_exit",
            "exit_case",
            ExperimentStatus::Failed,
            Some(1),
            "submitted",
            "exit_code:1",
        ),
        (
            "ws_brief_reason_timeout",
            "exp_brief_reason_timeout",
            "timeout_case",
            ExperimentStatus::TimedOut,
            None,
            "running",
            "timed_out",
        ),
        (
            "ws_brief_reason_orphan",
            "exp_brief_reason_orphan",
            "orphan_case",
            ExperimentStatus::Orphaned,
            None,
            "queued",
            "orphaned",
        ),
        (
            "ws_brief_reason_event",
            "exp_brief_reason_event",
            "event_case",
            ExperimentStatus::Failed,
            None,
            "audit_failed",
            "audit_failed",
        ),
        (
            "ws_brief_reason_failed",
            "exp_brief_reason_failed",
            "failed_case",
            ExperimentStatus::Failed,
            None,
            "submitted",
            "failed",
        ),
    ];
    for (ws_raw, exp_raw, name, status, exit_code, final_reason, expected_reason) in cases {
        let ws = WorkspaceId::new(ws_raw)?;
        seed_brief_workspace(&store, &ws)?;
        let _exp = seed_brief_experiment(
            &store,
            &ws,
            exp_raw,
            name,
            (status, exit_code),
            (1_000, 1_100),
            final_reason,
        )?;
        let brief = crate::brief::build_repro_brief(&store, &ws)?;
        assert_eq!(brief.open_failures.len(), 1);
        assert_eq!(brief.open_failures[0].reason_code, expected_reason);
    }

    let ws_cap = WorkspaceId::new("ws_brief_failure_cap")?;
    seed_brief_workspace(&store, &ws_cap)?;
    for (idx, name) in ["f1", "f2", "f3", "f4"].into_iter().enumerate() {
        let created = 1_000 + i64::try_from(idx)? * 1_000;
        let exp_id = format!("exp_brief_cap_{idx}");
        let _exp = seed_brief_experiment(
            &store,
            &ws_cap,
            &exp_id,
            name,
            (ExperimentStatus::Failed, Some(1)),
            (created, created + 100),
            "non_zero_exit:1",
        )?;
    }
    let brief_cap = crate::brief::build_repro_brief(&store, &ws_cap)?;
    let names: Vec<&str> = brief_cap
        .open_failures
        .iter()
        .map(|failure| failure.name.as_str())
        .collect();
    assert_eq!(names, vec!["f4", "f3", "f2"]);
    Ok(())
}

#[test]
fn repro_brief_enforces_800_byte_budget_and_envelope_drops_brief_before_env()
-> Result<(), Box<dyn Error>> {
    let store = InMemoryStore::new();
    let ws = WorkspaceId::new("ws_brief_adversarial")?;
    seed_brief_workspace(&store, &ws)?;
    let huge_name = format!("run_{}", "x".repeat(2_000));
    let exp_ok = seed_brief_experiment(
        &store,
        &ws,
        "exp_brief_adversarial_ok",
        &huge_name,
        (ExperimentStatus::Succeeded, Some(0)),
        (1_000, 1_100),
        "completed_zero_exit",
    )?;
    let huge_loss_name = format!("loss_{}", "m".repeat(2_000));
    store.record_metrics(
        &exp_ok,
        1,
        1_050,
        &[
            ExtractedMetric::from_f64(huge_loss_name, Some(1), None, 0.123_456, None, false),
            ExtractedMetric::from_f64("acc", Some(1), None, 0.5, None, false),
        ],
    )?;
    let huge_paths = [
        format!("{}/checkpoint.pt", "deep/".repeat(400)),
        format!("{}/artifact.bin", "wide/".repeat(400)),
        format!("{}/output.json", "nested/".repeat(400)),
    ];
    let huge_entries: Vec<ArtifactEntry> = huge_paths
        .iter()
        .map(|path| phase_a_artifact(path, ArtifactChangeKind::Created, false, None))
        .collect();
    store.record_run_artifacts(&exp_ok, &huge_entries, 1_050)?;
    let huge_failure_name = format!("failed_{}", "y".repeat(2_000));
    let _exp_fail = seed_brief_experiment(
        &store,
        &ws,
        "exp_brief_adversarial_fail",
        &huge_failure_name,
        (ExperimentStatus::Failed, None),
        (2_000, 2_100),
        &"r".repeat(2_000),
    )?;
    let brief = crate::brief::build_repro_brief(&store, &ws)?;
    let brief_bytes = serde_json::to_vec(&brief)?;
    assert!(
        brief_bytes.len() <= siftrun_core::MAX_REPRO_BRIEF_BYTES,
        "repro brief exceeded 800B: {}",
        brief_bytes.len()
    );
    assert_eq!(brief.best_runs.len(), 1);
    assert_eq!(brief.best_runs[0].name.len(), 64);
    assert!(
        brief.best_runs[0]
            .target_metric
            .as_deref()
            .is_some_and(|metric| metric.len() == 64)
    );

    let envelope_brief = siftrun_core::ReproBrief {
        best_runs: vec![siftrun_core::BriefRun {
            exp_id: ExperimentId::new("exp_envelope_brief")?,
            name: "n".repeat(80),
            exit_code: Some(0),
            target_metric: Some("l".repeat(80)),
            best_value: Some(0.123456),
            git_head: None,
        }],
        latest_artifacts: vec![siftrun_core::BriefArtifact {
            path_rel: "p".repeat(80),
            change_kind: ArtifactChangeKind::Created,
            size_bytes: 123_456,
            is_checkpoint: true,
        }],
        open_failures: vec![siftrun_core::BriefFailure {
            exp_id: ExperimentId::new("exp_envelope_fail")?,
            name: "f".repeat(60),
            reason_code: "r".repeat(60),
        }],
        target_claims: Vec::new(),
        generated_from_schema: siftrun_core::SQLITE_SCHEMA_VERSION,
    };
    assert!(serde_json::to_vec(&envelope_brief)?.len() <= siftrun_core::MAX_REPRO_BRIEF_BYTES);
    let huge_env = siftrun_core::RuntimeEnvSnapshot {
        python_version: None,
        torch_version: None,
        cuda_available: Some(true),
        gpu_name: Some("G".repeat(3_300)),
        gpu_vram_mb: Some(8_192),
        bf16_supported: None,
        triton_available: None,
        probe_error: None,
    };
    let heavy_status = WorkspaceStatusData {
        workspace_id: ws.clone(),
        sqlite_schema_version: siftrun_core::SQLITE_SCHEMA_VERSION,
        config_version: siftrun_core::CONFIG_SCHEMA_VERSION,
        counts: siftrun_core::StatusCounts::default(),
        auditor: siftrun_core::AuditorStatus {
            auditor_id: "stub".to_owned(),
            available: true,
            mode: "deterministic_static".to_owned(),
        },
        recent_experiments: Vec::new(),
        runtime_env: Some(huge_env),
        artifacts_tree: None,
        repro_brief: Some(envelope_brief),
        gpu_live: None,
    };
    assert!(serde_json::to_string(&heavy_status)?.len() > MAX_ENVELOPE_BYTES);
    let mut escalation_status = heavy_status.clone();
    let first = siftrun_core::EnvelopeShrinkable::shrink_step(&mut escalation_status)
        .ok_or("expected repro_brief drop")?;
    assert_eq!(first.omitted_delta, 1);
    assert!(escalation_status.repro_brief.is_none());
    assert!(escalation_status.runtime_env.is_some());
    let second = siftrun_core::EnvelopeShrinkable::shrink_step(&mut escalation_status)
        .ok_or("expected runtime_env drop")?;
    assert_eq!(second.omitted_delta, 1);
    assert!(escalation_status.runtime_env.is_none());
    assert!(siftrun_core::EnvelopeShrinkable::shrink_step(&mut escalation_status).is_none());

    let bounded = ResponseEnvelope::ok(
        "workspace_status",
        RequestId::new("req_brief_budget")?,
        heavy_status,
    )
    .into_bounded_json();
    assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed: ResponseEnvelope<WorkspaceStatusData> = serde_json::from_str(bounded.as_str())?;
    assert!(parsed.truncated);
    let data = parsed.data.ok_or("missing bounded workspace status data")?;
    assert!(data.repro_brief.is_none());
    assert!(data.runtime_env.is_some());
    Ok(())
}

#[test]
fn workspace_status_repro_brief_is_opt_in_zero_extra_bytes_and_bounded()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("workspace_repro_brief")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(8402)));
        let clock = Arc::new(FakeClock::new(1_700_001_300_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;
        let ws = WorkspaceId::new("lab_ws")?;
        let exp_ok = seed_brief_experiment(
            &store,
            &ws,
            "exp_ws_brief_ok",
            "train_ok",
            (ExperimentStatus::Succeeded, Some(0)),
            (1_700_001_200_000, 1_700_001_200_500),
            "completed_zero_exit",
        )?;
        store.record_metrics(
            &exp_ok,
            1,
            1_700_001_200_100,
            &[
                ExtractedMetric::from_f64("loss", Some(1), None, 0.45, None, false),
                ExtractedMetric::from_f64("loss", Some(2), None, 0.2118, None, false),
            ],
        )?;
        store.record_run_artifacts(
            &exp_ok,
            &[phase_a_artifact(
                "checkpoints/model.pt",
                ArtifactChangeKind::Created,
                false,
                None,
            )],
            1_700_001_200_500,
        )?;
        let _exp_fail = seed_brief_experiment(
            &store,
            &ws,
            "exp_ws_brief_fail",
            "failed_run",
            (ExperimentStatus::Failed, Some(1)),
            (1_700_001_250_000, 1_700_001_250_500),
            "non_zero_exit:1",
        )?;
        let base_input = WorkspaceStatusInput {
            recent_limit: Some(5),
            include_runtime_env: None,
            include_artifacts_tree: None,
            include_repro_brief: None,
            include_gpu_live: None,
        };
        let default_json = runtime
            .workspace_status_json(RequestId::new("req_brief_same")?, base_input.clone())
            .await;
        assert!(!default_json.as_str().contains("\"repro_brief\""));
        let false_json = runtime
            .workspace_status_json(
                RequestId::new("req_brief_same")?,
                WorkspaceStatusInput {
                    include_repro_brief: Some(false),
                    ..base_input.clone()
                },
            )
            .await;
        assert_eq!(default_json.as_str(), false_json.as_str());
        let parsed_default: ResponseEnvelope<WorkspaceStatusData> =
            serde_json::from_str(default_json.as_str())?;
        assert!(
            parsed_default
                .data
                .ok_or("missing default workspace status data")?
                .repro_brief
                .is_none()
        );

        let true_json = runtime
            .workspace_status_json(
                RequestId::new("req_brief_true")?,
                WorkspaceStatusInput {
                    include_repro_brief: Some(true),
                    ..base_input
                },
            )
            .await;
        assert!(true_json.len() <= MAX_ENVELOPE_BYTES);
        let parsed_true: ResponseEnvelope<WorkspaceStatusData> =
            serde_json::from_str(true_json.as_str())?;
        assert_eq!(parsed_true.status, EnvelopeStatus::Ok);
        let data = parsed_true
            .data
            .ok_or("missing workspace status repro brief data")?;
        let brief = data.repro_brief.ok_or("missing repro_brief")?;
        let brief_bytes = serde_json::to_vec(&brief)?;
        assert!(brief_bytes.len() <= siftrun_core::MAX_REPRO_BRIEF_BYTES);
        assert_eq!(brief.best_runs.len(), 1);
        assert_eq!(brief.best_runs[0].exp_id, exp_ok);
        assert_eq!(brief.best_runs[0].name, "train_ok");
        assert_eq!(brief.best_runs[0].target_metric.as_deref(), Some("loss"));
        let best_value = brief.best_runs[0]
            .best_value
            .ok_or("missing repro brief best_value")?;
        assert!((best_value - 0.2118).abs() <= 1e-12);
        assert!(
            brief
                .latest_artifacts
                .iter()
                .any(|artifact| artifact.path_rel == "checkpoints/model.pt"
                    && artifact.is_checkpoint)
        );
        assert!(
            brief
                .open_failures
                .iter()
                .any(|failure| failure.name == "failed_run")
        );
        assert_eq!(
            brief.generated_from_schema,
            siftrun_core::SQLITE_SCHEMA_VERSION
        );
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn repro_brief_exact_timestamp_tie_does_not_suppress_failure() -> Result<(), Box<dyn Error>> {
    let store = InMemoryStore::new();
    let ws = WorkspaceId::new("ws_brief_tie_supersession")?;
    seed_brief_workspace(&store, &ws)?;
    let _succeeded = seed_brief_experiment(
        &store,
        &ws,
        "exp_1000_9",
        "train",
        (ExperimentStatus::Succeeded, Some(0)),
        (900, 1_000),
        "completed_zero_exit",
    )?;
    let failed = seed_brief_experiment(
        &store,
        &ws,
        "exp_1000_10",
        "train",
        (ExperimentStatus::Failed, Some(1)),
        (900, 1_000),
        "non_zero_exit:1",
    )?;
    let brief = crate::brief::build_repro_brief(&store, &ws)?;
    assert_eq!(brief.open_failures.len(), 1);
    assert_eq!(brief.open_failures[0].exp_id, failed);
    assert_eq!(brief.open_failures[0].name, "train");
    assert_eq!(brief.open_failures[0].reason_code, "non_zero_exit:1");
    Ok(())
}

#[test]
fn repro_brief_filters_superseded_failures_before_open_failure_cap() -> Result<(), Box<dyn Error>> {
    let store = InMemoryStore::new();
    let ws = WorkspaceId::new("ws_brief_supersession_cap")?;
    seed_brief_workspace(&store, &ws)?;
    for (idx, (fail_ts, succ_ts)) in [(2_000i64, 3_000i64), (2_100, 3_100), (2_200, 3_200)]
        .into_iter()
        .enumerate()
    {
        let suffix = idx + 1;
        let name = format!("sup_case_{suffix}");
        let fail_id = format!("exp_brief_sup_fail_{suffix}");
        let succ_id = format!("exp_brief_sup_ok_{suffix}");
        let _fail = seed_brief_experiment(
            &store,
            &ws,
            &fail_id,
            &name,
            (ExperimentStatus::Failed, Some(1)),
            (fail_ts - 100, fail_ts),
            "non_zero_exit:1",
        )?;
        let _succ = seed_brief_experiment(
            &store,
            &ws,
            &succ_id,
            &name,
            (ExperimentStatus::Succeeded, Some(0)),
            (succ_ts - 100, succ_ts),
            "completed_zero_exit",
        )?;
    }
    for (exp_id, name, ts) in [
        ("exp_brief_open_1", "open_1", 1_000i64),
        ("exp_brief_open_2", "open_2", 1_100),
        ("exp_brief_open_3", "open_3", 1_200),
        ("exp_brief_open_4", "open_4", 1_300),
    ] {
        let _open = seed_brief_experiment(
            &store,
            &ws,
            exp_id,
            name,
            (ExperimentStatus::Failed, Some(1)),
            (ts - 100, ts),
            "non_zero_exit:1",
        )?;
    }
    let brief = crate::brief::build_repro_brief(&store, &ws)?;
    let names: Vec<&str> = brief
        .open_failures
        .iter()
        .map(|failure| failure.name.as_str())
        .collect();
    assert_eq!(names, vec!["open_4", "open_3", "open_2"]);
    Ok(())
}

#[test]
fn repro_brief_deleted_artifacts_do_not_evict_created_checkpoint() -> Result<(), Box<dyn Error>> {
    let store = InMemoryStore::new();
    let ws = WorkspaceId::new("ws_brief_deleted_artifact_priority")?;
    seed_brief_workspace(&store, &ws)?;
    let exp_id = seed_brief_experiment(
        &store,
        &ws,
        "exp_brief_deleted_priority",
        "train_deleted_priority",
        (ExperimentStatus::Succeeded, Some(0)),
        (1_000, 1_100),
        "completed_zero_exit",
    )?;
    store.record_run_artifacts(
        &exp_id,
        &[
            phase_a_artifact("a_old.tmp", ArtifactChangeKind::Deleted, false, None),
            phase_a_artifact("b_old.tmp", ArtifactChangeKind::Deleted, false, None),
            phase_a_artifact("c_old.tmp", ArtifactChangeKind::Deleted, false, None),
            phase_a_artifact(
                "checkpoints/model.pt",
                ArtifactChangeKind::Created,
                false,
                None,
            ),
        ],
        1_050,
    )?;
    let brief = crate::brief::build_repro_brief(&store, &ws)?;
    assert_eq!(brief.latest_artifacts.len(), 3);
    assert_eq!(brief.latest_artifacts[0].path_rel, "checkpoints/model.pt");
    assert_eq!(
        brief.latest_artifacts[0].change_kind,
        ArtifactChangeKind::Created
    );
    assert!(brief.latest_artifacts[0].is_checkpoint);
    assert!(
        brief
            .latest_artifacts
            .iter()
            .any(|artifact| artifact.path_rel == "a_old.tmp"
                && artifact.change_kind == ArtifactChangeKind::Deleted)
    );
    Ok(())
}

#[test]
fn repro_brief_deduplicates_artifact_paths_across_priority_buckets() -> Result<(), Box<dyn Error>> {
    let store = InMemoryStore::new();
    let ws = WorkspaceId::new("ws_brief_cross_bucket_dedup")?;
    seed_brief_workspace(&store, &ws)?;
    let older_ok = seed_brief_experiment(
        &store,
        &ws,
        "exp_brief_dedup_old",
        "train_dedup_old",
        (ExperimentStatus::Succeeded, Some(0)),
        (900, 1_000),
        "completed_zero_exit",
    )?;
    let newer_ok = seed_brief_experiment(
        &store,
        &ws,
        "exp_brief_dedup_new",
        "train_dedup_new",
        (ExperimentStatus::Succeeded, Some(0)),
        (1_900, 2_000),
        "completed_zero_exit",
    )?;
    store.record_run_artifacts(
        &older_ok,
        &[
            phase_a_artifact(
                "checkpoints/model.pt",
                ArtifactChangeKind::Created,
                false,
                None,
            ),
            phase_a_artifact(
                "checkpoints/other.pt",
                ArtifactChangeKind::Created,
                false,
                None,
            ),
        ],
        1_000,
    )?;
    store.record_run_artifacts(
        &newer_ok,
        &[
            phase_a_artifact(
                "checkpoints/model.pt",
                ArtifactChangeKind::Present,
                false,
                None,
            ),
            phase_a_artifact(
                "checkpoints/other.pt",
                ArtifactChangeKind::Deleted,
                false,
                None,
            ),
        ],
        2_000,
    )?;
    let brief = crate::brief::build_repro_brief(&store, &ws)?;
    assert_eq!(brief.latest_artifacts.len(), 2);
    for path in ["checkpoints/model.pt", "checkpoints/other.pt"] {
        let matches: Vec<&siftrun_core::BriefArtifact> = brief
            .latest_artifacts
            .iter()
            .filter(|artifact| artifact.path_rel == path)
            .collect();
        assert_eq!(matches.len(), 1, "path duplicated: {path}");
        assert_eq!(matches[0].change_kind, ArtifactChangeKind::Created);
        assert!(matches[0].is_checkpoint);
    }
    Ok(())
}

#[test]
fn snapshot_rollup_r3_200_pngs_compacts_inline_delta_under_650b_and_persists_losslessly()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("snapshot_rollup_r3_200")?;
        std::fs::write(temp.path.join("train.py"), b"print('diffusion')\n")?;
        let mut create = Vec::with_capacity(202);
        let mut expected_png_bytes = 0u64;
        for idx in 0..200usize {
            let mut payload = b"\x89PNG\r\n\x1a\n".to_vec();
            payload.extend_from_slice(format!("frame_{idx:04}").as_bytes());
            expected_png_bytes =
                expected_png_bytes.saturating_add(u64::try_from(payload.len()).unwrap_or(0));
            create.push((format!("exps/moons/images/{idx:04}.png"), payload));
        }
        let model_bytes = vec![0u8, 1, 2, 3, 4, 5, 6, 7, 255, 254];
        let frames_bytes = b"\x93NUMPY\x01\x00frames_payload_bytes".to_vec();
        create.push(("exps/moons/model.pth".to_owned(), model_bytes.clone()));
        create.push(("exps/moons/frames.npy".to_owned(), frames_bytes.clone()));
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(SnapshotSideEffectExecutor {
            create,
            delete: Vec::new(),
        });
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(FakeClock::new(1_700_005_000_000)),
            make_config(temp.path.clone(), false, 1_000)?,
        )?;
        let mut input = sample_submit_input("r3_diffusion_run", None);
        input.run_audit = Some(false);
        input.wait_secs = Some(30);
        let submit_env = runtime
            .submit_experiment(RequestId::new("req_r3_rollup_submit")?, input)
            .await;
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let submit_data = submit_env.data.ok_or("missing r3 submit data")?;
        assert_eq!(submit_data.status, ExperimentStatus::Succeeded);
        let exp_id = submit_data.exp_id.clone();
        let delta = submit_data
            .artifact_delta
            .ok_or("missing r3 artifact_delta")?;
        assert!(delta.validate().is_ok());
        assert!(!delta.walk_truncated);
        assert_eq!(delta.omitted_entries, 0);
        assert_eq!(delta.entries.len(), 3);
        for entry in &delta.entries {
            assert!(entry.validate().is_ok());
            assert_eq!(entry.text_excerpt, None);
        }
        let frames_entry = delta
            .entries
            .iter()
            .find(|entry| entry.path_rel == "exps/moons/frames.npy")
            .ok_or("missing exps/moons/frames.npy")?;
        assert_eq!(
            frames_entry.sha256.as_deref(),
            Some(siftrun_core::sha256_hex(&frames_bytes).as_str())
        );
        let model_entry = delta
            .entries
            .iter()
            .find(|entry| entry.path_rel == "exps/moons/model.pth")
            .ok_or("missing exps/moons/model.pth")?;
        assert_eq!(
            model_entry.sha256.as_deref(),
            Some(siftrun_core::sha256_hex(&model_bytes).as_str())
        );
        let rollup_entry = delta
            .entries
            .iter()
            .find(|entry| entry.path_rel == "exps/moons/images/*.png [200 files]")
            .ok_or("missing rolled-up png entry")?;
        assert_eq!(rollup_entry.change_kind, ArtifactChangeKind::Created);
        assert_eq!(rollup_entry.size_bytes, expected_png_bytes);
        assert_eq!(rollup_entry.sha256, None);
        assert_eq!(rollup_entry.mtime_ms, None);
        assert!(!rollup_entry.is_text);
        assert_eq!(rollup_entry.text_excerpt, None);
        let delta_json = serde_json::to_string(&delta)?;
        assert!(
            delta_json.len() < 650,
            "rolled-up r3 ArtifactDelta exceeded 650B: {}B ({delta_json})",
            delta_json.len()
        );

        let persisted = store.list_run_artifacts(&exp_id, 512)?;
        assert_eq!(persisted.len(), 202);
        assert!(
            persisted
                .iter()
                .any(|entry| entry.path_rel == "exps/moons/images/0000.png")
        );
        assert!(
            persisted
                .iter()
                .any(|entry| entry.path_rel == "exps/moons/images/0199.png")
        );
        assert!(
            persisted
                .iter()
                .any(|entry| entry.path_rel == "exps/moons/model.pth")
        );
        assert!(
            persisted
                .iter()
                .any(|entry| entry.path_rel == "exps/moons/frames.npy")
        );

        let tree_env = runtime
            .workspace_status(
                RequestId::new("req_r3_rollup_tree")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: None,
                    include_artifacts_tree: Some(true),
                    include_repro_brief: Some(true),
                    include_gpu_live: None,
                },
            )
            .await;
        let tree = tree_env
            .data
            .ok_or("missing r3 tree data")?
            .artifacts_tree
            .ok_or("missing r3 artifacts_tree")?;
        assert_eq!(tree.len(), 3);
        assert!(
            tree.iter()
                .any(|entry| entry.path_rel == "exps/moons/images/*.png [200 files]")
        );
        assert!(tree.iter().all(|entry| {
            entry.sha256.is_none()
                && entry.mtime_ms.is_none()
                && entry.text_excerpt.is_none()
                && entry.validate().is_ok()
        }));
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn compact_artifact_entries_rollup_edge_cases_and_validation() -> Result<(), Box<dyn Error>> {
    let make_entry = |path_rel: &str, kind: ArtifactChangeKind, size_bytes: u64| ArtifactEntry {
        path_rel: path_rel.to_owned(),
        change_kind: kind,
        size_bytes,
        sha256: Some(siftrun_core::sha256_hex(path_rel.as_bytes())),
        mtime_ms: Some(1_700_005_100_000),
        is_text: path_rel.ends_with(".json") || path_rel.ends_with(".txt"),
        text_excerpt: None,
    };

    let three_siblings = vec![
        make_entry("imgs/0.png", ArtifactChangeKind::Created, 10),
        make_entry("imgs/1.png", ArtifactChangeKind::Created, 20),
        make_entry("imgs/2.png", ArtifactChangeKind::Created, 30),
    ];
    let (kept_three, omitted_three) =
        crate::snapshot::compact_artifact_entries_for_envelope(three_siblings, 24);
    assert_eq!(omitted_three, 0);
    assert_eq!(kept_three.len(), 3);
    assert!(kept_three.iter().all(|entry| entry.validate().is_ok()));

    let deleted_temps = vec![
        make_entry("tmp/a.tmp", ArtifactChangeKind::Deleted, 100),
        make_entry("tmp/b.tmp", ArtifactChangeKind::Deleted, 200),
        make_entry("tmp/c.tmp", ArtifactChangeKind::Deleted, 300),
        make_entry("tmp/d.tmp", ArtifactChangeKind::Deleted, 400),
    ];
    let (rolled_deleted, omitted_deleted) =
        crate::snapshot::compact_artifact_entries_for_envelope(deleted_temps, 24);
    assert_eq!(omitted_deleted, 0);
    assert_eq!(rolled_deleted.len(), 1);
    assert_eq!(rolled_deleted[0].path_rel, "tmp/*.tmp [4 files]");
    assert_eq!(rolled_deleted[0].change_kind, ArtifactChangeKind::Deleted);
    assert_eq!(rolled_deleted[0].size_bytes, 1_000);
    assert_eq!(rolled_deleted[0].sha256, None);
    assert_eq!(rolled_deleted[0].mtime_ms, None);
    assert!(!rolled_deleted[0].is_text);
    assert_eq!(rolled_deleted[0].text_excerpt, None);
    assert!(rolled_deleted[0].validate().is_ok());

    let mut protected = Vec::new();
    for idx in 1..=5usize {
        protected.push(make_entry(
            &format!("ckpts/ckpt_{idx:02}.pt"),
            ArtifactChangeKind::Created,
            500,
        ));
    }
    for name in [
        "ckpts/checkpoint_a.tar",
        "ckpts/checkpoint_b.tar",
        "ckpts/checkpoint_c.tar",
        "ckpts/checkpoint_d.tar",
    ] {
        protected.push(make_entry(name, ArtifactChangeKind::Created, 600));
    }
    for name in [
        "runs/metrics.json",
        "runs/eval.json",
        "runs/results.json",
        "runs/summary.json",
        "runs/report.json",
    ] {
        protected.push(make_entry(name, ArtifactChangeKind::Created, 128));
    }
    for idx in 1..=4usize {
        protected.push(make_entry(
            &format!("runs/cfg_{idx}.json"),
            ArtifactChangeKind::Created,
            64,
        ));
    }
    let (kept_protected, omitted_protected) =
        crate::snapshot::compact_artifact_entries_for_envelope(protected, 24);
    assert_eq!(omitted_protected, 0);
    assert_eq!(kept_protected.len(), 15);
    assert!(kept_protected.iter().all(|entry| entry.validate().is_ok()));
    for idx in 1..=5usize {
        assert!(
            kept_protected
                .iter()
                .any(|entry| entry.path_rel == format!("ckpts/ckpt_{idx:02}.pt"))
        );
    }
    for name in [
        "runs/metrics.json",
        "runs/eval.json",
        "runs/results.json",
        "runs/summary.json",
        "runs/report.json",
        "runs/*.json [4 files]",
    ] {
        assert!(
            kept_protected.iter().any(|entry| entry.path_rel == name),
            "missing expected entry {name}"
        );
    }

    let root_and_extensionless = vec![
        make_entry("a.png", ArtifactChangeKind::Created, 10),
        make_entry("b.png", ArtifactChangeKind::Created, 20),
        make_entry("c.png", ArtifactChangeKind::Created, 30),
        make_entry("d.PNG", ArtifactChangeKind::Created, 40),
        make_entry("raw/f1", ArtifactChangeKind::Modified, 5),
        make_entry("raw/f2", ArtifactChangeKind::Modified, 6),
        make_entry("raw/f3", ArtifactChangeKind::Modified, 7),
        make_entry("raw/f4", ArtifactChangeKind::Modified, 8),
        make_entry(".gitignore", ArtifactChangeKind::Present, u64::MAX - 5),
        make_entry(".env", ArtifactChangeKind::Present, 10),
        make_entry("LICENSE", ArtifactChangeKind::Present, 20),
        make_entry("Makefile", ArtifactChangeKind::Present, 30),
    ];
    let (rolled_misc, omitted_misc) =
        crate::snapshot::compact_artifact_entries_for_envelope(root_and_extensionless, 24);
    assert_eq!(omitted_misc, 0);
    assert_eq!(rolled_misc.len(), 3);
    assert!(rolled_misc.iter().all(|entry| entry.validate().is_ok()));
    let root_extless = rolled_misc
        .iter()
        .find(|entry| entry.path_rel == "* [4 files]")
        .ok_or("missing root extensionless rollup")?;
    assert_eq!(root_extless.size_bytes, u64::MAX);
    assert_eq!(root_extless.change_kind, ArtifactChangeKind::Present);
    let root_png = rolled_misc
        .iter()
        .find(|entry| entry.path_rel == "*.png [4 files]")
        .ok_or("missing root png rollup")?;
    assert_eq!(root_png.size_bytes, 100);
    let nested_extless = rolled_misc
        .iter()
        .find(|entry| entry.path_rel == "raw/* [4 files]")
        .ok_or("missing nested extensionless rollup")?;
    assert_eq!(nested_extless.size_bytes, 26);

    let mut overflow_inputs = Vec::new();
    for idx in 0..20usize {
        overflow_inputs.push(make_entry(
            &format!("dir_{idx:02}/item.txt"),
            ArtifactChangeKind::Created,
            10,
        ));
    }
    for idx in 0..6usize {
        overflow_inputs.push(make_entry(
            &format!("bulk/p{idx:02}.png"),
            ArtifactChangeKind::Created,
            10,
        ));
    }
    overflow_inputs.push(make_entry(
        "z/metrics.json",
        ArtifactChangeKind::Created,
        50,
    ));
    overflow_inputs.push(make_entry("z/model.pt", ArtifactChangeKind::Created, 500));
    let mut reversed_inputs = overflow_inputs.clone();
    reversed_inputs.reverse();
    let (capped_a, extra_a) =
        crate::snapshot::compact_artifact_entries_for_envelope(overflow_inputs, 16);
    let (capped_b, extra_b) =
        crate::snapshot::compact_artifact_entries_for_envelope(reversed_inputs, 16);
    assert_eq!(capped_a, capped_b);
    assert_eq!(extra_a, extra_b);
    assert_eq!(capped_a.len(), 16);
    assert_eq!(extra_a, 7);
    assert!(
        capped_a
            .iter()
            .any(|entry| entry.path_rel == "z/metrics.json")
    );
    assert!(capped_a.iter().any(|entry| entry.path_rel == "z/model.pt"));
    assert!(capped_a.iter().all(|entry| entry.validate().is_ok()));

    let temp_cap = TempWorkspace::new("snapshot_delta_custom_limit")?;
    for idx in 0..10usize {
        std::fs::write(temp_cap.path.join(format!("ckpt_{idx:02}.pt")), [1u8, 2, 3])?;
    }
    let pre = crate::snapshot::WorkspaceSnapshot::default();
    let post = crate::snapshot::walk_workspace(
        &temp_cap.path,
        &siftrun_core::CaptureArtifactsSpec::default(),
    );
    let exp_id = ExperimentId::new("exp_custom_inline_limit")?;
    let spec = siftrun_core::CaptureArtifactsSpec {
        globs: Vec::new(),
        max_entries: Some(6),
    };
    let limit = crate::snapshot::inline_delta_limit(&spec);
    assert_eq!(limit, 6);
    let computed =
        crate::snapshot::compute_artifact_delta(&temp_cap.path, &exp_id, &pre, &post, limit);
    assert_eq!(computed.delta.entries.len(), 6);
    assert_eq!(computed.delta.omitted_entries, 4);
    assert_eq!(computed.persisted_entries.len(), 10);
    assert!(computed.delta.validate().is_ok());
    Ok(())
}

#[test]
fn workspace_status_turn1_30_file_ml_repo_fits_4096b_without_truncation()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("workspace_turn1_30_files")?;
        for subdir in ["configs", "src", "data", "scripts", "checkpoints"] {
            std::fs::create_dir_all(temp.path.join(subdir))?;
        }
        std::fs::write(temp.path.join("train.py"), b"print('train')\n")?;
        std::fs::write(temp.path.join("eval.py"), b"print('eval')\n")?;
        std::fs::write(temp.path.join("README.md"), b"# ML Repo\n")?;
        std::fs::write(temp.path.join("pyproject.toml"), b"[project]\nname='ml'\n")?;
        std::fs::write(temp.path.join("metrics.json"), b"{\"loss\": 0.1}\n")?;
        std::fs::write(temp.path.join("checkpoints/model.pth"), [0u8, 1, 2, 3])?;
        for idx in 0..4usize {
            std::fs::write(
                temp.path.join(format!("configs/exp_{idx:02}.yaml")),
                b"lr: 0.001\n",
            )?;
        }
        for idx in 0..6usize {
            std::fs::write(
                temp.path.join(format!("src/module_{idx:02}.py")),
                b"def step():\n    return 1\n",
            )?;
        }
        for idx in 0..10usize {
            std::fs::write(
                temp.path.join(format!("data/shard_{idx:02}.csv")),
                b"x,y\n1,2\n",
            )?;
        }
        for idx in 0..4usize {
            std::fs::write(
                temp.path.join(format!("scripts/run_{idx:02}.sh")),
                b"#!/bin/sh\necho ok\n",
            )?;
        }

        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9500)));
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(NoopPaperAuditor),
            Arc::new(FakeClock::new(1_700_005_200_000)),
            make_config(temp.path.clone(), false, 1_000)?,
        )?;
        let bounded = runtime
            .workspace_status_json(
                RequestId::new("req_turn1_30_files")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: Some(true),
                    include_artifacts_tree: Some(true),
                    include_repro_brief: Some(true),
                    include_gpu_live: None,
                },
            )
            .await;
        assert!(
            bounded.len() <= MAX_ENVELOPE_BYTES,
            "Turn 1 workspace_status exceeded 4096B: {}B",
            bounded.len()
        );
        let parsed: ResponseEnvelope<WorkspaceStatusData> = serde_json::from_str(bounded.as_str())?;
        assert_eq!(parsed.status, EnvelopeStatus::Ok);
        assert!(
            !parsed.truncated,
            "Turn 1 workspace_status unexpectedly truncated ({}B): {}",
            bounded.len(),
            bounded.as_str()
        );
        let data = parsed.data.ok_or("missing turn1 data")?;
        assert!(data.runtime_env.is_some());
        assert!(data.repro_brief.is_some());
        let tree = data.artifacts_tree.ok_or("missing turn1 artifacts_tree")?;
        assert!(!tree.is_empty() && tree.len() <= crate::snapshot::MAX_WORKSPACE_TREE_ENTRIES);
        assert!(
            tree.iter()
                .any(|entry| entry.path_rel == "checkpoints/model.pth")
        );
        assert!(tree.iter().any(|entry| entry.path_rel == "metrics.json"));
        assert!(
            tree.iter()
                .any(|entry| entry.path_rel == "data/*.csv [10 files]")
        );
        assert!(
            tree.iter()
                .any(|entry| entry.path_rel == "src/*.py [6 files]")
        );
        assert!(tree.iter().all(|entry| {
            entry.sha256.is_none()
                && entry.mtime_ms.is_none()
                && entry.text_excerpt.is_none()
                && entry.validate().is_ok()
        }));
        assert!(!temp.path.join(".siftrun").exists());
        Ok::<(), Box<dyn Error>>(())
    })?
}

fn run_git_fixture(dir: &std::path::Path, args: &[&str]) -> Result<(), Box<dyn Error>> {
    let output = std::process::Command::new("git")
        .args(args)
        .current_dir(dir)
        .env("GIT_OPTIONAL_LOCKS", "0")
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(std::process::Stdio::null())
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "git {:?} failed (status={:?}): stdout={} stderr={}",
            args,
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    Ok(())
}

fn init_committed_git_repo(dir: &std::path::Path) -> Result<(), Box<dyn Error>> {
    run_git_fixture(dir, &["init"])?;
    run_git_fixture(dir, &["config", "user.name", "SiftRun Test"])?;
    run_git_fixture(dir, &["config", "user.email", "test@siftrun.invalid"])?;
    run_git_fixture(dir, &["config", "core.autocrlf", "false"])?;
    std::fs::write(dir.join("train.py"), b"print('baseline')\n")?;
    run_git_fixture(dir, &["add", "train.py"])?;
    run_git_fixture(
        dir,
        &["-c", "commit.gpgsign=false", "commit", "-m", "initial"],
    )?;
    Ok(())
}

fn make_queued_experiment_fixture(
    workspace_id: &WorkspaceId,
    exp_id: &str,
    created_at_ms: i64,
) -> Result<NewExperiment, Box<dyn Error>> {
    Ok(NewExperiment {
        exp_id: ExperimentId::new(exp_id)?,
        workspace_id: workspace_id.clone(),
        name: format!("job_{exp_id}"),
        idempotency_key: None,
        command: vec!["python".to_owned(), "train.py".to_owned()],
        cwd_rel: ".".to_owned(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 120,
        attempt_number: 1,
        parent_exp_id: None,
        created_at_ms,
    })
}

#[test]
fn lineage_capture_clean_git_repo_and_ignored_runtime_dirs() -> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("lineage_clean_repo")?;
    init_committed_git_repo(&temp.path)?;

    let exp_id = ExperimentId::new("exp_lineage_clean_01")?;
    let command = vec![
        "python".to_owned(),
        "train.py".to_owned(),
        "--lr=1e-3".to_owned(),
        "--batch-size".to_owned(),
        "32".to_owned(),
    ];
    let mut env = BTreeMap::new();
    env.insert("SEED".to_owned(), "7".to_owned());

    let clean = crate::lineage::capture_run_lineage(
        &exp_id,
        &temp.path,
        ".",
        &command,
        &env,
        1_700_006_000_000,
    );
    assert!(clean.validate().is_ok());
    assert_eq!(clean.exp_id, exp_id);
    assert_eq!(clean.created_at_ms, 1_700_006_000_000);
    let head = clean.git_head.as_deref().ok_or("expected git_head")?;
    assert_eq!(head.len(), 40);
    assert!(head.bytes().all(|byte| byte.is_ascii_hexdigit()));
    assert!(!clean.git_dirty);
    assert_eq!(clean.dirty_diff_sha256, None);
    assert!(!clean.diff_truncated);
    assert_eq!(
        clean.hyperparams.get("lr").map(String::as_str),
        Some("1e-3")
    );
    assert_eq!(
        clean.hyperparams.get("batch-size").map(String::as_str),
        Some("32")
    );

    std::fs::create_dir_all(temp.path.join(".siftrun"))?;
    std::fs::write(
        temp.path.join(".siftrun/state.sqlite3"),
        b"sqlite-placeholder",
    )?;
    std::fs::create_dir_all(temp.path.join(".venv/bin"))?;
    std::fs::write(temp.path.join(".venv/bin/python"), b"#!/bin/sh\n")?;

    let with_ignored = crate::lineage::capture_run_lineage(
        &exp_id,
        &temp.path,
        ".",
        &command,
        &env,
        1_700_006_000_100,
    );
    assert!(with_ignored.validate().is_ok());
    assert_eq!(with_ignored.git_head, clean.git_head);
    assert!(!with_ignored.git_dirty);
    assert_eq!(with_ignored.dirty_diff_sha256, None);
    assert!(!with_ignored.diff_truncated);
    Ok(())
}

#[test]
fn lineage_capture_dirty_git_repo_hashes_diff_deterministically() -> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("lineage_dirty_repo")?;
    init_committed_git_repo(&temp.path)?;

    std::fs::write(temp.path.join("train.py"), b"print('variant_a')\n")?;
    let exp_id = ExperimentId::new("exp_lineage_dirty_01")?;
    let command = vec!["python".to_owned(), "train.py".to_owned()];
    let env = BTreeMap::new();

    let first = crate::lineage::capture_run_lineage(
        &exp_id,
        &temp.path,
        ".",
        &command,
        &env,
        1_700_006_001_000,
    );
    let second = crate::lineage::capture_run_lineage(
        &exp_id,
        &temp.path,
        ".",
        &command,
        &env,
        1_700_006_001_001,
    );
    assert!(first.validate().is_ok());
    assert!(second.validate().is_ok());
    assert!(first.git_head.is_some());
    assert!(first.git_dirty);
    assert!(!first.diff_truncated);
    let sha_a = first
        .dirty_diff_sha256
        .as_deref()
        .ok_or("expected dirty_diff_sha256")?;
    assert_eq!(sha_a.len(), 64);
    assert!(sha_a.bytes().all(|byte| byte.is_ascii_hexdigit()));
    assert_eq!(first.dirty_diff_sha256, second.dirty_diff_sha256);

    let expected_diff = std::process::Command::new("git")
        .args(["diff", "--no-color", "--no-ext-diff", "HEAD", "--binary"])
        .current_dir(&temp.path)
        .stdin(std::process::Stdio::null())
        .output()?;
    assert!(expected_diff.status.success());
    assert_eq!(sha_a, siftrun_core::sha256_hex(&expected_diff.stdout));

    std::fs::write(temp.path.join("train.py"), b"print('variant_b')\n")?;
    let third = crate::lineage::capture_run_lineage(
        &exp_id,
        &temp.path,
        ".",
        &command,
        &env,
        1_700_006_001_002,
    );
    assert!(third.validate().is_ok());
    assert!(third.git_dirty);
    assert!(!third.diff_truncated);
    let sha_b = third
        .dirty_diff_sha256
        .as_deref()
        .ok_or("expected updated dirty_diff_sha256")?;
    assert_eq!(sha_b.len(), 64);
    assert_ne!(sha_a, sha_b);
    Ok(())
}

#[test]
fn lineage_capture_non_git_and_unborn_repo_degrade_gracefully() -> Result<(), Box<dyn Error>> {
    let non_git = TempWorkspace::new("lineage_non_git")?;
    std::fs::write(non_git.path.join("train.py"), b"print('plain')\n")?;
    let exp_id = ExperimentId::new("exp_lineage_nongit_01")?;
    let command = vec!["python".to_owned(), "train.py".to_owned()];
    let env = BTreeMap::new();

    let non_git_lineage = crate::lineage::capture_run_lineage(
        &exp_id,
        &non_git.path,
        ".",
        &command,
        &env,
        1_700_006_002_000,
    );
    assert!(non_git_lineage.validate().is_ok());
    assert_eq!(non_git_lineage.git_head, None);
    assert!(!non_git_lineage.git_dirty);
    assert_eq!(non_git_lineage.dirty_diff_sha256, None);
    assert!(!non_git_lineage.diff_truncated);

    let unborn = TempWorkspace::new("lineage_unborn_repo")?;
    run_git_fixture(&unborn.path, &["init"])?;
    std::fs::write(unborn.path.join("train.py"), b"print('unborn')\n")?;
    let unborn_lineage = crate::lineage::capture_run_lineage(
        &exp_id,
        &unborn.path,
        "../escape",
        &command,
        &env,
        1_700_006_002_100,
    );
    assert!(unborn_lineage.validate().is_ok());
    assert_eq!(unborn_lineage.git_head, None);
    assert!(!unborn_lineage.git_dirty);
    assert_eq!(unborn_lineage.dirty_diff_sha256, None);
    assert!(!unborn_lineage.diff_truncated);
    Ok(())
}

#[test]
fn lineage_capture_hyperparam_and_fingerprint_stability_and_cwd_fallback()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("lineage_fp_stability")?;
    init_committed_git_repo(&temp.path)?;
    std::fs::create_dir_all(temp.path.join("sub"))?;

    let exp_id = ExperimentId::new("exp_lineage_fp_01")?;
    let cmd_base = vec![
        "python".to_owned(),
        "train.py".to_owned(),
        "--lr".to_owned(),
        "3e-4".to_owned(),
        "--epochs=10".to_owned(),
        "--amp".to_owned(),
    ];
    let mut env_a = BTreeMap::new();
    env_a.insert("SEED".to_owned(), "42".to_owned());
    env_a.insert("PWD".to_owned(), "/tmp/workspace_a".to_owned());
    env_a.insert("SHLVL".to_owned(), "1".to_owned());
    env_a.insert("_".to_owned(), "/usr/bin/python".to_owned());

    let mut env_b = BTreeMap::new();
    env_b.insert("SEED".to_owned(), "42".to_owned());
    env_b.insert("PWD".to_owned(), "/tmp/workspace_b".to_owned());
    env_b.insert("SHLVL".to_owned(), "4".to_owned());
    env_b.insert("_".to_owned(), "/opt/venv/bin/python".to_owned());
    env_b.insert("COLUMNS".to_owned(), "160".to_owned());
    env_b.insert("LINES".to_owned(), "48".to_owned());

    let lin_a = crate::lineage::capture_run_lineage(
        &exp_id,
        &temp.path,
        "sub",
        &cmd_base,
        &env_a,
        1_700_006_003_000,
    );
    let lin_b = crate::lineage::capture_run_lineage(
        &exp_id,
        &temp.path,
        "sub",
        &cmd_base,
        &env_b,
        1_700_006_003_001,
    );
    assert!(lin_a.validate().is_ok());
    assert!(lin_b.validate().is_ok());
    assert_eq!(lin_a.command_fingerprint, lin_b.command_fingerprint);
    assert_eq!(lin_a.env_fingerprint, lin_b.env_fingerprint);
    assert_eq!(lin_a.hyperparams, lin_b.hyperparams);
    assert_eq!(
        lin_a.hyperparams.get("lr").map(String::as_str),
        Some("3e-4")
    );
    assert_eq!(
        lin_a.hyperparams.get("epochs").map(String::as_str),
        Some("10")
    );
    assert!(!lin_a.hyperparams.contains_key("amp"));

    let mut env_changed = env_a.clone();
    env_changed.insert("SEED".to_owned(), "99".to_owned());
    let lin_env_changed = crate::lineage::capture_run_lineage(
        &exp_id,
        &temp.path,
        "sub",
        &cmd_base,
        &env_changed,
        1_700_006_003_002,
    );
    assert_ne!(lin_a.env_fingerprint, lin_env_changed.env_fingerprint);
    assert_ne!(
        lin_a.command_fingerprint,
        lin_env_changed.command_fingerprint
    );

    let cmd_changed = vec![
        "python".to_owned(),
        "train.py".to_owned(),
        "--lr".to_owned(),
        "1e-4".to_owned(),
        "--epochs=10".to_owned(),
    ];
    let lin_cmd_changed = crate::lineage::capture_run_lineage(
        &exp_id,
        &temp.path,
        "sub",
        &cmd_changed,
        &env_a,
        1_700_006_003_003,
    );
    assert_eq!(lin_a.env_fingerprint, lin_cmd_changed.env_fingerprint);
    assert_ne!(
        lin_a.command_fingerprint,
        lin_cmd_changed.command_fingerprint
    );
    assert_eq!(
        lin_cmd_changed.hyperparams.get("lr").map(String::as_str),
        Some("1e-4")
    );

    assert_eq!(
        crate::lineage::resolve_git_dir(&temp.path, "../../outside"),
        temp.path
    );
    assert_eq!(
        crate::lineage::resolve_git_dir(&temp.path, "/etc/passwd"),
        temp.path
    );
    assert_eq!(
        crate::lineage::resolve_git_dir(&temp.path, "sub"),
        temp.path.join("sub")
    );
    Ok(())
}

#[test]
fn lineage_helpers_handle_porcelain_quotes_renames_and_bounded_diff_truncation()
-> Result<(), Box<dyn Error>> {
    assert_eq!(
        crate::lineage::parse_git_head_stdout(b"ABCDEF0123456789abcdef0123456789abcdef01\r\n")
            .as_deref(),
        Some("abcdef0123456789abcdef0123456789abcdef01")
    );
    assert_eq!(crate::lineage::parse_git_head_stdout(b"HEAD\n"), None);
    assert_eq!(
        crate::lineage::parse_git_head_stdout(b"0123456789abcdef0123456789abcdef0123456"),
        None
    );

    assert!(!crate::lineage::porcelain_status_is_dirty(b""));
    assert!(!crate::lineage::porcelain_status_is_dirty(
        b"?? .siftrun/\n?? .venv/\n?? .siftrun\\state.sqlite3\r\n?? \".venv/my dir/python\"\nR  .venv/a -> .venv/b\n"
    ));
    assert!(crate::lineage::porcelain_status_is_dirty(
        b"?? .siftrun/\n M train.py\n"
    ));
    assert!(crate::lineage::porcelain_status_is_dirty(
        b"R  .venv/a -> src/leaked.py\n"
    ));
    assert!(crate::lineage::porcelain_status_is_dirty(
        b"R  \".venv/a -> b\" -> \"src/c.py\"\n"
    ));
    assert!(crate::lineage::porcelain_status_is_dirty(
        b"?? .venv_backup/file.py\n"
    ));
    assert!(crate::lineage::porcelain_status_is_dirty(b"bad"));

    let exact_cap = 16_384usize;
    let payload_exact = vec![b'x'; exact_cap];
    let (hash_exact, trunc_exact) =
        crate::lineage::hash_bounded_stream(std::io::Cursor::new(&payload_exact), exact_cap)?;
    assert!(!trunc_exact);
    assert_eq!(hash_exact, siftrun_core::sha256_hex(&payload_exact));

    let mut payload_over = vec![b'x'; exact_cap];
    payload_over.extend_from_slice(b"extra-overflow-bytes");
    let (hash_over, trunc_over) =
        crate::lineage::hash_bounded_stream(std::io::Cursor::new(&payload_over), exact_cap)?;
    assert!(trunc_over);
    assert_eq!(hash_over, siftrun_core::sha256_hex(&payload_exact));
    assert_eq!(siftrun_core::MAX_GIT_OUTPUT_BYTES, 4 * 1024 * 1024);
    Ok(())
}

#[test]
fn in_memory_store_phase_b_lineage_and_queued_fifo_parity() -> Result<(), Box<dyn Error>> {
    let store = InMemoryStore::new();
    let ws_a = WorkspaceId::new("ws_phase_b_a")?;
    let ws_b = WorkspaceId::new("ws_phase_b_b")?;
    store.ensure_workspace(&WorkspaceRecord {
        workspace_id: ws_a.clone(),
        root_path: "/tmp/ws_phase_b_a".to_owned(),
        config_version: 1,
        created_at_ms: 1_700_006_100_000,
        updated_at_ms: 1_700_006_100_000,
    })?;
    store.ensure_workspace(&WorkspaceRecord {
        workspace_id: ws_b.clone(),
        root_path: "/tmp/ws_phase_b_b".to_owned(),
        config_version: 1,
        created_at_ms: 1_700_006_100_000,
        updated_at_ms: 1_700_006_100_000,
    })?;

    let missing_id = ExperimentId::new("exp_missing_lineage")?;
    let missing_lineage = siftrun_core::RunLineage {
        exp_id: missing_id.clone(),
        git_head: None,
        git_dirty: false,
        dirty_diff_sha256: None,
        diff_truncated: false,
        command_fingerprint: siftrun_core::sha256_hex(b"cmd"),
        env_fingerprint: siftrun_core::sha256_hex(b"env"),
        hyperparams: BTreeMap::new(),
        created_at_ms: 1_700_006_100_001,
    };
    let not_found_err = store
        .record_run_lineage(&missing_lineage)
        .err()
        .ok_or("expected NotFound for missing experiment")?;
    assert_eq!(not_found_err.code(), ErrorCode::NotFound);
    assert_eq!(store.get_run_lineage(&missing_id)?, None);

    let exp_b = store.create_experiment(&make_queued_experiment_fixture(
        &ws_a,
        "exp_q_b",
        1_700_006_100_200,
    )?)?;
    let exp_a = store.create_experiment(&make_queued_experiment_fixture(
        &ws_a,
        "exp_q_a",
        1_700_006_100_200,
    )?)?;
    let exp_early = store.create_experiment(&make_queued_experiment_fixture(
        &ws_a,
        "exp_q_early",
        1_700_006_100_100,
    )?)?;
    let exp_running = store.create_experiment(&make_queued_experiment_fixture(
        &ws_a,
        "exp_q_running",
        1_700_006_100_050,
    )?)?;
    let exp_other_ws = store.create_experiment(&make_queued_experiment_fixture(
        &ws_b,
        "exp_q_other_ws",
        1_700_006_100_010,
    )?)?;
    store.transition_status(&StatusTransition {
        exp_id: exp_running.exp_id.clone(),
        expected_from: ExperimentStatus::Queued,
        to_status: ExperimentStatus::Running,
        reason: "started".to_owned(),
        exit_code: None,
        os_pid: Some(1234),
        now_ms: 1_700_006_100_060,
    })?;

    let mut invalid_lineage = missing_lineage.clone();
    invalid_lineage.exp_id = exp_a.exp_id.clone();
    invalid_lineage.dirty_diff_sha256 = Some("not-hex".to_owned());
    let invalid_err = store
        .record_run_lineage(&invalid_lineage)
        .err()
        .ok_or("expected InvalidInput for invalid lineage")?;
    assert_eq!(invalid_err.code(), ErrorCode::InvalidInput);
    assert_eq!(store.get_run_lineage(&exp_a.exp_id)?, None);

    let mut hp_v1 = BTreeMap::new();
    hp_v1.insert("lr".to_owned(), "1e-3".to_owned());
    let lineage_v1 = siftrun_core::RunLineage {
        exp_id: exp_a.exp_id.clone(),
        git_head: Some("0123456789abcdef0123456789abcdef01234567".to_owned()),
        git_dirty: false,
        dirty_diff_sha256: None,
        diff_truncated: false,
        command_fingerprint: siftrun_core::sha256_hex(b"cmd_v1"),
        env_fingerprint: siftrun_core::sha256_hex(b"env_v1"),
        hyperparams: hp_v1,
        created_at_ms: 1_700_006_100_300,
    };
    store.record_run_lineage(&lineage_v1)?;
    assert_eq!(
        store.get_run_lineage(&exp_a.exp_id)?,
        Some(lineage_v1.clone())
    );

    let mut lineage_v2 = lineage_v1;
    lineage_v2.git_dirty = true;
    lineage_v2.dirty_diff_sha256 = Some(siftrun_core::sha256_hex(b"diff_v2"));
    lineage_v2.diff_truncated = true;
    lineage_v2.created_at_ms = 1_700_006_100_400;
    store.record_run_lineage(&lineage_v2)?;
    assert_eq!(store.get_run_lineage(&exp_a.exp_id)?, Some(lineage_v2));

    assert!(store.list_queued_experiments(&ws_a, 0)?.is_empty());

    let all_queued_a = store.list_queued_experiments(&ws_a, 10)?;
    let queued_ids: Vec<&str> = all_queued_a.iter().map(|r| r.exp_id.as_str()).collect();
    assert_eq!(
        queued_ids,
        vec![
            exp_early.exp_id.as_str(),
            exp_a.exp_id.as_str(),
            exp_b.exp_id.as_str()
        ]
    );
    assert!(
        all_queued_a
            .iter()
            .all(|rec| rec.status == ExperimentStatus::Queued && rec.workspace_id == ws_a)
    );

    let limited_two = store.list_queued_experiments(&ws_a, 2)?;
    let limited_ids: Vec<&str> = limited_two.iter().map(|r| r.exp_id.as_str()).collect();
    assert_eq!(
        limited_ids,
        vec![exp_early.exp_id.as_str(), exp_a.exp_id.as_str()]
    );

    let queued_b = store.list_queued_experiments(&ws_b, 10)?;
    assert_eq!(queued_b.len(), 1);
    assert_eq!(queued_b[0].exp_id, exp_other_ws.exp_id);
    Ok(())
}

struct StubExternalRunReader {
    summaries: HashMap<String, siftrun_core::ExternalRunSummary>,
}

impl siftrun_core::ExternalRunReader for StubExternalRunReader {
    fn read_external_run(&self, path: &std::path::Path) -> siftrun_core::ExternalRunSummary {
        let key = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        if let Some(summary) = self.summaries.get(key) {
            return summary.clone();
        }
        siftrun_core::ExternalRunSummary {
            path: path.to_string_lossy().into_owned(),
            format: "unknown".to_owned(),
            status: "unavailable".to_owned(),
            metrics: Vec::new(),
            hyperparams: BTreeMap::new(),
            skipped_records: 0,
            degraded_note: Some("stub missing entry".to_owned()),
        }
    }
}

struct UnsupportedLineageStore {
    inner: Arc<InMemoryStore>,
}

impl ExperimentStore for UnsupportedLineageStore {
    fn ensure_workspace(&self, record: &WorkspaceRecord) -> Result<(), CoreError> {
        self.inner.ensure_workspace(record)
    }

    fn create_experiment(
        &self,
        exp: &NewExperiment,
    ) -> Result<siftrun_core::ExperimentRecord, CoreError> {
        self.inner.create_experiment(exp)
    }

    fn find_by_idempotency_key(
        &self,
        workspace_id: &WorkspaceId,
        key: &str,
    ) -> Result<Option<siftrun_core::ExperimentRecord>, CoreError> {
        self.inner.find_by_idempotency_key(workspace_id, key)
    }

    fn get_experiment(
        &self,
        exp_id: &ExperimentId,
    ) -> Result<Option<siftrun_core::ExperimentRecord>, CoreError> {
        self.inner.get_experiment(exp_id)
    }

    fn list_experiments(
        &self,
        workspace_id: &WorkspaceId,
        limit: u32,
    ) -> Result<Vec<siftrun_core::ExperimentBrief>, CoreError> {
        self.inner.list_experiments(workspace_id, limit)
    }

    fn transition_status(
        &self,
        transition: &StatusTransition,
    ) -> Result<siftrun_core::ExperimentRecord, CoreError> {
        self.inner.transition_status(transition)
    }

    fn set_experiment_pid(
        &self,
        exp_id: &ExperimentId,
        os_pid: u32,
        now_ms: i64,
    ) -> Result<(), CoreError> {
        self.inner.set_experiment_pid(exp_id, os_pid, now_ms)
    }

    fn list_experiment_events(
        &self,
        exp_id: &ExperimentId,
    ) -> Result<Vec<siftrun_core::ExperimentEventRecord>, CoreError> {
        self.inner.list_experiment_events(exp_id)
    }

    fn append_log_chunk(&self, chunk: &NewLogChunk) -> Result<LogChunkRecord, CoreError> {
        self.inner.append_log_chunk(chunk)
    }

    fn search_logs_fts(
        &self,
        exp_id: &ExperimentId,
        query: &str,
        stream: Option<LogStream>,
        after_seq: Option<u64>,
        limit: u32,
    ) -> Result<Vec<LogChunkRecord>, CoreError> {
        self.inner
            .search_logs_fts(exp_id, query, stream, after_seq, limit)
    }

    fn list_log_chunks(
        &self,
        exp_id: &ExperimentId,
        stream: Option<LogStream>,
        after_seq: Option<u64>,
        limit: u32,
        tail: bool,
    ) -> Result<Vec<LogChunkRecord>, CoreError> {
        self.inner
            .list_log_chunks(exp_id, stream, after_seq, limit, tail)
    }

    fn log_compression_stats(&self, exp_id: &ExperimentId) -> Result<CompressionStats, CoreError> {
        self.inner.log_compression_stats(exp_id)
    }

    fn record_metrics(
        &self,
        exp_id: &ExperimentId,
        source_seq: u64,
        recorded_at_ms: i64,
        metrics: &[ExtractedMetric],
    ) -> Result<(), CoreError> {
        self.inner
            .record_metrics(exp_id, source_seq, recorded_at_ms, metrics)
    }

    fn query_metrics(&self, query: &MetricQuery) -> Result<Vec<MetricRecord>, CoreError> {
        self.inner.query_metrics(query)
    }

    fn record_audit(
        &self,
        exp_id: &ExperimentId,
        summary: &AuditSummary,
        created_at_ms: i64,
    ) -> Result<(), CoreError> {
        self.inner.record_audit(exp_id, summary, created_at_ms)
    }

    fn get_latest_audit(&self, exp_id: &ExperimentId) -> Result<Option<AuditSummary>, CoreError> {
        self.inner.get_latest_audit(exp_id)
    }

    fn mark_stale_running_as_orphaned(
        &self,
        workspace_id: &WorkspaceId,
        exp_id: Option<&ExperimentId>,
        reason: &str,
        now_ms: i64,
    ) -> Result<Vec<ExperimentId>, CoreError> {
        self.inner
            .mark_stale_running_as_orphaned(workspace_id, exp_id, reason, now_ms)
    }

    fn workspace_counts(
        &self,
        workspace_id: &WorkspaceId,
    ) -> Result<siftrun_core::StatusCounts, CoreError> {
        self.inner.workspace_counts(workspace_id)
    }

    fn list_run_artifacts(
        &self,
        exp_id: &ExperimentId,
        limit: u32,
    ) -> Result<Vec<ArtifactEntry>, CoreError> {
        self.inner.list_run_artifacts(exp_id, limit)
    }
}

#[test]
fn exp_submit_captures_lineage_populates_repro_brief_git_head_and_degrades_on_unsupported_store()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("submit_auto_lineage_brief")?;
        init_committed_git_repo(&temp.path)?;

        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(
            vec![(LogStream::Stdout, b"step=1 loss=0.321\n".to_vec())],
            Some(0),
            Some(9901),
        ));
        let clock = Arc::new(FakeClock::new(1_700_007_000_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            clock,
            config,
        )?;

        let submit = runtime
            .submit_experiment(
                RequestId::new("req_auto_lin_1")?,
                ExpSubmitInput {
                    name: "lineage_train".to_owned(),
                    command: vec![
                        "python".to_owned(),
                        "train.py".to_owned(),
                        "--lr".to_owned(),
                        "1e-3".to_owned(),
                        "--epochs".to_owned(),
                        "10".to_owned(),
                    ],
                    cwd_rel: None,
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(60),
                    run_audit: Some(false),
                    idempotency_key: None,
                    wait_secs: Some(10),
                    capture_artifacts: None,
                    guard: None,
                    gpu_policy: None,
                },
            )
            .await;
        assert_eq!(submit.status, EnvelopeStatus::Ok);
        let exp_id = submit.data.ok_or("missing submit data")?.exp_id;

        let lineage = store
            .get_run_lineage(&exp_id)?
            .ok_or("expected automatically persisted RunLineage")?;
        lineage.validate()?;
        let full_head = lineage
            .git_head
            .as_deref()
            .ok_or("expected git_head from committed repo")?;
        assert_eq!(full_head.len(), 40);
        assert!(!lineage.git_dirty);
        assert_eq!(
            lineage.hyperparams.get("lr").map(String::as_str),
            Some("1e-3")
        );
        assert_eq!(
            lineage.hyperparams.get("epochs").map(String::as_str),
            Some("10")
        );

        let status = runtime
            .workspace_status(
                RequestId::new("req_auto_lin_brief")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: None,
                    include_artifacts_tree: None,
                    include_repro_brief: Some(true),
                    include_gpu_live: None,
                },
            )
            .await;
        assert_eq!(status.status, EnvelopeStatus::Ok);
        let brief = status
            .data
            .and_then(|d| d.repro_brief)
            .ok_or("missing repro_brief")?;
        assert_eq!(brief.best_runs.len(), 1);
        let expected_short: String = full_head.chars().take(12).collect();
        assert_eq!(
            brief.best_runs[0].git_head.as_deref(),
            Some(expected_short.as_str())
        );

        let fallback_inner = Arc::new(InMemoryStore::new());
        let fallback_store: Arc<dyn ExperimentStore> = Arc::new(UnsupportedLineageStore {
            inner: Arc::clone(&fallback_inner),
        });
        let fallback_runtime = WorkerRuntime::new(
            fallback_store,
            executors_from_iter([Arc::new(FakeExecutor::completing(
                vec![(LogStream::Stdout, b"step=1 loss=0.5\n".to_vec())],
                Some(0),
                Some(9902),
            )) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(FakeClock::new(1_700_007_100_000)),
            make_config(temp.path.clone(), false, 1_000)?,
        )?;
        let fallback_submit = fallback_runtime
            .submit_experiment(
                RequestId::new("req_unsup_lin_1")?,
                sample_submit_input("unsupported_lineage_run", None),
            )
            .await;
        assert_eq!(fallback_submit.status, EnvelopeStatus::Ok);
        let fallback_exp = fallback_submit
            .data
            .ok_or("missing fallback submit")?
            .exp_id;
        let finished = fallback_runtime.wait_for_experiment(&fallback_exp).await?;
        assert_eq!(finished.status, ExperimentStatus::Succeeded);
        let fallback_status = fallback_runtime
            .workspace_status(
                RequestId::new("req_unsup_lin_brief")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: None,
                    include_artifacts_tree: None,
                    include_repro_brief: Some(true),
                    include_gpu_live: None,
                },
            )
            .await;
        assert_eq!(fallback_status.status, EnvelopeStatus::Ok);
        let fallback_brief = fallback_status
            .data
            .and_then(|d| d.repro_brief)
            .ok_or("missing fallback repro_brief")?;
        assert_eq!(fallback_brief.best_runs.len(), 1);
        assert_eq!(fallback_brief.best_runs[0].git_head, None);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn compare_mode_two_and_four_runs_deltas_zero_baseline_non_finite_and_hyperparam_diff()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("compare_2_and_4_runs")?;
        init_committed_git_repo(&temp.path)?;
        let store = Arc::new(InMemoryStore::new());
        let clock = Arc::new(FakeClock::new(1_700_007_200_000));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([
                Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9910)))
                    as Arc<dyn siftrun_core::CommandExecutor>,
            ]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::clone(&clock) as Arc<dyn siftrun_core::Clock>,
            config,
        )?;

        let submit_run = |name: &str, args: Vec<String>| {
            let rt = &runtime;
            let owned_name = name.to_owned();
            async move {
                let env = rt
                    .submit_experiment(
                        RequestId::new(format!("req_{owned_name}"))?,
                        ExpSubmitInput {
                            name: owned_name,
                            command: args,
                            cwd_rel: None,
                            env: BTreeMap::new(),
                            target: ExecTargetSpec::Local,
                            timeout_secs: Some(60),
                            run_audit: Some(false),
                            idempotency_key: None,
                            wait_secs: Some(10),
                            capture_artifacts: None,
                            guard: None,
                            gpu_policy: None,
                        },
                    )
                    .await;
                assert_eq!(env.status, EnvelopeStatus::Ok);
                Ok::<ExperimentId, Box<dyn Error>>(env.data.ok_or("missing submit data")?.exp_id)
            }
        };

        let exp_1 = submit_run(
            "run_base",
            vec![
                "python".to_owned(),
                "train.py".to_owned(),
                "--lr".to_owned(),
                "1e-3".to_owned(),
                "--epochs".to_owned(),
                "10".to_owned(),
            ],
        )
        .await?;
        clock.advance(1_000);
        let exp_2 = submit_run(
            "run_cand",
            vec![
                "python".to_owned(),
                "train.py".to_owned(),
                "--lr".to_owned(),
                "3e-4".to_owned(),
                "--epochs".to_owned(),
                "10".to_owned(),
                "--warmup".to_owned(),
                "100".to_owned(),
            ],
        )
        .await?;
        clock.advance(1_000);
        let exp_3 = submit_run(
            "run_three",
            vec![
                "python".to_owned(),
                "train.py".to_owned(),
                "--lr".to_owned(),
                "1e-4".to_owned(),
                "--epochs".to_owned(),
                "10".to_owned(),
            ],
        )
        .await?;
        clock.advance(1_000);
        let exp_4 = submit_run(
            "run_four",
            vec![
                "python".to_owned(),
                "train.py".to_owned(),
                "--lr".to_owned(),
                "5e-4".to_owned(),
                "--epochs".to_owned(),
                "10".to_owned(),
            ],
        )
        .await?;

        store.record_metrics(
            &exp_1,
            1,
            1_700_007_200_100,
            &[
                ExtractedMetric::from_f64("loss", Some(1), None, 0.80, None, false),
                ExtractedMetric::from_f64("loss", Some(2), None, 0.40, None, false),
                ExtractedMetric::from_f64("acc", Some(1), None, 75.0, Some("%".to_owned()), false),
                ExtractedMetric::from_f64("acc", Some(2), None, 80.0, Some("%".to_owned()), false),
                ExtractedMetric::from_f64("zero_metric", Some(1), None, 0.0, None, false),
                ExtractedMetric::from_f64("nan_only", Some(1), None, f64::NAN, None, true),
            ],
        )?;
        store.record_metrics(
            &exp_2,
            1,
            1_700_007_201_100,
            &[
                ExtractedMetric::from_f64("loss", Some(1), None, 0.60, None, false),
                ExtractedMetric::from_f64("loss", Some(2), None, 0.30, None, false),
                ExtractedMetric::from_f64("loss", Some(3), None, f64::NAN, None, true),
                ExtractedMetric::from_f64("acc", Some(1), None, 90.0, Some("%".to_owned()), false),
                ExtractedMetric::from_f64("acc", Some(2), None, 88.0, Some("%".to_owned()), false),
                ExtractedMetric::from_f64("zero_metric", Some(1), None, 2.5, None, false),
                ExtractedMetric::from_f64("nan_only", Some(1), None, 1.0, None, false),
            ],
        )?;
        store.record_metrics(
            &exp_3,
            1,
            1_700_007_202_100,
            &[
                ExtractedMetric::from_f64("loss", Some(1), None, 0.50, None, false),
                ExtractedMetric::from_f64("extra_score", Some(1), None, 0.91, None, false),
            ],
        )?;
        store.record_metrics(
            &exp_4,
            1,
            1_700_007_203_100,
            &[
                ExtractedMetric::from_f64("loss", Some(1), None, 0.20, None, false),
                ExtractedMetric::from_f64("extra_score", Some(1), None, 0.95, None, false),
            ],
        )?;

        store.record_run_artifacts(
            &exp_1,
            &[ArtifactEntry {
                path_rel: "checkpoints/base.pt".to_owned(),
                change_kind: ArtifactChangeKind::Created,
                size_bytes: 2048,
                sha256: None,
                mtime_ms: Some(1_700_007_200_200),
                is_text: false,
                text_excerpt: None,
            }],
            1_700_007_200_200,
        )?;

        let env_2 = runtime.query_log_and_metrics(
            RequestId::new("req_cmp_2")?,
            LogAndMetricsInput {
                exp_id: exp_1.clone(),
                mode: LogQueryMode::Compare,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: None,
                compare_exp_ids: Some(vec![exp_1.clone(), exp_2.clone(), exp_2.clone()]),
                external_runs: None,
            },
        );
        assert_eq!(env_2.status, EnvelopeStatus::Ok);
        let data_2 = env_2.data.ok_or("missing 2-run compare data")?;
        assert_eq!(data_2.anomalies_detected, 2);
        let cmp_2 = data_2.compare.ok_or("missing compare payload")?;
        cmp_2.validate()?;
        assert_eq!(cmp_2.baseline_exp_id, exp_1);
        assert_eq!(cmp_2.compared_exp_ids, vec![exp_1.clone(), exp_2.clone()]);
        assert_eq!(cmp_2.lineage.len(), 2);
        assert_eq!(cmp_2.lineage[0].git_head.as_deref().map(str::len), Some(12));
        assert_eq!(cmp_2.artifact_summary.len(), 1);
        assert_eq!(cmp_2.artifact_summary[0].exp_id, exp_1);
        assert_eq!(
            cmp_2.artifact_summary[0].top_paths,
            vec!["checkpoints/base.pt".to_owned()]
        );

        let loss_row = cmp_2
            .rows
            .iter()
            .find(|r| r.metric_name == "loss")
            .ok_or("missing loss row")?;
        assert!((loss_row.baseline_value.ok_or("base loss")? - 0.40).abs() <= 1e-9);
        assert_eq!(loss_row.values[0].delta_abs, Some(0.0));
        assert_eq!(loss_row.values[0].delta_pct, Some(0.0));
        assert!((loss_row.values[1].final_value.ok_or("cand loss")? - 0.30).abs() <= 1e-9);
        assert!((loss_row.values[1].delta_abs.ok_or("delta_abs")? - (-0.10)).abs() <= 1e-9);
        assert!((loss_row.values[1].delta_pct.ok_or("delta_pct")? - (-25.0)).abs() <= 1e-9);
        assert_eq!(loss_row.values[1].special_value_count, 1);

        let acc_row = cmp_2
            .rows
            .iter()
            .find(|r| r.metric_name == "acc")
            .ok_or("missing acc row")?;
        assert_eq!(acc_row.unit.as_deref(), Some("%"));
        assert!((acc_row.values[1].best_value.ok_or("best acc")? - 90.0).abs() <= 1e-9);
        assert!((acc_row.values[1].delta_abs.ok_or("acc delta_abs")? - 8.0).abs() <= 1e-9);
        assert!((acc_row.values[1].delta_pct.ok_or("acc delta_pct")? - 10.0).abs() <= 1e-9);

        let zero_row = cmp_2
            .rows
            .iter()
            .find(|r| r.metric_name == "zero_metric")
            .ok_or("missing zero_metric row")?;
        assert_eq!(zero_row.baseline_value, Some(0.0));
        assert_eq!(zero_row.values[0].delta_abs, Some(0.0));
        assert_eq!(zero_row.values[0].delta_pct, None);
        assert!((zero_row.values[1].delta_abs.ok_or("zero delta_abs")? - 2.5).abs() <= 1e-9);
        assert_eq!(zero_row.values[1].delta_pct, None);

        let nan_row = cmp_2
            .rows
            .iter()
            .find(|r| r.metric_name == "nan_only")
            .ok_or("missing nan_only row")?;
        assert_eq!(nan_row.baseline_value, None);
        assert_eq!(nan_row.values[0].special_value_count, 1);
        assert_eq!(nan_row.values[1].delta_abs, None);
        assert_eq!(nan_row.values[1].delta_pct, None);

        let hp_keys: Vec<&str> = cmp_2
            .hyperparam_diff
            .iter()
            .map(|d| d.key.as_str())
            .collect();
        assert_eq!(hp_keys, vec!["lr", "warmup"]);
        assert_eq!(
            cmp_2.hyperparam_diff[0].values.get(&exp_1),
            Some(&Some("1e-3".to_owned()))
        );
        assert_eq!(
            cmp_2.hyperparam_diff[0].values.get(&exp_2),
            Some(&Some("3e-4".to_owned()))
        );
        assert_eq!(cmp_2.hyperparam_diff[1].values.get(&exp_1), Some(&None));
        assert_eq!(
            cmp_2.hyperparam_diff[1].values.get(&exp_2),
            Some(&Some("100".to_owned()))
        );

        let env_4 = runtime.query_log_and_metrics(
            RequestId::new("req_cmp_4")?,
            LogAndMetricsInput {
                exp_id: exp_1.clone(),
                mode: LogQueryMode::Compare,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: None,
                compare_exp_ids: Some(vec![exp_2.clone(), exp_3.clone(), exp_4.clone()]),
                external_runs: None,
            },
        );
        assert_eq!(env_4.status, EnvelopeStatus::Ok);
        let cmp_4 = env_4
            .data
            .and_then(|d| d.compare)
            .ok_or("missing 4-run compare payload")?;
        cmp_4.validate()?;
        assert_eq!(
            cmp_4.compared_exp_ids,
            vec![exp_1.clone(), exp_2.clone(), exp_3.clone(), exp_4.clone()]
        );
        let row_names: Vec<&str> = cmp_4.rows.iter().map(|r| r.metric_name.as_str()).collect();
        assert_eq!(
            row_names,
            vec!["loss", "acc", "zero_metric", "nan_only", "extra_score"]
        );
        let loss_4 = &cmp_4.rows[0];
        assert_eq!(loss_4.values.len(), 4);
        assert!((loss_4.values[3].delta_abs.ok_or("r4 delta_abs")? - (-0.20)).abs() <= 1e-9);
        assert!((loss_4.values[3].delta_pct.ok_or("r4 delta_pct")? - (-50.0)).abs() <= 1e-9);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn compare_mode_validates_cardinality_workspace_isolation_and_external_paths()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("compare_validation_rules")?;
    let store = Arc::new(InMemoryStore::new());
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let ws_id = config.workspace.workspace_id.clone();
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([
            Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9920)))
                as Arc<dyn siftrun_core::CommandExecutor>,
        ]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        Arc::new(FakeClock::new(1_700_007_300_000)),
        config,
    )?;

    let mut exp_ids = Vec::new();
    for idx in 0..9usize {
        let rec = store.create_experiment(&make_queued_experiment_fixture(
            &ws_id,
            &format!("exp_val_{idx:02}"),
            1_700_007_300_000 + idx as i64,
        )?)?;
        exp_ids.push(rec.exp_id);
    }
    let other_ws = WorkspaceId::new("other_ws")?;
    store.ensure_workspace(&WorkspaceRecord {
        workspace_id: other_ws.clone(),
        root_path: "/tmp/other_ws".to_owned(),
        config_version: 1,
        created_at_ms: 1_700_007_300_000,
        updated_at_ms: 1_700_007_300_000,
    })?;
    let cross_ws_exp = store
        .create_experiment(&make_queued_experiment_fixture(
            &other_ws,
            "exp_other_ws_01",
            1_700_007_300_100,
        )?)?
        .exp_id;

    let err_missing_peers = runtime.query_log_and_metrics(
        RequestId::new("req_val_1")?,
        LogAndMetricsInput {
            exp_id: exp_ids[0].clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: None,
            external_runs: None,
        },
    );
    assert_eq!(err_missing_peers.status, EnvelopeStatus::Error);
    assert_eq!(
        err_missing_peers.error.map(|e| e.code),
        Some(ErrorCode::InvalidInput)
    );

    let err_dup_only = runtime.query_log_and_metrics(
        RequestId::new("req_val_2")?,
        LogAndMetricsInput {
            exp_id: exp_ids[0].clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(vec![exp_ids[0].clone()]),
            external_runs: None,
        },
    );
    assert_eq!(
        err_dup_only.error.map(|e| e.code),
        Some(ErrorCode::InvalidInput)
    );

    let err_nine = runtime.query_log_and_metrics(
        RequestId::new("req_val_3")?,
        LogAndMetricsInput {
            exp_id: exp_ids[0].clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(exp_ids[1..9].to_vec()),
            external_runs: None,
        },
    );
    assert_eq!(
        err_nine.error.map(|e| e.code),
        Some(ErrorCode::InvalidInput)
    );

    let err_cross_ws = runtime.query_log_and_metrics(
        RequestId::new("req_val_4")?,
        LogAndMetricsInput {
            exp_id: exp_ids[0].clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(vec![cross_ws_exp]),
            external_runs: None,
        },
    );
    assert_eq!(
        err_cross_ws.error.map(|e| e.code),
        Some(ErrorCode::NotFound)
    );

    let err_not_found = runtime.query_log_and_metrics(
        RequestId::new("req_val_5")?,
        LogAndMetricsInput {
            exp_id: exp_ids[0].clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(vec![ExperimentId::new("exp_missing_peer")?]),
            external_runs: None,
        },
    );
    assert_eq!(
        err_not_found.error.map(|e| e.code),
        Some(ErrorCode::NotFound)
    );

    let err_too_many_ext = runtime.query_log_and_metrics(
        RequestId::new("req_val_6")?,
        LogAndMetricsInput {
            exp_id: exp_ids[0].clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(vec![exp_ids[1].clone()]),
            external_runs: Some(vec![
                "a".to_owned(),
                "b".to_owned(),
                "c".to_owned(),
                "d".to_owned(),
                "e".to_owned(),
            ]),
        },
    );
    assert_eq!(
        err_too_many_ext.error.map(|e| e.code),
        Some(ErrorCode::InvalidInput)
    );

    let err_traversal = runtime.query_log_and_metrics(
        RequestId::new("req_val_7")?,
        LogAndMetricsInput {
            exp_id: exp_ids[0].clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(vec![exp_ids[1].clone()]),
            external_runs: Some(vec!["../escape".to_owned()]),
        },
    );
    assert_eq!(
        err_traversal.error.map(|e| e.code),
        Some(ErrorCode::PathTraversalDenied)
    );

    #[cfg(unix)]
    {
        let outside = TempWorkspace::new("compare_symlink_outside")?;
        std::fs::write(outside.path.join("wandb-summary.json"), r#"{"loss":0.1}"#)?;
        let link_path = temp.path.join("escaped_link");
        std::os::unix::fs::symlink(&outside.path, &link_path)?;
        let err_symlink = runtime.query_log_and_metrics(
            RequestId::new("req_val_8")?,
            LogAndMetricsInput {
                exp_id: exp_ids[0].clone(),
                mode: LogQueryMode::Compare,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: None,
                compare_exp_ids: Some(vec![exp_ids[1].clone()]),
                external_runs: Some(vec!["escaped_link".to_owned()]),
            },
        );
        assert_eq!(
            err_symlink.error.map(|e| e.code),
            Some(ErrorCode::PathTraversalDenied)
        );
    }

    Ok(())
}

#[test]
fn compare_mode_reads_external_runs_via_injected_reader_and_degrades_missing_paths()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("compare_external_reader")?;
    std::fs::create_dir_all(temp.path.join("ext/tb_run"))?;
    std::fs::create_dir_all(temp.path.join("ext/wb_run"))?;

    let mut stub_map = HashMap::new();
    stub_map.insert(
        "tb_run".to_owned(),
        siftrun_core::ExternalRunSummary {
            path: "placeholder".to_owned(),
            format: "tfevents".to_owned(),
            status: "ok".to_owned(),
            metrics: vec![siftrun_core::ExternalRunMetric {
                tag: "train/loss".to_owned(),
                min_value: Some(0.19),
                max_value: Some(0.95),
                last_value: Some(0.21),
                last_step: Some(50),
                count: 50,
            }],
            hyperparams: BTreeMap::new(),
            skipped_records: 0,
            degraded_note: None,
        },
    );
    let mut wb_hp = BTreeMap::new();
    wb_hp.insert("lr".to_owned(), "2e-4".to_owned());
    stub_map.insert(
        "wb_run".to_owned(),
        siftrun_core::ExternalRunSummary {
            path: "placeholder".to_owned(),
            format: "wandb_offline".to_owned(),
            status: "ok".to_owned(),
            metrics: vec![siftrun_core::ExternalRunMetric {
                tag: "val/acc".to_owned(),
                min_value: Some(88.0),
                max_value: Some(93.5),
                last_value: Some(93.5),
                last_step: Some(10),
                count: 10,
            }],
            hyperparams: wb_hp,
            skipped_records: 0,
            degraded_note: None,
        },
    );
    let reader: Arc<dyn siftrun_core::ExternalRunReader> = Arc::new(StubExternalRunReader {
        summaries: stub_map,
    });

    let store = Arc::new(InMemoryStore::new());
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let ws_id = config.workspace.workspace_id.clone();
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([
            Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9930)))
                as Arc<dyn siftrun_core::CommandExecutor>,
        ]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        Arc::new(FakeClock::new(1_700_007_400_000)),
        config,
    )?
    .with_external_run_reader(reader);

    let exp_a = store
        .create_experiment(&make_queued_experiment_fixture(
            &ws_id,
            "exp_ext_a",
            1_700_007_400_001,
        )?)?
        .exp_id;
    let exp_b = store
        .create_experiment(&make_queued_experiment_fixture(
            &ws_id,
            "exp_ext_b",
            1_700_007_400_002,
        )?)?
        .exp_id;

    let env = runtime.query_log_and_metrics(
        RequestId::new("req_ext_1")?,
        LogAndMetricsInput {
            exp_id: exp_a,
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(vec![exp_b]),
            external_runs: Some(vec![
                "ext/tb_run".to_owned(),
                "ext/wb_run".to_owned(),
                "ext/missing_run".to_owned(),
            ]),
        },
    );
    assert_eq!(env.status, EnvelopeStatus::Ok);
    let cmp = env
        .data
        .and_then(|d| d.compare)
        .ok_or("missing compare payload")?;
    cmp.validate()?;
    assert_eq!(cmp.external_runs.len(), 3);
    assert_eq!(cmp.external_runs[0].path, "ext/tb_run");
    assert_eq!(cmp.external_runs[0].format, "tfevents");
    assert_eq!(cmp.external_runs[0].status, "ok");
    assert_eq!(cmp.external_runs[1].path, "ext/wb_run");
    assert_eq!(cmp.external_runs[1].format, "wandb_offline");
    assert_eq!(cmp.external_runs[1].status, "ok");
    assert_eq!(
        cmp.external_runs[1]
            .hyperparams
            .get("lr")
            .map(String::as_str),
        Some("2e-4")
    );
    assert_eq!(cmp.external_runs[2].path, "ext/missing_run");
    assert_eq!(cmp.external_runs[2].status, "unavailable");
    assert!(cmp.external_runs[2].degraded_note.is_some());
    Ok(())
}

fn seed_heavy_eight_run_compare_fixture(
    store: &InMemoryStore,
    ws_id: &WorkspaceId,
) -> Result<Vec<ExperimentId>, Box<dyn Error>> {
    let mut exp_ids = Vec::new();
    for run_idx in 0..8usize {
        let rec = store.create_experiment(&NewExperiment {
            exp_id: ExperimentId::new(format!("exp_heavy_run_{run_idx:02}"))?,
            workspace_id: ws_id.clone(),
            name: format!("heavy_{run_idx:02}"),
            idempotency_key: None,
            command: vec![
                "python".to_owned(),
                "train.py".to_owned(),
                format!("--lr=1e-{}", run_idx + 1),
                format!("--wd=0.0{}", run_idx + 1),
            ],
            cwd_rel: ".".to_owned(),
            env: BTreeMap::new(),
            target: ExecTargetSpec::Local,
            timeout_secs: 60,
            attempt_number: 1,
            parent_exp_id: None,
            created_at_ms: 1_700_007_500_000 + run_idx as i64,
        })?;
        let mut hp = BTreeMap::new();
        hp.insert("lr".to_owned(), format!("1e-{}", run_idx + 1));
        hp.insert("wd".to_owned(), format!("0.0{}", run_idx + 1));
        hp.insert("seed".to_owned(), format!("{}", 100 + run_idx));
        store.record_run_lineage(&siftrun_core::RunLineage {
            exp_id: rec.exp_id.clone(),
            git_head: Some("abcdef0123456789abcdef0123456789abcdef01".to_owned()),
            git_dirty: run_idx % 2 == 1,
            dirty_diff_sha256: if run_idx % 2 == 1 {
                Some(siftrun_core::sha256_hex(
                    format!("diff_{run_idx}").as_bytes(),
                ))
            } else {
                None
            },
            diff_truncated: false,
            command_fingerprint: siftrun_core::sha256_hex(format!("cmd_{run_idx}").as_bytes()),
            env_fingerprint: siftrun_core::sha256_hex(b"env_shared"),
            hyperparams: hp,
            created_at_ms: 1_700_007_500_000 + run_idx as i64,
        })?;

        let mut metrics = Vec::new();
        for metric_idx in 0..16usize {
            metrics.push(ExtractedMetric::from_f64(
                format!("layer_{metric_idx:02}_loss"),
                Some(10),
                Some(1),
                0.50 - (run_idx as f64) * 0.02 + (metric_idx as f64) * 0.01,
                None,
                false,
            ));
        }
        store.record_metrics(&rec.exp_id, 1, 1_700_007_500_100 + run_idx as i64, &metrics)?;
        store.record_run_artifacts(
            &rec.exp_id,
            &[ArtifactEntry {
                path_rel: format!("checkpoints/run_{run_idx:02}_best.pt"),
                change_kind: ArtifactChangeKind::Created,
                size_bytes: 4096 + run_idx as u64,
                sha256: None,
                mtime_ms: Some(1_700_007_500_200),
                is_text: false,
                text_excerpt: None,
            }],
            1_700_007_500_200,
        )?;
        exp_ids.push(rec.exp_id);
    }
    Ok(exp_ids)
}

#[test]
fn compare_mode_eight_run_overflow_shrinks_within_4096b_and_persists_full_json_artifact()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("compare_8_run_overflow")?;
    let store = Arc::new(InMemoryStore::new());
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let ws_id = config.workspace.workspace_id.clone();
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([
            Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9940)))
                as Arc<dyn siftrun_core::CommandExecutor>,
        ]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        Arc::new(FakeClock::new(1_700_007_500_000)),
        config,
    )?;

    let exp_ids = seed_heavy_eight_run_compare_fixture(&store, &ws_id)?;

    let bounded = runtime.query_log_and_metrics_json(
        RequestId::new("req_heavy_8_runs")?,
        LogAndMetricsInput {
            exp_id: exp_ids[0].clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(exp_ids[1..].to_vec()),
            external_runs: None,
        },
    );
    assert!(
        bounded.len() <= MAX_ENVELOPE_BYTES,
        "heavy 8-run compare exceeded 4096B: {}",
        bounded.len()
    );
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    assert_eq!(parsed.status, EnvelopeStatus::Ok);
    assert!(parsed.truncated);
    let meta = parsed
        .truncation_meta
        .ok_or("expected truncation_meta for heavy 8-run compare")?;
    assert!(meta.total_bytes > MAX_ENVELOPE_BYTES);
    let art_ref = meta
        .artifact_ref
        .ok_or("expected truncation_meta.artifact_ref")?;
    assert!(art_ref.as_str().starts_with(".siftrun/compare/"));
    assert!(art_ref.as_str().ends_with(".json"));
    let data = parsed.data.ok_or("missing shrunk data")?;
    assert_eq!(data.artifact_ref.as_ref(), Some(&art_ref));

    let artifact_path = temp.path.join(art_ref.as_str());
    assert!(
        artifact_path.is_file(),
        "expected persisted compare artifact at {}",
        artifact_path.display()
    );
    let persisted_raw = std::fs::read_to_string(&artifact_path)?;
    let full_compare: siftrun_core::CompareData = serde_json::from_str(&persisted_raw)?;
    full_compare.validate()?;
    assert_eq!(full_compare.baseline_exp_id, exp_ids[0]);
    assert_eq!(full_compare.compared_exp_ids, exp_ids);
    assert_eq!(full_compare.rows.len(), 16);
    assert_eq!(full_compare.lineage.len(), 8);
    assert_eq!(full_compare.artifact_summary.len(), 8);
    assert_eq!(full_compare.hyperparam_diff.len(), 3);
    Ok(())
}

#[cfg(windows)]
#[test]
fn compare_overflow_artifact_blocks_windows_ntfs_directory_junction_escape()
-> Result<(), Box<dyn Error>> {
    let temp = TempWorkspace::new("compare_win_junction_ws")?;
    let victim = TempWorkspace::new("compare_win_junction_victim")?;
    let siftrun_dir = temp.path.join(".siftrun");
    std::fs::create_dir_all(&siftrun_dir)?;
    let compare_junction = siftrun_dir.join("compare");

    let output = std::process::Command::new("cmd")
        .arg("/C")
        .arg("mklink")
        .arg("/J")
        .arg(&compare_junction)
        .arg(&victim.path)
        .output()?;
    assert!(
        output.status.success(),
        "mklink /J failed with status: {}",
        output.status
    );

    let store = Arc::new(InMemoryStore::new());
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let ws_id = config.workspace.workspace_id.clone();
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([
            Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9941)))
                as Arc<dyn siftrun_core::CommandExecutor>,
        ]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        Arc::new(FakeClock::new(1_700_007_500_000)),
        config,
    )?;
    let exp_ids = seed_heavy_eight_run_compare_fixture(&store, &ws_id)?;

    let envelope = runtime.query_log_and_metrics(
        RequestId::new("req_win_junction_cmp")?,
        LogAndMetricsInput {
            exp_id: exp_ids[0].clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(exp_ids[1..].to_vec()),
            external_runs: None,
        },
    );
    assert_eq!(envelope.status, EnvelopeStatus::Ok);
    assert_eq!(
        envelope.data.as_ref().and_then(|d| d.artifact_ref.as_ref()),
        None
    );

    let bounded = envelope.into_bounded_json();
    assert!(
        bounded.len() <= MAX_ENVELOPE_BYTES,
        "envelope exceeded 4096B under blocked junction: {}",
        bounded.len()
    );
    let parsed: ResponseEnvelope<LogAndMetricsData> = serde_json::from_str(bounded.as_str())?;
    assert_eq!(parsed.status, EnvelopeStatus::Ok);
    assert!(parsed.truncated);
    assert_eq!(parsed.data.and_then(|d| d.artifact_ref), None);
    assert_eq!(
        parsed.truncation_meta.and_then(|meta| meta.artifact_ref),
        None
    );
    assert!(std::fs::read_dir(&victim.path)?.next().is_none());

    let _ = std::fs::remove_dir(&compare_junction);

    let dot_ws = TempWorkspace::new("compare_win_dot_junction_ws")?;
    let dot_victim = TempWorkspace::new("compare_win_dot_junction_victim")?;
    let dot_junction = dot_ws.path.join(".siftrun");
    let dot_output = std::process::Command::new("cmd")
        .arg("/C")
        .arg("mklink")
        .arg("/J")
        .arg(&dot_junction)
        .arg(&dot_victim.path)
        .output()?;
    assert!(
        dot_output.status.success(),
        "mklink /J on .siftrun failed with status: {}",
        dot_output.status
    );

    let dot_store = Arc::new(InMemoryStore::new());
    let dot_cfg = make_config(dot_ws.path.clone(), false, 1_000)?;
    let dot_ws_id = dot_cfg.workspace.workspace_id.clone();
    let dot_runtime = WorkerRuntime::new(
        Arc::clone(&dot_store) as Arc<dyn ExperimentStore>,
        executors_from_iter([
            Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9945)))
                as Arc<dyn siftrun_core::CommandExecutor>,
        ]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        Arc::new(FakeClock::new(1_700_007_500_000)),
        dot_cfg,
    )?;
    let dot_ids = seed_heavy_eight_run_compare_fixture(&dot_store, &dot_ws_id)?;
    let dot_env = dot_runtime.query_log_and_metrics(
        RequestId::new("req_win_dot_junction_cmp")?,
        LogAndMetricsInput {
            exp_id: dot_ids[0].clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(dot_ids[1..].to_vec()),
            external_runs: None,
        },
    );
    assert_eq!(dot_env.status, EnvelopeStatus::Ok);
    assert_eq!(
        dot_env.data.as_ref().and_then(|d| d.artifact_ref.as_ref()),
        None
    );
    let dot_bounded = dot_env.into_bounded_json();
    assert!(dot_bounded.len() <= MAX_ENVELOPE_BYTES);
    assert!(std::fs::read_dir(&dot_victim.path)?.next().is_none());

    let _ = std::fs::remove_dir(&dot_junction);
    Ok(())
}

#[cfg(unix)]
#[test]
fn compare_overflow_artifact_blocks_unix_symlink_directory_and_file_escape()
-> Result<(), Box<dyn Error>> {
    let probe_ws = TempWorkspace::new("compare_unix_probe_ws")?;
    let probe_store = Arc::new(InMemoryStore::new());
    let probe_cfg = make_config(probe_ws.path.clone(), false, 1_000)?;
    let probe_ws_id = probe_cfg.workspace.workspace_id.clone();
    let probe_runtime = WorkerRuntime::new(
        Arc::clone(&probe_store) as Arc<dyn ExperimentStore>,
        executors_from_iter([
            Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9942)))
                as Arc<dyn siftrun_core::CommandExecutor>,
        ]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        Arc::new(FakeClock::new(1_700_007_500_000)),
        probe_cfg,
    )?;
    let probe_ids = seed_heavy_eight_run_compare_fixture(&probe_store, &probe_ws_id)?;
    let probe_env = probe_runtime.query_log_and_metrics(
        RequestId::new("req_unix_symlink_probe")?,
        LogAndMetricsInput {
            exp_id: probe_ids[0].clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(probe_ids[1..].to_vec()),
            external_runs: None,
        },
    );
    let expected_rel = probe_env
        .data
        .and_then(|d| d.artifact_ref)
        .ok_or("expected probe artifact_ref")?;
    let expected_file_name = expected_rel
        .as_str()
        .rsplit('/')
        .next()
        .ok_or("missing artifact filename")?
        .to_owned();

    let temp = TempWorkspace::new("compare_unix_dir_symlink_ws")?;
    let victim = TempWorkspace::new("compare_unix_dir_symlink_victim")?;
    let siftrun_dir = temp.path.join(".siftrun");
    std::fs::create_dir_all(&siftrun_dir)?;
    std::os::unix::fs::symlink(&victim.path, siftrun_dir.join("compare"))?;

    let store = Arc::new(InMemoryStore::new());
    let config = make_config(temp.path.clone(), false, 1_000)?;
    let ws_id = config.workspace.workspace_id.clone();
    let runtime = WorkerRuntime::new(
        Arc::clone(&store) as Arc<dyn ExperimentStore>,
        executors_from_iter([
            Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9943)))
                as Arc<dyn siftrun_core::CommandExecutor>,
        ]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        Arc::new(FakeClock::new(1_700_007_500_000)),
        config,
    )?;
    let exp_ids = seed_heavy_eight_run_compare_fixture(&store, &ws_id)?;

    let dir_env = runtime.query_log_and_metrics(
        RequestId::new("req_unix_dir_symlink")?,
        LogAndMetricsInput {
            exp_id: exp_ids[0].clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(exp_ids[1..].to_vec()),
            external_runs: None,
        },
    );
    assert_eq!(dir_env.status, EnvelopeStatus::Ok);
    assert_eq!(
        dir_env.data.as_ref().and_then(|d| d.artifact_ref.as_ref()),
        None
    );
    let dir_bounded = dir_env.into_bounded_json();
    assert!(dir_bounded.len() <= MAX_ENVELOPE_BYTES);
    let dir_parsed: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(dir_bounded.as_str())?;
    assert_eq!(dir_parsed.status, EnvelopeStatus::Ok);
    assert!(dir_parsed.truncated);
    assert_eq!(dir_parsed.data.and_then(|d| d.artifact_ref), None);
    assert!(std::fs::read_dir(&victim.path)?.next().is_none());

    let file_ws = TempWorkspace::new("compare_unix_file_symlink_ws")?;
    let file_victim = TempWorkspace::new("compare_unix_file_symlink_victim")?;
    let compare_dir = file_ws.path.join(".siftrun").join("compare");
    std::fs::create_dir_all(&compare_dir)?;
    let outside_target = file_victim.path.join("escaped.json");
    std::os::unix::fs::symlink(&outside_target, compare_dir.join(&expected_file_name))?;

    let file_store = Arc::new(InMemoryStore::new());
    let file_cfg = make_config(file_ws.path.clone(), false, 1_000)?;
    let file_ws_id = file_cfg.workspace.workspace_id.clone();
    let file_runtime = WorkerRuntime::new(
        Arc::clone(&file_store) as Arc<dyn ExperimentStore>,
        executors_from_iter([
            Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(9944)))
                as Arc<dyn siftrun_core::CommandExecutor>,
        ]),
        Arc::new(FakeLogProcessor),
        Arc::new(PassingAuditorStub::new()),
        Arc::new(FakeClock::new(1_700_007_500_000)),
        file_cfg,
    )?;
    let file_ids = seed_heavy_eight_run_compare_fixture(&file_store, &file_ws_id)?;

    let file_env = file_runtime.query_log_and_metrics(
        RequestId::new("req_unix_file_symlink")?,
        LogAndMetricsInput {
            exp_id: file_ids[0].clone(),
            mode: LogQueryMode::Compare,
            query: None,
            stream: None,
            metric_names: None,
            cursor: None,
            limit: None,
            compare_exp_ids: Some(file_ids[1..].to_vec()),
            external_runs: None,
        },
    );
    assert_eq!(file_env.status, EnvelopeStatus::Ok);
    assert_eq!(
        file_env.data.as_ref().and_then(|d| d.artifact_ref.as_ref()),
        None
    );
    let file_bounded = file_env.into_bounded_json();
    assert!(file_bounded.len() <= MAX_ENVELOPE_BYTES);
    assert!(!outside_target.exists());
    assert!(std::fs::read_dir(&file_victim.path)?.next().is_none());
    Ok(())
}

#[test]
fn streaming_guard_target_reached_live_subprocess_succeeds_early_and_reaps_child()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let python = find_python_binary().ok_or("python binary required for live guard test")?;
        let temp = TempWorkspace::new("guard_target_reached")?;
        let script_path = temp.path.join("train_target.py");
        std::fs::write(
            &script_path,
            concat!(
                "import time\n",
                "print('step=1 loss=0.90', flush=True)\n",
                "print('step=2 loss=0.20', flush=True)\n",
                "time.sleep(30)\n",
            ),
        )?;

        let store = Arc::new(InMemoryStore::new());
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([
                Arc::new(LiveSubprocessExecutor::new()) as Arc<dyn siftrun_core::CommandExecutor>
            ]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(SystemClock),
            config,
        )?;

        let guard = EarlyStopGuard {
            target_metric: "loss".to_owned(),
            goal: GuardGoal::Min,
            threshold: 0.25,
            patience_steps: DEFAULT_GUARD_PATIENCE_STEPS,
            plateau_epsilon: DEFAULT_GUARD_PLATEAU_EPSILON,
            nan_patience: DEFAULT_GUARD_NAN_PATIENCE,
            min_warmup_steps: None,
        };
        let started = std::time::Instant::now();
        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_guard_target")?,
                ExpSubmitInput {
                    name: "guard_target_run".to_owned(),
                    command: vec![python, "train_target.py".to_owned()],
                    cwd_rel: None,
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(60),
                    run_audit: Some(false),
                    idempotency_key: None,
                    wait_secs: Some(30),
                    capture_artifacts: None,
                    guard: Some(guard.clone()),
                    gpu_policy: None,
                },
            )
            .await;
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(5),
            "target_reached guard took too long: {elapsed:?}"
        );
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let data = submit_env.data.ok_or("missing submit data")?;
        assert_eq!(data.status, ExperimentStatus::Succeeded);
        assert_eq!(data.exit_code, Some(0));
        let verdict = data
            .guard_verdict
            .ok_or("missing guard_verdict on submit")?;
        assert_eq!(verdict.trigger, GuardTrigger::TargetReached);
        assert_eq!(verdict.step, Some(2));
        let observed = verdict.observed_value.ok_or("missing observed_value")?;
        assert!((observed - 0.20).abs() < 1e-9);

        let exp_id = data.exp_id;
        assert_eq!(store.get_experiment_guard(&exp_id)?, Some(guard));
        let stored = store
            .get_experiment(&exp_id)?
            .ok_or("missing stored experiment")?;
        assert_eq!(stored.status, ExperimentStatus::Succeeded);
        let pid = stored.os_pid.ok_or("missing child os_pid")?;
        assert!(
            !is_process_alive(pid),
            "child pid {pid} still alive after early stop"
        );

        let events = store.list_experiment_events(&exp_id)?;
        assert!(
            events
                .iter()
                .any(|ev| ev.to_status == ExperimentStatus::Succeeded
                    && ev.reason == "guard.target_reached")
        );

        let status_env = runtime
            .control_experiment(
                RequestId::new("req_guard_target_status")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id.clone()),
                    reason: None,
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(status_env.status, EnvelopeStatus::Ok);
        assert_eq!(
            status_env
                .data
                .and_then(|d| d.guard_verdict)
                .map(|v| v.trigger),
            Some(GuardTrigger::TargetReached)
        );

        let summary_env = runtime.query_log_and_metrics(
            RequestId::new("req_guard_target_summary")?,
            LogAndMetricsInput {
                exp_id: exp_id.clone(),
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(10),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert_eq!(summary_env.status, EnvelopeStatus::Ok);
        assert_eq!(
            summary_env
                .data
                .and_then(|d| d.guard_verdict)
                .map(|v| v.trigger),
            Some(GuardTrigger::TargetReached)
        );

        let ws_env = runtime
            .workspace_status(
                RequestId::new("req_guard_target_brief")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: None,
                    include_artifacts_tree: None,
                    include_repro_brief: Some(true),
                    include_gpu_live: None,
                },
            )
            .await;
        let brief = ws_env
            .data
            .and_then(|d| d.repro_brief)
            .ok_or("missing repro_brief")?;
        assert!(
            !brief.open_failures.iter().any(|f| f.exp_id == exp_id),
            "target_reached succeeded run must not appear in open_failures"
        );
        assert!(brief.best_runs.iter().any(|r| r.exp_id == exp_id));
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn streaming_guard_non_finite_live_subprocess_cancels_surfaces_brief_and_retry_inherits_guard()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let python = find_python_binary().ok_or("python binary required for live guard test")?;
        let temp = TempWorkspace::new("guard_non_finite")?;
        let script_path = temp.path.join("train_nan.py");
        std::fs::write(
            &script_path,
            concat!(
                "import time\n",
                "print('step=1 loss=nan', flush=True)\n",
                "print('step=2 loss=nan', flush=True)\n",
                "print('step=3 loss=nan', flush=True)\n",
                "time.sleep(30)\n",
            ),
        )?;

        let store = Arc::new(InMemoryStore::new());
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([
                Arc::new(LiveSubprocessExecutor::new()) as Arc<dyn siftrun_core::CommandExecutor>
            ]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(SystemClock),
            config,
        )?;

        let guard = EarlyStopGuard {
            target_metric: "loss".to_owned(),
            goal: GuardGoal::Min,
            threshold: 0.10,
            patience_steps: DEFAULT_GUARD_PATIENCE_STEPS,
            plateau_epsilon: DEFAULT_GUARD_PLATEAU_EPSILON,
            nan_patience: 3,
            min_warmup_steps: None,
        };
        let started = std::time::Instant::now();
        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_guard_nan")?,
                ExpSubmitInput {
                    name: "guard_nan_run".to_owned(),
                    command: vec![python, "train_nan.py".to_owned()],
                    cwd_rel: None,
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(60),
                    run_audit: Some(false),
                    idempotency_key: None,
                    wait_secs: Some(30),
                    capture_artifacts: None,
                    guard: Some(guard.clone()),
                    gpu_policy: None,
                },
            )
            .await;
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(5),
            "non_finite guard took too long: {elapsed:?}"
        );
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let data = submit_env.data.ok_or("missing submit data")?;
        assert_eq!(data.status, ExperimentStatus::Cancelled);
        let verdict = data.guard_verdict.ok_or("missing guard_verdict")?;
        assert_eq!(verdict.trigger, GuardTrigger::NonFinite);
        assert_eq!(verdict.observed_value, None);
        assert_eq!(verdict.step, Some(3));

        let exp_id = data.exp_id;
        let stored = store
            .get_experiment(&exp_id)?
            .ok_or("missing stored nan run")?;
        let pid = stored.os_pid.ok_or("missing child pid")?;
        assert!(!is_process_alive(pid), "child pid {pid} still alive");

        let events = store.list_experiment_events(&exp_id)?;
        assert!(events.iter().any(
            |ev| ev.to_status == ExperimentStatus::Cancelled && ev.reason == "guard.non_finite"
        ));

        let ws_env = runtime
            .workspace_status(
                RequestId::new("req_guard_nan_brief")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: None,
                    include_artifacts_tree: None,
                    include_repro_brief: Some(true),
                    include_gpu_live: None,
                },
            )
            .await;
        let brief = ws_env
            .data
            .and_then(|d| d.repro_brief)
            .ok_or("missing repro_brief")?;
        let failure = brief
            .open_failures
            .iter()
            .find(|f| f.exp_id == exp_id)
            .ok_or("expected guard.non_finite run in repro_brief.open_failures")?;
        assert_eq!(failure.reason_code, "guard.non_finite");

        let retry_started = std::time::Instant::now();
        let retry_env = runtime
            .control_experiment(
                RequestId::new("req_guard_nan_retry")?,
                ExpControlInput {
                    action: ControlAction::Retry,
                    exp_id: Some(exp_id),
                    reason: None,
                    wait_secs: Some(30),
                },
            )
            .await;
        assert!(
            retry_started.elapsed() < Duration::from_secs(5),
            "retried run with inherited guard took too long"
        );
        assert_eq!(retry_env.status, EnvelopeStatus::Ok);
        let retry_data = retry_env.data.ok_or("missing retry data")?;
        assert_eq!(retry_data.current_status, Some(ExperimentStatus::Cancelled));
        let retry_verdict = retry_data
            .guard_verdict
            .ok_or("missing guard_verdict on retried run")?;
        assert_eq!(retry_verdict.trigger, GuardTrigger::NonFinite);
        let new_exp_id = retry_data.new_exp_id.ok_or("missing retry new_exp_id")?;
        assert_eq!(store.get_experiment_guard(&new_exp_id)?, Some(guard));
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn streaming_guard_plateau_live_subprocess_cancels_early_and_surfaces_in_brief()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let python = find_python_binary().ok_or("python binary required for live guard test")?;
        let temp = TempWorkspace::new("guard_plateau")?;
        let script_path = temp.path.join("train_plateau.py");
        std::fs::write(
            &script_path,
            concat!(
                "import time\n",
                "for s in range(1, 26):\n",
                "    print(f'step={s} loss=0.5000', flush=True)\n",
                "time.sleep(30)\n",
            ),
        )?;

        let store = Arc::new(InMemoryStore::new());
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([
                Arc::new(LiveSubprocessExecutor::new()) as Arc<dyn siftrun_core::CommandExecutor>
            ]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(SystemClock),
            config,
        )?;

        let guard = EarlyStopGuard {
            target_metric: "loss".to_owned(),
            goal: GuardGoal::Min,
            threshold: 0.10,
            patience_steps: 5,
            plateau_epsilon: 1e-4,
            nan_patience: 5,
            min_warmup_steps: None,
        };
        let started = std::time::Instant::now();
        let submit_env = runtime
            .submit_experiment(
                RequestId::new("req_guard_plateau")?,
                ExpSubmitInput {
                    name: "guard_plateau_run".to_owned(),
                    command: vec![python.clone(), "train_plateau.py".to_owned()],
                    cwd_rel: None,
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(60),
                    run_audit: Some(false),
                    idempotency_key: None,
                    wait_secs: Some(30),
                    capture_artifacts: None,
                    guard: Some(guard),
                    gpu_policy: None,
                },
            )
            .await;
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "plateau guard took too long"
        );
        assert_eq!(submit_env.status, EnvelopeStatus::Ok);
        let data = submit_env.data.ok_or("missing submit data")?;
        assert_eq!(data.status, ExperimentStatus::Cancelled);
        let verdict = data.guard_verdict.ok_or("missing plateau guard_verdict")?;
        assert_eq!(verdict.trigger, GuardTrigger::Plateau);

        let exp_id = data.exp_id;
        let stored = store
            .get_experiment(&exp_id)?
            .ok_or("missing stored plateau run")?;
        let pid = stored.os_pid.ok_or("missing child pid")?;
        assert!(!is_process_alive(pid), "child pid {pid} still alive");

        let events = store.list_experiment_events(&exp_id)?;
        assert!(
            events
                .iter()
                .any(|ev| ev.to_status == ExperimentStatus::Cancelled
                    && ev.reason == "guard.plateau")
        );

        let ws_env = runtime
            .workspace_status(
                RequestId::new("req_guard_plateau_brief")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: None,
                    include_artifacts_tree: None,
                    include_repro_brief: Some(true),
                    include_gpu_live: None,
                },
            )
            .await;
        let brief = ws_env
            .data
            .and_then(|d| d.repro_brief)
            .ok_or("missing repro_brief")?;
        assert!(
            brief
                .open_failures
                .iter()
                .any(|f| f.exp_id == exp_id && f.reason_code == "guard.plateau")
        );

        let ok_script = temp.path.join("train_ok.py");
        std::fs::write(&ok_script, "print('step=1 loss=0.05', flush=True)\n")?;
        let ok_env = runtime
            .submit_experiment(
                RequestId::new("req_guard_plateau_supersede")?,
                ExpSubmitInput {
                    name: "guard_plateau_run".to_owned(),
                    command: vec![python, "train_ok.py".to_owned()],
                    cwd_rel: None,
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(60),
                    run_audit: Some(false),
                    idempotency_key: None,
                    wait_secs: Some(10),
                    capture_artifacts: None,
                    guard: None,
                    gpu_policy: None,
                },
            )
            .await;
        assert_eq!(ok_env.status, EnvelopeStatus::Ok);
        assert_eq!(
            ok_env.data.as_ref().map(|d| d.status),
            Some(ExperimentStatus::Succeeded)
        );

        let ws_after = runtime
            .workspace_status(
                RequestId::new("req_guard_plateau_brief_after")?,
                WorkspaceStatusInput {
                    recent_limit: Some(5),
                    include_runtime_env: None,
                    include_artifacts_tree: None,
                    include_repro_brief: Some(true),
                    include_gpu_live: None,
                },
            )
            .await;
        let brief_after = ws_after
            .data
            .and_then(|d| d.repro_brief)
            .ok_or("missing post-supersede repro_brief")?;
        assert!(
            !brief_after.open_failures.iter().any(|f| f.exp_id == exp_id),
            "later Succeeded run of same name must supersede guard.plateau failure"
        );
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn streaming_guard_concurrent_cancel_race_settles_without_panic_or_fsm_error()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("guard_cancel_race")?;
        let store = Arc::new(InMemoryStore::new());
        let config = make_config(temp.path.clone(), false, 1_000)?.with_stream_flush_bytes(16);

        let emitted = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::new(FakeExecutor::emit_then_wait_for_release(
                vec![(
                    LogStream::Stdout,
                    b"step=1 loss=0.90\nstep=2 loss=0.20\n".to_vec(),
                )],
                Arc::clone(&emitted),
                Arc::clone(&release),
                Some(0),
                7701,
            )) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(SystemClock),
            config.clone(),
        )?;

        let guard = EarlyStopGuard {
            target_metric: "loss".to_owned(),
            goal: GuardGoal::Min,
            threshold: 0.25,
            patience_steps: DEFAULT_GUARD_PATIENCE_STEPS,
            plateau_epsilon: DEFAULT_GUARD_PLATEAU_EPSILON,
            nan_patience: DEFAULT_GUARD_NAN_PATIENCE,
            min_warmup_steps: None,
        };

        let sub_env = runtime
            .submit_experiment(
                RequestId::new("req_race_user_wins_sub")?,
                ExpSubmitInput {
                    name: "race_user_wins".to_owned(),
                    command: vec!["python".to_owned(), "train.py".to_owned()],
                    cwd_rel: None,
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(60),
                    run_audit: Some(false),
                    idempotency_key: None,
                    wait_secs: Some(0),
                    capture_artifacts: None,
                    guard: Some(guard.clone()),
                    gpu_policy: None,
                },
            )
            .await;
        assert_eq!(sub_env.status, EnvelopeStatus::Ok);
        let user_win_id = sub_env.data.ok_or("missing sub data")?.exp_id;

        tokio::time::timeout(Duration::from_secs(2), emitted.notified()).await?;
        store.transition_status(&StatusTransition {
            exp_id: user_win_id.clone(),
            expected_from: ExperimentStatus::Running,
            to_status: ExperimentStatus::Cancelled,
            reason: "user_cancel_won_first".to_owned(),
            exit_code: None,
            os_pid: Some(7701),
            now_ms: 1_700_009_000_000,
        })?;
        release.notify_waiters();
        let settled = runtime.wait_for_experiment(&user_win_id).await?;
        assert_eq!(settled.status, ExperimentStatus::Cancelled);
        let events = store.list_experiment_events(&user_win_id)?;
        assert!(events.iter().any(|ev| ev.reason == "user_cancel_won_first"));
        assert!(!events.iter().any(|ev| ev.reason == "guard.target_reached"));

        let guard_win_runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::new(FakeExecutor::completing(
                vec![(
                    LogStream::Stdout,
                    b"step=1 loss=0.90\nstep=2 loss=0.20\n".to_vec(),
                )],
                Some(0),
                Some(7702),
            )) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(SystemClock),
            config.clone(),
        )?;
        let gw_sub = guard_win_runtime
            .submit_experiment(
                RequestId::new("req_race_guard_wins_sub")?,
                ExpSubmitInput {
                    name: "race_guard_wins".to_owned(),
                    command: vec!["python".to_owned(), "train.py".to_owned()],
                    cwd_rel: None,
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(60),
                    run_audit: Some(false),
                    idempotency_key: None,
                    wait_secs: Some(10),
                    capture_artifacts: None,
                    guard: Some(guard.clone()),
                    gpu_policy: None,
                },
            )
            .await;
        assert_eq!(gw_sub.status, EnvelopeStatus::Ok);
        let gw_id = gw_sub.data.ok_or("missing gw sub data")?.exp_id;

        let late_cancel = guard_win_runtime
            .control_experiment(
                RequestId::new("req_race_guard_wins_cancel")?,
                ExpControlInput {
                    action: ControlAction::Cancel,
                    exp_id: Some(gw_id),
                    reason: Some("late_user_cancel".to_owned()),
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(late_cancel.status, EnvelopeStatus::Ok);
        let cancel_data = late_cancel.data.ok_or("missing idempotent cancel data")?;
        assert_eq!(
            cancel_data.current_status,
            Some(ExperimentStatus::Succeeded)
        );
        assert_eq!(
            cancel_data.guard_verdict.map(|v| v.trigger),
            Some(GuardTrigger::TargetReached)
        );

        let python = find_python_binary().ok_or("python binary required for race test")?;
        let race_script = temp.path.join("train_race.py");
        std::fs::write(
            &race_script,
            concat!(
                "import time\n",
                "print('step=1 loss=0.90', flush=True)\n",
                "print('step=2 loss=0.20', flush=True)\n",
                "time.sleep(30)\n",
            ),
        )?;
        let live_runtime = Arc::new(WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([
                Arc::new(LiveSubprocessExecutor::new()) as Arc<dyn siftrun_core::CommandExecutor>
            ]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(SystemClock),
            config,
        )?);
        let live_sub = live_runtime
            .submit_experiment(
                RequestId::new("req_race_live_sub")?,
                ExpSubmitInput {
                    name: "race_live".to_owned(),
                    command: vec![python, "train_race.py".to_owned()],
                    cwd_rel: None,
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(60),
                    run_audit: Some(false),
                    idempotency_key: None,
                    wait_secs: Some(0),
                    capture_artifacts: None,
                    guard: Some(guard),
                    gpu_policy: None,
                },
            )
            .await;
        assert_eq!(live_sub.status, EnvelopeStatus::Ok);
        let live_id = live_sub.data.ok_or("missing live sub data")?.exp_id;

        let rt_cancel = Arc::clone(&live_runtime);
        let rt_wait = Arc::clone(&live_runtime);
        let cancel_id = live_id.clone();
        let wait_id = live_id.clone();
        let cancel_req_id = RequestId::new("req_race_live_cancel")?;
        let cancel_handle = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            rt_cancel
                .control_experiment(
                    cancel_req_id,
                    ExpControlInput {
                        action: ControlAction::Cancel,
                        exp_id: Some(cancel_id),
                        reason: Some("simultaneous_cancel".to_owned()),
                        wait_secs: None,
                    },
                )
                .await
        });
        let final_rec = rt_wait.wait_for_experiment(&wait_id).await?;
        let cancel_env = cancel_handle.await?;
        assert!(matches!(
            final_rec.status,
            ExperimentStatus::Succeeded | ExperimentStatus::Cancelled
        ));
        assert_eq!(cancel_env.status, EnvelopeStatus::Ok);
        let cancel_cur = cancel_env.data.and_then(|d| d.current_status);
        assert_eq!(cancel_cur, Some(final_rec.status));
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn streaming_guard_invalid_config_rejected_before_create_experiment() -> Result<(), Box<dyn Error>>
{
    run_async(async {
        let temp = TempWorkspace::new("guard_invalid_reject")?;
        let store = Arc::new(InMemoryStore::new());
        let executor = Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(8801)));
        let config = make_config(temp.path.clone(), false, 1_000)?;
        let ws_id = config.workspace.workspace_id.clone();
        let runtime = WorkerRuntime::new(
            Arc::clone(&store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::clone(&executor) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(FakeClock::new(1_700_009_100_000)),
            config,
        )?;

        let invalid_guards = [
            EarlyStopGuard {
                target_metric: "loss".to_owned(),
                goal: GuardGoal::Min,
                threshold: f64::NAN,
                patience_steps: 10,
                plateau_epsilon: 1e-4,
                nan_patience: 5,
                min_warmup_steps: None,
            },
            EarlyStopGuard {
                target_metric: "loss".to_owned(),
                goal: GuardGoal::Min,
                threshold: f64::INFINITY,
                patience_steps: 10,
                plateau_epsilon: 1e-4,
                nan_patience: 5,
                min_warmup_steps: None,
            },
            EarlyStopGuard {
                target_metric: "   ".to_owned(),
                goal: GuardGoal::Min,
                threshold: 0.25,
                patience_steps: 10,
                plateau_epsilon: 1e-4,
                nan_patience: 5,
                min_warmup_steps: None,
            },
            EarlyStopGuard {
                target_metric: "loss".to_owned(),
                goal: GuardGoal::Min,
                threshold: 0.25,
                patience_steps: 0,
                plateau_epsilon: 1e-4,
                nan_patience: 5,
                min_warmup_steps: None,
            },
            EarlyStopGuard {
                target_metric: "loss".to_owned(),
                goal: GuardGoal::Min,
                threshold: 0.25,
                patience_steps: 10,
                plateau_epsilon: -0.01,
                nan_patience: 5,
                min_warmup_steps: None,
            },
            EarlyStopGuard {
                target_metric: "loss".to_owned(),
                goal: GuardGoal::Min,
                threshold: 0.25,
                patience_steps: 10,
                plateau_epsilon: 1e-4,
                nan_patience: 0,
                min_warmup_steps: None,
            },
        ];

        for (idx, bad_guard) in invalid_guards.into_iter().enumerate() {
            let mut input = sample_submit_input(&format!("invalid_guard_{idx}"), None);
            input.run_audit = Some(false);
            input.guard = Some(bad_guard);
            let env = runtime
                .submit_experiment(RequestId::new(format!("req_inv_guard_{idx}"))?, input)
                .await;
            assert_eq!(env.status, EnvelopeStatus::Error);
            assert_eq!(env.error.map(|err| err.code), Some(ErrorCode::InvalidInput));
        }

        assert!(store.list_experiments(&ws_id, 50)?.is_empty());
        assert_eq!(executor.invocation_count(), 0);
        Ok::<(), Box<dyn Error>>(())
    })?
}

#[test]
fn streaming_guard_verdict_survives_envelope_shrink_within_4096_bytes() -> Result<(), Box<dyn Error>>
{
    let exp_id = ExperimentId::new("exp_guard_envelope_4k")?;
    let artifact = ArtifactRef::new("artifacts/exp_guard_envelope_4k.raw.log")?;
    let verdict = GuardVerdict {
        trigger: GuardTrigger::TargetReached,
        observed_value: Some(0.18),
        step: Some(4),
        message: "metric loss reached target <= 0.25 with value 0.18".to_owned(),
    };

    let mut huge_lines = Vec::new();
    for i in 0..100u64 {
        huge_lines.push(LogLineView {
            seq: i + 1,
            stream: LogStream::Stdout,
            text: format!("step={i} payload={}", "A".repeat(90)),
        });
    }
    let mut huge_metrics = Vec::new();
    for i in 0..30i64 {
        huge_metrics.push(MetricPointView {
            name: format!("m_{i}"),
            step: Some(i),
            epoch: None,
            value_f64: Some(0.5 + i as f64 * 0.01),
            special_value: None,
            unit: None,
            is_anomaly: false,
        });
    }
    let huge_summary = LogAndMetricsData {
        exp_id: exp_id.clone(),
        mode: LogQueryMode::Summary,
        compression: CompressionStats::from_totals(100_000, 12_000, false),
        log_lines: huge_lines,
        metrics: huge_metrics,
        anomalies_detected: 0,
        artifact_ref: Some(artifact),
        artifacts: Vec::new(),
        compare: None,
        guard_verdict: Some(verdict.clone()),
    };

    let log_bounded = ResponseEnvelope::ok(
        "log_and_metrics",
        RequestId::new("req_guard_log_4k")?,
        huge_summary.clone(),
    )
    .into_bounded_json();
    assert!(log_bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed_log: ResponseEnvelope<LogAndMetricsData> =
        serde_json::from_str(log_bounded.as_str())?;
    assert!(parsed_log.truncated);
    assert_eq!(
        parsed_log.data.and_then(|d| d.guard_verdict),
        Some(verdict.clone())
    );

    let submit_bounded = ResponseEnvelope::ok(
        "exp_submit",
        RequestId::new("req_guard_sub_4k")?,
        ExpSubmitData {
            exp_id: exp_id.clone(),
            status: ExperimentStatus::Succeeded,
            deduplicated: false,
            audit_summary: None,
            exit_code: Some(0),
            summary: Some(huge_summary.clone()),
            artifact_delta: None,
            guard_verdict: Some(verdict.clone()),
            queue_position: None,
            gpu_lease: None,
            next_hint: "completed".to_owned(),
        },
    )
    .into_bounded_json();
    assert!(submit_bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed_submit: ResponseEnvelope<ExpSubmitData> =
        serde_json::from_str(submit_bounded.as_str())?;
    assert!(parsed_submit.truncated);
    assert_eq!(
        parsed_submit.data.and_then(|d| d.guard_verdict),
        Some(verdict.clone())
    );

    let control_bounded = ResponseEnvelope::ok(
        "exp_control",
        RequestId::new("req_guard_ctl_4k")?,
        ExpControlData {
            action: ControlAction::Status,
            exp_id: Some(exp_id),
            previous_status: Some(ExperimentStatus::Running),
            current_status: Some(ExperimentStatus::Succeeded),
            new_exp_id: None,
            exit_code: Some(0),
            recovered_exp_ids: Vec::new(),
            audit_summary: None,
            summary: Some(huge_summary),
            artifact_delta: None,
            guard_verdict: Some(verdict.clone()),
            queue: None,
            gpu_lease: None,
        },
    )
    .into_bounded_json();
    assert!(control_bounded.len() <= MAX_ENVELOPE_BYTES);
    let parsed_control: ResponseEnvelope<ExpControlData> =
        serde_json::from_str(control_bounded.as_str())?;
    assert!(parsed_control.truncated);
    assert_eq!(
        parsed_control.data.and_then(|d| d.guard_verdict),
        Some(verdict)
    );
    Ok(())
}

#[test]
fn streaming_guard_verdict_reconstructs_after_restart_and_observing_store_delegates_guard()
-> Result<(), Box<dyn Error>> {
    run_async(async {
        let temp = TempWorkspace::new("guard_restart_fallback")?;
        let inner_store = Arc::new(InMemoryStore::new());
        let observing_store = Arc::new(ObservingTerminalStore::new(
            Arc::clone(&inner_store),
            temp.path.clone(),
        ));
        let config = make_config(temp.path.clone(), false, 1_000)?.with_stream_flush_bytes(16);

        let runtime_1 = WorkerRuntime::new(
            Arc::clone(&observing_store) as Arc<dyn ExperimentStore>,
            executors_from_iter([Arc::new(FakeExecutor::completing(
                vec![(
                    LogStream::Stdout,
                    b"step=1 loss=0.80\nstep=2 loss=0.19\n".to_vec(),
                )],
                Some(0),
                Some(8812),
            )) as Arc<dyn siftrun_core::CommandExecutor>]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(FakeClock::new(1_700_009_200_000)),
            config.clone(),
        )?;

        let guard = EarlyStopGuard {
            target_metric: "loss".to_owned(),
            goal: GuardGoal::Min,
            threshold: 0.25,
            patience_steps: DEFAULT_GUARD_PATIENCE_STEPS,
            plateau_epsilon: DEFAULT_GUARD_PLATEAU_EPSILON,
            nan_patience: DEFAULT_GUARD_NAN_PATIENCE,
            min_warmup_steps: None,
        };
        let mut input = sample_submit_input("restart_guard_run", None);
        input.run_audit = Some(false);
        input.wait_secs = Some(10);
        input.guard = Some(guard.clone());
        let sub = runtime_1
            .submit_experiment(RequestId::new("req_restart_sub")?, input)
            .await;
        assert_eq!(sub.status, EnvelopeStatus::Ok);
        let exp_id = sub.data.ok_or("missing sub data")?.exp_id;
        assert_eq!(observing_store.get_experiment_guard(&exp_id)?, Some(guard));

        let runtime_2 = WorkerRuntime::new(
            Arc::clone(&observing_store) as Arc<dyn ExperimentStore>,
            executors_from_iter([
                Arc::new(FakeExecutor::completing(Vec::new(), Some(0), Some(8813)))
                    as Arc<dyn siftrun_core::CommandExecutor>,
            ]),
            Arc::new(FakeLogProcessor),
            Arc::new(PassingAuditorStub::new()),
            Arc::new(FakeClock::new(1_700_009_205_000)),
            config,
        )?;
        let status_env = runtime_2
            .control_experiment(
                RequestId::new("req_restart_status")?,
                ExpControlInput {
                    action: ControlAction::Status,
                    exp_id: Some(exp_id.clone()),
                    reason: None,
                    wait_secs: None,
                },
            )
            .await;
        assert_eq!(status_env.status, EnvelopeStatus::Ok);
        let status_verdict = status_env
            .data
            .and_then(|d| d.guard_verdict)
            .ok_or("expected reconstructed guard_verdict after restart")?;
        assert_eq!(status_verdict.trigger, GuardTrigger::TargetReached);
        assert_eq!(status_verdict.step, Some(2));
        let observed = status_verdict
            .observed_value
            .ok_or("missing reconstructed observed_value")?;
        assert!((observed - 0.19).abs() < 1e-9);

        let summary_env = runtime_2.query_log_and_metrics(
            RequestId::new("req_restart_summary")?,
            LogAndMetricsInput {
                exp_id,
                mode: LogQueryMode::Summary,
                query: None,
                stream: None,
                metric_names: None,
                cursor: None,
                limit: Some(10),
                compare_exp_ids: None,
                external_runs: None,
            },
        );
        assert_eq!(summary_env.status, EnvelopeStatus::Ok);
        assert_eq!(
            summary_env
                .data
                .and_then(|d| d.guard_verdict)
                .map(|v| v.trigger),
            Some(GuardTrigger::TargetReached)
        );
        Ok::<(), Box<dyn Error>>(())
    })?
}
