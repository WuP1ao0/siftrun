use std::collections::{BTreeMap, HashSet};
use std::error::Error;
use std::future::Future;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use siftrun_core::{
    ArtifactRef, AuditMode, AuditRequest, AuditVerdict, ControlAction, ENVELOPE_VERSION,
    EnvelopeStatus, ErrorCode, ExecTargetSpec, ExpControlInput, ExpSubmitInput, ExperimentId,
    ExperimentStatus, ExperimentStore, ExtractedMetric, LogAndMetricsData, LogAndMetricsInput,
    LogQueryMode, LogStream, MAX_AUDIT_FINDINGS_INLINE, MAX_ENVELOPE_BYTES, MetricQuery,
    MetricSpecialValue, NewExperiment, NewLogChunk, PaperAuditor, RequestId, ResponseEnvelope,
    StatusTransition, WorkspaceConfig, WorkspaceId, WorkspaceStatusInput,
};
use tokio::sync::Notify;

use crate::auditor::{NO_EXTERNAL_AUDITOR_REASON, NOOP_AUDITOR_ID, NoopPaperAuditor};
use crate::config::WorkerConfig;
use crate::runtime::{WorkerRuntime, executors_from_iter};
use crate::test_doubles::{
    FakeClock, FakeExecutor, FakeLogProcessor, InMemoryStore, PassingAuditorStub,
    SlowTimeoutAuditorStub, UnavailableAuditorStub, WarningAuditorStub,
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

        let status_before = runtime.workspace_status(
            RequestId::new("req_ws_1")?,
            WorkspaceStatusInput {
                recent_limit: Some(5),
            },
        );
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
            },
        );
        assert_eq!(metrics_env.status, EnvelopeStatus::Ok);
        let metrics_data = metrics_env.data.ok_or("missing metrics data")?;
        assert_eq!(metrics_data.metrics.len(), 1);
        assert_eq!(metrics_data.metrics[0].name, "loss");
        assert_eq!(metrics_data.metrics[0].value_f64, Some(1.5));

        let status_after =
            runtime.workspace_status(RequestId::new("req_ws_2")?, WorkspaceStatusInput::default());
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
                },
            )
            .await;
        assert_eq!(recover_env.status, EnvelopeStatus::Ok);
        let recover_data = recover_env.data.ok_or("missing recover data")?;
        assert_eq!(recover_data.recovered_exp_ids, vec![stale_id]);

        let ws_degraded = runtime.workspace_status(
            RequestId::new("req_ws_degraded")?,
            WorkspaceStatusInput::default(),
        );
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
                (LogStream::Stdout, b"chunk one line\n".to_vec()),
                (LogStream::Stdout, b"chunk two line\n".to_vec()),
                (LogStream::Stdout, b"chunk three line\n".to_vec()),
            ],
            Some(0),
            Some(404),
        ));
        let clock = Arc::new(FakeClock::new(1_700_000_011_000));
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
