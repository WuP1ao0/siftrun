use std::collections::BTreeMap;
use std::error::Error;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use siftrun_core::{
    AUDIT_SUMMARY_SCHEMA_VERSION, ArtifactRef, AuditFinding, AuditRequest, AuditSeverity,
    AuditSummary, AuditVerdict, Clock, CommandExecutor, ControlAction, EnvelopeStatus,
    ExecTargetSpec, ExpControlInput, ExpSubmitInput, ExperimentId, ExperimentStatus,
    ExperimentStore, LogAndMetricsInput, LogProcessor, LogQueryMode, LogStream, MAX_ENVELOPE_BYTES,
    NewExperiment, NewLogChunk, PaperAuditor, RequestId, StatusTransition, SystemClock,
    WorkspaceConfig, WorkspaceId, WorkspaceStatusInput,
};
use siftrun_exec::LocalExecutor;
use siftrun_log::DeterministicLogProcessor;
use siftrun_store::SqliteExperimentStore;
use siftrun_worker::{NoopPaperAuditor, WorkerConfig, WorkerRuntime, executors_from_iter};

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(label: &str) -> Result<Self, Box<dyn Error>> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "siftrun_recovery_{label}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir)?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

struct SlowTimeoutAuditor {
    delay: Duration,
}

impl PaperAuditor for SlowTimeoutAuditor {
    fn auditor_id(&self) -> &'static str {
        "slow_stub"
    }

    fn audit<'a>(
        &'a self,
        _request: &'a AuditRequest,
    ) -> Pin<Box<dyn Future<Output = Result<AuditSummary, siftrun_core::CoreError>> + Send + 'a>>
    {
        let delay = self.delay;
        Box::pin(async move {
            tokio::time::sleep(delay).await;
            Ok(AuditSummary {
                schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
                auditor_id: "slow_stub".to_owned(),
                auditor_version: Some("1.0".to_owned()),
                verdict: AuditVerdict::Pass,
                findings_total: 0,
                findings: Vec::new(),
                degraded_reason: None,
                duration_ms: u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
            })
        })
    }
}

struct ManyFindingsAuditor;

impl PaperAuditor for ManyFindingsAuditor {
    fn auditor_id(&self) -> &'static str {
        "many_findings_stub"
    }

    fn audit<'a>(
        &'a self,
        _request: &'a AuditRequest,
    ) -> Pin<Box<dyn Future<Output = Result<AuditSummary, siftrun_core::CoreError>> + Send + 'a>>
    {
        Box::pin(async move {
            let mut findings = Vec::with_capacity(64);
            for i in 0..64u32 {
                findings.push(AuditFinding {
                    rule_id: format!("RULE_{i:03}"),
                    severity: AuditSeverity::Warning,
                    location: Some(format!("src/module_{i}.py:120")),
                    summary: format!("suspicious metric mismatch #{i} {}", "x".repeat(90)),
                });
            }
            Ok(AuditSummary {
                schema_version: AUDIT_SUMMARY_SCHEMA_VERSION,
                auditor_id: "many_findings_stub".to_owned(),
                auditor_version: Some("1.0".to_owned()),
                verdict: AuditVerdict::Warn,
                findings_total: 64,
                findings,
                degraded_reason: None,
                duration_ms: 5,
            })
        })
    }
}

fn build_test_runtime() -> Result<tokio::runtime::Runtime, Box<dyn Error>> {
    Ok(tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?)
}

fn build_long_running_command() -> Vec<String> {
    #[cfg(unix)]
    {
        vec!["sleep".to_owned(), "30".to_owned()]
    }

    #[cfg(windows)]
    {
        vec![
            "ping".to_owned(),
            "-n".to_owned(),
            "30".to_owned(),
            "127.0.0.1".to_owned(),
        ]
    }
}

fn build_fast_ok_command() -> Vec<String> {
    #[cfg(unix)]
    {
        vec![
            "/bin/sh".to_owned(),
            "-c".to_owned(),
            "echo step=1 loss=0.5".to_owned(),
        ]
    }

    #[cfg(windows)]
    {
        vec![
            "cmd.exe".to_owned(),
            "/C".to_owned(),
            "echo step=1 loss=0.5".to_owned(),
        ]
    }
}

fn make_runtime(
    ws_root: &Path,
    store: Arc<dyn ExperimentStore>,
    auditor: Arc<dyn PaperAuditor>,
    audit_timeout_ms: u64,
) -> Result<WorkerRuntime, Box<dyn Error>> {
    let ws_cfg = WorkspaceConfig::default_for_workspace(WorkspaceId::new("default")?);
    let worker_cfg = WorkerConfig::from_workspace(ws_root.to_path_buf(), ws_cfg)
        .with_audit_timeout_ms(audit_timeout_ms);
    let executors =
        executors_from_iter([Arc::new(LocalExecutor::new()) as Arc<dyn CommandExecutor>]);
    let log_processor: Arc<dyn LogProcessor> = Arc::new(DeterministicLogProcessor::new());
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);
    Ok(WorkerRuntime::new(
        store,
        executors,
        log_processor,
        auditor,
        clock,
        worker_cfg,
    )?)
}

#[test]
fn r01_timeout_kill() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let ws = TempWorkspace::new("r01_timeout")?;
    let store = Arc::new(SqliteExperimentStore::open(
        ws.path().join(".siftrun").join("state.sqlite3"),
    )?);
    let worker = make_runtime(ws.path(), store.clone(), Arc::new(NoopPaperAuditor), 5_000)?;

    rt.block_on(async {
        let submit = worker
            .submit_experiment(
                RequestId::new("r01_submit")?,
                ExpSubmitInput {
                    name: "r01_timeout_task".to_owned(),
                    command: build_long_running_command(),
                    cwd_rel: None,
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(1),
                    run_audit: Some(false),
                    idempotency_key: None,
                    wait_secs: None,
                    capture_artifacts: None,
                    guard: None,
                    gpu_policy: None,
                },
            )
            .await;
        let exp_id = submit.data.ok_or("missing submit data")?.exp_id;
        let record = worker.wait_for_experiment(&exp_id).await?;
        assert_eq!(record.status, ExperimentStatus::TimedOut);

        let events = store.list_experiment_events(&exp_id)?;
        assert!(
            events
                .iter()
                .any(|ev| ev.to_status == ExperimentStatus::TimedOut)
        );
        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn r02_manual_cancel() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let ws = TempWorkspace::new("r02_cancel")?;
    let store = Arc::new(SqliteExperimentStore::open(
        ws.path().join(".siftrun").join("state.sqlite3"),
    )?);
    let worker = make_runtime(ws.path(), store, Arc::new(NoopPaperAuditor), 5_000)?;

    rt.block_on(async {
        let submit = worker
            .submit_experiment(
                RequestId::new("r02_submit")?,
                ExpSubmitInput {
                    name: "r02_cancel_task".to_owned(),
                    command: build_long_running_command(),
                    cwd_rel: None,
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(30),
                    run_audit: Some(false),
                    idempotency_key: None,
                    wait_secs: None,
                    capture_artifacts: None,
                    guard: None,
                    gpu_policy: None,
                },
            )
            .await;
        let exp_id = submit.data.ok_or("missing submit data")?.exp_id;

        let started_cancel = Instant::now();
        let cancel_env = worker
            .control_experiment(
                RequestId::new("r02_cancel")?,
                ExpControlInput {
                    action: ControlAction::Cancel,
                    exp_id: Some(exp_id.clone()),
                    reason: Some("r02_manual_cancel".to_owned()),
                    wait_secs: None,
                },
            )
            .await;
        let elapsed = started_cancel.elapsed();
        assert!(elapsed <= Duration::from_secs(2));

        let bounded = cancel_env.clone().into_bounded_json();
        assert!(bounded.len() <= MAX_ENVELOPE_BYTES);
        let data = cancel_env.data.ok_or("missing cancel data")?;
        assert_eq!(data.current_status, Some(ExperimentStatus::Cancelled));

        let final_record = worker.wait_for_experiment(&exp_id).await?;
        assert_eq!(final_record.status, ExperimentStatus::Cancelled);
        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn r03_crash_orphan_recovery() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let ws = TempWorkspace::new("r03_orphan")?;
    let db_path = ws.path().join(".siftrun").join("state.sqlite3");
    let store = Arc::new(SqliteExperimentStore::open(&db_path)?);
    let worker = make_runtime(ws.path(), store.clone(), Arc::new(NoopPaperAuditor), 5_000)?;

    let stale_id = ExperimentId::new("exp_r03_stale_001")?;
    store.create_experiment(&NewExperiment {
        exp_id: stale_id.clone(),
        workspace_id: WorkspaceId::new("default")?,
        name: "r03_stale_run".to_owned(),
        idempotency_key: None,
        command: build_fast_ok_command(),
        cwd_rel: ".".to_owned(),
        env: BTreeMap::new(),
        target: ExecTargetSpec::Local,
        timeout_secs: 30,
        attempt_number: 1,
        parent_exp_id: None,
        created_at_ms: 1_000,
    })?;
    store.transition_status(&StatusTransition {
        exp_id: stale_id.clone(),
        expected_from: ExperimentStatus::Queued,
        to_status: ExperimentStatus::Running,
        reason: "pre_crash_running".to_owned(),
        exit_code: None,
        os_pid: Some(999_991),
        now_ms: 1_100,
    })?;

    let recovered = worker.recover_orphans()?;
    assert_eq!(recovered, vec![stale_id.clone()]);

    let stale_record = store
        .get_experiment(&stale_id)?
        .ok_or("missing stale record")?;
    assert_eq!(stale_record.status, ExperimentStatus::Orphaned);
    assert_eq!(stale_record.recovery_count, 1);

    let events = store.list_experiment_events(&stale_id)?;
    assert!(
        events
            .iter()
            .any(|ev| ev.to_status == ExperimentStatus::Orphaned)
    );

    rt.block_on(async {
        let retry_env = worker
            .control_experiment(
                RequestId::new("r03_retry")?,
                ExpControlInput {
                    action: ControlAction::Retry,
                    exp_id: Some(stale_id),
                    reason: None,
                    wait_secs: None,
                },
            )
            .await;
        let new_id = retry_env
            .data
            .and_then(|d| d.new_exp_id)
            .ok_or("missing retry new_exp_id")?;
        let retried = worker.wait_for_experiment(&new_id).await?;
        assert_eq!(retried.status, ExperimentStatus::Succeeded);
        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn r04_auditor_missing_degrade() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let ws = TempWorkspace::new("r04_missing_auditor")?;
    let store = Arc::new(SqliteExperimentStore::open(
        ws.path().join(".siftrun").join("state.sqlite3"),
    )?);
    let worker = make_runtime(ws.path(), store, Arc::new(NoopPaperAuditor), 5_000)?;

    rt.block_on(async {
        let submit = worker
            .submit_experiment(
                RequestId::new("r04_submit")?,
                ExpSubmitInput {
                    name: "r04_degraded_task".to_owned(),
                    command: build_fast_ok_command(),
                    cwd_rel: None,
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(30),
                    run_audit: Some(true),
                    idempotency_key: None,
                    wait_secs: None,
                    capture_artifacts: None,
                    guard: None,
                    gpu_policy: None,
                },
            )
            .await;
        assert_eq!(submit.status, EnvelopeStatus::Degraded);
        let data = submit.data.ok_or("missing submit data")?;
        let audit = data.audit_summary.ok_or("missing audit summary")?;
        assert_eq!(audit.verdict, AuditVerdict::Unavailable);

        let record = worker.wait_for_experiment(&data.exp_id).await?;
        assert_eq!(record.status, ExperimentStatus::Succeeded);
        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn r05_auditor_timeout_degrade() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let ws = TempWorkspace::new("r05_slow_auditor")?;
    let store = Arc::new(SqliteExperimentStore::open(
        ws.path().join(".siftrun").join("state.sqlite3"),
    )?);
    let slow_auditor = Arc::new(SlowTimeoutAuditor {
        delay: Duration::from_secs(5),
    });
    let worker = make_runtime(ws.path(), store, slow_auditor, 150)?;

    rt.block_on(async {
        let started = Instant::now();
        let submit = worker
            .submit_experiment(
                RequestId::new("r05_submit")?,
                ExpSubmitInput {
                    name: "r05_timeout_degrade_task".to_owned(),
                    command: build_fast_ok_command(),
                    cwd_rel: None,
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(30),
                    run_audit: Some(true),
                    idempotency_key: None,
                    wait_secs: None,
                    capture_artifacts: None,
                    guard: None,
                    gpu_policy: None,
                },
            )
            .await;
        assert!(started.elapsed() < Duration::from_secs(2));
        assert_eq!(submit.status, EnvelopeStatus::Degraded);
        let data = submit.data.ok_or("missing submit data")?;
        let audit = data.audit_summary.ok_or("missing audit summary")?;
        assert_eq!(audit.verdict, AuditVerdict::Unavailable);
        assert_eq!(audit.degraded_reason.as_deref(), Some("audit_timeout"));

        let record = worker.wait_for_experiment(&data.exp_id).await?;
        assert_eq!(record.status, ExperimentStatus::Succeeded);
        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}

#[test]
fn r06_envelope_overflow_guard() -> Result<(), Box<dyn Error>> {
    let rt = build_test_runtime()?;
    let ws = TempWorkspace::new("r06_overflow")?;
    let store = Arc::new(SqliteExperimentStore::open(
        ws.path().join(".siftrun").join("state.sqlite3"),
    )?);
    let worker = make_runtime(
        ws.path(),
        store.clone(),
        Arc::new(ManyFindingsAuditor),
        5_000,
    )?;

    rt.block_on(async {
        let submit_json = worker
            .submit_experiment_json(
                RequestId::new("r06_submit")?,
                ExpSubmitInput {
                    name: "r06_huge_logs".to_owned(),
                    command: build_fast_ok_command(),
                    cwd_rel: None,
                    env: BTreeMap::new(),
                    target: ExecTargetSpec::Local,
                    timeout_secs: Some(30),
                    run_audit: Some(true),
                    idempotency_key: None,
                    wait_secs: None,
                    capture_artifacts: None,
                    guard: None,
                    gpu_policy: None,
                },
            )
            .await;
        assert!(submit_json.len() <= MAX_ENVELOPE_BYTES);
        let submit_parsed: serde_json::Value = serde_json::from_str(submit_json.as_str())?;
        let exp_id = ExperimentId::new(
            submit_parsed["data"]["exp_id"]
                .as_str()
                .ok_or("missing exp_id")?,
        )?;
        let _ = worker.wait_for_experiment(&exp_id).await?;

        let artifact_ref = ArtifactRef::new(format!(".siftrun/artifacts/{exp_id}.raw.log"))?;
        for seq in 10..90u64 {
            let line = format!("seq={seq} high_entropy_payload_{}", "Z".repeat(220));
            store.append_log_chunk(&NewLogChunk {
                exp_id: exp_id.clone(),
                stream: LogStream::Stdout,
                seq,
                raw_bytes: line.len(),
                compacted_bytes: line.len(),
                raw_line_count: 1,
                compacted_line_count: 1,
                has_fatal_trace: false,
                content_text: line,
                artifact_ref: Some(artifact_ref.clone()),
                created_at_ms: 5_000 + i64::try_from(seq).unwrap_or(0),
            })?;
        }

        let log_json = worker.query_log_and_metrics_json(
            RequestId::new("r06_logs")?,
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
        assert!(log_json.len() <= MAX_ENVELOPE_BYTES);
        let log_parsed: serde_json::Value = serde_json::from_str(log_json.as_str())?;
        assert_eq!(log_parsed["truncated"], serde_json::json!(true));
        assert!(
            log_parsed["truncation_meta"]["total_bytes"]
                .as_u64()
                .unwrap_or(0)
                > 4096
        );
        assert_eq!(
            log_parsed["truncation_meta"]["artifact_ref"],
            serde_json::json!(artifact_ref.as_str())
        );

        let ws_json = worker
            .workspace_status_json(
                RequestId::new("r06_ws")?,
                WorkspaceStatusInput {
                    recent_limit: Some(20),
                    include_runtime_env: None,
                    include_artifacts_tree: None,
                    include_repro_brief: None,
                    include_gpu_live: None,
                },
            )
            .await;
        assert!(ws_json.len() <= MAX_ENVELOPE_BYTES);
        worker.shutdown().await;
        Ok::<(), Box<dyn Error>>(())
    })
}
